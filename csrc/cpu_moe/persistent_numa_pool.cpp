/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

#include "persistent_numa_pool.h"

#include <pthread.h>

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>

namespace vllm_ascend::cpu_moe {

namespace {
constexpr int kSpinClockCheckIterations = 256;
constexpr std::size_t kLinuxThreadNameBytes = 16;

void NameWorkerForSchedulerTrace(int cpu_id) {
  char name[kLinuxThreadNameBytes];
  const int length = std::snprintf(name, sizeof(name), "vmoe_c%d", cpu_id);
  if (length <= 0 || static_cast<std::size_t>(length) >= sizeof(name)) {
    return;
  }
  // This is diagnostic metadata only. Failure must not make the production
  // CPU MoE executor unusable, while a successful name gives tracefs a stable
  // worker identity across host/container PID namespaces.
  (void)pthread_setname_np(pthread_self(), name);
}
}  // namespace

struct PersistentNumaExecutor::RunContext {
  explicit RunContext(std::function<bool(int)> task, int expected_workers)
      : worker_task(std::move(task)), remaining(expected_workers) {}

  std::function<bool(int)> worker_task;
  int remaining;
  bool output_ready = false;
  std::mutex completion_mutex;
  std::condition_variable completion_cv;
  std::exception_ptr first_exception;
};

struct alignas(64) PersistentNumaExecutor::WorkerState {
  std::mutex park_mutex;
  std::condition_variable cv;
  std::thread thread;
  std::atomic<RunContext*> context{nullptr};
  std::atomic<uint64_t> generation{0};
  std::atomic<int64_t> spin_timeout_us{0};
  std::atomic<int64_t> dispatch_ns{-1};
  std::atomic<bool> was_parked_at_dispatch{false};
  std::atomic<bool> parked{false};
  std::atomic<bool> stop{false};
};

struct PersistentNumaExecutorSynchronization {
  std::mutex startup_mutex;
  std::condition_variable startup_cv;
  int startup_ready = 0;
  int startup_error = 0;
  std::mutex run_mutex;
};

namespace {

bool SameTopology(const NumaThreadTopology& lhs,
                  const NumaThreadTopology& rhs) {
  return lhs.cpu_ids == rhs.cpu_ids && lhs.node_offsets == rhs.node_offsets;
}

inline void CpuRelax() {
#if defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

int64_t SteadyNowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

}  // namespace

PersistentNumaExecutor::PersistentNumaExecutor(NumaThreadTopology topology)
    : topology_(std::move(topology)),
      sync_(std::make_unique<PersistentNumaExecutorSynchronization>()) {
  workers_.reserve(topology_.ThreadCount());
  for (int worker = 0; worker < topology_.ThreadCount(); ++worker) {
    workers_.push_back(std::make_unique<WorkerState>());
  }
  try {
    for (int worker = 0; worker < topology_.ThreadCount(); ++worker) {
      WorkerState* state = workers_[worker].get();
      state->thread =
          std::thread([this, worker, state] { WorkerLoop(worker, state); });
    }
  } catch (...) {
    StopAndJoin();
    throw;
  }

  {
    std::unique_lock<std::mutex> lock(sync_->startup_mutex);
    sync_->startup_cv.wait(lock, [this] {
      return sync_->startup_ready == topology_.ThreadCount();
    });
  }
  if (sync_->startup_error != 0) {
    const int error = sync_->startup_error;
    StopAndJoin();
    throw std::system_error(error, std::generic_category(),
                            "Unable to bind persistent NUMA worker");
  }
}

PersistentNumaExecutor::~PersistentNumaExecutor() { StopAndJoin(); }

bool PersistentNumaExecutor::SpinUntilWork(WorkerState* state,
                                           uint64_t observed_generation,
                                           int64_t timeout_us) {
  if (timeout_us <= 0) {
    return false;
  }
  const auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::microseconds(timeout_us);
  int iterations = 0;
  while (!state->stop.load(std::memory_order_acquire)) {
    if (state->generation.load(std::memory_order_acquire) !=
        observed_generation) {
      return true;
    }
    CpuRelax();
    if (++iterations == kSpinClockCheckIterations) {
      iterations = 0;
      if (std::chrono::steady_clock::now() >= deadline) {
        return false;
      }
    }
  }
  return true;
}

void PersistentNumaExecutor::StopAndJoin() {
  if (stopped_.exchange(true)) {
    return;
  }
  for (const auto& worker : workers_) {
    {
      std::lock_guard<std::mutex> lock(worker->park_mutex);
      worker->stop.store(true, std::memory_order_release);
    }
    worker->cv.notify_one();
  }
  for (const auto& worker : workers_) {
    if (worker->thread.joinable()) {
      worker->thread.join();
    }
  }
}

void PersistentNumaExecutor::WorkerLoop(int worker_index,
                                        WorkerState* state) {
  NameWorkerForSchedulerTrace(topology_.cpu_ids[worker_index]);
  cpu_set_t original_affinity;
  const int bind_error =
      BindCurrentThread(topology_.cpu_ids[worker_index], &original_affinity);
  {
    std::lock_guard<std::mutex> lock(sync_->startup_mutex);
    if (bind_error == 0) {
      affinity_bind_count_.fetch_add(1, std::memory_order_relaxed);
    } else if (sync_->startup_error == 0) {
      sync_->startup_error = bind_error;
    }
    ++sync_->startup_ready;
  }
  sync_->startup_cv.notify_one();

  uint64_t observed_generation = 0;
  while (true) {
    uint64_t generation =
        state->generation.load(std::memory_order_acquire);
    if (generation == observed_generation &&
        !SpinUntilWork(state, observed_generation,
                       state->spin_timeout_us.load(
                           std::memory_order_relaxed))) {
      std::unique_lock<std::mutex> lock(state->park_mutex);
      // Publish the parked state before checking generation again. A submitter
      // either observes parked=true and notifies us, or this predicate sees
      // the already-published generation without sleeping.
      state->parked.store(true, std::memory_order_release);
      state->cv.wait(lock, [state, observed_generation] {
        return state->stop.load(std::memory_order_acquire) ||
               state->generation.load(std::memory_order_acquire) !=
                   observed_generation;
      });
      state->parked.store(false, std::memory_order_release);
      generation = state->generation.load(std::memory_order_acquire);
    } else {
      generation = state->generation.load(std::memory_order_acquire);
    }
    if (state->stop.load(std::memory_order_acquire)) {
      return;
    }
    if (generation == observed_generation) {
      continue;
    }
    observed_generation = generation;
    RunContext* context = state->context.load(std::memory_order_acquire);

    bool output_ready = false;
    std::exception_ptr worker_exception;
    try {
      output_ready = context->worker_task(worker_index);
    } catch (...) {
      worker_exception = std::current_exception();
    }
    {
      std::lock_guard<std::mutex> lock(context->completion_mutex);
      if (worker_exception != nullptr && context->first_exception == nullptr) {
        context->first_exception = worker_exception;
      }
      if (output_ready) {
        context->output_ready = true;
      }
      --context->remaining;
      if (output_ready || worker_exception != nullptr ||
          context->remaining == 0) {
        context->completion_cv.notify_one();
      }
    }
  }
}

void PersistentNumaExecutor::Run(
    const std::vector<int>& active_threads_per_node,
    const std::function<void(int)>& worker_task, int64_t spin_timeout_us) {
  RunImpl(
      active_threads_per_node,
      [worker_task](int worker_index) {
        worker_task(worker_index);
        return false;
      },
      spin_timeout_us, false, false);
}

void PersistentNumaExecutor::RunUntilOutputReady(
    const std::vector<int>& active_threads_per_node,
    const std::function<bool(int)>& worker_task, int64_t spin_timeout_us,
    bool collect_dispatch_trace) {
  RunImpl(active_threads_per_node, worker_task, spin_timeout_us, true,
          collect_dispatch_trace);
}

int64_t PersistentNumaExecutor::WorkerDispatchTimeNs(int worker_index) const {
  if (worker_index < 0 || worker_index >= topology_.ThreadCount()) {
    throw std::out_of_range("Persistent NUMA worker index is out of range");
  }
  return workers_[worker_index]->dispatch_ns.load(std::memory_order_relaxed);
}

bool PersistentNumaExecutor::WorkerWasParkedAtDispatch(
    int worker_index) const {
  if (worker_index < 0 || worker_index >= topology_.ThreadCount()) {
    throw std::out_of_range("Persistent NUMA worker index is out of range");
  }
  return workers_[worker_index]->was_parked_at_dispatch.load(
      std::memory_order_relaxed);
}

void PersistentNumaExecutor::WaitForDrain(
    const std::shared_ptr<RunContext>& context) {
  if (context == nullptr) {
    return;
  }
  std::unique_lock<std::mutex> lock(context->completion_mutex);
  context->completion_cv.wait(lock,
                              [&context] { return context->remaining == 0; });
}

void PersistentNumaExecutor::RunImpl(
    const std::vector<int>& active_threads_per_node,
    std::function<bool(int)> worker_task, int64_t spin_timeout_us,
    bool return_when_output_ready, bool collect_dispatch_trace) {
  if (active_threads_per_node.size() !=
      static_cast<std::size_t>(topology_.NodeCount())) {
    throw std::invalid_argument(
        "Persistent NUMA active-thread vector does not match node count");
  }
  std::vector<int> active_workers;
  for (int node = 0; node < topology_.NodeCount(); ++node) {
    const int active = active_threads_per_node[node];
    if (active < 0 || active > topology_.NodeThreads(node)) {
      throw std::invalid_argument(
          "Persistent NUMA active-thread count is outside node capacity");
    }
    for (int local_rank = 0; local_rank < active; ++local_rank) {
      active_workers.push_back(topology_.node_offsets[node] + local_rank);
    }
  }
  if (active_workers.empty()) {
    throw std::invalid_argument(
        "Persistent NUMA execution requires at least one active worker");
  }
  if (spin_timeout_us < 0) {
    throw std::invalid_argument(
        "Persistent NUMA spin timeout must be non-negative");
  }

  std::lock_guard<std::mutex> serialized(sync_->run_mutex);
  // A prior output-ready submission may have returned while workers which had
  // already published their useful work were still leaving the callback. The
  // NPU work between MoE layers normally hides this drain; never overwrite a
  // worker's context until it is complete.
  WaitForDrain(inflight_context_);
  inflight_context_.reset();

  auto context = std::make_shared<RunContext>(
      std::move(worker_task), static_cast<int>(active_workers.size()));
  inflight_context_ = context;
  for (const int worker_index : active_workers) {
    WorkerState* state = workers_[worker_index].get();
    state->context.store(context.get(), std::memory_order_relaxed);
    state->spin_timeout_us.store(spin_timeout_us, std::memory_order_relaxed);
    const bool was_parked = state->parked.load(std::memory_order_acquire);
    if (collect_dispatch_trace) {
      state->was_parked_at_dispatch.store(was_parked,
                                          std::memory_order_relaxed);
      state->dispatch_ns.store(SteadyNowNs(), std::memory_order_relaxed);
    }
    state->generation.fetch_add(1, std::memory_order_release);
    // Re-read parked after publishing generation. A worker may transition
    // from spinning to its condition-variable wait between the trace-only
    // snapshot above and generation publication. The post-publication load is
    // required by the no-lost-wakeup protocol: either we observe parked=true
    // and notify, or the wait predicate observes the new generation.
    if (state->parked.load(std::memory_order_acquire)) {
      // Lock only on the cold parked path. This pairs publication with the
      // condition-variable wait and prevents a notify between its predicate
      // check and atomic unlock-and-sleep transition.
      std::lock_guard<std::mutex> lock(state->park_mutex);
      state->cv.notify_one();
    }
  }
  std::exception_ptr first_exception;
  bool output_ready = false;
  {
    std::unique_lock<std::mutex> lock(context->completion_mutex);
    context->completion_cv.wait(lock, [&context, return_when_output_ready] {
      return context->first_exception != nullptr ||
             context->remaining == 0 ||
             (return_when_output_ready && context->output_ready);
    });
    first_exception = context->first_exception;
    output_ready = context->output_ready;
  }
  submission_count_.fetch_add(1, std::memory_order_relaxed);
  if (first_exception != nullptr) {
    // Exception paths cannot assume that the callback's captured state is no
    // longer in use. Preserve the original synchronous lifetime guarantee.
    WaitForDrain(context);
    inflight_context_.reset();
    std::rethrow_exception(first_exception);
  }
  if (return_when_output_ready && !output_ready) {
    WaitForDrain(context);
    inflight_context_.reset();
    throw std::runtime_error(
        "Persistent NUMA submission drained without publishing output");
  }
  if (!return_when_output_ready) {
    inflight_context_.reset();
  }
}

PersistentNumaExecutorStats PersistentNumaExecutor::Stats() const {
  return {
      topology_.ThreadCount(),
      topology_.NodeCount(),
      affinity_bind_count_.load(std::memory_order_relaxed),
      submission_count_.load(std::memory_order_relaxed),
  };
}

PersistentNumaExecutor& GetPersistentNumaExecutor(
    const NumaThreadTopology& topology) {
  static std::mutex registry_mutex;
  static std::unique_ptr<PersistentNumaExecutor> executor;
  std::lock_guard<std::mutex> lock(registry_mutex);
  if (executor == nullptr) {
    executor = std::make_unique<PersistentNumaExecutor>(topology);
  } else if (!SameTopology(executor->topology(), topology)) {
    throw std::invalid_argument(
        "A persistent NUMA executor already exists with a different CPU "
        "topology; use one packed_numa CPU configuration per process");
  }
  return *executor;
}

}  // namespace vllm_ascend::cpu_moe

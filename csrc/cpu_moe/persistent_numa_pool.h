/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

#pragma once

#include "numa_utils.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace vllm_ascend::cpu_moe {

struct PersistentNumaExecutorStats {
  int64_t worker_count;
  int64_t node_count;
  int64_t affinity_bind_count;
  int64_t submission_count;
};

class PersistentNumaExecutor {
 public:
  explicit PersistentNumaExecutor(NumaThreadTopology topology);
  ~PersistentNumaExecutor();

  PersistentNumaExecutor(const PersistentNumaExecutor&) = delete;
  PersistentNumaExecutor& operator=(const PersistentNumaExecutor&) = delete;

  const NumaThreadTopology& topology() const { return topology_; }

  void Run(const std::vector<int>& active_threads_per_node,
           const std::function<void(int)>& worker_task,
           int64_t spin_timeout_us = 0);

  // Return as soon as exactly one worker reports that the submission's
  // externally visible output is complete. Workers which have already
  // published their useful work may finish the callback in the background;
  // the next submission drains them before reusing the worker contexts.
  void RunUntilOutputReady(
      const std::vector<int>& active_threads_per_node,
      const std::function<bool(int)>& worker_task,
      int64_t spin_timeout_us = 0, bool collect_dispatch_trace = false);

  int64_t WorkerDispatchTimeNs(int worker_index) const;
  bool WorkerWasParkedAtDispatch(int worker_index) const;

  PersistentNumaExecutorStats Stats() const;

 private:
  struct RunContext;
  struct WorkerState;

  void WorkerLoop(int worker_index, WorkerState* state);
  bool SpinUntilWork(WorkerState* state, uint64_t observed_generation,
                     int64_t timeout_us);
  void RunImpl(const std::vector<int>& active_threads_per_node,
               std::function<bool(int)> worker_task,
               int64_t spin_timeout_us, bool return_when_output_ready,
               bool collect_dispatch_trace);
  void WaitForDrain(const std::shared_ptr<RunContext>& context);
  void StopAndJoin();

  NumaThreadTopology topology_;
  std::vector<std::unique_ptr<WorkerState>> workers_;
  std::atomic<int64_t> affinity_bind_count_{0};
  std::atomic<int64_t> submission_count_{0};
  std::atomic<bool> stopped_{false};
  std::unique_ptr<struct PersistentNumaExecutorSynchronization> sync_;
  std::shared_ptr<RunContext> inflight_context_;
};

PersistentNumaExecutor& GetPersistentNumaExecutor(
    const NumaThreadTopology& topology);

}  // namespace vllm_ascend::cpu_moe

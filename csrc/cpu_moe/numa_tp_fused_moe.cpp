/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

#include "numa_utils.h"
#include "packed_gemm.h"
#include "persistent_numa_pool.h"
#include "weighted_reduction.h"

#include <ATen/ATen.h>
#include <c10/util/BFloat16.h>
#include <torch/library.h>

#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <tuple>
#include <vector>

namespace vllm_ascend::cpu_moe {
namespace {

constexpr int kTimingCount = 13;
constexpr int64_t kMaxDecodeSpinUs = 50000;

enum WorkerTraceColumn : int {
  kTraceNode = 0,
  kTraceLocalRank,
  kTraceCpuId,
  kTraceWorkerStartNs,
  kTraceNodeBarrierEnterNs,
  kTraceNodeBarrierExitNs,
  kTraceW2BeginNs,
  kTraceW2EndNs,
  kTraceNodeCompletionPublishNs,
  kTraceReductionBeginNs,
  kTraceReductionEndNs,
  kTraceWorkerDoneNs,
  kTraceOutputReadyReturnNs,
  kTraceLinuxTid,
  kTraceWorkerStartThreadCpuNs,
  kTraceNodeBarrierEnterThreadCpuNs,
  kTraceNodeBarrierExitThreadCpuNs,
  kTraceW2BeginThreadCpuNs,
  kTraceW2EndThreadCpuNs,
  kTraceWorkerDoneThreadCpuNs,
  kTraceWorkerStartVoluntaryContextSwitches,
  kTraceWorkerStartInvoluntaryContextSwitches,
  kTraceWorkerDoneVoluntaryContextSwitches,
  kTraceWorkerDoneInvoluntaryContextSwitches,
  kTraceDispatchNs,
  kTraceWasParkedAtDispatch,
  kWorkerTraceColumns,
};

int64_t NowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

int64_t ThreadCpuNowNs() {
  timespec value{};
  TORCH_CHECK(clock_gettime(CLOCK_THREAD_CPUTIME_ID, &value) == 0,
              "Unable to read persistent worker thread CPU time");
  return static_cast<int64_t>(value.tv_sec) * 1'000'000'000LL +
         static_cast<int64_t>(value.tv_nsec);
}

std::pair<int64_t, int64_t> ThreadContextSwitches() {
  rusage usage{};
  TORCH_CHECK(getrusage(RUSAGE_THREAD, &usage) == 0,
              "Unable to read persistent worker context-switch counters");
  return {static_cast<int64_t>(usage.ru_nvcsw),
          static_cast<int64_t>(usage.ru_nivcsw)};
}

int64_t CurrentThreadId() {
  return static_cast<int64_t>(syscall(SYS_gettid));
}

void CheckCpuContiguous(const at::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.device().is_cpu(), name, " must be a CPU tensor");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

at::Tensor MakeTimings(const std::vector<int64_t>& values, bool enabled) {
  if (!enabled) {
    return at::empty({0}, at::TensorOptions().dtype(at::kLong));
  }
  at::Tensor result =
      at::empty({static_cast<int64_t>(values.size())},
                at::TensorOptions().dtype(at::kLong));
  std::copy(values.begin(), values.end(), result.data_ptr<int64_t>());
  return result;
}

std::pair<int, int> OutputTileRange(int width, int tile) {
  TORCH_CHECK(width > 0 &&
                  width % qwen3_moe_gemm::kOutputBlock == 0,
              "NUMA-TP projection width must be positive and four-column "
              "aligned");
  const int groups =
      (width + qwen3_moe_gemm::kGemvOutputBlock - 1) /
      qwen3_moe_gemm::kGemvOutputBlock;
  TORCH_CHECK(tile >= 0 && tile < groups,
              "NUMA-TP output tile is outside its projection");
  const int begin = tile * qwen3_moe_gemm::kGemvOutputBlock;
  const int end =
      std::min(width, begin + qwen3_moe_gemm::kGemvOutputBlock);
  return {begin, end};
}

}  // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> PackedNumaTpDecodeFusedMoE(
    const at::Tensor& hidden_states, const at::Tensor& topk_ids,
    const at::Tensor& topk_weights, const at::Tensor& packed_w13,
    const at::Tensor& packed_w2, at::IntArrayRef cpu_ids,
    at::IntArrayRef node_offsets, int64_t decode_threads_per_numa,
    int64_t decode_spin_us, bool collect_metrics,
    bool collect_worker_trace) {
  const int64_t total_started = NowNs();
  CheckCpuContiguous(hidden_states, "hidden_states");
  CheckCpuContiguous(topk_ids, "topk_ids");
  CheckCpuContiguous(topk_weights, "topk_weights");
  CheckCpuContiguous(packed_w13, "packed_w13");
  CheckCpuContiguous(packed_w2, "packed_w2");
  TORCH_CHECK(hidden_states.scalar_type() == at::kFloat ||
                  hidden_states.scalar_type() == at::kBFloat16,
              "hidden_states must use float32 or bfloat16");
  TORCH_CHECK(topk_ids.scalar_type() == at::kLong,
              "topk_ids must use int64");
  TORCH_CHECK(topk_weights.scalar_type() == at::kFloat,
              "topk_weights must use float32");
  TORCH_CHECK(packed_w13.scalar_type() == at::kFloat &&
                  packed_w2.scalar_type() == at::kFloat,
              "NUMA-TP packed weights must use float32");
  TORCH_CHECK(hidden_states.dim() == 2 && hidden_states.size(0) == 1,
              "NUMA-TP decode requires hidden_states shape [1,H]");
  TORCH_CHECK(topk_ids.dim() == 2 && topk_ids.size(0) == 1 &&
                  topk_weights.sizes() == topk_ids.sizes(),
              "NUMA-TP decode requires matching topk tensors [1,K]");
  TORCH_CHECK(packed_w13.dim() == 5 && packed_w2.dim() == 5,
              "NUMA-TP weights must have node-major packed shapes");
  TORCH_CHECK(packed_w13.size(4) == qwen3_moe_gemm::kOutputBlock &&
                  packed_w2.size(4) == qwen3_moe_gemm::kOutputBlock,
              "NUMA-TP packed weight vector width must be four");

  const NumaThreadTopology topology =
      BuildNumaThreadTopology(cpu_ids.vec(), node_offsets.vec());
  PersistentNumaExecutor& executor = GetPersistentNumaExecutor(topology);
  const int nodes = topology.NodeCount();
  const int topk = static_cast<int>(topk_ids.size(1));
  const int hidden = static_cast<int>(hidden_states.size(1));
  const int experts = static_cast<int>(packed_w13.size(1));
  const int local_gate_up =
      static_cast<int>(packed_w13.size(2) * qwen3_moe_gemm::kOutputBlock);
  TORCH_CHECK(local_gate_up > 0 && local_gate_up % 2 == 0,
              "NUMA-TP local W13 output must be positive and even");
  const int local_intermediate = local_gate_up / 2;
  TORCH_CHECK(local_intermediate % qwen3_moe_gemm::kOutputBlock == 0,
              "NUMA-TP local intermediate width must be divisible by four");
  TORCH_CHECK(packed_w13.size(0) == nodes &&
                  packed_w13.size(3) == hidden,
              "NUMA-TP W13 shape does not match topology/hidden size");
  TORCH_CHECK(packed_w2.size(0) == nodes &&
                  packed_w2.size(1) == experts &&
                  packed_w2.size(2) * qwen3_moe_gemm::kOutputBlock == hidden &&
                  packed_w2.size(3) == local_intermediate,
              "NUMA-TP W2 shape does not match W13");
  TORCH_CHECK(topk > 0 && hidden > 0 && experts > 0,
              "NUMA-TP decode dimensions must be positive");
  TORCH_CHECK(decode_threads_per_numa > 0 &&
                  decode_threads_per_numa <= 64,
              "decode_threads_per_numa must be in [1,64]");
  TORCH_CHECK(decode_spin_us >= 0 && decode_spin_us <= kMaxDecodeSpinUs,
              "decode_spin_us must be in [0,", kMaxDecodeSpinUs, "]");
  const int64_t* ids = topk_ids.data_ptr<int64_t>();
  for (int slot = 0; slot < topk; ++slot) {
    TORCH_CHECK(ids[slot] >= 0 && ids[slot] < experts,
                "topk_ids must be in [0,", experts, "), got ", ids[slot]);
  }
  const int64_t validation_ns = NowNs() - total_started;

  const int64_t output_init_started = NowNs();
  at::Tensor output = at::empty_like(hidden_states);
  at::Tensor input_float =
      at::empty({hidden}, hidden_states.options().dtype(at::kFloat));
  at::Tensor gate_up = at::empty(
      {nodes, topk, local_gate_up},
      hidden_states.options().dtype(at::kFloat));
  at::Tensor intermediate = at::empty(
      {nodes, topk, local_intermediate},
      hidden_states.options().dtype(at::kFloat));
  at::Tensor partial = at::empty(
      {nodes, topk, hidden}, hidden_states.options().dtype(at::kFloat));
  const int64_t output_init_ns = NowNs() - output_init_started;

  const int64_t input_copy_started = NowNs();
  float* input_ptr = input_float.data_ptr<float>();
  if (hidden_states.scalar_type() == at::kFloat) {
    std::copy(hidden_states.data_ptr<float>(),
              hidden_states.data_ptr<float>() + hidden, input_ptr);
  } else {
    const c10::BFloat16* source = hidden_states.data_ptr<c10::BFloat16>();
    for (int column = 0; column < hidden; ++column) {
      input_ptr[column] = static_cast<float>(source[column]);
    }
  }
  const int64_t input_copy_ns = NowNs() - input_copy_started;

  const float* w13_ptr = packed_w13.data_ptr<float>();
  const float* w2_ptr = packed_w2.data_ptr<float>();
  float* gate_up_ptr = gate_up.data_ptr<float>();
  float* intermediate_ptr = intermediate.data_ptr<float>();
  float* partial_ptr = partial.data_ptr<float>();
  const std::size_t w13_expert_stride =
      static_cast<std::size_t>(local_gate_up) * hidden;
  const std::size_t w2_expert_stride =
      static_cast<std::size_t>(hidden) * local_intermediate;
  const std::size_t w13_node_stride =
      static_cast<std::size_t>(experts) * w13_expert_stride;
  const std::size_t w2_node_stride =
      static_cast<std::size_t>(experts) * w2_expert_stride;

  auto node_barriers = std::make_unique<TeamBarrier[]>(nodes);
  std::vector<int> active_threads(nodes);
  std::vector<int> active_thread_offsets(nodes + 1, 0);
  const int local_output_groups =
      (local_intermediate + qwen3_moe_gemm::kGemvOutputBlock - 1) /
      qwen3_moe_gemm::kGemvOutputBlock;
  const int hidden_output_groups =
      (hidden + qwen3_moe_gemm::kGemvOutputBlock - 1) /
      qwen3_moe_gemm::kGemvOutputBlock;
  const int w13_task_count = topk * local_output_groups;
  const int w2_task_count = topk * hidden_output_groups;
  const int maximum_task_count = std::max(w13_task_count, w2_task_count);
  for (int node = 0; node < nodes; ++node) {
    active_threads[node] =
        std::min({topology.NodeThreads(node),
                  static_cast<int>(decode_threads_per_numa),
                  maximum_task_count});
    active_thread_offsets[node + 1] =
        active_thread_offsets[node] + active_threads[node];
  }
  std::vector<int64_t> w13_worker_ns(
      collect_metrics ? topology.ThreadCount() : 0, 0);
  std::vector<int64_t> activation_worker_ns(
      collect_metrics ? topology.ThreadCount() : 0, 0);
  std::vector<int64_t> w2_worker_ns(
      collect_metrics ? topology.ThreadCount() : 0, 0);
  auto node_w2_completed = std::make_unique<std::atomic<int>[]>(nodes);
  for (int node = 0; node < nodes; ++node) {
    node_w2_completed[node].store(0, std::memory_order_relaxed);
  }
  std::atomic<int> completed_nodes{0};
  const int active_worker_count = active_thread_offsets.back();
  at::Tensor worker_trace = collect_worker_trace
                                ? at::full(
                                      {active_worker_count,
                                       kWorkerTraceColumns},
                                      -1,
                                      at::TensorOptions().dtype(at::kLong))
                                : at::empty(
                                      {0, kWorkerTraceColumns},
                                      at::TensorOptions().dtype(at::kLong));
  int64_t* worker_trace_ptr =
      collect_worker_trace ? worker_trace.data_ptr<int64_t>() : nullptr;
  qwen3_moe_gemm::GemmConfig task_config;
  task_config.threads = 1;
  int64_t reduction_ns = 0;
  const float* routing_weights = topk_weights.data_ptr<float>();

  const int64_t experts_started = NowNs();
  executor.RunUntilOutputReady(active_threads, [&, nodes](int thread) {
    const int node = topology.thread_nodes[thread];
    const int local_rank = topology.thread_local_ranks[thread];
    const int node_threads = active_threads[node];
    const int active_rank = active_thread_offsets[node] + local_rank;
    int64_t* trace_row =
        collect_worker_trace
            ? worker_trace_ptr +
                  static_cast<std::size_t>(active_rank) * kWorkerTraceColumns
            : nullptr;
    if (collect_worker_trace) {
      trace_row[kTraceNode] = node;
      trace_row[kTraceLocalRank] = local_rank;
      trace_row[kTraceCpuId] = topology.cpu_ids[thread];
      trace_row[kTraceDispatchNs] = executor.WorkerDispatchTimeNs(thread);
      trace_row[kTraceWasParkedAtDispatch] =
          executor.WorkerWasParkedAtDispatch(thread) ? 1 : 0;
      trace_row[kTraceWorkerStartNs] = NowNs();
      trace_row[kTraceLinuxTid] = CurrentThreadId();
      trace_row[kTraceWorkerStartThreadCpuNs] = ThreadCpuNowNs();
      const auto [voluntary_switches, involuntary_switches] =
          ThreadContextSwitches();
      trace_row[kTraceWorkerStartVoluntaryContextSwitches] =
          voluntary_switches;
      trace_row[kTraceWorkerStartInvoluntaryContextSwitches] =
          involuntary_switches;
    }
    int64_t local_w13_ns = 0;
    int64_t local_activation_ns = 0;
    // Flatten (routed slot, output tile) into equal-sized tasks. In TP=7 the
    // local intermediate has only seven 16-column tiles; including the eight
    // routed slots exposes 56 independent tasks instead of capping the node
    // team at seven workers. Static striding avoids an atomic queue in this
    // bandwidth-bound Decode path.
    for (int task = local_rank; task < w13_task_count;
         task += node_threads) {
      const int slot = task / local_output_groups;
      const int output_tile = task % local_output_groups;
      const auto [intermediate_begin, intermediate_end] =
          OutputTileRange(local_intermediate, output_tile);
      const int expert = static_cast<int>(ids[slot]);
      const float* expert_w13 =
          w13_ptr + static_cast<std::size_t>(node) * w13_node_stride +
          static_cast<std::size_t>(expert) * w13_expert_stride;
      float* gate_up_row =
          gate_up_ptr +
          (static_cast<std::size_t>(node) * topk + slot) * local_gate_up;
      const int64_t w13_started = collect_metrics ? NowNs() : 0;
      qwen3_moe_gemm::GemvOutputRange(
          input_ptr, expert_w13, gate_up_row, local_gate_up, hidden,
          intermediate_begin, intermediate_end, task_config);
      qwen3_moe_gemm::GemvOutputRange(
          input_ptr, expert_w13, gate_up_row, local_gate_up, hidden,
          local_intermediate + intermediate_begin,
          local_intermediate + intermediate_end, task_config);
      if (collect_metrics) {
        local_w13_ns += NowNs() - w13_started;
      }

      float* intermediate_row =
          intermediate_ptr +
          (static_cast<std::size_t>(node) * topk + slot) *
              local_intermediate;
      const int64_t activation_started = collect_metrics ? NowNs() : 0;
      for (int column = intermediate_begin; column < intermediate_end;
           ++column) {
        const float gate = gate_up_row[column];
        const float up = gate_up_row[local_intermediate + column];
        intermediate_row[column] =
            gate / (1.0F + std::exp(-gate)) * up;
      }
      if (collect_metrics) {
        local_activation_ns += NowNs() - activation_started;
      }
    }
    if (collect_metrics) {
      w13_worker_ns[thread] = local_w13_ns;
      activation_worker_ns[thread] = local_activation_ns;
    }

    // W2 reads the full node-local intermediate shard.  This is the only
    // dependency barrier required inside a node.
    if (collect_worker_trace) {
      trace_row[kTraceNodeBarrierEnterNs] = NowNs();
      trace_row[kTraceNodeBarrierEnterThreadCpuNs] = ThreadCpuNowNs();
    }
    node_barriers[node].Wait(node_threads);
    if (collect_worker_trace) {
      trace_row[kTraceNodeBarrierExitNs] = NowNs();
      trace_row[kTraceNodeBarrierExitThreadCpuNs] = ThreadCpuNowNs();
      trace_row[kTraceW2BeginNs] = NowNs();
      trace_row[kTraceW2BeginThreadCpuNs] = ThreadCpuNowNs();
    }
    const int64_t w2_started = collect_metrics ? NowNs() : 0;
    for (int task = local_rank; task < w2_task_count;
         task += node_threads) {
      const int slot = task / hidden_output_groups;
      const int output_tile = task % hidden_output_groups;
      const auto [hidden_begin, hidden_end] =
          OutputTileRange(hidden, output_tile);
      const int expert = static_cast<int>(ids[slot]);
      qwen3_moe_gemm::GemvOutputRange(
          intermediate_ptr +
              (static_cast<std::size_t>(node) * topk + slot) *
                  local_intermediate,
          w2_ptr + static_cast<std::size_t>(node) * w2_node_stride +
              static_cast<std::size_t>(expert) * w2_expert_stride,
          partial_ptr +
              (static_cast<std::size_t>(node) * topk + slot) * hidden,
          hidden, local_intermediate, hidden_begin, hidden_end, task_config);
    }
    if (collect_metrics) {
      w2_worker_ns[thread] = NowNs() - w2_started;
    }

    // Publishing completion is one-way. Early workers never wait for a
    // cross-NUMA generation to be released: the last W2 worker in each node
    // publishes node completion, and the last node performs the reduction.
    // The executor may return when that worker reports output-ready even if
    // already-finished workers have not yet left their callbacks.
    if (collect_worker_trace) {
      trace_row[kTraceW2EndNs] = NowNs();
      trace_row[kTraceW2EndThreadCpuNs] = ThreadCpuNowNs();
      trace_row[kTraceWorkerDoneNs] = trace_row[kTraceW2EndNs];
      trace_row[kTraceWorkerDoneThreadCpuNs] =
          trace_row[kTraceW2EndThreadCpuNs];
      const auto [voluntary_switches, involuntary_switches] =
          ThreadContextSwitches();
      trace_row[kTraceWorkerDoneVoluntaryContextSwitches] =
          voluntary_switches;
      trace_row[kTraceWorkerDoneInvoluntaryContextSwitches] =
          involuntary_switches;
    }
    const int node_arrivals =
        node_w2_completed[node].fetch_add(1, std::memory_order_acq_rel) + 1;
    if (node_arrivals != node_threads) {
      return false;
    }
    if (collect_worker_trace) {
      trace_row[kTraceNodeCompletionPublishNs] = NowNs();
    }
    const int node_arrival =
        completed_nodes.fetch_add(1, std::memory_order_acq_rel) + 1;
    if (node_arrival == nodes) {
      const int64_t reduction_started = NowNs();
      if (collect_worker_trace) {
        trace_row[kTraceReductionBeginNs] = reduction_started;
      }
      // W13 no longer reads input_ptr after all nodes publish W2 completion,
      // so BF16 output can reuse that FP32 row as its reduction accumulator.
      // FP32 output accumulates directly into its final storage.
      float* reduction_output = hidden_states.scalar_type() == at::kFloat
                                    ? output.data_ptr<float>()
                                    : input_ptr;
      WeightedReducePartials(partial_ptr, routing_weights, reduction_output,
                             nodes, topk, hidden);
      if (hidden_states.scalar_type() == at::kBFloat16) {
        c10::BFloat16* output_ptr = output.data_ptr<c10::BFloat16>();
        for (int column = 0; column < hidden; ++column) {
          output_ptr[column] = c10::BFloat16(reduction_output[column]);
        }
      }
      reduction_ns = NowNs() - reduction_started;
      if (collect_worker_trace) {
        trace_row[kTraceReductionEndNs] = reduction_started + reduction_ns;
        trace_row[kTraceWorkerDoneNs] = trace_row[kTraceReductionEndNs];
        trace_row[kTraceWorkerDoneThreadCpuNs] = ThreadCpuNowNs();
        const auto [voluntary_switches, involuntary_switches] =
            ThreadContextSwitches();
        trace_row[kTraceWorkerDoneVoluntaryContextSwitches] =
            voluntary_switches;
        trace_row[kTraceWorkerDoneInvoluntaryContextSwitches] =
            involuntary_switches;
      }
      return true;
    }
    return false;
  }, decode_spin_us, collect_worker_trace);
  const int64_t output_ready_return_ns = NowNs();
  if (collect_worker_trace) {
    for (int worker = 0; worker < active_worker_count; ++worker) {
      int64_t* trace_row =
          worker_trace_ptr +
          static_cast<std::size_t>(worker) * kWorkerTraceColumns;
      if (trace_row[kTraceReductionEndNs] >= 0) {
        trace_row[kTraceOutputReadyReturnNs] = output_ready_return_ns;
        break;
      }
    }
  }
  const int64_t executor_ns = output_ready_return_ns - experts_started;

  std::vector<int64_t> timings(kTimingCount, 0);
  if (collect_metrics) {
    const int64_t w13_ns =
        *std::max_element(w13_worker_ns.begin(), w13_worker_ns.end());
    const int64_t activation_ns = *std::max_element(
        activation_worker_ns.begin(), activation_worker_ns.end());
    const int64_t w2_ns =
        *std::max_element(w2_worker_ns.begin(), w2_worker_ns.end());
    const int64_t phase_work_ns = w13_ns + activation_ns + w2_ns;
    const int64_t expert_wall_ns =
        std::max<int64_t>(0, executor_ns - reduction_ns);
    timings[0] = validation_ns;
    timings[1] = output_init_ns;
    timings[3] = input_copy_ns;
    if (phase_work_ns > 0) {
      const long double scale =
          static_cast<long double>(expert_wall_ns) /
          static_cast<long double>(phase_work_ns);
      timings[5] = static_cast<int64_t>(scale * w13_ns);
      timings[6] = static_cast<int64_t>(scale * activation_ns);
      timings[8] = expert_wall_ns - timings[5] - timings[6];
    }
    timings[9] = reduction_ns;
  }
  const int64_t total_ns = NowNs() - total_started;
  timings[11] = std::max<int64_t>(
      0, total_ns - validation_ns - output_init_ns - input_copy_ns -
             executor_ns);
  timings[12] = total_ns;
  return {output, MakeTimings(timings, collect_metrics), worker_trace};
}

}  // namespace vllm_ascend::cpu_moe

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
  ops.def(
      "cpu_moe_packed_forward_numa_tp_decode_vectorized_reduce(Tensor "
      "hidden_states, "
      "Tensor topk_ids, Tensor topk_weights, Tensor packed_w13, "
      "Tensor packed_w2, int[] cpu_ids, int[] node_offsets, "
      "int decode_threads_per_numa=4, int decode_spin_us=5000, "
      "bool collect_metrics=False, bool collect_worker_trace=False) -> "
      "(Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(_C_ascend, CPU, ops) {
  ops.impl("cpu_moe_packed_forward_numa_tp_decode_vectorized_reduce",
           &vllm_ascend::cpu_moe::PackedNumaTpDecodeFusedMoE);
}

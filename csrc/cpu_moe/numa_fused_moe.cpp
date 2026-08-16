/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

#include "numa_utils.h"
#include "packed_gemm.h"
#include "persistent_numa_pool.h"

#include <ATen/ATen.h>
#include <c10/util/BFloat16.h>
#include <torch/library.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numeric>
#include <tuple>
#include <utility>
#include <vector>

namespace vllm_ascend::cpu_moe {
namespace {

constexpr int kTimingCount = 13;
constexpr int kNodeMetricCount = 8;
constexpr int kDecodeThreadsPerExpert = 4;
constexpr int kSmallMThreshold = 16;
constexpr int kMediumMThreshold = 64;
constexpr int kLargeMThreshold = 256;
constexpr int kSmallMThreads = 2;
constexpr int kMediumMThreads = 4;
constexpr int kLargeMThreads = 8;
constexpr int kVeryLargeMThreads = 16;
constexpr int kProjectionTaskColumns = 96;

struct NodeExecutionPlan {
  std::vector<int> experts;
  int team_size = 0;
  int experts_per_wave = 0;
  int active_threads = 0;
  bool dynamic_queue = false;
  int w13_projection_shards = 0;
  int w2_projection_shards = 0;
  int task_rounds = 0;

  int WaveCount() const {
    if (experts.empty()) {
      return 0;
    }
    if (dynamic_queue) {
      return task_rounds;
    }
    return (static_cast<int>(experts.size()) + experts_per_wave - 1) /
           experts_per_wave;
  }
};

int64_t NowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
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

at::Tensor MakeExecutorStats(const PersistentNumaExecutorStats& stats) {
  at::Tensor result = at::empty({4}, at::TensorOptions().dtype(at::kLong));
  int64_t* values = result.data_ptr<int64_t>();
  values[0] = stats.worker_count;
  values[1] = stats.node_count;
  values[2] = stats.affinity_bind_count;
  values[3] = stats.submission_count;
  return result;
}

at::Tensor MakeNodeMetrics(
    const std::vector<NodeExecutionPlan>& plans,
    const std::vector<int>& counts, const NumaThreadTopology& topology,
    const std::vector<int64_t>& worker_durations, bool enabled) {
  if (!enabled) {
    return at::empty({0, kNodeMetricCount},
                     at::TensorOptions().dtype(at::kLong));
  }
  at::Tensor result = at::zeros(
      {topology.NodeCount(), kNodeMetricCount},
      at::TensorOptions().dtype(at::kLong));
  int64_t* values = result.data_ptr<int64_t>();
  for (int node = 0; node < topology.NodeCount(); ++node) {
    const NodeExecutionPlan& plan = plans[node];
    int routed_slots = 0;
    int max_expert_m = 0;
    for (const int expert : plan.experts) {
      routed_slots += counts[expert];
      max_expert_m = std::max(max_expert_m, counts[expert]);
    }
    int64_t makespan_ns = 0;
    int64_t shortest_worker_ns = 0;
    if (plan.active_threads > 0) {
      const int worker_begin = topology.node_offsets[node];
      const int worker_end = worker_begin + plan.active_threads;
      const auto duration_begin = worker_durations.begin() + worker_begin;
      const auto duration_end = worker_durations.begin() + worker_end;
      makespan_ns = *std::max_element(duration_begin, duration_end);
      shortest_worker_ns = *std::min_element(duration_begin, duration_end);
    }
    int64_t* row = values + static_cast<std::size_t>(node) * kNodeMetricCount;
    row[0] = routed_slots;
    row[1] = static_cast<int64_t>(plan.experts.size());
    row[2] = max_expert_m;
    row[3] = plan.team_size;
    row[4] = plan.active_threads;
    row[5] = plan.WaveCount();
    row[6] = makespan_ns / 1000;
    row[7] = (makespan_ns - shortest_worker_ns) / 1000;
  }
  return result;
}

int DesiredThreadsPerExpert(int expert_routes) {
  if (expert_routes <= 1) {
    return kDecodeThreadsPerExpert;
  }
  if (expert_routes <= kSmallMThreshold) {
    return kSmallMThreads;
  }
  if (expert_routes <= kMediumMThreshold) {
    return kMediumMThreads;
  }
  if (expert_routes <= kLargeMThreshold) {
    return kLargeMThreads;
  }
  return kVeryLargeMThreads;
}

int ProjectionShardCount(int width, int node_threads) {
  const int desired =
      (width + kProjectionTaskColumns - 1) / kProjectionTaskColumns;
  return std::max(1, std::min(node_threads, desired));
}

std::pair<int, int> ProjectionRange(int width, int shard, int shards) {
  TORCH_CHECK(width > 0 && width % qwen3_moe_gemm::kOutputBlock == 0,
              "projection width must be positive and divisible by four");
  TORCH_CHECK(shard >= 0 && shard < shards,
              "projection shard index is out of range");
  const int blocks = width / qwen3_moe_gemm::kOutputBlock;
  const int begin_block = static_cast<int>(
      (static_cast<int64_t>(blocks) * shard) / shards);
  const int end_block = static_cast<int>(
      (static_cast<int64_t>(blocks) * (shard + 1)) / shards);
  return {begin_block * qwen3_moe_gemm::kOutputBlock,
          end_block * qwen3_moe_gemm::kOutputBlock};
}

std::vector<NodeExecutionPlan> BuildExecutionPlans(
    const std::vector<std::vector<int>>& node_experts,
    const std::vector<int>& counts, const NumaThreadTopology& topology,
    bool prefill, int hidden, int intermediate) {
  std::vector<NodeExecutionPlan> plans(topology.NodeCount());
  for (int node = 0; node < topology.NodeCount(); ++node) {
    NodeExecutionPlan& plan = plans[node];
    plan.experts = node_experts[node];
    if (plan.experts.empty()) {
      continue;
    }
    const int node_threads = topology.NodeThreads(node);
    if (prefill) {
      // Prefill has many active experts with strongly skewed M.  A shared
      // longest-task-first queue lets an idle persistent worker immediately
      // claim another complete expert instead of waiting at a wave barrier.
      std::stable_sort(plan.experts.begin(), plan.experts.end(),
                       [&counts](int lhs, int rhs) {
                         return counts[lhs] > counts[rhs];
                       });
      plan.dynamic_queue = true;
      plan.w13_projection_shards =
          ProjectionShardCount(intermediate, node_threads);
      plan.w2_projection_shards =
          ProjectionShardCount(hidden, node_threads);
      plan.team_size = std::max(plan.w13_projection_shards,
                                plan.w2_projection_shards);
      const int expert_count = static_cast<int>(plan.experts.size());
      const int w13_tasks =
          expert_count * 2 * plan.w13_projection_shards;
      const int w2_tasks = expert_count * plan.w2_projection_shards;
      const int max_tasks = std::max(w13_tasks, w2_tasks);
      plan.active_threads = std::min(node_threads, max_tasks);
      plan.experts_per_wave = plan.active_threads;
      plan.task_rounds =
          (max_tasks + plan.active_threads - 1) / plan.active_threads;
      continue;
    }
    int max_routes = 0;
    for (const int expert : plan.experts) {
      max_routes = std::max(max_routes, counts[expert]);
    }
    const int concurrency_limit =
        std::max(1, node_threads / static_cast<int>(plan.experts.size()));
    plan.team_size =
        std::min(DesiredThreadsPerExpert(max_routes), concurrency_limit);
    plan.experts_per_wave = std::max(1, node_threads / plan.team_size);
    const int first_wave_experts = std::min(
        static_cast<int>(plan.experts.size()), plan.experts_per_wave);
    plan.active_threads = first_wave_experts * plan.team_size;
  }
  return plans;
}

void RunCooperativeGemm(const float* input, const float* packed_weight,
                        float* output, float* workspace,
                        std::size_t workspace_elements, int m, int n, int k,
                        int team_rank, int team_threads,
                        TeamBarrier* barrier) {
  qwen3_moe_gemm::GemmConfig config;
  config.threads = team_threads;
  if (m == 1) {
    qwen3_moe_gemm::GemvThread(input, packed_weight, output, n, k, team_rank,
                               team_threads, config);
    return;
  }
  TORCH_CHECK(workspace_elements >=
                  qwen3_moe_gemm::PackedInputElements(m, k, config),
              "NUMA GEMM workspace is too small");
  qwen3_moe_gemm::PackInputThread(input, workspace, m, k, team_rank,
                                  team_threads, config);
  barrier->Wait(team_threads);
  qwen3_moe_gemm::PackedGemmThread(workspace, packed_weight, output, m, n, k,
                                   team_rank, team_threads, config);
}

int64_t MaxExpertThreadDuration(const std::vector<int64_t>& durations,
                                int expert, int thread_count) {
  const auto begin = durations.begin() +
                     static_cast<std::size_t>(expert) * thread_count;
  return *std::max_element(begin, begin + thread_count);
}

}  // namespace

at::Tensor InitializePersistentNumaExecutor(
    const at::Tensor& anchor, at::IntArrayRef cpu_ids,
    at::IntArrayRef node_offsets) {
  TORCH_CHECK(anchor.device().is_cpu(),
              "persistent NUMA executor anchor must be a CPU tensor");
  const NumaThreadTopology topology =
      BuildNumaThreadTopology(cpu_ids.vec(), node_offsets.vec());
  return MakeExecutorStats(GetPersistentNumaExecutor(topology).Stats());
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> PackedPersistentNumaFusedMoE(
    const at::Tensor& hidden_states, const at::Tensor& topk_ids,
    const at::Tensor& topk_weights, const at::Tensor& packed_w13,
    const at::Tensor& packed_w2, at::IntArrayRef cpu_ids,
    at::IntArrayRef node_offsets, bool collect_metrics) {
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
              "packed expert weights must use float32");
  TORCH_CHECK(hidden_states.dim() == 2,
              "hidden_states must have shape [T,H]");
  TORCH_CHECK(topk_ids.dim() == 2 && topk_weights.sizes() == topk_ids.sizes(),
              "topk_ids and topk_weights must have matching [T,K] shapes");
  TORCH_CHECK(topk_ids.size(0) == hidden_states.size(0),
              "routing token count must match hidden_states");
  TORCH_CHECK(packed_w13.dim() == 4 && packed_w2.dim() == 4,
              "packed weights must have shapes [E,N/4,K,4]");
  TORCH_CHECK(packed_w13.size(3) == qwen3_moe_gemm::kOutputBlock &&
                  packed_w2.size(3) == qwen3_moe_gemm::kOutputBlock,
              "packed weight vector width must be four");
  const NumaThreadTopology topology =
      BuildNumaThreadTopology(cpu_ids.vec(), node_offsets.vec());
  PersistentNumaExecutor& executor = GetPersistentNumaExecutor(topology);

  const int64_t tokens64 = hidden_states.size(0);
  const int64_t hidden64 = hidden_states.size(1);
  const int64_t topk64 = topk_ids.size(1);
  const int64_t experts64 = packed_w13.size(0);
  const int64_t gate_up64 = packed_w13.size(1) * 4;
  TORCH_CHECK(tokens64 > 0 && hidden64 > 0 && topk64 > 0 && experts64 > 0,
              "CPU MoE dimensions must be positive");
  TORCH_CHECK(gate_up64 % 2 == 0, "W13 output dimension must be even");
  const int64_t intermediate64 = gate_up64 / 2;
  TORCH_CHECK(intermediate64 % qwen3_moe_gemm::kOutputBlock == 0,
              "W13 gate/up projection width must be divisible by four");
  TORCH_CHECK(tokens64 <= INT32_MAX / topk64,
              "routed slot count exceeds the kernel range");
  TORCH_CHECK(packed_w13.size(2) == hidden64,
              "packed W13 input dimension must match hidden size");
  TORCH_CHECK(packed_w2.size(0) == experts64 &&
                  packed_w2.size(1) * 4 == hidden64 &&
                  packed_w2.size(2) == intermediate64,
              "packed W2 shape does not match packed W13");
  TORCH_CHECK(tokens64 <= INT32_MAX && hidden64 <= INT32_MAX &&
                  topk64 <= INT32_MAX && experts64 <= INT32_MAX &&
                  gate_up64 <= INT32_MAX && intermediate64 <= INT32_MAX,
              "CPU MoE dimensions exceed the kernel range");

  const int tokens = static_cast<int>(tokens64);
  const int hidden = static_cast<int>(hidden64);
  const int topk = static_cast<int>(topk64);
  const int experts = static_cast<int>(experts64);
  const int gate_up = static_cast<int>(gate_up64);
  const int intermediate = static_cast<int>(intermediate64);
  const int routes = tokens * topk;
  const int64_t validation_ns = NowNs() - total_started;

  const int64_t output_init_started = NowNs();
  at::Tensor output = at::empty_like(hidden_states);
  at::Tensor expert_input =
      at::empty({routes, hidden}, hidden_states.options().dtype(at::kFloat));
  at::Tensor gate_up_output =
      at::empty({routes, gate_up}, hidden_states.options().dtype(at::kFloat));
  at::Tensor intermediate_output =
      at::empty({routes, intermediate},
                hidden_states.options().dtype(at::kFloat));
  at::Tensor expert_output =
      at::empty({routes, hidden}, hidden_states.options().dtype(at::kFloat));
  const int workspace_width = std::max(hidden, intermediate);
  at::Tensor workspace = at::empty(
      {routes, workspace_width}, hidden_states.options().dtype(at::kFloat));
  const int64_t output_init_ns = NowNs() - output_init_started;

  const int64_t dispatch_started = NowNs();
  const int64_t* ids = topk_ids.data_ptr<int64_t>();
  std::vector<int> counts(experts, 0);
  for (int slot = 0; slot < routes; ++slot) {
    TORCH_CHECK(ids[slot] >= 0 && ids[slot] < experts,
                "topk_ids must be in [0,", experts, "), got ", ids[slot]);
    ++counts[ids[slot]];
  }
  std::vector<int> offsets(experts + 1, 0);
  std::vector<std::vector<int>> node_experts(topology.NodeCount());
  for (int expert = 0; expert < experts; ++expert) {
    offsets[expert + 1] = offsets[expert] + counts[expert];
    if (counts[expert] != 0) {
      node_experts[expert % topology.NodeCount()].push_back(expert);
    }
  }
  std::vector<int> cursors(offsets.begin(), offsets.end() - 1);
  std::vector<int> sorted_slots(routes);
  std::vector<int> slot_to_sorted(routes);
  for (int slot = 0; slot < routes; ++slot) {
    const int position = cursors[ids[slot]]++;
    sorted_slots[position] = slot;
    slot_to_sorted[slot] = position;
  }
  const bool prefill = tokens > 1;
  const std::vector<NodeExecutionPlan> plans = BuildExecutionPlans(
      node_experts, counts, topology, prefill, hidden, intermediate);
  std::vector<int> active_threads_per_node(topology.NodeCount(), 0);
  std::vector<int> active_thread_offsets(topology.NodeCount() + 1, 0);
  for (int node = 0; node < topology.NodeCount(); ++node) {
    active_threads_per_node[node] = plans[node].active_threads;
    active_thread_offsets[node + 1] =
        active_thread_offsets[node] + plans[node].active_threads;
  }
  const int active_worker_count = active_thread_offsets.back();
  const int64_t dispatch_ns = NowNs() - dispatch_started;

  const int64_t gather_started = NowNs();
  float* input_ptr = expert_input.data_ptr<float>();
  if (hidden_states.scalar_type() == at::kFloat) {
    const float* source = hidden_states.data_ptr<float>();
    for (int position = 0; position < routes; ++position) {
      const int token = sorted_slots[position] / topk;
      std::copy(source + static_cast<std::size_t>(token) * hidden,
                source + static_cast<std::size_t>(token + 1) * hidden,
                input_ptr + static_cast<std::size_t>(position) * hidden);
    }
  } else {
    const c10::BFloat16* source = hidden_states.data_ptr<c10::BFloat16>();
    for (int position = 0; position < routes; ++position) {
      const int token = sorted_slots[position] / topk;
      float* destination =
          input_ptr + static_cast<std::size_t>(position) * hidden;
      const c10::BFloat16* token_source =
          source + static_cast<std::size_t>(token) * hidden;
      for (int column = 0; column < hidden; ++column) {
        destination[column] = static_cast<float>(token_source[column]);
      }
    }
  }
  const int64_t gather_ns = NowNs() - gather_started;

  const float* packed_w13_ptr = packed_w13.data_ptr<float>();
  const float* packed_w2_ptr = packed_w2.data_ptr<float>();
  const std::size_t w13_expert_stride =
      static_cast<std::size_t>(gate_up) * hidden;
  const std::size_t w2_expert_stride =
      static_cast<std::size_t>(hidden) * intermediate;
  float* gate_up_ptr = gate_up_output.data_ptr<float>();
  float* intermediate_ptr = intermediate_output.data_ptr<float>();
  float* expert_output_ptr = expert_output.data_ptr<float>();
  float* workspace_ptr = workspace.data_ptr<float>();
  auto expert_barriers = std::make_unique<TeamBarrier[]>(experts);
  auto node_barriers =
      std::make_unique<TeamBarrier[]>(topology.NodeCount());
  auto next_pack_w13 =
      std::make_unique<std::atomic<int>[]>(topology.NodeCount());
  auto next_w13 =
      std::make_unique<std::atomic<int>[]>(topology.NodeCount());
  auto next_activation =
      std::make_unique<std::atomic<int>[]>(topology.NodeCount());
  auto next_pack_w2 =
      std::make_unique<std::atomic<int>[]>(topology.NodeCount());
  auto next_w2 =
      std::make_unique<std::atomic<int>[]>(topology.NodeCount());
  for (int node = 0; node < topology.NodeCount(); ++node) {
    next_pack_w13[node].store(0, std::memory_order_relaxed);
    next_w13[node].store(0, std::memory_order_relaxed);
    next_activation[node].store(0, std::memory_order_relaxed);
    next_pack_w2[node].store(0, std::memory_order_relaxed);
    next_w2[node].store(0, std::memory_order_relaxed);
  }
  const std::size_t duration_elements =
      collect_metrics
          ? static_cast<std::size_t>(experts) * topology.ThreadCount()
          : 0;
  std::vector<int64_t> w13_durations(duration_elements, 0);
  std::vector<int64_t> activation_durations(duration_elements, 0);
  std::vector<int64_t> w2_durations(duration_elements, 0);
  std::vector<int64_t> worker_durations(
      collect_metrics ? topology.ThreadCount() : 0, 0);
  std::vector<int64_t> prefill_w13_node_durations(
      collect_metrics ? topology.NodeCount() : 0, 0);
  std::vector<int64_t> prefill_activation_node_durations(
      collect_metrics ? topology.NodeCount() : 0, 0);
  std::vector<int64_t> prefill_w2_node_durations(
      collect_metrics ? topology.NodeCount() : 0, 0);

  float* float_output = hidden_states.scalar_type() == at::kFloat
                            ? output.data_ptr<float>()
                            : nullptr;
  c10::BFloat16* bf16_output =
      hidden_states.scalar_type() == at::kBFloat16
          ? output.data_ptr<c10::BFloat16>()
          : nullptr;
  const float* routing_weights = topk_weights.data_ptr<float>();
  auto reduce_token = [&](int token) {
    for (int column = 0; column < hidden; ++column) {
      float sum = 0.0F;
      for (int slot_in_token = 0; slot_in_token < topk; ++slot_in_token) {
        const int slot = token * topk + slot_in_token;
        const int position = slot_to_sorted[slot];
        sum += expert_output_ptr[static_cast<std::size_t>(position) * hidden +
                                 column] *
               routing_weights[slot];
      }
      const int output_index = token * hidden + column;
      if (float_output != nullptr) {
        float_output[output_index] = sum;
      } else {
        bf16_output[output_index] = c10::BFloat16(sum);
      }
    }
  };

  auto run_expert = [&](int expert, int team_rank, int team_size,
                        int thread) {
    const int begin = offsets[expert];
    const int expert_routes = counts[expert];
    float* expert_workspace =
        workspace_ptr + static_cast<std::size_t>(begin) * workspace_width;
    const std::size_t workspace_elements =
        static_cast<std::size_t>(expert_routes) * workspace_width;
    TeamBarrier* expert_barrier = &expert_barriers[expert];
    const std::size_t duration_index =
        static_cast<std::size_t>(expert) * topology.ThreadCount() + thread;

    int64_t phase_started = collect_metrics ? NowNs() : 0;
    RunCooperativeGemm(
        input_ptr + static_cast<std::size_t>(begin) * hidden,
        packed_w13_ptr +
            static_cast<std::size_t>(expert) * w13_expert_stride,
        gate_up_ptr + static_cast<std::size_t>(begin) * gate_up,
        expert_workspace, workspace_elements, expert_routes, gate_up,
        hidden, team_rank, team_size, expert_barrier);
    expert_barrier->Wait(team_size);
    if (collect_metrics) {
      w13_durations[duration_index] = NowNs() - phase_started;
      phase_started = NowNs();
    }

    const int activation_elements = expert_routes * intermediate;
    for (int index = team_rank; index < activation_elements;
         index += team_size) {
      const int row = begin + index / intermediate;
      const int column = index % intermediate;
      const float* gate_up_row =
          gate_up_ptr + static_cast<std::size_t>(row) * gate_up;
      const float gate = gate_up_row[column];
      const float up = gate_up_row[intermediate + column];
      intermediate_ptr[static_cast<std::size_t>(row) * intermediate +
                       column] = gate / (1.0F + std::exp(-gate)) * up;
    }
    expert_barrier->Wait(team_size);
    if (collect_metrics) {
      activation_durations[duration_index] = NowNs() - phase_started;
      phase_started = NowNs();
    }

    RunCooperativeGemm(
        intermediate_ptr + static_cast<std::size_t>(begin) * intermediate,
        packed_w2_ptr + static_cast<std::size_t>(expert) * w2_expert_stride,
        expert_output_ptr + static_cast<std::size_t>(begin) * hidden,
        expert_workspace, workspace_elements, expert_routes, hidden,
        intermediate, team_rank, team_size, expert_barrier);
    if (collect_metrics) {
      w2_durations[duration_index] = NowNs() - phase_started;
    }
  };

  TeamBarrier active_worker_barrier;
  int64_t reduction_started = 0;
  int64_t reduction_ns = 0;
  const int64_t experts_started = NowNs();
  executor.Run(active_threads_per_node, [&](int thread) {
    const int64_t worker_started = collect_metrics ? NowNs() : 0;
    const int node = topology.thread_nodes[thread];
    const int local_rank = topology.thread_local_ranks[thread];
    const NodeExecutionPlan& plan = plans[node];
    if (plan.dynamic_queue) {
      auto run_phase = [&](std::atomic<int>& next_task, int task_count,
                           auto&& task, int64_t* node_duration,
                           bool accumulate_duration) {
        int64_t phase_started = 0;
        if (node_duration != nullptr) {
          phase_started = NowNs();
        }
        node_barriers[node].Wait(plan.active_threads);
        while (true) {
          const int task_index =
              next_task.fetch_add(1, std::memory_order_relaxed);
          if (task_index >= task_count) {
            break;
          }
          task(task_index);
        }
        node_barriers[node].Wait(plan.active_threads);
        if (node_duration != nullptr) {
          const int64_t elapsed = NowNs() - phase_started;
          if (accumulate_duration) {
            *node_duration += elapsed;
          } else {
            *node_duration = elapsed;
          }
        }
      };

      qwen3_moe_gemm::GemmConfig task_config;
      task_config.threads = 1;
      const int expert_count = static_cast<int>(plan.experts.size());
      int64_t* w13_node_duration =
          collect_metrics && local_rank == 0
              ? &prefill_w13_node_durations[node]
              : nullptr;
      int64_t* activation_node_duration =
          collect_metrics && local_rank == 0
              ? &prefill_activation_node_durations[node]
              : nullptr;
      int64_t* w2_node_duration =
          collect_metrics && local_rank == 0
              ? &prefill_w2_node_durations[node]
              : nullptr;

      const int w13_shards = plan.w13_projection_shards;
      run_phase(
          next_pack_w13[node], expert_count * w13_shards,
          [&](int task_index) {
            const int expert_index = task_index / w13_shards;
            const int shard = task_index % w13_shards;
            const int expert = plan.experts[expert_index];
            const int begin = offsets[expert];
            qwen3_moe_gemm::PackInputThread(
                input_ptr + static_cast<std::size_t>(begin) * hidden,
                workspace_ptr +
                    static_cast<std::size_t>(begin) * workspace_width,
                counts[expert], hidden, shard, w13_shards, task_config);
          },
          w13_node_duration, false);
      run_phase(
          next_w13[node], expert_count * 2 * w13_shards,
          [&](int task_index) {
            const int tasks_per_expert = 2 * w13_shards;
            const int expert_index = task_index / tasks_per_expert;
            const int projection_task = task_index % tasks_per_expert;
            const int projection = projection_task / w13_shards;
            const int shard = projection_task % w13_shards;
            const int expert = plan.experts[expert_index];
            const int begin = offsets[expert];
            auto [range_begin, range_end] =
                ProjectionRange(intermediate, shard, w13_shards);
            range_begin += projection * intermediate;
            range_end += projection * intermediate;
            qwen3_moe_gemm::PackedGemmOutputRange(
                workspace_ptr +
                    static_cast<std::size_t>(begin) * workspace_width,
                packed_w13_ptr +
                    static_cast<std::size_t>(expert) * w13_expert_stride,
                gate_up_ptr + static_cast<std::size_t>(begin) * gate_up,
                counts[expert], gate_up, hidden, range_begin, range_end,
                task_config);
          },
          w13_node_duration, true);
      run_phase(
          next_activation[node], expert_count * w13_shards,
          [&](int task_index) {
            const int expert_index = task_index / w13_shards;
            const int shard = task_index % w13_shards;
            const int expert = plan.experts[expert_index];
            const int begin = offsets[expert];
            const int expert_routes = counts[expert];
            const auto [range_begin, range_end] =
                ProjectionRange(intermediate, shard, w13_shards);
            for (int row_offset = 0; row_offset < expert_routes;
                 ++row_offset) {
              const int row = begin + row_offset;
              const float* gate_up_row =
                  gate_up_ptr + static_cast<std::size_t>(row) * gate_up;
              float* intermediate_row =
                  intermediate_ptr +
                  static_cast<std::size_t>(row) * intermediate;
              for (int column = range_begin; column < range_end; ++column) {
                const float gate = gate_up_row[column];
                const float up = gate_up_row[intermediate + column];
                intermediate_row[column] =
                    gate / (1.0F + std::exp(-gate)) * up;
              }
            }
          },
          activation_node_duration, false);

      const int w2_shards = plan.w2_projection_shards;
      run_phase(
          next_pack_w2[node], expert_count * w2_shards,
          [&](int task_index) {
            const int expert_index = task_index / w2_shards;
            const int shard = task_index % w2_shards;
            const int expert = plan.experts[expert_index];
            const int begin = offsets[expert];
            qwen3_moe_gemm::PackInputThread(
                intermediate_ptr +
                    static_cast<std::size_t>(begin) * intermediate,
                workspace_ptr +
                    static_cast<std::size_t>(begin) * workspace_width,
                counts[expert], intermediate, shard, w2_shards, task_config);
          },
          w2_node_duration, false);
      run_phase(
          next_w2[node], expert_count * w2_shards,
          [&](int task_index) {
            const int expert_index = task_index / w2_shards;
            const int shard = task_index % w2_shards;
            const int expert = plan.experts[expert_index];
            const int begin = offsets[expert];
            const auto [range_begin, range_end] =
                ProjectionRange(hidden, shard, w2_shards);
            qwen3_moe_gemm::PackedGemmOutputRange(
                workspace_ptr +
                    static_cast<std::size_t>(begin) * workspace_width,
                packed_w2_ptr +
                    static_cast<std::size_t>(expert) * w2_expert_stride,
                expert_output_ptr +
                    static_cast<std::size_t>(begin) * hidden,
                counts[expert], hidden, intermediate, range_begin, range_end,
                task_config);
          },
          w2_node_duration, true);

      const int active_rank = active_thread_offsets[node] + local_rank;
      active_worker_barrier.Wait(active_worker_count);
      if (active_rank == 0) {
        reduction_started = NowNs();
      }
      active_worker_barrier.Wait(active_worker_count);
      for (int token = active_rank; token < tokens;
           token += active_worker_count) {
        reduce_token(token);
      }
      active_worker_barrier.Wait(active_worker_count);
      if (active_rank == 0) {
        reduction_ns = NowNs() - reduction_started;
      }
    } else {
      for (int wave = 0; wave < plan.WaveCount(); ++wave) {
        const int team_index = local_rank / plan.team_size;
        const int expert_index =
            wave * plan.experts_per_wave + team_index;
        if (team_index < plan.experts_per_wave &&
            expert_index < static_cast<int>(plan.experts.size())) {
          run_expert(plan.experts[expert_index],
                     local_rank % plan.team_size, plan.team_size, thread);
        }
        node_barriers[node].Wait(plan.active_threads);
      }
    }
    if (collect_metrics) {
      worker_durations[thread] = NowNs() - worker_started;
    }
  });
  const int64_t executor_wall_ns = NowNs() - experts_started;
  const int64_t expert_wall_ns =
      prefill ? std::max<int64_t>(0, executor_wall_ns - reduction_ns)
              : executor_wall_ns;

  if (!prefill) {
    reduction_started = NowNs();
    for (int token = 0; token < tokens; ++token) {
      reduce_token(token);
    }
    reduction_ns = NowNs() - reduction_started;
  }

  const int64_t total_ns = NowNs() - total_started;
  const int64_t attributed_wall_ns = validation_ns + output_init_ns +
                                     dispatch_ns + gather_ns + expert_wall_ns +
                                     reduction_ns;
  int64_t w13_work_ns = 0;
  int64_t activation_work_ns = 0;
  int64_t w2_work_ns = 0;
  if (collect_metrics) {
    if (prefill) {
      w13_work_ns = *std::max_element(prefill_w13_node_durations.begin(),
                                      prefill_w13_node_durations.end());
      activation_work_ns =
          *std::max_element(prefill_activation_node_durations.begin(),
                            prefill_activation_node_durations.end());
      w2_work_ns = *std::max_element(prefill_w2_node_durations.begin(),
                                     prefill_w2_node_durations.end());
    } else {
      for (int expert = 0; expert < experts; ++expert) {
        if (counts[expert] == 0) {
          continue;
        }
        w13_work_ns += MaxExpertThreadDuration(
            w13_durations, expert, topology.ThreadCount());
        activation_work_ns += MaxExpertThreadDuration(
            activation_durations, expert, topology.ThreadCount());
        w2_work_ns += MaxExpertThreadDuration(
            w2_durations, expert, topology.ThreadCount());
      }
    }
  }
  const int64_t expert_work_ns =
      w13_work_ns + activation_work_ns + w2_work_ns;
  std::vector<int64_t> timings(kTimingCount, 0);
  timings[0] = validation_ns;
  timings[1] = output_init_ns;
  timings[2] = dispatch_ns;
  timings[3] = gather_ns;
  if (expert_work_ns > 0) {
    const long double wall_scale =
        static_cast<long double>(expert_wall_ns) /
        static_cast<long double>(expert_work_ns);
    timings[5] = static_cast<int64_t>(
        std::llround(wall_scale * static_cast<long double>(w13_work_ns)));
    timings[6] = static_cast<int64_t>(std::llround(
        wall_scale * static_cast<long double>(activation_work_ns)));
    timings[8] = expert_wall_ns - timings[5] - timings[6];
  }
  timings[9] = reduction_ns;
  timings[11] = std::max<int64_t>(0, total_ns - attributed_wall_ns);
  timings[12] = total_ns;
  return {
      output,
      MakeTimings(timings, collect_metrics),
      MakeNodeMetrics(plans, counts, topology, worker_durations,
                      collect_metrics),
  };
}

}  // namespace vllm_ascend::cpu_moe

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
  ops.def(
      "cpu_moe_init_persistent_numa_executor(Tensor anchor, int[] cpu_ids, "
      "int[] node_offsets) -> Tensor");
  ops.def(
      "cpu_moe_packed_forward_numa_phased(Tensor hidden_states, "
      "Tensor topk_ids, Tensor topk_weights, Tensor packed_w13, "
      "Tensor packed_w2, int[] cpu_ids, int[] node_offsets, "
      "bool collect_metrics=False) -> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(_C_ascend, CPU, ops) {
  ops.impl("cpu_moe_init_persistent_numa_executor",
           &vllm_ascend::cpu_moe::InitializePersistentNumaExecutor);
  ops.impl("cpu_moe_packed_forward_numa_phased",
           &vllm_ascend::cpu_moe::PackedPersistentNumaFusedMoE);
}

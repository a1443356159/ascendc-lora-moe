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
#include <tuple>
#include <vector>

namespace vllm_ascend::cpu_moe {
namespace {

constexpr int kTimingCount = 13;
constexpr int kProjectionTaskColumns = 96;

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

int TaskCount(int width) {
  return (width + kProjectionTaskColumns - 1) /
         kProjectionTaskColumns;
}

std::pair<int, int> TaskRange(int width, int task) {
  const int begin = task * kProjectionTaskColumns;
  const int end = std::min(width, begin + kProjectionTaskColumns);
  TORCH_CHECK(begin < end && begin % qwen3_moe_gemm::kOutputBlock == 0 &&
                  end % qwen3_moe_gemm::kOutputBlock == 0,
              "NUMA-TP task range must be four-column aligned");
  return {begin, end};
}

}  // namespace

std::tuple<at::Tensor, at::Tensor> PackedNumaTpDecodeFusedMoE(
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
  auto next_w13 = std::make_unique<std::atomic<int>[]>(nodes);
  auto next_activation = std::make_unique<std::atomic<int>[]>(nodes);
  auto next_w2 = std::make_unique<std::atomic<int>[]>(nodes);
  for (int node = 0; node < nodes; ++node) {
    next_w13[node].store(0, std::memory_order_relaxed);
    next_activation[node].store(0, std::memory_order_relaxed);
    next_w2[node].store(0, std::memory_order_relaxed);
  }
  std::vector<int> active_threads(nodes);
  for (int node = 0; node < nodes; ++node) {
    active_threads[node] = topology.NodeThreads(node);
  }
  std::vector<int64_t> w13_node_ns(collect_metrics ? nodes : 0, 0);
  std::vector<int64_t> activation_node_ns(collect_metrics ? nodes : 0, 0);
  std::vector<int64_t> w2_node_ns(collect_metrics ? nodes : 0, 0);
  TeamBarrier global_barrier;
  const int active_worker_count = topology.ThreadCount();
  const int w13_shards = TaskCount(local_gate_up);
  const int activation_shards = TaskCount(local_intermediate);
  const int w2_shards = TaskCount(hidden);
  qwen3_moe_gemm::GemmConfig task_config;
  task_config.threads = 1;
  int64_t reduction_started = 0;
  int64_t reduction_ns = 0;

  const int64_t experts_started = NowNs();
  executor.Run(active_threads, [&](int thread) {
    const int node = topology.thread_nodes[thread];
    const int local_rank = topology.thread_local_ranks[thread];
    const int node_threads = topology.NodeThreads(node);
    auto run_phase = [&](std::atomic<int>& next_task, int task_count,
                         auto&& task, std::vector<int64_t>& durations) {
      node_barriers[node].Wait(node_threads);
      const int64_t started = collect_metrics && local_rank == 0 ? NowNs() : 0;
      while (true) {
        const int index = next_task.fetch_add(1, std::memory_order_relaxed);
        if (index >= task_count) {
          break;
        }
        task(index);
      }
      node_barriers[node].Wait(node_threads);
      if (collect_metrics && local_rank == 0) {
        durations[node] = NowNs() - started;
      }
    };

    run_phase(
        next_w13[node], topk * w13_shards,
        [&](int task_index) {
          const int slot = task_index / w13_shards;
          const int shard = task_index % w13_shards;
          const int expert = static_cast<int>(ids[slot]);
          const auto [begin, end] = TaskRange(local_gate_up, shard);
          qwen3_moe_gemm::GemvOutputRange(
              input_ptr,
              w13_ptr + static_cast<std::size_t>(node) * w13_node_stride +
                  static_cast<std::size_t>(expert) * w13_expert_stride,
              gate_up_ptr +
                  (static_cast<std::size_t>(node) * topk + slot) *
                      local_gate_up,
              local_gate_up, hidden, begin, end, task_config);
        },
        w13_node_ns);

    run_phase(
        next_activation[node], topk * activation_shards,
        [&](int task_index) {
          const int slot = task_index / activation_shards;
          const int shard = task_index % activation_shards;
          const auto [begin, end] = TaskRange(local_intermediate, shard);
          const float* gate_up_row =
              gate_up_ptr +
              (static_cast<std::size_t>(node) * topk + slot) * local_gate_up;
          float* intermediate_row =
              intermediate_ptr +
              (static_cast<std::size_t>(node) * topk + slot) *
                  local_intermediate;
          for (int column = begin; column < end; ++column) {
            const float gate = gate_up_row[column];
            const float up = gate_up_row[local_intermediate + column];
            intermediate_row[column] =
                gate / (1.0F + std::exp(-gate)) * up;
          }
        },
        activation_node_ns);

    run_phase(
        next_w2[node], topk * w2_shards,
        [&](int task_index) {
          const int slot = task_index / w2_shards;
          const int shard = task_index % w2_shards;
          const int expert = static_cast<int>(ids[slot]);
          const auto [begin, end] = TaskRange(hidden, shard);
          qwen3_moe_gemm::GemvOutputRange(
              intermediate_ptr +
                  (static_cast<std::size_t>(node) * topk + slot) *
                      local_intermediate,
              w2_ptr + static_cast<std::size_t>(node) * w2_node_stride +
                  static_cast<std::size_t>(expert) * w2_expert_stride,
              partial_ptr +
                  (static_cast<std::size_t>(node) * topk + slot) * hidden,
              hidden, local_intermediate, begin, end, task_config);
        },
        w2_node_ns);

    global_barrier.Wait(active_worker_count);
    if (thread == 0) {
      reduction_started = NowNs();
    }
    global_barrier.Wait(active_worker_count);
    const float* routing_weights = topk_weights.data_ptr<float>();
    for (int column = thread; column < hidden;
         column += active_worker_count) {
      float sum = 0.0F;
      for (int node_index = 0; node_index < nodes; ++node_index) {
        for (int slot = 0; slot < topk; ++slot) {
          sum += partial_ptr[
                     (static_cast<std::size_t>(node_index) * topk + slot) *
                         hidden +
                     column] *
                 routing_weights[slot];
        }
      }
      if (hidden_states.scalar_type() == at::kFloat) {
        output.data_ptr<float>()[column] = sum;
      } else {
        output.data_ptr<c10::BFloat16>()[column] = c10::BFloat16(sum);
      }
    }
    global_barrier.Wait(active_worker_count);
    if (thread == 0) {
      reduction_ns = NowNs() - reduction_started;
    }
  });
  const int64_t executor_ns = NowNs() - experts_started;

  std::vector<int64_t> timings(kTimingCount, 0);
  if (collect_metrics) {
    const int64_t w13_ns =
        *std::max_element(w13_node_ns.begin(), w13_node_ns.end());
    const int64_t activation_ns = *std::max_element(
        activation_node_ns.begin(), activation_node_ns.end());
    const int64_t w2_ns =
        *std::max_element(w2_node_ns.begin(), w2_node_ns.end());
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
  return {output, MakeTimings(timings, collect_metrics)};
}

}  // namespace vllm_ascend::cpu_moe

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
  ops.def(
      "cpu_moe_packed_forward_numa_tp_decode(Tensor hidden_states, "
      "Tensor topk_ids, Tensor topk_weights, Tensor packed_w13, "
      "Tensor packed_w2, int[] cpu_ids, int[] node_offsets, "
      "bool collect_metrics=False) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(_C_ascend, CPU, ops) {
  ops.impl("cpu_moe_packed_forward_numa_tp_decode",
           &vllm_ascend::cpu_moe::PackedNumaTpDecodeFusedMoE);
}

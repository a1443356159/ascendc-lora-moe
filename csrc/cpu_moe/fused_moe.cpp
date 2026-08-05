/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

#include "packed_gemm.h"

#include <ATen/ATen.h>
#include <c10/util/BFloat16.h>
#include <omp.h>
#include <torch/library.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

namespace vllm_ascend::cpu_moe {
namespace {

constexpr int kTimingCount = 13;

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

}  // namespace

std::tuple<at::Tensor, at::Tensor> PackedFusedMoE(
    const at::Tensor& hidden_states, const at::Tensor& topk_ids,
    const at::Tensor& topk_weights, const at::Tensor& packed_w13,
    const at::Tensor& packed_w2, int64_t threads, bool collect_metrics) {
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
  TORCH_CHECK(hidden_states.dim() == 2, "hidden_states must have shape [T,H]");
  TORCH_CHECK(topk_ids.dim() == 2 && topk_weights.sizes() == topk_ids.sizes(),
              "topk_ids and topk_weights must have matching [T,K] shapes");
  TORCH_CHECK(topk_ids.size(0) == hidden_states.size(0),
              "routing token count must match hidden_states");
  TORCH_CHECK(packed_w13.dim() == 4 && packed_w2.dim() == 4,
              "packed weights must have shapes [E,N/4,K,4]");
  TORCH_CHECK(packed_w13.size(3) == qwen3_moe_gemm::kOutputBlock &&
                  packed_w2.size(3) == qwen3_moe_gemm::kOutputBlock,
              "packed weight vector width must be four");
  TORCH_CHECK(threads > 0 && threads <= 256,
              "threads must be in [1,256], got ", threads);

  const int64_t tokens64 = hidden_states.size(0);
  const int64_t hidden64 = hidden_states.size(1);
  const int64_t topk64 = topk_ids.size(1);
  const int64_t experts64 = packed_w13.size(0);
  const int64_t gate_up64 = packed_w13.size(1) * 4;
  TORCH_CHECK(tokens64 > 0 && hidden64 > 0 && topk64 > 0 && experts64 > 0,
              "CPU MoE dimensions must be positive");
  TORCH_CHECK(gate_up64 % 2 == 0, "W13 output dimension must be even");
  const int64_t intermediate64 = gate_up64 / 2;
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
  const int thread_count = static_cast<int>(threads);
  const int64_t validation_ns = NowNs() - total_started;

  const int64_t output_init_started = NowNs();
  at::Tensor output = at::empty_like(hidden_states);
  at::Tensor expert_input =
      at::empty({routes, hidden}, hidden_states.options().dtype(at::kFloat));
  at::Tensor gate_up_output =
      at::empty({routes, gate_up}, hidden_states.options().dtype(at::kFloat));
  at::Tensor intermediate_output =
      at::empty({routes, intermediate}, hidden_states.options().dtype(at::kFloat));
  at::Tensor expert_output =
      at::empty({routes, hidden}, hidden_states.options().dtype(at::kFloat));
  const int workspace_width = std::max(hidden, intermediate);
  at::Tensor workspace =
      at::empty({routes, workspace_width}, hidden_states.options().dtype(at::kFloat));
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
  std::vector<int> active_experts;
  active_experts.reserve(experts);
  for (int expert = 0; expert < experts; ++expert) {
    offsets[expert + 1] = offsets[expert] + counts[expert];
    if (counts[expert] != 0) {
      active_experts.push_back(expert);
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
  const int64_t dispatch_ns = NowNs() - dispatch_started;

  const float* packed_w13_ptr = packed_w13.data_ptr<float>();
  const float* packed_w2_ptr = packed_w2.data_ptr<float>();
  const std::size_t w13_expert_stride =
      static_cast<std::size_t>(gate_up) * hidden;
  const std::size_t w2_expert_stride =
      static_cast<std::size_t>(hidden) * intermediate;
  float* input_ptr = expert_input.data_ptr<float>();
  float* gate_up_ptr = gate_up_output.data_ptr<float>();
  float* intermediate_ptr = intermediate_output.data_ptr<float>();
  float* expert_output_ptr = expert_output.data_ptr<float>();
  float* workspace_ptr = workspace.data_ptr<float>();
  float* float_output =
      hidden_states.scalar_type() == at::kFloat ? output.data_ptr<float>() : nullptr;
  c10::BFloat16* bf16_output = hidden_states.scalar_type() == at::kBFloat16
                                   ? output.data_ptr<c10::BFloat16>()
                                   : nullptr;
  const float* routing_weights = topk_weights.data_ptr<float>();
  int64_t gather_finished_ns = 0;
  int64_t experts_finished_ns = 0;
  int64_t w13_work_ns = 0;
  int64_t activation_work_ns = 0;
  int64_t w2_work_ns = 0;
  const int64_t parallel_started = NowNs();

#pragma omp parallel num_threads(thread_count)
  {
#pragma omp for schedule(static)
    for (int position = 0; position < routes; ++position) {
      const int token = sorted_slots[position] / topk;
      float* destination = input_ptr + static_cast<std::size_t>(position) * hidden;
      if (hidden_states.scalar_type() == at::kFloat) {
        const float* source = hidden_states.data_ptr<float>() +
                              static_cast<std::size_t>(token) * hidden;
        std::copy(source, source + hidden, destination);
      } else {
        const c10::BFloat16* source = hidden_states.data_ptr<c10::BFloat16>() +
                                     static_cast<std::size_t>(token) * hidden;
        for (int column = 0; column < hidden; ++column) {
          destination[column] = static_cast<float>(source[column]);
        }
      }
    }

#pragma omp single
    { gather_finished_ns = NowNs(); }

#pragma omp for schedule(dynamic, 1) reduction(+ : w13_work_ns, activation_work_ns, w2_work_ns)
    for (int active_index = 0;
         active_index < static_cast<int>(active_experts.size());
         ++active_index) {
      const int expert = active_experts[active_index];
      const int begin = offsets[expert];
      const int expert_routes = offsets[expert + 1] - begin;
      qwen3_moe_gemm::GemmConfig config;
      config.threads = 1;
      float* expert_workspace =
          workspace_ptr + static_cast<std::size_t>(begin) * workspace_width;
      const std::size_t workspace_elements =
          static_cast<std::size_t>(expert_routes) * workspace_width;

      int64_t started = NowNs();
      qwen3_moe_gemm::GemmSerial(
          input_ptr + static_cast<std::size_t>(begin) * hidden,
          packed_w13_ptr + static_cast<std::size_t>(expert) * w13_expert_stride,
          gate_up_ptr + static_cast<std::size_t>(begin) * gate_up,
          expert_workspace, workspace_elements, expert_routes, gate_up, hidden,
          config);
      w13_work_ns += NowNs() - started;

      started = NowNs();
      for (int row = begin; row < begin + expert_routes; ++row) {
        const float* gate_up_row =
            gate_up_ptr + static_cast<std::size_t>(row) * gate_up;
        float* activated =
            intermediate_ptr + static_cast<std::size_t>(row) * intermediate;
        for (int column = 0; column < intermediate; ++column) {
          const float gate = gate_up_row[column];
          const float up = gate_up_row[intermediate + column];
          activated[column] = gate / (1.0F + std::exp(-gate)) * up;
        }
      }
      activation_work_ns += NowNs() - started;

      started = NowNs();
      qwen3_moe_gemm::GemmSerial(
          intermediate_ptr + static_cast<std::size_t>(begin) * intermediate,
          packed_w2_ptr + static_cast<std::size_t>(expert) * w2_expert_stride,
          expert_output_ptr + static_cast<std::size_t>(begin) * hidden,
          expert_workspace, workspace_elements, expert_routes, hidden,
          intermediate, config);
      w2_work_ns += NowNs() - started;
    }

#pragma omp single
    { experts_finished_ns = NowNs(); }

#pragma omp for schedule(static)
    for (int token = 0; token < tokens; ++token) {
      for (int column = 0; column < hidden; ++column) {
        float sum = 0.0F;
        for (int slot_in_token = 0; slot_in_token < topk; ++slot_in_token) {
          const int slot = token * topk + slot_in_token;
          const int position = slot_to_sorted[slot];
          sum += expert_output_ptr[static_cast<std::size_t>(position) * hidden +
                                   column] *
                 routing_weights[slot];
        }
        if (float_output != nullptr) {
          float_output[static_cast<std::size_t>(token) * hidden + column] = sum;
        } else {
          bf16_output[static_cast<std::size_t>(token) * hidden + column] =
              c10::BFloat16(sum);
        }
      }
    }
  }

  const int64_t total_ns = NowNs() - total_started;
  const int64_t gather_ns = gather_finished_ns - parallel_started;
  const int64_t expert_wall_ns = experts_finished_ns - gather_finished_ns;
  const int64_t reduction_ns = total_started + total_ns - experts_finished_ns;
  const int64_t attributed_wall_ns = validation_ns + output_init_ns +
                                     dispatch_ns + gather_ns + expert_wall_ns +
                                     reduction_ns;
  std::vector<int64_t> timings(kTimingCount, 0);
  timings[0] = validation_ns;
  timings[1] = output_init_ns;
  timings[2] = dispatch_ns;
  timings[3] = gather_ns;
  const int64_t expert_work_ns =
      w13_work_ns + activation_work_ns + w2_work_ns;
  if (expert_work_ns > 0) {
    timings[5] = expert_wall_ns * w13_work_ns / expert_work_ns;
    timings[6] = expert_wall_ns * activation_work_ns / expert_work_ns;
    timings[8] = expert_wall_ns - timings[5] - timings[6];
  }
  timings[9] = reduction_ns;
  timings[11] = std::max<int64_t>(0, total_ns - attributed_wall_ns);
  timings[12] = total_ns;
  return {output, MakeTimings(timings, collect_metrics)};
}

}  // namespace vllm_ascend::cpu_moe

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
  ops.def(
      "cpu_moe_packed_forward(Tensor hidden_states, Tensor topk_ids, "
      "Tensor topk_weights, Tensor packed_w13, Tensor packed_w2, int threads, "
      "bool collect_metrics=False) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(_C_ascend, CPU, ops) {
  ops.impl("cpu_moe_packed_forward", &vllm_ascend::cpu_moe::PackedFusedMoE);
}

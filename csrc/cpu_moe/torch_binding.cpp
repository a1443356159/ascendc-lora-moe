/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

#include "numa_utils.h"
#include "packed_gemm.h"

#include <ATen/ATen.h>
#include <omp.h>
#include <pybind11/pybind11.h>
#include <torch/library.h>

#include <atomic>
#include <cstdint>
#include <vector>

namespace vllm_ascend::cpu_moe {
namespace {

void CheckCpuFloatContiguous(const at::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.device().is_cpu(), name, " must be a CPU tensor");
  TORCH_CHECK(tensor.scalar_type() == at::kFloat, name, " must use float32");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void CheckThreads(int64_t threads) {
  TORCH_CHECK(threads > 0, "threads must be positive, got ", threads);
  TORCH_CHECK(threads <= 256, "threads must not exceed 256, got ", threads);
}

}  // namespace

at::Tensor PackWeight(const at::Tensor& weight, int64_t threads) {
  CheckCpuFloatContiguous(weight, "weight");
  CheckThreads(threads);
  TORCH_CHECK(weight.dim() == 2 || weight.dim() == 3,
              "weight must have shape [N,K] or [E,N,K], got ",
              weight.sizes());

  const bool has_experts = weight.dim() == 3;
  const int64_t experts = has_experts ? weight.size(0) : 1;
  const int64_t n = has_experts ? weight.size(1) : weight.size(0);
  const int64_t k = has_experts ? weight.size(2) : weight.size(1);
  TORCH_CHECK(experts > 0 && n > 0 && k > 0,
              "weight dimensions must be positive");
  TORCH_CHECK(n % qwen3_moe_gemm::kOutputBlock == 0,
              "weight output dimension must be divisible by four, got ", n);
  TORCH_CHECK(n <= INT32_MAX && k <= INT32_MAX,
              "weight dimensions exceed the packed kernel range");

  std::vector<int64_t> output_shape;
  if (has_experts) {
    output_shape = {experts, n / qwen3_moe_gemm::kOutputBlock, k,
                    qwen3_moe_gemm::kOutputBlock};
  } else {
    output_shape = {n / qwen3_moe_gemm::kOutputBlock, k,
                    qwen3_moe_gemm::kOutputBlock};
  }
  at::Tensor packed = at::empty(output_shape, weight.options());
  const float* source = weight.data_ptr<float>();
  float* destination = packed.data_ptr<float>();
  const int64_t blocks_per_expert = n / qwen3_moe_gemm::kOutputBlock;
  const int64_t tasks = experts * blocks_per_expert;

#pragma omp parallel for num_threads(threads) schedule(static)
  for (int64_t task = 0; task < tasks; ++task) {
    const int64_t expert = task / blocks_per_expert;
    const int64_t block = task % blocks_per_expert;
    const float* expert_source = source + expert * n * k;
    float* block_destination =
        destination + (expert * blocks_per_expert + block) * k *
                          qwen3_moe_gemm::kOutputBlock;
    for (int64_t inner = 0; inner < k; ++inner) {
      for (int64_t lane = 0; lane < qwen3_moe_gemm::kOutputBlock; ++lane) {
        block_destination[inner * qwen3_moe_gemm::kOutputBlock + lane] =
            expert_source[(block * qwen3_moe_gemm::kOutputBlock + lane) * k +
                          inner];
      }
    }
  }
  return packed;
}

at::Tensor PackWeightNuma(const at::Tensor& weight,
                          at::IntArrayRef cpu_ids,
                          at::IntArrayRef node_offsets) {
  CheckCpuFloatContiguous(weight, "weight");
  TORCH_CHECK(weight.dim() == 3,
              "NUMA weight must have shape [E,N,K], got ", weight.sizes());
  const NumaThreadTopology topology =
      BuildNumaThreadTopology(cpu_ids.vec(), node_offsets.vec());
  const int64_t experts = weight.size(0);
  const int64_t n = weight.size(1);
  const int64_t k = weight.size(2);
  TORCH_CHECK(experts > 0 && n > 0 && k > 0,
              "weight dimensions must be positive");
  TORCH_CHECK(n % qwen3_moe_gemm::kOutputBlock == 0,
              "weight output dimension must be divisible by four, got ", n);
  TORCH_CHECK(experts <= INT32_MAX && n <= INT32_MAX && k <= INT32_MAX,
              "weight dimensions exceed the packed kernel range");

  const int64_t blocks_per_expert = n / qwen3_moe_gemm::kOutputBlock;
  at::Tensor packed = at::empty(
      {experts, blocks_per_expert, k, qwen3_moe_gemm::kOutputBlock},
      weight.options());
  DropPagesForFirstTouch(packed.data_ptr(), packed.nbytes());
  const float* source = weight.data_ptr<float>();
  float* destination = packed.data_ptr<float>();
  std::atomic<int> affinity_error{0};
  std::atomic<int> team_size_error{0};
  const int previous_dynamic = omp_get_dynamic();
  omp_set_dynamic(0);

#pragma omp parallel num_threads(topology.ThreadCount())
  {
    const int thread = omp_get_thread_num();
    if (omp_get_num_threads() != topology.ThreadCount()) {
      team_size_error.store(1, std::memory_order_relaxed);
    } else {
      cpu_set_t original_affinity;
      const int bind_error = BindCurrentThread(topology.cpu_ids[thread],
                                               &original_affinity);
      RecordFirstError(&affinity_error, bind_error);
      const int node = topology.thread_nodes[thread];
      const int local_rank = topology.thread_local_ranks[thread];
      const int node_threads = topology.NodeThreads(node);
      for (int64_t expert = node; expert < experts;
           expert += topology.NodeCount()) {
        const float* expert_source = source + expert * n * k;
        for (int64_t block = local_rank; block < blocks_per_expert;
             block += node_threads) {
          float* block_destination =
              destination + (expert * blocks_per_expert + block) * k *
                                qwen3_moe_gemm::kOutputBlock;
          for (int64_t inner = 0; inner < k; ++inner) {
            for (int64_t lane = 0; lane < qwen3_moe_gemm::kOutputBlock;
                 ++lane) {
              block_destination[inner * qwen3_moe_gemm::kOutputBlock + lane] =
                  expert_source[(block * qwen3_moe_gemm::kOutputBlock + lane) *
                                    k +
                                inner];
            }
          }
        }
      }
      if (bind_error == 0) {
        RecordFirstError(&affinity_error,
                         RestoreCurrentThread(original_affinity));
      }
    }
  }
  omp_set_dynamic(previous_dynamic);
  TORCH_CHECK(team_size_error.load() == 0,
              "OpenMP did not create the requested NUMA packing team");
  TORCH_CHECK(affinity_error.load() == 0,
              "Unable to bind/restore NUMA weight packing threads: errno=",
              affinity_error.load());
  return packed;
}

at::Tensor PackedGemm(const at::Tensor& input,
                      const at::Tensor& packed_weight, int64_t threads) {
  CheckCpuFloatContiguous(input, "input");
  CheckCpuFloatContiguous(packed_weight, "packed_weight");
  CheckThreads(threads);
  TORCH_CHECK(input.dim() == 2, "input must have shape [M,K], got ",
              input.sizes());
  TORCH_CHECK(packed_weight.dim() == 3,
              "packed_weight must have shape [N/4,K,4], got ",
              packed_weight.sizes());
  TORCH_CHECK(packed_weight.size(2) == qwen3_moe_gemm::kOutputBlock,
              "packed_weight last dimension must be four");
  TORCH_CHECK(input.size(1) == packed_weight.size(1),
              "input K and packed_weight K must match");

  const int64_t m = input.size(0);
  const int64_t k = input.size(1);
  const int64_t n = packed_weight.size(0) * qwen3_moe_gemm::kOutputBlock;
  TORCH_CHECK(m > 0 && n > 0 && k > 0, "M, N, and K must be positive");
  TORCH_CHECK(m <= INT32_MAX && n <= INT32_MAX && k <= INT32_MAX,
              "GEMM dimensions exceed the packed kernel range");

  qwen3_moe_gemm::GemmConfig config;
  config.threads = static_cast<int>(threads);
  at::Tensor output = at::empty({m, n}, input.options());
  at::Tensor workspace = at::empty({m, k}, input.options());
  qwen3_moe_gemm::Gemm(
      input.data_ptr<float>(), packed_weight.data_ptr<float>(),
      output.data_ptr<float>(), workspace.data_ptr<float>(),
      static_cast<std::size_t>(workspace.numel()), static_cast<int>(m),
      static_cast<int>(n), static_cast<int>(k), config);
  return output;
}

}  // namespace vllm_ascend::cpu_moe

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
  ops.def("cpu_moe_pack_weight(Tensor weight, int threads=1) -> Tensor");
  ops.def(
      "cpu_moe_pack_weight_numa(Tensor weight, int[] cpu_ids, "
      "int[] node_offsets) -> Tensor");
  ops.def(
      "cpu_moe_packed_gemm(Tensor input, Tensor packed_weight, int threads=1) "
      "-> Tensor");
}

TORCH_LIBRARY_IMPL(_C_ascend, CPU, ops) {
  ops.impl("cpu_moe_pack_weight", &vllm_ascend::cpu_moe::PackWeight);
  ops.impl("cpu_moe_pack_weight_numa",
           &vllm_ascend::cpu_moe::PackWeightNuma);
  ops.impl("cpu_moe_packed_gemm", &vllm_ascend::cpu_moe::PackedGemm);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.doc() = "Packed AArch64 CPU MoE kernels for vLLM Ascend";
}

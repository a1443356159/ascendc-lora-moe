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
#include <linux/mempolicy.h>
#include <omp.h>
#include <pybind11/pybind11.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <torch/library.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <system_error>
#include <tuple>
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

constexpr int64_t kUnsampledNumaPage = std::numeric_limits<int64_t>::min();
constexpr std::size_t kNumaQueryBatchPages = 65536;
constexpr int kMaxNumaNodeId = 1023;
constexpr unsigned long kNumaPolicyMaskBits =
    static_cast<unsigned long>(kMaxNumaNodeId) + 1;

std::size_t SystemPageSize() {
  const long page_size = sysconf(_SC_PAGESIZE);
  TORCH_CHECK(page_size > 0, "Unable to query system page size");
  return static_cast<std::size_t>(page_size);
}

std::size_t RoundUpToPage(std::size_t bytes, std::size_t page_size) {
  TORCH_CHECK(bytes <= std::numeric_limits<std::size_t>::max() - page_size + 1,
              "CPU MoE tensor is too large for a page-aligned mapping");
  return (bytes + page_size - 1) / page_size * page_size;
}

at::Tensor AllocateAnonymousTensorLike(const at::Tensor& source,
                                       const char* name) {
  const std::size_t bytes = source.nbytes();
  TORCH_CHECK(bytes > 0, name, " must not be empty");
  const std::size_t mapping_bytes = RoundUpToPage(bytes, SystemPageSize());
  void* mapping = mmap(nullptr, mapping_bytes, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  TORCH_CHECK(mapping != MAP_FAILED, "mmap failed for ", name,
              " bytes=", mapping_bytes, " errno=", errno, " (",
              std::strerror(errno), ")");
  try {
    return at::from_blob(
        mapping, source.sizes(),
        [mapping_bytes](void* address) {
          if (address != nullptr) {
            (void)munmap(address, mapping_bytes);
          }
        },
        source.options());
  } catch (...) {
    (void)munmap(mapping, mapping_bytes);
    throw;
  }
}

void ApplyNumaPolicy(void* address, std::size_t bytes, int node,
                     unsigned int flags, const char* name, int64_t region) {
  TORCH_CHECK(node >= 0 && node <= kMaxNumaNodeId,
              name, " region ", region, " has invalid NUMA node ", node);
  const std::size_t bits_per_word = sizeof(unsigned long) * 8;
  std::vector<unsigned long> nodemask(
      (kNumaPolicyMaskBits + bits_per_word - 1) / bits_per_word, 0);
  nodemask[static_cast<std::size_t>(node) / bits_per_word] |=
      1UL << (static_cast<std::size_t>(node) % bits_per_word);
#if defined(SYS_mbind)
  // Some Linux/vendor kernels validate maxnode against the system-wide NUMA
  // mask width rather than only the highest set bit. In particular, passing
  // maxnode=1 for node 0 returns EINVAL on the target eight-node Kunpeng host.
  // Use the complete node-ID range accepted by this ABI for every region.
  errno = 0;
  const long result = syscall(
      SYS_mbind, address, static_cast<unsigned long>(bytes),
      MPOL_BIND | MPOL_F_STATIC_NODES, nodemask.data(), kNumaPolicyMaskBits,
      flags);
  TORCH_CHECK(result == 0, "mbind failed for ", name, " region=", region,
              " node=", node, " bytes=", bytes, " flags=", flags,
              " errno=", errno, " (", std::strerror(errno), ")");
#else
  TORCH_CHECK(false, "mbind is not available on this Linux build");
#endif
}

void BindTensorRegions(const at::Tensor& tensor,
                       const std::vector<int>& expected_nodes,
                       unsigned int flags, const char* name) {
  TORCH_CHECK(!expected_nodes.empty(), name,
              " requires at least one NUMA region");
  const std::size_t page_size = SystemPageSize();
  const std::uintptr_t begin =
      reinterpret_cast<std::uintptr_t>(tensor.data_ptr());
  TORCH_CHECK(begin % page_size == 0, name,
              " strict NUMA storage must be page aligned");
  const std::size_t bytes = tensor.nbytes();
  TORCH_CHECK(bytes % expected_nodes.size() == 0, name,
              " bytes must divide evenly across NUMA regions");
  const std::size_t region_bytes = bytes / expected_nodes.size();
  TORCH_CHECK(region_bytes > 0 && region_bytes % page_size == 0, name,
              " NUMA regions must contain a positive whole number of pages; "
              "region_bytes=", region_bytes, " page_size=", page_size);
  for (std::size_t region = 0; region < expected_nodes.size(); ++region) {
    ApplyNumaPolicy(
        reinterpret_cast<void*>(begin + region * region_bytes), region_bytes,
        expected_nodes[region], flags, name, static_cast<int64_t>(region));
  }
}

int64_t VerifyTensorRegions(const at::Tensor& tensor,
                            const std::vector<int>& expected_nodes,
                            const char* name) {
  const std::size_t page_size = SystemPageSize();
  const std::uintptr_t begin =
      reinterpret_cast<std::uintptr_t>(tensor.data_ptr());
  const std::size_t bytes = tensor.nbytes();
  TORCH_CHECK(begin % page_size == 0 && bytes % expected_nodes.size() == 0,
              name, " has invalid strict NUMA region alignment");
  const std::size_t region_bytes = bytes / expected_nodes.size();
  TORCH_CHECK(region_bytes % page_size == 0, name,
              " strict NUMA region is not page aligned");
  const std::size_t pages_per_region = region_bytes / page_size;
  int64_t checked_pages = 0;
  int64_t remote_pages = 0;
  int64_t error_pages = 0;
  int first_bad_status = 0;
  int64_t first_bad_region = -1;

#if defined(SYS_move_pages)
  std::vector<void*> pages;
  std::vector<int> statuses;
  pages.reserve(kNumaQueryBatchPages);
  statuses.reserve(kNumaQueryBatchPages);
  for (std::size_t region = 0; region < expected_nodes.size(); ++region) {
    const std::uintptr_t region_begin = begin + region * region_bytes;
    for (std::size_t page_begin = 0; page_begin < pages_per_region;
         page_begin += kNumaQueryBatchPages) {
      const std::size_t count =
          std::min(kNumaQueryBatchPages, pages_per_region - page_begin);
      pages.resize(count);
      statuses.assign(count, 0);
      for (std::size_t index = 0; index < count; ++index) {
        pages[index] = reinterpret_cast<void*>(
            region_begin + (page_begin + index) * page_size);
      }
      errno = 0;
      const long result = syscall(
          SYS_move_pages, 0, static_cast<unsigned long>(count), pages.data(),
          nullptr, statuses.data(), 0);
      TORCH_CHECK(result == 0, "move_pages verification failed for ", name,
                  " region=", region, " errno=", errno, " (",
                  std::strerror(errno), ")");
      for (const int status : statuses) {
        ++checked_pages;
        if (status < 0) {
          ++error_pages;
        } else if (status != expected_nodes[region]) {
          ++remote_pages;
        } else {
          continue;
        }
        if (first_bad_region < 0) {
          first_bad_region = static_cast<int64_t>(region);
          first_bad_status = status;
        }
      }
    }
  }
#else
  TORCH_CHECK(false, "move_pages is not available on this Linux build");
#endif
  TORCH_CHECK(remote_pages == 0 && error_pages == 0,
              name, " strict NUMA verification failed: checked_pages=",
              checked_pages, " remote_pages=", remote_pages,
              " error_pages=", error_pages, " first_bad_region=",
              first_bad_region, " expected_node=",
              first_bad_region >= 0
                  ? expected_nodes[static_cast<std::size_t>(first_bad_region)]
                  : -1,
              " first_bad_status=", first_bad_status);
  return checked_pages;
}

void CopyContiguousPartition(const float* source, float* destination,
                             int64_t elements, int partition,
                             int partitions) {
  const int64_t begin = elements * partition / partitions;
  const int64_t end = elements * (partition + 1) / partitions;
  if (end > begin) {
    std::memcpy(destination + begin, source + begin,
                static_cast<std::size_t>(end - begin) * sizeof(float));
  }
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

std::tuple<at::Tensor, at::Tensor> PackWeightsNumaTp(
    const at::Tensor& w13_weight, const at::Tensor& w2_weight,
    at::IntArrayRef cpu_ids, at::IntArrayRef node_offsets) {
  CheckCpuFloatContiguous(w13_weight, "w13_weight");
  CheckCpuFloatContiguous(w2_weight, "w2_weight");
  TORCH_CHECK(w13_weight.dim() == 3 && w2_weight.dim() == 3,
              "NUMA-TP weights must have [E,2I,H] and [E,H,I] shapes");
  const NumaThreadTopology topology =
      BuildNumaThreadTopology(cpu_ids.vec(), node_offsets.vec());
  const int64_t experts = w13_weight.size(0);
  const int64_t gate_up = w13_weight.size(1);
  const int64_t hidden = w13_weight.size(2);
  TORCH_CHECK(gate_up > 0 && gate_up % 2 == 0,
              "NUMA-TP W13 output dimension must be positive and even");
  const int64_t intermediate = gate_up / 2;
  TORCH_CHECK(experts > 0 && hidden > 0 && intermediate > 0,
              "NUMA-TP weight dimensions must be positive");
  TORCH_CHECK(w2_weight.size(0) == experts &&
                  w2_weight.size(1) == hidden &&
                  w2_weight.size(2) == intermediate,
              "NUMA-TP W2 shape must match W13");
  TORCH_CHECK(experts <= INT32_MAX && hidden <= INT32_MAX &&
                  intermediate <= INT32_MAX,
              "NUMA-TP weight dimensions exceed the packed kernel range");

  const int64_t nodes = topology.NodeCount();
  const int64_t local_intermediate =
      ((intermediate + nodes - 1) / nodes +
       qwen3_moe_gemm::kOutputBlock - 1) /
      qwen3_moe_gemm::kOutputBlock * qwen3_moe_gemm::kOutputBlock;
  TORCH_CHECK(local_intermediate > 0 &&
                  (nodes - 1) * local_intermediate < intermediate,
              "NUMA-TP topology creates an empty intermediate shard");
  TORCH_CHECK(hidden % qwen3_moe_gemm::kOutputBlock == 0,
              "NUMA-TP hidden size must be divisible by four");

  at::Tensor packed_w13 = at::empty(
      {nodes, experts, 2 * local_intermediate /
                            qwen3_moe_gemm::kOutputBlock,
       hidden, qwen3_moe_gemm::kOutputBlock},
      w13_weight.options());
  at::Tensor packed_w2 = at::empty(
      {nodes, experts, hidden / qwen3_moe_gemm::kOutputBlock,
       local_intermediate, qwen3_moe_gemm::kOutputBlock},
      w2_weight.options());
  DropPagesForFirstTouch(packed_w13.data_ptr(), packed_w13.nbytes());
  DropPagesForFirstTouch(packed_w2.data_ptr(), packed_w2.nbytes());

  const float* source_w13 = w13_weight.data_ptr<float>();
  const float* source_w2 = w2_weight.data_ptr<float>();
  float* destination_w13 = packed_w13.data_ptr<float>();
  float* destination_w2 = packed_w2.data_ptr<float>();
  const int64_t local_gate_up = 2 * local_intermediate;
  const int64_t w13_blocks = local_gate_up / qwen3_moe_gemm::kOutputBlock;
  const int64_t w2_blocks = hidden / qwen3_moe_gemm::kOutputBlock;
  const int64_t w13_node_stride = experts * local_gate_up * hidden;
  const int64_t w2_node_stride = experts * hidden * local_intermediate;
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
      const int64_t shard_begin = node * local_intermediate;
      const int64_t shard_length =
          std::min(local_intermediate, intermediate - shard_begin);

      for (int64_t task = local_rank; task < experts * w13_blocks;
           task += node_threads) {
        const int64_t expert = task / w13_blocks;
        const int64_t block = task % w13_blocks;
        float* block_destination =
            destination_w13 + node * w13_node_stride +
            (expert * w13_blocks + block) * hidden *
                qwen3_moe_gemm::kOutputBlock;
        for (int64_t inner = 0; inner < hidden; ++inner) {
          for (int64_t lane = 0; lane < qwen3_moe_gemm::kOutputBlock;
               ++lane) {
            const int64_t local_output =
                block * qwen3_moe_gemm::kOutputBlock + lane;
            const bool up_projection = local_output >= local_intermediate;
            const int64_t shard_output =
                up_projection ? local_output - local_intermediate
                              : local_output;
            float value = 0.0F;
            if (shard_output < shard_length) {
              const int64_t source_output =
                  (up_projection ? intermediate : 0) + shard_begin +
                  shard_output;
              value = source_w13[(expert * gate_up + source_output) * hidden +
                                 inner];
            }
            block_destination[inner * qwen3_moe_gemm::kOutputBlock + lane] =
                value;
          }
        }
      }

      for (int64_t task = local_rank; task < experts * w2_blocks;
           task += node_threads) {
        const int64_t expert = task / w2_blocks;
        const int64_t block = task % w2_blocks;
        float* block_destination =
            destination_w2 + node * w2_node_stride +
            (expert * w2_blocks + block) * local_intermediate *
                qwen3_moe_gemm::kOutputBlock;
        for (int64_t inner = 0; inner < local_intermediate; ++inner) {
          for (int64_t lane = 0; lane < qwen3_moe_gemm::kOutputBlock;
               ++lane) {
            float value = 0.0F;
            if (inner < shard_length) {
              const int64_t output =
                  block * qwen3_moe_gemm::kOutputBlock + lane;
              value = source_w2[(expert * hidden + output) * intermediate +
                                shard_begin + inner];
            }
            block_destination[inner * qwen3_moe_gemm::kOutputBlock + lane] =
                value;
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
              "OpenMP did not create the requested NUMA-TP packing team");
  TORCH_CHECK(affinity_error.load() == 0,
              "Unable to bind/restore NUMA-TP packing threads: errno=",
              affinity_error.load());
  return {packed_w13, packed_w2};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
StrictRehomePrepackedWeightsNuma(const at::Tensor& owner_w13,
                                 const at::Tensor& owner_w2,
                                 const at::Tensor& numa_tp_w13,
                                 const at::Tensor& numa_tp_w2,
                                 at::IntArrayRef cpu_ids,
                                 at::IntArrayRef node_offsets,
                                 at::IntArrayRef numa_node_ids) {
  CheckCpuFloatContiguous(owner_w13, "owner_w13");
  CheckCpuFloatContiguous(owner_w2, "owner_w2");
  CheckCpuFloatContiguous(numa_tp_w13, "numa_tp_w13");
  CheckCpuFloatContiguous(numa_tp_w2, "numa_tp_w2");
  TORCH_CHECK(owner_w13.dim() == 4 && owner_w2.dim() == 4,
              "owner weights must have packed [E,N/4,K,4] shapes");
  TORCH_CHECK(numa_tp_w13.dim() == 5 && numa_tp_w2.dim() == 5,
              "NUMA-TP weights must have packed [nodes,E,N/4,K,4] "
              "shapes");
  TORCH_CHECK(owner_w13.size(0) > 0 &&
                  owner_w2.size(0) == owner_w13.size(0),
              "owner weights must have the same positive expert count");
  TORCH_CHECK(numa_tp_w13.size(1) == owner_w13.size(0) &&
                  numa_tp_w2.size(1) == owner_w13.size(0),
              "NUMA-TP and owner weights must have the same expert count");
  TORCH_CHECK(owner_w13.size(-1) == qwen3_moe_gemm::kOutputBlock &&
                  owner_w2.size(-1) == qwen3_moe_gemm::kOutputBlock &&
                  numa_tp_w13.size(-1) == qwen3_moe_gemm::kOutputBlock &&
                  numa_tp_w2.size(-1) == qwen3_moe_gemm::kOutputBlock,
              "prepacked weight vector width must be four");

  const NumaThreadTopology topology =
      BuildNumaThreadTopology(cpu_ids.vec(), node_offsets.vec());
  TORCH_CHECK(numa_tp_w13.size(0) == topology.NodeCount() &&
                  numa_tp_w2.size(0) == topology.NodeCount(),
              "NUMA-TP leading dimension must match runtime node count");
  TORCH_CHECK(numa_node_ids.size() ==
                  static_cast<std::size_t>(topology.NodeCount()),
              "physical NUMA node IDs must match runtime node count");
  std::vector<int> physical_nodes;
  physical_nodes.reserve(numa_node_ids.size());
  for (const int64_t node : numa_node_ids) {
    TORCH_CHECK(node >= 0 && node <= kMaxNumaNodeId,
                "physical NUMA node ID is outside the supported range: ",
                node);
    physical_nodes.push_back(static_cast<int>(node));
  }
  std::vector<int> sorted_nodes = physical_nodes;
  std::sort(sorted_nodes.begin(), sorted_nodes.end());
  TORCH_CHECK(std::adjacent_find(sorted_nodes.begin(), sorted_nodes.end()) ==
                  sorted_nodes.end(),
              "physical NUMA node IDs must be unique");

  // Safetensors supplies file-backed source mappings. Allocate independent,
  // page-aligned anonymous mappings so every owner expert and NUMA-TP shard
  // can carry a persistent MPOL_BIND policy. CPU affinity plus first-touch is
  // only a preference and may silently fall back to remote nodes under local
  // pressure; the policy and post-copy strict migration below make placement
  // an enforced invariant instead.
  at::Tensor local_owner_w13 =
      AllocateAnonymousTensorLike(owner_w13, "owner_w13");
  at::Tensor local_owner_w2 =
      AllocateAnonymousTensorLike(owner_w2, "owner_w2");
  at::Tensor local_numa_tp_w13 =
      AllocateAnonymousTensorLike(numa_tp_w13, "numa_tp_w13");
  at::Tensor local_numa_tp_w2 =
      AllocateAnonymousTensorLike(numa_tp_w2, "numa_tp_w2");

  const int64_t experts = owner_w13.size(0);
  std::vector<int> owner_nodes;
  owner_nodes.reserve(static_cast<std::size_t>(experts));
  for (int64_t expert = 0; expert < experts; ++expert) {
    owner_nodes.push_back(
        physical_nodes[static_cast<std::size_t>(expert) %
                       physical_nodes.size()]);
  }
  BindTensorRegions(local_owner_w13, owner_nodes, 0, "owner_w13");
  BindTensorRegions(local_owner_w2, owner_nodes, 0, "owner_w2");
  BindTensorRegions(local_numa_tp_w13, physical_nodes, 0, "numa_tp_w13");
  BindTensorRegions(local_numa_tp_w2, physical_nodes, 0, "numa_tp_w2");

  const int64_t owner_w13_expert_elements = owner_w13.numel() / experts;
  const int64_t owner_w2_expert_elements = owner_w2.numel() / experts;
  const int64_t tp_w13_node_elements =
      numa_tp_w13.numel() / topology.NodeCount();
  const int64_t tp_w2_node_elements =
      numa_tp_w2.numel() / topology.NodeCount();
  const float* owner_w13_source = owner_w13.data_ptr<float>();
  const float* owner_w2_source = owner_w2.data_ptr<float>();
  const float* tp_w13_source = numa_tp_w13.data_ptr<float>();
  const float* tp_w2_source = numa_tp_w2.data_ptr<float>();
  float* owner_w13_destination = local_owner_w13.data_ptr<float>();
  float* owner_w2_destination = local_owner_w2.data_ptr<float>();
  float* tp_w13_destination = local_numa_tp_w13.data_ptr<float>();
  float* tp_w2_destination = local_numa_tp_w2.data_ptr<float>();

  PersistentNumaExecutor& executor = GetPersistentNumaExecutor(topology);
  std::vector<int> active_threads_per_node(topology.NodeCount());
  for (int node = 0; node < topology.NodeCount(); ++node) {
    active_threads_per_node[node] = topology.NodeThreads(node);
  }
  executor.Run(active_threads_per_node, [&](int worker) {
    const int node = topology.thread_nodes[worker];
    const int local_rank = topology.thread_local_ranks[worker];
    const int node_threads = topology.NodeThreads(node);

    // Prefill owner-EP uses expert % node_count as its ownership rule.  Every
    // expert is first-written only by workers from the NUMA node which will
    // later execute it.
    for (int64_t expert = node; expert < experts;
         expert += topology.NodeCount()) {
      const int64_t w13_offset = expert * owner_w13_expert_elements;
      CopyContiguousPartition(
          owner_w13_source + w13_offset,
          owner_w13_destination + w13_offset, owner_w13_expert_elements,
          local_rank, node_threads);
      const int64_t w2_offset = expert * owner_w2_expert_elements;
      CopyContiguousPartition(owner_w2_source + w2_offset,
                              owner_w2_destination + w2_offset,
                              owner_w2_expert_elements, local_rank,
                              node_threads);
    }

    // Decode NUMA-TP stores one complete intermediate shard per leading node
    // index.  Only that node's workers write the corresponding runtime shard.
    const int64_t tp_w13_offset = node * tp_w13_node_elements;
    CopyContiguousPartition(tp_w13_source + tp_w13_offset,
                            tp_w13_destination + tp_w13_offset,
                            tp_w13_node_elements, local_rank, node_threads);
    const int64_t tp_w2_offset = node * tp_w2_node_elements;
    CopyContiguousPartition(tp_w2_source + tp_w2_offset,
                            tp_w2_destination + tp_w2_offset,
                            tp_w2_node_elements, local_rank, node_threads);
  });

  // Re-apply the persistent policy with MOVE|STRICT after every page has
  // become resident. This converts any best-effort allocation fallback into
  // an explicit load failure, and repairs pages which could be migrated.
  constexpr unsigned int kStrictMoveFlags = MPOL_MF_MOVE | MPOL_MF_STRICT;
  BindTensorRegions(local_owner_w13, owner_nodes, kStrictMoveFlags,
                    "owner_w13");
  BindTensorRegions(local_owner_w2, owner_nodes, kStrictMoveFlags,
                    "owner_w2");
  BindTensorRegions(local_numa_tp_w13, physical_nodes, kStrictMoveFlags,
                    "numa_tp_w13");
  BindTensorRegions(local_numa_tp_w2, physical_nodes, kStrictMoveFlags,
                    "numa_tp_w2");

  // mbind failures are reported by region, while this full page walk protects
  // against partial kernel migration and future API regressions before the
  // tensors become visible to the inference backend.
  (void)VerifyTensorRegions(local_owner_w13, owner_nodes, "owner_w13");
  (void)VerifyTensorRegions(local_owner_w2, owner_nodes, "owner_w2");
  (void)VerifyTensorRegions(local_numa_tp_w13, physical_nodes,
                            "numa_tp_w13");
  (void)VerifyTensorRegions(local_numa_tp_w2, physical_nodes, "numa_tp_w2");

  return {local_owner_w13, local_owner_w2, local_numa_tp_w13,
          local_numa_tp_w2};
}

at::Tensor SampleTensorNumaNodes(const at::Tensor& tensor,
                                 at::IntArrayRef region_offsets,
                                 int64_t samples_per_region) {
  TORCH_CHECK(tensor.device().is_cpu(), "tensor must be on CPU");
  TORCH_CHECK(tensor.is_contiguous(), "tensor must be contiguous");
  TORCH_CHECK(region_offsets.size() >= 2,
              "region_offsets must describe at least one region");
  TORCH_CHECK(region_offsets.front() == 0,
              "region_offsets must start at zero");
  TORCH_CHECK(region_offsets.back() == tensor.numel(),
              "region_offsets must end at tensor.numel()");
  TORCH_CHECK(samples_per_region > 0 && samples_per_region <= 4096,
              "samples_per_region must be in [1,4096]");
  for (std::size_t index = 1; index < region_offsets.size(); ++index) {
    TORCH_CHECK(region_offsets[index] > region_offsets[index - 1],
                "region_offsets must be strictly increasing");
  }

  const int64_t regions = static_cast<int64_t>(region_offsets.size()) - 1;
  TORCH_CHECK(regions <= 16384,
              "NUMA page audit supports at most 16384 regions");
  TORCH_CHECK(regions <= 1048576 / samples_per_region,
              "NUMA page audit supports at most 1048576 samples per call");
  at::Tensor result = at::full(
      {regions, samples_per_region}, kUnsampledNumaPage,
      at::TensorOptions().dtype(at::kLong).device(at::kCPU));

  const long page_size_long = sysconf(_SC_PAGESIZE);
  TORCH_CHECK(page_size_long > 0,
              "Unable to query page size for NUMA page audit");
  const std::uintptr_t page_size =
      static_cast<std::uintptr_t>(page_size_long);
  const std::uintptr_t tensor_begin =
      reinterpret_cast<std::uintptr_t>(tensor.data_ptr());
  const std::uintptr_t element_size = tensor.element_size();
  std::vector<void*> pages;
  std::vector<int64_t> output_slots;
  pages.reserve(static_cast<std::size_t>(regions * samples_per_region));
  output_slots.reserve(pages.capacity());

  for (int64_t region = 0; region < regions; ++region) {
    const std::uintptr_t byte_begin =
        tensor_begin + region_offsets[region] * element_size;
    const std::uintptr_t byte_end =
        tensor_begin + region_offsets[region + 1] * element_size;
    const std::uintptr_t aligned_begin =
        (byte_begin + page_size - 1) / page_size * page_size;
    const std::uintptr_t aligned_end = byte_end / page_size * page_size;
    if (aligned_end <= aligned_begin) {
      continue;
    }
    const int64_t full_pages =
        static_cast<int64_t>((aligned_end - aligned_begin) / page_size);
    const int64_t sample_count =
        std::min(samples_per_region, full_pages);
    for (int64_t sample = 0; sample < sample_count; ++sample) {
      const int64_t page_index =
          ((2 * sample + 1) * full_pages) / (2 * sample_count);
      pages.push_back(reinterpret_cast<void*>(
          aligned_begin + static_cast<std::uintptr_t>(page_index) * page_size));
      output_slots.push_back(region * samples_per_region + sample);
    }
  }
  if (pages.empty()) {
    return result;
  }

#if defined(SYS_move_pages)
  std::vector<int> statuses(pages.size(), 0);
  errno = 0;
  const long query_result =
      syscall(SYS_move_pages, 0, static_cast<unsigned long>(pages.size()),
              pages.data(), nullptr, statuses.data(), 0);
  TORCH_CHECK(query_result == 0,
              "move_pages NUMA query failed with errno=", errno);
  int64_t* output = result.data_ptr<int64_t>();
  for (std::size_t index = 0; index < statuses.size(); ++index) {
    output[output_slots[index]] = statuses[index];
  }
#else
  TORCH_CHECK(false, "move_pages is not available on this Linux build");
#endif
  return result;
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
      "cpu_moe_pack_weights_numa_tp(Tensor w13_weight, Tensor w2_weight, "
      "int[] cpu_ids, int[] node_offsets) -> (Tensor, Tensor)");
  ops.def(
      "cpu_moe_strict_rehome_prepacked_weights_numa(Tensor owner_w13, Tensor "
      "owner_w2, Tensor numa_tp_w13, Tensor numa_tp_w2, int[] cpu_ids, "
      "int[] node_offsets, int[] numa_node_ids) -> "
      "(Tensor, Tensor, Tensor, Tensor)");
  ops.def(
      "cpu_moe_sample_tensor_numa_nodes(Tensor tensor, int[] region_offsets, "
      "int samples_per_region) -> Tensor");
  ops.def(
      "cpu_moe_packed_gemm(Tensor input, Tensor packed_weight, int threads=1) "
      "-> Tensor");
}

TORCH_LIBRARY_IMPL(_C_ascend, CPU, ops) {
  ops.impl("cpu_moe_pack_weight", &vllm_ascend::cpu_moe::PackWeight);
  ops.impl("cpu_moe_pack_weight_numa",
           &vllm_ascend::cpu_moe::PackWeightNuma);
  ops.impl("cpu_moe_pack_weights_numa_tp",
           &vllm_ascend::cpu_moe::PackWeightsNumaTp);
  ops.impl("cpu_moe_strict_rehome_prepacked_weights_numa",
           &vllm_ascend::cpu_moe::StrictRehomePrepackedWeightsNuma);
  ops.impl("cpu_moe_sample_tensor_numa_nodes",
           &vllm_ascend::cpu_moe::SampleTensorNumaNodes);
  ops.impl("cpu_moe_packed_gemm", &vllm_ascend::cpu_moe::PackedGemm);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.doc() = "Packed AArch64 CPU MoE kernels for vLLM Ascend";
}

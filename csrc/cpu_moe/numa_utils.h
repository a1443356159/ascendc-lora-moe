/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

#pragma once

#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <unordered_set>
#include <vector>

namespace vllm_ascend::cpu_moe {

struct NumaThreadTopology {
  std::vector<int> cpu_ids;
  std::vector<int> node_offsets;
  std::vector<int> thread_nodes;
  std::vector<int> thread_local_ranks;

  int ThreadCount() const { return static_cast<int>(cpu_ids.size()); }
  int NodeCount() const {
    return static_cast<int>(node_offsets.size()) - 1;
  }
  int NodeThreads(int node) const {
    return node_offsets[node + 1] - node_offsets[node];
  }
};

inline NumaThreadTopology BuildNumaThreadTopology(
    const std::vector<int64_t>& cpu_ids,
    const std::vector<int64_t>& node_offsets) {
  if (cpu_ids.empty() || cpu_ids.size() > 256) {
    throw std::invalid_argument("NUMA CPU list size must be in [1,256]");
  }
  if (node_offsets.size() < 2 || node_offsets.front() != 0 ||
      node_offsets.back() != static_cast<int64_t>(cpu_ids.size())) {
    throw std::invalid_argument(
        "NUMA node offsets must start at zero and end at CPU count");
  }
  std::unordered_set<int> unique_cpus;
  NumaThreadTopology topology;
  topology.cpu_ids.reserve(cpu_ids.size());
  for (const int64_t cpu64 : cpu_ids) {
    if (cpu64 < 0 || cpu64 >= CPU_SETSIZE) {
      throw std::invalid_argument("NUMA CPU ID is outside CPU_SETSIZE");
    }
    const int cpu = static_cast<int>(cpu64);
    if (!unique_cpus.insert(cpu).second) {
      throw std::invalid_argument("NUMA CPU list contains duplicate CPUs");
    }
    topology.cpu_ids.push_back(cpu);
  }
  topology.node_offsets.reserve(node_offsets.size());
  for (std::size_t index = 0; index < node_offsets.size(); ++index) {
    const int64_t offset = node_offsets[index];
    if (offset < 0 || offset > static_cast<int64_t>(cpu_ids.size()) ||
        (index != 0 && offset <= node_offsets[index - 1])) {
      throw std::invalid_argument(
          "NUMA node offsets must be strictly increasing valid indices");
    }
    topology.node_offsets.push_back(static_cast<int>(offset));
  }
  topology.thread_nodes.resize(cpu_ids.size());
  topology.thread_local_ranks.resize(cpu_ids.size());
  for (int node = 0; node < topology.NodeCount(); ++node) {
    for (int thread = topology.node_offsets[node];
         thread < topology.node_offsets[node + 1]; ++thread) {
      topology.thread_nodes[thread] = node;
      topology.thread_local_ranks[thread] =
          thread - topology.node_offsets[node];
    }
  }
  return topology;
}

inline int BindCurrentThread(int cpu, cpu_set_t* original_affinity) {
  int result = pthread_getaffinity_np(pthread_self(), sizeof(cpu_set_t),
                                      original_affinity);
  if (result != 0) {
    return result;
  }
  cpu_set_t requested;
  CPU_ZERO(&requested);
  CPU_SET(cpu, &requested);
  return pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &requested);
}

inline int RestoreCurrentThread(const cpu_set_t& original_affinity) {
  return pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t),
                                &original_affinity);
}

inline void RecordFirstError(std::atomic<int>* first_error, int error) {
  if (error == 0) {
    return;
  }
  int expected = 0;
  first_error->compare_exchange_strong(expected, error,
                                       std::memory_order_relaxed);
}

inline void DropPagesForFirstTouch(void* address, std::size_t bytes) {
  const long page_size = sysconf(_SC_PAGESIZE);
  if (page_size <= 0) {
    throw std::runtime_error("Unable to query page size for NUMA first-touch");
  }
  const std::uintptr_t begin = reinterpret_cast<std::uintptr_t>(address);
  const std::uintptr_t aligned_begin =
      (begin + page_size - 1) / page_size * page_size;
  const std::uintptr_t end = begin + bytes;
  const std::uintptr_t aligned_end = end / page_size * page_size;
  if (aligned_end <= aligned_begin) {
    return;
  }
  if (madvise(reinterpret_cast<void*>(aligned_begin),
              aligned_end - aligned_begin, MADV_DONTNEED) != 0) {
    throw std::system_error(errno, std::generic_category(),
                            "madvise(MADV_DONTNEED) failed for NUMA weights");
  }
}

class alignas(64) TeamBarrier {
 public:
  void Wait(int participants) {
    const int generation = generation_.load(std::memory_order_acquire);
    if (arrived_.fetch_add(1, std::memory_order_acq_rel) == participants - 1) {
      arrived_.store(0, std::memory_order_relaxed);
      generation_.fetch_add(1, std::memory_order_release);
      return;
    }
    while (generation_.load(std::memory_order_acquire) == generation) {
      std::this_thread::yield();
    }
  }

 private:
  std::atomic<int> arrived_{0};
  std::atomic<int> generation_{0};
};

}  // namespace vllm_ascend::cpu_moe

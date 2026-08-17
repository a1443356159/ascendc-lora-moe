/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

#pragma once

#include <cstddef>

namespace qwen3_moe_gemm {

constexpr int kOutputBlock = 4;
constexpr int kGemvOutputBlock = 16;

struct GemmConfig {
  int threads = 20;
  int mc = 120;
  int kc = 512;
  int nc = 192;
};

std::size_t PackedInputElements(int m, int k,
                                const GemmConfig& config = {});
std::size_t PackedWeightElements(int n, int k);

// Pack row-major A[M,K] into cache-blocked [MC][KC][MR][KC,MR] panels.
void PackInput(const float* input, float* packed_input, int m, int k,
               const GemmConfig& config = {});

// Pack row-major W[N,K] into persistent W[N/4,K,4].
void PackWeight(const float* weight, float* packed_weight, int n, int k,
                int threads = 1);

// Specialized M=1 path: C[1,N] = A[1,K] * W[N,K]^T. This consumes the
// persistent [N/4,K,4] weight layout directly and does not pack A.
void Gemv(const float* input, const float* packed_weight, float* output, int n,
          int k, const GemmConfig& config = {});

// Compute C[M,N] from cache-blocked A and persistent packed W.
void PackedGemm(const float* packed_input, const float* packed_weight,
                float* output, int m, int n, int k,
                const GemmConfig& config = {});

// Pack A and compute C in one OpenMP parallel region. Workspace must contain
// at least PackedInputElements(m, k, config) floats.
void Gemm(const float* input, const float* packed_weight, float* output,
          float* workspace, std::size_t workspace_elements, int m, int n,
          int k, const GemmConfig& config = {});

// Serial entry point for an outer expert-parallel team. It never creates a
// nested OpenMP region.
void GemmSerial(const float* input, const float* packed_weight, float* output,
                float* workspace, std::size_t workspace_elements, int m,
                int n, int k, const GemmConfig& config = {});

// Thread-level entries for a caller-owned parallel region. Every member of a
// cooperative team calls these with a unique thread_id in [0, thread_count).
// Synchronization between packing and compute remains the caller's job.
void PackInputThread(const float* input, float* packed_input, int m, int k,
                     int thread_id, int thread_count,
                     const GemmConfig& config = {});
void GemvThread(const float* input, const float* packed_weight, float* output,
                int n, int k, int thread_id, int thread_count,
                const GemmConfig& config = {});
// Compute one four-column-aligned output range of an M=1 projection. This is
// the task-level entry used by NUMA-local queues; it never creates a nested
// OpenMP team.
void GemvOutputRange(const float* input, const float* packed_weight,
                     float* output, int n, int k, int n_begin, int n_end,
                     const GemmConfig& config = {});
void PackedGemmThread(const float* packed_input, const float* packed_weight,
                      float* output, int m, int n, int k, int thread_id,
                      int thread_count, const GemmConfig& config = {});

// Compute a caller-owned, four-column-aligned output projection range.  This
// entry never creates a nested thread team; it is intended for an outer task
// scheduler that assigns independent N ranges to persistent workers.
void PackedGemmOutputRange(const float* packed_input,
                           const float* packed_weight, float* output, int m,
                           int n, int k, int n_begin, int n_end,
                           const GemmConfig& config = {});

}  // namespace qwen3_moe_gemm

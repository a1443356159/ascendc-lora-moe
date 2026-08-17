/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

#include "packed_gemm.h"

#include <arm_neon.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>

namespace qwen3_moe_gemm {
namespace {

constexpr int kTinyMThreshold = 32;
constexpr int kNPartition = 32;
constexpr int kThreadNQuantum = kOutputBlock;
constexpr int kGemvOutputBlock = 16;

struct Blocking {
  int mc;
  int kc;
  int nc;
};

struct ThreadGrid {
  int m_lanes;
  int n_lanes;
};

void ValidateConfig(int m, int n, int k, const GemmConfig& config) {
  if (m <= 0 || n <= 0 || k <= 0) {
    throw std::invalid_argument("M, N, and K must be positive");
  }
  if (n % kOutputBlock != 0) {
    throw std::invalid_argument("N must be divisible by four");
  }
  if (config.threads <= 0 || config.mc <= 0 || config.kc <= 0 ||
      config.nc <= 0 || config.nc % kNPartition != 0) {
    throw std::invalid_argument(
        "threads/MC/KC/NC must be positive and NC divisible by 32");
  }
}

Blocking SelectBlocking(int m, int k, const GemmConfig& config) {
  if (m <= kTinyMThreshold) {
    return Blocking{m, k, config.nc};
  }
  return Blocking{config.mc, std::min(config.kc, k), config.nc};
}

int RowPanelSize(int remaining, bool tiny) {
  if (tiny && remaining >= 16) {
    return 16;
  }
  if (remaining >= 12) {
    return 12;
  }
  if (remaining >= 8) {
    return 8;
  }
  if (remaining >= 4) {
    return 4;
  }
  if (remaining >= 2) {
    return 2;
  }
  return 1;
}

ThreadGrid SelectThreadGrid(int m_blocks, int n, int threads) {
  const int n_partitions =
      std::max(1, (n + kThreadNQuantum - 1) / kThreadNQuantum);
  ThreadGrid best{1, 1};
  int best_active = 1;
  for (int m_lanes = 1; m_lanes <= std::min(m_blocks, threads); ++m_lanes) {
    const int max_n_lanes =
        std::min(n_partitions, std::max(1, threads / m_lanes));
    const int active = m_lanes * max_n_lanes;
    if (active > best_active ||
        (active == best_active && m_lanes > best.m_lanes)) {
      best = ThreadGrid{m_lanes, max_n_lanes};
      best_active = active;
    }
  }
  return best;
}

std::pair<int, int> NRange(int lane, int lanes, int n) {
  const int blocks = (n + kThreadNQuantum - 1) / kThreadNQuantum;
  const int base = blocks / lanes;
  const int remainder = blocks % lanes;
  const int begin_block = lane * base + std::min(lane, remainder);
  const int block_count = base + (lane < remainder ? 1 : 0);
  return {begin_block * kThreadNQuantum,
          std::min(n, (begin_block + block_count) * kThreadNQuantum)};
}

void PackInputBlock(const float* input, float* packed_input, int m, int k,
                    const Blocking& blocking, int m_block, int k_block) {
  const int m_begin = m_block * blocking.mc;
  const int rows = std::min(blocking.mc, m - m_begin);
  const int k_begin = k_block * blocking.kc;
  const int depth = std::min(blocking.kc, k - k_begin);
  float* block_output =
      packed_input + static_cast<std::size_t>(m_begin) * k +
      static_cast<std::size_t>(k_begin) * rows;

  int row_begin = 0;
  while (row_begin < rows) {
    const int mr = RowPanelSize(rows - row_begin, m <= kTinyMThreshold);
    float* panel = block_output + static_cast<std::size_t>(row_begin) * depth;
    for (int inner = 0; inner < depth; ++inner) {
      for (int row = 0; row < mr; ++row) {
        panel[static_cast<std::size_t>(inner) * mr + row] =
            input[static_cast<std::size_t>(m_begin + row_begin + row) * k +
                  k_begin + inner];
      }
    }
    row_begin += mr;
  }
}

template <int MR, int NRV, bool Accumulate>
inline void MicroKernel(const float* packed_input,
                        const float* packed_weight, float* output, int n,
                        int full_k, int depth, int output_row,
                        int output_column) {
  std::array<float32x4_t, MR * NRV> accumulators;

#pragma GCC unroll 32
  for (int row = 0; row < MR; ++row) {
#pragma GCC unroll 8
    for (int vector = 0; vector < NRV; ++vector) {
      if constexpr (Accumulate) {
        accumulators[row * NRV + vector] =
            vld1q_f32(output +
                      static_cast<std::size_t>(output_row + row) * n +
                      output_column + vector * kOutputBlock);
      } else {
        accumulators[row * NRV + vector] = vdupq_n_f32(0.0F);
      }
    }
  }

#pragma GCC unroll 2
  for (int inner = 0; inner < depth; ++inner) {
    std::array<float32x4_t, NRV> weights;
#pragma GCC unroll 8
    for (int vector = 0; vector < NRV; ++vector) {
      weights[vector] = vld1q_f32(
          packed_weight +
          (static_cast<std::size_t>(vector) * full_k + inner) * kOutputBlock);
    }
    const float* input_values =
        packed_input + static_cast<std::size_t>(inner) * MR;
#pragma GCC unroll 16
    for (int row = 0; row < MR; ++row) {
#pragma GCC unroll 8
      for (int vector = 0; vector < NRV; ++vector) {
        accumulators[row * NRV + vector] =
            vfmaq_n_f32(accumulators[row * NRV + vector], weights[vector],
                        input_values[row]);
      }
    }
  }

#pragma GCC unroll 32
  for (int row = 0; row < MR; ++row) {
#pragma GCC unroll 8
    for (int vector = 0; vector < NRV; ++vector) {
      vst1q_f32(output + static_cast<std::size_t>(output_row + row) * n +
                    output_column + vector * kOutputBlock,
                accumulators[row * NRV + vector]);
    }
  }
}

template <int MR, bool Accumulate>
inline void MicroKernelNx4(const float* packed_input,
                           const float* packed_weight, float* output, int n,
                           int depth, int output_row, int output_column) {
  std::array<float32x4_t, MR> accumulators;
#pragma GCC unroll 16
  for (int row = 0; row < MR; ++row) {
    if constexpr (Accumulate) {
      accumulators[row] =
          vld1q_f32(output +
                    static_cast<std::size_t>(output_row + row) * n +
                    output_column);
    } else {
      accumulators[row] = vdupq_n_f32(0.0F);
    }
  }

  for (int inner = 0; inner < depth; ++inner) {
    const float32x4_t weight =
        vld1q_f32(packed_weight + inner * kOutputBlock);
    const float* input_values =
        packed_input + static_cast<std::size_t>(inner) * MR;
#pragma GCC unroll 16
    for (int row = 0; row < MR; ++row) {
      accumulators[row] =
          vfmaq_n_f32(accumulators[row], weight, input_values[row]);
    }
  }

#pragma GCC unroll 16
  for (int row = 0; row < MR; ++row) {
    vst1q_f32(output + static_cast<std::size_t>(output_row + row) * n +
                  output_column,
              accumulators[row]);
  }
}

template <bool Accumulate>
inline void MicroKernel12x8(const float* packed_input,
                            const float* packed_weight, float* output, int n,
                            int full_k, int depth, int output_row,
                            int output_column) {
#define DECLARE_ROW(row) float32x4_t c##row##0, c##row##1
  DECLARE_ROW(0);
  DECLARE_ROW(1);
  DECLARE_ROW(2);
  DECLARE_ROW(3);
  DECLARE_ROW(4);
  DECLARE_ROW(5);
  DECLARE_ROW(6);
  DECLARE_ROW(7);
  DECLARE_ROW(8);
  DECLARE_ROW(9);
  DECLARE_ROW(10);
  DECLARE_ROW(11);
#undef DECLARE_ROW

#define INITIALIZE_ROW(row)                                                   \
  if constexpr (Accumulate) {                                                \
    const float* c = output +                                                \
                     static_cast<std::size_t>(output_row + row) * n +        \
                     output_column;                                          \
    c##row##0 = vld1q_f32(c);                                                \
    c##row##1 = vld1q_f32(c + 4);                                            \
  } else {                                                                   \
    c##row##0 = vdupq_n_f32(0.0F);                                          \
    c##row##1 = vdupq_n_f32(0.0F);                                          \
  }
  INITIALIZE_ROW(0)
  INITIALIZE_ROW(1)
  INITIALIZE_ROW(2)
  INITIALIZE_ROW(3)
  INITIALIZE_ROW(4)
  INITIALIZE_ROW(5)
  INITIALIZE_ROW(6)
  INITIALIZE_ROW(7)
  INITIALIZE_ROW(8)
  INITIALIZE_ROW(9)
  INITIALIZE_ROW(10)
  INITIALIZE_ROW(11)
#undef INITIALIZE_ROW

  const float* weight1 =
      packed_weight + static_cast<std::size_t>(full_k) * kOutputBlock;
#pragma GCC unroll 2
  for (int inner = 0; inner < depth; ++inner) {
    const float32x4_t w0 =
        vld1q_f32(packed_weight + inner * kOutputBlock);
    const float32x4_t w1 = vld1q_f32(weight1 + inner * kOutputBlock);
    const float* a = packed_input + static_cast<std::size_t>(inner) * 12;
#define FMA_ROW(row)                                                         \
  c##row##0 = vfmaq_n_f32(c##row##0, w0, a[row]);                            \
  c##row##1 = vfmaq_n_f32(c##row##1, w1, a[row])
    FMA_ROW(0);
    FMA_ROW(1);
    FMA_ROW(2);
    FMA_ROW(3);
    FMA_ROW(4);
    FMA_ROW(5);
    FMA_ROW(6);
    FMA_ROW(7);
    FMA_ROW(8);
    FMA_ROW(9);
    FMA_ROW(10);
    FMA_ROW(11);
#undef FMA_ROW
  }

#define STORE_ROW(row)                                                       \
  {                                                                          \
    float* c = output + static_cast<std::size_t>(output_row + row) * n +     \
               output_column;                                                \
    vst1q_f32(c, c##row##0);                                                 \
    vst1q_f32(c + 4, c##row##1);                                             \
  }
  STORE_ROW(0)
  STORE_ROW(1)
  STORE_ROW(2)
  STORE_ROW(3)
  STORE_ROW(4)
  STORE_ROW(5)
  STORE_ROW(6)
  STORE_ROW(7)
  STORE_ROW(8)
  STORE_ROW(9)
  STORE_ROW(10)
  STORE_ROW(11)
#undef STORE_ROW
}

template <int MR, bool Accumulate>
void DispatchMicroKernel(const float* packed_input,
                         const float* packed_weight, float* output, int n,
                         int full_k, int depth, int output_row,
                         int output_column, int vectors) {
#define DISPATCH_NRV(value)                                                   \
  if (vectors == value) {                                                     \
    MicroKernel<MR, value, Accumulate>(packed_input, packed_weight, output,   \
                                       n, full_k, depth, output_row,          \
                                       output_column);                       \
    return;                                                                   \
  }
  if (vectors == 1) {
    MicroKernelNx4<MR, Accumulate>(packed_input, packed_weight, output, n,
                                   depth, output_row, output_column);
    return;
  }
  if constexpr (MR == 12) {
    if (vectors == 2) {
      MicroKernel12x8<Accumulate>(packed_input, packed_weight, output, n,
                                  full_k, depth, output_row, output_column);
      return;
    }
  } else if constexpr (MR < 16) {
    DISPATCH_NRV(2)
  }
  if constexpr (MR <= 8) {
    DISPATCH_NRV(3)
  }
  if constexpr (MR <= 4) {
    DISPATCH_NRV(4)
  }
  if constexpr (MR <= 2) {
    DISPATCH_NRV(5)
    DISPATCH_NRV(6)
  }
  if constexpr (MR == 1) {
    DISPATCH_NRV(7)
    DISPATCH_NRV(8)
  }
#undef DISPATCH_NRV
  throw std::invalid_argument("Unsupported NR vector count");
}

template <bool Accumulate>
void RunKernel(int mr, const float* packed_input,
               const float* packed_weight, float* output, int n, int full_k,
               int depth, int output_row, int output_column, int vectors) {
  switch (mr) {
    case 1:
      DispatchMicroKernel<1, Accumulate>(
          packed_input, packed_weight, output, n, full_k, depth, output_row,
          output_column, vectors);
      return;
    case 2:
      DispatchMicroKernel<2, Accumulate>(
          packed_input, packed_weight, output, n, full_k, depth, output_row,
          output_column, vectors);
      return;
    case 4:
      DispatchMicroKernel<4, Accumulate>(
          packed_input, packed_weight, output, n, full_k, depth, output_row,
          output_column, vectors);
      return;
    case 8:
      DispatchMicroKernel<8, Accumulate>(
          packed_input, packed_weight, output, n, full_k, depth, output_row,
          output_column, vectors);
      return;
    case 12:
      DispatchMicroKernel<12, Accumulate>(
          packed_input, packed_weight, output, n, full_k, depth, output_row,
          output_column, vectors);
      return;
    case 16:
      DispatchMicroKernel<16, Accumulate>(
          packed_input, packed_weight, output, n, full_k, depth, output_row,
          output_column, vectors);
      return;
    default:
      throw std::invalid_argument("Unsupported MR");
  }
}

int MaxVectorsForMr(int mr) {
  static_cast<void>(mr);
  return 1;
}

inline void GemvKernel1x16(const float* input, const float* packed_weight,
                           float* output, int k) {
  const float* w0 = packed_weight;
  const float* w1 = w0 + static_cast<std::size_t>(k) * 4;
  const float* w2 = w1 + static_cast<std::size_t>(k) * 4;
  const float* w3 = w2 + static_cast<std::size_t>(k) * 4;

  float32x4_t c00 = vdupq_n_f32(0.0F);
  float32x4_t c01 = vdupq_n_f32(0.0F);
  float32x4_t c02 = vdupq_n_f32(0.0F);
  float32x4_t c03 = vdupq_n_f32(0.0F);
  float32x4_t c10 = vdupq_n_f32(0.0F);
  float32x4_t c11 = vdupq_n_f32(0.0F);
  float32x4_t c12 = vdupq_n_f32(0.0F);
  float32x4_t c13 = vdupq_n_f32(0.0F);
  float32x4_t c20 = vdupq_n_f32(0.0F);
  float32x4_t c21 = vdupq_n_f32(0.0F);
  float32x4_t c22 = vdupq_n_f32(0.0F);
  float32x4_t c23 = vdupq_n_f32(0.0F);
  float32x4_t c30 = vdupq_n_f32(0.0F);
  float32x4_t c31 = vdupq_n_f32(0.0F);
  float32x4_t c32 = vdupq_n_f32(0.0F);
  float32x4_t c33 = vdupq_n_f32(0.0F);

  int inner = 0;
  for (; inner + 3 < k; inner += 4) {
    const float x0 = input[inner];
    const float x1 = input[inner + 1];
    const float x2 = input[inner + 2];
    const float x3 = input[inner + 3];

#define GEMV_FMA(group, weights)                                             \
  c##group##0 = vfmaq_n_f32(c##group##0, vld1q_f32(weights + inner * 4),     \
                             x0);                                            \
  c##group##1 = vfmaq_n_f32(                                                \
      c##group##1, vld1q_f32(weights + (inner + 1) * 4), x1);                \
  c##group##2 = vfmaq_n_f32(                                                \
      c##group##2, vld1q_f32(weights + (inner + 2) * 4), x2);                \
  c##group##3 = vfmaq_n_f32(                                                \
      c##group##3, vld1q_f32(weights + (inner + 3) * 4), x3)
    GEMV_FMA(0, w0);
    GEMV_FMA(1, w1);
    GEMV_FMA(2, w2);
    GEMV_FMA(3, w3);
#undef GEMV_FMA
  }

  float32x4_t c0 = vaddq_f32(vaddq_f32(c00, c01), vaddq_f32(c02, c03));
  float32x4_t c1 = vaddq_f32(vaddq_f32(c10, c11), vaddq_f32(c12, c13));
  float32x4_t c2 = vaddq_f32(vaddq_f32(c20, c21), vaddq_f32(c22, c23));
  float32x4_t c3 = vaddq_f32(vaddq_f32(c30, c31), vaddq_f32(c32, c33));
  for (; inner < k; ++inner) {
    const float x = input[inner];
    c0 = vfmaq_n_f32(c0, vld1q_f32(w0 + inner * 4), x);
    c1 = vfmaq_n_f32(c1, vld1q_f32(w1 + inner * 4), x);
    c2 = vfmaq_n_f32(c2, vld1q_f32(w2 + inner * 4), x);
    c3 = vfmaq_n_f32(c3, vld1q_f32(w3 + inner * 4), x);
  }

  vst1q_f32(output, c0);
  vst1q_f32(output + 4, c1);
  vst1q_f32(output + 8, c2);
  vst1q_f32(output + 12, c3);
}

inline void GemvKernel1x4(const float* input, const float* packed_weight,
                          float* output, int k) {
  float32x4_t c0 = vdupq_n_f32(0.0F);
  float32x4_t c1 = vdupq_n_f32(0.0F);
  float32x4_t c2 = vdupq_n_f32(0.0F);
  float32x4_t c3 = vdupq_n_f32(0.0F);
  int inner = 0;
  for (; inner + 3 < k; inner += 4) {
    c0 = vfmaq_n_f32(c0, vld1q_f32(packed_weight + inner * 4),
                     input[inner]);
    c1 = vfmaq_n_f32(c1, vld1q_f32(packed_weight + (inner + 1) * 4),
                     input[inner + 1]);
    c2 = vfmaq_n_f32(c2, vld1q_f32(packed_weight + (inner + 2) * 4),
                     input[inner + 2]);
    c3 = vfmaq_n_f32(c3, vld1q_f32(packed_weight + (inner + 3) * 4),
                     input[inner + 3]);
  }
  float32x4_t result =
      vaddq_f32(vaddq_f32(c0, c1), vaddq_f32(c2, c3));
  for (; inner < k; ++inner) {
    result = vfmaq_n_f32(result, vld1q_f32(packed_weight + inner * 4),
                         input[inner]);
  }
  vst1q_f32(output, result);
}

void ComputeGemvThread(const float* input, const float* packed_weight,
                       float* output, int n, int k, int thread_id,
                       int thread_count) {
  const int blocks = n / kOutputBlock;
  constexpr int kBlocksPerKernel = kGemvOutputBlock / kOutputBlock;
  const int groups = blocks / kBlocksPerKernel;
  const int begin_group =
      static_cast<int>((static_cast<long long>(groups) * thread_id) /
                       thread_count);
  const int end_group =
      static_cast<int>((static_cast<long long>(groups) * (thread_id + 1)) /
                       thread_count);
  for (int group = begin_group; group < end_group; ++group) {
    const int block = group * kBlocksPerKernel;
    GemvKernel1x16(input,
                   packed_weight + static_cast<std::size_t>(block) * k * 4,
                   output + block * 4, k);
  }
  if (thread_id == thread_count - 1) {
    for (int block = groups * kBlocksPerKernel; block < blocks; ++block) {
      GemvKernel1x4(input,
                    packed_weight + static_cast<std::size_t>(block) * k * 4,
                    output + block * 4, k);
    }
  }
}

template <bool Accumulate>
void ComputeTinyRange(const float* packed_input, const float* packed_weight,
                      float* output, int m, int n, int k, int n_begin,
                      int n_end) {
  int row_begin = 0;
  while (row_begin < m) {
    const int mr = RowPanelSize(m - row_begin, true);
    const float* input_panel =
        packed_input + static_cast<std::size_t>(row_begin) * k;
    const int max_vectors = MaxVectorsForMr(mr);
    int column = n_begin;
    while (column < n_end) {
      const int vectors =
          std::min(max_vectors, (n_end - column) / kOutputBlock);
      const float* weight_panel =
          packed_weight + static_cast<std::size_t>(column / kOutputBlock) * k *
                              kOutputBlock;
      RunKernel<Accumulate>(mr, input_panel, weight_panel, output, n, k, k,
                            row_begin, column, vectors);
      column += vectors * kOutputBlock;
    }
    row_begin += mr;
  }
}

template <bool Accumulate>
void ComputeBlockedTile(const float* packed_input,
                        const float* packed_weight, float* output, int m,
                        int n, int k, const Blocking& blocking, int m_block,
                        int n_begin, int n_end, int k_block) {
  const int m_begin = m_block * blocking.mc;
  const int rows = std::min(blocking.mc, m - m_begin);
  const int k_begin = k_block * blocking.kc;
  const int depth = std::min(blocking.kc, k - k_begin);
  const float* input_block =
      packed_input + static_cast<std::size_t>(m_begin) * k +
      static_cast<std::size_t>(k_begin) * rows;

  for (int column = n_begin; column < n_end; column += 8) {
    const int vectors = std::min(2, (n_end - column) / kOutputBlock);
    const float* weight_panel =
        packed_weight +
        (static_cast<std::size_t>(column / kOutputBlock) * k + k_begin) *
            kOutputBlock;
    int row_begin = 0;
    while (row_begin < rows) {
      const int mr = RowPanelSize(rows - row_begin, false);
      const float* input_panel =
          input_block + static_cast<std::size_t>(row_begin) * depth;
      RunKernel<Accumulate>(mr, input_panel, weight_panel, output, n, k, depth,
                            m_begin + row_begin, column, vectors);
      row_begin += mr;
    }
  }
}

void ComputeThread(const float* packed_input, const float* packed_weight,
                   float* output, int m, int n, int k,
                   const Blocking& blocking, int thread_id, int thread_count) {
  const int m_blocks = (m + blocking.mc - 1) / blocking.mc;
  const int schedulable_m_blocks =
      m < 2 * blocking.mc ? 1 : m_blocks;
  const ThreadGrid grid =
      SelectThreadGrid(schedulable_m_blocks, n, thread_count);
  const int active_threads = grid.m_lanes * grid.n_lanes;
  if (thread_id >= active_threads) {
    return;
  }
  const int m_lane = thread_id / grid.n_lanes;
  const int n_lane = thread_id % grid.n_lanes;
  const auto [lane_n_begin, lane_n_end] = NRange(n_lane, grid.n_lanes, n);

  if (m <= kTinyMThreshold) {
    ComputeTinyRange<false>(packed_input, packed_weight, output, m, n, k,
                            lane_n_begin, lane_n_end);
    return;
  }

  const int k_blocks = (k + blocking.kc - 1) / blocking.kc;
  for (int m_block = m_lane; m_block < m_blocks; m_block += grid.m_lanes) {
    for (int column_block = lane_n_begin; column_block < lane_n_end;
         column_block += blocking.nc) {
      const int column_end =
          std::min(lane_n_end, column_block + blocking.nc);
      for (int k_block = 0; k_block < k_blocks; ++k_block) {
        if (k_block == 0) {
          ComputeBlockedTile<false>(
              packed_input, packed_weight, output, m, n, k, blocking, m_block,
              column_block, column_end, k_block);
        } else {
          ComputeBlockedTile<true>(
              packed_input, packed_weight, output, m, n, k, blocking, m_block,
              column_block, column_end, k_block);
        }
      }
    }
  }
}

}  // namespace

std::size_t PackedInputElements(int m, int k, const GemmConfig& config) {
  ValidateConfig(m, kOutputBlock, k, config);
  return static_cast<std::size_t>(m) * k;
}

std::size_t PackedWeightElements(int n, int k) {
  if (n <= 0 || k <= 0 || n % kOutputBlock != 0) {
    throw std::invalid_argument("N/K must be positive and N divisible by four");
  }
  return static_cast<std::size_t>(n) * k;
}

void PackInput(const float* input, float* packed_input, int m, int k,
               const GemmConfig& config) {
  if (input == nullptr || packed_input == nullptr) {
    throw std::invalid_argument("Input packing received a null pointer");
  }
  ValidateConfig(m, kOutputBlock, k, config);
  const Blocking blocking = SelectBlocking(m, k, config);
  const int m_blocks = (m + blocking.mc - 1) / blocking.mc;
  const int k_blocks = (k + blocking.kc - 1) / blocking.kc;
  const int tasks = m_blocks * k_blocks;

  if (m <= kTinyMThreshold) {
    PackInputBlock(input, packed_input, m, k, blocking, 0, 0);
    return;
  }
#pragma omp parallel for num_threads(config.threads) schedule(static)
  for (int task = 0; task < tasks; ++task) {
    PackInputBlock(input, packed_input, m, k, blocking, task / k_blocks,
                   task % k_blocks);
  }
}

void PackWeight(const float* weight, float* packed_weight, int n, int k,
                int threads) {
  if (weight == nullptr || packed_weight == nullptr) {
    throw std::invalid_argument("Weight packing received a null pointer");
  }
  PackedWeightElements(n, k);
  if (threads <= 0) {
    throw std::invalid_argument("Weight packing threads must be positive");
  }
#pragma omp parallel for num_threads(threads) schedule(static)
  for (int block = 0; block < n / kOutputBlock; ++block) {
    for (int inner = 0; inner < k; ++inner) {
      float* destination =
          packed_weight +
          (static_cast<std::size_t>(block) * k + inner) * kOutputBlock;
      for (int lane = 0; lane < kOutputBlock; ++lane) {
        destination[lane] =
            weight[static_cast<std::size_t>(block * kOutputBlock + lane) * k +
                   inner];
      }
    }
  }
}

void Gemv(const float* input, const float* packed_weight, float* output, int n,
          int k, const GemmConfig& config) {
  if (input == nullptr || packed_weight == nullptr || output == nullptr) {
    throw std::invalid_argument("GEMV received a null pointer");
  }
  ValidateConfig(1, n, k, config);
#pragma omp parallel num_threads(config.threads)
  {
    ComputeGemvThread(input, packed_weight, output, n, k,
                      omp_get_thread_num(), omp_get_num_threads());
  }
}

void PackedGemm(const float* packed_input, const float* packed_weight,
                float* output, int m, int n, int k,
                const GemmConfig& config) {
  if (packed_input == nullptr || packed_weight == nullptr || output == nullptr) {
    throw std::invalid_argument("Packed GEMM received a null pointer");
  }
  ValidateConfig(m, n, k, config);
  const Blocking blocking = SelectBlocking(m, k, config);
#pragma omp parallel num_threads(config.threads)
  {
    ComputeThread(packed_input, packed_weight, output, m, n, k, blocking,
                  omp_get_thread_num(), omp_get_num_threads());
  }
}

void Gemm(const float* input, const float* packed_weight, float* output,
          float* workspace, std::size_t workspace_elements, int m, int n,
          int k, const GemmConfig& config) {
  if (input == nullptr || packed_weight == nullptr || output == nullptr ||
      workspace == nullptr) {
    throw std::invalid_argument("GEMM received a null pointer");
  }
  ValidateConfig(m, n, k, config);
  if (workspace_elements < PackedInputElements(m, k, config)) {
    throw std::invalid_argument("GEMM workspace is too small");
  }
  if (m == 1) {
    Gemv(input, packed_weight, output, n, k, config);
    return;
  }
  const Blocking blocking = SelectBlocking(m, k, config);
  const int m_blocks = (m + blocking.mc - 1) / blocking.mc;
  const int k_blocks = (k + blocking.kc - 1) / blocking.kc;
  const int tasks = m_blocks * k_blocks;

  if (m <= kTinyMThreshold) {
    PackInputBlock(input, workspace, m, k, blocking, 0, 0);
#pragma omp parallel num_threads(config.threads)
    {
      ComputeThread(workspace, packed_weight, output, m, n, k, blocking,
                    omp_get_thread_num(), omp_get_num_threads());
    }
    return;
  }

#pragma omp parallel num_threads(config.threads)
  {
#pragma omp for schedule(static)
    for (int task = 0; task < tasks; ++task) {
      PackInputBlock(input, workspace, m, k, blocking, task / k_blocks,
                     task % k_blocks);
    }
    ComputeThread(workspace, packed_weight, output, m, n, k, blocking,
                  omp_get_thread_num(), omp_get_num_threads());
  }
}

void GemmSerial(const float* input, const float* packed_weight, float* output,
                float* workspace, std::size_t workspace_elements, int m,
                int n, int k, const GemmConfig& config) {
  if (input == nullptr || packed_weight == nullptr || output == nullptr ||
      workspace == nullptr) {
    throw std::invalid_argument("Serial GEMM received a null pointer");
  }
  ValidateConfig(m, n, k, config);
  if (workspace_elements < PackedInputElements(m, k, config)) {
    throw std::invalid_argument("Serial GEMM workspace is too small");
  }
  if (m == 1) {
    ComputeGemvThread(input, packed_weight, output, n, k, 0, 1);
    return;
  }

  const Blocking blocking = SelectBlocking(m, k, config);
  const int m_blocks = (m + blocking.mc - 1) / blocking.mc;
  const int k_blocks = (k + blocking.kc - 1) / blocking.kc;
  for (int m_block = 0; m_block < m_blocks; ++m_block) {
    for (int k_block = 0; k_block < k_blocks; ++k_block) {
      PackInputBlock(input, workspace, m, k, blocking, m_block, k_block);
    }
  }
  ComputeThread(workspace, packed_weight, output, m, n, k, blocking, 0, 1);
}

void PackInputThread(const float* input, float* packed_input, int m, int k,
                     int thread_id, int thread_count,
                     const GemmConfig& config) {
  if (input == nullptr || packed_input == nullptr) {
    throw std::invalid_argument(
        "Threaded input packing received a null pointer");
  }
  ValidateConfig(m, kOutputBlock, k, config);
  if (thread_id < 0 || thread_count <= 0 || thread_id >= thread_count) {
    throw std::invalid_argument("Invalid cooperative packing thread index");
  }
  const Blocking blocking = SelectBlocking(m, k, config);
  const int m_blocks = (m + blocking.mc - 1) / blocking.mc;
  const int k_blocks = (k + blocking.kc - 1) / blocking.kc;
  const int tasks = m_blocks * k_blocks;
  for (int task = thread_id; task < tasks; task += thread_count) {
    PackInputBlock(input, packed_input, m, k, blocking, task / k_blocks,
                   task % k_blocks);
  }
}

void GemvThread(const float* input, const float* packed_weight, float* output,
                int n, int k, int thread_id, int thread_count,
                const GemmConfig& config) {
  if (input == nullptr || packed_weight == nullptr || output == nullptr) {
    throw std::invalid_argument("Threaded GEMV received a null pointer");
  }
  ValidateConfig(1, n, k, config);
  if (thread_id < 0 || thread_count <= 0 || thread_id >= thread_count) {
    throw std::invalid_argument("Invalid cooperative GEMV thread index");
  }
  ComputeGemvThread(input, packed_weight, output, n, k, thread_id,
                    thread_count);
}

void GemvOutputRange(const float* input, const float* packed_weight,
                     float* output, int n, int k, int n_begin, int n_end,
                     const GemmConfig& config) {
  if (input == nullptr || packed_weight == nullptr || output == nullptr) {
    throw std::invalid_argument("Output-range GEMV received a null pointer");
  }
  ValidateConfig(1, n, k, config);
  if (n_begin < 0 || n_begin >= n_end || n_end > n ||
      n_begin % kOutputBlock != 0 || n_end % kOutputBlock != 0) {
    throw std::invalid_argument(
        "GEMV output range must be non-empty, in bounds, and aligned to four "
        "columns");
  }

  int column = n_begin;
  while (column < n_end && column % kGemvOutputBlock != 0) {
    const int block = column / kOutputBlock;
    GemvKernel1x4(input,
                  packed_weight + static_cast<std::size_t>(block) * k * 4,
                  output + column, k);
    column += kOutputBlock;
  }
  while (column + kGemvOutputBlock <= n_end) {
    const int block = column / kOutputBlock;
    GemvKernel1x16(input,
                   packed_weight + static_cast<std::size_t>(block) * k * 4,
                   output + column, k);
    column += kGemvOutputBlock;
  }
  while (column < n_end) {
    const int block = column / kOutputBlock;
    GemvKernel1x4(input,
                  packed_weight + static_cast<std::size_t>(block) * k * 4,
                  output + column, k);
    column += kOutputBlock;
  }
}

void PackedGemmThread(const float* packed_input, const float* packed_weight,
                      float* output, int m, int n, int k, int thread_id,
                      int thread_count, const GemmConfig& config) {
  if (packed_input == nullptr || packed_weight == nullptr || output == nullptr) {
    throw std::invalid_argument(
        "Threaded packed GEMM received a null pointer");
  }
  ValidateConfig(m, n, k, config);
  if (thread_id < 0 || thread_count <= 0 || thread_id >= thread_count) {
    throw std::invalid_argument("Invalid cooperative GEMM thread index");
  }
  const Blocking blocking = SelectBlocking(m, k, config);
  ComputeThread(packed_input, packed_weight, output, m, n, k, blocking,
                thread_id, thread_count);
}

void PackedGemmOutputRange(const float* packed_input,
                           const float* packed_weight, float* output, int m,
                           int n, int k, int n_begin, int n_end,
                           const GemmConfig& config) {
  if (packed_input == nullptr || packed_weight == nullptr || output == nullptr) {
    throw std::invalid_argument(
        "Output-range packed GEMM received a null pointer");
  }
  ValidateConfig(m, n, k, config);
  if (n_begin < 0 || n_begin >= n_end || n_end > n ||
      n_begin % kOutputBlock != 0 || n_end % kOutputBlock != 0) {
    throw std::invalid_argument(
        "Packed GEMM output range must be non-empty, in bounds, and aligned "
        "to four columns");
  }

  const Blocking blocking = SelectBlocking(m, k, config);
  if (m <= kTinyMThreshold) {
    ComputeTinyRange<false>(packed_input, packed_weight, output, m, n, k,
                            n_begin, n_end);
    return;
  }

  const int m_blocks = (m + blocking.mc - 1) / blocking.mc;
  const int k_blocks = (k + blocking.kc - 1) / blocking.kc;
  for (int m_block = 0; m_block < m_blocks; ++m_block) {
    for (int column_block = n_begin; column_block < n_end;
         column_block += blocking.nc) {
      const int column_end = std::min(n_end, column_block + blocking.nc);
      for (int k_block = 0; k_block < k_blocks; ++k_block) {
        if (k_block == 0) {
          ComputeBlockedTile<false>(
              packed_input, packed_weight, output, m, n, k, blocking,
              m_block, column_block, column_end, k_block);
        } else {
          ComputeBlockedTile<true>(
              packed_input, packed_weight, output, m, n, k, blocking,
              m_block, column_block, column_end, k_block);
        }
      }
    }
  }
}

}  // namespace qwen3_moe_gemm

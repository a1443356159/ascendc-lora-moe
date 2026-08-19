/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

#pragma once

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <cstddef>

namespace vllm_ascend::cpu_moe {

// Reduce [nodes, routed_slots, hidden] partial outputs into one FP32 row.
//
// Iterating complete partial rows avoids maintaining nodes*routed_slots
// independent memory streams. For every output column, the accumulation order
// remains node-major then slot-major, matching the scalar reference path.
inline void WeightedReducePartials(const float* partial,
                                   const float* routing_weights,
                                   float* output, int nodes,
                                   int routed_slots, int hidden) {
  std::fill(output, output + hidden, 0.0F);
  for (int node = 0; node < nodes; ++node) {
    for (int slot = 0; slot < routed_slots; ++slot) {
      const float* row =
          partial +
          (static_cast<std::size_t>(node) * routed_slots + slot) * hidden;
      const float weight = routing_weights[slot];
      int column = 0;
#if defined(__aarch64__)
      const float32x4_t weight_vector = vdupq_n_f32(weight);
      for (; column + 15 < hidden; column += 16) {
        float32x4_t output_0 = vld1q_f32(output + column);
        float32x4_t output_1 = vld1q_f32(output + column + 4);
        float32x4_t output_2 = vld1q_f32(output + column + 8);
        float32x4_t output_3 = vld1q_f32(output + column + 12);
        output_0 = vfmaq_f32(output_0, vld1q_f32(row + column),
                             weight_vector);
        output_1 = vfmaq_f32(output_1, vld1q_f32(row + column + 4),
                             weight_vector);
        output_2 = vfmaq_f32(output_2, vld1q_f32(row + column + 8),
                             weight_vector);
        output_3 = vfmaq_f32(output_3, vld1q_f32(row + column + 12),
                             weight_vector);
        vst1q_f32(output + column, output_0);
        vst1q_f32(output + column + 4, output_1);
        vst1q_f32(output + column + 8, output_2);
        vst1q_f32(output + column + 12, output_3);
      }
#endif
      for (; column < hidden; ++column) {
        output[column] += row[column] * weight;
      }
    }
  }
}

}  // namespace vllm_ascend::cpu_moe

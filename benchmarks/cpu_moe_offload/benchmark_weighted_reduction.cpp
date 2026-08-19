/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

#include "weighted_reduction.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace {

constexpr int kDefaultNodes = 7;
constexpr int kDefaultRoutedSlots = 8;
constexpr int kDefaultHidden = 2048;
constexpr int kDefaultIterations = 2000;

void ScalarColumnMajorReference(const float* partial,
                                const float* routing_weights, float* output,
                                int nodes, int routed_slots, int hidden) {
  for (int column = 0; column < hidden; ++column) {
    float sum = 0.0F;
    for (int node = 0; node < nodes; ++node) {
      for (int slot = 0; slot < routed_slots; ++slot) {
        sum += partial[(static_cast<std::size_t>(node) * routed_slots + slot) *
                           hidden +
                       column] *
               routing_weights[slot];
      }
    }
    output[column] = sum;
  }
}

template <typename Function>
double MeasureMicroseconds(Function&& function, int iterations) {
  const auto begin = std::chrono::steady_clock::now();
  for (int iteration = 0; iteration < iterations; ++iteration) {
    function();
  }
  const auto end = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::micro>(end - begin).count() /
         iterations;
}

int ParsePositiveArgument(char* value, const char* name) {
  const int parsed = std::atoi(value);
  if (parsed <= 0) {
    std::cerr << name << " must be positive\n";
    std::exit(2);
  }
  return parsed;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 5) {
    std::cerr << "usage: " << argv[0]
              << " [nodes] [routed_slots] [hidden] [iterations]\n";
    return 2;
  }
  const int nodes =
      argc > 1 ? ParsePositiveArgument(argv[1], "nodes") : kDefaultNodes;
  const int routed_slots =
      argc > 2 ? ParsePositiveArgument(argv[2], "routed_slots")
               : kDefaultRoutedSlots;
  const int hidden =
      argc > 3 ? ParsePositiveArgument(argv[3], "hidden") : kDefaultHidden;
  const int iterations = argc > 4
                             ? ParsePositiveArgument(argv[4], "iterations")
                             : kDefaultIterations;

  std::mt19937 generator(2026);
  std::uniform_real_distribution<float> distribution(-1.0F, 1.0F);
  std::vector<float> partial(static_cast<std::size_t>(nodes) * routed_slots *
                             hidden);
  std::vector<float> routing_weights(routed_slots);
  std::vector<float> reference(hidden);
  std::vector<float> optimized(hidden);
  std::generate(partial.begin(), partial.end(),
                [&] { return distribution(generator); });
  std::generate(routing_weights.begin(), routing_weights.end(),
                [&] { return distribution(generator); });

  ScalarColumnMajorReference(partial.data(), routing_weights.data(),
                             reference.data(), nodes, routed_slots, hidden);
  vllm_ascend::cpu_moe::WeightedReducePartials(
      partial.data(), routing_weights.data(), optimized.data(), nodes,
      routed_slots, hidden);
  float maximum_error = 0.0F;
  for (int column = 0; column < hidden; ++column) {
    maximum_error =
        std::max(maximum_error,
                 std::abs(reference[column] - optimized[column]));
  }
  if (maximum_error != 0.0F) {
    std::cerr << "numerical mismatch: maximum_error=" << maximum_error
              << '\n';
    return 1;
  }

  const double reference_us = MeasureMicroseconds(
      [&] {
        ScalarColumnMajorReference(partial.data(), routing_weights.data(),
                                   reference.data(), nodes, routed_slots,
                                   hidden);
      },
      iterations);
  const double optimized_us = MeasureMicroseconds(
      [&] {
        vllm_ascend::cpu_moe::WeightedReducePartials(
            partial.data(), routing_weights.data(), optimized.data(), nodes,
            routed_slots, hidden);
      },
      iterations);
  volatile float checksum = reference[0] + optimized[0];
  (void)checksum;

  std::cout << std::fixed << std::setprecision(3) << "nodes=" << nodes
            << " routed_slots=" << routed_slots << " hidden=" << hidden
            << " reference_us=" << reference_us
            << " optimized_us=" << optimized_us
            << " speedup=" << reference_us / optimized_us
            << " max_error=" << maximum_error << '\n';
  return 0;
}

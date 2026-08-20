# SPDX-License-Identifier: Apache-2.0

import importlib.util
from pathlib import Path

import pytest

BENCHMARK_PATH = Path(__file__).parents[3] / "benchmarks" / "ops" / "benchmark_moe_gmm.py"
SPEC = importlib.util.spec_from_file_location("benchmark_moe_gmm", BENCHMARK_PATH)
assert SPEC is not None and SPEC.loader is not None
BENCHMARK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCHMARK)


@pytest.mark.parametrize("rows", [8, 32, 64, 128, 256, 512])
@pytest.mark.parametrize("distribution", BENCHMARK.DISTRIBUTIONS)
def test_expert_distributions_are_complete(rows, distribution):
    counts = BENCHMARK.build_expert_counts(rows, 128, distribution)
    assert len(counts) == 128
    assert sum(counts) == rows
    assert all(count >= 0 for count in counts)


def test_empty_distribution_leaves_three_quarters_of_experts_empty():
    counts = BENCHMARK.build_expert_counts(512, 128, "empty")
    assert counts.count(0) == 96


def test_hotspot_routes_half_of_rows_to_first_expert():
    counts = BENCHMARK.build_expert_counts(512, 128, "hotspot")
    assert counts[0] == 256


def test_severe_skew_routes_ninety_percent_to_first_expert():
    counts = BENCHMARK.build_expert_counts(512, 128, "severe_skew")
    assert counts[0] == 460


@pytest.mark.parametrize("rows, experts", [(0, 8), (8, 0), (-1, 8)])
def test_expert_distribution_rejects_non_positive_dimensions(rows, experts):
    with pytest.raises(ValueError):
        BENCHMARK.build_expert_counts(rows, experts, "balanced")


def test_expert_distribution_rejects_unknown_distribution():
    with pytest.raises(ValueError, match="distribution must be one of"):
        BENCHMARK.build_expert_counts(8, 8, "random")

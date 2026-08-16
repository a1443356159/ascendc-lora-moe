# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import importlib.util
import sys
from pathlib import Path

import pytest

COMMON_PATH = (
    Path(__file__).parents[3]
    / "benchmarks"
    / "cpu_moe_offload"
    / "prefill_replay_common.py"
)
SPEC = importlib.util.spec_from_file_location("prefill_replay_common", COMMON_PATH)
assert SPEC is not None and SPEC.loader is not None
COMMON = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = COMMON
SPEC.loader.exec_module(COMMON)


def test_representative_counts_preserve_route_budget_and_are_deterministic():
    histogram = {"1": 30, "2": 20, "5": 10, "20": 2}

    first = COMMON.representative_expert_counts(
        histogram,
        active_experts=8,
        routed_slots=64,
        num_experts=16,
        seed=7,
    )
    second = COMMON.representative_expert_counts(
        histogram,
        active_experts=8,
        routed_slots=64,
        num_experts=16,
        seed=7,
    )

    assert first == second
    assert len(first) == 16
    assert sum(first) == 64
    assert sum(value > 0 for value in first) == 8
    assert min(value for value in first if value) >= 1


def _point(threads: int, gflops: float) -> dict:
    return {
        "backend": "packed_numa",
        "threads": threads,
        "input_tokens": 512,
        "median": {"effective_gflops": gflops},
    }


def test_consistency_report_recognizes_matching_thread_order():
    replay = [_point(24, 120.0), _point(96, 80.0), _point(168, 90.0)]
    full = {
        "points": [
            _point(24, 110.0),
            _point(96, 75.0),
            _point(168, 85.0),
        ]
    }

    report = COMMON.build_consistency_report(replay, full)

    assert report["per_input"][0]["spearman"] == pytest.approx(1.0)
    assert report["per_input"][0]["pairwise_order_agreement"] == 1.0
    assert report["per_input"][0]["winner_matches"] is True
    assert report["aggregate"]["consistent"] is True


def test_consistency_report_rejects_reversed_thread_order():
    replay = [_point(24, 70.0), _point(96, 90.0), _point(168, 80.0)]
    full = {
        "points": [
            _point(24, 110.0),
            _point(96, 75.0),
            _point(168, 85.0),
        ]
    }

    report = COMMON.build_consistency_report(replay, full)

    assert report["per_input"][0]["spearman"] == pytest.approx(-1.0)
    assert report["aggregate"]["consistent"] is False

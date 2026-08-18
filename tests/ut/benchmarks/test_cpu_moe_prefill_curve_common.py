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
    / "prefill_curve_common.py"
)
SPEC = importlib.util.spec_from_file_location("prefill_curve_common", COMMON_PATH)
assert SPEC is not None and SPEC.loader is not None
COMMON = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = COMMON
SPEC.loader.exec_module(COMMON)


def _summary(wall_ms: float, backend_ms: float, gemm_ms: float):
    return {
        "request": {
            "input_tokens": 512,
            "wall_seconds": wall_ms / 1000,
            "ttft_seconds": wall_ms / 1000,
        },
        "buckets": {
            "prefill": {
                "calls_per_layer": 1,
                "tokens_per_forward": 512.0,
                "is_chunked_prefill": False,
                "backend_total_ms": backend_ms,
                "backend_ms_per_step": backend_ms,
                "backend_breakdown": {
                    "w13_gemm": {"total_ms": gemm_ms * 0.6},
                    "w2_gemm": {"total_ms": gemm_ms * 0.4},
                },
                "active_experts_per_call": {"mean": 120.0},
                "routing_distributions": {
                    "expert_m": {
                        "mean": 32.0,
                        "p50": 30.0,
                        "p95": 48.0,
                        "max": 64.0,
                    },
                    "node_routed_slots": {"p95": 600.0},
                    "scheduler_team_size": {"mean": 2.0},
                    "scheduler_active_threads": {"mean": 14.0},
                    "scheduler_waves": {"max": 2.0},
                },
                "estimated_kernel": {
                    "gflops": 100.0,
                    "minimum_weight_bandwidth_gbps": 50.0,
                },
            }
        },
    }


def test_curve_point_uses_run_medians_and_reports_stability():
    point = COMMON.build_curve_point(
        backend="packed_numa",
        threads=24,
        input_tokens=512,
        summaries=(
            _summary(1000.0, 800.0, 700.0),
            _summary(900.0, 700.0, 600.0),
            _summary(1100.0, 900.0, 800.0),
        ),
    )

    assert point["median"]["ttft_ms"] == pytest.approx(1000.0)
    assert point["median"]["prefill_backend_total_ms"] == pytest.approx(800.0)
    assert point["median"]["prefill_gemm_total_ms"] == pytest.approx(700.0)
    assert point["median"]["cpu_moe_tokens_per_second"] == pytest.approx(640.0)
    assert point["median"]["expert_m_p95"] == pytest.approx(48.0)
    assert point["median"]["prefill_backend_cov_percent"] > 0


def test_curve_summary_sorts_points_and_renders_csv_rows():
    large = COMMON.build_curve_point(
        backend="packed_numa",
        threads=96,
        input_tokens=512,
        summaries=(_summary(1000.0, 800.0, 700.0),),
    )
    small = COMMON.build_curve_point(
        backend="packed_numa",
        threads=24,
        input_tokens=512,
        summaries=(_summary(900.0, 700.0, 600.0),),
    )
    curve = COMMON.build_curve_summary((large, small))

    assert [point["threads"] for point in curve["points"]] == [24, 96]
    assert COMMON.curve_csv_rows(curve)[0]["threads"] == 24
    markdown = COMMON.render_curve_markdown(curve)
    assert "CPU MoE Prefill Scaling Curve" in markdown
    assert "packed_numa" in markdown


def test_latency_curve_combines_prefill_and_decode_without_backend_metrics():
    requests = (
        {
            "wall_seconds": 4.0,
            "ttft_seconds": 2.0,
            "mean_itl_seconds": 0.2,
            "decode_tokens_per_second": 5.0,
        },
        {
            "wall_seconds": 3.0,
            "ttft_seconds": 1.5,
            "mean_itl_seconds": 0.1,
            "decode_tokens_per_second": 10.0,
        },
    )

    point = COMMON.build_latency_curve_point(
        backend="packed_numa_tp",
        threads=96,
        input_tokens=2048,
        requests=requests,
    )
    curve = COMMON.build_curve_summary((point,))
    markdown = COMMON.render_curve_markdown(curve)

    assert point["profile_mode"] == "off"
    assert point["median"]["ttft_ms"] == pytest.approx(1750.0)
    assert point["median"]["mean_itl_ms"] == pytest.approx(150.0)
    assert point["median"]["decode_tokens_per_second"] == pytest.approx(7.5)
    assert "Observer-free Prefill and Decode Curve" in markdown

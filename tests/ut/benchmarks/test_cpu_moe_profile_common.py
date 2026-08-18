# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import copy
import importlib.util
import sys
from pathlib import Path

import pytest

COMMON_PATH = Path(__file__).parents[3] / "benchmarks" / "cpu_moe_offload" / "cpu_profile_common.py"
SPEC = importlib.util.spec_from_file_location("cpu_moe_profile_common", COMMON_PATH)
assert SPEC is not None and SPEC.loader is not None
COMMON = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = COMMON
SPEC.loader.exec_module(COMMON)


def _phase_snapshot():
    return {
        "enabled": True,
        "layers": [
            {
                "layer_index": index,
                "buckets": {
                    bucket: {
                        "calls": calls,
                        "tokens": tokens,
                        "active_experts_mean": active,
                        "timing": {
                            "d2h": {"total_ms": 1.0},
                            "cpu": {"total_ms": 90.0},
                            "h2d": {"total_ms": 2.0},
                            "total": {"total_ms": 100.0},
                        },
                    }
                    for bucket, calls, tokens, active in (
                        ("multi_token_forward", 1, 128, 64.0),
                        ("single_token_forward", 15, 15, 8.0),
                    )
                },
            }
            for index in range(2)
        ],
    }


def _backend_snapshot():
    timing_names = (
        "validation",
        "output_init",
        "expert_discovery",
        "dispatch_gather",
        "w13_weight_cast",
        "w13_gemm",
        "activation",
        "w2_weight_cast",
        "w2_gemm",
        "weighted_reduction",
        "output_cast",
        "unattributed",
        "backend_total",
    )
    return {
        "enabled": True,
        "layers": [
            {
                "layer_index": index,
                "buckets": {
                    bucket: {
                        "calls": calls,
                        "tokens": tokens,
                        "routed_slots": tokens * 8,
                        "active_experts_mean": active,
                        "timing": {
                            name: {
                                "total_ms": 90.0 if name == "backend_total" else 90.0 / 12,
                                "mean_ms": (90.0 if name == "backend_total" else 90.0 / 12) / calls,
                            }
                            for name in timing_names
                        },
                    }
                    for bucket, calls, tokens, active in (
                        ("multi_token_forward", 1, 128, 64.0),
                        ("single_token_forward", 15, 15, 8.0),
                    )
                },
            }
            for index in range(2)
        ],
    }


def test_profile_summary_accounts_for_request_and_backend_operations():
    request = {
        "execution_mode": "compile",
        "profile_mode": "detailed",
        "profile_scope": "graph_external_cpu_moe",
        "input_tokens": 128,
        "output_tokens": 16,
        "wall_seconds": 0.5,
        "ttft_seconds": 0.2,
        "mean_itl_seconds": 0.02,
        "decode_tokens_per_second": 50.0,
    }
    runtime = {
        "torch_num_threads": 1,
        "torch_num_interop_threads": 1,
        "cpu_affinity": [0, 1],
        "cpu_moe_worker_affinity": {
            "worker_count": 2,
            "allowed_cpu_union": [0, 48],
            "mismatch_count": 0,
        },
        "layer_count": 2,
        "expert_tensors": {
            "backend": "TorchReferenceCpuMoEBackend",
            "w13_shape": [128, 1536, 2048],
            "w2_shape": [128, 2048, 768],
            "weight_dtype": "torch.bfloat16",
            "weight_device": "cpu",
        },
    }

    summary = COMMON.build_profile_summary(
        request,
        _phase_snapshot(),
        _backend_snapshot(),
        runtime,
    )

    assert summary["request_accounting"]["moe_total_ms"] == pytest.approx(400.0)
    assert summary["request_accounting"]["moe_share_percent"] == pytest.approx(80.0)
    decode = summary["buckets"]["decode"]
    assert decode["calls_per_layer"] == 15
    assert decode["outer_phases"]["cpu"]["percent_of_moe"] == pytest.approx(90.0)
    assert decode["backend_ms_per_step"] == pytest.approx(12.0)
    markdown = COMMON.render_profile_markdown(summary)
    assert "backend breakdown" in markdown
    assert "Execution mode | compile" in markdown
    assert "Profile scope | graph_external_cpu_moe" in markdown
    assert "EngineCore CPU affinity size | 2" in markdown
    assert "CPU MoE worker CPUs allowed | `[0, 48]`" in markdown
    assert "CPU MoE affinity mismatches | 0" in markdown


def test_profile_summary_rejects_mismatched_layers():
    backend = _backend_snapshot()
    backend["layers"].pop()
    with pytest.raises(ValueError, match="matching layers"):
        COMMON.build_profile_summary(
            {"wall_seconds": 1.0},
            _phase_snapshot(),
            backend,
            {},
        )


def test_repeated_profile_summary_compares_independent_runs():
    request = {
        "input_tokens": 128,
        "output_tokens": 16,
        "wall_seconds": 1.0,
        "ttft_seconds": 0.4,
        "mean_itl_seconds": 0.04,
        "decode_tokens_per_second": 25.0,
    }
    runtime = {"cpu_affinity": [], "expert_tensors": {}}
    first = COMMON.build_profile_summary(
        request, _phase_snapshot(), _backend_snapshot(), runtime
    )
    second = copy.deepcopy(first)
    third = copy.deepcopy(first)
    second["request"]["wall_seconds"] = 0.8
    second["request"]["ttft_seconds"] = 0.3
    third["request"]["wall_seconds"] = 0.5
    third["request"]["ttft_seconds"] = 0.2
    third["request"]["decode_tokens_per_second"] = 50.0

    comparison = COMMON.build_repeated_profile_summary([first, second, third])
    markdown = COMMON.render_repeated_profile_markdown(comparison)

    assert comparison["repeat_count"] == 3
    assert comparison["runs"][0]["request_wall_ms"] == pytest.approx(1000.0)
    assert comparison["runs"][2]["request_wall_ms"] == pytest.approx(500.0)
    change = comparison["first_to_last_change_percent"]
    assert change["ttft_ms"] == pytest.approx(-50.0)
    assert change["decode_tokens_per_second"] == pytest.approx(100.0)
    assert "Run 1" in markdown
    assert "run-03/cpu_profile_summary.md" in markdown


def test_repeated_profile_summary_requires_a_run():
    with pytest.raises(ValueError, match="at least one run"):
        COMMON.build_repeated_profile_summary([])


def test_latency_only_summary_reports_total_performance_without_moe_metrics():
    requests = [
        {
            "run_index": 1,
            "wall_seconds": 3.0,
            "ttft_seconds": 1.0,
            "mean_itl_seconds": 0.5,
            "decode_tokens_per_second": 2.0,
        },
        {
            "run_index": 2,
            "wall_seconds": 2.0,
            "ttft_seconds": 0.8,
            "mean_itl_seconds": 0.4,
            "decode_tokens_per_second": 2.5,
        },
    ]

    comparison = COMMON.build_latency_only_comparison(requests)
    markdown = COMMON.render_latency_only_markdown(comparison)

    assert comparison["profile_mode"] == "off"
    assert comparison["wall_seconds"]["median"] == pytest.approx(2.5)
    assert comparison["decode_tokens_per_second"]["mean"] == pytest.approx(2.25)
    assert "CPU MoE Observer-free Performance" in markdown
    assert "2.500 tok/s" in markdown


def test_prefill_only_profile_renders_empty_decode_bucket():
    phase = _phase_snapshot()
    backend = _backend_snapshot()
    for layer in phase["layers"]:
        bucket = layer["buckets"]["single_token_forward"]
        bucket["calls"] = 0
        bucket["tokens"] = 0
        bucket["active_experts_mean"] = None
        for timing in bucket["timing"].values():
            timing["total_ms"] = 0.0
    for layer in backend["layers"]:
        bucket = layer["buckets"]["single_token_forward"]
        bucket["calls"] = 0
        bucket["tokens"] = 0
        bucket["routed_slots"] = 0
        bucket["active_experts_mean"] = None
        for timing in bucket["timing"].values():
            timing["total_ms"] = 0.0
            timing["mean_ms"] = None
    request = {
        "input_tokens": 128,
        "output_tokens": 1,
        "wall_seconds": 0.5,
        "ttft_seconds": 0.5,
        "mean_itl_seconds": None,
        "decode_tokens_per_second": None,
    }
    summary = COMMON.build_profile_summary(
        request, phase, backend, {"cpu_affinity": [], "expert_tensors": {}}
    )
    comparison = COMMON.build_repeated_profile_summary([summary])

    assert summary["buckets"]["decode"]["calls_per_layer"] == 0
    assert summary["buckets"]["decode"]["backend_ms_per_step"] is None
    assert "Decode" in COMMON.render_profile_markdown(summary)
    assert "n/a" in COMMON.render_repeated_profile_markdown(comparison)

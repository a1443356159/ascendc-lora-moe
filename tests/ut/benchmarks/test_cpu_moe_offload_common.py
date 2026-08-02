# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

COMMON_PATH = Path(__file__).parents[3] / "benchmarks" / "cpu_moe_offload" / "common.py"
SPEC = importlib.util.spec_from_file_location("cpu_moe_offload_benchmark_common", COMMON_PATH)
assert SPEC is not None and SPEC.loader is not None
COMMON = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = COMMON
SPEC.loader.exec_module(COMMON)


def test_build_repeated_token_prompt_has_exact_length_and_bos():
    prompt = COMMON.build_repeated_token_prompt([10, 11, 12], target_length=8, bos_token_id=1)

    assert prompt == [1, 10, 11, 12, 10, 11, 12, 10]


@pytest.mark.parametrize("target_length", (0, -1))
def test_build_repeated_token_prompt_rejects_invalid_length(target_length: int):
    with pytest.raises(ValueError, match="target_length"):
        COMMON.build_repeated_token_prompt([1], target_length, bos_token_id=None)


def test_extract_integers_handles_signs_and_separators():
    assert COMMON.extract_integers("结果是 -1,024，另一个是 +36。") == (-1024, 36)


def test_correctness_accepts_expected_integer_anywhere_in_nonempty_output():
    result = COMMON.evaluate_correctness("37 × 24 = 888", expected_integer=888)

    assert result["passed"]
    assert result["answer_match"]


def test_correctness_requires_nonempty_natural_language_output():
    result = COMMON.evaluate_correctness("   ", expected_integer=None)

    assert not result["passed"]


def test_parse_cases_guards_expensive_p5():
    with pytest.raises(ValueError, match="--allow-p5"):
        COMMON.parse_benchmark_cases("correctness", "p5", allow_p5=False)

    cases = COMMON.parse_benchmark_cases("correctness", "p5", allow_p5=True)
    assert [case.name for case in cases] == ["p5"]


def test_profile_token_budget_is_small_and_suite_aware():
    assert COMMON.resolve_max_num_batched_tokens((), override=None) == 128

    p0 = COMMON.parse_benchmark_cases("correctness", "p0", allow_p5=False)
    assert COMMON.resolve_max_num_batched_tokens(p0, override=None) == 128

    smoke = COMMON.parse_benchmark_cases("smoke", None, allow_p5=False)
    assert COMMON.resolve_max_num_batched_tokens(smoke, override=None) == 1024


def test_profile_token_budget_allows_a_positive_override():
    assert COMMON.resolve_max_num_batched_tokens((), override=256) == 256

    with pytest.raises(ValueError, match="must be positive"):
        COMMON.resolve_max_num_batched_tokens((), override=0)


def test_latency_metrics_use_engine_timestamps():
    request_metrics = SimpleNamespace(
        first_token_latency=2.0,
        first_token_ts=10.0,
        last_token_ts=14.0,
        is_corrupted=False,
    )

    result = COMMON.calculate_latency_metrics(
        input_tokens=100,
        output_tokens=5,
        wall_seconds=7.0,
        request_metrics=request_metrics,
    )

    assert result["ttft_seconds"] == 2.0
    assert result["prefill_tokens_per_second"] == 50.0
    assert result["decode_seconds"] == 4.0
    assert result["decode_tokens_per_second"] == 1.0
    assert result["mean_itl_seconds"] == 1.0


def test_summarize_records_ignores_warmups():
    records = [
        {
            "case": "p0",
            "phase": "warmup",
            "input_tokens": 128,
            "output_tokens": 16,
            "wall_seconds": 100.0,
        },
        {
            "case": "p0",
            "phase": "measured",
            "input_tokens": 128,
            "output_tokens": 16,
            "wall_seconds": 2.0,
            "ttft_seconds": 1.0,
            "decode_tokens_per_second": 15.0,
            "mean_itl_seconds": 1 / 15,
            "peak_process_tree_rss_gib": 3.0,
        },
    ]

    summary = COMMON.summarize_records(records)

    assert len(summary) == 1
    assert summary[0]["runs"] == 1
    assert summary[0]["wall_seconds_mean"] == 2.0

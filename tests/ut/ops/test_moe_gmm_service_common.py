# SPDX-License-Identifier: Apache-2.0

import argparse
import importlib.util
from pathlib import Path

import pytest

COMMON_PATH = Path(__file__).parents[3] / "benchmarks" / "ops" / "moe_gmm_service_common.py"
SPEC = importlib.util.spec_from_file_location("moe_gmm_service_common", COMMON_PATH)
assert SPEC is not None and SPEC.loader is not None
COMMON = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COMMON)

SUMMARY_PATH = Path(__file__).parents[3] / "benchmarks" / "ops" / "summarize_moe_gmm_service.py"
SUMMARY_SPEC = importlib.util.spec_from_file_location("summarize_moe_gmm_service", SUMMARY_PATH)
assert SUMMARY_SPEC is not None and SUMMARY_SPEC.loader is not None
SUMMARY = importlib.util.module_from_spec(SUMMARY_SPEC)
SUMMARY_SPEC.loader.exec_module(SUMMARY)


@pytest.mark.parametrize(
    "quantile, expected",
    [(0.5, 8.0), (0.95, 16.0), (1.0, 16.0)],
)
def test_nearest_rank_percentile(quantile, expected):
    samples = [float(value) for value in range(1, 17)]
    assert COMMON.nearest_rank_percentile(samples, quantile) == expected


@pytest.mark.parametrize("samples, quantile", [([], 0.5), ([1.0], 0), ([1.0], 1.1)])
def test_nearest_rank_percentile_rejects_invalid_inputs(samples, quantile):
    with pytest.raises(ValueError):
        COMMON.nearest_rank_percentile(samples, quantile)


@pytest.mark.parametrize("value", ["0", "-1"])
def test_positive_int_rejects_non_positive_values(value):
    with pytest.raises(argparse.ArgumentTypeError, match="positive integer"):
        COMMON.positive_int(value)


def test_run_batch_uses_shared_metrics(monkeypatch):
    def fake_request(index, *, base_url, max_tokens, include_content):
        assert base_url == "http://service"
        assert max_tokens == 128
        assert include_content is False
        return {
            "index": index,
            "elapsed_s": float(index + 1),
            "completion_tokens": 2,
        }

    monkeypatch.setattr(COMMON, "request_completion", fake_request)
    result = COMMON.run_batch(
        base_url="http://service",
        request_count=16,
        concurrency=4,
        max_tokens=128,
        include_content=False,
    )

    assert result["total_completion_tokens"] == 32
    assert result["latency_p50_s"] == 8.5
    assert result["latency_p95_s"] == 16.0
    assert result["successes"] == 16
    assert len(result["rows"]) == 16


@pytest.mark.parametrize(
    "overrides",
    [
        {"request_count": 0},
        {"concurrency": 0},
        {"max_tokens": 0},
    ],
)
def test_run_batch_rejects_non_positive_dimensions(overrides):
    arguments = {
        "base_url": "http://service",
        "request_count": 1,
        "concurrency": 1,
        "max_tokens": 1,
        "include_content": False,
    }
    arguments.update(overrides)
    with pytest.raises(ValueError, match="must be positive"):
        COMMON.run_batch(**arguments)


def test_service_summary_rejects_mismatched_protocols():
    legacy = {"protocol": {"concurrency": 16}}
    optimized = {"protocol": {"concurrency": 8}}
    with pytest.raises(ValueError, match="different benchmark protocols"):
        SUMMARY._validate_protocols(legacy, optimized)

# SPDX-License-Identifier: Apache-2.0

"""Shared workload and metrics helpers for MoE GMM service benchmarks."""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import statistics
import time
from functools import partial

import requests

BACKENDS = ("legacy", "optimized", "auto")
DEFAULT_BASE_URL = "http://127.0.0.1:8012"
REQUEST_TIMEOUT_S = 300
MODELS = ("lora_a", "lora_b", "lora_c", "lora_d", "lora_e")
SENTENCE = (
    "Analyze the remote sensing scene carefully and describe spatial relationships, "
    "visible structures, likely land use, environmental context, and evidence supporting "
    "each conclusion."
)
PROMPT = " ".join(((SENTENCE + " ") * 20).split()[:300])


def positive_int(value: str) -> int:
    """Parse a strictly positive integer for an argparse option."""
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")
    return parsed


def nearest_rank_percentile(samples: list[float], quantile: float) -> float:
    """Return a nearest-rank percentile from a non-empty sample."""
    if not samples:
        raise ValueError("cannot calculate a percentile from an empty sample")
    if not 0 < quantile <= 1:
        raise ValueError(f"quantile must be in (0, 1], got {quantile}")
    ordered = sorted(samples)
    return ordered[math.ceil(quantile * len(ordered)) - 1]


def request_completion(
    index: int,
    *,
    base_url: str,
    max_tokens: int,
    include_content: bool,
) -> dict[str, object]:
    """Send one deterministic completion request from the mixed-LoRA workload."""
    model = MODELS[index % len(MODELS)]
    started = time.perf_counter()
    response = requests.post(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": PROMPT}],
            "temperature": 0,
            "max_tokens": max_tokens,
            "min_tokens": max_tokens,
        },
        timeout=REQUEST_TIMEOUT_S,
    )
    elapsed = time.perf_counter() - started
    response.raise_for_status()
    body = response.json()
    choice = body["choices"][0]
    result: dict[str, object] = {
        "index": index,
        "model": model,
        "elapsed_s": elapsed,
        "completion_tokens": body.get("usage", {}).get("completion_tokens", 0),
        "finish_reason": choice.get("finish_reason"),
    }
    if include_content:
        result["content"] = choice["message"]["content"]
    return result


def run_batch(
    *,
    base_url: str,
    request_count: int,
    concurrency: int,
    max_tokens: int,
    include_content: bool,
) -> dict[str, object]:
    """Run one concurrent service batch and calculate common acceptance metrics."""
    for name, value in (
        ("request_count", request_count),
        ("concurrency", concurrency),
        ("max_tokens", max_tokens),
    ):
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")
    request = partial(
        request_completion,
        base_url=base_url,
        max_tokens=max_tokens,
        include_content=include_content,
    )
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        rows = list(executor.map(request, range(request_count)))
    elapsed = time.perf_counter() - started
    latencies = [float(row["elapsed_s"]) for row in rows]
    total_tokens = sum(int(row["completion_tokens"]) for row in rows)
    return {
        "elapsed_s": elapsed,
        "total_completion_tokens": total_tokens,
        "throughput_tok_s": total_tokens / elapsed,
        "latency_p50_s": statistics.median(latencies),
        "latency_p95_s": nearest_rank_percentile(latencies, 0.95),
        "successes": len(rows),
        "rows": rows,
    }


__all__ = [
    "BACKENDS",
    "DEFAULT_BASE_URL",
    "MODELS",
    "PROMPT",
    "nearest_rank_percentile",
    "positive_int",
    "request_completion",
    "run_batch",
]

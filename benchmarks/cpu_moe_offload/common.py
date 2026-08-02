# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from statistics import mean, median
from typing import Any, Sequence


@dataclass(frozen=True)
class CorrectnessCase:
    name: str
    prompt: str
    expected_integer: int | None
    max_tokens: int


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    input_tokens: int
    output_tokens: int
    warmups: int
    repeats: int
    purpose: str


CORRECTNESS_CASES = (
    CorrectnessCase(
        name="multiply",
        prompt="只输出最终整数，不要解释：37 × 24 等于多少？",
        expected_integer=888,
        max_tokens=32,
    ),
    CorrectnessCase(
        name="inventory",
        prompt=(
            "仓库原有 125 箱货物，运出 37 箱，又运入 18 箱。"
            "只输出仓库现在的箱数，不要解释。"
        ),
        expected_integer=106,
        max_tokens=32,
    ),
    CorrectnessCase(
        name="short_explanation",
        prompt="用两句话解释为什么下雨后地面会变湿。",
        expected_integer=None,
        max_tokens=96,
    ),
)


BENCHMARK_CASES = {
    "p0": BenchmarkCase("p0", 128, 16, 1, 3, "startup smoke"),
    "p1": BenchmarkCase("p1", 1024, 128, 1, 3, "initial decode baseline"),
    "p2": BenchmarkCase("p2", 4096, 32, 1, 3, "medium prefill"),
    "p3": BenchmarkCase("p3", 16384, 1, 0, 1, "long-context TTFT"),
    "p4": BenchmarkCase("p4", 16384, 128, 0, 1, "long-context decode"),
    "p5": BenchmarkCase("p5", 16384, 1024, 0, 1, "target throughput"),
}

CORRECTNESS_MAX_NUM_BATCHED_TOKENS = 128
PERFORMANCE_MAX_NUM_BATCHED_TOKENS = 1024


SUITE_CASES = {
    "correctness": (),
    "smoke": ("p0", "p1", "p2"),
    "long": ("p3", "p4"),
    "all": ("p0", "p1", "p2", "p3", "p4"),
}


_INTEGER_PATTERN = re.compile(r"[-+]?\d[\d,，]*")


def parse_benchmark_cases(
    suite: str,
    explicit_cases: str | None,
    allow_p5: bool,
) -> tuple[BenchmarkCase, ...]:
    if suite not in SUITE_CASES:
        raise ValueError(f"unknown suite {suite!r}")
    names = (
        tuple(name.strip().lower() for name in explicit_cases.split(",") if name.strip())
        if explicit_cases
        else SUITE_CASES[suite]
    )
    unknown = sorted(set(names).difference(BENCHMARK_CASES))
    if unknown:
        raise ValueError(f"unknown benchmark cases: {', '.join(unknown)}")
    if "p5" in names and not allow_p5:
        raise ValueError("p5 requires --allow-p5 because it generates 1024 tokens")
    if len(names) != len(set(names)):
        raise ValueError("benchmark case names must not be repeated")
    return tuple(BENCHMARK_CASES[name] for name in names)


def suite_runs_correctness(suite: str) -> bool:
    return suite in ("correctness", "smoke", "all")


def resolve_max_num_batched_tokens(
    cases: Sequence[BenchmarkCase],
    override: int | None,
) -> int:
    if override is not None:
        if override <= 0:
            raise ValueError("max_num_batched_tokens must be positive")
        return override
    if not cases:
        return CORRECTNESS_MAX_NUM_BATCHED_TOKENS
    largest_input = max(case.input_tokens for case in cases)
    return min(PERFORMANCE_MAX_NUM_BATCHED_TOKENS, largest_input)


def build_repeated_token_prompt(
    seed_token_ids: Sequence[int],
    target_length: int,
    bos_token_id: int | None,
) -> list[int]:
    if target_length <= 0:
        raise ValueError("target_length must be positive")
    if not seed_token_ids:
        raise ValueError("seed_token_ids must not be empty")

    prefix = [bos_token_id] if bos_token_id is not None else []
    remaining = target_length - len(prefix)
    if remaining < 0:
        raise ValueError("target_length is too small for the BOS token")
    repeats = math.ceil(remaining / len(seed_token_ids)) if remaining else 0
    return prefix + (list(seed_token_ids) * repeats)[:remaining]


def extract_integers(text: str) -> tuple[int, ...]:
    values = []
    for match in _INTEGER_PATTERN.finditer(text):
        normalized = match.group(0).replace(",", "").replace("，", "")
        values.append(int(normalized))
    return tuple(values)


def evaluate_correctness(text: str, expected_integer: int | None) -> dict[str, Any]:
    stripped = text.strip()
    integers = extract_integers(stripped)
    nonempty = bool(stripped)
    answer_match = expected_integer is None or expected_integer in integers
    return {
        "nonempty": nonempty,
        "extracted_integers": list(integers),
        "expected_integer": expected_integer,
        "answer_match": answer_match,
        "passed": nonempty and answer_match,
    }


def calculate_latency_metrics(
    input_tokens: int,
    output_tokens: int,
    wall_seconds: float,
    request_metrics: Any | None,
) -> dict[str, float | bool | None]:
    ttft = None
    decode_seconds = None
    is_corrupted = None
    if request_metrics is not None:
        candidate_ttft = float(getattr(request_metrics, "first_token_latency", 0.0))
        if candidate_ttft > 0:
            ttft = candidate_ttft
        first_token_ts = float(getattr(request_metrics, "first_token_ts", 0.0))
        last_token_ts = float(getattr(request_metrics, "last_token_ts", 0.0))
        if output_tokens > 1 and first_token_ts > 0 and last_token_ts >= first_token_ts:
            decode_seconds = last_token_ts - first_token_ts
        is_corrupted = bool(getattr(request_metrics, "is_corrupted", False))

    if decode_seconds is None and ttft is not None and output_tokens > 1:
        decode_seconds = max(0.0, wall_seconds - ttft)

    prefill_tps = input_tokens / ttft if ttft else None
    decode_tokens = max(0, output_tokens - 1)
    decode_tps = decode_tokens / decode_seconds if decode_seconds else None
    mean_itl = decode_seconds / decode_tokens if decode_tokens and decode_seconds is not None else None

    return {
        "wall_seconds": wall_seconds,
        "ttft_seconds": ttft,
        "decode_seconds": decode_seconds,
        "prefill_tokens_per_second": prefill_tps,
        "decode_tokens_per_second": decode_tps,
        "mean_itl_seconds": mean_itl,
        "output_tokens_per_second": output_tokens / wall_seconds if wall_seconds else None,
        "total_tokens_per_second": (
            (input_tokens + output_tokens) / wall_seconds if wall_seconds else None
        ),
        "is_corrupted": is_corrupted,
    }


def summarize_records(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        if record.get("phase") != "measured":
            continue
        grouped.setdefault(str(record["case"]), []).append(record)

    summaries = []
    for case_name, case_records in grouped.items():
        row: dict[str, Any] = {
            "case": case_name,
            "runs": len(case_records),
            "input_tokens": case_records[0]["input_tokens"],
            "output_tokens_mean": mean(record["output_tokens"] for record in case_records),
        }
        for key in (
            "wall_seconds",
            "ttft_seconds",
            "decode_tokens_per_second",
            "mean_itl_seconds",
            "peak_process_tree_rss_gib",
        ):
            values = [record.get(key) for record in case_records]
            numeric_values = [float(value) for value in values if value is not None]
            row[f"{key}_mean"] = mean(numeric_values) if numeric_values else None
            row[f"{key}_median"] = median(numeric_values) if numeric_values else None
        summaries.append(row)
    return summaries


def case_to_dict(case: CorrectnessCase | BenchmarkCase) -> dict[str, Any]:
    return asdict(case)

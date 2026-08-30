#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Summarize legacy-vs-optimized MoE service acceptance results."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

DEFAULT_REFERENCE_THROUGHPUT = 533.5093023833803
DEFAULT_HARD_THROUGHPUT = 560.18
DEFAULT_TARGET_THROUGHPUT = 576.19


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("legacy", type=Path)
    parser.add_argument("optimized", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixed-legacy", type=Path)
    parser.add_argument("--fixed-optimized", type=Path)
    parser.add_argument("--all-legacy", type=Path)
    parser.add_argument("--reference-throughput", type=float, default=DEFAULT_REFERENCE_THROUGHPUT)
    parser.add_argument("--hard-throughput", type=float, default=DEFAULT_HARD_THROUGHPUT)
    parser.add_argument("--target-throughput", type=float, default=DEFAULT_TARGET_THROUGHPUT)
    args = parser.parse_args()
    if bool(args.fixed_legacy) != bool(args.fixed_optimized):
        parser.error("--fixed-legacy and --fixed-optimized must be provided together")
    return args


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _change_percent(new: float, old: float) -> float:
    return (new / old - 1) * 100


def _reduction_percent(new: float, old: float) -> float:
    return (1 - new / old) * 100


def _indexed_rows(payload: dict) -> dict[tuple, tuple]:
    return {
        (round_result["round"], row["index"], row["model"]): (
            row["completion_tokens"],
            row["finish_reason"],
            row["content"],
        )
        for round_result in payload["scored"]
        for row in round_result["rows"]
    }


def _stable_request_count(payload: dict) -> int:
    outputs: dict[tuple, set[str]] = {}
    for round_result in payload["scored"]:
        for row in round_result["rows"]:
            outputs.setdefault((row["index"], row["model"]), set()).add(row["content"])
    return sum(len(contents) == 1 for contents in outputs.values())


def _validate_protocols(legacy: dict, optimized: dict) -> None:
    if legacy["protocol"] != optimized["protocol"]:
        raise ValueError("legacy and optimized results use different benchmark protocols")


def main() -> None:
    args = _parse_args()
    legacy = _load(args.legacy)
    optimized = _load(args.optimized)
    _validate_protocols(legacy, optimized)
    all_legacy = _load(args.all_legacy) if args.all_legacy else None
    legacy_throughput = legacy["median_throughput_tok_s"]
    optimized_throughput = optimized["median_throughput_tok_s"]
    same_build_gain = _change_percent(optimized_throughput, legacy_throughput)
    reference_gain = _change_percent(optimized_throughput, args.reference_throughput)
    p50_reduction = _reduction_percent(optimized["median_latency_p50_s"], legacy["median_latency_p50_s"])
    p95_reduction = _reduction_percent(optimized["median_latency_p95_s"], legacy["median_latency_p95_s"])
    legacy_rows = _indexed_rows(legacy)
    optimized_rows = _indexed_rows(optimized)
    matching_keys = [key for key in legacy_rows if legacy_rows[key] == optimized_rows.get(key)]
    mismatching_keys = [key for key in legacy_rows if legacy_rows[key] != optimized_rows.get(key)]
    deterministic_match = not mismatching_keys and legacy_rows.keys() == optimized_rows.keys()
    fixed_comparison = None
    fixed_outputs_match = deterministic_match
    if args.fixed_legacy:
        fixed_legacy_rows = _indexed_rows(_load(args.fixed_legacy))
        fixed_optimized_rows = _indexed_rows(_load(args.fixed_optimized))
        fixed_matching = [
            key for key in fixed_legacy_rows
            if fixed_legacy_rows[key] == fixed_optimized_rows.get(key)
        ]
        fixed_outputs_match = (
            len(fixed_matching) == len(fixed_legacy_rows)
            and fixed_legacy_rows.keys() == fixed_optimized_rows.keys()
        )
        fixed_comparison = {
            "matching_outputs": len(fixed_matching),
            "total_outputs": len(fixed_legacy_rows),
            "exact_match": fixed_outputs_match,
        }
    mismatch_sample = None
    if mismatching_keys:
        key = mismatching_keys[0]
        legacy_content = legacy_rows[key][2]
        optimized_content = optimized_rows[key][2]
        mismatch_sample = {
            "round_index_model": key,
            "legacy_sha256": hashlib.sha256(legacy_content.encode()).hexdigest(),
            "optimized_sha256": hashlib.sha256(optimized_content.encode()).hexdigest(),
            "legacy_prefix": legacy_content[:200],
            "optimized_prefix": optimized_content[:200],
        }

    checks = {
        "all_requests_successful": all(
            row["successes"] == legacy["protocol"]["requests_per_round"]
            for payload in (legacy, optimized)
            for row in payload["scored"]
        ),
        "fixed_outputs_match": fixed_outputs_match,
        "same_build_throughput_gain_at_least_5_percent": same_build_gain >= 5,
        "reference_throughput_gain_at_least_5_percent": optimized_throughput >= args.hard_throughput,
        "reference_throughput_gain_at_least_8_percent": optimized_throughput >= args.target_throughput,
        "p50_reduction_at_least_3_percent": p50_reduction >= 3,
        "p95_no_regression": p95_reduction >= 0,
    }
    summary = {
        "protocol": optimized["protocol"],
        "reference_throughput_tok_s": args.reference_throughput,
        "hard_throughput_tok_s": args.hard_throughput,
        "target_throughput_tok_s": args.target_throughput,
        "legacy": {
            "throughput_tok_s": legacy_throughput,
            "latency_p50_s": legacy["median_latency_p50_s"],
            "latency_p95_s": legacy["median_latency_p95_s"],
        },
        "optimized": {
            "throughput_tok_s": optimized_throughput,
            "latency_p50_s": optimized["median_latency_p50_s"],
            "latency_p95_s": optimized["median_latency_p95_s"],
        },
        "comparison": {
            "same_build_throughput_gain_percent": same_build_gain,
            "reference_throughput_gain_percent": reference_gain,
            "p50_reduction_percent": p50_reduction,
            "p95_reduction_percent": p95_reduction,
            "matching_scored_outputs": len(matching_keys),
            "total_scored_outputs": len(legacy_rows),
            "legacy_internally_stable_requests": _stable_request_count(legacy),
            "optimized_internally_stable_requests": _stable_request_count(optimized),
            "concurrent_outputs_exact_match": deterministic_match,
            "first_output_mismatch": mismatch_sample,
            "fixed_c1": fixed_comparison,
        },
        "attribution": {
            "all_legacy_throughput_tok_s": (
                all_legacy["median_throughput_tok_s"] if all_legacy else None
            ),
            "lora_auto_moe_legacy_throughput_tok_s": legacy_throughput,
            "lora_auto_moe_optimized_throughput_tok_s": optimized_throughput,
        },
        "checks": checks,
        "hard_gate_pass": all(value for key, value in checks.items() if "8_percent" not in key),
        "target_gate_pass": all(checks.values()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(summary, indent=2) + "\n"
    args.output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()

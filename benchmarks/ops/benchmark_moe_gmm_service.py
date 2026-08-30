#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Run the fixed mixed-LoRA MoE service acceptance workload."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from moe_gmm_service_common import (
    BACKENDS,
    DEFAULT_BASE_URL,
    MODELS,
    PROMPT,
    positive_int,
    run_batch,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=BACKENDS)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--result-root", type=Path, default=Path("/workspace/yyy/results/moe_gmm_service"))
    parser.add_argument("--requests", type=positive_int, default=64)
    parser.add_argument("--concurrency", type=positive_int, default=16)
    parser.add_argument("--max-tokens", type=positive_int, default=128)
    parser.add_argument("--scored-rounds", type=positive_int, default=3)
    return parser.parse_args()


def _round_result(round_index: int, args: argparse.Namespace) -> dict:
    return {
        "round": round_index,
        **run_batch(
            base_url=args.base_url,
            request_count=args.requests,
            concurrency=args.concurrency,
            max_tokens=args.max_tokens,
            include_content=True,
        ),
    }


def main() -> None:
    args = _parse_args()
    args.result_root.mkdir(parents=True, exist_ok=True)
    warmup = _round_result(-1, args)
    print("warmup", json.dumps({key: value for key, value in warmup.items() if key != "rows"}), flush=True)
    scored = []
    for index in range(args.scored_rounds):
        result = _round_result(index, args)
        scored.append(result)
        print("scored", json.dumps({key: value for key, value in result.items() if key != "rows"}), flush=True)

    summary = {
        "backend": args.backend,
        "protocol": {
            "requests_per_round": args.requests,
            "concurrency": args.concurrency,
            "prompt_words": len(PROMPT.split()),
            "max_tokens": args.max_tokens,
            "temperature": 0,
            "warmup_rounds": 1,
            "scored_rounds": args.scored_rounds,
            "models": list(MODELS),
        },
        "median_throughput_tok_s": statistics.median(row["throughput_tok_s"] for row in scored),
        "median_latency_p50_s": statistics.median(row["latency_p50_s"] for row in scored),
        "median_latency_p95_s": statistics.median(row["latency_p95_s"] for row in scored),
        "warmup": warmup,
        "scored": scored,
    }
    target = args.result_root / f"{args.backend}.json"
    target.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        "summary",
        json.dumps({key: value for key, value in summary.items() if key not in {"warmup", "scored"}}),
        flush=True,
    )


if __name__ == "__main__":
    main()

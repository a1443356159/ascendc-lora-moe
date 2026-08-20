#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Run the fixed mixed-LoRA MoE service acceptance workload."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import statistics
import time
from pathlib import Path

import requests

MODELS = ["lora_a", "lora_b", "lora_c", "lora_d", "lora_e"]
SENTENCE = (
    "Analyze the remote sensing scene carefully and describe spatial relationships, "
    "visible structures, likely land use, environmental context, and evidence supporting "
    "each conclusion."
)
PROMPT = " ".join(((SENTENCE + " ") * 20).split()[:300])


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("legacy", "optimized", "auto"))
    parser.add_argument("--base-url", default="http://127.0.0.1:8012")
    parser.add_argument("--result-root", type=Path, default=Path("/workspace/yyy/results/moe_gmm_service"))
    parser.add_argument("--requests", type=int, default=64)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--scored-rounds", type=int, default=3)
    return parser.parse_args()


def _one_request(index: int, args: argparse.Namespace) -> dict:
    started = time.perf_counter()
    response = requests.post(
        f"{args.base_url}/v1/chat/completions",
        json={
            "model": MODELS[index % len(MODELS)],
            "messages": [{"role": "user", "content": PROMPT}],
            "temperature": 0,
            "max_tokens": args.max_tokens,
            "min_tokens": args.max_tokens,
        },
        timeout=300,
    )
    elapsed = time.perf_counter() - started
    response.raise_for_status()
    body = response.json()
    choice = body["choices"][0]
    return {
        "index": index,
        "model": MODELS[index % len(MODELS)],
        "elapsed_s": elapsed,
        "completion_tokens": body.get("usage", {}).get("completion_tokens", 0),
        "finish_reason": choice.get("finish_reason"),
        "content": choice["message"]["content"],
    }


def _round_result(round_index: int, args: argparse.Namespace) -> dict:
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        rows = list(executor.map(lambda index: _one_request(index, args), range(args.requests)))
    elapsed = time.perf_counter() - started
    latencies = sorted(row["elapsed_s"] for row in rows)
    total_tokens = sum(row["completion_tokens"] for row in rows)
    return {
        "round": round_index,
        "elapsed_s": elapsed,
        "total_completion_tokens": total_tokens,
        "throughput_tok_s": total_tokens / elapsed,
        "latency_p50_s": statistics.median(latencies),
        "latency_p95_s": latencies[math.ceil(0.95 * len(latencies)) - 1],
        "successes": len(rows),
        "rows": rows,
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
            "models": MODELS,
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

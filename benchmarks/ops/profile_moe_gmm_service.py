#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Capture a c16 mixed-LoRA MoE decode profile from a vLLM service."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import time
from pathlib import Path

import requests

from benchmark_moe_gmm_service import MODELS, PROMPT


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("legacy", "optimized", "auto"))
    parser.add_argument("--base-url", default="http://127.0.0.1:8012")
    parser.add_argument("--result-root", type=Path, required=True)
    return parser.parse_args()


def _one_request(index: int, max_tokens: int, args: argparse.Namespace) -> dict:
    started = time.perf_counter()
    response = requests.post(
        f"{args.base_url}/v1/chat/completions",
        json={
            "model": MODELS[index % len(MODELS)],
            "messages": [{"role": "user", "content": PROMPT}],
            "temperature": 0,
            "max_tokens": max_tokens,
            "min_tokens": max_tokens,
        },
        timeout=300,
    )
    elapsed = time.perf_counter() - started
    response.raise_for_status()
    body = response.json()
    return {
        "index": index,
        "model": MODELS[index % len(MODELS)],
        "elapsed_s": elapsed,
        "completion_tokens": body.get("usage", {}).get("completion_tokens", 0),
        "finish_reason": body["choices"][0].get("finish_reason"),
    }


def _batch(label: str, max_tokens: int, args: argparse.Namespace) -> dict:
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as executor:
        rows = list(executor.map(lambda index: _one_request(index, max_tokens, args), range(16)))
    elapsed = time.perf_counter() - started
    total_tokens = sum(row["completion_tokens"] for row in rows)
    result = {
        "label": label,
        "elapsed_s": elapsed,
        "total_completion_tokens": total_tokens,
        "throughput_tok_s": total_tokens / elapsed,
        "latency_p50_s": statistics.median(row["elapsed_s"] for row in rows),
        "latency_p95_s": sorted(row["elapsed_s"] for row in rows)[14],
        "rows": rows,
    }
    (args.result_root / f"{label}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}), flush=True)
    return result


def main() -> None:
    args = _parse_args()
    args.result_root.mkdir(parents=True, exist_ok=True)
    _batch(f"{args.backend}_warmup", 32, args)
    response = requests.post(f"{args.base_url}/start_profile", timeout=30)
    response.raise_for_status()
    print("start_profile", response.text, flush=True)
    _batch(f"{args.backend}_capture", 64, args)
    response = requests.post(f"{args.base_url}/stop_profile", timeout=180)
    response.raise_for_status()
    print("stop_profile", response.text, flush=True)


if __name__ == "__main__":
    main()

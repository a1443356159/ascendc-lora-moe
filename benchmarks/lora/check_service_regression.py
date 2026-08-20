#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run deterministic Base/Multi-LoRA service requests and compare token IDs."""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


BASE_MODEL = "/workspace/yyy/models/Qwen3-VL-30B-A3B-Instruct-w8a8"
MODELS = [BASE_MODEL, "lora_a", "lora_b", "lora_c", "lora_d", "lora_e"]
PROMPTS = [
    "用一句话解释什么是遥感。",
    "列出三种常见的卫星轨道。",
    "计算 17 + 25，只输出结果。",
    "为什么云层会影响光学遥感？",
    "简要说明变化检测的用途。",
]


def post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {error.code}: {detail}") from error


def run_requests(base_url: str, timeout: float) -> list[dict[str, Any]]:
    results = []
    endpoint = f"{base_url.rstrip('/')}/v1/chat/completions"
    for model in MODELS:
        for prompt_index, prompt in enumerate(PROMPTS):
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "seed": 0,
                "max_tokens": 16,
                "return_token_ids": True,
            }
            started = time.perf_counter()
            response = post_json(endpoint, payload, timeout)
            latency = time.perf_counter() - started
            choice = response["choices"][0]
            results.append(
                {
                    "model": model,
                    "prompt_index": prompt_index,
                    "prompt": prompt,
                    "token_ids": choice["token_ids"],
                    "text": choice["message"]["content"],
                    "finish_reason": choice["finish_reason"],
                    "latency_seconds": latency,
                }
            )
            print(
                f"{model} prompt={prompt_index} tokens={len(choice['token_ids'])} "
                f"latency={latency:.3f}s",
                flush=True,
            )
    return results


def compare_results(
    baseline: list[dict[str, Any]], candidate: list[dict[str, Any]]
) -> list[str]:
    baseline_by_key = {
        (item["model"], item["prompt_index"]): item for item in baseline
    }
    failures = []
    for item in candidate:
        key = (item["model"], item["prompt_index"])
        expected = baseline_by_key.get(key)
        if expected is None:
            failures.append(f"missing baseline entry: {key}")
        elif item["token_ids"] != expected["token_ids"]:
            failures.append(
                f"token mismatch: {key}: expected={expected['token_ids']} "
                f"actual={item['token_ids']}"
            )
    if len(candidate) != len(baseline):
        failures.append(
            f"result count mismatch: baseline={len(baseline)} candidate={len(candidate)}"
        )
    return failures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8012")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--timeout", type=float, default=120.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    results = run_requests(args.base_url, args.timeout)
    document = {
        "base_url": args.base_url,
        "models": MODELS,
        "prompts": PROMPTS,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if args.compare is None:
        print(f"wrote {len(results)} results to {args.output}")
        return 0

    baseline = json.loads(args.compare.read_text(encoding="utf-8"))["results"]
    failures = compare_results(baseline, results)
    if failures:
        print("\n".join(failures))
        return 1
    print(f"all {len(results)} token-ID results match {args.compare}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

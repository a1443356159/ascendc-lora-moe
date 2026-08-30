#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Capture a c16 mixed-LoRA MoE decode profile from a vLLM service."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import requests

from moe_gmm_service_common import (
    BACKENDS,
    DEFAULT_BASE_URL,
    positive_int,
    run_batch,
)

PROFILE_START_TIMEOUT_S = 30
PROFILE_STOP_TIMEOUT_S = 180


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=BACKENDS)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--requests", type=positive_int, default=16)
    parser.add_argument("--concurrency", type=positive_int, default=16)
    parser.add_argument("--warmup-tokens", type=positive_int, default=32)
    parser.add_argument("--capture-tokens", type=positive_int, default=64)
    return parser.parse_args()


def _batch(label: str, max_tokens: int, args: argparse.Namespace) -> dict:
    result = {
        "label": label,
        **run_batch(
            base_url=args.base_url,
            request_count=args.requests,
            concurrency=args.concurrency,
            max_tokens=max_tokens,
            include_content=False,
        ),
    }
    (args.result_root / f"{label}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}), flush=True)
    return result


@contextmanager
def _profile_session(base_url: str) -> Iterator[None]:
    response = requests.post(
        f"{base_url.rstrip('/')}/start_profile",
        timeout=PROFILE_START_TIMEOUT_S,
    )
    response.raise_for_status()
    print("start_profile", response.text, flush=True)
    try:
        yield
    finally:
        response = requests.post(
            f"{base_url.rstrip('/')}/stop_profile",
            timeout=PROFILE_STOP_TIMEOUT_S,
        )
        response.raise_for_status()
        print("stop_profile", response.text, flush=True)


def main() -> None:
    args = _parse_args()
    args.result_root.mkdir(parents=True, exist_ok=True)
    _batch(f"{args.backend}_warmup", args.warmup_tokens, args)
    with _profile_session(args.base_url):
        _batch(f"{args.backend}_capture", args.capture_tokens, args)


if __name__ == "__main__":
    main()

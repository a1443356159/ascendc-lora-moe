#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Offline Ascend grouped-vs-legacy dense Multi-LoRA microbenchmark."""

from __future__ import annotations

import argparse
import json
import time

import torch

from vllm_ascend.lora.grouped_lora import (
    GroupedLoRAMetadata,
    lora_expand,
    lora_shrink,
)
from vllm_ascend.lora.grouped_lora_dispatch import make_dispatch_key
from vllm_ascend.lora.lora_ops import (
    bgmv_expand_slice,
    bgmv_shrink,
    fused_bgmv_expand3,
    fused_bgmv_shrink3,
)
from vllm_ascend.utils import enable_custom_op


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 4, 8, 16, 32, 64])
    parser.add_argument("--rank", type=int, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--hidden-size", type=int, default=2048)
    parser.add_argument("--output-slices", type=int, nargs="+", default=[4096, 512, 512])
    parser.add_argument("--max-loras", type=int, default=8)
    parser.add_argument("--active-loras", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--json-output")
    return parser.parse_args()


def _measure(fn, warmup: int, iterations: int) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    started = time.perf_counter()
    for _ in range(iterations):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - started) * 1000 / iterations


def _case(args: argparse.Namespace, dtype: torch.dtype, tokens: int, rank: int) -> dict:
    slots = [row % args.active_loras for row in range(tokens)]
    indices = torch.tensor(slots, dtype=torch.long, device="npu")
    metadata = GroupedLoRAMetadata.make(tokens, args.max_loras, "npu")
    metadata.prepare(slots)
    x = torch.randn(tokens, args.hidden_size, dtype=dtype, device="npu")
    a_weights = [
        torch.randn(args.max_loras, 1, rank, args.hidden_size, dtype=dtype, device="npu")
        * 0.01
        for _ in args.output_slices
    ]
    b_weights = [
        torch.randn(args.max_loras, 1, size, rank, dtype=dtype, device="npu") * 0.01
        for size in args.output_slices
    ]
    grouped_buffer = torch.empty(
        len(args.output_slices), tokens, rank, dtype=torch.float32, device="npu"
    )
    legacy_buffer = torch.empty_like(grouped_buffer)
    grouped_output = torch.zeros(tokens, sum(args.output_slices), dtype=dtype, device="npu")
    legacy_output = torch.zeros_like(grouped_output)
    fused_buffer = torch.empty_like(grouped_buffer)
    fused_output = torch.zeros_like(grouped_output)
    op_args = metadata.op_args(tokens)

    def grouped_shrink():
        lora_shrink(x, a_weights, *op_args, grouped_buffer, 1.0)

    def grouped_expand():
        lora_expand(
            grouped_buffer,
            b_weights,
            *op_args,
            grouped_output,
            args.output_slices,
            0,
            True,
        )

    def legacy_shrink():
        for slice_idx in range(len(args.output_slices)):
            bgmv_shrink(x, a_weights[slice_idx], legacy_buffer[slice_idx], indices, 1.0)

    def legacy_expand():
        offset = 0
        for slice_idx, output_size in enumerate(args.output_slices):
            bgmv_expand_slice(
                legacy_buffer[slice_idx],
                b_weights[slice_idx],
                legacy_output,
                indices,
                offset,
                output_size,
                True,
            )
            offset += output_size

    grouped_shrink_ms = _measure(grouped_shrink, args.warmup, args.iterations)
    grouped_expand_ms = _measure(grouped_expand, args.warmup, args.iterations)
    legacy_shrink_ms = _measure(legacy_shrink, args.warmup, args.iterations)
    legacy_expand_ms = _measure(legacy_expand, args.warmup, args.iterations)
    grouped_ms = grouped_shrink_ms + grouped_expand_ms
    legacy_ms = legacy_shrink_ms + legacy_expand_ms
    speedup = legacy_ms / grouped_ms
    key = make_dispatch_key(
        op="linear",
        dtype=dtype,
        rank=rank,
        num_tokens=tokens,
        max_tokens_per_lora=(tokens + args.active_loras - 1) // args.active_loras,
        k=args.hidden_size,
        n=sum(args.output_slices),
        num_slices=len(args.output_slices),
    )
    result = {
        "key": key.__dict__,
        "grouped_ms": grouped_ms,
        "grouped_shrink_ms": grouped_shrink_ms,
        "grouped_expand_ms": grouped_expand_ms,
        "legacy_ms": legacy_ms,
        "legacy_shrink_ms": legacy_shrink_ms,
        "legacy_expand_ms": legacy_expand_ms,
        "speedup": speedup,
        "dispatch": speedup >= 1.05,
    }
    fused_eligible = (
        rank == 32
        and len(args.output_slices) <= 3
        and args.hidden_size <= 11776
        and args.hidden_size % 16 == 0
        and all(size % 2 == 0 for size in args.output_slices)
    )
    if fused_eligible:
        def fused_shrink():
            fused_bgmv_shrink3(x, a_weights, fused_buffer, indices, 1.0)

        def fused_expand():
            fused_bgmv_expand3(
                fused_buffer,
                b_weights,
                fused_output,
                indices,
                args.output_slices,
                0,
                True,
            )

        fused_shrink_ms = _measure(fused_shrink, args.warmup, args.iterations)
        fused_expand_ms = _measure(fused_expand, args.warmup, args.iterations)
        fused_ms = fused_shrink_ms + fused_expand_ms
        result.update(
            fused_ms=fused_ms,
            fused_shrink_ms=fused_shrink_ms,
            fused_expand_ms=fused_expand_ms,
            fused_speedup=legacy_ms / fused_ms,
            fused_shrink_speedup=legacy_shrink_ms / fused_shrink_ms,
            fused_expand_speedup=legacy_expand_ms / fused_expand_ms,
            fused_dispatch=(
                legacy_shrink_ms / fused_shrink_ms >= 1.05
                and legacy_expand_ms / fused_expand_ms >= 1.05
            ),
        )
    return result


def main() -> None:
    args = _parse_args()
    enable_custom_op()
    dtype = getattr(torch, args.dtype)
    results = [
        _case(args, dtype, tokens, rank)
        for rank in args.rank
        for tokens in args.tokens
    ]
    payload = {"minimum_speedup": 1.05, "results": results}
    print(json.dumps(payload, indent=2))
    if args.json_output:
        with open(args.json_output, "w", encoding="utf-8") as output_file:
            json.dump(payload, output_file, indent=2)
            output_file.write("\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Benchmark W8A8 MoE GMM1+GMM2 with count and cumulative metadata.

The benchmark is model agnostic: K, N, expert count, routed-row buckets and
expert-token distributions are command-line inputs.  Run it with a single NPU
visible, for example ``ASCEND_RT_VISIBLE_DEVICES=2 python ...``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu
from vllm.forward_context import override_forward_context

from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.ops.fused_moe.moe_mlp import quant_apply_mlp
from vllm_ascend.utils import enable_custom_op


DISTRIBUTIONS = ("balanced", "empty", "hotspot", "severe_skew")
FRACTAL_NZ = 29


def build_expert_counts(rows: int, experts: int, distribution: str) -> list[int]:
    """Build a deterministic expert histogram whose sum is ``rows``."""
    if rows <= 0:
        raise ValueError(f"rows must be positive, got {rows}")
    if experts <= 0:
        raise ValueError(f"experts must be positive, got {experts}")
    if distribution not in DISTRIBUTIONS:
        raise ValueError(f"distribution must be one of {DISTRIBUTIONS}, got {distribution!r}")

    if distribution == "balanced":
        active_experts = experts
        head_rows = 0
    elif distribution == "empty":
        active_experts = max(1, experts // 4)
        head_rows = 0
    elif distribution == "hotspot":
        active_experts = experts
        head_rows = max(1, rows // 2)
    else:
        active_experts = experts
        head_rows = max(1, rows * 9 // 10)

    counts = [0] * experts
    remaining = rows
    if head_rows:
        counts[0] = head_rows
        remaining -= head_rows
        first = 1
    else:
        first = 0

    destinations = list(range(first, active_experts))
    if not destinations:
        counts[0] += remaining
        return counts
    quotient, remainder = divmod(remaining, len(destinations))
    for offset, expert in enumerate(destinations):
        counts[expert] += quotient + (offset < remainder)
    return counts


def _measure_ms(fn: Callable[[], torch.Tensor], warmup: int, iterations: int) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    started = time.perf_counter()
    for _ in range(iterations):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - started) * 1000 / iterations


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hidden-size", type=int, default=2048, help="GMM K dimension")
    parser.add_argument("--intermediate-size", type=int, default=768, help="GMM2 K / expert N dimension")
    parser.add_argument("--experts", type=int, default=128)
    parser.add_argument("--rows", type=int, nargs="+", default=[8, 32, 64, 128, 256, 512])
    parser.add_argument("--distributions", nargs="+", choices=DISTRIBUTIONS, default=list(DISTRIBUTIONS))
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--weight-layout", choices=("nz", "nd"), default="nz")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--atol", type=float, default=0.02)
    parser.add_argument("--rtol", type=float, default=0.02)
    parser.add_argument("--json-output", type=Path)
    return parser.parse_args()


def _make_weights(args: argparse.Namespace, dtype: torch.dtype):
    generator = torch.Generator(device="npu")
    generator.manual_seed(args.seed)
    w1 = torch.randint(
        -32,
        32,
        (args.experts, args.hidden_size, 2 * args.intermediate_size),
        dtype=torch.int8,
        device="npu",
        generator=generator,
    )
    w2 = torch.randint(
        -32,
        32,
        (args.experts, args.intermediate_size, args.hidden_size),
        dtype=torch.int8,
        device="npu",
        generator=generator,
    )
    if args.weight_layout == "nz":
        w1 = torch_npu.npu_format_cast(w1, FRACTAL_NZ)
        w2 = torch_npu.npu_format_cast(w2, FRACTAL_NZ)
    w1_scale = torch.full((args.experts, 2 * args.intermediate_size), 1e-3, dtype=dtype, device="npu")
    w2_scale = torch.full((args.experts, args.hidden_size), 1e-3, dtype=dtype, device="npu")
    return w1, w1_scale, [w2], [w2_scale]


def _run_case(
    args: argparse.Namespace,
    dtype: torch.dtype,
    weights,
    rows: int,
    distribution: str,
) -> dict:
    counts_cpu = build_expert_counts(rows, args.experts, distribution)
    count_group_list = torch.tensor(counts_cpu, dtype=torch.int64, device="npu")
    cumulative_group_list = count_group_list.cumsum(dim=0)
    hidden_states = torch.randn(rows, args.hidden_size, dtype=dtype, device="npu") * 0.02
    quantized_hidden_states, dynamic_scale = torch_npu.npu_dynamic_quant(hidden_states)
    w1, w1_scale, w2, w2_scale = weights

    def apply(group_list: torch.Tensor, group_list_type: int) -> torch.Tensor:
        output, _ = quant_apply_mlp(
            hidden_states=quantized_hidden_states.clone(),
            w1=w1,
            w1_scale=w1_scale,
            w2=w2,
            w2_scale=w2_scale,
            group_list=group_list,
            group_list_type=group_list_type,
            dynamic_scale=dynamic_scale,
            fusion=True,
            dynamic_eplb=False,
        )
        return output

    legacy_output = apply(count_group_list, 1)
    optimized_output = apply(cumulative_group_list, 0)
    torch.npu.synchronize()
    torch.testing.assert_close(optimized_output, legacy_output, atol=args.atol, rtol=args.rtol)
    absolute_diff = (optimized_output.float() - legacy_output.float()).abs()
    max_abs_diff = absolute_diff.max().item()
    mean_abs_diff = absolute_diff.mean().item()
    unequal_elements = torch.count_nonzero(optimized_output != legacy_output).item()

    legacy_ms = _measure_ms(lambda: apply(count_group_list, 1), args.warmup, args.iterations)
    optimized_ms = _measure_ms(lambda: apply(cumulative_group_list, 0), args.warmup, args.iterations)
    speedup = legacy_ms / optimized_ms
    return {
        "key": {
            "dtype": args.dtype,
            "quant": "w8a8",
            "k": args.hidden_size,
            "n": args.intermediate_size,
            "experts": args.experts,
            "routed_rows": rows,
            "distribution": distribution,
            "weight_layout": args.weight_layout,
        },
        "expert_counts": counts_cpu,
        "empty_experts": counts_cpu.count(0),
        "legacy_ms": legacy_ms,
        "optimized_ms": optimized_ms,
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "unequal_elements": unequal_elements,
        "speedup": speedup,
        "auto_eligible": speedup >= 1.05,
    }


def main() -> None:
    args = _parse_args()
    if not enable_custom_op():
        raise RuntimeError("The vLLM Ascend custom operators are unavailable")
    torch.npu.config.allow_internal_format = True
    dtype = getattr(torch, args.dtype)
    weights = _make_weights(args, dtype)
    benchmark_context = SimpleNamespace(moe_comm_type=MoECommType.ALLGATHER)
    with override_forward_context(benchmark_context):
        results = [
            _run_case(args, dtype, weights, rows, distribution)
            for rows in args.rows
            for distribution in args.distributions
        ]
    payload = {
        "minimum_auto_speedup": 1.05,
        "all_auto_eligible": all(result["auto_eligible"] for result in results),
        "results": results,
    }
    serialized = json.dumps(payload, indent=2)
    print(serialized)
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(serialized + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

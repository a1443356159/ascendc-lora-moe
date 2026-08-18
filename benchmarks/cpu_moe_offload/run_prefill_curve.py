#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""Run a multi-size, multi-thread CPU MoE Prefill scaling matrix."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from prefill_curve_common import (  # noqa: E402
    build_curve_point,
    build_curve_summary,
    build_latency_curve_point,
    curve_csv_rows,
    render_curve_markdown,
)
from run_cpu_profile import (  # noqa: E402
    configure_environment,
    create_llm,
    environment_snapshot,
    run_profile_workload,
    validate_args as validate_profile_args,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Profile CPU MoE Prefill at several token and persistent-thread "
            "sizes while loading one engine per backend/thread configuration."
        )
    )
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--input-tokens", type=int, nargs="+", default=(128, 512, 2048, 4096)
    )
    parser.add_argument(
        "--numa-threads", type=int, nargs="+", default=(24, 96, 168)
    )
    parser.add_argument(
        "--numa-backend",
        choices=("packed_numa", "packed_numa_tp"),
        default="packed_numa",
        help=(
            "NUMA backend used for every curve point. Select packed_numa_tp "
            "to measure the current Decode backend and prepacked sidecar path."
        ),
    )
    parser.add_argument("--output-tokens", type=int, default=1)
    parser.add_argument(
        "--execution-mode", choices=("eager", "compile"), default="eager"
    )
    parser.add_argument(
        "--profile-mode", choices=("detailed", "off"), default="detailed"
    )
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=0,
        help="Defaults to the largest input size so the main curve is unchunked.",
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cpu-cpuset", required=True)
    parser.add_argument("--packed-neon-threads", type=int, default=20)
    parser.add_argument("--cpu-decode-threads-per-numa", type=int, default=4)
    parser.add_argument("--cpu-decode-spin-us", type=int, default=5000)
    parser.add_argument(
        "--skip-packed-neon-reference",
        action="store_true",
        help="Skip packed_neon reference runs at the smallest and largest inputs.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/workspace/lyt/results/cpu-moe-prefill-curve"),
    )
    parser.add_argument("--print-plan", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--worker-backend",
        choices=("packed_neon", "packed_numa", "packed_numa_tp"),
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--worker-threads", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--worker-output-dir", type=Path, help=argparse.SUPPRESS)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.input_tokens or any(tokens <= 0 for tokens in args.input_tokens):
        raise ValueError("input-tokens must contain positive values")
    if len(set(args.input_tokens)) != len(args.input_tokens):
        raise ValueError("input-tokens must not contain duplicates")
    if not args.numa_threads or any(
        threads <= 0 or threads > 256 for threads in args.numa_threads
    ):
        raise ValueError("numa-threads must contain values in [1,256]")
    if len(set(args.numa_threads)) != len(args.numa_threads):
        raise ValueError("numa-threads must not contain duplicates")
    if args.packed_neon_threads <= 0 or args.packed_neon_threads > 256:
        raise ValueError("packed-neon-threads must be in [1,256]")
    if args.output_tokens <= 0:
        raise ValueError("output-tokens must be positive")
    if args.warmup_runs < 0 or args.repeats <= 0:
        raise ValueError("warmup-runs must be non-negative and repeats positive")
    budget = _resolved_token_budget(args)
    if budget < max(args.input_tokens):
        raise ValueError(
            "max-num-batched-tokens must cover the largest input for the "
            "non-chunked Prefill curve"
        )
    if args.max_model_len < max(args.input_tokens) + args.output_tokens:
        raise ValueError("max-model-len must cover the largest request")
    if args.execution_mode == "compile" and args.numa_backend != "packed_numa_tp":
        raise ValueError("compile execution requires --numa-backend packed_numa_tp")
    if args.execution_mode == "compile" and args.profile_mode != "off":
        raise ValueError("compile execution requires --profile-mode off")
    if args.worker and (
        args.worker_backend is None
        or args.worker_threads is None
        or args.worker_output_dir is None
    ):
        raise ValueError("worker mode requires backend, threads, and output directory")


def build_matrix(args: argparse.Namespace) -> list[dict[str, Any]]:
    inputs = sorted(args.input_tokens)
    matrix = [
        {
            "backend": args.numa_backend,
            "threads": threads,
            "input_tokens": inputs,
        }
        for threads in sorted(args.numa_threads)
    ]
    if not args.skip_packed_neon_reference:
        matrix.append(
            {
                "backend": "packed_neon",
                "threads": args.packed_neon_threads,
                "input_tokens": sorted({inputs[0], inputs[-1]}),
            }
        )
    return matrix


def print_plan(args: argparse.Namespace) -> None:
    print(
        json.dumps(
            {
                "matrix": build_matrix(args),
                "execution_mode": args.execution_mode,
                "profile_mode": args.profile_mode,
                "output_tokens": args.output_tokens,
                "warmup_runs": args.warmup_runs,
                "measured_repeats": args.repeats,
                "max_num_batched_tokens": _resolved_token_budget(args),
                "max_model_len": args.max_model_len,
                "engine_processes": len(build_matrix(args)),
                "resident_npu_experts": 0,
            },
            indent=2,
        )
    )


def make_output_dir(args: argparse.Namespace) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.output_root / f"{timestamp}-p0-prefill-curve"
    output_dir.mkdir(parents=True, exist_ok=False)
    return output_dir


def build_worker_profile_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        model=args.model,
        input_tokens=max(args.input_tokens),
        output_tokens=args.output_tokens,
        execution_mode=args.execution_mode,
        profile_mode=args.profile_mode,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=_resolved_token_budget(args),
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=args.seed,
        warmup_runs=args.warmup_runs,
        repeats=args.repeats,
        cpu_backend=args.worker_backend,
        cpu_threads=args.worker_threads,
        cpu_decode_threads_per_numa=args.cpu_decode_threads_per_numa,
        cpu_decode_spin_us=args.cpu_decode_spin_us,
        cpu_cpuset=(
            args.cpu_cpuset
            if args.worker_backend in ("packed_numa", "packed_numa_tp")
            else None
        ),
        cpu_worker_trace=False,
        cpu_scheduler_trace=False,
        cpu_numa_page_audit=False,
        scheduler_trace_root=None,
        scheduler_trace_cpus=None,
        scheduler_trace_buffer_kb=8192,
        output_root=args.output_root,
        output_dir=None,
        print_plan=False,
    )


def run_worker(args: argparse.Namespace) -> int:
    profile_args = build_worker_profile_args(args)
    validate_profile_args(profile_args)
    configure_environment(profile_args)
    output_dir = args.worker_output_dir
    output_dir.mkdir(parents=True, exist_ok=False)
    write_json(output_dir / "environment.json", environment_snapshot(profile_args))
    write_json(
        output_dir / "case_plan.json",
        {
            "backend": args.worker_backend,
            "threads": args.worker_threads,
            "input_tokens": sorted(args.input_tokens),
            "output_tokens": args.output_tokens,
            "execution_mode": args.execution_mode,
            "profile_mode": args.profile_mode,
            "warmup_runs_per_input": args.warmup_runs,
            "measured_repeats_per_input": args.repeats,
            "max_num_batched_tokens": profile_args.max_num_batched_tokens,
        },
    )
    print(
        f"Loading engine for {args.worker_backend}/{args.worker_threads} threads",
        flush=True,
    )
    llm = create_llm(profile_args)
    points = []
    for input_tokens in sorted(args.input_tokens):
        point_dir = output_dir / (
            f"in{input_tokens}-out{args.output_tokens}-r{args.repeats}"
        )
        point_dir.mkdir()
        print(
            f"Prefill point: input={input_tokens}, backend={args.worker_backend}, "
            f"threads={args.worker_threads}",
            flush=True,
        )
        result = run_profile_workload(
            llm,
            args=profile_args,
            input_tokens=input_tokens,
            output_tokens=args.output_tokens,
            output_dir=point_dir,
            workload="p0-prefill-curve",
        )
        point_builder = (
            build_curve_point
            if profile_args.profile_mode == "detailed"
            else build_latency_curve_point
        )
        point_values = (
            {"summaries": result["summaries"]}
            if profile_args.profile_mode == "detailed"
            else {"requests": result["requests"]}
        )
        points.append(
            point_builder(
                backend=args.worker_backend,
                threads=args.worker_threads,
                input_tokens=input_tokens,
                **point_values,
            )
        )
        _write_curve_outputs(output_dir, build_curve_summary(points), "case")
    return 0


def run_matrix(args: argparse.Namespace) -> int:
    output_dir = make_output_dir(args)
    matrix = build_matrix(args)
    write_json(
        output_dir / "matrix_plan.json",
        {
            "model": args.model,
            "matrix": matrix,
            "execution_mode": args.execution_mode,
            "profile_mode": args.profile_mode,
            "output_tokens": args.output_tokens,
            "warmup_runs": args.warmup_runs,
            "repeats": args.repeats,
            "max_num_batched_tokens": _resolved_token_budget(args),
            "max_model_len": args.max_model_len,
        },
    )
    all_points = []
    for case in matrix:
        case_dir = output_dir / f"{case['backend']}-t{case['threads']}"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--model",
            args.model,
            "--input-tokens",
            *(str(value) for value in case["input_tokens"]),
            "--numa-threads",
            *(str(value) for value in args.numa_threads),
            "--numa-backend",
            args.numa_backend,
            "--output-tokens",
            str(args.output_tokens),
            "--execution-mode",
            args.execution_mode,
            "--profile-mode",
            args.profile_mode,
            "--warmup-runs",
            str(args.warmup_runs),
            "--repeats",
            str(args.repeats),
            "--max-model-len",
            str(args.max_model_len),
            "--max-num-batched-tokens",
            str(_resolved_token_budget(args)),
            "--gpu-memory-utilization",
            str(args.gpu_memory_utilization),
            "--seed",
            str(args.seed),
            "--cpu-cpuset",
            args.cpu_cpuset,
            "--cpu-decode-threads-per-numa",
            str(args.cpu_decode_threads_per_numa),
            "--cpu-decode-spin-us",
            str(args.cpu_decode_spin_us),
            "--worker-backend",
            case["backend"],
            "--worker-threads",
            str(case["threads"]),
            "--worker-output-dir",
            str(case_dir),
            "--skip-packed-neon-reference",
        ]
        print(
            f"Starting matrix case {case['backend']}/{case['threads']} threads",
            flush=True,
        )
        subprocess.run(command, check=True)
        case_curve = json.loads(
            (case_dir / "case_summary.json").read_text(encoding="utf-8")
        )
        all_points.extend(case_curve["points"])
        _write_curve_outputs(
            output_dir, build_curve_summary(all_points), "prefill_curve"
        )
    print(f"Completed: {output_dir / 'prefill_curve_summary.md'}", flush=True)
    return 0


def _write_curve_outputs(
    output_dir: Path, curve: dict[str, Any], prefix: str
) -> None:
    write_json(output_dir / f"{prefix}_summary.json", curve)
    (output_dir / f"{prefix}_summary.md").write_text(
        render_curve_markdown(curve), encoding="utf-8"
    )
    rows = curve_csv_rows(curve)
    with (output_dir / f"{prefix}_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _resolved_token_budget(args: argparse.Namespace) -> int:
    return args.max_num_batched_tokens or max(args.input_tokens)


def main() -> int:
    args = parse_args()
    validate_args(args)
    if args.print_plan:
        print_plan(args)
        return 0
    if args.worker:
        return run_worker(args)
    return run_matrix(args)


if __name__ == "__main__":
    raise SystemExit(main())

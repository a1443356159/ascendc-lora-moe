#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""Replay representative CPU MoE Prefill layers without loading vLLM or NPU."""

from __future__ import annotations

import os

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import median, pstdev
from typing import Any

import torch
from safetensors import safe_open

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from prefill_replay_common import (  # noqa: E402
    build_consistency_report,
    describe_counts,
    render_replay_markdown,
    representative_expert_counts,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_TIMING_NAMES = (
    "validation",
    "output_init",
    "expert_discovery",
    "dispatch_gather",
    "w13_weight_cast",
    "w13_gemm",
    "activation",
    "w2_weight_cast",
    "w2_gemm",
    "weighted_reduction",
    "output_cast",
    "unattributed",
    "backend_total",
)


def _load_numa_topology_module():
    path = (
        REPO_ROOT
        / "vllm_ascend"
        / "ops"
        / "fused_moe"
        / "cpu_offload"
        / "numa_topology.py"
    )
    spec = importlib.util.spec_from_file_location("_cpu_moe_replay_topology", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load NUMA topology helper from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


NUMA_TOPOLOGY = _load_numa_topology_module()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "CPU-only single-layer replay using expert-M histograms captured "
            "by a complete vLLM Prefill curve."
        )
    )
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="One FP32 sidecar layer-XXX.safetensors file.",
    )
    parser.add_argument(
        "--input-tokens", type=int, nargs="+", default=(128, 512, 2048, 4096)
    )
    parser.add_argument(
        "--numa-threads", type=int, nargs="+", default=(24, 96, 168)
    )
    parser.add_argument("--cpu-cpuset", required=True)
    parser.add_argument("--packed-neon-threads", type=int, default=20)
    parser.add_argument(
        "--neon-cpuset",
        default="",
        help=(
            "Optional process affinity for packed_neon. By default it is "
            "recovered from the full profile runtime snapshot."
        ),
    )
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/workspace/lyt/results/cpu-moe-prefill-replay"),
    )
    parser.add_argument("--skip-packed-neon-reference", action="store_true")
    parser.add_argument("--print-plan", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--worker-backend",
        choices=("packed_neon", "packed_numa"),
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--worker-threads", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.trace_root.is_dir():
        raise ValueError(f"trace-root is not a directory: {args.trace_root}")
    if not args.weights.is_file():
        raise ValueError(f"weights file does not exist: {args.weights}")
    if not args.input_tokens or any(value <= 1 for value in args.input_tokens):
        raise ValueError("input-tokens must contain Prefill sizes greater than one")
    if not args.numa_threads or any(
        value <= 0 or value > 256 for value in args.numa_threads
    ):
        raise ValueError("numa-threads must contain values in [1,256]")
    if args.packed_neon_threads <= 0 or args.packed_neon_threads > 256:
        raise ValueError("packed-neon-threads must be in [1,256]")
    if args.warmup_runs < 0 or args.repeats <= 0:
        raise ValueError("warmup-runs must be non-negative and repeats positive")
    if args.worker and (
        args.worker_backend is None
        or args.worker_threads is None
        or args.worker_output is None
    ):
        raise ValueError("worker mode requires backend, threads, and output")


def _curve_path(trace_root: Path) -> Path:
    path = trace_root / "prefill_curve_summary.json"
    if not path.is_file():
        raise ValueError(f"missing full curve summary: {path}")
    return path


def _profile_for_input(trace_root: Path, input_tokens: int) -> Path:
    matches = sorted(
        trace_root.glob(f"packed_numa-t*/in{input_tokens}-out1-r*/cpu_profile.json")
    )
    if not matches:
        matches = sorted(
            trace_root.glob(f"*/in{input_tokens}-out*-r*/cpu_profile.json")
        )
    if not matches:
        raise ValueError(f"no full profile trace for input={input_tokens}")
    return matches[0]


def _load_route_trace(trace_root: Path, input_tokens: int) -> dict[str, Any]:
    path = _profile_for_input(trace_root, input_tokens)
    profile = json.loads(path.read_text(encoding="utf-8"))
    run = profile["runs"][0]
    prefill = run["summary"]["buckets"]["prefill"]
    expert_m = prefill["routing_distributions"]["expert_m"]
    return {
        "source": str(path),
        "histogram": expert_m["histogram"],
        "active_experts": round(float(prefill["active_experts_per_call"]["mean"])),
        "runtime_cpu_affinity": run.get("runtime", {}).get("cpu_affinity", []),
    }


def _load_weights(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    with safe_open(path, framework="pt", device="cpu") as weights:
        keys = set(weights.keys())
        if keys != {"w13_weight", "w2_weight"}:
            raise ValueError(f"unexpected FP32 sidecar tensors: {sorted(keys)}")
        w13 = weights.get_tensor("w13_weight")
        w2 = weights.get_tensor("w2_weight")
    if w13.dtype != torch.float32 or w2.dtype != torch.float32:
        raise ValueError("replay weights must be FP32")
    return w13, w2


def _routing_tensors(
    counts: list[int], hidden_size: int, topk: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ids = [expert for expert, count in enumerate(counts) for _ in range(count)]
    tokens = len(ids) // topk
    generator = torch.Generator().manual_seed(seed)
    hidden_states = torch.randn(
        tokens, hidden_size, generator=generator, dtype=torch.bfloat16
    )
    topk_ids = torch.tensor(ids, dtype=torch.int64).reshape(tokens, topk)
    topk_weights = torch.full((tokens, topk), 1.0 / topk, dtype=torch.float32)
    return hidden_states, topk_ids, topk_weights


def _load_cpu_extension() -> None:
    matches = sorted((REPO_ROOT / "vllm_ascend").glob("_cpu_moe_ext*.so"))
    if not matches:
        raise RuntimeError(
            "optional CPU MoE extension is not built; run the independent "
            "CPU extension build first"
        )
    torch.ops.load_library(str(matches[0]))


def _run_forward(
    backend: str,
    threads: int,
    topology: Any | None,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    packed_w13: torch.Tensor,
    packed_w2: torch.Tensor,
) -> tuple[torch.Tensor, list[int]]:
    if backend == "packed_numa":
        assert topology is not None
        if not hasattr(
            torch.ops._C_ascend, "cpu_moe_packed_forward_numa_phased"
        ):
            raise RuntimeError(
                "packed_numa replay requires rebuilding the optional CPU "
                "MoE extension with phased task scheduling"
            )
        phased_forward = torch.ops._C_ascend.cpu_moe_packed_forward_numa_phased
        output, timings, _ = phased_forward(
            hidden_states,
            topk_ids,
            topk_weights,
            packed_w13,
            packed_w2,
            list(topology.cpu_ids),
            list(topology.node_offsets),
            True,
        )
    else:
        output, timings = torch.ops._C_ascend.cpu_moe_packed_forward(
            hidden_states,
            topk_ids,
            topk_weights,
            packed_w13,
            packed_w2,
            threads,
            True,
        )
    values = [int(value) for value in timings.tolist()]
    if len(values) != len(BACKEND_TIMING_NAMES):
        raise RuntimeError("CPU MoE extension returned an unknown timing schema")
    return output, values


def run_worker(args: argparse.Namespace) -> int:
    _load_cpu_extension()
    trace_rows = {
        tokens: _load_route_trace(args.trace_root, tokens)
        for tokens in sorted(args.input_tokens)
    }
    if args.worker_backend == "packed_neon":
        cpuset = args.neon_cpuset.strip()
        if not cpuset:
            affinity = next(iter(trace_rows.values()))["runtime_cpu_affinity"]
            cpuset = ",".join(str(cpu) for cpu in affinity)
        if cpuset:
            os.sched_setaffinity(0, set(NUMA_TOPOLOGY.parse_cpu_set(cpuset)))
        topology = None
    else:
        topology = NUMA_TOPOLOGY.discover_numa_topology(
            args.cpu_cpuset, args.worker_threads
        )

    print(f"Loading replay weights from {args.weights}", flush=True)
    source_w13, source_w2 = _load_weights(args.weights)
    num_experts, gate_up, hidden_size = source_w13.shape
    if source_w2.shape[0] != num_experts or source_w2.shape[1] != hidden_size:
        raise ValueError("FP32 sidecar W13/W2 shapes are inconsistent")
    intermediate_size = int(source_w2.shape[2])
    if gate_up != 2 * intermediate_size:
        raise ValueError("replay requires a fused Gate+Up W13 projection")
    topk = 8
    print(
        f"Packing one layer for {args.worker_backend}/{args.worker_threads} threads",
        flush=True,
    )
    if args.worker_backend == "packed_numa":
        assert topology is not None
        cpu_ids = list(topology.cpu_ids)
        node_offsets = list(topology.node_offsets)
        torch.ops._C_ascend.cpu_moe_init_persistent_numa_executor(
            source_w13, cpu_ids, node_offsets
        )
        packed_w13 = torch.ops._C_ascend.cpu_moe_pack_weight_numa(
            source_w13, cpu_ids, node_offsets
        )
        packed_w2 = torch.ops._C_ascend.cpu_moe_pack_weight_numa(
            source_w2, cpu_ids, node_offsets
        )
    else:
        packed_w13 = torch.ops._C_ascend.cpu_moe_pack_weight(
            source_w13, args.worker_threads
        )
        packed_w2 = torch.ops._C_ascend.cpu_moe_pack_weight(
            source_w2, args.worker_threads
        )
    del source_w13, source_w2

    points = []
    for input_tokens, trace in trace_rows.items():
        counts = representative_expert_counts(
            trace["histogram"],
            active_experts=trace["active_experts"],
            routed_slots=input_tokens * topk,
            num_experts=num_experts,
            seed=args.seed + input_tokens,
        )
        hidden_states, topk_ids, topk_weights = _routing_tensors(
            counts, hidden_size, topk, args.seed + input_tokens
        )
        print(
            f"Replay input={input_tokens}, backend={args.worker_backend}, "
            f"threads={args.worker_threads}",
            flush=True,
        )
        for _ in range(args.warmup_runs):
            output, _ = _run_forward(
                args.worker_backend,
                args.worker_threads,
                topology,
                hidden_states,
                topk_ids,
                topk_weights,
                packed_w13,
                packed_w2,
            )
            del output
        runs = []
        for run_index in range(1, args.repeats + 1):
            started = time.perf_counter()
            output, timings = _run_forward(
                args.worker_backend,
                args.worker_threads,
                topology,
                hidden_states,
                topk_ids,
                topk_weights,
                packed_w13,
                packed_w2,
            )
            wall_ms = (time.perf_counter() - started) * 1000
            timing = dict(zip(BACKEND_TIMING_NAMES, timings, strict=True))
            gemm_ms = (timing["w13_gemm"] + timing["w2_gemm"]) / 1_000_000
            flops = 2 * input_tokens * topk * hidden_size * (
                gate_up + intermediate_size
            )
            runs.append(
                {
                    "run_index": run_index,
                    "wall_ms": wall_ms,
                    "backend_ms": timing["backend_total"] / 1_000_000,
                    "gemm_ms": gemm_ms,
                    "effective_gflops": flops / (gemm_ms / 1000) / 1e9,
                }
            )
            del output
        medians = {
            name: median(float(run[name]) for run in runs)
            for name in ("wall_ms", "backend_ms", "gemm_ms", "effective_gflops")
        }
        average_wall = sum(float(run["wall_ms"]) for run in runs) / len(runs)
        medians["wall_cov_percent"] = (
            pstdev(float(run["wall_ms"]) for run in runs) / average_wall * 100
            if average_wall
            else 0.0
        )
        points.append(
            {
                "backend": args.worker_backend,
                "threads": args.worker_threads,
                "input_tokens": input_tokens,
                "repeat_count": args.repeats,
                "trace_source": trace["source"],
                "route_distribution": describe_counts(counts),
                "runs": runs,
                "median": medians,
            }
        )
    payload = {"schema_version": 1, "points": points}
    args.worker_output.parent.mkdir(parents=True, exist_ok=True)
    args.worker_output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


def build_matrix(args: argparse.Namespace) -> list[dict[str, Any]]:
    matrix = [
        {
            "backend": "packed_numa",
            "threads": threads,
            "input_tokens": sorted(args.input_tokens),
        }
        for threads in sorted(args.numa_threads)
    ]
    if not args.skip_packed_neon_reference:
        inputs = sorted(args.input_tokens)
        matrix.append(
            {
                "backend": "packed_neon",
                "threads": args.packed_neon_threads,
                "input_tokens": sorted({inputs[0], inputs[-1]}),
            }
        )
    return matrix


def _worker_command(
    args: argparse.Namespace, case: dict[str, Any], output: Path
) -> list[str]:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--trace-root",
        str(args.trace_root),
        "--weights",
        str(args.weights),
        "--input-tokens",
        *(str(value) for value in case["input_tokens"]),
        "--numa-threads",
        *(str(value) for value in args.numa_threads),
        "--cpu-cpuset",
        args.cpu_cpuset,
        "--packed-neon-threads",
        str(args.packed_neon_threads),
        "--warmup-runs",
        str(args.warmup_runs),
        "--repeats",
        str(args.repeats),
        "--seed",
        str(args.seed),
        "--worker-backend",
        case["backend"],
        "--worker-threads",
        str(case["threads"]),
        "--worker-output",
        str(output),
        "--skip-packed-neon-reference",
    ]
    if args.neon_cpuset:
        command.extend(("--neon-cpuset", args.neon_cpuset))
    return command


def run_matrix(args: argparse.Namespace) -> int:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.output_root / f"{timestamp}-single-layer-replay"
    output_dir.mkdir(parents=True, exist_ok=False)
    matrix = build_matrix(args)
    plan = {
        "trace_root": str(args.trace_root),
        "weights": str(args.weights),
        "matrix": matrix,
        "warmup_runs": args.warmup_runs,
        "repeats": args.repeats,
        "cpu_cpuset": args.cpu_cpuset,
        "neon_cpuset": args.neon_cpuset or "recovered from trace",
    }
    (output_dir / "replay_plan.json").write_text(
        json.dumps(plan, indent=2), encoding="utf-8"
    )
    points = []
    for case in matrix:
        worker_output = output_dir / f"{case['backend']}-t{case['threads']}.json"
        print(
            f"Starting replay {case['backend']}/{case['threads']} threads",
            flush=True,
        )
        subprocess.run(_worker_command(args, case, worker_output), check=True)
        points.extend(json.loads(worker_output.read_text(encoding="utf-8"))["points"])
    points.sort(
        key=lambda point: (
            point["input_tokens"],
            point["backend"],
            point["threads"],
        )
    )
    curve = json.loads(_curve_path(args.trace_root).read_text(encoding="utf-8"))
    result = {
        "schema_version": 1,
        "point_count": len(points),
        "points": points,
        "consistency": build_consistency_report(points, curve),
    }
    (output_dir / "prefill_replay_summary.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    (output_dir / "prefill_replay_summary.md").write_text(
        render_replay_markdown(result), encoding="utf-8"
    )
    print(f"Completed: {output_dir / 'prefill_replay_summary.md'}", flush=True)
    return 0


def main() -> int:
    args = parse_args()
    validate_args(args)
    if args.print_plan:
        print(json.dumps({"matrix": build_matrix(args)}, indent=2))
        return 0
    if args.worker:
        return run_worker(args)
    return run_matrix(args)


if __name__ == "__main__":
    raise SystemExit(main())

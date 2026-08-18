#!/usr/bin/env python3

"""Offline-pack persistent FP32 CPU MoE weights for ``packed_numa_tp``."""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
import types
from pathlib import Path


def _load_cpu_offload_modules():
    """Load pure CPU helpers without importing the Ascend plugin package."""
    repository_root = Path(__file__).resolve().parents[1]
    package_paths = {
        "vllm_ascend": repository_root / "vllm_ascend",
        "vllm_ascend.ops": repository_root / "vllm_ascend" / "ops",
        "vllm_ascend.ops.fused_moe": (
            repository_root / "vllm_ascend" / "ops" / "fused_moe"
        ),
        "vllm_ascend.ops.fused_moe.cpu_offload": (
            repository_root
            / "vllm_ascend"
            / "ops"
            / "fused_moe"
            / "cpu_offload"
        ),
    }
    for package_name, package_path in package_paths.items():
        package = types.ModuleType(package_name)
        package.__path__ = [str(package_path)]
        package.__package__ = package_name
        sys.modules[package_name] = package

    modules = {}
    cpu_offload_root = package_paths["vllm_ascend.ops.fused_moe.cpu_offload"]
    for short_name in ("fp32_weights", "numa_topology", "packed_weights"):
        module_name = f"vllm_ascend.ops.fused_moe.cpu_offload.{short_name}"
        spec = importlib.util.spec_from_file_location(
            module_name, cpu_offload_root / f"{short_name}.py"
        )
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Unable to load CPU MoE helper {short_name}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        modules[short_name] = module
    return modules


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a Qwen3-VL CPU-expert FP32 sidecar into the two layouts "
            "used by packed_numa_tp, so engine startup does not repack every layer."
        )
    )
    parser.add_argument(
        "--fp32-sidecar",
        required=True,
        help="Existing output from convert_cpu_moe_experts_fp32.py",
    )
    parser.add_argument(
        "--output", required=True, help="Destination packed sidecar directory"
    )
    topology = parser.add_mutually_exclusive_group(required=True)
    topology.add_argument(
        "--numa-nodes",
        type=int,
        help="NUMA node count selected by the runtime CPU set",
    )
    topology.add_argument(
        "--cpu-set",
        help=(
            "Runtime VLLM_ASCEND_CPU_MOE_CPUSET; derives and validates the "
            "packed NUMA shard count"
        ),
    )
    parser.add_argument(
        "--runtime-threads",
        type=int,
        default=0,
        help=(
            "Runtime VLLM_ASCEND_CPU_MOE_THREADS used with --cpu-set; "
            "0 selects the whole CPU set"
        ),
    )
    parser.add_argument(
        "--model",
        help="Optional source model directory used to verify checkpoint fingerprints",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="PyTorch packing threads; 0 keeps the current PyTorch default",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Validate and reuse completed files from an interrupted conversion",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and report output size without writing files",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    os.environ.setdefault("VLLM_PLUGINS", "")

    import torch

    modules = _load_cpu_offload_modules()
    convert_fp32_sidecar_to_packed_numa_tp = (
        modules["packed_weights"].convert_fp32_sidecar_to_packed_numa_tp
    )
    discover_numa_topology = modules["numa_topology"].discover_numa_topology

    if args.threads < 0:
        raise ValueError(f"--threads must be non-negative, got {args.threads}")
    if args.threads:
        torch.set_num_threads(args.threads)

    numa_node_count = args.numa_nodes
    if args.cpu_set is not None:
        runtime_topology = discover_numa_topology(
            args.cpu_set, args.runtime_threads
        )
        numa_node_count = runtime_topology.node_count
        print(
            "runtime topology: "
            f"nodes={list(runtime_topology.node_ids)}, "
            f"threads_per_node={list(runtime_topology.threads_per_node)}",
            flush=True,
        )
    assert numa_node_count is not None

    started = time.perf_counter()

    def report(message: str) -> None:
        elapsed = time.perf_counter() - started
        print(f"[{elapsed:9.1f}s] {message}", flush=True)

    result = convert_fp32_sidecar_to_packed_numa_tp(
        args.fp32_sidecar,
        args.output,
        numa_node_count=numa_node_count,
        source_model_path=args.model,
        resume=args.resume,
        dry_run=args.dry_run,
        progress=report,
    )
    size_key = "estimated_output_bytes" if args.dry_run else "total_size_bytes"
    gibibytes = result[size_key] / (1024**3)
    action = "estimated" if args.dry_run else "written"
    print(
        f"{action} packed sidecar: {gibibytes:.2f} GiB across "
        f"{result.get('num_layers', len(result.get('layers', [])))} layers; "
        f"NUMA nodes={numa_node_count}",
        flush=True,
    )
    if not args.dry_run:
        print(
            "manifest: "
            f"{Path(args.output).expanduser().resolve() / 'manifest.json'}",
            flush=True,
        )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3

"""Convert local Qwen3-VL routed-expert weights to a persistent FP32 sidecar."""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path


def _load_converter():
    """Load the pure conversion module without activating the NPU plugin."""
    module_path = (
        Path(__file__).resolve().parents[1]
        / "vllm_ascend"
        / "ops"
        / "fused_moe"
        / "cpu_offload"
        / "fp32_weights.py"
    )
    module_name = "_vllm_ascend_cpu_moe_fp32_weights"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load CPU expert converter from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module.convert_cpu_expert_weights_to_fp32


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert only Qwen3-VL routed MoE expert weights from a local "
            "BF16 safetensors checkpoint into CPU-runtime FP32 sidecar files."
        )
    )
    parser.add_argument("--model", required=True, help="Local source model directory")
    parser.add_argument("--output", required=True, help="Destination FP32 sidecar directory")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Validate and reuse completed layer files from an interrupted conversion",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the source and print the estimated output size without writing files",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    convert_cpu_expert_weights_to_fp32 = _load_converter()
    result = convert_cpu_expert_weights_to_fp32(
        args.model,
        args.output,
        resume=args.resume,
        dry_run=args.dry_run,
        progress=print,
    )
    if args.dry_run:
        gibibytes = result["estimated_output_bytes"] / (1024**3)
        print(
            f"validated {result['num_layers']} layers; "
            f"estimated FP32 sidecar size: {gibibytes:.2f} GiB"
        )
    else:
        gibibytes = result["total_size_bytes"] / (1024**3)
        print(
            f"converted {len(result['layers'])} layers; "
            f"FP32 sidecar size: {gibibytes:.2f} GiB"
        )
        print(f"manifest: {Path(args.output).expanduser().resolve() / 'manifest.json'}")


if __name__ == "__main__":
    main()

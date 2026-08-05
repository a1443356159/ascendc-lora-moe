#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from routing_profile_common import (  # noqa: E402
    RoutingProfileCase,
    canonical_worker_snapshot,
    compare_snapshots,
    group_cases,
    load_manifest,
    merge_snapshots,
    select_cases,
    summarize_snapshot,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Task-grouped routed-expert heatmap collection for Qwen3-VL MoE."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", choices=("npu",), default="npu")
    parser.add_argument("--suite", choices=("text", "remote", "all"), default="text")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--profile-size", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--max-samples-per-task", type=int)
    parser.add_argument(
        "--stats-metrics",
        choices=("count", "count_and_mass"),
        default="count",
    )
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-batched-tokens", type=int, default=1024)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/workspace/lyt/results/moe-routing-profile"),
    )
    parser.add_argument("--print-plan", action="store_true")
    return parser.parse_args()


def configure_environment(args: argparse.Namespace) -> None:
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_VERSION", "0.22.1")
    # vLLM V1 serializes the callable passed to LLM.apply_model. This is an
    # offline local runner and only sends the trusted reset/snapshot functions
    # imported from this repository.
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    os.environ["VLLM_ASCEND_MOE_ROUTING_STATS"] = "1"
    os.environ["VLLM_ASCEND_MOE_ROUTING_STATS_METRICS"] = args.stats_metrics
    os.environ["VLLM_ASCEND_CPU_MOE_OFFLOAD"] = "0"
    os.environ["VLLM_ASCEND_MOE_ROUTING_STATS_DEVICE"] = "npu"
    os.environ["VLLM_ASCEND_CPU_MOE_COLLECT_PHASE_METRICS"] = "0"
    os.environ["VLLM_ASCEND_CPU_MOE_PROFILE_DETAILED"] = "0"


def resolve_cases(args: argparse.Namespace) -> tuple[RoutingProfileCase, ...]:
    manifest_cases = load_manifest(args.manifest) if args.manifest else ()
    cases = select_cases(
        suite=args.suite,
        manifest_cases=manifest_cases,
        profile_size=args.profile_size,
        max_samples_per_task=args.max_samples_per_task,
    )
    return cases


def print_plan(args: argparse.Namespace, cases: tuple[RoutingProfileCase, ...]) -> None:
    groups = group_cases(cases)
    print(
        json.dumps(
            {
                "mode": args.mode,
                "suite": args.suite,
                "profile_size": args.profile_size,
                "stats_metrics": args.stats_metrics,
                "tensor_parallel_size": 2,
                "enable_expert_parallel": True,
                "language_model_only": not any(case.images for case in cases),
                "allow_insecure_serialization": True,
                "tasks": {name: [case.id for case in items] for name, items in groups.items()},
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def make_output_dir(args: argparse.Namespace) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = args.output_root / f"{timestamp}-{args.mode}-{args.suite}-{args.profile_size}"
    (output / "routing_stats" / "workers").mkdir(parents=True, exist_ok=False)
    (output / "routing_stats" / "tasks").mkdir()
    return output


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def environment_snapshot(args: argparse.Namespace) -> dict[str, Any]:
    def package_version(name: str) -> str | None:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    def git_value(*arguments: str) -> str | None:
        try:
            return subprocess.run(
                ("git", "-C", str(SCRIPT_DIR.parents[1]), *arguments),
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    tracked_environment = (
        "ASCEND_RT_VISIBLE_DEVICES",
        "SOC_VERSION",
        "OMP_NUM_THREADS",
        "VLLM_ASCEND_CPU_MOE_OFFLOAD",
        "VLLM_ASCEND_MOE_ROUTING_STATS",
        "VLLM_ASCEND_MOE_ROUTING_STATS_DEVICE",
        "VLLM_ASCEND_MOE_ROUTING_STATS_METRICS",
        "VLLM_ASCEND_CPU_MOE_COLLECT_PHASE_METRICS",
        "VLLM_ALLOW_INSECURE_SERIALIZATION",
    )
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "packages": {
            name: package_version(name)
            for name in ("torch", "torch-npu", "vllm", "vllm-ascend", "transformers")
        },
        "environment": {name: os.getenv(name) for name in tracked_environment},
        "repository": {
            "branch": git_value("branch", "--show-current"),
            "commit": git_value("rev-parse", "HEAD"),
            "status": git_value("status", "--short"),
        },
        "topology": {
            "tensor_parallel_size": 2,
            "pipeline_parallel_size": 1,
            "expert_parallel": True,
            "max_num_seqs": 1,
        },
    }


def append_jsonl(path: Path, value: Any) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")


def format_text_prompt(tokenizer: Any, prompt: str) -> str:
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def format_multimodal_prompt(prompt: str, image_count: int) -> str:
    placeholders = "".join(
        "<|vision_start|><|image_pad|><|vision_end|>" for _ in range(image_count)
    )
    return (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{placeholders}{prompt}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def build_input(tokenizer: Any, case: RoutingProfileCase) -> Any:
    if not case.images:
        return format_text_prompt(tokenizer, case.prompt)
    from PIL import Image

    images = []
    for path in case.images:
        with Image.open(path) as image:
            images.append(image.convert("RGB").copy())
    image_value: Any = images[0] if len(images) == 1 else images
    return {
        "prompt": format_multimodal_prompt(case.prompt, len(images)),
        "multi_modal_data": {"image": image_value},
    }


def run_case(llm: Any, tokenizer: Any, case: RoutingProfileCase, seed: int) -> dict[str, Any]:
    from vllm import SamplingParams

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=case.max_tokens,
        seed=seed,
    )
    started = time.perf_counter()
    request_output = llm.generate(
        build_input(tokenizer, case), sampling_params=sampling_params, use_tqdm=False
    )[0]
    wall_seconds = time.perf_counter() - started
    completion = request_output.outputs[0]
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "id": case.id,
        "task": case.task,
        "prompt": case.prompt,
        "images": [str(path) for path in case.images],
        "input_tokens": len(request_output.prompt_token_ids or ()),
        "output_tokens": len(completion.token_ids),
        "output_text": completion.text,
        "finish_reason": completion.finish_reason,
        "wall_seconds": wall_seconds,
    }


def write_summary(path: Path, task_snapshots: dict[str, dict[str, Any]]) -> None:
    lines = [
        "# MoE Routing Profile",
        "",
        "| Task | Requests | Layers | Single-token slots | Multi-token slots |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for task, payload in task_snapshots.items():
        snapshot = payload["snapshot"]
        single_slots = sum(
            sum(layer["buckets"]["single_token_forward"]["expert_counts"])
            for layer in snapshot["layers"]
        )
        multi_slots = sum(
            sum(layer["buckets"]["multi_token_forward"]["expert_counts"])
            for layer in snapshot["layers"]
        )
        lines.append(
            f"| {task} | {payload['requests']} | {len(snapshot['layers'])} | "
            f"{single_slots} | {multi_slots} |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    """Run task-isolated routing collection and persist reproducible artifacts."""
    args = parse_args()
    cases = resolve_cases(args)
    configure_environment(args)
    if args.print_plan:
        print_plan(args, cases)
        return 0

    output_dir = make_output_dir(args)
    results_path = output_dir / "results.jsonl"
    write_json(
        output_dir / "run.json",
        {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "arguments": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            "cases": len(cases),
        },
    )
    write_json(output_dir / "environment.json", environment_snapshot(args))
    print(f"Results: {output_dir}", flush=True)

    from vllm import LLM
    from vllm_ascend.ops.fused_moe.routing_stats import (
        reset_moe_routing_stats,
        snapshot_moe_routing_stats,
    )

    has_images = any(case.images for case in cases)
    llm_kwargs: dict[str, Any] = {
        "model": args.model,
        "tensor_parallel_size": 2,
        "pipeline_parallel_size": 1,
        "enable_expert_parallel": True,
        "enforce_eager": True,
        "enable_prefix_caching": False,
        "max_num_seqs": 1,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "enable_chunked_prefill": True,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "seed": args.seed,
        "disable_log_stats": False,
        "language_model_only": not has_images,
    }
    if has_images:
        llm_kwargs["limit_mm_per_prompt"] = {"image": 2}
        llm_kwargs["mm_processor_kwargs"] = {
            "min_pixels": 28 * 28,
            "max_pixels": 1280 * 28 * 28,
            "fps": 1,
        }
    llm = LLM(**llm_kwargs)
    tokenizer = llm.get_tokenizer()
    grouped = group_cases(cases)
    task_snapshots: dict[str, dict[str, Any]] = {}

    for task, task_cases in grouped.items():
        print(f"[{task}] reset and run {len(task_cases)} request(s)", flush=True)
        llm.apply_model(reset_moe_routing_stats)
        for case in task_cases:
            record = run_case(llm, tokenizer, case, args.seed)
            append_jsonl(results_path, record)
            print(
                f"[{task}] {case.id}: input={record['input_tokens']} "
                f"output={record['output_tokens']} wall={record['wall_seconds']:.3f}s",
                flush=True,
            )
        worker_snapshots = llm.apply_model(snapshot_moe_routing_stats)
        for rank, snapshot in enumerate(worker_snapshots):
            write_json(
                output_dir / "routing_stats" / "workers" / f"{task}-rank{rank}.json",
                snapshot,
            )
        canonical = canonical_worker_snapshot(worker_snapshots)
        payload: dict[str, Any] = {
            "task": task,
            "requests": len(task_cases),
            "case_ids": [case.id for case in task_cases],
            "snapshot": canonical,
            "summary": summarize_snapshot(canonical),
        }
        task_snapshots[task] = payload
        write_json(output_dir / "routing_stats" / "tasks" / f"{task}.json", payload)

    aggregate_members: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for task, payload in task_snapshots.items():
        if task.startswith("general_"):
            aggregate_members["general_text"].append(payload["snapshot"])
        if task == "remote_domain_text":
            aggregate_members["remote_domain_text"].append(payload["snapshot"])
        if task in {
            "scene_classification",
            "object_inventory",
            "spatial_relation",
            "detailed_caption",
            "temporal_change_detection",
        }:
            aggregate_members["remote_image_all"].append(payload["snapshot"])
        if task == "remote_domain_text" or task in {
            "scene_classification",
            "object_inventory",
            "spatial_relation",
            "detailed_caption",
            "temporal_change_detection",
        }:
            aggregate_members["remote_all"].append(payload["snapshot"])

    aggregates = {
        name: merge_snapshots(snapshots)
        for name, snapshots in aggregate_members.items()
        if snapshots
    }
    for name, snapshot in aggregates.items():
        write_json(
            output_dir / "routing_stats" / f"{name}.json",
            {"snapshot": snapshot, "summary": summarize_snapshot(snapshot)},
        )
    if "general_text" in aggregates and "remote_all" in aggregates:
        write_json(
            output_dir / "routing_stats" / "comparison.json",
            compare_snapshots(
                "general_text",
                aggregates["general_text"],
                "remote_all",
                aggregates["remote_all"],
            ),
        )
    write_summary(output_dir / "routing_stats" / "summary.md", task_snapshots)
    print(f"Completed: {output_dir / 'routing_stats' / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

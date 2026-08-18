#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""Repeated-request HPC profiler for CPU MoE backends."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from common import build_repeated_token_prompt, calculate_latency_metrics  # noqa: E402
from cpu_profile_common import (  # noqa: E402
    build_latency_only_comparison,
    build_profile_summary,
    build_repeated_profile_summary,
    render_latency_only_markdown,
    render_profile_markdown,
    render_repeated_profile_markdown,
)
from scheduler_trace import (  # noqa: E402
    TracefsSchedulerCapture,
    parse_cpu_list,
    resolve_decode_trace_cpus,
    write_scheduler_trace_outputs,
)
from worker_trace import write_worker_trace_outputs  # noqa: E402

PROFILE_SEED_TEXT = (
    "This deterministic systems benchmark passage is repeated to create an exact "
    "token workload for CPU MoE performance analysis. "
)
DEFAULT_DECODE_SPIN_US = 5_000
MAX_DECODE_SPIN_US = 50_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Profile repeated deterministic CPU MoE requests with detailed "
            "backend timings."
        )
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--input-tokens", type=int, default=128)
    parser.add_argument("--output-tokens", type=int, default=16)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-batched-tokens", type=int, default=128)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=0,
        help="Unmeasured requests to execute before resetting metrics.",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--execution-mode",
        choices=("eager", "compile"),
        default="eager",
        help=(
            "Execution mode. compile enables the experimental PIECEWISE "
            "CPU MoE graph boundary."
        ),
    )
    parser.add_argument(
        "--profile-mode",
        choices=("detailed", "off"),
        default="detailed",
        help=(
            "detailed collects per-layer CPU metrics; off measures only "
            "request/TTFT/ITL and removes profiling from the hot path."
        ),
    )
    parser.add_argument(
        "--cpu-backend",
        choices=(
            "torch_reference",
            "packed_neon",
            "packed_numa",
            "packed_numa_tp",
        ),
        default="torch_reference",
    )
    parser.add_argument("--cpu-threads", type=int, default=20)
    parser.add_argument(
        "--cpu-decode-threads-per-numa",
        type=int,
        default=4,
        help=(
            "Active workers per NUMA node for packed_numa_tp M=1 Decode "
            "(default: 4)."
        ),
    )
    parser.add_argument(
        "--cpu-decode-spin-us",
        type=int,
        default=DEFAULT_DECODE_SPIN_US,
        help=(
            "Busy-wait budget after packed_numa_tp M=1 Decode work in "
            "microseconds; 0 restores sleep-after-each-layer behavior "
            "(default: 5000)."
        ),
    )
    parser.add_argument(
        "--cpu-cpuset",
        help=(
            "Explicit Linux CPU list for packed NUMA backends, for example "
            "0-143,168-191"
        ),
    )
    parser.add_argument(
        "--cpu-worker-trace",
        action="store_true",
        help=(
            "Collect fixed-size per-worker timelines, Linux TIDs, thread "
            "CPU time and context-switch deltas for packed_numa_tp M=1 "
            "Decode, then write Perfetto/Chrome and Markdown reports."
        ),
    )
    parser.add_argument(
        "--cpu-scheduler-trace",
        action="store_true",
        help=(
            "Capture tracefs sched_switch/sched_wakeup events on active "
            "packed_numa_tp Decode worker CPUs and attribute barrier "
            "off-CPU time to replacement tasks. Implies --cpu-worker-trace."
        ),
    )
    parser.add_argument(
        "--cpu-numa-page-audit",
        action="store_true",
        help=(
            "Query sampled owner-EP and NUMA-TP physical page nodes after "
            "load, after warmup, and after measured requests. The audit "
            "does not migrate pages or enter request timing."
        ),
    )
    parser.add_argument(
        "--scheduler-trace-root",
        type=Path,
        help="Explicit tracefs mount; defaults to /sys/kernel/tracing.",
    )
    parser.add_argument(
        "--scheduler-trace-cpus",
        help=(
            "Explicit CPUs to trace. By default select the first active "
            "decode workers from every NUMA node in --cpu-cpuset."
        ),
    )
    parser.add_argument(
        "--scheduler-trace-buffer-kb",
        type=int,
        default=8192,
        help="Tracefs buffer KiB per traced CPU (default: 8192).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/workspace/lyt/results/cpu-moe-profile"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Write to this exact directory instead of a timestamped child.",
    )
    parser.add_argument("--print-plan", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.input_tokens <= 0 or args.output_tokens <= 0:
        raise ValueError("input-tokens and output-tokens must be positive")
    if args.max_num_batched_tokens <= 0:
        raise ValueError("max-num-batched-tokens must be positive")
    if args.repeats <= 0:
        raise ValueError("repeats must be positive")
    if args.warmup_runs < 0:
        raise ValueError("warmup-runs must be non-negative")
    if args.cpu_threads < 0 or args.cpu_threads > 256:
        raise ValueError("cpu-threads must be in [0,256]")
    if (
        args.cpu_decode_threads_per_numa < 1
        or args.cpu_decode_threads_per_numa > 64
    ):
        raise ValueError("cpu-decode-threads-per-numa must be in [1,64]")
    if (
        args.cpu_decode_spin_us < 0
        or args.cpu_decode_spin_us > MAX_DECODE_SPIN_US
    ):
        raise ValueError(
            f"cpu-decode-spin-us must be in [0,{MAX_DECODE_SPIN_US}]"
        )
    if (
        args.cpu_backend in ("packed_numa", "packed_numa_tp")
        and not args.cpu_cpuset
    ):
        raise ValueError(f"{args.cpu_backend} requires --cpu-cpuset")
    if args.cpu_worker_trace and args.cpu_backend != "packed_numa_tp":
        raise ValueError("cpu-worker-trace requires cpu-backend=packed_numa_tp")
    if args.cpu_numa_page_audit and args.cpu_backend != "packed_numa_tp":
        raise ValueError(
            "cpu-numa-page-audit requires cpu-backend=packed_numa_tp"
        )
    if args.cpu_scheduler_trace and args.cpu_backend != "packed_numa_tp":
        raise ValueError(
            "cpu-scheduler-trace requires cpu-backend=packed_numa_tp"
        )
    if args.cpu_scheduler_trace:
        args.cpu_worker_trace = True
    if args.scheduler_trace_cpus:
        parse_cpu_list(args.scheduler_trace_cpus)
    if args.scheduler_trace_buffer_kb < 1024:
        raise ValueError("scheduler-trace-buffer-kb must be at least 1024")
    if args.max_model_len < args.input_tokens + args.output_tokens:
        raise ValueError("max-model-len must cover input-tokens + output-tokens")
    if args.execution_mode == "compile":
        if args.cpu_backend != "packed_numa_tp":
            raise ValueError(
                "compile execution requires --cpu-backend packed_numa_tp"
            )
        if args.profile_mode == "detailed" and (
            args.cpu_worker_trace
            or args.cpu_scheduler_trace
            or args.cpu_numa_page_audit
        ):
            raise ValueError(
                "compile detailed profiling supports CPU phase and backend "
                "metrics only"
            )
    if args.profile_mode == "off" and (
        args.cpu_worker_trace
        or args.cpu_scheduler_trace
        or args.cpu_numa_page_audit
    ):
        raise ValueError(
            "profile-mode=off cannot collect worker, scheduler, or NUMA-page traces"
        )


def configure_environment(args: argparse.Namespace) -> None:
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_VERSION", "0.22.1")
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    os.environ["VLLM_BATCH_INVARIANT"] = "0"
    os.environ["VLLM_ASCEND_CPU_MOE_OFFLOAD"] = "1"
    os.environ["VLLM_ASCEND_CPU_MOE_BACKEND"] = args.cpu_backend
    os.environ["VLLM_ASCEND_CPU_MOE_THREADS"] = str(args.cpu_threads)
    os.environ["VLLM_ASCEND_CPU_MOE_DECODE_THREADS_PER_NUMA"] = str(
        args.cpu_decode_threads_per_numa
    )
    os.environ["VLLM_ASCEND_CPU_MOE_DECODE_SPIN_US"] = str(
        args.cpu_decode_spin_us
    )
    if args.cpu_cpuset:
        os.environ["VLLM_ASCEND_CPU_MOE_CPUSET"] = args.cpu_cpuset
    else:
        os.environ.pop("VLLM_ASCEND_CPU_MOE_CPUSET", None)
    os.environ["VLLM_ASCEND_CPU_MOE_NUM_NPU_EXPERTS"] = "0"
    os.environ["VLLM_ASCEND_CPU_MOE_LOG_TIMINGS"] = "0"
    detailed_profile = args.profile_mode == "detailed"
    os.environ["VLLM_ASCEND_CPU_MOE_COMPILE_EXPERIMENT"] = (
        "1" if args.execution_mode == "compile" else "0"
    )
    os.environ["VLLM_ASCEND_CPU_MOE_COLLECT_PHASE_METRICS"] = (
        "1" if detailed_profile else "0"
    )
    os.environ["VLLM_ASCEND_CPU_MOE_PROFILE_DETAILED"] = (
        "1" if detailed_profile else "0"
    )
    os.environ["VLLM_ASCEND_CPU_MOE_WORKER_TRACE"] = (
        "1" if args.cpu_worker_trace else "0"
    )
    os.environ["VLLM_ASCEND_MOE_ROUTING_STATS"] = "0"


def print_plan(args: argparse.Namespace) -> None:
    print(
        json.dumps(
            {
                "workload": "p0",
                "execution_mode": args.execution_mode,
                "profile_mode": args.profile_mode,
                "profile_scope": (
                    "graph_external_cpu_moe"
                    if args.execution_mode == "compile"
                    and args.profile_mode == "detailed"
                    else args.profile_mode
                ),
                "requests": args.repeats,
                "warmup_requests": args.warmup_runs,
                "input_tokens": args.input_tokens,
                "output_tokens": args.output_tokens,
                "tensor_parallel_size": 1,
                "expert_parallel": False,
                "cpu_backend": args.cpu_backend,
                "cpu_threads": args.cpu_threads,
                "cpu_decode_threads_per_numa": (
                    args.cpu_decode_threads_per_numa
                ),
                "cpu_decode_spin_us": args.cpu_decode_spin_us,
                "cpu_cpuset": args.cpu_cpuset,
                "resident_npu_experts": 0,
                "routing_histogram": False,
                "detailed_backend_timing": args.profile_mode == "detailed",
                "worker_trace": args.cpu_worker_trace,
                "worker_scheduler_attribution": args.cpu_worker_trace,
                "linux_scheduler_trace": args.cpu_scheduler_trace,
                "numa_page_audit": args.cpu_numa_page_audit,
                "scheduler_trace_cpus": args.scheduler_trace_cpus,
                "scheduler_trace_buffer_kb": args.scheduler_trace_buffer_kb,
                "max_num_batched_tokens": args.max_num_batched_tokens,
            },
            indent=2,
        )
    )


def make_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        return args.output_dir
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = args.output_root / (
        f"{timestamp}-p0-in{args.input_tokens}-out{args.output_tokens}-r{args.repeats}"
    )
    output.mkdir(parents=True, exist_ok=False)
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
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "GOMP_CPU_AFFINITY",
        "TASK_QUEUE_ENABLE",
        "VLLM_ALLOW_INSECURE_SERIALIZATION",
        "VLLM_BATCH_INVARIANT",
        "VLLM_ASCEND_CPU_MOE_OFFLOAD",
        "VLLM_ASCEND_CPU_MOE_BACKEND",
        "VLLM_ASCEND_CPU_MOE_THREADS",
        "VLLM_ASCEND_CPU_MOE_DECODE_THREADS_PER_NUMA",
        "VLLM_ASCEND_CPU_MOE_DECODE_SPIN_US",
        "VLLM_ASCEND_CPU_MOE_CPUSET",
        "VLLM_ASCEND_CPU_MOE_NUM_NPU_EXPERTS",
        "VLLM_ASCEND_CPU_MOE_LOG_TIMINGS",
        "VLLM_ASCEND_CPU_MOE_COMPILE_EXPERIMENT",
        "VLLM_ASCEND_CPU_MOE_COLLECT_PHASE_METRICS",
        "VLLM_ASCEND_CPU_MOE_PROFILE_DETAILED",
        "VLLM_ASCEND_CPU_MOE_WORKER_TRACE",
        "VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH",
        "VLLM_ASCEND_CPU_MOE_PACKED_WEIGHTS_PATH",
        "VLLM_ASCEND_MOE_ROUTING_STATS",
    )
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "processor": platform.processor(),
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
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }


def create_llm(args: argparse.Namespace):
    """Create one engine that can be reused by one or more profile workloads."""
    from vllm import LLM

    llm_kwargs = {
        "model": args.model,
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "enable_expert_parallel": False,
        "enforce_eager": args.execution_mode == "eager",
        "enable_prefix_caching": False,
        "max_num_seqs": 1,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "enable_chunked_prefill": True,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "seed": args.seed,
        "disable_log_stats": False,
        "language_model_only": True,
    }
    if args.execution_mode == "compile":
        from vllm_ascend.ops.fused_moe.cpu_offload.compile_boundary import (
            build_cpu_moe_compile_splitting_ops,
        )

        llm_kwargs["compilation_config"] = {
            "cudagraph_mode": "PIECEWISE",
            "cudagraph_capture_sizes": [1],
            "splitting_ops": build_cpu_moe_compile_splitting_ops(),
        }
    return LLM(**llm_kwargs)


def build_profile_workload(
    llm,
    *,
    input_tokens: int,
    output_tokens: int,
    seed: int,
):
    """Build an exact-token deterministic request and its sampling config."""
    from vllm import SamplingParams

    tokenizer = llm.get_tokenizer()
    seed_token_ids = tokenizer.encode(PROFILE_SEED_TEXT, add_special_tokens=False)
    prompt_token_ids = build_repeated_token_prompt(
        seed_token_ids,
        input_tokens,
        tokenizer.bos_token_id,
    )
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=output_tokens,
        ignore_eos=True,
        seed=seed,
    )
    return prompt_token_ids, sampling_params


def run_profile_workload(
    llm,
    *,
    args: argparse.Namespace,
    input_tokens: int,
    output_tokens: int,
    output_dir: Path,
    workload: str = "p0",
) -> dict[str, Any]:
    """Execute warmup and measured requests without rebuilding the engine."""
    from vllm_ascend.ops.fused_moe.cpu_offload.backend_metrics import (
        reset_cpu_moe_backend_metrics,
        snapshot_cpu_moe_backend_metrics,
        snapshot_cpu_moe_runtime,
    )
    from vllm_ascend.ops.fused_moe.cpu_offload.numa_page_audit import (
        render_numa_page_audits_markdown,
        snapshot_cpu_moe_numa_page_placement,
    )
    from vllm_ascend.ops.fused_moe.cpu_offload.phase_metrics import (
        reset_cpu_moe_phase_metrics,
        snapshot_cpu_moe_phase_metrics,
    )

    page_audits: list[dict[str, Any]] = []

    def capture_page_audit(stage: str) -> None:
        results = llm.apply_model(snapshot_cpu_moe_numa_page_placement)
        if len(results) != 1:
            raise RuntimeError("NUMA page audit requires exactly one worker")
        report = results[0]
        report["stage"] = stage
        page_audits.append(report)
        write_json(output_dir / "numa_page_audit.json", page_audits)
        (output_dir / "numa_page_audit_summary.md").write_text(
            render_numa_page_audits_markdown(page_audits), encoding="utf-8"
        )
        ratios = ", ".join(
            f"{name}={layout['local_ratio']:.3%}"
            for name, layout in report.get("layouts", {}).items()
        )
        print(f"NUMA page audit {stage}: {ratios}", flush=True)

    prompt_token_ids, sampling_params = build_profile_workload(
        llm,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        seed=args.seed,
    )
    if args.cpu_numa_page_audit:
        capture_page_audit("after_load")
    for warmup_index in range(1, args.warmup_runs + 1):
        print(
            f"Warmup {warmup_index}/{args.warmup_runs}: metrics are not recorded",
            flush=True,
        )
        llm.generate(
            {"prompt_token_ids": prompt_token_ids},
            sampling_params=sampling_params,
            use_tqdm=False,
        )
    if args.cpu_numa_page_audit and args.warmup_runs:
        capture_page_audit("after_warmup")

    profiles = []
    summaries = []
    requests = []
    scheduler_trace_cpus: list[int] = []
    if args.cpu_scheduler_trace:
        scheduler_trace_cpus = (
            parse_cpu_list(args.scheduler_trace_cpus)
            if args.scheduler_trace_cpus
            else resolve_decode_trace_cpus(
                args.cpu_cpuset,
                args.cpu_decode_threads_per_numa,
            )
        )
    for run_index in range(1, args.repeats + 1):
        action = (
            "resetting metrics"
            if args.profile_mode == "detailed"
            else "starting observer-free request"
        )
        print(f"Run {run_index}/{args.repeats}: {action}", flush=True)
        run_dir = output_dir / f"run-{run_index:02d}"
        run_dir.mkdir()
        if args.profile_mode == "detailed":
            llm.apply_model(reset_cpu_moe_phase_metrics)
            llm.apply_model(reset_cpu_moe_backend_metrics)
        scheduler_capture = None
        scheduler_capture_metadata = None
        if args.cpu_scheduler_trace:
            scheduler_capture = TracefsSchedulerCapture(
                run_dir / "scheduler_trace.txt",
                scheduler_trace_cpus,
                tracefs_root=args.scheduler_trace_root,
                buffer_size_kb=args.scheduler_trace_buffer_kb,
            )
            scheduler_capture.start()
        started = time.perf_counter()
        generation_finished = None
        try:
            request_output = llm.generate(
                {"prompt_token_ids": prompt_token_ids},
                sampling_params=sampling_params,
                use_tqdm=False,
            )[0]
        finally:
            generation_finished = time.perf_counter()
            if scheduler_capture is not None:
                scheduler_capture_metadata = scheduler_capture.stop()
        wall_seconds = generation_finished - started
        completion = request_output.outputs[0]
        latency = calculate_latency_metrics(
            input_tokens=len(request_output.prompt_token_ids or ()),
            output_tokens=len(completion.token_ids),
            wall_seconds=wall_seconds,
            request_metrics=request_output.metrics,
        )
        request = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "workload": workload,
            "run_index": run_index,
            "execution_mode": args.execution_mode,
            "profile_mode": args.profile_mode,
            "profile_scope": (
                "graph_external_cpu_moe"
                if args.execution_mode == "compile"
                and args.profile_mode == "detailed"
                else args.profile_mode
            ),
            "input_tokens": len(request_output.prompt_token_ids or ()),
            "output_tokens": len(completion.token_ids),
            "finish_reason": completion.finish_reason,
            "output_text": completion.text,
            "max_num_batched_tokens": args.max_num_batched_tokens,
            "enable_chunked_prefill": True,
            "warmup_runs": args.warmup_runs,
            **latency,
        }

        write_json(run_dir / "request.json", request)
        requests.append(request)
        if args.profile_mode == "detailed":
            phase_results = llm.apply_model(snapshot_cpu_moe_phase_metrics)
            backend_results = llm.apply_model(snapshot_cpu_moe_backend_metrics)
            runtime_results = llm.apply_model(snapshot_cpu_moe_runtime)
            if (
                len(phase_results) != 1
                or len(backend_results) != 1
                or len(runtime_results) != 1
            ):
                raise RuntimeError("CPU profile requires exactly one worker")
            phase_metrics = phase_results[0]
            backend_metrics = backend_results[0]
            runtime = runtime_results[0]
            summary = build_profile_summary(
                request, phase_metrics, backend_metrics, runtime
            )
            profile = {
                "schema_version": 2,
                "request": request,
                "runtime": runtime,
                "phase_metrics": phase_metrics,
                "backend_metrics": backend_metrics,
                "summary": summary,
            }
            if args.cpu_worker_trace:
                trace_summary = write_worker_trace_outputs(run_dir, backend_metrics)
                profile["worker_trace_summary"] = trace_summary
            if args.cpu_scheduler_trace:
                if scheduler_capture_metadata is None:
                    raise RuntimeError("scheduler trace capture did not stop cleanly")
                scheduler_summary = write_scheduler_trace_outputs(
                    run_dir,
                    backend_metrics,
                    run_dir / "scheduler_trace.txt",
                    scheduler_capture_metadata,
                )
                profile["scheduler_trace_summary"] = scheduler_summary
            write_json(run_dir / "cpu_profile.json", profile)
            (run_dir / "cpu_profile_summary.md").write_text(
                render_profile_markdown(summary), encoding="utf-8"
            )
            profiles.append(profile)
            summaries.append(summary)
        print(
            f"Run {run_index}/{args.repeats}: "
            f"wall={request['wall_seconds']:.3f}s, "
            f"ttft={request.get('ttft_seconds')}, "
            f"itl={request.get('mean_itl_seconds')}",
            flush=True,
        )

    if args.cpu_numa_page_audit:
        capture_page_audit("after_requests")

    comparison = (
        build_repeated_profile_summary(summaries)
        if args.profile_mode == "detailed"
        else build_latency_only_comparison(requests)
    )
    write_json(output_dir / "requests.json", requests)
    write_json(
        output_dir / "cpu_profile.json",
        {
            "schema_version": 3,
            "comparison": comparison,
            "runs": profiles if args.profile_mode == "detailed" else requests,
        },
    )
    rendered_comparison = (
        render_repeated_profile_markdown(comparison)
        if args.profile_mode == "detailed"
        else render_latency_only_markdown(comparison)
    )
    (output_dir / "cpu_profile_summary.md").write_text(
        rendered_comparison, encoding="utf-8"
    )
    return {
        "comparison": comparison,
        "profiles": profiles,
        "summaries": summaries,
        "requests": requests,
        "numa_page_audits": page_audits,
    }


def main() -> int:
    """Load once, execute repeated deterministic requests, and write reports."""
    args = parse_args()
    validate_args(args)
    configure_environment(args)
    if args.print_plan:
        print_plan(args)
        return 0
    if args.cpu_scheduler_trace:
        TracefsSchedulerCapture.validate_environment(args.scheduler_trace_root)

    output_dir = make_output_dir(args)
    write_json(output_dir / "environment.json", environment_snapshot(args))
    print(f"Results: {output_dir}", flush=True)

    llm = create_llm(args)
    run_profile_workload(
        llm,
        args=args,
        input_tokens=args.input_tokens,
        output_tokens=args.output_tokens,
        output_dir=output_dir,
    )
    print(f"Completed: {output_dir / 'cpu_profile_summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

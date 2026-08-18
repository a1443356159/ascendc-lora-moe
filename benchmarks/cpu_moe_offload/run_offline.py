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
import threading
import time
from contextlib import AbstractContextManager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    BENCHMARK_CASES,
    CORRECTNESS_CASES,
    SUITE_CASES,
    BenchmarkCase,
    build_repeated_token_prompt,
    calculate_latency_metrics,
    case_to_dict,
    evaluate_correctness,
    parse_benchmark_cases,
    resolve_max_num_batched_tokens,
    suite_runs_correctness,
    summarize_records,
)

DEFAULT_LONG_PROMPT_SEED = (
    "This is a deterministic benchmark passage about systems, mathematics, "
    "hardware, and software. It is repeated only to create a stable token workload. "
)
TRACKED_ENVIRONMENT_VARIABLES = (
    "ASCEND_RT_VISIBLE_DEVICES",
    "ASCEND_VISIBLE_DEVICES",
    "SOC_VERSION",
    "TASK_QUEUE_ENABLE",
    "OMP_NUM_THREADS",
    "VLLM_VERSION",
    "VLLM_BATCH_INVARIANT",
    "VLLM_WORKER_MULTIPROC_METHOD",
    "VLLM_ASCEND_CPU_MOE_OFFLOAD",
    "VLLM_ASCEND_CPU_MOE_BACKEND",
    "VLLM_ASCEND_CPU_MOE_THREADS",
    "VLLM_ASCEND_CPU_MOE_CPUSET",
    "VLLM_ASCEND_CPU_MOE_NUM_NPU_EXPERTS",
    "VLLM_ASCEND_CPU_MOE_LOG_TIMINGS",
    "VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH",
    "VLLM_ASCEND_CPU_MOE_PACKED_WEIGHTS_PATH",
)


class ProcessTreeMemorySampler(AbstractContextManager["ProcessTreeMemorySampler"]):
    def __init__(self, interval_seconds: float) -> None:
        self.interval_seconds = interval_seconds
        self.peak_rss_bytes = 0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> None:
        try:
            import psutil

            process = psutil.Process()
            processes = [process, *process.children(recursive=True)]
            rss_bytes = sum(item.memory_info().rss for item in processes if item.is_running())
            self.peak_rss_bytes = max(self.peak_rss_bytes, rss_bytes)
        except Exception:
            return

    def _run(self) -> None:
        while not self._stop_event.wait(self.interval_seconds):
            self._sample()

    def __enter__(self) -> "ProcessTreeMemorySampler":
        self._sample()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.interval_seconds * 2))
        self._sample()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline correctness and latency baseline for the CPU MoE offload MVP."
    )
    parser.add_argument("--model", required=True, help="Local model path or Hugging Face model ID.")
    parser.add_argument(
        "--mode",
        choices=("offload", "baseline"),
        default="offload",
        help="Enable the CPU MoE MVP or run the unchanged Ascend baseline.",
    )
    parser.add_argument("--suite", choices=tuple(SUITE_CASES), default="correctness")
    parser.add_argument(
        "--cases",
        help="Comma-separated performance cases overriding the suite defaults (p0 through p5).",
    )
    parser.add_argument(
        "--allow-p5",
        action="store_true",
        help="Explicitly permit the expensive 16K-input/1K-output case.",
    )
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--pipeline-parallel-size", type=int, default=1)
    parser.add_argument("--enable-expert-parallel", action="store_true")
    parser.add_argument("--max-model-len", type=int, default=18432)
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        help=(
            "Startup profiling and scheduler token budget. Defaults to 128 for "
            "correctness-only runs and at most 1024 when performance cases are selected."
        ),
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--warmups", type=int, help="Override the warmup count for every case.")
    parser.add_argument("--repeats", type=int, help="Override the measured repeat count for every case.")
    parser.add_argument("--memory-sample-interval", type=float, default=1.0)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/workspace/lyt/results/cpu-moe-offload"),
    )
    parser.add_argument(
        "--print-plan",
        action="store_true",
        help="Print the selected workload and exit without importing vLLM or loading a model.",
    )
    return parser.parse_args()


def configure_environment(args: argparse.Namespace) -> None:
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_VERSION", "0.22.1")
    if args.mode == "offload":
        if args.tensor_parallel_size != 1 or args.pipeline_parallel_size != 1:
            raise ValueError("CPU MoE offload MVP requires TP=1 and PP=1")
        if args.enable_expert_parallel:
            raise ValueError("CPU MoE offload MVP requires expert parallelism to be disabled")
        os.environ["VLLM_ASCEND_CPU_MOE_OFFLOAD"] = "1"
        os.environ["VLLM_BATCH_INVARIANT"] = "0"
        os.environ.setdefault("VLLM_ASCEND_CPU_MOE_BACKEND", "torch_reference")
        os.environ.setdefault("VLLM_ASCEND_CPU_MOE_NUM_NPU_EXPERTS", "0")
    else:
        os.environ["VLLM_ASCEND_CPU_MOE_OFFLOAD"] = "0"


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def git_snapshot(path: Path) -> dict[str, Any]:
    def run(*arguments: str) -> str | None:
        try:
            result = subprocess.run(
                ("git", "-C", str(path), *arguments),
                check=True,
                capture_output=True,
                text=True,
            )
            return result.stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    return {
        "path": str(path),
        "branch": run("branch", "--show-current"),
        "commit": run("rev-parse", "HEAD"),
        "describe": run("describe", "--tags", "--always", "--dirty"),
        "status": run("status", "--short"),
    }


def environment_snapshot(args: argparse.Namespace) -> dict[str, Any]:
    repository_root = SCRIPT_DIR.parents[1]
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "packages": {
            name: package_version(name)
            for name in (
                "torch",
                "torch-npu",
                "vllm",
                "vllm-ascend",
                "transformers",
                "triton",
                "triton-ascend",
            )
        },
        "environment": {name: os.getenv(name) for name in TRACKED_ENVIRONMENT_VARIABLES},
        "repositories": {
            "vllm_ascend": git_snapshot(repository_root),
            "vllm": git_snapshot(Path("/workspace/lyt/vllm-0.22.1")),
        },
    }


def output_directory(args: argparse.Namespace) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = args.output_root / f"{timestamp}-{args.mode}-{args.suite}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def append_jsonl(path: Path, value: Any) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")


def format_chat_prompt(tokenizer: Any, user_prompt: str) -> str:
    messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": user_prompt}],
        }
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generate_once(
    llm: Any,
    prompt: Any,
    sampling_params: Any,
    memory_sample_interval: float,
) -> tuple[Any, float, float]:
    with ProcessTreeMemorySampler(memory_sample_interval) as memory_sampler:
        started = time.perf_counter()
        request_output = llm.generate(prompt, sampling_params=sampling_params, use_tqdm=False)[0]
        elapsed = time.perf_counter() - started
    peak_rss_gib = memory_sampler.peak_rss_bytes / (1024**3)
    return request_output, elapsed, peak_rss_gib


def result_record(
    case_name: str,
    phase: str,
    iteration: int,
    request_output: Any,
    wall_seconds: float,
    peak_rss_gib: float,
) -> dict[str, Any]:
    completion = request_output.outputs[0]
    input_tokens = len(request_output.prompt_token_ids or ())
    output_tokens = len(completion.token_ids)
    metrics = calculate_latency_metrics(input_tokens, output_tokens, wall_seconds, request_output.metrics)
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "case": case_name,
        "phase": phase,
        "iteration": iteration,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "finish_reason": completion.finish_reason,
        "stop_reason": completion.stop_reason,
        "peak_process_tree_rss_gib": peak_rss_gib,
        **metrics,
    }


def run_correctness(
    llm: Any,
    tokenizer: Any,
    results_path: Path,
    memory_sample_interval: float,
    seed: int,
) -> list[dict[str, Any]]:
    from vllm import SamplingParams

    records = []
    for case in CORRECTNESS_CASES:
        prompt = format_chat_prompt(tokenizer, case.prompt)
        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=case.max_tokens,
            seed=seed,
        )
        request_output, elapsed, peak_rss_gib = generate_once(
            llm, prompt, sampling_params, memory_sample_interval
        )
        record = result_record(case.name, "correctness", 0, request_output, elapsed, peak_rss_gib)
        text = request_output.outputs[0].text
        record["prompt"] = case.prompt
        record["output_text"] = text
        record["correctness"] = evaluate_correctness(text, case.expected_integer)
        append_jsonl(results_path, record)
        records.append(record)
        status = "PASS" if record["correctness"]["passed"] else "FAIL"
        print(f"[{status}] {case.name}: {text!r}", flush=True)
    return records


def run_performance_case(
    llm: Any,
    prompt_token_ids: list[int],
    case: BenchmarkCase,
    results_path: Path,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    from vllm import SamplingParams

    sampling_params = SamplingParams(
        temperature=0.0,
        ignore_eos=True,
        max_tokens=case.output_tokens,
        detokenize=False,
        seed=args.seed,
    )
    warmups = args.warmups if args.warmups is not None else case.warmups
    repeats = args.repeats if args.repeats is not None else case.repeats
    prompt = {"prompt_token_ids": prompt_token_ids}
    records = []

    for iteration in range(warmups):
        print(f"[{case.name}] warmup {iteration + 1}/{warmups}", flush=True)
        request_output, elapsed, peak_rss_gib = generate_once(
            llm, prompt, sampling_params, args.memory_sample_interval
        )
        record = result_record(case.name, "warmup", iteration, request_output, elapsed, peak_rss_gib)
        append_jsonl(results_path, record)

    for iteration in range(repeats):
        print(f"[{case.name}] measured {iteration + 1}/{repeats}", flush=True)
        request_output, elapsed, peak_rss_gib = generate_once(
            llm, prompt, sampling_params, args.memory_sample_interval
        )
        record = result_record(case.name, "measured", iteration, request_output, elapsed, peak_rss_gib)
        append_jsonl(results_path, record)
        records.append(record)
        print(
            f"[{case.name}] wall={record['wall_seconds']:.3f}s "
            f"ttft={record['ttft_seconds']} decode_tps={record['decode_tokens_per_second']}",
            flush=True,
        )
    return records


def optional_float(value: Any, digits: int = 4) -> str:
    return "n/a" if value is None else f"{float(value):.{digits}f}"


def write_summary(
    path: Path,
    args: argparse.Namespace,
    model_load_seconds: float,
    model_load_peak_rss_gib: float,
    correctness_records: list[dict[str, Any]],
    performance_records: list[dict[str, Any]],
) -> None:
    lines = [
        "# CPU MoE Offload Baseline Result",
        "",
        f"- Mode: `{args.mode}`",
        f"- Suite: `{args.suite}`",
        f"- Model: `{args.model}`",
        f"- Model load: `{model_load_seconds:.3f} s`",
        f"- Model-load peak process-tree RSS: `{model_load_peak_rss_gib:.3f} GiB`",
        "",
        "## Correctness",
        "",
        "| Case | Pass | Output |",
        "| --- | --- | --- |",
    ]
    for record in correctness_records:
        escaped_output = str(record["output_text"]).replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {record['case']} | {record['correctness']['passed']} | {escaped_output} |"
        )
    if not correctness_records:
        lines.append("| n/a | n/a | not run |")

    lines.extend(
        (
            "",
            "## Performance",
            "",
            "| Case | Runs | Input | Output mean | Wall mean (s) | TTFT mean (s) "
            "| Decode tok/s | Mean ITL (s) | Peak RSS (GiB) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        )
    )
    summary_rows = summarize_records(performance_records)
    for row in summary_rows:
        lines.append(
            "| {case} | {runs} | {input_tokens} | {output_tokens_mean:.1f} | {wall} | {ttft} | "
            "{decode} | {itl} | {rss} |".format(
                case=row["case"],
                runs=row["runs"],
                input_tokens=row["input_tokens"],
                output_tokens_mean=row["output_tokens_mean"],
                wall=optional_float(row["wall_seconds_mean"]),
                ttft=optional_float(row["ttft_seconds_mean"]),
                decode=optional_float(row["decode_tokens_per_second_mean"]),
                itl=optional_float(row["mean_itl_seconds_mean"]),
                rss=optional_float(row["peak_process_tree_rss_gib_mean"], 3),
            )
        )
    if not performance_records:
        lines.append("| n/a | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a |")
    p4_row = next((row for row in summary_rows if row["case"] == "p4"), None)
    if p4_row is not None:
        ttft = p4_row["ttft_seconds_mean"]
        mean_itl = p4_row["mean_itl_seconds_mean"]
        if ttft is not None and mean_itl is not None:
            projected_p5_seconds = ttft + mean_itl * (BENCHMARK_CASES["p5"].output_tokens - 1)
            lines.extend(
                (
                    "",
                    "## P5 projection",
                    "",
                    f"Projected 16K/1024 duration from P4 mean ITL: `{projected_p5_seconds:.3f} s`.",
                )
            )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def print_plan(args: argparse.Namespace, cases: tuple[BenchmarkCase, ...]) -> None:
    plan = {
        "mode": args.mode,
        "suite": args.suite,
        "language_model_only": True,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "enable_chunked_prefill": True,
        "run_correctness": suite_runs_correctness(args.suite),
        "correctness_cases": [case_to_dict(case) for case in CORRECTNESS_CASES],
        "performance_cases": [case_to_dict(case) for case in cases],
        "minimum_max_model_len": max(
            (case.input_tokens + case.output_tokens for case in cases), default=0
        ),
    }
    print(json.dumps(plan, ensure_ascii=False, indent=2))


def main() -> int:
    args = parse_args()
    cases = parse_benchmark_cases(args.suite, args.cases, args.allow_p5)
    args.max_num_batched_tokens = resolve_max_num_batched_tokens(
        cases, args.max_num_batched_tokens
    )
    configure_environment(args)
    required_context = max((case.input_tokens + case.output_tokens for case in cases), default=0)
    if required_context > args.max_model_len:
        raise ValueError(
            f"selected cases require max_model_len >= {required_context}, got {args.max_model_len}"
        )
    if args.memory_sample_interval <= 0:
        raise ValueError("memory sample interval must be positive")
    if args.print_plan:
        print_plan(args, cases)
        return 0

    output_dir = output_directory(args)
    write_json(output_dir / "environment.json", environment_snapshot(args))
    results_path = output_dir / "results.jsonl"
    print(f"Results: {output_dir}", flush=True)

    from vllm import LLM

    with ProcessTreeMemorySampler(args.memory_sample_interval) as load_memory_sampler:
        load_started = time.perf_counter()
        llm = LLM(
            model=args.model,
            tensor_parallel_size=args.tensor_parallel_size,
            pipeline_parallel_size=args.pipeline_parallel_size,
            enable_expert_parallel=args.enable_expert_parallel,
            enforce_eager=True,
            enable_prefix_caching=False,
            max_num_seqs=1,
            max_num_batched_tokens=args.max_num_batched_tokens,
            enable_chunked_prefill=True,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            dtype=args.dtype,
            seed=args.seed,
            trust_remote_code=args.trust_remote_code,
            disable_log_stats=False,
            language_model_only=True,
        )
        model_load_seconds = time.perf_counter() - load_started
    model_load_peak_rss_gib = load_memory_sampler.peak_rss_bytes / (1024**3)
    tokenizer = llm.get_tokenizer()
    correctness_records: list[dict[str, Any]] = []
    performance_records: list[dict[str, Any]] = []

    if suite_runs_correctness(args.suite):
        correctness_records = run_correctness(
            llm, tokenizer, results_path, args.memory_sample_interval, args.seed
        )

    if cases:
        seed_token_ids = tokenizer.encode(DEFAULT_LONG_PROMPT_SEED, add_special_tokens=False)
        for case in cases:
            prompt_token_ids = build_repeated_token_prompt(
                seed_token_ids, case.input_tokens, tokenizer.bos_token_id
            )
            performance_records.extend(
                run_performance_case(llm, prompt_token_ids, case, results_path, args)
            )

    write_summary(
        output_dir / "summary.md",
        args,
        model_load_seconds,
        model_load_peak_rss_gib,
        correctness_records,
        performance_records,
    )
    write_json(
        output_dir / "run.json",
        {
            "model_load_seconds": model_load_seconds,
            "model_load_peak_process_tree_rss_gib": model_load_peak_rss_gib,
            "correctness_records": len(correctness_records),
            "performance_records": len(performance_records),
        },
    )
    print(f"Completed. Summary: {output_dir / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

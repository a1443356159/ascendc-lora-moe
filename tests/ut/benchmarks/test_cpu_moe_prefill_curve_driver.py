# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import argparse
import importlib.util
import sys
from pathlib import Path
from unittest.mock import patch


SCRIPT_PATH = (
    Path(__file__).parents[3]
    / "benchmarks"
    / "cpu_moe_offload"
    / "run_prefill_curve.py"
)
SPEC = importlib.util.spec_from_file_location("run_prefill_curve", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
DRIVER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = DRIVER
SPEC.loader.exec_module(DRIVER)


def _args(tmp_path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        model="/model",
        input_tokens=[128, 2048, 4096],
        numa_threads=[96],
        numa_backend="packed_numa_tp",
        output_tokens=1,
        execution_mode="eager",
        profile_mode="detailed",
        warmup_runs=1,
        repeats=3,
        max_model_len=8192,
        max_num_batched_tokens=4096,
        gpu_memory_utilization=0.9,
        seed=0,
        cpu_cpuset="0-23,48-191",
        packed_neon_threads=20,
        cpu_decode_threads_per_numa=4,
        cpu_decode_spin_us=5000,
        skip_packed_neon_reference=True,
        output_root=tmp_path,
        print_plan=False,
        worker=True,
        worker_backend="packed_numa_tp",
        worker_threads=96,
        worker_output_dir=tmp_path / "worker",
    )


def test_build_matrix_selects_numa_tp_without_extra_engine(tmp_path: Path):
    args = _args(tmp_path)

    assert DRIVER.build_matrix(args) == [
        {
            "backend": "packed_numa_tp",
            "threads": 96,
            "input_tokens": [128, 2048, 4096],
        }
    ]


def test_numa_tp_worker_reuses_cpuset_and_disables_traces(tmp_path: Path):
    profile_args = DRIVER.build_worker_profile_args(_args(tmp_path))

    assert profile_args.cpu_backend == "packed_numa_tp"
    assert profile_args.cpu_threads == 96
    assert profile_args.execution_mode == "eager"
    assert profile_args.profile_mode == "detailed"
    assert profile_args.cpu_cpuset == "0-23,48-191"
    assert profile_args.cpu_scheduler_trace is False
    assert profile_args.scheduler_trace_root is None
    assert profile_args.scheduler_trace_cpus is None
    assert profile_args.scheduler_trace_buffer_kb == 8192


def test_matrix_forwards_numa_backend_to_worker(tmp_path: Path):
    args = _args(tmp_path)
    args.execution_mode = "compile"
    args.profile_mode = "off"
    captured_command = None

    def capture(command, check):
        nonlocal captured_command
        assert check
        captured_command = command
        case_dir = args.output_root / "packed_numa_tp-t96"
        case_dir.mkdir(parents=True, exist_ok=True)
        (case_dir / "case_summary.json").write_text(
            '{"points": []}\n', encoding="utf-8"
        )

    with (
        patch.object(DRIVER, "make_output_dir", return_value=args.output_root),
        patch.object(DRIVER.subprocess, "run", side_effect=capture),
        patch.object(DRIVER, "build_curve_summary", return_value={}),
        patch.object(DRIVER, "_write_curve_outputs"),
    ):
        DRIVER.run_matrix(args)

    assert captured_command is not None
    backend_index = captured_command.index("--numa-backend")
    assert captured_command[backend_index + 1] == "packed_numa_tp"


def test_compile_curve_accepts_graph_external_detailed_profile(tmp_path: Path):
    args = _args(tmp_path)
    args.execution_mode = "compile"
    args.profile_mode = "detailed"

    DRIVER.validate_args(args)
    profile_args = DRIVER.build_worker_profile_args(args)
    DRIVER.validate_profile_args(profile_args)

    assert profile_args.execution_mode == "compile"
    assert profile_args.profile_mode == "detailed"

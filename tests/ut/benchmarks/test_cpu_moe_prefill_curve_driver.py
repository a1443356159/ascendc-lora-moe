# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import argparse
import importlib.util
import sys
from pathlib import Path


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
        warmup_runs=1,
        repeats=3,
        max_model_len=8192,
        max_num_batched_tokens=4096,
        gpu_memory_utilization=0.9,
        seed=0,
        cpu_cpuset="0-23,48-191",
        packed_neon_threads=20,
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
    assert profile_args.cpu_cpuset == "0-23,48-191"
    assert profile_args.cpu_scheduler_trace is False
    assert profile_args.scheduler_trace_root is None
    assert profile_args.scheduler_trace_cpus is None
    assert profile_args.scheduler_trace_buffer_kb == 8192

#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Configuration for the CPU MoE offload MVP."""

from dataclasses import dataclass
from pathlib import Path

from vllm_ascend import envs

TORCH_REFERENCE_BACKEND = "torch_reference"
PACKED_NEON_BACKEND = "packed_neon"
PACKED_NUMA_BACKEND = "packed_numa"
PACKED_NUMA_TP_BACKEND = "packed_numa_tp"
SUPPORTED_BACKENDS = (
    TORCH_REFERENCE_BACKEND,
    PACKED_NEON_BACKEND,
    PACKED_NUMA_BACKEND,
    PACKED_NUMA_TP_BACKEND,
)
DEFAULT_DECODE_SPIN_US = 5_000
MAX_DECODE_SPIN_US = 50_000


@dataclass(frozen=True)
class CpuMoEOffloadConfig:
    """Process-level configuration for CPU-resident routed experts."""

    enabled: bool = False
    backend: str = TORCH_REFERENCE_BACKEND
    resident_npu_experts: int = 0
    log_timings: bool = False
    compile_experiment: bool = False
    collect_phase_metrics: bool = False
    profile_detailed: bool = False
    worker_trace: bool = False
    fp32_weights_path: str | None = None
    packed_weights_path: str | None = None
    threads: int = 0
    decode_threads_per_numa: int = 4
    decode_spin_us: int = DEFAULT_DECODE_SPIN_US
    cpu_set: str | None = None

    @classmethod
    def from_env(cls) -> "CpuMoEOffloadConfig":
        enabled = envs.VLLM_ASCEND_CPU_MOE_OFFLOAD
        if not enabled:
            return cls()

        config = cls(
            enabled=True,
            backend=envs.VLLM_ASCEND_CPU_MOE_BACKEND,
            resident_npu_experts=envs.VLLM_ASCEND_CPU_MOE_NUM_NPU_EXPERTS,
            log_timings=envs.VLLM_ASCEND_CPU_MOE_LOG_TIMINGS,
            compile_experiment=(
                envs.VLLM_ASCEND_CPU_MOE_COMPILE_EXPERIMENT
            ),
            collect_phase_metrics=envs.VLLM_ASCEND_CPU_MOE_COLLECT_PHASE_METRICS,
            profile_detailed=envs.VLLM_ASCEND_CPU_MOE_PROFILE_DETAILED,
            worker_trace=envs.VLLM_ASCEND_CPU_MOE_WORKER_TRACE,
            fp32_weights_path=envs.VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH.strip()
            or None,
            packed_weights_path=(
                envs.VLLM_ASCEND_CPU_MOE_PACKED_WEIGHTS_PATH.strip() or None
            ),
            threads=envs.VLLM_ASCEND_CPU_MOE_THREADS,
            decode_threads_per_numa=(
                envs.VLLM_ASCEND_CPU_MOE_DECODE_THREADS_PER_NUMA
            ),
            decode_spin_us=envs.VLLM_ASCEND_CPU_MOE_DECODE_SPIN_US,
            cpu_set=envs.VLLM_ASCEND_CPU_MOE_CPUSET.strip() or None,
        )
        config.validate_mvp()
        return config

    def validate_mvp(self) -> None:
        if self.backend not in SUPPORTED_BACKENDS:
            raise ValueError(
                f"CPU MoE offload supports backends={SUPPORTED_BACKENDS!r}, got {self.backend!r}"
            )
        if self.resident_npu_experts != 0:
            raise ValueError(
                "CPU MoE offload MVP requires resident_npu_experts=0, "
                f"got {self.resident_npu_experts}"
            )
        if self.fp32_weights_path is not None:
            path = Path(self.fp32_weights_path).expanduser()
            if not path.is_dir():
                raise ValueError(
                    "CPU MoE FP32 weights path must be an existing sidecar "
                    f"directory, got {path}"
                )
        if self.packed_weights_path is not None:
            path = Path(self.packed_weights_path).expanduser()
            if not path.is_dir():
                raise ValueError(
                    "CPU MoE packed weights path must be an existing sidecar "
                    f"directory, got {path}"
                )
            if self.backend != PACKED_NUMA_TP_BACKEND:
                raise ValueError(
                    "Offline packed CPU MoE weights require "
                    "backend='packed_numa_tp'"
                )
            if self.fp32_weights_path is not None:
                raise ValueError(
                    "Set only one of VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH "
                    "and VLLM_ASCEND_CPU_MOE_PACKED_WEIGHTS_PATH"
                )
        if self.threads < 0 or self.threads > 256:
            raise ValueError(
                f"CPU MoE threads must be in [0,256], got {self.threads}"
            )
        if self.decode_threads_per_numa < 1 or self.decode_threads_per_numa > 64:
            raise ValueError(
                "CPU MoE decode threads per NUMA must be in [1,64], got "
                f"{self.decode_threads_per_numa}"
            )
        if self.decode_spin_us < 0 or self.decode_spin_us > MAX_DECODE_SPIN_US:
            raise ValueError(
                "CPU MoE decode spin budget must be in "
                f"[0,{MAX_DECODE_SPIN_US}] us, got "
                f"{self.decode_spin_us}"
            )
        if self.worker_trace and self.backend != PACKED_NUMA_TP_BACKEND:
            raise ValueError(
                "CPU MoE worker trace requires backend='packed_numa_tp'"
            )
        if self.compile_experiment:
            if self.backend != PACKED_NUMA_TP_BACKEND:
                raise ValueError(
                    "CPU MoE compile experiment requires "
                    "backend='packed_numa_tp'"
                )
            if self.log_timings or self.worker_trace:
                raise ValueError(
                    "CPU MoE compile experiment does not support per-call "
                    "logging or worker-trace observers"
                )
            if self.collect_phase_metrics != self.profile_detailed:
                raise ValueError(
                    "CPU MoE compile experiment requires phase and detailed "
                    "backend metrics to be enabled or disabled together"
                )
        if (
            self.backend
            in (PACKED_NEON_BACKEND, PACKED_NUMA_BACKEND, PACKED_NUMA_TP_BACKEND)
            and self.fp32_weights_path is None
            and self.packed_weights_path is None
        ):
            raise ValueError(
                f"CPU MoE backend={self.backend!r} requires "
                "VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH or a supported "
                "offline packed sidecar"
            )
        if (
            self.backend in (PACKED_NUMA_BACKEND, PACKED_NUMA_TP_BACKEND)
            and self.cpu_set is None
        ):
            raise ValueError(
                f"CPU MoE backend={self.backend!r} requires "
                "VLLM_ASCEND_CPU_MOE_CPUSET"
            )

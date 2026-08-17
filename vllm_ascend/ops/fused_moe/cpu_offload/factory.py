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

"""Factory for replaceable CPU MoE backends."""

from vllm_ascend.ops.fused_moe.cpu_offload.backend import CpuMoEBackend
from vllm_ascend.ops.fused_moe.cpu_offload.backend_metrics import (
    CpuMoEBackendMetrics,
)
from vllm_ascend.ops.fused_moe.cpu_offload.config import DEFAULT_DECODE_SPIN_US
from vllm_ascend.ops.fused_moe.cpu_offload.numa_backend import (
    PackedNumaCpuMoEBackend,
)
from vllm_ascend.ops.fused_moe.cpu_offload.numa_tp_backend import (
    PackedNumaTpCpuMoEBackend,
)
from vllm_ascend.ops.fused_moe.cpu_offload.packed_backend import (
    PackedNeonCpuMoEBackend,
)
from vllm_ascend.ops.fused_moe.cpu_offload.reference_backend import (
    TorchReferenceCpuMoEBackend,
)


def create_cpu_moe_backend(
    name: str,
    detailed_metrics: CpuMoEBackendMetrics | None = None,
    threads: int = 0,
    decode_threads_per_numa: int = 4,
    decode_spin_us: int = DEFAULT_DECODE_SPIN_US,
    cpu_set: str | None = None,
) -> CpuMoEBackend:
    """Create a CPU backend without maintaining mutable global state."""
    if name == "torch_reference":
        return TorchReferenceCpuMoEBackend(detailed_metrics=detailed_metrics)
    if name == "packed_neon":
        return PackedNeonCpuMoEBackend(
            threads=threads, detailed_metrics=detailed_metrics
        )
    if name == "packed_numa":
        if cpu_set is None:
            raise ValueError("packed_numa requires an explicit CPU set")
        return PackedNumaCpuMoEBackend(
            threads=threads,
            cpu_set=cpu_set,
            detailed_metrics=detailed_metrics,
        )
    if name == "packed_numa_tp":
        if cpu_set is None:
            raise ValueError("packed_numa_tp requires an explicit CPU set")
        return PackedNumaTpCpuMoEBackend(
            threads=threads,
            decode_threads_per_numa=decode_threads_per_numa,
            decode_spin_us=decode_spin_us,
            cpu_set=cpu_set,
            detailed_metrics=detailed_metrics,
        )
    raise ValueError(f"CPU MoE backend {name!r} is not registered")

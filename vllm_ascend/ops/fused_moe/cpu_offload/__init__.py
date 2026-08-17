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

"""CPU expert backends for Ascend MoE offload."""

from vllm_ascend.ops.fused_moe.cpu_offload.backend import CpuMoEBackend
from vllm_ascend.ops.fused_moe.cpu_offload.config import CpuMoEOffloadConfig
from vllm_ascend.ops.fused_moe.cpu_offload.factory import create_cpu_moe_backend
from vllm_ascend.ops.fused_moe.cpu_offload.numa_backend import (
    PackedNumaCpuMoEBackend,
)
from vllm_ascend.ops.fused_moe.cpu_offload.numa_tp_backend import (
    PackedNumaTpCpuMoEBackend,
)
from vllm_ascend.ops.fused_moe.cpu_offload.packed_backend import (
    PackedNeonCpuMoEBackend,
)
from vllm_ascend.ops.fused_moe.cpu_offload.placement import ExpertPlacement
from vllm_ascend.ops.fused_moe.cpu_offload.reference_backend import (
    TorchReferenceCpuMoEBackend,
)

__all__ = [
    "CpuMoEBackend",
    "CpuMoEOffloadConfig",
    "ExpertPlacement",
    "TorchReferenceCpuMoEBackend",
    "PackedNeonCpuMoEBackend",
    "PackedNumaCpuMoEBackend",
    "PackedNumaTpCpuMoEBackend",
    "create_cpu_moe_backend",
]

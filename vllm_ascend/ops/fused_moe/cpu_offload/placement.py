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

"""Logical expert placement for CPU/NPU hybrid MoE execution."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ExpertPlacement:
    """Map logical routed experts to a CPU or resident NPU backend."""

    num_experts: int
    cpu_experts: tuple[int, ...]
    npu_experts: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.num_experts <= 0:
            raise ValueError(f"num_experts must be positive, got {self.num_experts}")

        all_experts = self.cpu_experts + self.npu_experts
        if len(all_experts) != self.num_experts:
            raise ValueError("Expert placement must contain every logical expert exactly once")
        if len(set(all_experts)) != self.num_experts:
            raise ValueError("Expert placement contains duplicate logical experts")
        if set(all_experts) != set(range(self.num_experts)):
            raise ValueError(f"Expert placement must cover logical expert IDs [0, {self.num_experts})")

    @classmethod
    def from_resident_count(cls, num_experts: int, resident_npu_experts: int) -> "ExpertPlacement":
        if resident_npu_experts < 0 or resident_npu_experts > num_experts:
            raise ValueError(
                f"resident_npu_experts must be in [0, {num_experts}], got {resident_npu_experts}"
            )
        return cls(
            num_experts=num_experts,
            npu_experts=tuple(range(resident_npu_experts)),
            cpu_experts=tuple(range(resident_npu_experts, num_experts)),
        )

    def is_cpu_expert(self, expert_id: int) -> bool:
        return expert_id in self.cpu_experts

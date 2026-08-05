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

"""Backend interface for CPU-resident routed experts."""

from typing import Protocol

import torch


class CpuMoEBackend(Protocol):
    """Compute selected routed experts without performing routing."""

    def prepare_weights(
        self, w13_weight: torch.Tensor, w2_weight: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return weights in the backend's persistent runtime layout."""
        ...

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Return the routing-weighted sum of the selected expert outputs."""
        ...

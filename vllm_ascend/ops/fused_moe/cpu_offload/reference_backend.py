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

"""Correctness-first PyTorch implementation of CPU routed experts."""

import torch
import torch.nn.functional as F


class TorchReferenceCpuMoEBackend:
    """Run active experts in FP32 while retaining weights in their input dtype."""

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
    ) -> torch.Tensor:
        self._validate_inputs(hidden_states, topk_ids, topk_weights, w13_weight, w2_weight)

        output = torch.zeros(hidden_states.shape, dtype=torch.float32, device="cpu")
        for expert_id_tensor in torch.unique(topk_ids):
            expert_id = int(expert_id_tensor.item())
            token_indices, slot_indices = torch.where(topk_ids == expert_id)

            expert_input = hidden_states[token_indices].float()
            gate_up = F.linear(expert_input, w13_weight[expert_id].float())
            gate, up = gate_up.chunk(2, dim=-1)
            intermediate = F.silu(gate) * up
            expert_output = F.linear(intermediate, w2_weight[expert_id].float())

            routing_weights = topk_weights[token_indices, slot_indices].float().unsqueeze(-1)
            output.index_add_(0, token_indices, expert_output * routing_weights)

        return output.to(dtype=hidden_states.dtype)

    @staticmethod
    def _validate_inputs(
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
    ) -> None:
        tensors = {
            "hidden_states": hidden_states,
            "topk_ids": topk_ids,
            "topk_weights": topk_weights,
            "w13_weight": w13_weight,
            "w2_weight": w2_weight,
        }
        non_cpu_tensors = [name for name, tensor in tensors.items() if tensor.device.type != "cpu"]
        if non_cpu_tensors:
            raise ValueError(f"CPU MoE backend requires CPU tensors, got non-CPU: {', '.join(non_cpu_tensors)}")

        if hidden_states.ndim != 2:
            raise ValueError(f"hidden_states must have shape [T, H], got {tuple(hidden_states.shape)}")
        if topk_ids.ndim != 2:
            raise ValueError(f"topk_ids must have shape [T, K], got {tuple(topk_ids.shape)}")
        if topk_weights.shape != topk_ids.shape:
            raise ValueError(
                f"topk_weights must match topk_ids shape {tuple(topk_ids.shape)}, got {tuple(topk_weights.shape)}"
            )
        if topk_ids.shape[0] != hidden_states.shape[0]:
            raise ValueError("topk_ids token dimension must match hidden_states")
        if topk_ids.shape[1] == 0:
            raise ValueError("topk_ids must select at least one expert per token")
        if topk_ids.dtype != torch.int64:
            raise ValueError(f"topk_ids must use torch.int64, got {topk_ids.dtype}")
        if not topk_weights.is_floating_point():
            raise ValueError(f"topk_weights must use a floating-point dtype, got {topk_weights.dtype}")
        if not hidden_states.is_floating_point():
            raise ValueError(f"hidden_states must use a floating-point dtype, got {hidden_states.dtype}")

        if w13_weight.ndim != 3:
            raise ValueError(f"w13_weight must have shape [E, 2I, H], got {tuple(w13_weight.shape)}")
        if w2_weight.ndim != 3:
            raise ValueError(f"w2_weight must have shape [E, H, I], got {tuple(w2_weight.shape)}")

        num_experts, gate_up_size, hidden_size = w13_weight.shape
        if gate_up_size % 2 != 0:
            raise ValueError(f"w13_weight gate/up dimension must be even, got {gate_up_size}")
        intermediate_size = gate_up_size // 2
        expected_w2_shape = (num_experts, hidden_size, intermediate_size)
        if tuple(w2_weight.shape) != expected_w2_shape:
            raise ValueError(f"w2_weight must have shape {expected_w2_shape}, got {tuple(w2_weight.shape)}")
        if hidden_states.shape[1] != hidden_size:
            raise ValueError(
                f"hidden_states hidden dimension must be {hidden_size}, got {hidden_states.shape[1]}"
            )
        if w13_weight.dtype != w2_weight.dtype:
            raise ValueError(
                f"w13_weight and w2_weight must have the same dtype, got {w13_weight.dtype} and {w2_weight.dtype}"
            )
        if not w13_weight.is_floating_point():
            raise ValueError(f"expert weights must use a floating-point dtype, got {w13_weight.dtype}")

        if topk_ids.numel() > 0:
            min_expert_id = int(topk_ids.min().item())
            max_expert_id = int(topk_ids.max().item())
            if min_expert_id < 0 or max_expert_id >= num_experts:
                raise ValueError(
                    f"topk_ids must be in [0, {num_experts}), got range [{min_expert_id}, {max_expert_id}]"
                )

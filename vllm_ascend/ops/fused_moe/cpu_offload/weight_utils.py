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

"""CPU expert parameter creation and layout validation."""

from typing import Any

import torch
from vllm.model_executor.utils import set_weight_attrs

CPU_EXPERT_PARAMETER_NAMES = ("w13_weight", "w2_weight")


def register_cpu_expert_parameters(
    layer: torch.nn.Module,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    params_dtype: torch.dtype,
    **weight_attrs: Any,
) -> None:
    """Replace routed expert parameters with CPU tensors before checkpoint loading."""
    # AscendFusedMoE recreates weights after the upstream constructor. Drop the
    # upstream device parameters before allocating the CPU replacements so no
    # stale device reference survives checkpoint loading.
    layer.register_parameter("w13_weight", None)
    layer.register_parameter("w2_weight", None)

    w13_weight = torch.nn.Parameter(
        torch.empty(
            num_experts,
            2 * intermediate_size,
            hidden_size,
            dtype=params_dtype,
            device="cpu",
        ),
        requires_grad=False,
    )
    layer.register_parameter("w13_weight", w13_weight)
    set_weight_attrs(w13_weight, weight_attrs)

    w2_weight = torch.nn.Parameter(
        torch.empty(
            num_experts,
            hidden_size,
            intermediate_size,
            dtype=params_dtype,
            device="cpu",
        ),
        requires_grad=False,
    )
    layer.register_parameter("w2_weight", w2_weight)
    set_weight_attrs(w2_weight, weight_attrs)


def validate_cpu_expert_parameters(
    layer: torch.nn.Module,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    expected_dtype: torch.dtype = torch.bfloat16,
) -> None:
    expected_shapes = {
        "w13_weight": (num_experts, 2 * intermediate_size, hidden_size),
        "w2_weight": (num_experts, hidden_size, intermediate_size),
    }
    for name, expected_shape in expected_shapes.items():
        parameter = getattr(layer, name)
        if parameter.device.type != "cpu":
            raise ValueError(f"CPU MoE {name} must be on CPU, got {parameter.device}")
        if tuple(parameter.shape) != expected_shape:
            raise ValueError(f"CPU MoE {name} must have shape {expected_shape}, got {tuple(parameter.shape)}")
        if parameter.dtype != expected_dtype:
            raise ValueError(
                f"CPU MoE {name} must use {expected_dtype}, got {parameter.dtype}"
            )
        if not parameter.is_contiguous():
            raise ValueError(f"CPU MoE {name} must use contiguous checkpoint layout")


def restore_cpu_expert_parameters(layer: torch.nn.Module) -> None:
    """Move expert parameters back to CPU after vLLM's processing context.

    ``process_weights_after_loading`` temporarily moves every CPU parameter of
    a quantized layer to the target device before invoking the quant method.
    CPU-offloaded experts do not need device-side post-processing, so restore
    them before validation and before that context exits.
    """
    for name in CPU_EXPERT_PARAMETER_NAMES:
        parameter = getattr(layer, name)
        if parameter.device.type != "cpu":
            parameter.data = parameter.data.to(device="cpu")

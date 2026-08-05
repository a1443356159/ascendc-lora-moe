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

import pytest
import torch
from vllm.model_executor.layers.fused_moe.layer import FusedMoE

from vllm_ascend.ops.fused_moe.cpu_offload.weight_utils import (
    register_cpu_expert_parameters,
    restore_cpu_expert_parameters,
    validate_cpu_expert_parameters,
)


def test_register_cpu_parameters_replaces_device_weights_and_keeps_loader_metadata():
    layer = torch.nn.Module()
    old_w13 = torch.nn.Parameter(torch.empty(2, 4, 3), requires_grad=False)
    old_w2 = torch.nn.Parameter(torch.empty(2, 3, 2), requires_grad=False)
    layer.register_parameter("w13_weight", old_w13)
    layer.register_parameter("w2_weight", old_w2)

    def weight_loader(*args, **kwargs):
        return None

    register_cpu_expert_parameters(
        layer=layer,
        num_experts=2,
        hidden_size=3,
        intermediate_size=2,
        params_dtype=torch.bfloat16,
        weight_loader=weight_loader,
    )

    assert layer.w13_weight is not old_w13
    assert layer.w2_weight is not old_w2
    assert layer.w13_weight.device.type == "cpu"
    assert layer.w2_weight.device.type == "cpu"
    assert layer.w13_weight.shape == (2, 4, 3)
    assert layer.w2_weight.shape == (2, 3, 2)
    assert layer.w13_weight.dtype == torch.bfloat16
    assert layer.w2_weight.dtype == torch.bfloat16
    assert layer.w13_weight.weight_loader is weight_loader
    assert layer.w2_weight.weight_loader is weight_loader
    validate_cpu_expert_parameters(layer, num_experts=2, hidden_size=3, intermediate_size=2)


def test_validate_cpu_parameters_rejects_non_bf16_weights():
    layer = torch.nn.Module()
    layer.register_parameter("w13_weight", torch.nn.Parameter(torch.empty(2, 4, 3), requires_grad=False))
    layer.register_parameter("w2_weight", torch.nn.Parameter(torch.empty(2, 3, 2), requires_grad=False))

    with pytest.raises(ValueError, match="torch.bfloat16"):
        validate_cpu_expert_parameters(layer, num_experts=2, hidden_size=3, intermediate_size=2)


def test_validate_cpu_parameters_accepts_explicit_fp32_dtype():
    layer = torch.nn.Module()
    layer.register_parameter(
        "w13_weight",
        torch.nn.Parameter(torch.empty(2, 4, 3), requires_grad=False),
    )
    layer.register_parameter(
        "w2_weight",
        torch.nn.Parameter(torch.empty(2, 3, 2), requires_grad=False),
    )

    validate_cpu_expert_parameters(
        layer,
        num_experts=2,
        hidden_size=3,
        intermediate_size=2,
        expected_dtype=torch.float32,
    )


def test_restore_cpu_parameters_preserves_parameter_identity_and_metadata():
    layer = torch.nn.Module()
    w13_weight = torch.nn.Parameter(
        torch.empty(2, 4, 3, dtype=torch.bfloat16), requires_grad=False
    )
    w2_weight = torch.nn.Parameter(
        torch.empty(2, 3, 2, dtype=torch.bfloat16), requires_grad=False
    )
    w13_weight.weight_loader = object()
    w2_weight.weight_loader = object()
    layer.register_parameter("w13_weight", w13_weight)
    layer.register_parameter("w2_weight", w2_weight)

    restore_cpu_expert_parameters(layer)

    assert layer.w13_weight is w13_weight
    assert layer.w2_weight is w2_weight
    assert layer.w13_weight.weight_loader is w13_weight.weight_loader
    assert layer.w2_weight.weight_loader is w2_weight.weight_loader
    assert layer.w13_weight.device.type == "cpu"
    assert layer.w2_weight.device.type == "cpu"


def test_upstream_checkpoint_loader_populates_cpu_expert_layout():
    layer = FusedMoE.__new__(FusedMoE)
    torch.nn.Module.__init__(layer)
    layer.quant_config = None
    layer.quant_method = object()
    layer.expert_map_manager = type(
        "ExpertMap",
        (),
        {"map_global_to_local": staticmethod(lambda expert_id: expert_id)},
    )()
    layer.moe_config = type(
        "MoEConfig",
        (),
        {"is_act_and_mul": True},
    )()
    layer.moe_parallel_config = type("ParallelConfig", (), {"tp_rank": 0, "tp_size": 1})()

    register_cpu_expert_parameters(
        layer=layer,
        num_experts=2,
        hidden_size=3,
        intermediate_size=2,
        params_dtype=torch.bfloat16,
        weight_loader=layer.weight_loader,
    )
    gate = torch.full((2, 3), 1.0, dtype=torch.bfloat16)
    up = torch.full((2, 3), 2.0, dtype=torch.bfloat16)
    down = torch.full((3, 2), 3.0, dtype=torch.bfloat16)

    assert layer.w13_weight.weight_loader(
        layer.w13_weight,
        gate,
        "w13_weight",
        shard_id="w1",
        expert_id=1,
        return_success=True,
    )
    assert layer.w13_weight.weight_loader(
        layer.w13_weight,
        up,
        "w13_weight",
        shard_id="w3",
        expert_id=1,
        return_success=True,
    )
    assert layer.w2_weight.weight_loader(
        layer.w2_weight,
        down,
        "w2_weight",
        shard_id="w2",
        expert_id=1,
        return_success=True,
    )

    torch.testing.assert_close(layer.w13_weight[1, :2], gate)
    torch.testing.assert_close(layer.w13_weight[1, 2:], up)
    torch.testing.assert_close(layer.w2_weight[1], down)

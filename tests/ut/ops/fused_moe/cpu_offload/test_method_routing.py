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

from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from vllm_ascend.ops.fused_moe.cpu_offload.config import CpuMoEOffloadConfig
from vllm_ascend.ops.fused_moe.cpu_offload.method import AscendCpuOffloadFusedMoEMethod
from vllm_ascend.ops.fused_moe.cpu_offload.phase_metrics import (
    MULTI_TOKEN_BUCKET,
    CpuMoEPhaseMetrics,
)
from vllm_ascend.ops.fused_moe.cpu_offload.placement import ExpertPlacement
from vllm_ascend.ops.fused_moe.routing_stats import MoERoutingStatsConfig, RoutedExpertStats


def test_method_selects_experts_once_and_passes_routing_to_cpu_backend(monkeypatch):
    method = AscendCpuOffloadFusedMoEMethod.__new__(AscendCpuOffloadFusedMoEMethod)
    method.config = CpuMoEOffloadConfig(enabled=True)
    method.tid2eid = None
    method.placement = ExpertPlacement.from_resident_count(num_experts=3, resident_npu_experts=0)
    method.backend = MagicMock()
    method.backend.forward.return_value = torch.full((2, 3), 4.0)
    method.phase_metrics = CpuMoEPhaseMetrics(enabled=True)
    method.routing_stats = RoutedExpertStats(
        MoERoutingStatsConfig(enabled=True, device="cpu"), cpu_offload=True
    )

    topk_ids = torch.tensor([[0, 2], [1, 0]], dtype=torch.int32)
    topk_weights = torch.tensor([[0.75, 0.25], [0.6, 0.4]])
    select_experts = MagicMock(return_value=(topk_weights, topk_ids))
    monkeypatch.setattr("vllm_ascend.ops.fused_moe.cpu_offload.method.select_experts", select_experts)
    monkeypatch.setattr(
        "vllm_ascend.ops.fused_moe.cpu_offload.method.get_forward_context",
        lambda: SimpleNamespace(input_ids=None),
    )

    layer = SimpleNamespace(
        layer_name="model.layers.0.mlp.experts",
        global_num_experts=3,
        w13_weight=torch.empty(3, 4, 3, dtype=torch.bfloat16),
        w2_weight=torch.empty(3, 3, 2, dtype=torch.bfloat16),
        zero_expert_num=0,
    )
    hidden_states = torch.ones(2, 3, dtype=torch.bfloat16)
    result = method.apply(
        layer=layer,
        x=hidden_states,
        use_grouped_topk=False,
        top_k=2,
        router_logits=torch.randn(2, 3),
        renormalize=True,
        num_experts=3,
    )

    select_experts.assert_called_once()
    method.backend.forward.assert_called_once()
    backend_arguments = method.backend.forward.call_args.kwargs
    assert backend_arguments["hidden_states"].device.type == "cpu"
    assert backend_arguments["topk_ids"].dtype == torch.int64
    torch.testing.assert_close(backend_arguments["topk_ids"], topk_ids.to(torch.int64))
    torch.testing.assert_close(backend_arguments["topk_weights"], topk_weights)
    torch.testing.assert_close(result.routed_out, torch.full((2, 3), 4.0, dtype=torch.bfloat16))
    phase_bucket = method.phase_metrics.snapshot()["buckets"][MULTI_TOKEN_BUCKET]
    assert phase_bucket["calls"] == 1
    assert phase_bucket["tokens"] == 2
    assert phase_bucket["active_experts_sum"] == 3
    routing_bucket = method.routing_stats.snapshot()["buckets"][MULTI_TOKEN_BUCKET]
    assert routing_bucket["expert_counts"] == [2, 1, 1]


def test_profiled_compile_boundary_collects_metrics_and_reuses_output():
    method = AscendCpuOffloadFusedMoEMethod.__new__(
        AscendCpuOffloadFusedMoEMethod
    )
    method.phase_metrics = CpuMoEPhaseMetrics(enabled=True)
    method.backend_metrics = MagicMock(enabled=True)
    method.backend = MagicMock()
    method.backend.forward.return_value = torch.full((2, 3), 4.0)
    stable_output = torch.empty(2, 3, dtype=torch.bfloat16)

    def copy_to_stable_output(hidden_states, output_cpu):
        stable_output.copy_(output_cpu)
        return stable_output

    method.backend.copy_to_compile_output.side_effect = copy_to_stable_output
    layer = SimpleNamespace(
        layer_name="model.layers.0.mlp.experts",
        layer_id=0,
        w13_weight=torch.empty(3, 4, 3, dtype=torch.bfloat16),
        w2_weight=torch.empty(3, 3, 2, dtype=torch.bfloat16),
    )
    hidden_states = torch.ones(2, 3, dtype=torch.bfloat16)
    topk_ids = torch.tensor([[0, 2], [1, 0]], dtype=torch.int32)
    topk_weights = torch.tensor([[0.75, 0.25], [0.6, 0.4]])

    result = method._apply_profiled_compile_boundary(
        layer=layer,
        hidden_states=hidden_states,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
    )

    assert result is stable_output
    method.backend_metrics.bind_layer.assert_called_once_with(layer)
    method.backend.forward.assert_called_once()
    method.backend.copy_to_compile_output.assert_called_once()
    bucket = method.phase_metrics.snapshot()["buckets"][MULTI_TOKEN_BUCKET]
    assert bucket["calls"] == 1
    assert bucket["tokens"] == 2
    assert bucket["active_experts_sum"] == 3

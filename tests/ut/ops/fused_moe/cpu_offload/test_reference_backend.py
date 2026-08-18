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

import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.ops.fused_moe.cpu_offload import TorchReferenceCpuMoEBackend
from vllm_ascend.ops.fused_moe.cpu_offload.backend_metrics import (
    BACKEND_TIMING_NAMES,
    CpuMoEBackendMetrics,
    describe_owner_numa_schedule,
    reset_cpu_moe_backend_metrics,
    snapshot_cpu_moe_backend_metrics,
)


def _naive_token_slot_oracle(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
) -> torch.Tensor:
    output = torch.zeros_like(hidden_states, dtype=torch.float32)
    for token_index in range(hidden_states.shape[0]):
        for slot_index in range(topk_ids.shape[1]):
            expert_id = int(topk_ids[token_index, slot_index])
            gate_up = F.linear(hidden_states[token_index].float(), w13_weight[expert_id].float())
            gate, up = gate_up.chunk(2, dim=-1)
            intermediate = F.silu(gate) * up
            expert_output = F.linear(intermediate, w2_weight[expert_id].float())
            output[token_index] += expert_output * topk_weights[token_index, slot_index].float()
    return output.to(hidden_states.dtype)


@pytest.mark.parametrize(
    ("dtype", "rtol", "atol"),
    [
        (torch.float32, 1e-6, 1e-6),
        (torch.bfloat16, 2e-2, 2e-2),
    ],
)
def test_reference_backend_matches_naive_oracle(dtype: torch.dtype, rtol: float, atol: float):
    generator = torch.Generator().manual_seed(7)
    hidden_states = torch.randn(4, 6, generator=generator, dtype=dtype)
    w13_weight = torch.randn(5, 8, 6, generator=generator, dtype=dtype)
    w2_weight = torch.randn(5, 6, 4, generator=generator, dtype=dtype)
    topk_ids = torch.tensor(
        [
            [1, 3, 1],
            [2, 1, 4],
            [1, 4, 2],
            [3, 1, 3],
        ],
        dtype=torch.int64,
    )
    topk_weights = torch.tensor(
        [
            [0.5, 0.3, 0.2],
            [0.6, 0.3, 0.1],
            [0.2, 0.5, 0.3],
            [0.4, 0.1, 0.5],
        ],
        dtype=torch.float32,
    )

    expected = _naive_token_slot_oracle(hidden_states, topk_ids, topk_weights, w13_weight, w2_weight)
    actual = TorchReferenceCpuMoEBackend().forward(
        hidden_states,
        topk_ids,
        topk_weights,
        w13_weight,
        w2_weight,
    )

    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    assert actual.shape == hidden_states.shape
    assert actual.dtype == hidden_states.dtype
    assert torch.isfinite(actual).all()


def test_reference_backend_gate_up_order():
    hidden_states = torch.tensor([[2.0]])
    topk_ids = torch.tensor([[0]], dtype=torch.int64)
    topk_weights = torch.tensor([[0.25]])
    w13_weight = torch.tensor([[[3.0], [5.0]]])
    w2_weight = torch.tensor([[[7.0]]])

    actual = TorchReferenceCpuMoEBackend().forward(
        hidden_states,
        topk_ids,
        topk_weights,
        w13_weight,
        w2_weight,
    )
    expected = (F.silu(torch.tensor(6.0)) * 10.0 * 7.0 * 0.25).reshape(1, 1)

    torch.testing.assert_close(actual, expected)


def test_reference_backend_reuses_persistent_fp32_expert_view():
    backend = TorchReferenceCpuMoEBackend()
    fp32_weight = torch.randn(3, 4, 5, dtype=torch.float32)
    bf16_weight = fp32_weight.to(torch.bfloat16)

    selected_fp32 = backend._select_fp32_expert(fp32_weight, 1)
    selected_bf16 = backend._select_fp32_expert(bf16_weight, 1)

    assert selected_fp32.dtype == torch.float32
    assert selected_fp32.data_ptr() == fp32_weight[1].data_ptr()
    assert selected_bf16.dtype == torch.float32
    assert selected_bf16.data_ptr() != bf16_weight[1].data_ptr()


def test_reference_backend_detailed_profile_covers_all_operations():
    metrics = CpuMoEBackendMetrics(enabled=True)
    metrics.bind_layer(
        type("Layer", (), {"layer_name": "model.layers.2.mlp", "layer_id": 2})()
    )
    backend = TorchReferenceCpuMoEBackend(detailed_metrics=metrics)
    hidden_states = torch.ones(2, 3, dtype=torch.bfloat16)
    topk_ids = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
    topk_weights = torch.full((2, 2), 0.5)
    w13_weight = torch.ones(2, 4, 3, dtype=torch.bfloat16)
    w2_weight = torch.ones(2, 3, 2, dtype=torch.bfloat16)

    output = backend.forward(
        hidden_states,
        topk_ids,
        topk_weights,
        w13_weight,
        w2_weight,
    )

    assert output.shape == hidden_states.shape
    snapshot = metrics.snapshot()
    bucket = snapshot["buckets"]["multi_token_forward"]
    assert bucket["calls"] == 1
    assert bucket["tokens"] == 2
    assert bucket["routed_slots"] == 4
    assert bucket["active_experts_mean"] == 2
    assert bucket["distributions"]["expert_m"]["histogram"] == {"2": 2}
    assert set(bucket["timing"]) == set(BACKEND_TIMING_NAMES)
    assert bucket["timing"]["backend_total"]["total_ms"] > 0
    assert all(
        bucket["timing"][name]["total_ms"] >= 0
        for name in BACKEND_TIMING_NAMES
    )

    model = torch.nn.Module()
    moe = torch.nn.Module()
    moe.quant_method = SimpleNamespace(backend_metrics=metrics)
    model.add_module("moe", moe)
    worker_snapshot = snapshot_cpu_moe_backend_metrics(model)
    assert worker_snapshot["layers"][0]["layer_index"] == 2
    reset_cpu_moe_backend_metrics(model)
    assert metrics.snapshot()["buckets"]["multi_token_forward"]["calls"] == 0


def test_backend_metrics_records_and_resets_worker_trace():
    metrics = CpuMoEBackendMetrics(enabled=False, worker_trace_enabled=True)
    metrics.bind_layer(
        type("Layer", (), {"layer_name": "model.layers.3.mlp", "layer_id": 3})()
    )
    row = [
        0, 0, 48, 100, 200, 210, 211, 300, 320, 321, 330, 331, 332,
        1234, 10, 80, 85, 86, 160, 170, 4, 2, 6, 3, 90, 1,
    ]

    metrics.record_worker_trace(
        tokens=1,
        rows=[row],
        hidden_size=2048,
        local_intermediate_size=96,
        top_k=8,
        node_ids=[0],
    )

    snapshot = metrics.snapshot()
    assert snapshot["layer_index"] == 3
    assert snapshot["worker_traces"][0]["rows"] == [row]
    metrics.reset()
    assert metrics.snapshot()["worker_traces"] == []


def test_backend_metrics_expert_m_percentiles_and_numa_schedule():
    metrics = CpuMoEBackendMetrics(enabled=True)
    timings = {name: 0.0 for name in BACKEND_TIMING_NAMES}
    schedule = describe_owner_numa_schedule([1, 2, 0, 4, 3], [4, 4])

    metrics.record(
        tokens=5,
        routed_slots=10,
        active_experts=4,
        timings_ms=timings,
        expert_token_counts=[1, 2, 0, 4, 3],
        scheduler_observation=schedule,
    )

    bucket = metrics.snapshot()["buckets"]["multi_token_forward"]
    expert_m = bucket["distributions"]["expert_m"]
    assert expert_m["histogram"] == {"1": 1, "2": 1, "3": 1, "4": 1}
    assert expert_m["p25"] == pytest.approx(1.75)
    assert expert_m["p50"] == pytest.approx(2.5)
    assert expert_m["p75"] == pytest.approx(3.25)
    assert schedule == {
        "node_routed_slots": [4, 6],
        "node_active_experts": [2, 2],
        "node_max_expert_m": [3, 4],
        "scheduler_team_size": [2, 2],
        "scheduler_active_threads": [4, 4],
        "scheduler_waves": [1, 1],
    }


@pytest.mark.parametrize(
    ("topk_ids", "w2_weight", "error"),
    [
        (torch.tensor([[0.0]]), torch.empty(2, 3, 2), "topk_ids must use torch.int64"),
        (torch.tensor([[2]]), torch.empty(2, 3, 2), "topk_ids must be in"),
        (torch.tensor([[0]]), torch.empty(2, 2, 3), "w2_weight must have shape"),
    ],
)
def test_reference_backend_rejects_invalid_inputs(
    topk_ids: torch.Tensor,
    w2_weight: torch.Tensor,
    error: str,
):
    backend = TorchReferenceCpuMoEBackend()

    with pytest.raises(ValueError, match=error):
        backend.forward(
            hidden_states=torch.ones(1, 3),
            topk_ids=topk_ids,
            topk_weights=torch.ones(1, 1),
            w13_weight=torch.empty(2, 4, 3),
            w2_weight=w2_weight,
        )

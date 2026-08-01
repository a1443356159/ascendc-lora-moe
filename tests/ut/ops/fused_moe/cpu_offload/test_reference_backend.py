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
import torch.nn.functional as F

from vllm_ascend.ops.fused_moe.cpu_offload import TorchReferenceCpuMoEBackend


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

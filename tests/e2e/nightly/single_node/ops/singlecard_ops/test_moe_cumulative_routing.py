# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.utils import enable_custom_op


def _expert_ids(rows: int, experts: int, distribution: str) -> torch.Tensor:
    if distribution == "balanced":
        ids = torch.arange(rows) % experts
    elif distribution == "empty":
        ids = torch.arange(rows) % max(1, experts // 4)
    elif distribution == "hotspot":
        head = rows // 2
        ids = torch.cat([torch.zeros(head), torch.arange(rows - head) % max(1, experts - 1) + 1])
    else:
        head = rows * 9 // 10
        ids = torch.cat([torch.zeros(head), torch.arange(rows - head) % max(1, experts - 1) + 1])
    return ids.to(dtype=torch.int32, device="npu").view(rows, 1)


@pytest.mark.parametrize("rows", [8, 32, 64, 128, 256, 512])
@pytest.mark.parametrize("distribution", ["balanced", "empty", "hotspot", "severe_skew"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("quant_mode", [-1, 1])
def test_count_and_cumulative_routing_metadata_match(rows, distribution, dtype, quant_mode):
    assert enable_custom_op()
    experts = 128
    hidden_states = torch.randn(rows, 128, dtype=dtype, device="npu")
    topk_ids = _expert_ids(rows, experts, distribution)

    def route(group_list_type: int):
        return DeviceOperator.npu_moe_init_routing(
            hidden_states,
            topk_ids,
            active_num=rows,
            expert_num=experts,
            expert_tokens_num_type=group_list_type,
            expert_tokens_num_flag=True,
            active_expert_range=[0, experts],
            quant_mode=quant_mode,
        )

    count_output = route(1)
    cumulative_output = route(0)
    torch.testing.assert_close(cumulative_output[0], count_output[0], atol=0, rtol=0)
    torch.testing.assert_close(cumulative_output[1], count_output[1], atol=0, rtol=0)
    torch.testing.assert_close(cumulative_output[2], count_output[2].cumsum(dim=0), atol=0, rtol=0)
    if quant_mode == 1:
        torch.testing.assert_close(cumulative_output[3], count_output[3], atol=0, rtol=0)

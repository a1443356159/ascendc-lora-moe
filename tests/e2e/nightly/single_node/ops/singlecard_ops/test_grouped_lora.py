# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from vllm_ascend.lora.grouped_lora import (
    GroupedLoRAMetadata,
    lora_expand,
    lora_shrink,
)
from vllm_ascend.lora.lora_ops import (
    fused_bgmv_expand3,
    fused_bgmv_shrink3,
)

LEGAL_RANKS = (1, 8, 16, 32, 64, 128, 256, 320, 512)
TOKEN_COUNTS = (1, 4, 8, 16, 32, 64, 256, 2048)


def _reference(
    x: torch.Tensor,
    a_weights: list[torch.Tensor],
    b_weights: list[torch.Tensor],
    slots: list[int],
    scale: float,
    base: torch.Tensor,
    output_slices: list[int],
    add_inputs: bool,
    offset_start: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    shrink = torch.zeros(
        len(a_weights), x.size(0), a_weights[0].size(-2), dtype=torch.float32
    )
    output = base.clone()
    offset = offset_start
    for slice_idx, output_size in enumerate(output_slices):
        if not add_inputs:
            output[:, offset : offset + output_size].zero_()
        for row, slot in enumerate(slots):
            if slot < 0:
                continue
            shrink[slice_idx, row] = (
                x[row].float() @ a_weights[slice_idx][slot, 0].float().T
            ) * scale
            output[row, offset : offset + output_size] += (
                shrink[slice_idx, row]
                @ b_weights[slice_idx][slot, 0].float().T
            ).to(output.dtype)
        offset += output_size
    return shrink, output


def _run_case(
    dtype: torch.dtype,
    rank: int,
    num_tokens: int,
    slots: list[int],
    output_slices: list[int],
    add_inputs: bool,
    offset_start: int = 0,
    max_loras: int | None = None,
):
    torch.manual_seed(7)
    max_loras = max_loras or max(5, max(slots, default=-1) + 1)
    hidden_size = max(17, rank + 3)
    x = (torch.randn(num_tokens, hidden_size) * 0.1).to(dtype)
    a_weights = [
        (torch.randn(max_loras, 1, rank, hidden_size) * 0.02).to(dtype)
        for _ in output_slices
    ]
    b_weights = [
        (torch.randn(max_loras, 1, output_size, rank) * 0.02).to(dtype)
        for output_size in output_slices
    ]
    total_output = sum(output_slices) + 7
    base = torch.randn(num_tokens, total_output).to(dtype)
    shrink_ref, output_ref = _reference(
        x,
        a_weights,
        b_weights,
        slots,
        0.5,
        base,
        output_slices,
        add_inputs,
        offset_start,
    )

    metadata = GroupedLoRAMetadata.make(num_tokens, max_loras, "npu")
    metadata.prepare(slots)
    x_npu = x.npu()
    a_npu = [weight.npu() for weight in a_weights]
    b_npu = [weight.npu() for weight in b_weights]
    shrink_npu = torch.empty(
        len(output_slices), num_tokens, rank, dtype=torch.float32, device="npu"
    )
    output_npu = base.npu()
    op_args = metadata.op_args(num_tokens)
    lora_shrink(x_npu, a_npu, *op_args, shrink_npu, 0.5)
    lora_expand(
        shrink_npu,
        b_npu,
        *op_args,
        output_npu,
        output_slices,
        offset_start,
        add_inputs,
    )
    torch.npu.synchronize()

    shrink_atol = 1e-3 if dtype == torch.float16 else 1e-2
    torch.testing.assert_close(
        shrink_npu.cpu(), shrink_ref, atol=shrink_atol, rtol=shrink_atol
    )
    torch.testing.assert_close(
        output_npu.cpu(), output_ref, atol=1e-2, rtol=1e-2
    )


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
@pytest.mark.parametrize("rank", LEGAL_RANKS)
def test_all_legal_ranks(dtype, rank):
    _run_case(dtype, rank, 8, [-1, 0, 2, 0, 2, -1, 0, 2], [37], True)


@pytest.mark.parametrize("num_tokens", TOKEN_COUNTS)
def test_token_buckets(num_tokens):
    slots = [-1 if row % 7 == 0 else (row % 5) for row in range(num_tokens)]
    _run_case(torch.float16, 32, num_tokens, slots, [31], True)


@pytest.mark.parametrize("max_loras", (1, 2, 5, 8, 16))
def test_max_loras(max_loras):
    slots = [-1 if row % 5 == 0 else row % max_loras for row in range(16)]
    _run_case(
        torch.bfloat16,
        16,
        16,
        slots,
        [23, 11],
        True,
        max_loras=max_loras,
    )


@pytest.mark.parametrize("add_inputs", (True, False))
@pytest.mark.parametrize(
    "slots",
    (
        [-1] * 16,
        [3] * 16,
        [0, 1, 2, 3, 4] * 3 + [-1],
        [0] * 13 + [4, -1, -1],
    ),
)
def test_mixed_distributions_and_unequal_qkv(slots, add_inputs):
    _run_case(torch.float16, 32, 16, slots, [61, 17, 9], add_inputs, 3)


def test_full_graph_replays_mixed_then_all_base_without_branching():
    num_tokens, hidden_size, rank, max_loras = 16, 128, 32, 5
    metadata = GroupedLoRAMetadata.make(num_tokens, max_loras, "npu")
    metadata.prepare([row % max_loras for row in range(num_tokens)])
    x = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device="npu")
    a_weights = [
        torch.randn(
            max_loras, 1, rank, hidden_size, dtype=torch.bfloat16, device="npu"
        )
        * 0.01
    ]
    b_weights = [
        torch.randn(max_loras, 1, 64, rank, dtype=torch.bfloat16, device="npu")
        * 0.01
    ]
    shrink = torch.empty(1, num_tokens, rank, dtype=torch.float32, device="npu")
    output = torch.zeros(num_tokens, 64, dtype=torch.bfloat16, device="npu")
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(
        graph, capture_error_mode="thread_local", auto_dispatch_capture=True
    ):
        op_args = metadata.op_args(num_tokens)
        lora_shrink(x, a_weights, *op_args, shrink, 1.0)
        lora_expand(shrink, b_weights, *op_args, output, [64], 0, False)

    graph.replay()
    torch.npu.synchronize()
    assert torch.count_nonzero(output).item() > 0

    metadata.prepare([-1] * num_tokens)
    output.fill_(7)
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(output.cpu(), torch.zeros_like(output.cpu()))


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
@pytest.mark.parametrize("add_inputs", (True, False))
def test_fused_rank32_unequal_qkv(dtype, add_inputs):
    torch.manual_seed(11)
    tokens, hidden_size, rank, max_loras = 16, 128, 32, 5
    output_slices = [64, 32, 16]
    slots = [-1, 0, 3, 0, 1, 3, -1, 4, 0, 0, 3, 1, 4, -1, 0, 3]
    x = (torch.randn(tokens, hidden_size) * 0.1).to(dtype)
    a_weights = [
        (torch.randn(max_loras, 1, rank, hidden_size) * 0.02).to(dtype)
        for _ in output_slices
    ]
    b_weights = [
        (torch.randn(max_loras, 1, size, rank) * 0.02).to(dtype)
        for size in output_slices
    ]
    base = torch.randn(tokens, sum(output_slices) + 9).to(dtype)
    shrink_ref, output_ref = _reference(
        x,
        a_weights,
        b_weights,
        slots,
        0.5,
        base,
        output_slices,
        add_inputs,
        5,
    )

    indices = torch.tensor(slots, dtype=torch.long, device="npu")
    x_npu = x.npu()
    a_npu = [weight.npu() for weight in a_weights]
    b_npu = [weight.npu() for weight in b_weights]
    shrink_npu = torch.empty(3, tokens, rank, dtype=torch.float32, device="npu")
    output_npu = base.npu()
    fused_bgmv_shrink3(x_npu, a_npu, shrink_npu, indices, 0.5)
    fused_bgmv_expand3(
        shrink_npu,
        b_npu,
        output_npu,
        indices,
        output_slices,
        5,
        add_inputs,
    )
    torch.npu.synchronize()

    active_rows = torch.tensor([slot >= 0 for slot in slots])
    shrink_atol = 1e-3 if dtype == torch.float16 else 1e-2
    torch.testing.assert_close(
        shrink_npu.cpu()[:, active_rows],
        shrink_ref[:, active_rows],
        atol=shrink_atol,
        rtol=shrink_atol,
    )
    torch.testing.assert_close(
        output_npu.cpu(), output_ref, atol=1e-2, rtol=1e-2
    )


def test_fused_full_graph_replays_mixed_then_all_base():
    tokens, hidden_size, rank, max_loras = 16, 128, 32, 5
    indices = torch.tensor(
        [row % max_loras for row in range(tokens)],
        dtype=torch.long,
        device="npu",
    )
    x = torch.randn(tokens, hidden_size, dtype=torch.bfloat16, device="npu")
    a_weights = [
        torch.randn(
            max_loras, 1, rank, hidden_size, dtype=torch.bfloat16, device="npu"
        )
        * 0.01
    ]
    b_weights = [
        torch.randn(max_loras, 1, 64, rank, dtype=torch.bfloat16, device="npu")
        * 0.01
    ]
    shrink = torch.empty(1, tokens, rank, dtype=torch.float32, device="npu")
    output = torch.zeros(tokens, 64, dtype=torch.bfloat16, device="npu")
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(
        graph, capture_error_mode="thread_local", auto_dispatch_capture=True
    ):
        fused_bgmv_shrink3(x, a_weights, shrink, indices, 1.0)
        fused_bgmv_expand3(
            shrink, b_weights, output, indices, [64], 0, False
        )

    graph.replay()
    torch.npu.synchronize()
    assert torch.count_nonzero(output).item() > 0

    indices.fill_(-1)
    output.fill_(7)
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(output.cpu(), torch.zeros_like(output.cpu()))

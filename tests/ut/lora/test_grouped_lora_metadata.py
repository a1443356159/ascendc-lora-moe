# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from vllm_ascend.lora.grouped_lora import (
    GroupedLoRAMetadata,
    build_grouped_metadata,
    lora_ids_to_slots,
)
from vllm_ascend.lora.grouped_lora_dispatch import (
    make_dispatch_key,
    make_fused_dispatch_key,
    use_fused_kernel,
    use_grouped_kernel,
)


def test_lora_ids_to_slots_handles_base_and_noncontiguous_ids():
    assert lora_ids_to_slots(
        [0, 41, 99, -1, 17, 41], [41, None, 17, None]
    ) == [-1, 0, -1, -1, 2, 0]


@pytest.mark.parametrize(
    ("slot_ids", "max_loras", "expected"),
    [
        ([-1, -1, -1], 2, ([0, 1, 2], [0, 0], [0, 0, 0], [-1, -1], [False] * 3)),
        ([0, 0, 0], 1, ([0, 1, 2], [3], [0, 3], [0], [True] * 3)),
        (
            [-1, 3, 0, 3, 0, -1],
            5,
            (
                [2, 4, 1, 3, 0, 5],
                [2, 0, 0, 2, 0],
                [0, 2, 2, 2, 4, 4],
                [0, 3, -1, -1, -1],
                [True, True, True, True, False, False],
            ),
        ),
    ],
)
def test_build_grouped_metadata(slot_ids, max_loras, expected):
    assert build_grouped_metadata(slot_ids, max_loras) == expected


def test_metadata_reuses_fixed_capacity_buffers():
    metadata = GroupedLoRAMetadata.make(16, 5, "cpu")
    pointers = tuple(
        tensor.data_ptr()
        for tensor in (
            metadata.token_indices_sorted_by_lora_ids,
            metadata.num_tokens_per_lora,
            metadata.lora_token_start_loc,
            metadata.active_lora_ids,
            metadata.sorted_active_mask,
        )
    )

    metadata.prepare([-1, 4, 1, 4, -1])
    assert metadata.num_lora_tokens == 3
    assert metadata.max_tokens_per_lora == 2
    assert not metadata.no_lora
    metadata.prepare([-1] * 8)
    assert metadata.num_lora_tokens == 0
    assert metadata.max_tokens_per_lora == 0
    assert metadata.no_lora
    assert pointers == tuple(
        tensor.data_ptr()
        for tensor in (
            metadata.token_indices_sorted_by_lora_ids,
            metadata.num_tokens_per_lora,
            metadata.lora_token_start_loc,
            metadata.active_lora_ids,
            metadata.sorted_active_mask,
        )
    )
    torch.testing.assert_close(
        metadata.lora_token_start_loc, torch.zeros(6, dtype=torch.long)
    )


def test_invalid_slot_and_capacity_are_rejected():
    with pytest.raises(ValueError, match="outside"):
        build_grouped_metadata([0, 2], 2)

    metadata = GroupedLoRAMetadata.make(2, 1, "cpu")
    with pytest.raises(ValueError, match="capacity"):
        metadata.prepare([0, 0, 0])


def test_auto_dispatch_is_limited_to_benchmarked_fused_shapes():
    fused_bf16_qkv = make_fused_dispatch_key(
        op="fused_shrink",
        dtype=torch.bfloat16,
        rank=32,
        k=2048,
        n=32,
        num_slices=3,
    )
    fused_other_k = make_fused_dispatch_key(
        op="fused_shrink",
        dtype=torch.bfloat16,
        rank=32,
        k=4096,
        n=32,
        num_slices=3,
    )
    fused_fp16_qkv = make_fused_dispatch_key(
        op="fused_shrink",
        dtype=torch.float16,
        rank=32,
        k=2048,
        n=32,
        num_slices=3,
    )
    assert use_fused_kernel("auto", fused_bf16_qkv)
    assert not use_fused_kernel("auto", fused_other_k)
    assert use_fused_kernel("auto", fused_fp16_qkv)
    assert use_fused_kernel("grouped", fused_other_k)
    assert not use_fused_kernel("legacy", fused_bf16_qkv)


def test_fused_auto_dispatch_key_is_capture_stable():
    key = make_fused_dispatch_key(
        op="fused_expand",
        dtype=torch.bfloat16,
        rank=32,
        k=32,
        n=5120,
        num_slices=3,
    )
    assert not hasattr(key, "token_bucket")
    assert not hasattr(key, "tokens_per_lora_bucket")
    assert use_fused_kernel("auto", key)


def test_generic_grouped_dispatch_remains_distribution_sensitive():
    keys = {
        make_dispatch_key(
            op="shrink",
            dtype=torch.bfloat16,
            rank=32,
            num_tokens=16,
            max_tokens_per_lora=max_tokens_per_lora,
            k=2048,
            n=32,
            num_slices=3,
        )
        for max_tokens_per_lora in (1, 4, 16)
    }
    assert len(keys) == 3
    assert all(not use_grouped_kernel("auto", key) for key in keys)

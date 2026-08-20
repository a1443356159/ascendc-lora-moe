# SPDX-License-Identifier: Apache-2.0

"""Grouped dense Multi-LoRA primitives for Ascend.

The public wrapper keeps all mapping tensors at fixed capacity so the same
buffers can be reused by every LoRA-enabled layer and by ACL Graph replay.
The compute path sorts activations, never weights: the leading dimension of a
stacked LoRA weight already is the vLLM LoRA slot and maps directly to the
Ascend grouped-matmul group dimension.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Sequence


SUPPORTED_LORA_DTYPES = (torch.float16, torch.bfloat16)


def lora_ids_to_slots(
    lora_ids: Sequence[int], lora_index_to_id: Sequence[int | None]
) -> list[int]:
    """Translate request LoRA ids to weight slots, preserving Base as -1."""

    id_to_slot = {
        lora_id: slot
        for slot, lora_id in enumerate(lora_index_to_id)
        if lora_id is not None and lora_id > 0
    }
    return [id_to_slot.get(lora_id, -1) if lora_id > 0 else -1 for lora_id in lora_ids]


def build_grouped_metadata(
    slot_ids: Sequence[int], max_loras: int
) -> tuple[list[int], list[int], list[int], list[int], list[bool]]:
    """Build stable, slot-ordered metadata without a device-side sort.

    Base rows are appended after all active LoRA rows. Ascend GMM accepts a
    group list whose final value is smaller than the static input row count;
    consequently those trailing Base rows do not access a weight or execute a
    matrix multiplication.
    """

    if max_loras <= 0:
        raise ValueError(f"max_loras must be positive, got {max_loras}")

    grouped_rows: list[list[int]] = [[] for _ in range(max_loras)]
    base_rows: list[int] = []
    for row, slot in enumerate(slot_ids):
        if slot == -1:
            base_rows.append(row)
        elif 0 <= slot < max_loras:
            grouped_rows[slot].append(row)
        else:
            raise ValueError(f"LoRA slot {slot} is outside [0, {max_loras})")

    counts = [len(rows) for rows in grouped_rows]
    starts = [0]
    for count in counts:
        starts.append(starts[-1] + count)
    active_lora_ids = [slot for slot, count in enumerate(counts) if count]
    active_lora_ids.extend([-1] * (max_loras - len(active_lora_ids)))

    sorted_rows = [row for rows in grouped_rows for row in rows]
    num_lora_tokens = len(sorted_rows)
    sorted_rows.extend(base_rows)
    active_mask = [True] * num_lora_tokens + [False] * len(base_rows)
    return sorted_rows, counts, starts, active_lora_ids, active_mask


@dataclass
class GroupedLoRAMetadata:
    """Fixed-capacity metadata shared by all grouped LoRA operator calls."""

    token_indices_sorted_by_lora_ids: torch.Tensor
    num_tokens_per_lora: torch.Tensor
    lora_token_start_loc: torch.Tensor
    active_lora_ids: torch.Tensor
    sorted_active_mask: torch.Tensor
    max_num_tokens: int
    max_loras: int
    num_tokens: int = 0
    num_lora_tokens: int = 0
    max_tokens_per_lora: int = 0
    no_lora: bool = True

    @classmethod
    def make(
        cls, max_num_tokens: int, max_loras: int, device: torch.device | str
    ) -> "GroupedLoRAMetadata":
        if max_num_tokens <= 0:
            raise ValueError(
                f"max_num_tokens must be positive, got {max_num_tokens}"
            )
        return cls(
            token_indices_sorted_by_lora_ids=torch.empty(
                max_num_tokens, dtype=torch.long, device=device
            ),
            num_tokens_per_lora=torch.zeros(
                max_loras, dtype=torch.long, device=device
            ),
            lora_token_start_loc=torch.zeros(
                max_loras + 1, dtype=torch.long, device=device
            ),
            active_lora_ids=torch.full(
                (max_loras,), -1, dtype=torch.long, device=device
            ),
            sorted_active_mask=torch.zeros(
                max_num_tokens, dtype=torch.bool, device=device
            ),
            max_num_tokens=max_num_tokens,
            max_loras=max_loras,
        )

    def prepare(self, slot_ids: Sequence[int]) -> None:
        num_tokens = len(slot_ids)
        if num_tokens > self.max_num_tokens:
            raise ValueError(
                f"mapping has {num_tokens} tokens, capacity is {self.max_num_tokens}"
            )
        (
            sorted_rows,
            counts,
            starts,
            active_lora_ids,
            active_mask,
        ) = build_grouped_metadata(slot_ids, self.max_loras)

        # These are small CPU tensors copied into persistent device buffers.
        # No token-by-weight tensor and no per-layer metadata is materialized.
        self.token_indices_sorted_by_lora_ids[:num_tokens].copy_(
            torch.tensor(sorted_rows, dtype=torch.long), non_blocking=True
        )
        self.num_tokens_per_lora.copy_(
            torch.tensor(counts, dtype=torch.long), non_blocking=True
        )
        self.lora_token_start_loc.copy_(
            torch.tensor(starts, dtype=torch.long), non_blocking=True
        )
        self.active_lora_ids.copy_(
            torch.tensor(active_lora_ids, dtype=torch.long), non_blocking=True
        )
        self.sorted_active_mask[:num_tokens].copy_(
            torch.tensor(active_mask, dtype=torch.bool), non_blocking=True
        )
        self.num_tokens = num_tokens
        self.num_lora_tokens = starts[-1]
        self.max_tokens_per_lora = max(counts, default=0)
        self.no_lora = self.num_lora_tokens == 0

    def op_args(self, num_tokens: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if num_tokens > self.num_tokens:
            raise ValueError(
                f"operator requested {num_tokens} rows but mapping has {self.num_tokens}"
            )
        return (
            self.token_indices_sorted_by_lora_ids[:num_tokens],
            self.lora_token_start_loc[1:],
            self.sorted_active_mask[:num_tokens],
        )


def _weight_3d(weight: torch.Tensor) -> torch.Tensor:
    if weight.ndim == 4:
        if weight.size(1) != 1:
            raise ValueError(
                "4-D LoRA weights must have shape [max_loras, 1, N, K]"
            )
        return weight.squeeze(1)
    if weight.ndim != 3:
        raise ValueError("LoRA weights must be 3-D or 4-D")
    return weight


def grouped_lora_supported(
    inputs: torch.Tensor, weights: Sequence[torch.Tensor], max_loras: int
) -> bool:
    if inputs.ndim not in (2, 3) or not weights:
        return False
    if inputs.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    for weight in weights:
        try:
            weight_3d = _weight_3d(weight)
        except ValueError:
            return False
        if weight.dtype not in SUPPORTED_LORA_DTYPES:
            return False
        if weight_3d.size(0) != max_loras:
            return False
    return True


def _grouped_matmul(
    inputs: torch.Tensor, weight: torch.Tensor, group_list: torch.Tensor
) -> torch.Tensor:
    import torch_npu

    return torch_npu.npu_grouped_matmul(
        x=[inputs],
        weight=[weight],
        group_list=group_list,
        split_item=3,
        group_type=0,
        group_list_type=0,
    )[0]


@torch.library.custom_op(
    "vllm_ascend::lora_shrink", mutates_args=("output",)
)
def lora_shrink(
    inputs: torch.Tensor,
    weights: list[torch.Tensor],
    sorted_token_indices: torch.Tensor,
    group_list: torch.Tensor,
    sorted_active_mask: torch.Tensor,
    output: torch.Tensor,
    scale: float,
) -> None:
    """Compute packed LoRA A projections with slot-grouped Cube matmuls."""

    if output.ndim != 3 or output.size(0) != len(weights):
        raise ValueError("shrink output must have shape [num_slices, M, rank]")
    sorted_inputs = torch.index_select(inputs, 0, sorted_token_indices)
    inactive_rows = torch.logical_not(sorted_active_mask).unsqueeze(1)

    for slice_idx, weight in enumerate(weights):
        weight_3d = _weight_3d(weight)
        grouped_output = _grouped_matmul(
            sorted_inputs, weight_3d.transpose(1, 2), group_list
        )
        grouped_output.masked_fill_(inactive_rows, 0)
        if scale != 1.0:
            grouped_output.mul_(scale)
        output[slice_idx].index_copy_(
            0, sorted_token_indices, grouped_output.to(output.dtype)
        )


@lora_shrink.register_fake
def _lora_shrink_fake(
    inputs: torch.Tensor,
    weights: list[torch.Tensor],
    sorted_token_indices: torch.Tensor,
    group_list: torch.Tensor,
    sorted_active_mask: torch.Tensor,
    output: torch.Tensor,
    scale: float,
) -> None:
    return None


@torch.library.custom_op(
    "vllm_ascend::lora_expand", mutates_args=("output",)
)
def lora_expand(
    inputs: torch.Tensor,
    weights: list[torch.Tensor],
    sorted_token_indices: torch.Tensor,
    group_list: torch.Tensor,
    sorted_active_mask: torch.Tensor,
    output: torch.Tensor,
    output_slices: list[int],
    offset_start: int,
    add_inputs: bool,
) -> None:
    """Compute packed LoRA B projections and scatter to original token rows."""

    if inputs.ndim != 3 or inputs.size(0) != len(weights):
        raise ValueError("expand input must have shape [num_slices, M, rank]")
    if len(weights) != len(output_slices):
        raise ValueError("weights and output_slices must have equal length")

    inactive_rows = torch.logical_not(sorted_active_mask).unsqueeze(1)
    output_offset = offset_start
    for slice_idx, (weight, output_size) in enumerate(
        zip(weights, output_slices, strict=True)
    ):
        weight_3d = _weight_3d(weight)
        sorted_inputs = torch.index_select(
            inputs[slice_idx], 0, sorted_token_indices
        ).to(weight.dtype)
        grouped_output = _grouped_matmul(
            sorted_inputs, weight_3d.transpose(1, 2), group_list
        )
        grouped_output.masked_fill_(inactive_rows, 0)
        output_slice = output[:, output_offset : output_offset + output_size]
        if add_inputs:
            output_slice.index_add_(0, sorted_token_indices, grouped_output)
        else:
            output_slice.index_copy_(0, sorted_token_indices, grouped_output)
        output_offset += output_size


@lora_expand.register_fake
def _lora_expand_fake(
    inputs: torch.Tensor,
    weights: list[torch.Tensor],
    sorted_token_indices: torch.Tensor,
    group_list: torch.Tensor,
    sorted_active_mask: torch.Tensor,
    output: torch.Tensor,
    output_slices: list[int],
    offset_start: int,
    add_inputs: bool,
) -> None:
    return None

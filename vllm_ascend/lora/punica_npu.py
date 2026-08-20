# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable

import torch
from vllm.lora.layers import LoRAMapping
from vllm.lora.punica_wrapper.punica_base import PunicaWrapperBase

from vllm_ascend import envs
from vllm_ascend.lora.grouped_lora import (
    GroupedLoRAMetadata,
    grouped_lora_supported,
    lora_expand,
    lora_ids_to_slots,
    lora_shrink,
)
from vllm_ascend.lora.grouped_lora_dispatch import (
    make_dispatch_key,
    make_fused_dispatch_key,
    use_fused_kernel,
    use_grouped_kernel,
)
from vllm_ascend.lora.utils import refresh_all_lora_classes
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type


# The platforms that are compatible with the PyTorch-native implementation can
# inherit this class
class PunicaWrapperNPU(PunicaWrapperBase):
    """
    PunicaWrapperNPU is designed to manage and provide metadata for the punica
    kernel. The main function is to maintain the state information for
    Multi-LoRA, and to provide the interface for the pytorch punica ops.
    """

    def __init__(self, max_num_batched_tokens: int, max_batches: int, device: torch.device | str, **kwargs):
        PunicaWrapperBase.__init__(self, max_num_batched_tokens, max_batches, device)
        refresh_all_lora_classes()
        self.lora_config = kwargs.get("lora_config")
        self.max_loras = (
            self.lora_config.max_loras
            if self.lora_config is not None
            else max_batches
        )
        self.lora_kernel_mode = envs.VLLM_ASCEND_LORA_KERNEL
        self.grouped_token_metadata = GroupedLoRAMetadata.make(
            max_num_batched_tokens, self.max_loras, device
        )
        self.grouped_sampler_metadata = GroupedLoRAMetadata.make(
            max_num_batched_tokens, self.max_loras, device
        )
        self._grouped_device_supported = (
            get_ascend_device_type() != AscendDeviceType._310P
        )
        self.fused_bgmv_shrink3 = None
        self.fused_bgmv_expand3 = None
        if get_ascend_device_type() == AscendDeviceType._310P or (
            self.lora_config is not None and self.lora_config.max_lora_rank >= 128
        ):
            from vllm.lora.ops.torch_ops import (
                bgmv_expand,
                bgmv_expand_slice,
                bgmv_shrink,
                sgmv_expand,
                sgmv_expand_slice,
                sgmv_shrink,
            )
        else:
            from vllm_ascend.lora.lora_ops import (
                bgmv_expand,
                bgmv_expand_slice,
                bgmv_shrink,
                fused_bgmv_expand3,
                fused_bgmv_shrink3,
                sgmv_expand,
                sgmv_expand_slice,
                sgmv_shrink,
            )
            self.fused_bgmv_shrink3 = fused_bgmv_shrink3
            self.fused_bgmv_expand3 = fused_bgmv_expand3
        self.bgmv_expand = bgmv_expand
        self.bgmv_expand_slice = bgmv_expand_slice
        self.bgmv_shrink = bgmv_shrink
        self.sgmv_expand = sgmv_expand
        self.sgmv_expand_slice = sgmv_expand_slice
        self.sgmv_shrink = sgmv_shrink

    def update_metadata(
        self,
        mapping: LoRAMapping,
        lora_index_to_id: list[int | None],
        max_loras: int,
        vocab_size: int,
        **kwargs,
    ) -> None:
        """Update legacy and grouped metadata once for the complete batch."""

        super().update_metadata(
            mapping, lora_index_to_id, max_loras, vocab_size, **kwargs
        )
        token_slots = lora_ids_to_slots(mapping.index_mapping, lora_index_to_id)
        sampler_slots = lora_ids_to_slots(
            mapping.prompt_mapping, lora_index_to_id
        )
        self.grouped_token_metadata.prepare(token_slots)
        self.grouped_sampler_metadata.prepare(sampler_slots)
        # Decode did not update this flag in PunicaWrapperBase. Keep it valid
        # for both phases so Base-only observability and tests are consistent.
        self.no_lora = self.grouped_token_metadata.no_lora

    def _use_grouped(
        self,
        *,
        op: str,
        inputs: torch.Tensor,
        weights: tuple[torch.Tensor, ...],
        metadata: GroupedLoRAMetadata,
        n: int,
    ) -> bool:
        supported = self._grouped_device_supported and grouped_lora_supported(
            inputs, weights, self.max_loras
        )
        if not supported:
            if self.lora_kernel_mode == "grouped":
                raise ValueError(
                    "VLLM_ASCEND_LORA_KERNEL=grouped was requested for an "
                    "unsupported dtype, device, layout, or LoRA count"
                )
            return False

        rank = weights[0].shape[-2] if op == "shrink" else inputs.shape[-1]
        key = make_dispatch_key(
            op=op,
            dtype=weights[0].dtype,
            rank=rank,
            num_tokens=inputs.shape[-2],
            max_tokens_per_lora=metadata.max_tokens_per_lora,
            k=inputs.shape[-1],
            n=n,
            num_slices=len(weights),
        )
        return use_grouped_kernel(self.lora_kernel_mode, key)

    def _use_fused_vector(
        self,
        *,
        op: str,
        inputs: torch.Tensor,
        weights: tuple[torch.Tensor, ...],
        n: int,
    ) -> bool:
        rank = weights[0].shape[-2] if op == "shrink" else inputs.shape[-1]
        supported = (
            self._grouped_device_supported
            and self.fused_bgmv_shrink3 is not None
            and self.fused_bgmv_expand3 is not None
            and 1 <= len(weights) <= 3
            and rank == 32
            and all(
                weight.dtype in (torch.float16, torch.bfloat16)
                and weight.is_contiguous()
                for weight in weights
            )
            and inputs.is_contiguous()
            and (
                (
                    op == "expand"
                    and inputs.dtype == torch.float32
                    and all(weight.shape[-2] % 2 == 0 for weight in weights)
                )
                or (
                    op == "shrink"
                    and inputs.dtype == weights[0].dtype
                    and inputs.shape[-1] <= 11776
                    and inputs.shape[-1] % 16 == 0
                )
            )
        )
        if not supported:
            return False
        # This decision becomes part of one dynamically compiled backbone and
        # every FULL ACL Graph derived from it. Keep it independent of token
        # count and request-time LoRA distribution: fused BGMV indexes the
        # adapter per token and safely skips Base (-1) rows in the kernel.
        key = make_fused_dispatch_key(
            op=f"fused_{op}",
            dtype=weights[0].dtype,
            rank=rank,
            k=inputs.shape[-1],
            n=n,
            num_slices=len(weights),
        )
        return use_fused_kernel(self.lora_kernel_mode, key)

    def _shrink_prefill(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        scale: float,
    ):
        # No LoRA request, so return directly
        if self.no_lora:
            return
        self.sgmv_shrink(
            x,
            w_t_all,
            y,
            *self.prefill_metadata,
            scale,
        )

    def _shrink_decode(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        scale: float,
    ):
        self.bgmv_shrink(x, w_t_all, y, self._get_token_lora_indices(x), scale)

    def _expand_prefill(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        add_inputs: bool,
    ):
        # No LoRA request, so return directly
        if self.no_lora:
            return
        self.sgmv_expand(
            x,
            w_t_all,
            y,
            *self.prefill_metadata,
            add_inputs,
        )

    def _expand_decode(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        add_inputs: bool,
    ):
        self.bgmv_expand(x, w_t_all, y, self._get_token_lora_indices(x), add_inputs)

    def _expand_slice_prefill(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        y_offset: int,
        y_slice_size: int,
        add_inputs: bool,
    ):
        # No LoRA request, so return directly
        if self.no_lora:
            return
        self.sgmv_expand_slice(
            x,
            w_t_all,
            y,
            *self.prefill_metadata,
            y_offset,
            y_slice_size,
            add_inputs,
        )

    def _expand_slice_decode(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        y_offset: int,
        y_slice_size: int,
        add_inputs: bool,
    ):
        self.bgmv_expand_slice(
            x,
            w_t_all,
            y,
            self._get_token_lora_indices(x),
            y_offset,
            y_slice_size,
            add_inputs,
        )

    def _get_token_lora_indices(self, x: torch.Tensor) -> torch.Tensor:
        return torch.narrow(self._token_lora_indices, 0, 0, x.size(0))

    def _apply_expand(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        y_offset: int,
        y_slice_size: int,
        add_inputs: bool = True,
    ):
        """
        Perform the ` y[:,y_offset:y_offset+y_slice_size]+=x@w_t_all`
        computation, which is suitable for the
        GEMM of lora'b.
        """

        expand_slice_fun: Callable = self._expand_slice_prefill if self.is_prefill else self._expand_slice_decode
        expand_slice_fun(y, x, w_t_all, y_offset, y_slice_size, add_inputs)

    def _apply_shrink(self, y: torch.Tensor, x: torch.Tensor, w_t_all: torch.Tensor, scale: float):
        """
        Perform the ` y+=x@w_t_all` computation, which is suitable for the
        GEMM of lora'a.
        When `is_prefill is` true, it indicates that it is currently the
        prefill stage, and the `_shrink_prefill` function should be called.
        Otherwise, it is the decode stage, and the _shrink_decode function
        should be called.
        """
        y_org = y
        y = y.view(-1, y.shape[-1])
        shrink_fun: Callable = self._shrink_prefill if self.is_prefill else self._shrink_decode
        shrink_fun(y, x, w_t_all, scale)
        y = y.view_as(y_org)

    def add_shrink(
        self,
        y: tuple[torch.Tensor, ...] | torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
        scale: float,
        **kwargs,
    ):
        """
        Performs GEMM  for multiple slices of lora_a.
        When `is_prefill is` true, it indicates that it is currently the
        prefill stage, and the `_shrink_prefill` function should be called.
        Otherwise, it is the decode stage, and the _shrink_decode function
        should be called.

        Semantics:
        for i in range(len(lora_a_stacked)):
            y[i] += (x @ lora_a_stacked[i]) * scale

        Args:
            y (Union[Tuple[torch.Tensor, ...], torch.Tensor]): Output tensors
            x (torch.Tensor): Input tensor
            lora_a_stacked (Tuple[torch.Tensor, ...]): lora_a's weights
            scale (float): Scaling factor for the operation
        """

        x = x.view(-1, x.shape[-1])
        if isinstance(y, torch.Tensor) and self._use_fused_vector(
            op="shrink",
            inputs=x,
            weights=lora_a_stacked,
            n=lora_a_stacked[0].shape[-2],
        ):
            self.fused_bgmv_shrink3(
                x,
                lora_a_stacked,
                y,
                self._get_token_lora_indices(x),
                scale,
            )
            return
        if isinstance(y, torch.Tensor) and self._use_grouped(
            op="shrink",
            inputs=x,
            weights=lora_a_stacked,
            metadata=self.grouped_token_metadata,
            n=lora_a_stacked[0].shape[-2],
        ):
            lora_shrink(
                x,
                list(lora_a_stacked),
                *self.grouped_token_metadata.op_args(x.size(0)),
                y,
                scale,
            )
            return

        for slice_idx in range(len(lora_a_stacked)):
            self._apply_shrink(y[slice_idx], x, lora_a_stacked[slice_idx], scale)

    def add_expand(
        self,
        y: torch.Tensor,
        x: tuple[torch.Tensor, ...] | torch.Tensor,
        lora_b_stacked: tuple[torch.Tensor, ...],
        output_slices: tuple[int, ...],
        offset_start: int = 0,
        add_inputs=True,
        **kwargs,
    ) -> None:
        """
        Performs GEMM and bias addition for multiple slices of lora_b.

        Semantics:
            for i in range(len(lora_b_stacked)):
                slice = output_slices[i]
                y[:, offset:offset+slice] += x[i] @ lora_b_stacked[i]
                offset += slice

        Args:
            y (torch.Tensor): Output tensor.
            x (Union[Tuple[torch.Tensor, ...], torch.Tensor]): Input tensors
            lora_b_stacked (Tuple[torch.Tensor, ...]): lora_b's weight
            output_slices (Tuple[int, ...]): Every slice's size
            offset_start (int): The starting position of y, defaults to 0
            add_inputs (bool):  Defaults to True.
        """
        y_org = y
        y = y.view(-1, y.shape[-1])
        if isinstance(x, torch.Tensor) and self._use_fused_vector(
            op="expand",
            inputs=x,
            weights=lora_b_stacked,
            n=sum(output_slices),
        ):
            self.fused_bgmv_expand3(
                x,
                lora_b_stacked,
                y,
                self._get_token_lora_indices(y),
                output_slices,
                offset_start,
                add_inputs,
            )
            return
        if isinstance(x, torch.Tensor) and self._use_grouped(
            op="expand",
            inputs=x,
            weights=lora_b_stacked,
            metadata=self.grouped_token_metadata,
            n=sum(output_slices),
        ):
            lora_expand(
                x,
                list(lora_b_stacked),
                *self.grouped_token_metadata.op_args(x.size(1)),
                y,
                list(output_slices),
                offset_start,
                add_inputs,
            )
            return

        offset_left = offset_start
        for slice_idx in range(len(lora_b_stacked)):
            self._apply_expand(
                y,
                x[slice_idx],
                lora_b_stacked[slice_idx],
                offset_left,
                output_slices[slice_idx],
                add_inputs=add_inputs,
            )
            offset_left += output_slices[slice_idx]
        y = y.view_as(y_org)

    def add_lora_embedding(
        self, y: torch.Tensor, x: torch.Tensor, lora_b_stacked: torch.Tensor, add_inputs: bool = True, **kwargs
    ) -> None:
        """
        Applies lora  specifically for VocabParallelEmbeddingWithLoRA.

        Semantics:
            y += x @ lora_b_stacked

        Args:
            y (torch.Tensor): Output tensor.
            x (torch.Tensor): Input tensor.
            lora_b_stacked (torch.Tensor): lora_b's weights.
            add_inputs (bool): Default to True.
        """

        # Embedding layer only need expand op
        x = x.to(torch.float32)
        packed_x = x.unsqueeze(0)
        weights = (lora_b_stacked,)
        if self._use_grouped(
            op="expand",
            inputs=packed_x,
            weights=weights,
            metadata=self.grouped_token_metadata,
            n=lora_b_stacked.shape[-2],
        ):
            y_flat = y.view(-1, y.shape[-1])
            lora_expand(
                packed_x,
                [lora_b_stacked],
                *self.grouped_token_metadata.op_args(x.size(0)),
                y_flat,
                [lora_b_stacked.shape[-2]],
                0,
                add_inputs,
            )
            return

        expand_fun: Callable = self._expand_prefill if self.is_prefill else self._expand_decode
        expand_fun(y, x, lora_b_stacked, add_inputs)

    def add_lora_linear(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
        lora_b_stacked: tuple[torch.Tensor, ...],
        scale: float,
        output_slices: tuple[int, ...],
        *,
        buffer: tuple[torch.Tensor, ...] | None = None,
        **kwargs,
    ) -> None:
        """
        Applicable to linear-related lora.

        Semantics:
            for i in range(len(lora_a_stacked)):
                y[i] += (
                    x[i].unsqueeze(0) @ lora_a_stacked[
                    indices[i], layer_idx, :, :] @ lora_b_stacked[
                    indices[i], layer_idx, :, :]
                    * scale
                    ).squeeze(0)+lora_bias_stacked[i]

        Args:
            y (torch.Tensor): Output tensor. Will be changed in-place.
            x (torch.Tensor): Input tensor
            lora_a_stacked (Tuple[torch.Tensor, ...]): lora_a's weight.
            lora_b_stacked (Tuple[torch.Tensor, ...]): lora_b's weight.
            lora_bias_stacked (Optional[Tuple[torch.Tensor, ...]]): lora's bias.
            scale (float): Scaling factor.
            output_slices (Tuple[int, ...]): Every slice's size.
            buffer (Optional[Tuple[torch.Tensor, ...]]): Defaults to None.
        """

        assert len(lora_a_stacked) == len(lora_b_stacked) == len(output_slices)

        if buffer is None:
            r = lora_b_stacked[0].size(-1)
            num_tokens = x.numel() // x.shape[-1]
            # Match CUDA Punica's packed [slice, token, rank] contract. The
            # grouped shrink overwrites every row, including Base rows with 0.
            buffer = torch.empty(
                (len(output_slices), num_tokens, r),
                dtype=torch.float32,
                device=x.device,
            )
        add_inputs = kwargs.pop("add_inputs", True)
        self.add_shrink(buffer, x, lora_a_stacked, scale, **kwargs)
        self.add_expand(
            y,
            buffer,
            lora_b_stacked,
            output_slices,
            add_inputs=add_inputs,
            **kwargs,
        )

    def add_lora_logits(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: torch.Tensor,
        lora_b_stacked: torch.Tensor,
        scale,
        *,
        buffer: torch.Tensor | None = None,
        **kwargs,
    ) -> None:
        """
        Applies lora  specifically for LogitsProcessorWithLoRA.

        Semantics:
            buffer = (x @ lora_a_stacked) * scale
            y += buffer @ lora_b_stacked

        Args:
            y (torch.Tensor): Output tensor.
            x (torch.Tensor): Input tensor.
            lora_a_stacked (torch.Tensor): lora_a's weights.
            lora_b_stacked (torch.Tensor):lora_b's weights.
            scale (float): Scaling factor.
            buffer (Optional[torch.Tensor]):Default to None.
        """
        y_org = y
        y = y.view(-1, y.shape[-1])
        x = x.view(-1, x.shape[-1])
        r = lora_b_stacked.size(-1)

        if buffer is None:
            buffer = torch.empty((x.size(0), r), dtype=torch.float32, device=x.device)

        packed_buffer = buffer.unsqueeze(0)
        a_weights = (lora_a_stacked,)
        b_weights = (lora_b_stacked,)
        use_grouped_shrink = self._use_grouped(
            op="shrink",
            inputs=x,
            weights=a_weights,
            metadata=self.grouped_sampler_metadata,
            n=r,
        )
        use_grouped_expand = self._use_grouped(
            op="expand",
            inputs=packed_buffer,
            weights=b_weights,
            metadata=self.grouped_sampler_metadata,
            n=lora_b_stacked.shape[-2],
        )
        if use_grouped_shrink and use_grouped_expand:
            lora_shrink(
                x,
                [lora_a_stacked],
                *self.grouped_sampler_metadata.op_args(x.size(0)),
                packed_buffer,
                scale,
            )
            lora_expand(
                packed_buffer,
                [lora_b_stacked],
                *self.grouped_sampler_metadata.op_args(x.size(0)),
                y,
                [lora_b_stacked.shape[-2]],
                0,
                True,
            )
            return

        indices = torch.narrow(self._sampler_indices, 0, 0, x.size(0))

        self.bgmv_shrink(x, lora_a_stacked, buffer, indices, scale)
        self.bgmv_expand(buffer, lora_b_stacked, y, indices, add_inputs=True)

        y = y.view_as(y_org)

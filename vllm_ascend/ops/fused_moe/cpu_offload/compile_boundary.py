# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Opaque graph boundaries for the experimental compiled CPU MoE path.

The boundary deliberately owns both device transfers and the CPU custom-op
call.  PIECEWISE compilation can therefore leave the heterogeneous section in
eager mode without attempting to capture a D2H/H2D copy in an ACLGraph.
"""

from __future__ import annotations

import torch

CPU_MOE_BOUNDARY_OP = "vllm_ascend::cpu_moe_offload_numa_tp"
# vLLM invokes the quant method from inside these opaque runner ops.  Dynamo
# therefore cannot see CPU_MOE_BOUNDARY_OP as a node in the outer model graph.
# Split on the runner ops as well so their host transfers are never executed
# while an ACLGraph stream is being captured.
MOE_RUNNER_BOUNDARY_OPS = (
    "vllm::moe_forward",
    "vllm::moe_forward_shared",
)
CPU_MOE_COMPILE_SPLITTING_OPS = (
    *MOE_RUNNER_BOUNDARY_OPS,
    CPU_MOE_BOUNDARY_OP,
)
KV_CACHE_UPDATE_SPLITTING_OPS = (
    "vllm::unified_kv_cache_update",
    "vllm::unified_mla_kv_cache_update",
)


def build_cpu_moe_compile_splitting_ops() -> list[str]:
    """Extend vLLM's PIECEWISE defaults with the heterogeneous boundary."""
    from vllm.config import CompilationConfig

    return list(
        dict.fromkeys(
            (
                *CompilationConfig._attention_ops,
                *KV_CACHE_UPDATE_SPLITTING_OPS,
                *CPU_MOE_COMPILE_SPLITTING_OPS,
            )
        )
    )

_CPU_MOE_COMPILE_LIBRARY = torch.library.Library("vllm_ascend", "FRAGMENT")
_CPU_MOE_COMPILE_LIBRARY.define(
    "cpu_moe_offload_numa_tp(Tensor hidden_states, Tensor topk_ids, "
    "Tensor topk_weights, Tensor owner_w13, Tensor owner_w2, "
    "Tensor numa_tp_w13, Tensor numa_tp_w2, "
    "int[] cpu_ids, int[] node_offsets, int decode_threads_per_numa, "
    "int decode_spin_us) -> Tensor"
)


def _copy_routing_inputs_to_cpu(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        hidden_states.to(device="cpu"),
        topk_ids.to(device="cpu", dtype=torch.int64),
        topk_weights.to(device="cpu", dtype=torch.float32),
    )


def _cpu_moe_offload_numa_tp(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    owner_w13: torch.Tensor,
    owner_w2: torch.Tensor,
    numa_tp_w13: torch.Tensor,
    numa_tp_w2: torch.Tensor,
    cpu_ids: list[int],
    node_offsets: list[int],
    decode_threads_per_numa: int,
    decode_spin_us: int,
) -> torch.Tensor:
    hidden_cpu, ids_cpu, weights_cpu = _copy_routing_inputs_to_cpu(
        hidden_states, topk_ids, topk_weights
    )
    if int(hidden_cpu.shape[0]) == 1:
        output_cpu, _, _ = (
            torch.ops._C_ascend.cpu_moe_packed_forward_numa_tp_decode_last_arriver_sched_trace(
                hidden_cpu.contiguous(),
                ids_cpu.contiguous(),
                weights_cpu.contiguous(),
                numa_tp_w13,
                numa_tp_w2,
                cpu_ids,
                node_offsets,
                decode_threads_per_numa,
                decode_spin_us,
                False,
                False,
            )
        )
    else:
        output_cpu, _, _ = torch.ops._C_ascend.cpu_moe_packed_forward_numa_phased(
            hidden_cpu.contiguous(),
            ids_cpu.contiguous(),
            weights_cpu.contiguous(),
            owner_w13,
            owner_w2,
            cpu_ids,
            node_offsets,
            False,
        )
    return output_cpu.to(device=hidden_states.device, dtype=hidden_states.dtype)


def _fake_cpu_moe_boundary(
    hidden_states: torch.Tensor,
    *_args,
    **_kwargs,
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


_CPU_MOE_COMPILE_LIBRARY.impl(
    "cpu_moe_offload_numa_tp",
    _cpu_moe_offload_numa_tp,
    "CompositeExplicitAutograd",
)
_CPU_MOE_COMPILE_LIBRARY._register_fake(
    "cpu_moe_offload_numa_tp", _fake_cpu_moe_boundary
)


def run_numa_tp_boundary(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    owner_w13: torch.Tensor,
    owner_w2: torch.Tensor,
    numa_tp_w13: torch.Tensor,
    numa_tp_w2: torch.Tensor,
    cpu_ids: list[int],
    node_offsets: list[int],
    decode_threads_per_numa: int,
    decode_spin_us: int,
) -> torch.Tensor:
    """Run Prefill or Decode through one opaque heterogeneous boundary."""
    return torch.ops.vllm_ascend.cpu_moe_offload_numa_tp(
        hidden_states,
        topk_ids,
        topk_weights,
        owner_w13,
        owner_w2,
        numa_tp_w13,
        numa_tp_w2,
        cpu_ids,
        node_offsets,
        decode_threads_per_numa,
        decode_spin_us,
    )

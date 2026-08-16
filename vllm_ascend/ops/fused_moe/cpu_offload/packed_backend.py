# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Packed NEON backend with outer expert parallelism."""

from __future__ import annotations

import os

import torch

from vllm_ascend.ops.fused_moe.cpu_offload.backend_metrics import (
    BACKEND_TIMING_NAMES,
    CpuMoEBackendMetrics,
    expert_route_counts,
)
from vllm_ascend.ops.fused_moe.cpu_offload.extension import (
    ensure_cpu_moe_extension_loaded,
)

MAX_CPU_MOE_THREADS = 256


class PackedNeonCpuMoEBackend:
    """Run packed FP32 experts with one OpenMP task per active expert."""

    def __init__(
        self,
        threads: int,
        detailed_metrics: CpuMoEBackendMetrics | None = None,
    ) -> None:
        ensure_cpu_moe_extension_loaded()
        self.threads = self._resolve_threads(threads)
        self.detailed_metrics = detailed_metrics or CpuMoEBackendMetrics(False)

    @staticmethod
    def _resolve_threads(threads: int) -> int:
        if threads < 0 or threads > MAX_CPU_MOE_THREADS:
            raise ValueError(
                f"CPU MoE threads must be in [0,{MAX_CPU_MOE_THREADS}], got {threads}"
            )
        if threads:
            return threads
        affinity_count = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else (os.cpu_count() or 1)
        )
        return min(MAX_CPU_MOE_THREADS, max(1, affinity_count))

    def prepare_weights(
        self, w13_weight: torch.Tensor, w2_weight: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        for name, weight in (("w13_weight", w13_weight), ("w2_weight", w2_weight)):
            if weight.device.type != "cpu" or weight.dtype != torch.float32:
                raise ValueError(
                    f"packed_neon requires CPU FP32 {name}, got "
                    f"device={weight.device.type}, dtype={weight.dtype}"
                )
            if not weight.is_contiguous():
                raise ValueError(f"packed_neon requires contiguous {name}")
        return (
            torch.ops._C_ascend.cpu_moe_pack_weight(w13_weight, self.threads),
            torch.ops._C_ascend.cpu_moe_pack_weight(w2_weight, self.threads),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
    ) -> torch.Tensor:
        collect_metrics = self.detailed_metrics.enabled
        output, timings_ns = torch.ops._C_ascend.cpu_moe_packed_forward(
            hidden_states.contiguous(),
            topk_ids.contiguous(),
            topk_weights.to(dtype=torch.float32).contiguous(),
            w13_weight,
            w2_weight,
            self.threads,
            collect_metrics,
        )
        if collect_metrics:
            route_counts = expert_route_counts(topk_ids, int(w13_weight.shape[0]))
            timing_values = timings_ns.tolist()
            if len(timing_values) != len(BACKEND_TIMING_NAMES):
                raise RuntimeError(
                    "packed CPU MoE timing schema does not match the Python collector"
                )
            self.detailed_metrics.record(
                tokens=int(hidden_states.shape[0]),
                routed_slots=int(topk_ids.numel()),
                active_experts=sum(value > 0 for value in route_counts),
                expert_token_counts=route_counts,
                timings_ms={
                    name: value / 1_000_000
                    for name, value in zip(
                        BACKEND_TIMING_NAMES, timing_values, strict=True
                    )
                },
            )
        return output

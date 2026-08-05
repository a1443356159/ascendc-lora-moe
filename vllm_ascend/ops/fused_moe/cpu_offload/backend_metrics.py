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

"""Detailed operation timings for the torch reference CPU MoE backend."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import torch

from vllm_ascend.ops.fused_moe.cpu_offload.phase_metrics import (
    BUCKET_NAMES,
    MULTI_TOKEN_BUCKET,
    SINGLE_TOKEN_BUCKET,
)

BACKEND_TIMING_NAMES = (
    "validation",
    "output_init",
    "expert_discovery",
    "dispatch_gather",
    "w13_weight_cast",
    "w13_gemm",
    "activation",
    "w2_weight_cast",
    "w2_gemm",
    "weighted_reduction",
    "output_cast",
    "unattributed",
    "backend_total",
)


@dataclass
class _Timing:
    total_ms: float = 0.0
    min_ms: float = float("inf")
    max_ms: float = 0.0

    def add(self, value_ms: float) -> None:
        self.total_ms += value_ms
        self.min_ms = min(self.min_ms, value_ms)
        self.max_ms = max(self.max_ms, value_ms)

    def reset(self) -> None:
        self.total_ms = 0.0
        self.min_ms = float("inf")
        self.max_ms = 0.0

    def snapshot(self, calls: int) -> dict[str, float | None]:
        return {
            "total_ms": self.total_ms,
            "mean_ms": self.total_ms / calls if calls else None,
            "min_ms": self.min_ms if calls else None,
            "max_ms": self.max_ms if calls else None,
        }


@dataclass
class _Bucket:
    calls: int = 0
    tokens: int = 0
    routed_slots: int = 0
    active_experts_sum: int = 0
    timings: dict[str, _Timing] = field(
        default_factory=lambda: {name: _Timing() for name in BACKEND_TIMING_NAMES}
    )


class CpuMoEBackendMetrics:
    """Aggregate one timing sample per backend forward, never per-token arrays."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self.layer_name: str | None = None
        self.layer_index: int | None = None
        self._buckets = {name: _Bucket() for name in BUCKET_NAMES}

    def bind_layer(self, layer: torch.nn.Module) -> None:
        if not self.enabled:
            return
        self.layer_name = str(getattr(layer, "layer_name", "unknown"))
        layer_index = getattr(layer, "layer_id", None)
        self.layer_index = int(layer_index) if layer_index is not None else None

    def record(
        self,
        *,
        tokens: int,
        routed_slots: int,
        active_experts: int,
        timings_ms: dict[str, float],
    ) -> None:
        if not self.enabled:
            return
        missing = set(BACKEND_TIMING_NAMES).difference(timings_ms)
        if missing:
            raise ValueError(f"CPU MoE backend timing sample missing {sorted(missing)}")
        bucket_name = SINGLE_TOKEN_BUCKET if tokens == 1 else MULTI_TOKEN_BUCKET
        bucket = self._buckets[bucket_name]
        bucket.calls += 1
        bucket.tokens += tokens
        bucket.routed_slots += routed_slots
        bucket.active_experts_sum += active_experts
        for name in BACKEND_TIMING_NAMES:
            bucket.timings[name].add(timings_ms[name])

    def reset(self) -> None:
        for bucket in self._buckets.values():
            bucket.calls = 0
            bucket.tokens = 0
            bucket.routed_slots = 0
            bucket.active_experts_sum = 0
            for timing in bucket.timings.values():
                timing.reset()

    def snapshot(self) -> dict[str, Any]:
        buckets = {}
        for name in BUCKET_NAMES:
            bucket = self._buckets[name]
            buckets[name] = {
                "calls": bucket.calls,
                "tokens": bucket.tokens,
                "routed_slots": bucket.routed_slots,
                "active_experts_sum": bucket.active_experts_sum,
                "active_experts_mean": (
                    bucket.active_experts_sum / bucket.calls
                    if bucket.calls
                    else None
                ),
                "timing": {
                    timing_name: timing.snapshot(bucket.calls)
                    for timing_name, timing in bucket.timings.items()
                },
            }
        return {
            "layer_name": self.layer_name,
            "layer_index": self.layer_index,
            "buckets": buckets,
        }


def snapshot_cpu_moe_backend_metrics(model: torch.nn.Module) -> dict[str, Any]:
    collectors = list(_iter_collectors(model))
    layers = [collector.snapshot() for collector in collectors]
    layers.sort(key=_layer_sort_key)
    return {
        "schema_version": 1,
        "enabled": any(collector.enabled for collector in collectors),
        "timing_names": list(BACKEND_TIMING_NAMES),
        "layers": layers,
    }


def reset_cpu_moe_backend_metrics(model: torch.nn.Module) -> None:
    for collector in _iter_collectors(model):
        collector.reset()


def snapshot_cpu_moe_runtime(model: torch.nn.Module) -> dict[str, Any]:
    """Capture worker-local runtime and expert tensor metadata."""
    layers = []
    for module in model.modules():
        method = getattr(module, "quant_method", None)
        collector = getattr(method, "backend_metrics", None)
        if not isinstance(collector, CpuMoEBackendMetrics):
            continue
        w13_weight = getattr(module, "w13_weight", None)
        w2_weight = getattr(module, "w2_weight", None)
        if w13_weight is None or w2_weight is None:
            continue
        top_k = getattr(module, "top_k", None)
        layers.append(
            {
                "layer_name": str(getattr(module, "layer_name", "unknown")),
                "layer_index": getattr(module, "layer_id", None),
                "w13_shape": list(w13_weight.shape),
                "w2_shape": list(w2_weight.shape),
                "weight_dtype": str(w13_weight.dtype),
                "weight_device": w13_weight.device.type,
                "backend": type(getattr(method, "backend", None)).__name__,
                "backend_threads": getattr(getattr(method, "backend", None), "threads", None),
                "num_experts": int(w13_weight.shape[0]),
                "expert_id_range": [0, int(w13_weight.shape[0]) - 1],
                "hidden_size": int(w13_weight.shape[2]),
                "intermediate_size": int(w2_weight.shape[2]),
                "top_k": int(top_k) if top_k is not None else None,
                "resident_npu_experts": int(method.config.resident_npu_experts),
                "compute_dtype": "torch.float32",
            }
        )
    layers.sort(key=_layer_sort_key)
    first_layer = layers[0] if layers else None
    process_status = _read_process_status()
    return {
        "worker_pid": os.getpid(),
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "torch_parallel_info": torch.__config__.parallel_info(),
        "cpu_affinity": (
            sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
        ),
        "process_status": process_status,
        "layer_count": len(layers),
        "expert_tensors": first_layer,
    }


def _iter_collectors(model: torch.nn.Module):
    seen: set[int] = set()
    for module in model.modules():
        method = getattr(module, "quant_method", None)
        collector = getattr(method, "backend_metrics", None)
        if isinstance(collector, CpuMoEBackendMetrics) and id(collector) not in seen:
            seen.add(id(collector))
            yield collector


def _layer_sort_key(item: dict[str, Any]) -> tuple[bool, int, str]:
    layer_index = item.get("layer_index")
    return (
        layer_index is None,
        int(layer_index) if layer_index is not None else 0,
        str(item.get("layer_name") or ""),
    )


def _read_process_status() -> dict[str, str]:
    wanted = {
        "Cpus_allowed_list",
        "Mems_allowed_list",
        "Threads",
        "VmHWM",
        "VmRSS",
        "voluntary_ctxt_switches",
        "nonvoluntary_ctxt_switches",
    }
    values: dict[str, str] = {}
    try:
        with open("/proc/self/status", encoding="utf-8") as stream:
            for line in stream:
                name, separator, value = line.partition(":")
                if separator and name in wanted:
                    values[name] = value.strip()
    except OSError:
        pass
    return values

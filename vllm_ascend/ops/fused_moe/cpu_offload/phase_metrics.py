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

"""Aggregate synchronous CPU-offload phase timings without extra NPU syncs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

SINGLE_TOKEN_BUCKET = "single_token_forward"
MULTI_TOKEN_BUCKET = "multi_token_forward"
BUCKET_NAMES = (MULTI_TOKEN_BUCKET, SINGLE_TOKEN_BUCKET)
PHASE_NAMES = ("d2h", "cpu", "h2d", "total")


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
class _PhaseBucket:
    calls: int = 0
    tokens: int = 0
    active_experts_sum: int = 0
    timings: dict[str, _Timing] = field(
        default_factory=lambda: {name: _Timing() for name in PHASE_NAMES}
    )


class CpuMoEPhaseMetrics:
    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self.layer_name: str | None = None
        self.layer_index: int | None = None
        self._buckets = {name: _PhaseBucket() for name in BUCKET_NAMES}

    def record(
        self,
        *,
        layer: torch.nn.Module,
        tokens: int,
        active_experts: int,
        d2h_ms: float,
        cpu_ms: float,
        h2d_ms: float,
        total_ms: float,
    ) -> None:
        if not self.enabled:
            return
        self.layer_name = str(getattr(layer, "layer_name", "unknown"))
        layer_index = getattr(layer, "layer_id", None)
        self.layer_index = int(layer_index) if layer_index is not None else None
        bucket_name = SINGLE_TOKEN_BUCKET if tokens == 1 else MULTI_TOKEN_BUCKET
        bucket = self._buckets[bucket_name]
        bucket.calls += 1
        bucket.tokens += tokens
        bucket.active_experts_sum += active_experts
        for name, value in (
            ("d2h", d2h_ms),
            ("cpu", cpu_ms),
            ("h2d", h2d_ms),
            ("total", total_ms),
        ):
            bucket.timings[name].add(value)

    def reset(self) -> None:
        for bucket in self._buckets.values():
            bucket.calls = 0
            bucket.tokens = 0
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
                "active_experts_sum": bucket.active_experts_sum,
                "active_experts_mean": (
                    bucket.active_experts_sum / bucket.calls
                    if bucket.calls
                    else None
                ),
                "timing": {
                    phase: timing.snapshot(bucket.calls)
                    for phase, timing in bucket.timings.items()
                },
            }
        return {
            "layer_name": self.layer_name,
            "layer_index": self.layer_index,
            "buckets": buckets,
        }


def snapshot_cpu_moe_phase_metrics(model: torch.nn.Module) -> dict[str, Any]:
    collectors = list(_iter_collectors(model))
    layers = [collector.snapshot() for collector in collectors]
    layers.sort(
        key=lambda item: (
            item["layer_index"] is None,
            item["layer_index"] if item["layer_index"] is not None else 0,
            item["layer_name"] or "",
        )
    )
    return {
        "schema_version": 1,
        "enabled": any(collector.enabled for collector in collectors),
        "layers": layers,
    }


def reset_cpu_moe_phase_metrics(model: torch.nn.Module) -> None:
    for collector in _iter_collectors(model):
        collector.reset()


def _iter_collectors(model: torch.nn.Module):
    seen: set[int] = set()
    for module in model.modules():
        method = getattr(module, "quant_method", None)
        collector = getattr(method, "phase_metrics", None)
        if isinstance(collector, CpuMoEPhaseMetrics) and id(collector) not in seen:
            seen.add(id(collector))
            yield collector

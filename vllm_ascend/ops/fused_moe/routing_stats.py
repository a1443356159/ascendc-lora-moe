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

"""Low-overhead logical routed-expert statistics for Ascend MoE paths."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from vllm_ascend import envs

SINGLE_TOKEN_BUCKET = "single_token_forward"
MULTI_TOKEN_BUCKET = "multi_token_forward"
BUCKET_NAMES = (MULTI_TOKEN_BUCKET, SINGLE_TOKEN_BUCKET)

_VALID_DEVICES = {"auto", "cpu", "npu"}
_VALID_METRICS = {"count", "count_and_mass"}


@dataclass(frozen=True)
class MoERoutingStatsConfig:
    enabled: bool = False
    device: str = "auto"
    metrics: str = "count"

    @classmethod
    def from_env(cls) -> "MoERoutingStatsConfig":
        config = cls(
            enabled=envs.VLLM_ASCEND_MOE_ROUTING_STATS,
            device=envs.VLLM_ASCEND_MOE_ROUTING_STATS_DEVICE,
            metrics=envs.VLLM_ASCEND_MOE_ROUTING_STATS_METRICS,
        )
        config.validate()
        return config

    def validate(self) -> None:
        if self.device not in _VALID_DEVICES:
            raise ValueError(
                "VLLM_ASCEND_MOE_ROUTING_STATS_DEVICE must be one of "
                f"{sorted(_VALID_DEVICES)}, got {self.device!r}"
            )
        if self.metrics not in _VALID_METRICS:
            raise ValueError(
                "VLLM_ASCEND_MOE_ROUTING_STATS_METRICS must be one of "
                f"{sorted(_VALID_METRICS)}, got {self.metrics!r}"
            )


@dataclass
class _BucketState:
    calls: int
    tokens: int
    routed_slots: int
    expert_counts: torch.Tensor
    routing_mass: torch.Tensor | None
    unique_experts_sum: torch.Tensor


class RoutedExpertStats:
    """Accumulate per-layer expert selection histograms on CPU or NPU."""

    def __init__(self, config: MoERoutingStatsConfig, *, cpu_offload: bool) -> None:
        self.config = config
        self.cpu_offload = cpu_offload
        self.layer_name: str | None = None
        self.layer_index: int | None = None
        self.num_experts: int | None = None
        self.accumulator_device: torch.device | None = None
        self._buckets: dict[str, _BucketState] = {}

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    @property
    def collects_mass(self) -> bool:
        return self.config.metrics == "count_and_mass"

    def resolved_device_type(self) -> str:
        if self.config.device == "auto":
            return "cpu" if self.cpu_offload else "npu"
        if self.config.device == "cpu" and not self.cpu_offload:
            raise ValueError(
                "CPU routing statistics are supported only by CPU-offload mode; "
                "use device='npu' or 'auto' for native Ascend MoE"
            )
        return self.config.device

    def record(
        self,
        *,
        layer: torch.nn.Module,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        in_profile_run: bool,
    ) -> None:
        if not self.enabled or in_profile_run:
            return
        if topk_ids.ndim != 2 or topk_weights.shape != topk_ids.shape:
            raise ValueError(
                "routing statistics require matching [tokens, top_k] IDs and weights"
            )

        num_experts = self._resolve_num_experts(layer, topk_ids)
        self._initialize_metadata(layer, num_experts)
        accumulator_device = self._resolve_accumulator_device(topk_ids)
        ids = topk_ids.reshape(-1).to(device=accumulator_device)
        if ids.dtype not in (torch.int32, torch.int64):
            ids = ids.to(torch.int64)

        bucket_name = (
            SINGLE_TOKEN_BUCKET if topk_ids.shape[0] == 1 else MULTI_TOKEN_BUCKET
        )
        state = self._buckets.get(bucket_name)
        if state is None:
            state = self._new_bucket(num_experts, accumulator_device)
            self._buckets[bucket_name] = state

        histogram = torch.bincount(ids, minlength=num_experts)
        state.expert_counts.add_(histogram.to(dtype=state.expert_counts.dtype))
        state.unique_experts_sum.add_((histogram > 0).sum())
        if state.routing_mass is not None:
            weights = topk_weights.reshape(-1).to(
                device=accumulator_device, dtype=torch.float32
            )
            mass = torch.bincount(ids, weights=weights, minlength=num_experts)
            state.routing_mass.add_(mass.to(dtype=state.routing_mass.dtype))

        state.calls += 1
        state.tokens += int(topk_ids.shape[0])
        state.routed_slots += int(topk_ids.numel())

    def reset(self) -> None:
        for state in self._buckets.values():
            state.calls = 0
            state.tokens = 0
            state.routed_slots = 0
            state.expert_counts.zero_()
            state.unique_experts_sum.zero_()
            if state.routing_mass is not None:
                state.routing_mass.zero_()

    def snapshot(self) -> dict[str, Any]:
        buckets: dict[str, Any] = {}
        for name in BUCKET_NAMES:
            state = self._buckets.get(name)
            if state is None:
                buckets[name] = self._empty_bucket_snapshot()
                continue
            buckets[name] = {
                "calls": state.calls,
                "tokens": state.tokens,
                "routed_slots": state.routed_slots,
                "expert_counts": state.expert_counts.cpu().to(torch.int64).tolist(),
                "routing_mass": (
                    state.routing_mass.cpu().to(torch.float64).tolist()
                    if state.routing_mass is not None
                    else None
                ),
                "unique_experts_sum": int(state.unique_experts_sum.cpu().item()),
            }
        return {
            "layer_name": self.layer_name,
            "layer_index": self.layer_index,
            "num_experts": self.num_experts,
            "accumulator_device": (
                self.accumulator_device.type
                if self.accumulator_device is not None
                else self.resolved_device_type()
            ),
            "metrics": self.config.metrics,
            "buckets": buckets,
        }

    def _initialize_metadata(self, layer: torch.nn.Module, num_experts: int) -> None:
        layer_name = str(getattr(layer, "layer_name", "unknown"))
        layer_index = getattr(layer, "layer_id", None)
        if layer_index is None:
            layer_index = _parse_layer_index(layer_name)
        if self.num_experts is not None and self.num_experts != num_experts:
            raise ValueError(
                "routing statistics expert count changed from "
                f"{self.num_experts} to {num_experts}"
            )
        self.layer_name = layer_name
        self.layer_index = int(layer_index) if layer_index is not None else None
        self.num_experts = num_experts

    def _resolve_accumulator_device(self, topk_ids: torch.Tensor) -> torch.device:
        device_type = self.resolved_device_type()
        if device_type == "cpu":
            device = torch.device("cpu")
        else:
            if topk_ids.device.type != "npu":
                raise ValueError(
                    "NPU routing statistics require topk_ids on NPU, got "
                    f"{topk_ids.device}"
                )
            device = topk_ids.device
        if self.accumulator_device is not None and self.accumulator_device != device:
            raise ValueError(
                "routing statistics accumulator device changed from "
                f"{self.accumulator_device} to {device}"
            )
        self.accumulator_device = device
        return device

    @staticmethod
    def _resolve_num_experts(layer: torch.nn.Module, topk_ids: torch.Tensor) -> int:
        for owner, name in (
            (layer, "global_num_experts"),
            (getattr(layer, "moe_config", None), "num_experts"),
        ):
            value = getattr(owner, name, None) if owner is not None else None
            if value is not None and int(value) > 0:
                return int(value)
        if topk_ids.numel() == 0:
            raise ValueError("cannot infer expert count from empty routing IDs")
        if topk_ids.device.type != "cpu":
            raise ValueError(
                "NPU routing statistics require global_num_experts or "
                "moe_config.num_experts metadata; refusing a synchronizing "
                "topk_ids.max().item() fallback"
            )
        return int(topk_ids.max().item()) + 1

    def _new_bucket(
        self, num_experts: int, device: torch.device
    ) -> _BucketState:
        # The first real forward runs under torch.inference_mode(). Counters
        # must outlive that forward and be reset later by WorkerBase.apply_model,
        # which runs outside inference mode. Create normal tensors so both
        # contexts may update them in place.
        with torch.inference_mode(False):
            return _BucketState(
                calls=0,
                tokens=0,
                routed_slots=0,
                expert_counts=torch.zeros(
                    num_experts, dtype=torch.int64, device=device
                ),
                routing_mass=(
                    torch.zeros(num_experts, dtype=torch.float32, device=device)
                    if self.collects_mass
                    else None
                ),
                unique_experts_sum=torch.zeros(
                    (), dtype=torch.int64, device=device
                ),
            )

    def _empty_bucket_snapshot(self) -> dict[str, Any]:
        size = self.num_experts or 0
        return {
            "calls": 0,
            "tokens": 0,
            "routed_slots": 0,
            "expert_counts": [0] * size,
            "routing_mass": [0.0] * size if self.collects_mass else None,
            "unique_experts_sum": 0,
        }


def snapshot_moe_routing_stats(model: torch.nn.Module) -> dict[str, Any]:
    """Return a compact worker-local snapshot for ``LLM.apply_model``."""
    collectors = list(_iter_collectors(model))
    if any(
        collector.accumulator_device is not None
        and collector.accumulator_device.type == "npu"
        for collector in collectors
    ):
        torch.npu.synchronize()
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


def reset_moe_routing_stats(model: torch.nn.Module) -> None:
    """Reset all routed-expert collectors inside a worker model."""
    for collector in _iter_collectors(model):
        collector.reset()


def _iter_collectors(model: torch.nn.Module):
    seen: set[int] = set()
    for module in model.modules():
        method = getattr(module, "quant_method", None)
        collector = getattr(method, "routing_stats", None)
        if isinstance(collector, RoutedExpertStats) and id(collector) not in seen:
            seen.add(id(collector))
            yield collector


def _parse_layer_index(layer_name: str) -> int | None:
    components = layer_name.split(".")
    for index, component in enumerate(components[:-1]):
        if component == "layers" and components[index + 1].isdigit():
            return int(components[index + 1])
    return None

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

import math
import os
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch

from vllm_ascend.cpu_binding import snapshot_process_cpu_moe_worker_affinity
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

ROUTING_DISTRIBUTION_NAMES = (
    "expert_m",
    "node_routed_slots",
    "node_active_experts",
    "node_max_expert_m",
    "scheduler_team_size",
    "scheduler_active_threads",
    "scheduler_waves",
    "node_makespan_us",
    "node_worker_tail_us",
)

_PROJECTION_TASK_COLUMNS = 96
_GEMV_OUTPUT_COLUMNS = 16

WORKER_TRACE_FIELD_NAMES = (
    "node",
    "local_rank",
    "cpu_id",
    "worker_start_ns",
    "node_barrier_enter_ns",
    "node_barrier_exit_ns",
    "w2_begin_ns",
    "w2_end_ns",
    "node_completion_publish_ns",
    "reduction_begin_ns",
    "reduction_end_ns",
    "worker_done_ns",
    "output_ready_return_ns",
    "linux_tid",
    "worker_start_thread_cpu_ns",
    "node_barrier_enter_thread_cpu_ns",
    "node_barrier_exit_thread_cpu_ns",
    "w2_begin_thread_cpu_ns",
    "w2_end_thread_cpu_ns",
    "worker_done_thread_cpu_ns",
    "worker_start_voluntary_context_switches",
    "worker_start_involuntary_context_switches",
    "worker_done_voluntary_context_switches",
    "worker_done_involuntary_context_switches",
    "dispatch_ns",
    "was_parked_at_dispatch",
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
class _IntegerDistribution:
    histogram: dict[int, int] = field(default_factory=dict)

    def add_many(self, values: Sequence[int]) -> None:
        for value in values:
            integer = int(value)
            if integer < 0:
                raise ValueError("CPU MoE metric distributions must be non-negative")
            self.histogram[integer] = self.histogram.get(integer, 0) + 1

    def reset(self) -> None:
        self.histogram.clear()

    def snapshot(self) -> dict[str, Any]:
        count = sum(self.histogram.values())
        total = sum(value * frequency for value, frequency in self.histogram.items())
        return {
            "count": count,
            "sum": total,
            "min": min(self.histogram) if count else None,
            "mean": total / count if count else None,
            "p25": self._percentile(0.25),
            "p50": self._percentile(0.50),
            "p75": self._percentile(0.75),
            "p95": self._percentile(0.95),
            "max": max(self.histogram) if count else None,
            "histogram": {
                str(value): self.histogram[value]
                for value in sorted(self.histogram)
            },
        }

    def _percentile(self, fraction: float) -> float | None:
        count = sum(self.histogram.values())
        if not count:
            return None
        position = (count - 1) * fraction
        lower_rank = math.floor(position)
        upper_rank = math.ceil(position)
        lower = self._value_at_rank(lower_rank)
        upper = self._value_at_rank(upper_rank)
        weight = position - lower_rank
        return lower * (1 - weight) + upper * weight

    def _value_at_rank(self, rank: int) -> int:
        seen = 0
        for value in sorted(self.histogram):
            seen += self.histogram[value]
            if rank < seen:
                return value
        raise RuntimeError("CPU MoE metric histogram rank is out of range")


@dataclass
class _Bucket:
    calls: int = 0
    tokens: int = 0
    routed_slots: int = 0
    active_experts_sum: int = 0
    timings: dict[str, _Timing] = field(
        default_factory=lambda: {name: _Timing() for name in BACKEND_TIMING_NAMES}
    )
    distributions: dict[str, _IntegerDistribution] = field(
        default_factory=lambda: {
            name: _IntegerDistribution() for name in ROUTING_DISTRIBUTION_NAMES
        }
    )


class CpuMoEBackendMetrics:
    """Aggregate one timing sample per backend forward, never per-token arrays."""

    def __init__(self, enabled: bool, worker_trace_enabled: bool = False) -> None:
        self.enabled = enabled
        self.worker_trace_enabled = worker_trace_enabled
        self.layer_name: str | None = None
        self.layer_index: int | None = None
        self._buckets = {name: _Bucket() for name in BUCKET_NAMES}
        self._worker_traces: list[dict[str, Any]] = []

    def bind_layer(self, layer: torch.nn.Module) -> None:
        if not (self.enabled or self.worker_trace_enabled):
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
        expert_token_counts: Sequence[int] | None = None,
        scheduler_observation: dict[str, Sequence[int]] | None = None,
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
        if expert_token_counts is not None:
            active_counts = [int(value) for value in expert_token_counts if value]
            if len(active_counts) != active_experts:
                raise ValueError("active expert count does not match expert M samples")
            if sum(active_counts) != routed_slots:
                raise ValueError("routed slot count does not match expert M samples")
            bucket.distributions["expert_m"].add_many(active_counts)
        if scheduler_observation is not None:
            unknown = set(scheduler_observation).difference(
                ROUTING_DISTRIBUTION_NAMES
            )
            if unknown:
                raise ValueError(
                    f"Unknown CPU MoE scheduler metrics: {sorted(unknown)}"
                )
            for name, values in scheduler_observation.items():
                bucket.distributions[name].add_many(values)

    def reset(self) -> None:
        for bucket in self._buckets.values():
            bucket.calls = 0
            bucket.tokens = 0
            bucket.routed_slots = 0
            bucket.active_experts_sum = 0
            for timing in bucket.timings.values():
                timing.reset()
            for distribution in bucket.distributions.values():
                distribution.reset()
        self._worker_traces.clear()

    def record_worker_trace(
        self,
        *,
        tokens: int,
        rows: Sequence[Sequence[int]],
        hidden_size: int,
        local_intermediate_size: int,
        top_k: int,
        node_ids: Sequence[int],
    ) -> None:
        """Store one fixed-size Decode worker timeline emitted by C++."""
        if not self.worker_trace_enabled:
            return
        normalized_rows = [[int(value) for value in row] for row in rows]
        expected_columns = len(WORKER_TRACE_FIELD_NAMES)
        if any(len(row) != expected_columns for row in normalized_rows):
            raise ValueError(
                "CPU MoE worker trace row does not match the trace schema"
            )
        self._worker_traces.append(
            {
                "call_index": len(self._worker_traces),
                "tokens": int(tokens),
                "hidden_size": int(hidden_size),
                "local_intermediate_size": int(local_intermediate_size),
                "top_k": int(top_k),
                "node_ids": [int(node) for node in node_ids],
                "rows": normalized_rows,
            }
        )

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
                "distributions": {
                    distribution_name: distribution.snapshot()
                    for distribution_name, distribution in bucket.distributions.items()
                },
            }
        return {
            "layer_name": self.layer_name,
            "layer_index": self.layer_index,
            "buckets": buckets,
            "worker_traces": list(self._worker_traces),
        }


def snapshot_cpu_moe_backend_metrics(model: torch.nn.Module) -> dict[str, Any]:
    collectors = list(_iter_collectors(model))
    layers = [collector.snapshot() for collector in collectors]
    layers.sort(key=_layer_sort_key)
    return {
        "schema_version": 3,
        "enabled": any(collector.enabled for collector in collectors),
        "worker_trace_enabled": any(
            collector.worker_trace_enabled for collector in collectors
        ),
        "timing_names": list(BACKEND_TIMING_NAMES),
        "worker_trace_fields": list(WORKER_TRACE_FIELD_NAMES),
        "layers": layers,
    }


def expert_route_counts(
    topk_ids: torch.Tensor, num_experts: int
) -> list[int]:
    """Return routed slots per logical expert for a CPU routing tensor."""
    if topk_ids.device.type != "cpu" or topk_ids.dtype != torch.int64:
        raise ValueError("expert route metrics require CPU int64 topk_ids")
    return [
        int(value)
        for value in torch.bincount(
            topk_ids.reshape(-1), minlength=num_experts
        ).tolist()
    ]


def describe_owner_numa_schedule(
    expert_counts: Sequence[int],
    threads_per_node: Sequence[int],
    *,
    prefill: bool = False,
    hidden_size: int | None = None,
    intermediate_size: int | None = None,
) -> dict[str, list[int]]:
    """Mirror the current persistent owner-NUMA planning policy for profiling."""
    if not threads_per_node or any(threads <= 0 for threads in threads_per_node):
        raise ValueError("threads_per_node must contain positive values")
    if prefill and (
        hidden_size is None
        or hidden_size <= 0
        or intermediate_size is None
        or intermediate_size <= 0
    ):
        raise ValueError(
            "Prefill scheduling requires positive hidden/intermediate sizes"
        )
    node_count = len(threads_per_node)
    node_experts: list[list[int]] = [[] for _ in range(node_count)]
    for expert, routes in enumerate(expert_counts):
        if routes < 0:
            raise ValueError("expert route counts must be non-negative")
        if routes:
            node_experts[expert % node_count].append(expert)

    observation = {
        "node_routed_slots": [],
        "node_active_experts": [],
        "node_max_expert_m": [],
        "scheduler_team_size": [],
        "scheduler_active_threads": [],
        "scheduler_waves": [],
    }
    for node, experts in enumerate(node_experts):
        routed_slots = sum(expert_counts[expert] for expert in experts)
        active_experts = len(experts)
        observation["node_routed_slots"].append(routed_slots)
        observation["node_active_experts"].append(active_experts)
        observation["node_max_expert_m"].append(
            max((expert_counts[expert] for expert in experts), default=0)
        )
        if not experts:
            observation["scheduler_team_size"].append(0)
            observation["scheduler_active_threads"].append(0)
            observation["scheduler_waves"].append(0)
            continue
        node_threads = int(threads_per_node[node])
        if prefill:
            assert hidden_size is not None
            assert intermediate_size is not None
            w13_shards = _projection_shard_count(
                intermediate_size, node_threads
            )
            w2_shards = _projection_shard_count(hidden_size, node_threads)
            max_tasks = max(
                active_experts * 2 * w13_shards,
                active_experts * w2_shards,
            )
            active_threads = min(max_tasks, node_threads)
            observation["scheduler_team_size"].append(
                max(w13_shards, w2_shards)
            )
            observation["scheduler_active_threads"].append(active_threads)
            observation["scheduler_waves"].append(
                math.ceil(max_tasks / active_threads)
            )
            continue
        max_routes = max(expert_counts[expert] for expert in experts)
        desired_threads = _desired_threads_per_expert(max_routes)
        concurrency_limit = max(1, node_threads // active_experts)
        team_size = min(desired_threads, concurrency_limit)
        experts_per_wave = max(1, node_threads // team_size)
        active_threads = min(active_experts, experts_per_wave) * team_size
        waves = math.ceil(active_experts / experts_per_wave)
        observation["scheduler_team_size"].append(team_size)
        observation["scheduler_active_threads"].append(active_threads)
        observation["scheduler_waves"].append(waves)
    return observation


def describe_numa_tp_decode_schedule(
    expert_counts: Sequence[int],
    threads_per_node: Sequence[int],
    *,
    hidden_size: int,
    local_intermediate_size: int,
    decode_threads_per_numa: int = 4,
) -> dict[str, list[int]]:
    """Describe node-local (routed slot, output tile) Decode scheduling."""
    if not threads_per_node or any(threads <= 0 for threads in threads_per_node):
        raise ValueError("threads_per_node must contain positive values")
    if hidden_size <= 0 or local_intermediate_size <= 0:
        raise ValueError("NUMA-TP projection dimensions must be positive")
    if decode_threads_per_numa < 1 or decode_threads_per_numa > 64:
        raise ValueError("decode_threads_per_numa must be in [1,64]")
    if any(routes < 0 for routes in expert_counts):
        raise ValueError("expert route counts must be non-negative")
    routed_slots = sum(expert_counts)
    active_experts = sum(routes > 0 for routes in expert_counts)
    max_expert_m = max(expert_counts, default=0)
    w13_tasks = routed_slots * math.ceil(
        local_intermediate_size / _GEMV_OUTPUT_COLUMNS
    )
    w2_tasks = routed_slots * math.ceil(hidden_size / _GEMV_OUTPUT_COLUMNS)
    maximum_tasks = max(w13_tasks, w2_tasks)
    active_threads = [
        min(
            int(node_threads),
            decode_threads_per_numa,
            maximum_tasks,
        )
        for node_threads in threads_per_node
    ]
    return {
        "node_routed_slots": [routed_slots for _ in threads_per_node],
        "node_active_experts": [active_experts for _ in threads_per_node],
        "node_max_expert_m": [max_expert_m for _ in threads_per_node],
        "scheduler_team_size": active_threads,
        "scheduler_active_threads": active_threads,
        "scheduler_waves": [
            math.ceil(maximum_tasks / threads) if threads else 0
            for threads in active_threads
        ],
    }


def numa_tp_decode_task_assignments(
    width: int, routed_slots: int, threads: int
) -> list[list[tuple[int, int, int]]]:
    """Mirror the C++ static-stride (slot, output tile) assignment."""
    if width <= 0 or width % 4:
        raise ValueError("NUMA-TP output width must be positive and divisible by 4")
    if routed_slots <= 0:
        raise ValueError("NUMA-TP routed slots must be positive")
    groups = math.ceil(width / _GEMV_OUTPUT_COLUMNS)
    tasks = routed_slots * groups
    if threads <= 0 or threads > tasks:
        raise ValueError("NUMA-TP threads must fit non-empty Decode tasks")
    assignments: list[list[tuple[int, int, int]]] = []
    for rank in range(threads):
        worker_tasks = []
        for task in range(rank, tasks, threads):
            slot, tile = divmod(task, groups)
            begin = tile * _GEMV_OUTPUT_COLUMNS
            worker_tasks.append(
                (slot, begin, min(width, begin + _GEMV_OUTPUT_COLUMNS))
            )
        assignments.append(worker_tasks)
    return assignments


def _projection_shard_count(width: int, node_threads: int) -> int:
    return max(
        1,
        min(node_threads, math.ceil(width / _PROJECTION_TASK_COLUMNS)),
    )


def _desired_threads_per_expert(expert_routes: int) -> int:
    if expert_routes <= 1:
        return 4
    if expert_routes <= 16:
        return 2
    if expert_routes <= 64:
        return 4
    if expert_routes <= 256:
        return 8
    return 16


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
        backend = getattr(method, "backend", None)
        topology = getattr(backend, "topology", None)
        snapshot_executor_stats = getattr(
            backend, "snapshot_executor_stats", None
        )
        executor_stats = (
            snapshot_executor_stats()
            if callable(snapshot_executor_stats)
            else getattr(backend, "executor_stats", None)
        )
        layers.append(
            {
                "layer_name": str(getattr(module, "layer_name", "unknown")),
                "layer_index": getattr(module, "layer_id", None),
                "w13_shape": list(w13_weight.shape),
                "w2_shape": list(w2_weight.shape),
                "weight_dtype": str(w13_weight.dtype),
                "weight_device": w13_weight.device.type,
                "backend": type(backend).__name__,
                "backend_threads": getattr(backend, "threads", None),
                "backend_topology": (
                    topology.as_dict() if topology is not None else None
                ),
                "persistent_executor": bool(
                    getattr(backend, "persistent_executor", False)
                ),
                "executor_stats": executor_stats,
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
        "cpu_moe_worker_affinity": snapshot_process_cpu_moe_worker_affinity(),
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

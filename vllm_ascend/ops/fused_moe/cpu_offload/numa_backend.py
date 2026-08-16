# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""NUMA-sharded packed NEON backend with persistent expert teams."""

from __future__ import annotations

import torch

from vllm_ascend.ops.fused_moe.cpu_offload.backend_metrics import (
    BACKEND_TIMING_NAMES,
    CpuMoEBackendMetrics,
    describe_owner_numa_schedule,
    expert_route_counts,
)
from vllm_ascend.ops.fused_moe.cpu_offload.extension import (
    ensure_cpu_moe_extension_loaded,
)
from vllm_ascend.ops.fused_moe.cpu_offload.numa_topology import (
    CpuMoENumaTopology,
    discover_numa_topology,
)


class PackedNumaCpuMoEBackend:
    """Share a persistent NUMA executor across CPU-resident MoE layers."""

    def __init__(
        self,
        threads: int,
        cpu_set: str,
        detailed_metrics: CpuMoEBackendMetrics | None = None,
    ) -> None:
        ensure_cpu_moe_extension_loaded()
        missing_ops = [
            name
            for name in (
                "cpu_moe_pack_weight_numa",
                "cpu_moe_init_persistent_numa_executor",
                "cpu_moe_packed_forward_numa_phased",
            )
            if not hasattr(torch.ops._C_ascend, name)
        ]
        if missing_ops:
            raise RuntimeError(
                "packed_numa requires rebuilding the optional CPU MoE "
                f"extension; missing operators: {missing_ops}"
            )
        self.topology: CpuMoENumaTopology = discover_numa_topology(cpu_set, threads)
        self.threads = self.topology.threads
        self.cpu_set = cpu_set
        self.detailed_metrics = detailed_metrics or CpuMoEBackendMetrics(False)
        self.persistent_executor = True
        self.executor_stats: tuple[int, int, int, int] | None = None

    def snapshot_executor_stats(self) -> tuple[int, int, int, int]:
        """Return workers, nodes, one-time binds, and completed submissions."""
        values = torch.ops._C_ascend.cpu_moe_init_persistent_numa_executor(
            torch.empty(0),
            list(self.topology.cpu_ids),
            list(self.topology.node_offsets),
        ).tolist()
        if len(values) != 4:
            raise RuntimeError("Persistent NUMA executor returned invalid stats")
        self.executor_stats = tuple(int(value) for value in values)
        return self.executor_stats

    def prepare_weights(
        self, w13_weight: torch.Tensor, w2_weight: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        for name, weight in (("w13_weight", w13_weight), ("w2_weight", w2_weight)):
            if weight.device.type != "cpu" or weight.dtype != torch.float32:
                raise ValueError(
                    f"packed_numa requires CPU FP32 {name}, got "
                    f"device={weight.device.type}, dtype={weight.dtype}"
                )
            if not weight.is_contiguous():
                raise ValueError(f"packed_numa requires contiguous {name}")
        cpu_ids = list(self.topology.cpu_ids)
        node_offsets = list(self.topology.node_offsets)
        executor_stats = (
            torch.ops._C_ascend.cpu_moe_init_persistent_numa_executor(
                w13_weight, cpu_ids, node_offsets
            ).tolist()
        )
        self.executor_stats = tuple(int(value) for value in executor_stats)
        if len(self.executor_stats) != 4:
            raise RuntimeError("Persistent NUMA executor returned invalid stats")
        return (
            torch.ops._C_ascend.cpu_moe_pack_weight_numa(
                w13_weight, cpu_ids, node_offsets
            ),
            torch.ops._C_ascend.cpu_moe_pack_weight_numa(
                w2_weight, cpu_ids, node_offsets
            ),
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
        result = torch.ops._C_ascend.cpu_moe_packed_forward_numa_phased(
            hidden_states.contiguous(),
            topk_ids.contiguous(),
            topk_weights.to(dtype=torch.float32).contiguous(),
            w13_weight,
            w2_weight,
            list(self.topology.cpu_ids),
            list(self.topology.node_offsets),
            collect_metrics,
        )
        if len(result) == 2:
            output, timings_ns = result
            node_metrics = None
        elif len(result) == 3:
            output, timings_ns, node_metrics = result
        else:
            raise RuntimeError("NUMA CPU MoE extension returned invalid outputs")
        if collect_metrics:
            route_counts = expert_route_counts(topk_ids, int(w13_weight.shape[0]))
            scheduler_observation = describe_owner_numa_schedule(
                route_counts,
                self.topology.threads_per_node,
                prefill=int(hidden_states.shape[0]) > 1,
                hidden_size=int(hidden_states.shape[1]),
                intermediate_size=int(w2_weight.shape[2]),
            )
            if node_metrics is not None and node_metrics.numel():
                self._merge_cpp_node_metrics(
                    scheduler_observation, node_metrics.tolist()
                )
            timing_values = timings_ns.tolist()
            if len(timing_values) != len(BACKEND_TIMING_NAMES):
                raise RuntimeError(
                    "NUMA CPU MoE timing schema does not match the Python collector"
                )
            self.detailed_metrics.record(
                tokens=int(hidden_states.shape[0]),
                routed_slots=int(topk_ids.numel()),
                active_experts=sum(value > 0 for value in route_counts),
                expert_token_counts=route_counts,
                scheduler_observation=scheduler_observation,
                timings_ms={
                    name: value / 1_000_000
                    for name, value in zip(
                        BACKEND_TIMING_NAMES, timing_values, strict=True
                    )
                },
            )
        return output

    @staticmethod
    def _merge_cpp_node_metrics(
        observation: dict[str, list[int]], rows: list[list[int]]
    ) -> None:
        columns = (
            "node_routed_slots",
            "node_active_experts",
            "node_max_expert_m",
            "scheduler_team_size",
            "scheduler_active_threads",
            "scheduler_waves",
            "node_makespan_us",
            "node_worker_tail_us",
        )
        if any(len(row) != len(columns) for row in rows):
            raise RuntimeError("NUMA scheduler metric schema is invalid")
        cpp_values = {
            name: [int(row[index]) for row in rows]
            for index, name in enumerate(columns)
        }
        for name in columns[:6]:
            if observation.get(name) != cpp_values[name]:
                raise RuntimeError(
                    f"NUMA scheduler observation differs for {name}"
                )
        observation.update(cpp_values)

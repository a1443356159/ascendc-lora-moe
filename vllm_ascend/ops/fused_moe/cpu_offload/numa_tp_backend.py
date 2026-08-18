# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Decode-first NUMA tensor-parallel packed CPU MoE backend."""

from __future__ import annotations

import time

import torch
from vllm.logger import logger

from vllm_ascend.ops.fused_moe.cpu_offload.backend_metrics import (
    BACKEND_TIMING_NAMES,
    CpuMoEBackendMetrics,
    describe_numa_tp_decode_schedule,
    expert_route_counts,
)
from vllm_ascend.ops.fused_moe.cpu_offload.config import (
    DEFAULT_DECODE_SPIN_US,
    MAX_DECODE_SPIN_US,
)
from vllm_ascend.ops.fused_moe.cpu_offload.compile_boundary import (
    run_numa_tp_boundary,
)
from vllm_ascend.ops.fused_moe.cpu_offload.numa_backend import (
    PackedNumaCpuMoEBackend,
)
from vllm_ascend.ops.fused_moe.cpu_offload.numa_page_audit import (
    OWNER_SAMPLES_PER_EXPERT,
    TP_SAMPLES_PER_NODE,
    audit_tensor_numa_placement,
)
from vllm_ascend.ops.fused_moe.cpu_offload.packed_weights import (
    evict_packed_expert_layer_file_cache,
    load_packed_expert_layer,
)


class PackedNumaTpCpuMoEBackend(PackedNumaCpuMoEBackend):
    """Use intermediate-sharded NUMA TP for decode and owner-EP for Prefill."""

    def __init__(
        self,
        threads: int,
        cpu_set: str,
        decode_threads_per_numa: int = 4,
        decode_spin_us: int = DEFAULT_DECODE_SPIN_US,
        detailed_metrics: CpuMoEBackendMetrics | None = None,
    ) -> None:
        super().__init__(
            threads=threads,
            cpu_set=cpu_set,
            detailed_metrics=detailed_metrics,
        )
        missing_ops = [
            name
            for name in (
                "cpu_moe_pack_weights_numa_tp",
                "cpu_moe_strict_rehome_prepacked_weights_numa",
                "cpu_moe_packed_forward_numa_tp_decode_last_arriver_sched_trace",
            )
            if not hasattr(torch.ops._C_ascend, name)
        ]
        if missing_ops:
            raise RuntimeError(
                "packed_numa_tp requires rebuilding the optional CPU MoE "
                f"extension; missing operators: {missing_ops}"
            )
        if decode_threads_per_numa < 1 or decode_threads_per_numa > 64:
            raise ValueError(
                "decode_threads_per_numa must be in [1,64], got "
                f"{decode_threads_per_numa}"
            )
        self.decode_threads_per_numa = decode_threads_per_numa
        if decode_spin_us < 0 or decode_spin_us > MAX_DECODE_SPIN_US:
            raise ValueError(
                "decode_spin_us must be in "
                f"[0,{MAX_DECODE_SPIN_US}], got {decode_spin_us}"
            )
        self.decode_spin_us = decode_spin_us
        self._owner_w13: torch.Tensor | None = None
        self._owner_w2: torch.Tensor | None = None
        self._tp_w13: torch.Tensor | None = None
        self._tp_w2: torch.Tensor | None = None
        self._compile_output_buffers: dict[
            tuple[torch.device, torch.dtype, tuple[int, ...], tuple[int, ...]],
            torch.Tensor,
        ] = {}

    def _get_compile_output_buffer(
        self, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        """Return a stable-address output for downstream ACLGraph replay."""
        key = (
            hidden_states.device,
            hidden_states.dtype,
            tuple(hidden_states.shape),
            tuple(hidden_states.stride()),
        )
        output = self._compile_output_buffers.get(key)
        if output is None:
            output = torch.empty_like(hidden_states)
            self._compile_output_buffers[key] = output
        return output

    def copy_to_compile_output(
        self,
        hidden_states: torch.Tensor,
        output_cpu: torch.Tensor,
    ) -> torch.Tensor:
        """Copy a profiled CPU result into the stable ACLGraph output."""
        output = self._get_compile_output_buffer(hidden_states)
        output.copy_(output_cpu)
        return output

    def prepare_weights(
        self, w13_weight: torch.Tensor, w2_weight: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cpu_ids = list(self.topology.cpu_ids)
        node_offsets = list(self.topology.node_offsets)
        self._tp_w13, self._tp_w2 = (
            torch.ops._C_ascend.cpu_moe_pack_weights_numa_tp(
                w13_weight, w2_weight, cpu_ids, node_offsets
            )
        )
        # Keep the proven owner-EP representation for Prefill while the new
        # NUMA-TP path is measured independently on decode. This intentionally
        # doubles packed CPU expert storage in the experimental backend.
        self._owner_w13, self._owner_w2 = super().prepare_weights(
            w13_weight, w2_weight
        )
        return self._owner_w13, self._owner_w2

    def load_prepacked_weights(
        self,
        sidecar_path: str,
        layer_index: int,
        *,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        source_model_path: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Load packed sources and establish process-local NUMA placement."""
        preload_cache_evicted = evict_packed_expert_layer_file_cache(
            sidecar_path, layer_index
        )
        mapped_weights = load_packed_expert_layer(
            sidecar_path,
            layer_index,
            expected_num_experts=num_experts,
            expected_hidden_size=hidden_size,
            expected_intermediate_size=intermediate_size,
            expected_numa_node_count=self.topology.node_count,
            source_model_path=source_model_path,
        )
        cpu_ids = list(self.topology.cpu_ids)
        node_offsets = list(self.topology.node_offsets)
        numa_node_ids = list(self.topology.node_ids)
        relocation_started = time.perf_counter()
        owner_w13, owner_w2, self._tp_w13, self._tp_w2 = (
            torch.ops._C_ascend.cpu_moe_strict_rehome_prepacked_weights_numa(
                *mapped_weights, cpu_ids, node_offsets, numa_node_ids
            )
        )
        del mapped_weights
        postcopy_cache_evicted = evict_packed_expert_layer_file_cache(
            sidecar_path, layer_index
        )
        self._owner_w13 = owner_w13
        self._owner_w2 = owner_w2
        relocation_seconds = time.perf_counter() - relocation_started
        relocated_bytes = sum(
            tensor.numel() * tensor.element_size()
            for tensor in (owner_w13, owner_w2, self._tp_w13, self._tp_w2)
        )
        logger.info(
            "CPU MoE layer %d strictly restored and verified %.2f GiB of "
            "prepacked weights on %d NUMA nodes in %.3f seconds "
            "(%.2f GiB/s, source_cache_evicted_before=%s, "
            "source_cache_evicted_after=%s)",
            layer_index,
            relocated_bytes / 2**30,
            self.topology.node_count,
            relocation_seconds,
            relocated_bytes / max(relocation_seconds, 1e-9) / 2**30,
            preload_cache_evicted,
            postcopy_cache_evicted,
        )
        executor_stats = (
            torch.ops._C_ascend.cpu_moe_init_persistent_numa_executor(
                owner_w13, cpu_ids, node_offsets
            ).tolist()
        )
        self.executor_stats = tuple(int(value) for value in executor_stats)
        if len(self.executor_stats) != 4:
            raise RuntimeError("Persistent NUMA executor returned invalid stats")
        return owner_w13, owner_w2

    def snapshot_numa_page_placement(self) -> dict[str, object]:
        """Query sampled physical pages without moving runtime weights."""
        weights = {
            "owner_w13": self._owner_w13,
            "owner_w2": self._owner_w2,
            "numa_tp_w13": self._tp_w13,
            "numa_tp_w2": self._tp_w2,
        }
        if any(tensor is None for tensor in weights.values()):
            raise RuntimeError("NUMA page audit requires prepared packed weights")
        node_ids = list(self.topology.node_ids)
        assert self._owner_w13 is not None
        assert self._owner_w2 is not None
        assert self._tp_w13 is not None
        assert self._tp_w2 is not None
        owner_nodes = [
            node_ids[expert % len(node_ids)]
            for expert in range(int(self._owner_w13.shape[0]))
        ]
        return {
            "topology": self.topology.as_dict(),
            "layouts": {
                "owner_w13": audit_tensor_numa_placement(
                    self._owner_w13,
                    owner_nodes,
                    samples_per_region=OWNER_SAMPLES_PER_EXPERT,
                ),
                "owner_w2": audit_tensor_numa_placement(
                    self._owner_w2,
                    owner_nodes,
                    samples_per_region=OWNER_SAMPLES_PER_EXPERT,
                ),
                "numa_tp_w13": audit_tensor_numa_placement(
                    self._tp_w13,
                    node_ids,
                    samples_per_region=TP_SAMPLES_PER_NODE,
                ),
                "numa_tp_w2": audit_tensor_numa_placement(
                    self._tp_w2,
                    node_ids,
                    samples_per_region=TP_SAMPLES_PER_NODE,
                ),
            },
        }

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
    ) -> torch.Tensor:
        if int(hidden_states.shape[0]) != 1:
            return super().forward(
                hidden_states,
                topk_ids,
                topk_weights,
                w13_weight,
                w2_weight,
            )
        if self._tp_w13 is None or self._tp_w2 is None:
            raise RuntimeError("NUMA-TP weights were not prepared")
        collect_metrics = self.detailed_metrics.enabled
        output, timings_ns, worker_trace = (
            torch.ops._C_ascend.cpu_moe_packed_forward_numa_tp_decode_last_arriver_sched_trace(
                hidden_states.contiguous(),
                topk_ids.contiguous(),
                topk_weights.to(dtype=torch.float32).contiguous(),
                self._tp_w13,
                self._tp_w2,
                list(self.topology.cpu_ids),
                list(self.topology.node_offsets),
                self.decode_threads_per_numa,
                self.decode_spin_us,
                collect_metrics,
                self.detailed_metrics.worker_trace_enabled,
            )
        )
        if collect_metrics:
            timing_values = timings_ns.tolist()
            if len(timing_values) != len(BACKEND_TIMING_NAMES):
                raise RuntimeError(
                    "NUMA-TP timing schema does not match the Python collector"
                )
            route_counts = expert_route_counts(
                topk_ids, int(self._tp_w13.shape[1])
            )
            self.detailed_metrics.record(
                tokens=1,
                routed_slots=int(topk_ids.numel()),
                active_experts=sum(value > 0 for value in route_counts),
                expert_token_counts=route_counts,
                scheduler_observation=describe_numa_tp_decode_schedule(
                    route_counts,
                    self.topology.threads_per_node,
                    hidden_size=int(hidden_states.shape[1]),
                    local_intermediate_size=int(self._tp_w2.shape[3]),
                    decode_threads_per_numa=self.decode_threads_per_numa,
                ),
                timings_ms={
                    name: value / 1_000_000
                    for name, value in zip(
                        BACKEND_TIMING_NAMES, timing_values, strict=True
                    )
                },
            )
        if self.detailed_metrics.worker_trace_enabled:
            self.detailed_metrics.record_worker_trace(
                tokens=1,
                rows=worker_trace.tolist(),
                hidden_size=int(hidden_states.shape[1]),
                local_intermediate_size=int(self._tp_w2.shape[3]),
                top_k=int(topk_ids.shape[1]),
                node_ids=self.topology.node_ids,
            )
        return output

    def forward_from_device(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Run an observer-free CPU MoE call outside compiled NPU subgraphs."""
        if self.detailed_metrics.enabled or self.detailed_metrics.worker_trace_enabled:
            raise RuntimeError(
                "Compiled CPU MoE boundary cannot collect backend metrics"
            )
        cpu_ids = list(self.topology.cpu_ids)
        node_offsets = list(self.topology.node_offsets)
        if self._tp_w13 is None or self._tp_w2 is None:
            raise RuntimeError("NUMA-TP weights were not prepared")
        output = self._get_compile_output_buffer(hidden_states)
        return run_numa_tp_boundary(
            hidden_states,
            topk_ids,
            topk_weights,
            w13_weight,
            w2_weight,
            self._tp_w13,
            self._tp_w2,
            cpu_ids,
            node_offsets,
            self.decode_threads_per_numa,
            self.decode_spin_us,
            output,
        )

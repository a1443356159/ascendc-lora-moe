#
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
#

"""Ascend MoE method that executes all routed experts on CPU."""

import time
from collections.abc import Callable

import torch
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.layer import UnquantizedFusedMoEMethod

from vllm_ascend.ops.fused_moe.cpu_offload.backend_metrics import (
    CpuMoEBackendMetrics,
)
from vllm_ascend.ops.fused_moe.cpu_offload.config import CpuMoEOffloadConfig
from vllm_ascend.ops.fused_moe.cpu_offload.factory import create_cpu_moe_backend
from vllm_ascend.ops.fused_moe.cpu_offload.fp32_weights import (
    load_fp32_expert_layer,
)
from vllm_ascend.ops.fused_moe.cpu_offload.placement import ExpertPlacement
from vllm_ascend.ops.fused_moe.cpu_offload.phase_metrics import CpuMoEPhaseMetrics
from vllm_ascend.ops.fused_moe.cpu_offload.weight_utils import (
    register_cpu_expert_parameters,
    restore_cpu_expert_parameters,
    validate_cpu_expert_parameters,
)
from vllm_ascend.ops.fused_moe.experts_selector import select_experts
from vllm_ascend.ops.fused_moe.moe_comm_method import FusedExpertsResult
from vllm_ascend.ops.fused_moe.routing_stats import (
    MoERoutingStatsConfig,
    RoutedExpertStats,
)

MVP_ARCHITECTURE = "Qwen3VLMoeForConditionalGeneration"
MVP_HIDDEN_SIZE = 2048
MVP_INTERMEDIATE_SIZE = 768
MVP_NUM_EXPERTS = 128
MVP_TOP_K = 8


def validate_cpu_moe_offload_layer(
    layer: torch.nn.Module,
    config: CpuMoEOffloadConfig,
    *,
    num_experts: int,
    intermediate_size: int,
    shared_experts: torch.nn.Module | None,
    num_shared_experts: int | None,
    tid2eid: torch.Tensor | None,
    multistream_overlap_gate: bool,
) -> None:
    """Fail closed for configurations outside the correctness-first MVP."""
    if not config.enabled:
        return

    model_config = layer.vllm_config.model_config
    parallel_config = layer.vllm_config.parallel_config
    moe_parallel_config = layer.moe_config.moe_parallel_config
    if model_config is None:
        raise ValueError("CPU MoE offload MVP requires a model configuration")
    architectures = getattr(model_config.hf_config, "architectures", []) or []

    if MVP_ARCHITECTURE not in architectures:
        raise ValueError(
            f"CPU MoE offload MVP supports only {MVP_ARCHITECTURE}, got architectures={architectures}"
        )
    if layer.quant_config is not None:
        raise ValueError("CPU MoE offload MVP supports only unquantized expert weights")
    if layer.params_dtype != torch.bfloat16:
        raise ValueError(f"CPU MoE offload MVP requires BF16 expert weights, got {layer.params_dtype}")
    if model_config.dtype != torch.bfloat16:
        raise ValueError(f"CPU MoE offload MVP requires BF16 model activations, got {model_config.dtype}")
    if not model_config.enforce_eager and not config.compile_experiment:
        raise ValueError(
            "CPU MoE offload requires eager execution unless the compile "
            "experiment is explicitly enabled"
        )
    if getattr(model_config, "enable_return_routed_experts", False):
        raise ValueError("CPU MoE offload MVP does not support returning routed expert IDs")

    parallel_sizes = {
        "TP": layer.moe_config.tp_size,
        "EP": layer.moe_config.ep_size,
        "DP": layer.moe_config.dp_size,
        "PP": parallel_config.pipeline_parallel_size,
        "PCP": layer.moe_config.pcp_size,
        "SP": layer.moe_config.sp_size,
    }
    unsupported_parallelism = {name: size for name, size in parallel_sizes.items() if size != 1}
    if unsupported_parallelism:
        raise ValueError(f"CPU MoE offload MVP requires all parallel sizes to be 1, got {unsupported_parallelism}")
    if moe_parallel_config.enable_eplb:
        raise ValueError("CPU MoE offload MVP does not support EPLB or redundant experts")
    if tid2eid is not None:
        raise ValueError("CPU MoE offload MVP does not support logical-to-physical expert remapping")
    if multistream_overlap_gate:
        raise ValueError("CPU MoE offload MVP requires multistream_overlap_gate=False to avoid duplicate routing")

    if shared_experts is not None or num_shared_experts not in (None, 0):
        raise ValueError("CPU MoE offload MVP does not support shared experts")
    if layer.moe_config.has_bias:
        raise ValueError("CPU MoE offload MVP does not support expert bias")
    if layer.activation != MoEActivation.SILU or not layer.moe_config.is_act_and_mul:
        raise ValueError("CPU MoE offload MVP supports only SiLU/SwiGLU activation")
    if layer.apply_router_weight_on_input:
        raise ValueError("CPU MoE offload MVP requires routing weights to be applied to expert outputs")
    if layer.custom_routing_function is not None:
        raise ValueError("CPU MoE offload MVP does not support a custom routing function")
    if layer.e_score_correction_bias is not None:
        raise ValueError("CPU MoE offload MVP does not support expert score correction bias")
    if layer.swiglu_limit not in (None, 0, 0.0):
        raise ValueError("CPU MoE offload MVP does not support a SwiGLU clamp limit")

    expected_dimensions = {
        "num_experts": (num_experts, MVP_NUM_EXPERTS),
        "top_k": (layer.top_k, MVP_TOP_K),
        "hidden_size": (layer.hidden_size, MVP_HIDDEN_SIZE),
        "intermediate_size": (intermediate_size, MVP_INTERMEDIATE_SIZE),
    }
    mismatched_dimensions = {
        name: actual
        for name, (actual, expected) in expected_dimensions.items()
        if actual != expected
    }
    if mismatched_dimensions:
        raise ValueError(
            "CPU MoE offload MVP received unsupported model dimensions: "
            f"{mismatched_dimensions}"
        )
    if layer.vllm_config.speculative_config is not None:
        raise ValueError("CPU MoE offload MVP does not support speculative decoding")
    if layer.vllm_config.lora_config is not None:
        raise ValueError("CPU MoE offload MVP does not support LoRA")


class AscendCpuOffloadFusedMoEMethod(UnquantizedFusedMoEMethod):
    """Select experts once on NPU and synchronously execute them on CPU."""

    def __init__(
        self,
        moe: FusedMoEConfig,
        config: CpuMoEOffloadConfig,
        tid2eid: torch.Tensor | None = None,
    ) -> None:
        super().__init__(moe=moe)
        self.config = config
        self.tid2eid = tid2eid
        self.backend_metrics = CpuMoEBackendMetrics(
            config.profile_detailed, worker_trace_enabled=config.worker_trace
        )
        self.backend = create_cpu_moe_backend(
            config.backend,
            detailed_metrics=self.backend_metrics,
            threads=config.threads,
            decode_threads_per_numa=config.decode_threads_per_numa,
            decode_spin_us=config.decode_spin_us,
            cpu_set=config.cpu_set,
        )
        self.placement: ExpertPlacement | None = None
        self.routing_stats = RoutedExpertStats(
            MoERoutingStatsConfig.from_env(), cpu_offload=True
        )
        self.phase_metrics = CpuMoEPhaseMetrics(config.collect_phase_metrics)

    @property
    def is_monolithic(self) -> bool:
        return False

    @property
    def supports_eplb(self) -> bool:
        return False

    def maybe_make_prepare_finalize(self, routing_tables=None):
        return None

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        if params_dtype != torch.bfloat16:
            raise ValueError(f"CPU MoE offload MVP requires BF16 expert weights, got {params_dtype}")
        if self.moe.has_bias:
            raise ValueError("CPU MoE offload MVP does not support expert bias")
        if not self.moe.is_act_and_mul:
            raise ValueError("CPU MoE offload MVP requires fused Gate/Up SwiGLU weights")

        self.placement = ExpertPlacement.from_resident_count(
            num_experts=num_experts,
            resident_npu_experts=self.config.resident_npu_experts,
        )
        register_cpu_expert_parameters(
            layer=layer,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size_per_partition,
            params_dtype=params_dtype,
            **extra_weight_attrs,
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self.placement is None:
            raise RuntimeError("CPU MoE expert placement was not initialized")
        restore_cpu_expert_parameters(layer)
        weight_dtype = torch.bfloat16
        source_model_path: str | None = None
        if (
            self.config.fp32_weights_path is not None
            or self.config.packed_weights_path is not None
        ):
            model_config = layer.vllm_config.model_config
            source_model_path = getattr(model_config, "model", None)
            if not isinstance(source_model_path, str) or not source_model_path:
                raise ValueError(
                    "Persistent CPU expert weights require a local source "
                    "model path in model_config.model"
                )
        if self.config.packed_weights_path is not None:
            assert source_model_path is not None
            load_prepacked_weights = getattr(
                self.backend, "load_prepacked_weights", None
            )
            if load_prepacked_weights is None:
                raise RuntimeError(
                    "Configured CPU MoE backend cannot load offline packed weights"
                )
            layer.w13_weight.data, layer.w2_weight.data = load_prepacked_weights(
                self.config.packed_weights_path,
                int(layer.layer_id),
                num_experts=self.placement.num_experts,
                hidden_size=self.moe.hidden_dim,
                intermediate_size=self.moe.intermediate_size_per_partition,
                source_model_path=source_model_path,
            )
            weight_dtype = torch.float32
        else:
            if self.config.fp32_weights_path is not None:
                assert source_model_path is not None
                w13_weight, w2_weight = load_fp32_expert_layer(
                    self.config.fp32_weights_path,
                    int(layer.layer_id),
                    expected_num_experts=self.placement.num_experts,
                    expected_hidden_size=self.moe.hidden_dim,
                    expected_intermediate_size=(
                        self.moe.intermediate_size_per_partition
                    ),
                    source_model_path=source_model_path,
                )
                layer.w13_weight.data = w13_weight
                layer.w2_weight.data = w2_weight
                weight_dtype = torch.float32
            validate_cpu_expert_parameters(
                layer=layer,
                num_experts=self.placement.num_experts,
                hidden_size=self.moe.hidden_dim,
                intermediate_size=self.moe.intermediate_size_per_partition,
                expected_dtype=weight_dtype,
            )
            layer.w13_weight.data, layer.w2_weight.data = (
                self.backend.prepare_weights(
                    layer.w13_weight.data, layer.w2_weight.data
                )
            )
        logger.info_once(
            "CPU MoE offload enabled: backend=%s, resident_npu_experts=%d, "
            "num_experts=%d, top_k=%d, weight_device=cpu, weight_dtype=%s, "
            "fp32_sidecar=%s, packed_sidecar=%s, cpu_threads=%d, cpu_set=%s",
            self.config.backend,
            len(self.placement.npu_experts),
            self.placement.num_experts,
            self.moe.experts_per_token,
            weight_dtype,
            self.config.fp32_weights_path or "disabled",
            self.config.packed_weights_path or "disabled",
            getattr(self.backend, "threads", self.config.threads),
            self.config.cpu_set or "process-affinity",
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        use_grouped_topk: bool,
        top_k: int,
        router_logits: torch.Tensor,
        renormalize: bool,
        topk_group: int | None = None,
        num_expert_group: int | None = None,
        custom_routing_function: Callable | None = None,
        scoring_func: str = "softmax",
        routed_scaling_factor: float = 1.0,
        e_score_correction_bias: torch.Tensor | None = None,
        num_experts: int = -1,
        expert_map: torch.Tensor | None = None,
        apply_router_weight_on_input: bool = False,
        activation: MoEActivation | str = MoEActivation.SILU,
        enable_force_load_balance: bool = False,
        log2phy: torch.Tensor | None = None,
        global_redundant_expert_num: int = 0,
        pertoken_scale: torch.Tensor | None = None,
        mc2_mask: torch.Tensor | None = None,
    ) -> FusedExpertsResult:
        if self.placement is None:
            raise RuntimeError("CPU MoE expert placement was not initialized")
        if num_experts != self.placement.num_experts:
            raise ValueError(
                f"CPU MoE routing expected {self.placement.num_experts} experts, got {num_experts}"
            )
        self._validate_runtime_arguments(
            layer=layer,
            expert_map=expert_map,
            apply_router_weight_on_input=apply_router_weight_on_input,
            activation=activation,
            log2phy=log2phy,
            global_redundant_expert_num=global_redundant_expert_num,
            pertoken_scale=pertoken_scale,
            mc2_mask=mc2_mask,
        )

        forward_context = get_forward_context()
        input_ids = getattr(forward_context, "input_ids", None)
        topk_weights, topk_ids = select_experts(
            hidden_states=x,
            router_logits=router_logits,
            top_k=top_k,
            use_grouped_topk=use_grouped_topk,
            renormalize=renormalize,
            topk_group=topk_group,
            num_expert_group=num_expert_group,
            custom_routing_function=custom_routing_function,
            scoring_func=scoring_func,
            routed_scaling_factor=routed_scaling_factor,
            e_score_correction_bias=e_score_correction_bias,
            num_experts=num_experts,
            tid2eid=self.tid2eid,
            input_ids=input_ids,
        )
        if enable_force_load_balance:
            random_scores = torch.rand(topk_ids.shape[0], num_experts, device=topk_ids.device)
            topk_ids = torch.argsort(random_scores, dim=1)[:, : topk_ids.shape[1]].to(topk_ids.dtype)

        if self.config.compile_experiment and self.config.profile_detailed:
            routed_out = self._apply_profiled_compile_boundary(
                layer=layer,
                hidden_states=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
            )
            return FusedExpertsResult(routed_out=routed_out)

        if self.config.compile_experiment:
            forward_from_device = getattr(self.backend, "forward_from_device", None)
            if forward_from_device is None:
                raise RuntimeError(
                    "Configured CPU MoE backend does not provide a compiled "
                    "heterogeneous boundary"
                )
            routed_out = forward_from_device(
                hidden_states=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                w13_weight=layer.w13_weight,
                w2_weight=layer.w2_weight,
            )
            return FusedExpertsResult(routed_out=routed_out)

        phase_metrics = getattr(self, "phase_metrics", None)
        collect_phase_metrics = phase_metrics is not None and phase_metrics.enabled
        measure_phases = self.config.log_timings or collect_phase_metrics
        if self.config.log_timings:
            torch.npu.synchronize()
        if measure_phases:
            total_start = time.perf_counter()
            d2h_start = total_start
        hidden_states_cpu = x.to(device="cpu")
        topk_ids_cpu = topk_ids.to(device="cpu", dtype=torch.int64)
        topk_weights_cpu = topk_weights.to(device="cpu", dtype=torch.float32)
        if measure_phases:
            d2h_ms = (time.perf_counter() - d2h_start) * 1000
        routing_stats = getattr(self, "routing_stats", None)
        if routing_stats is not None and routing_stats.enabled:
            stats_device = routing_stats.resolved_device_type()
            routing_stats.record(
                layer=layer,
                topk_ids=topk_ids_cpu if stats_device == "cpu" else topk_ids,
                topk_weights=(
                    topk_weights_cpu if stats_device == "cpu" else topk_weights
                ),
                in_profile_run=bool(
                    getattr(forward_context, "in_profile_run", False)
                ),
            )
        if measure_phases:
            cpu_start = time.perf_counter()
        backend_metrics = getattr(self, "backend_metrics", None)
        if backend_metrics is not None and backend_metrics.enabled:
            backend_metrics.bind_layer(layer)
        output_cpu = self.backend.forward(
            hidden_states=hidden_states_cpu,
            topk_ids=topk_ids_cpu,
            topk_weights=topk_weights_cpu,
            w13_weight=layer.w13_weight,
            w2_weight=layer.w2_weight,
        )
        if measure_phases:
            cpu_ms = (time.perf_counter() - cpu_start) * 1000
            h2d_start = time.perf_counter()
        routed_out = output_cpu.to(device=x.device, dtype=x.dtype)
        if self.config.log_timings:
            torch.npu.synchronize()
        if measure_phases:
            h2d_ms = (time.perf_counter() - h2d_start) * 1000
            total_ms = (time.perf_counter() - total_start) * 1000
            active_experts = int(torch.unique(topk_ids_cpu).numel())
        if collect_phase_metrics:
            phase_metrics.record(
                layer=layer,
                tokens=int(x.shape[0]),
                active_experts=active_experts,
                d2h_ms=d2h_ms,
                cpu_ms=cpu_ms,
                h2d_ms=h2d_ms,
                total_ms=total_ms,
            )
        if self.config.log_timings:
            logger.info(
                "CPU MoE timing: layer=%s, tokens=%d, active_experts=%d, "
                "d2h_ms=%.3f, cpu_ms=%.3f, h2d_ms=%.3f, total_ms=%.3f",
                getattr(layer, "layer_name", "unknown"),
                x.shape[0],
                active_experts,
                d2h_ms,
                cpu_ms,
                h2d_ms,
                total_ms,
            )
        return FusedExpertsResult(routed_out=routed_out)

    def _apply_profiled_compile_boundary(
        self,
        *,
        layer: torch.nn.Module,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Profile graph-external CPU MoE while preserving ACLGraph addresses."""
        phase_metrics = self.phase_metrics
        if not phase_metrics.enabled or not self.backend_metrics.enabled:
            raise RuntimeError(
                "Compiled CPU MoE detailed profiling requires phase and "
                "backend metrics"
            )
        copy_to_compile_output = getattr(
            self.backend, "copy_to_compile_output", None
        )
        if copy_to_compile_output is None:
            raise RuntimeError(
                "Configured CPU MoE backend does not provide a stable "
                "compiled output buffer"
            )

        total_start = time.perf_counter()
        d2h_start = total_start
        hidden_states_cpu = hidden_states.to(device="cpu")
        topk_ids_cpu = topk_ids.to(device="cpu", dtype=torch.int64)
        topk_weights_cpu = topk_weights.to(device="cpu", dtype=torch.float32)
        d2h_ms = (time.perf_counter() - d2h_start) * 1000

        cpu_start = time.perf_counter()
        self.backend_metrics.bind_layer(layer)
        output_cpu = self.backend.forward(
            hidden_states=hidden_states_cpu,
            topk_ids=topk_ids_cpu,
            topk_weights=topk_weights_cpu,
            w13_weight=layer.w13_weight,
            w2_weight=layer.w2_weight,
        )
        cpu_ms = (time.perf_counter() - cpu_start) * 1000

        h2d_start = time.perf_counter()
        routed_out = copy_to_compile_output(hidden_states, output_cpu)
        h2d_ms = (time.perf_counter() - h2d_start) * 1000
        total_ms = (time.perf_counter() - total_start) * 1000
        active_experts = int(torch.unique(topk_ids_cpu).numel())
        phase_metrics.record(
            layer=layer,
            tokens=int(hidden_states.shape[0]),
            active_experts=active_experts,
            d2h_ms=d2h_ms,
            cpu_ms=cpu_ms,
            h2d_ms=h2d_ms,
            total_ms=total_ms,
        )
        return routed_out

    @staticmethod
    def _validate_runtime_arguments(
        *,
        layer: torch.nn.Module,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        activation: MoEActivation | str,
        log2phy: torch.Tensor | None,
        global_redundant_expert_num: int,
        pertoken_scale: torch.Tensor | None,
        mc2_mask: torch.Tensor | None,
    ) -> None:
        if expert_map is not None or log2phy is not None or global_redundant_expert_num != 0:
            raise ValueError("CPU MoE offload MVP does not support EP, EPLB, or expert remapping")
        if apply_router_weight_on_input:
            raise ValueError("CPU MoE offload MVP applies routing weights only to expert outputs")
        if activation not in (MoEActivation.SILU, "silu"):
            raise ValueError(f"CPU MoE offload MVP supports only activation='silu', got {activation!r}")
        if pertoken_scale is not None:
            raise ValueError("CPU MoE offload MVP does not support quantized activations")
        if mc2_mask is not None:
            raise ValueError("CPU MoE offload MVP does not support MC2")
        if getattr(layer, "zero_expert_num", 0) != 0:
            raise ValueError("CPU MoE offload MVP does not support zero experts")

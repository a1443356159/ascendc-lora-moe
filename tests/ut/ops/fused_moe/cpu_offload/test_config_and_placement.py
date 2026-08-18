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

from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from vllm.compilation.partition_rules import should_split
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from vllm_ascend.ops.fused_moe.cpu_offload.compile_boundary import (
    CPU_MOE_BOUNDARY_OP,
    CPU_MOE_COMPILE_SPLITTING_OPS,
    MOE_RUNNER_BOUNDARY_OPS,
    build_cpu_moe_compile_splitting_ops,
    run_numa_tp_boundary,
)
from vllm_ascend.ops.fused_moe.cpu_offload.config import CpuMoEOffloadConfig
from vllm_ascend.ops.fused_moe.cpu_offload.method import validate_cpu_moe_offload_layer
from vllm_ascend.ops.fused_moe.cpu_offload.numa_tp_backend import (
    PackedNumaTpCpuMoEBackend,
)
from vllm_ascend.ops.fused_moe.cpu_offload.placement import ExpertPlacement

CPU_MOE_ENV_NAMES = (
    "VLLM_ASCEND_CPU_MOE_OFFLOAD",
    "VLLM_ASCEND_CPU_MOE_BACKEND",
    "VLLM_ASCEND_CPU_MOE_THREADS",
    "VLLM_ASCEND_CPU_MOE_DECODE_THREADS_PER_NUMA",
    "VLLM_ASCEND_CPU_MOE_DECODE_SPIN_US",
    "VLLM_ASCEND_CPU_MOE_CPUSET",
    "VLLM_ASCEND_CPU_MOE_NUM_NPU_EXPERTS",
    "VLLM_ASCEND_CPU_MOE_LOG_TIMINGS",
    "VLLM_ASCEND_CPU_MOE_COMPILE_EXPERIMENT",
    "VLLM_ASCEND_CPU_MOE_COLLECT_PHASE_METRICS",
    "VLLM_ASCEND_CPU_MOE_PROFILE_DETAILED",
    "VLLM_ASCEND_CPU_MOE_WORKER_TRACE",
    "VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH",
    "VLLM_ASCEND_CPU_MOE_PACKED_WEIGHTS_PATH",
)


def _clear_cpu_moe_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in CPU_MOE_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def _make_supported_layer() -> SimpleNamespace:
    moe_parallel_config = SimpleNamespace(enable_eplb=False)
    moe_config = SimpleNamespace(
        tp_size=1,
        ep_size=1,
        dp_size=1,
        pcp_size=1,
        sp_size=1,
        has_bias=False,
        is_act_and_mul=True,
        moe_parallel_config=moe_parallel_config,
    )
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["Qwen3VLMoeForConditionalGeneration"]),
        dtype=torch.bfloat16,
        enforce_eager=True,
    )
    vllm_config = SimpleNamespace(
        model_config=model_config,
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        speculative_config=None,
        lora_config=None,
    )
    return SimpleNamespace(
        vllm_config=vllm_config,
        moe_config=moe_config,
        quant_config=None,
        params_dtype=torch.bfloat16,
        activation=MoEActivation.SILU,
        apply_router_weight_on_input=False,
        custom_routing_function=None,
        e_score_correction_bias=None,
        swiglu_limit=0.0,
        top_k=8,
        hidden_size=2048,
    )


def _validate_supported_layer(layer: SimpleNamespace, **overrides) -> None:
    arguments = {
        "num_experts": 128,
        "intermediate_size": 768,
        "shared_experts": None,
        "num_shared_experts": 0,
        "tid2eid": None,
        "multistream_overlap_gate": False,
    }
    arguments.update(overrides)
    validate_cpu_moe_offload_layer(layer, CpuMoEOffloadConfig(enabled=True), **arguments)


def test_config_is_disabled_by_default(monkeypatch: pytest.MonkeyPatch):
    _clear_cpu_moe_env(monkeypatch)

    assert CpuMoEOffloadConfig.from_env() == CpuMoEOffloadConfig()


def test_compile_boundary_has_fake_shape_contract():
    with FakeTensorMode():
        hidden_states = torch.empty(1, 8)
        topk_ids = torch.empty(1, 2, dtype=torch.int64)
        topk_weights = torch.empty(1, 2)
        packed_weight = torch.empty(1)
        output_buffer = torch.empty_like(hidden_states)
        result = torch.ops.vllm_ascend.cpu_moe_offload_numa_tp(
            hidden_states,
            topk_ids,
            topk_weights,
            packed_weight,
            packed_weight,
            packed_weight,
            packed_weight,
            [0],
            [0, 1],
            1,
            0,
            output_buffer,
        )
        wrapped_output = run_numa_tp_boundary(
            hidden_states,
            topk_ids,
            topk_weights,
            packed_weight,
            packed_weight,
            packed_weight,
            packed_weight,
            [0],
            [0, 1],
            1,
            0,
            output_buffer,
        )

    assert CPU_MOE_COMPILE_SPLITTING_OPS == (
        *MOE_RUNNER_BOUNDARY_OPS,
        CPU_MOE_BOUNDARY_OP,
    )
    splitting_ops = build_cpu_moe_compile_splitting_ops()
    assert "vllm::unified_attention_with_output" in splitting_ops
    assert "vllm::unified_kv_cache_update" in splitting_ops
    assert "vllm::moe_forward" in splitting_ops
    assert "vllm::moe_forward_shared" in splitting_ops
    assert CPU_MOE_BOUNDARY_OP in splitting_ops
    assert result is None
    assert wrapped_output is output_buffer
    assert output_buffer.shape == hidden_states.shape
    assert output_buffer.dtype == hidden_states.dtype


def test_compile_boundary_reuses_a_stable_distinct_output_buffer():
    backend = object.__new__(PackedNumaTpCpuMoEBackend)
    backend._compile_output_buffers = {}
    hidden_states = torch.empty(1, 8, dtype=torch.bfloat16)

    first = backend._get_compile_output_buffer(hidden_states)
    second = backend._get_compile_output_buffer(hidden_states)
    other_shape = backend._get_compile_output_buffer(
        torch.empty(2, 8, dtype=torch.bfloat16)
    )

    assert first is second
    assert first.data_ptr() != hidden_states.data_ptr()
    assert other_shape is not first


def test_profiled_compile_copy_reuses_stable_output_and_updates_values():
    backend = object.__new__(PackedNumaTpCpuMoEBackend)
    backend._compile_output_buffers = {}
    hidden_states = torch.empty(1, 8, dtype=torch.bfloat16)

    first = backend.copy_to_compile_output(
        hidden_states, torch.full((1, 8), 2.0)
    )
    second = backend.copy_to_compile_output(
        hidden_states, torch.full((1, 8), 3.0)
    )

    assert first is second
    torch.testing.assert_close(second, torch.full_like(hidden_states, 3.0))


def test_compile_boundary_splits_the_outer_opaque_moe_runner_ops():
    # Register the upstream runner ops before constructing representative FX
    # nodes.  The CPU boundary is nested inside these opaque calls at runtime.
    from vllm.model_executor.layers.fused_moe.runner import moe_runner  # noqa: F401

    splitting_ops = build_cpu_moe_compile_splitting_ops()
    graph = torch.fx.Graph()
    for op_name in ("moe_forward", "moe_forward_shared"):
        node = graph.call_function(
            getattr(torch.ops.vllm, op_name).default,
            args=(),
        )
        assert should_split(node, splitting_ops)


def test_disabled_config_ignores_inactive_backend_values(monkeypatch: pytest.MonkeyPatch):
    _clear_cpu_moe_env(monkeypatch)
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_BACKEND", "not_registered")
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_NUM_NPU_EXPERTS", "not_an_integer")

    assert not CpuMoEOffloadConfig.from_env().enabled


def test_offload_flag_rejects_values_outside_zero_or_one(monkeypatch: pytest.MonkeyPatch):
    _clear_cpu_moe_env(monkeypatch)
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_OFFLOAD", "2")

    with pytest.raises(ValueError, match="must be 0 or 1"):
        CpuMoEOffloadConfig.from_env()


def test_enabled_config_reads_phase_metrics_flag(monkeypatch: pytest.MonkeyPatch):
    _clear_cpu_moe_env(monkeypatch)
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_OFFLOAD", "1")
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_COLLECT_PHASE_METRICS", "1")

    assert CpuMoEOffloadConfig.from_env().collect_phase_metrics


def test_compile_experiment_accepts_observer_free_numa_tp(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    _clear_cpu_moe_env(monkeypatch)
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_OFFLOAD", "1")
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_COMPILE_EXPERIMENT", "1")
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_BACKEND", "packed_numa_tp")
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH", str(tmp_path))
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_CPUSET", "0-3")

    assert CpuMoEOffloadConfig.from_env().compile_experiment


def test_compile_experiment_accepts_paired_cpu_metrics(tmp_path):
    config = CpuMoEOffloadConfig(
        enabled=True,
        backend="packed_numa_tp",
        compile_experiment=True,
        collect_phase_metrics=True,
        profile_detailed=True,
        fp32_weights_path=str(tmp_path),
        cpu_set="0-3",
    )

    config.validate_mvp()


@pytest.mark.parametrize(
    ("collect_phase_metrics", "profile_detailed"),
    ((True, False), (False, True)),
)
def test_compile_experiment_rejects_unpaired_cpu_metrics(
    tmp_path, collect_phase_metrics, profile_detailed
):
    config = CpuMoEOffloadConfig(
        enabled=True,
        backend="packed_numa_tp",
        compile_experiment=True,
        collect_phase_metrics=collect_phase_metrics,
        profile_detailed=profile_detailed,
        fp32_weights_path=str(tmp_path),
        cpu_set="0-3",
    )

    with pytest.raises(ValueError, match="enabled or disabled together"):
        config.validate_mvp()


@pytest.mark.parametrize("observer", ("log_timings", "worker_trace"))
def test_compile_experiment_rejects_graph_intrusive_observers(
    tmp_path, observer
):
    config = CpuMoEOffloadConfig(
        enabled=True,
        backend="packed_numa_tp",
        compile_experiment=True,
        fp32_weights_path=str(tmp_path),
        cpu_set="0-3",
        **{observer: True},
    )

    with pytest.raises(ValueError, match="does not support"):
        config.validate_mvp()


def test_enabled_config_reads_detailed_profile_flag(monkeypatch: pytest.MonkeyPatch):
    _clear_cpu_moe_env(monkeypatch)
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_OFFLOAD", "1")
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_PROFILE_DETAILED", "1")

    assert CpuMoEOffloadConfig.from_env().profile_detailed


def test_enabled_config_reads_worker_trace_flag(monkeypatch: pytest.MonkeyPatch):
    _clear_cpu_moe_env(monkeypatch)
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_OFFLOAD", "1")
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_BACKEND", "packed_numa_tp")
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH", "/tmp")
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_CPUSET", "0-3")
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_WORKER_TRACE", "1")

    assert CpuMoEOffloadConfig.from_env().worker_trace


def test_worker_trace_rejects_other_backends(monkeypatch: pytest.MonkeyPatch):
    _clear_cpu_moe_env(monkeypatch)
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_OFFLOAD", "1")
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_WORKER_TRACE", "1")

    with pytest.raises(ValueError, match="requires backend='packed_numa_tp'"):
        CpuMoEOffloadConfig.from_env()


def test_enabled_config_reads_existing_fp32_sidecar_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    _clear_cpu_moe_env(monkeypatch)
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_OFFLOAD", "1")
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH", str(tmp_path))

    assert CpuMoEOffloadConfig.from_env().fp32_weights_path == str(tmp_path)


def test_enabled_config_accepts_packed_backend_with_sidecar(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    _clear_cpu_moe_env(monkeypatch)
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_OFFLOAD", "1")
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_BACKEND", "packed_neon")
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH", str(tmp_path))
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_THREADS", "20")

    config = CpuMoEOffloadConfig.from_env()

    assert config.backend == "packed_neon"
    assert config.threads == 20


def test_enabled_config_reads_decode_threads_per_numa(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    _clear_cpu_moe_env(monkeypatch)
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_OFFLOAD", "1")
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_BACKEND", "packed_numa_tp")
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH", str(tmp_path))
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_CPUSET", "0-3")
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_DECODE_THREADS_PER_NUMA", "2")

    config = CpuMoEOffloadConfig.from_env()

    assert config.decode_threads_per_numa == 2


@pytest.mark.parametrize("value", [0, 5000, 50000])
def test_enabled_config_reads_decode_spin_budget(
    monkeypatch: pytest.MonkeyPatch, value: int
):
    _clear_cpu_moe_env(monkeypatch)
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_OFFLOAD", "1")
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_DECODE_SPIN_US", str(value))

    assert CpuMoEOffloadConfig.from_env().decode_spin_us == value


@pytest.mark.parametrize("value", [-1, 50001])
def test_enabled_config_rejects_invalid_decode_spin_budget(
    monkeypatch: pytest.MonkeyPatch, value: int
):
    _clear_cpu_moe_env(monkeypatch)
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_OFFLOAD", "1")
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_DECODE_SPIN_US", str(value))

    with pytest.raises(ValueError, match="decode spin budget"):
        CpuMoEOffloadConfig.from_env()


@pytest.mark.parametrize("value", [0, 65])
def test_enabled_config_rejects_invalid_decode_threads_per_numa(
    monkeypatch: pytest.MonkeyPatch, value: int
):
    _clear_cpu_moe_env(monkeypatch)
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_OFFLOAD", "1")
    monkeypatch.setenv(
        "VLLM_ASCEND_CPU_MOE_DECODE_THREADS_PER_NUMA", str(value)
    )

    with pytest.raises(ValueError, match="decode threads per NUMA"):
        CpuMoEOffloadConfig.from_env()


def test_packed_backend_requires_fp32_sidecar(monkeypatch: pytest.MonkeyPatch):
    _clear_cpu_moe_env(monkeypatch)
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_OFFLOAD", "1")
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_BACKEND", "packed_neon")

    with pytest.raises(ValueError, match="requires VLLM_ASCEND_CPU_MOE_FP32"):
        CpuMoEOffloadConfig.from_env()


def test_enabled_config_accepts_numa_backend_with_explicit_cpu_set(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    _clear_cpu_moe_env(monkeypatch)
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_OFFLOAD", "1")
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_BACKEND", "packed_numa")
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH", str(tmp_path))
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_CPUSET", "0-23,48-71")

    config = CpuMoEOffloadConfig.from_env()

    assert config.backend == "packed_numa"
    assert config.cpu_set == "0-23,48-71"


def test_enabled_config_accepts_numa_tp_backend_with_explicit_cpu_set(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    _clear_cpu_moe_env(monkeypatch)
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_OFFLOAD", "1")
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_BACKEND", "packed_numa_tp")
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH", str(tmp_path))
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_CPUSET", "0-23,48-71")

    config = CpuMoEOffloadConfig.from_env()

    assert config.backend == "packed_numa_tp"
    assert config.cpu_set == "0-23,48-71"


def test_enabled_config_accepts_offline_packed_numa_tp_sidecar(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    _clear_cpu_moe_env(monkeypatch)
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_OFFLOAD", "1")
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_BACKEND", "packed_numa_tp")
    monkeypatch.setenv(
        "VLLM_ASCEND_CPU_MOE_PACKED_WEIGHTS_PATH", str(tmp_path)
    )
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_CPUSET", "0-23,48-71")

    config = CpuMoEOffloadConfig.from_env()

    assert config.packed_weights_path == str(tmp_path)
    assert config.fp32_weights_path is None


def test_offline_packed_sidecar_rejects_other_backends(tmp_path):
    config = CpuMoEOffloadConfig(
        enabled=True,
        backend="packed_numa",
        packed_weights_path=str(tmp_path),
        cpu_set="0-3",
    )

    with pytest.raises(ValueError, match="require backend='packed_numa_tp'"):
        config.validate_mvp()


def test_offline_packed_sidecar_rejects_ambiguous_fp32_path(tmp_path):
    config = CpuMoEOffloadConfig(
        enabled=True,
        backend="packed_numa_tp",
        fp32_weights_path=str(tmp_path),
        packed_weights_path=str(tmp_path),
        cpu_set="0-3",
    )

    with pytest.raises(ValueError, match="Set only one"):
        config.validate_mvp()


def test_numa_backend_requires_explicit_cpu_set(tmp_path):
    config = CpuMoEOffloadConfig(
        enabled=True,
        backend="packed_numa",
        fp32_weights_path=str(tmp_path),
    )

    with pytest.raises(ValueError, match="requires VLLM_ASCEND_CPU_MOE_CPUSET"):
        config.validate_mvp()


@pytest.mark.parametrize("threads", [-1, 257])
def test_config_rejects_invalid_cpu_thread_count(threads: int):
    config = CpuMoEOffloadConfig(enabled=True, threads=threads)

    with pytest.raises(ValueError, match="threads must be in"):
        config.validate_mvp()


def test_enabled_config_rejects_missing_fp32_sidecar_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    _clear_cpu_moe_env(monkeypatch)
    missing_path = tmp_path / "missing"
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_OFFLOAD", "1")
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH", str(missing_path))

    with pytest.raises(ValueError, match="must be an existing sidecar directory"):
        CpuMoEOffloadConfig.from_env()


@pytest.mark.parametrize(
    ("name", "value", "error"),
    [
        ("VLLM_ASCEND_CPU_MOE_BACKEND", "not_registered", "supports backend"),
        ("VLLM_ASCEND_CPU_MOE_NUM_NPU_EXPERTS", "1", "resident_npu_experts=0"),
    ],
)
def test_enabled_config_rejects_unimplemented_options(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    value: str,
    error: str,
):
    _clear_cpu_moe_env(monkeypatch)
    monkeypatch.setenv("VLLM_ASCEND_CPU_MOE_OFFLOAD", "1")
    monkeypatch.setenv(name, value)

    with pytest.raises(ValueError, match=error):
        CpuMoEOffloadConfig.from_env()


def test_expert_placement_supports_all_cpu_and_future_hybrid_layouts():
    all_cpu = ExpertPlacement.from_resident_count(num_experts=4, resident_npu_experts=0)
    hybrid = ExpertPlacement.from_resident_count(num_experts=4, resident_npu_experts=2)

    assert all_cpu.cpu_experts == (0, 1, 2, 3)
    assert all_cpu.npu_experts == ()
    assert hybrid.cpu_experts == (2, 3)
    assert hybrid.npu_experts == (0, 1)
    assert hybrid.is_cpu_expert(3)
    assert not hybrid.is_cpu_expert(1)


@pytest.mark.parametrize(
    ("mutation", "overrides", "error"),
    [
        (lambda layer: setattr(layer, "quant_config", object()), {}, "unquantized"),
        (lambda layer: setattr(layer.moe_config, "tp_size", 2), {}, "parallel sizes"),
        (lambda layer: setattr(layer.moe_config, "ep_size", 2), {}, "parallel sizes"),
        (lambda layer: setattr(layer.moe_config, "has_bias", True), {}, "expert bias"),
        (lambda layer: setattr(layer, "activation", MoEActivation.GELU), {}, "SiLU/SwiGLU"),
        (lambda layer: None, {"shared_experts": torch.nn.Identity()}, "shared experts"),
        (lambda layer: None, {"multistream_overlap_gate": True}, "duplicate routing"),
    ],
)
def test_layer_guards_reject_unsupported_mvp_configurations(mutation, overrides, error: str):
    layer = _make_supported_layer()
    mutation(layer)

    with pytest.raises(ValueError, match=error):
        _validate_supported_layer(layer, **overrides)


def test_layer_guards_accept_supported_mvp_configuration():
    _validate_supported_layer(_make_supported_layer())


def test_layer_guards_accept_compile_experiment_without_eager():
    layer = _make_supported_layer()
    layer.vllm_config.model_config.enforce_eager = False
    config = CpuMoEOffloadConfig(enabled=True, compile_experiment=True)

    validate_cpu_moe_offload_layer(
        layer,
        config,
        num_experts=128,
        intermediate_size=768,
        shared_experts=None,
        num_shared_experts=0,
        tid2eid=None,
        multistream_overlap_gate=False,
    )

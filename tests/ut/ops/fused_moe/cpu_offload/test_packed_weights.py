# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

import json
import os
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from vllm_ascend.ops.fused_moe.cpu_offload import numa_tp_backend
from vllm_ascend.ops.fused_moe.cpu_offload.config import CpuMoEOffloadConfig
from vllm_ascend.ops.fused_moe.cpu_offload.extension import (
    ensure_cpu_moe_extension_loaded,
)
from vllm_ascend.ops.fused_moe.cpu_offload.fp32_weights import (
    convert_cpu_expert_weights_to_fp32,
)
from vllm_ascend.ops.fused_moe.cpu_offload.method import (
    AscendCpuOffloadFusedMoEMethod,
)
from vllm_ascend.ops.fused_moe.cpu_offload.numa_tp_backend import (
    PackedNumaTpCpuMoEBackend,
)
from vllm_ascend.ops.fused_moe.cpu_offload.packed_weights import (
    NUMA_TP_W13,
    NUMA_TP_W2,
    OWNER_W13,
    OWNER_W2,
    PACKED_KERNEL_LAYOUT_VERSION,
    PACKED_SIDECAR_MANIFEST,
    convert_fp32_sidecar_to_packed_numa_tp,
    evict_packed_expert_layer_file_cache,
    load_packed_expert_layer,
    pack_output_blocks,
    pack_weights_numa_tp,
)
from vllm_ascend.ops.fused_moe.cpu_offload.placement import ExpertPlacement

NUM_LAYERS = 2
NUM_EXPERTS = 3
HIDDEN_SIZE = 8
INTERMEDIATE_SIZE = 6
NUMA_NODES = 2


def _write_source_model(root, *, marker: str = "source"):
    root.mkdir()
    config = {
        "architectures": ["Qwen3VLMoeForConditionalGeneration"],
        "test_marker": marker,
        "text_config": {
            "num_hidden_layers": NUM_LAYERS,
            "num_experts": NUM_EXPERTS,
            "hidden_size": HIDDEN_SIZE,
            "moe_intermediate_size": INTERMEDIATE_SIZE,
        },
    }
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    tensors = {}
    weight_map = {}
    for layer_index in range(NUM_LAYERS):
        prefix = f"model.language_model.layers.{layer_index}.mlp.experts"
        gate_name = f"{prefix}.gate_up_proj"
        down_name = f"{prefix}.down_proj"
        tensors[gate_name] = (
            torch.arange(
                NUM_EXPERTS * HIDDEN_SIZE * 2 * INTERMEDIATE_SIZE,
                dtype=torch.float32,
            )
            .reshape(NUM_EXPERTS, HIDDEN_SIZE, 2 * INTERMEDIATE_SIZE)
            .add(layer_index * 1000)
            .to(torch.bfloat16)
        )
        tensors[down_name] = (
            torch.arange(
                NUM_EXPERTS * INTERMEDIATE_SIZE * HIDDEN_SIZE,
                dtype=torch.float32,
            )
            .reshape(NUM_EXPERTS, INTERMEDIATE_SIZE, HIDDEN_SIZE)
            .add(layer_index * 2000)
            .to(torch.bfloat16)
        )
        weight_map[gate_name] = "model.safetensors"
        weight_map[down_name] = "model.safetensors"
    save_file(tensors, root / "model.safetensors")
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}),
        encoding="utf-8",
    )


def _unpack_output_blocks(packed: torch.Tensor) -> torch.Tensor:
    leading = packed.shape[:-3]
    output_blocks, inner_size, lanes = packed.shape[-3:]
    return (
        packed.transpose(-1, -2)
        .contiguous()
        .reshape(*leading, output_blocks * lanes, inner_size)
    )


def test_python_pack_matches_runtime_tensor_layout():
    generator = torch.Generator().manual_seed(2026)
    w13 = torch.randn(
        NUM_EXPERTS, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE, generator=generator
    )
    w2 = torch.randn(
        NUM_EXPERTS, HIDDEN_SIZE, INTERMEDIATE_SIZE, generator=generator
    )

    owner_w13 = pack_output_blocks(w13)
    owner_w2 = pack_output_blocks(w2)
    tp_w13, tp_w2 = pack_weights_numa_tp(w13, w2, NUMA_NODES)

    torch.testing.assert_close(_unpack_output_blocks(owner_w13), w13)
    torch.testing.assert_close(_unpack_output_blocks(owner_w2), w2)
    assert tuple(tp_w13.shape) == (NUMA_NODES, NUM_EXPERTS, 2, HIDDEN_SIZE, 4)
    assert tuple(tp_w2.shape) == (NUMA_NODES, NUM_EXPERTS, 2, 4, 4)

    local_intermediate = 4
    for node in range(NUMA_NODES):
        begin = node * local_intermediate
        length = min(local_intermediate, INTERMEDIATE_SIZE - begin)
        unpacked_w13 = _unpack_output_blocks(tp_w13[node])
        unpacked_w2 = _unpack_output_blocks(tp_w2[node])
        torch.testing.assert_close(
            unpacked_w13[:, :length], w13[:, begin : begin + length]
        )
        torch.testing.assert_close(
            unpacked_w13[:, local_intermediate : local_intermediate + length],
            w13[
                :,
                INTERMEDIATE_SIZE + begin : INTERMEDIATE_SIZE + begin + length,
            ],
        )
        torch.testing.assert_close(
            unpacked_w2[:, :, :length], w2[:, :, begin : begin + length]
        )
        if length < local_intermediate:
            assert torch.count_nonzero(unpacked_w13[:, length:local_intermediate]) == 0
            assert (
                torch.count_nonzero(
                    unpacked_w13[:, local_intermediate + length :]
                )
                == 0
            )
            assert torch.count_nonzero(unpacked_w2[:, :, length:]) == 0


def test_python_pack_matches_optional_cpp_extension():
    try:
        ensure_cpu_moe_extension_loaded()
    except RuntimeError as error:
        pytest.skip(str(error))
    cpu_ids = sorted(os.sched_getaffinity(0))[:NUMA_NODES]
    if len(cpu_ids) != NUMA_NODES:
        pytest.skip("NUMA-TP comparison requires two allowed CPUs")
    generator = torch.Generator().manual_seed(17)
    w13 = torch.randn(
        NUM_EXPERTS, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE, generator=generator
    )
    w2 = torch.randn(
        NUM_EXPERTS, HIDDEN_SIZE, INTERMEDIATE_SIZE, generator=generator
    )

    expected_owner_w13 = torch.ops._C_ascend.cpu_moe_pack_weight(w13, 2)
    expected_owner_w2 = torch.ops._C_ascend.cpu_moe_pack_weight(w2, 2)
    expected_tp_w13, expected_tp_w2 = (
        torch.ops._C_ascend.cpu_moe_pack_weights_numa_tp(
            w13, w2, cpu_ids, [0, 1, 2]
        )
    )
    actual_tp_w13, actual_tp_w2 = pack_weights_numa_tp(
        w13, w2, NUMA_NODES
    )

    torch.testing.assert_close(pack_output_blocks(w13), expected_owner_w13)
    torch.testing.assert_close(pack_output_blocks(w2), expected_owner_w2)
    torch.testing.assert_close(actual_tp_w13, expected_tp_w13)
    torch.testing.assert_close(actual_tp_w2, expected_tp_w2)


def test_conversion_persists_both_layouts_and_loads_without_repacking(tmp_path):
    source = tmp_path / "source"
    fp32 = tmp_path / "fp32"
    packed = tmp_path / "packed"
    _write_source_model(source)
    convert_cpu_expert_weights_to_fp32(source, fp32)

    manifest = convert_fp32_sidecar_to_packed_numa_tp(
        fp32,
        packed,
        numa_node_count=NUMA_NODES,
        source_model_path=source,
    )
    tensors = load_packed_expert_layer(
        packed,
        1,
        expected_num_experts=NUM_EXPERTS,
        expected_hidden_size=HIDDEN_SIZE,
        expected_intermediate_size=INTERMEDIATE_SIZE,
        expected_numa_node_count=NUMA_NODES,
        source_model_path=source,
    )

    assert manifest["kernel_layout_version"] == PACKED_KERNEL_LAYOUT_VERSION
    assert (packed / PACKED_SIDECAR_MANIFEST).is_file()
    assert len(tensors) == 4
    assert all(tensor.dtype == torch.float32 for tensor in tensors)
    assert all(tensor.is_contiguous() for tensor in tensors)
    assert set(manifest["packing"]["layouts"]) == {
        OWNER_W13,
        OWNER_W2,
        NUMA_TP_W13,
        NUMA_TP_W2,
    }


def test_packed_layer_cache_eviction_advises_entire_file(tmp_path, monkeypatch):
    packed = tmp_path / "packed"
    packed.mkdir()
    layer_path = packed / "layer-000.safetensors"
    layer_path.write_bytes(b"packed")
    calls = []

    monkeypatch.setattr(
        os,
        "posix_fadvise",
        lambda descriptor, offset, length, advice: calls.append(
            (descriptor, offset, length, advice)
        ),
    )

    assert evict_packed_expert_layer_file_cache(packed, 0)
    assert len(calls) == 1
    assert calls[0][1:] == (0, 0, os.POSIX_FADV_DONTNEED)


def test_dry_run_and_resume_are_safe(tmp_path):
    source = tmp_path / "source"
    fp32 = tmp_path / "fp32"
    packed = tmp_path / "packed"
    _write_source_model(source)
    convert_cpu_expert_weights_to_fp32(source, fp32)

    dry_run = convert_fp32_sidecar_to_packed_numa_tp(
        fp32, packed, numa_node_count=NUMA_NODES, dry_run=True
    )
    assert dry_run["estimated_output_bytes"] > 0
    assert not packed.exists()

    convert_fp32_sidecar_to_packed_numa_tp(
        fp32, packed, numa_node_count=NUMA_NODES
    )
    with pytest.raises(ValueError, match="not empty"):
        convert_fp32_sidecar_to_packed_numa_tp(
            fp32, packed, numa_node_count=NUMA_NODES
        )
    resumed = convert_fp32_sidecar_to_packed_numa_tp(
        fp32, packed, numa_node_count=NUMA_NODES, resume=True
    )
    assert len(resumed["layers"]) == NUM_LAYERS


def test_runtime_rejects_wrong_numa_count_and_source(tmp_path):
    source = tmp_path / "source"
    other_source = tmp_path / "other-source"
    fp32 = tmp_path / "fp32"
    packed = tmp_path / "packed"
    _write_source_model(source, marker="first")
    _write_source_model(other_source, marker="second")
    convert_cpu_expert_weights_to_fp32(source, fp32)
    convert_fp32_sidecar_to_packed_numa_tp(
        fp32, packed, numa_node_count=NUMA_NODES
    )

    common = {
        "sidecar_path": packed,
        "layer_index": 0,
        "expected_num_experts": NUM_EXPERTS,
        "expected_hidden_size": HIDDEN_SIZE,
        "expected_intermediate_size": INTERMEDIATE_SIZE,
    }
    with pytest.raises(ValueError, match="NUMA node count"):
        load_packed_expert_layer(
            **common,
            expected_numa_node_count=1,
        )
    with pytest.raises(ValueError, match="does not match source model"):
        load_packed_expert_layer(
            **common,
            expected_numa_node_count=NUMA_NODES,
            source_model_path=other_source,
        )


def test_runtime_rejects_incompatible_kernel_layout_manifest(tmp_path):
    source = tmp_path / "source"
    fp32 = tmp_path / "fp32"
    packed = tmp_path / "packed"
    _write_source_model(source)
    convert_cpu_expert_weights_to_fp32(source, fp32)
    convert_fp32_sidecar_to_packed_numa_tp(
        fp32, packed, numa_node_count=NUMA_NODES
    )
    manifest_path = packed / PACKED_SIDECAR_MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["kernel_layout_version"] = "incompatible"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="kernel layout"):
        load_packed_expert_layer(
            packed,
            0,
            expected_num_experts=NUM_EXPERTS,
            expected_hidden_size=HIDDEN_SIZE,
            expected_intermediate_size=INTERMEDIATE_SIZE,
            expected_numa_node_count=NUMA_NODES,
        )


def test_prepacked_backend_rehomes_mapped_weights_before_use(monkeypatch):
    mapped = (
        torch.randn(4, 6, 8, 4),
        torch.randn(4, 2, 12, 4),
        torch.randn(2, 4, 3, 8, 4),
        torch.randn(2, 4, 2, 6, 4),
    )
    relocated = tuple(tensor.clone() for tensor in mapped)
    calls = []
    cache_evictions = []

    monkeypatch.setattr(
        numa_tp_backend,
        "load_packed_expert_layer",
        lambda *_args, **_kwargs: mapped,
    )

    def fake_rehome(*args):
        calls.append(args)
        return relocated

    monkeypatch.setattr(
        torch.ops._C_ascend,
        "cpu_moe_strict_rehome_prepacked_weights_numa",
        fake_rehome,
        raising=False,
    )
    monkeypatch.setattr(
        numa_tp_backend,
        "evict_packed_expert_layer_file_cache",
        lambda *args: cache_evictions.append(args) or True,
    )
    monkeypatch.setattr(
        torch.ops._C_ascend,
        "cpu_moe_init_persistent_numa_executor",
        lambda *_args: torch.tensor([4, 2, 4, 1], dtype=torch.int64),
        raising=False,
    )
    backend = PackedNumaTpCpuMoEBackend.__new__(PackedNumaTpCpuMoEBackend)
    backend.topology = SimpleNamespace(
        cpu_ids=(0, 1, 48, 49),
        node_ids=(0, 2),
        node_offsets=(0, 2, 4),
        node_count=2,
    )
    backend.executor_stats = None

    owner_w13, owner_w2 = backend.load_prepacked_weights(
        "/packed",
        7,
        num_experts=4,
        hidden_size=8,
        intermediate_size=6,
        source_model_path="/model",
    )

    assert calls == [(*mapped, [0, 1, 48, 49], [0, 2, 4], [0, 2])]
    assert cache_evictions == [("/packed", 7), ("/packed", 7)]
    assert owner_w13 is relocated[0]
    assert owner_w2 is relocated[1]
    assert backend._tp_w13 is relocated[2]
    assert backend._tp_w2 is relocated[3]
    assert backend.executor_stats == (4, 2, 4, 1)


def test_numa_page_audit_uses_owner_and_tp_region_contracts(monkeypatch):
    backend = PackedNumaTpCpuMoEBackend.__new__(PackedNumaTpCpuMoEBackend)
    backend.topology = SimpleNamespace(
        node_ids=(0, 2),
        as_dict=lambda: {"node_ids": [0, 2]},
    )
    backend._owner_w13 = torch.empty(4, 8)
    backend._owner_w2 = torch.empty(4, 4)
    backend._tp_w13 = torch.empty(2, 4, 4)
    backend._tp_w2 = torch.empty(2, 4, 2)
    calls = []

    def fake_audit(tensor, expected_nodes, *, samples_per_region):
        calls.append((tensor, expected_nodes, samples_per_region))
        return {"local_ratio": 1.0}

    monkeypatch.setattr(
        numa_tp_backend,
        "audit_tensor_numa_placement",
        fake_audit,
    )

    report = backend.snapshot_numa_page_placement()

    assert report["topology"] == {"node_ids": [0, 2]}
    assert [call[1] for call in calls] == [
        [0, 2, 0, 2],
        [0, 2, 0, 2],
        [0, 2],
        [0, 2],
    ]
    assert [call[2] for call in calls] == [2, 2, 64, 64]


def test_method_uses_direct_loader_instead_of_online_pack(tmp_path):
    class FakePackedBackend:
        threads = 8

        def __init__(self):
            self.calls = []

        def load_prepacked_weights(self, path, layer_index, **kwargs):
            self.calls.append((path, layer_index, kwargs))
            return (
                torch.empty(NUM_EXPERTS, 3, HIDDEN_SIZE, 4),
                torch.empty(NUM_EXPERTS, 2, INTERMEDIATE_SIZE, 4),
            )

        def prepare_weights(self, *_args):
            raise AssertionError("online packing must not run")

    backend = FakePackedBackend()
    method = AscendCpuOffloadFusedMoEMethod.__new__(
        AscendCpuOffloadFusedMoEMethod
    )
    method.config = CpuMoEOffloadConfig(
        enabled=True,
        backend="packed_numa_tp",
        packed_weights_path=str(tmp_path),
        cpu_set="0-3",
    )
    method.backend = backend
    method.placement = ExpertPlacement.from_resident_count(NUM_EXPERTS, 0)
    method.moe = SimpleNamespace(
        hidden_dim=HIDDEN_SIZE,
        intermediate_size_per_partition=INTERMEDIATE_SIZE,
        experts_per_token=2,
    )
    layer = torch.nn.Module()
    layer.register_parameter(
        "w13_weight",
        torch.nn.Parameter(
            torch.empty(
                NUM_EXPERTS,
                2 * INTERMEDIATE_SIZE,
                HIDDEN_SIZE,
                dtype=torch.bfloat16,
            ),
            requires_grad=False,
        ),
    )
    layer.register_parameter(
        "w2_weight",
        torch.nn.Parameter(
            torch.empty(
                NUM_EXPERTS,
                HIDDEN_SIZE,
                INTERMEDIATE_SIZE,
                dtype=torch.bfloat16,
            ),
            requires_grad=False,
        ),
    )
    layer.layer_id = 1
    layer.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(model=str(tmp_path / "model"))
    )

    method.process_weights_after_loading(layer)

    assert len(backend.calls) == 1
    assert backend.calls[0][1] == 1
    assert layer.w13_weight.dtype == torch.float32
    assert layer.w2_weight.dtype == torch.float32
    assert tuple(layer.w13_weight.shape) == (NUM_EXPERTS, 3, HIDDEN_SIZE, 4)

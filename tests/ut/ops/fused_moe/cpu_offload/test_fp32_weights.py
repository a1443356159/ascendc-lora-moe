#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from vllm_ascend.ops.fused_moe.cpu_offload.config import CpuMoEOffloadConfig
from vllm_ascend.ops.fused_moe.cpu_offload.fp32_weights import (
    FP32_SIDECAR_MANIFEST,
    convert_cpu_expert_weights_to_fp32,
    inspect_source_model,
    load_fp32_expert_layer,
)
from vllm_ascend.ops.fused_moe.cpu_offload.method import (
    AscendCpuOffloadFusedMoEMethod,
)
from vllm_ascend.ops.fused_moe.cpu_offload.placement import ExpertPlacement
from vllm_ascend.ops.fused_moe.cpu_offload.reference_backend import (
    TorchReferenceCpuMoEBackend,
)

NUM_LAYERS = 2
NUM_EXPERTS = 3
HIDDEN_SIZE = 5
INTERMEDIATE_SIZE = 2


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
    dense_name = "model.language_model.embed_tokens.weight"
    tensors[dense_name] = torch.ones(4, 5, dtype=torch.bfloat16)
    weight_map[dense_name] = "model-00001-of-00001.safetensors"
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
        weight_map[gate_name] = "model-00001-of-00001.safetensors"
        weight_map[down_name] = "model-00001-of-00001.safetensors"

    save_file(tensors, root / "model-00001-of-00001.safetensors")
    index = {"metadata": {}, "weight_map": weight_map}
    (root / "model.safetensors.index.json").write_text(
        json.dumps(index), encoding="utf-8"
    )
    return tensors


def test_dry_run_validates_source_and_estimates_fp32_size(tmp_path):
    source = tmp_path / "source"
    _write_source_model(source)
    output = tmp_path / "sidecar"

    result = convert_cpu_expert_weights_to_fp32(source, output, dry_run=True)

    expected_elements_per_layer = (
        NUM_EXPERTS * 2 * INTERMEDIATE_SIZE * HIDDEN_SIZE
        + NUM_EXPERTS * HIDDEN_SIZE * INTERMEDIATE_SIZE
    )
    assert result["num_layers"] == NUM_LAYERS
    assert result["estimated_output_bytes"] == (
        NUM_LAYERS * expected_elements_per_layer * 4
    )
    assert not output.exists()


def test_conversion_persists_runtime_layout_and_manifest(tmp_path):
    source = tmp_path / "source"
    source_tensors = _write_source_model(source)
    output = tmp_path / "sidecar"

    manifest = convert_cpu_expert_weights_to_fp32(source, output)
    w13_weight, w2_weight = load_fp32_expert_layer(
        output,
        1,
        expected_num_experts=NUM_EXPERTS,
        expected_hidden_size=HIDDEN_SIZE,
        expected_intermediate_size=INTERMEDIATE_SIZE,
        source_model_path=source,
    )

    prefix = "model.language_model.layers.1.mlp.experts"
    expected_w13 = source_tensors[f"{prefix}.gate_up_proj"].transpose(-1, -2).float()
    expected_w2 = source_tensors[f"{prefix}.down_proj"].transpose(-1, -2).float()
    assert manifest["weight_dtype"] == "float32"
    assert (output / FP32_SIDECAR_MANIFEST).is_file()
    assert w13_weight.dtype == torch.float32
    assert w2_weight.dtype == torch.float32
    assert w13_weight.is_contiguous()
    assert w2_weight.is_contiguous()
    torch.testing.assert_close(w13_weight, expected_w13, rtol=0, atol=0)
    torch.testing.assert_close(w2_weight, expected_w2, rtol=0, atol=0)


def test_conversion_refuses_nonempty_output_and_resume_validates_files(tmp_path):
    source = tmp_path / "source"
    _write_source_model(source)
    output = tmp_path / "sidecar"
    convert_cpu_expert_weights_to_fp32(source, output)

    with pytest.raises(ValueError, match="not empty"):
        convert_cpu_expert_weights_to_fp32(source, output)

    resumed = convert_cpu_expert_weights_to_fp32(source, output, resume=True)
    assert len(resumed["layers"]) == NUM_LAYERS


def test_runtime_rejects_sidecar_from_different_source_model(tmp_path):
    source = tmp_path / "source"
    other_source = tmp_path / "other-source"
    _write_source_model(source, marker="first")
    _write_source_model(other_source, marker="second")
    output = tmp_path / "sidecar"
    convert_cpu_expert_weights_to_fp32(source, output)

    with pytest.raises(ValueError, match="does not match source model config_sha256"):
        load_fp32_expert_layer(
            output,
            0,
            expected_num_experts=NUM_EXPERTS,
            expected_hidden_size=HIDDEN_SIZE,
            expected_intermediate_size=INTERMEDIATE_SIZE,
            source_model_path=other_source,
        )


def test_process_weights_replaces_only_cpu_experts_with_fp32(tmp_path):
    source = tmp_path / "source"
    source_tensors = _write_source_model(source)
    output = tmp_path / "sidecar"
    convert_cpu_expert_weights_to_fp32(source, output)

    method = AscendCpuOffloadFusedMoEMethod.__new__(AscendCpuOffloadFusedMoEMethod)
    method.config = CpuMoEOffloadConfig(
        enabled=True,
        fp32_weights_path=str(output),
    )
    method.backend = TorchReferenceCpuMoEBackend()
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
    original_router_weight = torch.nn.Parameter(
        torch.randn(HIDDEN_SIZE, HIDDEN_SIZE, dtype=torch.bfloat16),
        requires_grad=False,
    )
    layer.register_parameter("router_weight", original_router_weight)
    layer.layer_id = 0
    layer.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(model=str(source))
    )

    method.process_weights_after_loading(layer)

    prefix = "model.language_model.layers.0.mlp.experts"
    assert layer.w13_weight.dtype == torch.float32
    assert layer.w2_weight.dtype == torch.float32
    assert layer.router_weight is original_router_weight
    assert layer.router_weight.dtype == torch.bfloat16
    torch.testing.assert_close(
        layer.w13_weight,
        source_tensors[f"{prefix}.gate_up_proj"].transpose(-1, -2).float(),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        layer.w2_weight,
        source_tensors[f"{prefix}.down_proj"].transpose(-1, -2).float(),
        rtol=0,
        atol=0,
    )


def test_inspection_rejects_non_bf16_expert_weights(tmp_path):
    source = tmp_path / "source"
    tensors = _write_source_model(source)
    expert_name = next(
        name for name in tensors if name.endswith("experts.gate_up_proj")
    )
    tensors[expert_name] = tensors[expert_name].float()
    save_file(tensors, source / "model-00001-of-00001.safetensors")

    with pytest.raises(ValueError, match="must use BF16 source weights"):
        inspect_source_model(source)

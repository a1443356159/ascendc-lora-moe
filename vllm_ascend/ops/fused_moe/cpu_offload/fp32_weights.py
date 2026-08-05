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

"""Persistent FP32 sidecar weights for CPU-routed MoE experts."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

FP32_SIDECAR_FORMAT = "vllm_ascend_cpu_moe_fp32"
FP32_SIDECAR_SCHEMA_VERSION = 1
FP32_SIDECAR_MANIFEST = "manifest.json"
FP32_LAYER_FILE_TEMPLATE = "layer-{layer_index:03d}.safetensors"

_EXPERT_KEY_PATTERN = re.compile(
    r"^(?P<prefix>.+\.layers)\.(?P<layer_index>\d+)\.mlp\.experts\."
    r"(?P<kind>gate_up_proj|down_proj)$"
)


@dataclass(frozen=True)
class CpuExpertModelSpec:
    architecture: str
    num_layers: int
    num_experts: int
    hidden_size: int
    intermediate_size: int

    @property
    def w13_shape(self) -> tuple[int, int, int]:
        return (self.num_experts, 2 * self.intermediate_size, self.hidden_size)

    @property
    def w2_shape(self) -> tuple[int, int, int]:
        return (self.num_experts, self.hidden_size, self.intermediate_size)

    @property
    def fp32_bytes_per_layer(self) -> int:
        elements = _shape_numel(self.w13_shape) + _shape_numel(self.w2_shape)
        return elements * torch.empty((), dtype=torch.float32).element_size()

    def to_dict(self) -> dict[str, Any]:
        return {
            "architecture": self.architecture,
            "num_layers": self.num_layers,
            "num_experts": self.num_experts,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
        }


@dataclass(frozen=True)
class SourceModelInspection:
    model_path: Path
    config_path: Path
    index_path: Path
    config_sha256: str
    index_sha256: str
    spec: CpuExpertModelSpec
    expert_keys: dict[int, dict[str, str]]
    weight_map: dict[str, str]

    @property
    def estimated_output_bytes(self) -> int:
        return self.spec.num_layers * self.spec.fp32_bytes_per_layer


def _shape_numel(shape: tuple[int, ...]) -> int:
    result = 1
    for dimension in shape:
        result *= dimension
    return result


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Failed to read JSON file {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"JSON file {path} must contain an object")
    return value


def _require_positive_int(config: dict[str, Any], name: str) -> int:
    value = config.get(name)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"Model config field {name!r} must be a positive integer, got {value!r}")
    return value


def inspect_source_model(model_path: str | os.PathLike[str]) -> SourceModelInspection:
    """Validate a local fused Qwen3-VL MoE safetensors checkpoint."""
    root = Path(model_path).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Model path must be an existing local directory: {root}")

    config_path = root / "config.json"
    index_path = root / "model.safetensors.index.json"
    if not config_path.is_file():
        raise ValueError(f"Model directory is missing config.json: {root}")
    if not index_path.is_file():
        raise ValueError(f"Model directory is missing model.safetensors.index.json: {root}")

    config = _read_json(config_path)
    architectures = config.get("architectures")
    if not isinstance(architectures, list) or len(architectures) != 1:
        raise ValueError(f"Expected exactly one model architecture, got {architectures!r}")
    architecture = architectures[0]
    if architecture != "Qwen3VLMoeForConditionalGeneration":
        raise ValueError(
            "CPU expert FP32 conversion supports only "
            f"Qwen3VLMoeForConditionalGeneration, got {architecture!r}"
        )

    text_config = config.get("text_config", config)
    if not isinstance(text_config, dict):
        raise ValueError("Model config text_config must be an object")
    spec = CpuExpertModelSpec(
        architecture=architecture,
        num_layers=_require_positive_int(text_config, "num_hidden_layers"),
        num_experts=_require_positive_int(text_config, "num_experts"),
        hidden_size=_require_positive_int(text_config, "hidden_size"),
        intermediate_size=_require_positive_int(text_config, "moe_intermediate_size"),
    )

    index = _read_json(index_path)
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not all(
        isinstance(name, str) and isinstance(shard, str)
        for name, shard in weight_map.items()
    ):
        raise ValueError("Safetensors index weight_map must map tensor names to shard names")

    expert_keys: dict[int, dict[str, str]] = {}
    prefixes: set[str] = set()
    for tensor_name in weight_map:
        match = _EXPERT_KEY_PATTERN.match(tensor_name)
        if match is None:
            continue
        layer_index = int(match.group("layer_index"))
        kind = match.group("kind")
        prefixes.add(match.group("prefix"))
        layer_keys = expert_keys.setdefault(layer_index, {})
        if kind in layer_keys:
            raise ValueError(f"Duplicate {kind} tensor for layer {layer_index}")
        layer_keys[kind] = tensor_name

    expected_layers = set(range(spec.num_layers))
    if set(expert_keys) != expected_layers:
        missing = sorted(expected_layers - set(expert_keys))
        unexpected = sorted(set(expert_keys) - expected_layers)
        raise ValueError(
            "Checkpoint expert layers do not match config: "
            f"missing={missing}, unexpected={unexpected}"
        )
    if len(prefixes) != 1:
        raise ValueError(f"Expected one fused expert tensor prefix, got {sorted(prefixes)}")
    for layer_index, layer_keys in expert_keys.items():
        if set(layer_keys) != {"gate_up_proj", "down_proj"}:
            raise ValueError(
                f"Layer {layer_index} must contain gate_up_proj and down_proj, "
                f"got {sorted(layer_keys)}"
            )
        for tensor_name in layer_keys.values():
            shard_path = root / weight_map[tensor_name]
            if not shard_path.is_file():
                raise ValueError(f"Missing safetensors shard for {tensor_name}: {shard_path}")

    inspection = SourceModelInspection(
        model_path=root,
        config_path=config_path,
        index_path=index_path,
        config_sha256=_sha256_file(config_path),
        index_sha256=_sha256_file(index_path),
        spec=spec,
        expert_keys=expert_keys,
        weight_map=weight_map,
    )
    _validate_source_tensor_headers(inspection)
    return inspection


def _validate_source_tensor_headers(inspection: SourceModelInspection) -> None:
    spec = inspection.spec
    expected_shapes = {
        "gate_up_proj": (spec.num_experts, spec.hidden_size, 2 * spec.intermediate_size),
        "down_proj": (spec.num_experts, spec.intermediate_size, spec.hidden_size),
    }
    tensors_by_shard: dict[str, list[tuple[int, str, str]]] = {}
    for layer_index, layer_keys in inspection.expert_keys.items():
        for kind, tensor_name in layer_keys.items():
            shard_name = inspection.weight_map[tensor_name]
            tensors_by_shard.setdefault(shard_name, []).append(
                (layer_index, kind, tensor_name)
            )

    for shard_name, tensor_entries in tensors_by_shard.items():
        shard_path = inspection.model_path / shard_name
        with safe_open(str(shard_path), framework="pt", device="cpu") as shard:
            shard_keys = set(shard.keys())
            for layer_index, kind, tensor_name in tensor_entries:
                if tensor_name not in shard_keys:
                    raise ValueError(
                        f"Safetensors shard {shard_path} does not contain {tensor_name}"
                    )
                tensor_slice = shard.get_slice(tensor_name)
                shape = tuple(tensor_slice.get_shape())
                dtype = tensor_slice.get_dtype()
                if shape != expected_shapes[kind]:
                    raise ValueError(
                        f"Layer {layer_index} {kind} must have shape "
                        f"{expected_shapes[kind]}, got {shape}"
                    )
                if dtype != "BF16":
                    raise ValueError(
                        f"Layer {layer_index} {kind} must use BF16 source "
                        f"weights, got {dtype}"
                    )


def _load_source_tensor(inspection: SourceModelInspection, tensor_name: str) -> torch.Tensor:
    shard_path = inspection.model_path / inspection.weight_map[tensor_name]
    with safe_open(str(shard_path), framework="pt", device="cpu") as shard:
        return shard.get_tensor(tensor_name)


def _transpose_to_contiguous_fp32(weight: torch.Tensor) -> torch.Tensor:
    output = torch.empty(
        (*weight.shape[:-2], weight.shape[-1], weight.shape[-2]),
        dtype=torch.float32,
        device="cpu",
    )
    output.copy_(weight.transpose(-1, -2))
    return output


def _layer_metadata(
    inspection: SourceModelInspection, layer_index: int
) -> dict[str, str]:
    return {
        "format": FP32_SIDECAR_FORMAT,
        "schema_version": str(FP32_SIDECAR_SCHEMA_VERSION),
        "layer_index": str(layer_index),
        "source_config_sha256": inspection.config_sha256,
        "source_index_sha256": inspection.index_sha256,
    }


def _validate_fp32_layer_file(
    path: Path,
    *,
    layer_index: int,
    spec: CpuExpertModelSpec,
    config_sha256: str,
    index_sha256: str,
) -> None:
    if not path.is_file():
        raise ValueError(f"FP32 sidecar layer file does not exist: {path}")
    with safe_open(str(path), framework="pt", device="cpu") as layer_file:
        metadata = layer_file.metadata() or {}
        expected_metadata = {
            "format": FP32_SIDECAR_FORMAT,
            "schema_version": str(FP32_SIDECAR_SCHEMA_VERSION),
            "layer_index": str(layer_index),
            "source_config_sha256": config_sha256,
            "source_index_sha256": index_sha256,
        }
        for name, expected in expected_metadata.items():
            if metadata.get(name) != expected:
                raise ValueError(
                    f"FP32 sidecar {path} metadata {name!r} must be "
                    f"{expected!r}, got {metadata.get(name)!r}"
                )
        expected_tensors = {
            "w13_weight": spec.w13_shape,
            "w2_weight": spec.w2_shape,
        }
        if set(layer_file.keys()) != set(expected_tensors):
            raise ValueError(
                f"FP32 sidecar {path} must contain {sorted(expected_tensors)}, "
                f"got {sorted(layer_file.keys())}"
            )
        for tensor_name, expected_shape in expected_tensors.items():
            tensor_slice = layer_file.get_slice(tensor_name)
            shape = tuple(tensor_slice.get_shape())
            dtype = tensor_slice.get_dtype()
            if shape != expected_shape or dtype != "F32":
                raise ValueError(
                    f"FP32 sidecar {path} {tensor_name} must be F32 "
                    f"with shape {expected_shape}, got dtype={dtype}, shape={shape}"
                )


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    temporary_path = path.with_name(f".{path.name}.tmp")
    temporary_path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_path, path)


def convert_cpu_expert_weights_to_fp32(
    model_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    *,
    resume: bool = False,
    dry_run: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Convert fused BF16 routed experts to layer-local FP32 sidecar files."""
    inspection = inspect_source_model(model_path)
    output_root = Path(output_path).expanduser().resolve()
    if output_root == inspection.model_path:
        raise ValueError("FP32 sidecar output must differ from the source model directory")

    summary = {
        "model_path": str(inspection.model_path),
        "output_path": str(output_root),
        "num_layers": inspection.spec.num_layers,
        "estimated_output_bytes": inspection.estimated_output_bytes,
        "dry_run": dry_run,
    }
    if dry_run:
        return summary

    if output_root.exists():
        if not output_root.is_dir():
            raise ValueError(f"FP32 sidecar output must be a directory: {output_root}")
        if any(output_root.iterdir()) and not resume:
            raise ValueError(
                f"FP32 sidecar output is not empty: {output_root}; use --resume "
                "only for an interrupted conversion from the same source model"
            )
    else:
        output_root.mkdir(parents=True)

    layer_entries: list[dict[str, Any]] = []
    for layer_index in range(inspection.spec.num_layers):
        filename = FP32_LAYER_FILE_TEMPLATE.format(layer_index=layer_index)
        layer_path = output_root / filename
        if layer_path.exists():
            if not resume:
                raise ValueError(f"Refusing to overwrite existing sidecar layer: {layer_path}")
            _validate_fp32_layer_file(
                layer_path,
                layer_index=layer_index,
                spec=inspection.spec,
                config_sha256=inspection.config_sha256,
                index_sha256=inspection.index_sha256,
            )
            if progress is not None:
                progress(f"layer {layer_index:03d}: validated existing file")
        else:
            layer_keys = inspection.expert_keys[layer_index]
            gate_up = _load_source_tensor(inspection, layer_keys["gate_up_proj"])
            down = _load_source_tensor(inspection, layer_keys["down_proj"])
            w13_weight = _transpose_to_contiguous_fp32(gate_up)
            w2_weight = _transpose_to_contiguous_fp32(down)

            temporary_path = output_root / f".{filename}.tmp"
            if temporary_path.exists():
                temporary_path.unlink()
            save_file(
                {"w13_weight": w13_weight, "w2_weight": w2_weight},
                str(temporary_path),
                metadata=_layer_metadata(inspection, layer_index),
            )
            os.replace(temporary_path, layer_path)
            _validate_fp32_layer_file(
                layer_path,
                layer_index=layer_index,
                spec=inspection.spec,
                config_sha256=inspection.config_sha256,
                index_sha256=inspection.index_sha256,
            )
            if progress is not None:
                progress(f"layer {layer_index:03d}: converted")

        layer_entries.append(
            {
                "layer_index": layer_index,
                "file": filename,
                "source_gate_up_proj": inspection.expert_keys[layer_index]["gate_up_proj"],
                "source_down_proj": inspection.expert_keys[layer_index]["down_proj"],
                "w13_shape": list(inspection.spec.w13_shape),
                "w2_shape": list(inspection.spec.w2_shape),
                "size_bytes": layer_path.stat().st_size,
            }
        )

    manifest = {
        "format": FP32_SIDECAR_FORMAT,
        "schema_version": FP32_SIDECAR_SCHEMA_VERSION,
        "source": {
            "model_path": str(inspection.model_path),
            "config_sha256": inspection.config_sha256,
            "index_sha256": inspection.index_sha256,
        },
        "model": inspection.spec.to_dict(),
        "weight_dtype": "float32",
        "layout": {
            "w13_weight": "[num_experts, 2 * intermediate_size, hidden_size]",
            "w2_weight": "[num_experts, hidden_size, intermediate_size]",
        },
        "total_size_bytes": sum(entry["size_bytes"] for entry in layer_entries),
        "layers": layer_entries,
    }
    _atomic_write_json(output_root / FP32_SIDECAR_MANIFEST, manifest)
    return manifest


def load_fp32_manifest(
    sidecar_path: str | os.PathLike[str],
    *,
    source_model_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    root = Path(sidecar_path).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"CPU expert FP32 sidecar path must be a directory: {root}")
    manifest = _read_json(root / FP32_SIDECAR_MANIFEST)
    if manifest.get("format") != FP32_SIDECAR_FORMAT:
        raise ValueError(
            f"Unsupported CPU expert FP32 sidecar format: {manifest.get('format')!r}"
        )
    if manifest.get("schema_version") != FP32_SIDECAR_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported CPU expert FP32 sidecar schema version: "
            f"{manifest.get('schema_version')!r}"
        )
    if manifest.get("weight_dtype") != "float32":
        raise ValueError("CPU expert FP32 sidecar manifest must declare weight_dtype=float32")

    if source_model_path is not None:
        source_root = Path(source_model_path).expanduser().resolve()
        source_config_path = source_root / "config.json"
        source_index_path = source_root / "model.safetensors.index.json"
        if not source_config_path.is_file() or not source_index_path.is_file():
            raise ValueError(
                "CPU expert FP32 sidecar source model must contain config.json "
                f"and model.safetensors.index.json: {source_root}"
            )
        manifest_source = manifest.get("source")
        if not isinstance(manifest_source, dict):
            raise ValueError("CPU expert FP32 sidecar manifest source must be an object")
        expected_fingerprints = {
            "config_sha256": _sha256_file(source_config_path),
            "index_sha256": _sha256_file(source_index_path),
        }
        for name, expected in expected_fingerprints.items():
            if manifest_source.get(name) != expected:
                raise ValueError(
                    f"CPU expert FP32 sidecar does not match source model {name}: "
                    f"expected {expected}, got {manifest_source.get(name)!r}"
                )
    return manifest


def _spec_from_manifest(manifest: dict[str, Any]) -> CpuExpertModelSpec:
    model = manifest.get("model")
    if not isinstance(model, dict):
        raise ValueError("CPU expert FP32 sidecar manifest model must be an object")
    architecture = model.get("architecture")
    if not isinstance(architecture, str):
        raise ValueError("CPU expert FP32 sidecar model architecture must be a string")
    if architecture != "Qwen3VLMoeForConditionalGeneration":
        raise ValueError(
            "CPU expert FP32 sidecar supports only "
            f"Qwen3VLMoeForConditionalGeneration, got {architecture!r}"
        )
    return CpuExpertModelSpec(
        architecture=architecture,
        num_layers=_require_positive_int(model, "num_layers"),
        num_experts=_require_positive_int(model, "num_experts"),
        hidden_size=_require_positive_int(model, "hidden_size"),
        intermediate_size=_require_positive_int(model, "intermediate_size"),
    )


def load_fp32_expert_layer(
    sidecar_path: str | os.PathLike[str],
    layer_index: int,
    *,
    expected_num_experts: int,
    expected_hidden_size: int,
    expected_intermediate_size: int,
    source_model_path: str | os.PathLike[str] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load one layer in the CPU backend's fused FP32 layout."""
    root = Path(sidecar_path).expanduser().resolve()
    manifest = load_fp32_manifest(root, source_model_path=source_model_path)
    spec = _spec_from_manifest(manifest)
    expected_dimensions = {
        "num_experts": expected_num_experts,
        "hidden_size": expected_hidden_size,
        "intermediate_size": expected_intermediate_size,
    }
    actual_dimensions = {
        "num_experts": spec.num_experts,
        "hidden_size": spec.hidden_size,
        "intermediate_size": spec.intermediate_size,
    }
    if actual_dimensions != expected_dimensions:
        raise ValueError(
            "CPU expert FP32 sidecar dimensions do not match the runtime layer: "
            f"expected={expected_dimensions}, actual={actual_dimensions}"
        )
    if layer_index < 0 or layer_index >= spec.num_layers:
        raise ValueError(
            f"CPU expert FP32 sidecar layer index must be in [0, {spec.num_layers}), "
            f"got {layer_index}"
        )

    source = manifest.get("source")
    if not isinstance(source, dict):
        raise ValueError("CPU expert FP32 sidecar manifest source must be an object")
    layers = manifest.get("layers")
    if not isinstance(layers, list) or len(layers) != spec.num_layers:
        raise ValueError(
            f"CPU expert FP32 sidecar must describe {spec.num_layers} layers"
        )
    entries = {
        entry.get("layer_index"): entry
        for entry in layers
        if isinstance(entry, dict) and isinstance(entry.get("layer_index"), int)
    }
    entry = entries.get(layer_index)
    if not isinstance(entry, dict) or not isinstance(entry.get("file"), str):
        raise ValueError(f"CPU expert FP32 sidecar is missing layer {layer_index}")
    layer_path = (root / entry["file"]).resolve()
    try:
        layer_path.relative_to(root)
    except ValueError as error:
        raise ValueError(f"CPU expert FP32 sidecar layer escapes its root: {layer_path}") from error

    _validate_fp32_layer_file(
        layer_path,
        layer_index=layer_index,
        spec=spec,
        config_sha256=str(source.get("config_sha256")),
        index_sha256=str(source.get("index_sha256")),
    )
    with safe_open(str(layer_path), framework="pt", device="cpu") as layer_file:
        w13_weight = layer_file.get_tensor("w13_weight")
        w2_weight = layer_file.get_tensor("w2_weight")
    return w13_weight, w2_weight

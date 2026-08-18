# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Offline packed weights for the ``packed_numa_tp`` CPU MoE backend."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from vllm_ascend.ops.fused_moe.cpu_offload.fp32_weights import (
    FP32_SIDECAR_MANIFEST,
    CpuExpertModelSpec,
    _sha256_file,
    _spec_from_manifest,
    load_fp32_expert_layer,
    load_fp32_manifest,
)

PACKED_SIDECAR_FORMAT = "vllm_ascend_cpu_moe_packed_numa_tp"
PACKED_SIDECAR_SCHEMA_VERSION = 1
PACKED_SIDECAR_MANIFEST = "manifest.json"
PACKED_LAYER_FILE_TEMPLATE = "layer-{layer_index:03d}.safetensors"

# Increment this whenever the C++ packed tensor interpretation changes.
PACKED_KERNEL_LAYOUT_VERSION = "packed_output_block_4_numa_tp_i_shard_v1"
PACKED_OUTPUT_BLOCK = 4

OWNER_W13 = "owner_w13_weight"
OWNER_W2 = "owner_w2_weight"
NUMA_TP_W13 = "numa_tp_w13_weight"
NUMA_TP_W2 = "numa_tp_w2_weight"


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Failed to read JSON file {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"JSON file {path} must contain an object")
    return value


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    temporary_path = path.with_name(f".{path.name}.tmp")
    temporary_path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_path, path)


def _positive_int(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _local_intermediate(intermediate_size: int, numa_node_count: int) -> int:
    unaligned = (intermediate_size + numa_node_count - 1) // numa_node_count
    return (
        (unaligned + PACKED_OUTPUT_BLOCK - 1)
        // PACKED_OUTPUT_BLOCK
        * PACKED_OUTPUT_BLOCK
    )


def _packed_shapes(
    spec: CpuExpertModelSpec, numa_node_count: int
) -> dict[str, tuple[int, ...]]:
    local_intermediate = _local_intermediate(
        spec.intermediate_size, numa_node_count
    )
    if (numa_node_count - 1) * local_intermediate >= spec.intermediate_size:
        raise ValueError(
            "NUMA node count creates an empty intermediate shard: "
            f"nodes={numa_node_count}, intermediate={spec.intermediate_size}"
        )
    if spec.hidden_size % PACKED_OUTPUT_BLOCK != 0:
        raise ValueError(
            "Packed CPU MoE hidden size must be divisible by "
            f"{PACKED_OUTPUT_BLOCK}, got {spec.hidden_size}"
        )
    if 2 * spec.intermediate_size % PACKED_OUTPUT_BLOCK != 0:
        raise ValueError(
            "Packed CPU MoE Gate/Up size must be divisible by "
            f"{PACKED_OUTPUT_BLOCK}, got {2 * spec.intermediate_size}"
        )
    return {
        OWNER_W13: (
            spec.num_experts,
            2 * spec.intermediate_size // PACKED_OUTPUT_BLOCK,
            spec.hidden_size,
            PACKED_OUTPUT_BLOCK,
        ),
        OWNER_W2: (
            spec.num_experts,
            spec.hidden_size // PACKED_OUTPUT_BLOCK,
            spec.intermediate_size,
            PACKED_OUTPUT_BLOCK,
        ),
        NUMA_TP_W13: (
            numa_node_count,
            spec.num_experts,
            2 * local_intermediate // PACKED_OUTPUT_BLOCK,
            spec.hidden_size,
            PACKED_OUTPUT_BLOCK,
        ),
        NUMA_TP_W2: (
            numa_node_count,
            spec.num_experts,
            spec.hidden_size // PACKED_OUTPUT_BLOCK,
            local_intermediate,
            PACKED_OUTPUT_BLOCK,
        ),
    }


def _numel(shape: tuple[int, ...]) -> int:
    value = 1
    for dimension in shape:
        value *= dimension
    return value


def estimated_packed_bytes(
    spec: CpuExpertModelSpec, numa_node_count: int
) -> int:
    """Return bytes for both persistent layouts across every model layer."""
    shapes = _packed_shapes(spec, numa_node_count)
    elements_per_layer = sum(_numel(shape) for shape in shapes.values())
    return (
        spec.num_layers
        * elements_per_layer
        * torch.empty((), dtype=torch.float32).element_size()
    )


def pack_output_blocks(weight: torch.Tensor) -> torch.Tensor:
    """Pack ``[..., N, K]`` into ``[..., N/4, K, 4]``."""
    if weight.device.type != "cpu" or weight.dtype != torch.float32:
        raise ValueError(
            "Packed CPU MoE weights must be CPU float32 tensors, got "
            f"device={weight.device.type}, dtype={weight.dtype}"
        )
    if weight.dim() < 2 or not weight.is_contiguous():
        raise ValueError("Packed CPU MoE weights must be contiguous and at least 2D")
    output_size, inner_size = weight.shape[-2:]
    if output_size <= 0 or output_size % PACKED_OUTPUT_BLOCK != 0:
        raise ValueError(
            "Packed CPU MoE output dimension must be positive and divisible "
            f"by {PACKED_OUTPUT_BLOCK}, got {output_size}"
        )
    leading_shape = tuple(weight.shape[:-2])
    return (
        weight.reshape(
            *leading_shape,
            output_size // PACKED_OUTPUT_BLOCK,
            PACKED_OUTPUT_BLOCK,
            inner_size,
        )
        .transpose(-1, -2)
        .contiguous()
    )


def pack_weights_numa_tp(
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    numa_node_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create the node-major intermediate-sharded Decode representation."""
    numa_node_count = _positive_int(numa_node_count, "numa_node_count")
    if w13_weight.dim() != 3 or w2_weight.dim() != 3:
        raise ValueError("NUMA-TP weights must have [E,2I,H] and [E,H,I] shapes")
    experts, gate_up, hidden = w13_weight.shape
    if gate_up <= 0 or gate_up % 2:
        raise ValueError("NUMA-TP W13 Gate/Up dimension must be positive and even")
    intermediate = gate_up // 2
    if tuple(w2_weight.shape) != (experts, hidden, intermediate):
        raise ValueError("NUMA-TP W2 shape must match W13")
    if hidden % PACKED_OUTPUT_BLOCK:
        raise ValueError(
            "NUMA-TP hidden size must be divisible by "
            f"{PACKED_OUTPUT_BLOCK}, got {hidden}"
        )
    for weight in (w13_weight, w2_weight):
        if weight.device.type != "cpu" or weight.dtype != torch.float32:
            raise ValueError("NUMA-TP weights must be CPU float32 tensors")
        if not weight.is_contiguous():
            raise ValueError("NUMA-TP weights must be contiguous")

    local_intermediate = _local_intermediate(intermediate, numa_node_count)
    if (numa_node_count - 1) * local_intermediate >= intermediate:
        raise ValueError(
            "NUMA node count creates an empty intermediate shard: "
            f"nodes={numa_node_count}, intermediate={intermediate}"
        )
    packed_w13 = torch.empty(
        numa_node_count,
        experts,
        2 * local_intermediate // PACKED_OUTPUT_BLOCK,
        hidden,
        PACKED_OUTPUT_BLOCK,
        dtype=torch.float32,
        device="cpu",
    )
    packed_w2 = torch.empty(
        numa_node_count,
        experts,
        hidden // PACKED_OUTPUT_BLOCK,
        local_intermediate,
        PACKED_OUTPUT_BLOCK,
        dtype=torch.float32,
        device="cpu",
    )
    for node_index in range(numa_node_count):
        shard_begin = node_index * local_intermediate
        shard_length = min(local_intermediate, intermediate - shard_begin)

        local_w13 = torch.zeros(
            experts,
            2 * local_intermediate,
            hidden,
            dtype=torch.float32,
            device="cpu",
        )
        local_w13[:, :shard_length].copy_(
            w13_weight[:, shard_begin : shard_begin + shard_length]
        )
        local_w13[:, local_intermediate : local_intermediate + shard_length].copy_(
            w13_weight[
                :,
                intermediate + shard_begin : intermediate + shard_begin + shard_length,
            ]
        )
        packed_w13[node_index].copy_(pack_output_blocks(local_w13))

        local_w2 = torch.zeros(
            experts,
            hidden,
            local_intermediate,
            dtype=torch.float32,
            device="cpu",
        )
        local_w2[:, :, :shard_length].copy_(
            w2_weight[:, :, shard_begin : shard_begin + shard_length]
        )
        packed_w2[node_index].copy_(pack_output_blocks(local_w2))

    return packed_w13, packed_w2


def _layer_metadata(
    *,
    layer_index: int,
    config_sha256: str,
    index_sha256: str,
    numa_node_count: int,
) -> dict[str, str]:
    return {
        "format": PACKED_SIDECAR_FORMAT,
        "schema_version": str(PACKED_SIDECAR_SCHEMA_VERSION),
        "kernel_layout_version": PACKED_KERNEL_LAYOUT_VERSION,
        "layer_index": str(layer_index),
        "source_config_sha256": config_sha256,
        "source_index_sha256": index_sha256,
        "numa_node_count": str(numa_node_count),
    }


def _validate_packed_layer_file(
    path: Path,
    *,
    layer_index: int,
    spec: CpuExpertModelSpec,
    config_sha256: str,
    index_sha256: str,
    numa_node_count: int,
) -> None:
    if not path.is_file():
        raise ValueError(f"Packed CPU expert layer file does not exist: {path}")
    expected_shapes = _packed_shapes(spec, numa_node_count)
    expected_metadata = _layer_metadata(
        layer_index=layer_index,
        config_sha256=config_sha256,
        index_sha256=index_sha256,
        numa_node_count=numa_node_count,
    )
    with safe_open(str(path), framework="pt", device="cpu") as layer_file:
        metadata = layer_file.metadata() or {}
        for name, expected in expected_metadata.items():
            if metadata.get(name) != expected:
                raise ValueError(
                    f"Packed CPU expert {path} metadata {name!r} must be "
                    f"{expected!r}, got {metadata.get(name)!r}"
                )
        if set(layer_file.keys()) != set(expected_shapes):
            raise ValueError(
                f"Packed CPU expert {path} must contain "
                f"{sorted(expected_shapes)}, got {sorted(layer_file.keys())}"
            )
        for tensor_name, expected_shape in expected_shapes.items():
            tensor_slice = layer_file.get_slice(tensor_name)
            shape = tuple(tensor_slice.get_shape())
            dtype = tensor_slice.get_dtype()
            if shape != expected_shape or dtype != "F32":
                raise ValueError(
                    f"Packed CPU expert {path} {tensor_name} must be F32 "
                    f"with shape {expected_shape}, got dtype={dtype}, shape={shape}"
                )


def convert_fp32_sidecar_to_packed_numa_tp(
    fp32_sidecar_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    *,
    numa_node_count: int,
    source_model_path: str | os.PathLike[str] | None = None,
    resume: bool = False,
    dry_run: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Persist both owner-EP and NUMA-TP packed layouts, one file per layer."""
    numa_node_count = _positive_int(numa_node_count, "numa_node_count")
    fp32_root = Path(fp32_sidecar_path).expanduser().resolve()
    fp32_manifest = load_fp32_manifest(
        fp32_root, source_model_path=source_model_path
    )
    spec = _spec_from_manifest(fp32_manifest)
    shapes = _packed_shapes(spec, numa_node_count)
    source = fp32_manifest.get("source")
    if not isinstance(source, dict):
        raise ValueError("CPU expert FP32 sidecar manifest source must be an object")
    config_sha256 = str(source.get("config_sha256"))
    index_sha256 = str(source.get("index_sha256"))
    output_root = Path(output_path).expanduser().resolve()
    forbidden_outputs = {fp32_root}
    if source_model_path is not None:
        forbidden_outputs.add(Path(source_model_path).expanduser().resolve())
    if output_root in forbidden_outputs:
        raise ValueError("Packed sidecar output must differ from its input directories")

    summary = {
        "fp32_sidecar_path": str(fp32_root),
        "output_path": str(output_root),
        "num_layers": spec.num_layers,
        "numa_node_count": numa_node_count,
        "local_intermediate_size": _local_intermediate(
            spec.intermediate_size, numa_node_count
        ),
        "estimated_output_bytes": estimated_packed_bytes(spec, numa_node_count),
        "dry_run": dry_run,
    }
    if dry_run:
        return summary

    if output_root.exists():
        if not output_root.is_dir():
            raise ValueError(f"Packed sidecar output must be a directory: {output_root}")
        if any(output_root.iterdir()) and not resume:
            raise ValueError(
                f"Packed sidecar output is not empty: {output_root}; use --resume "
                "only for an interrupted conversion from the same FP32 sidecar"
            )
    else:
        output_root.mkdir(parents=True)

    layer_entries: list[dict[str, Any]] = []
    for layer_index in range(spec.num_layers):
        filename = PACKED_LAYER_FILE_TEMPLATE.format(layer_index=layer_index)
        layer_path = output_root / filename
        if layer_path.exists():
            if not resume:
                raise ValueError(
                    f"Refusing to overwrite existing packed layer: {layer_path}"
                )
            _validate_packed_layer_file(
                layer_path,
                layer_index=layer_index,
                spec=spec,
                config_sha256=config_sha256,
                index_sha256=index_sha256,
                numa_node_count=numa_node_count,
            )
            if progress is not None:
                progress(f"layer {layer_index:03d}: validated existing file")
        else:
            if progress is not None:
                progress(f"layer {layer_index:03d}: loading FP32 weights")
            w13_weight, w2_weight = load_fp32_expert_layer(
                fp32_root,
                layer_index,
                expected_num_experts=spec.num_experts,
                expected_hidden_size=spec.hidden_size,
                expected_intermediate_size=spec.intermediate_size,
            )
            if progress is not None:
                progress(f"layer {layer_index:03d}: packing owner-EP layout")
            owner_w13 = pack_output_blocks(w13_weight)
            owner_w2 = pack_output_blocks(w2_weight)
            if progress is not None:
                progress(f"layer {layer_index:03d}: packing NUMA-TP layout")
            numa_tp_w13, numa_tp_w2 = pack_weights_numa_tp(
                w13_weight, w2_weight, numa_node_count
            )
            temporary_path = output_root / f".{filename}.tmp"
            if temporary_path.exists():
                temporary_path.unlink()
            if progress is not None:
                progress(f"layer {layer_index:03d}: writing {filename}")
            save_file(
                {
                    OWNER_W13: owner_w13,
                    OWNER_W2: owner_w2,
                    NUMA_TP_W13: numa_tp_w13,
                    NUMA_TP_W2: numa_tp_w2,
                },
                str(temporary_path),
                metadata=_layer_metadata(
                    layer_index=layer_index,
                    config_sha256=config_sha256,
                    index_sha256=index_sha256,
                    numa_node_count=numa_node_count,
                ),
            )
            os.replace(temporary_path, layer_path)
            _validate_packed_layer_file(
                layer_path,
                layer_index=layer_index,
                spec=spec,
                config_sha256=config_sha256,
                index_sha256=index_sha256,
                numa_node_count=numa_node_count,
            )
            if progress is not None:
                progress(f"layer {layer_index:03d}: complete")

        layer_entries.append(
            {
                "layer_index": layer_index,
                "file": filename,
                "size_bytes": layer_path.stat().st_size,
            }
        )

    manifest = {
        "format": PACKED_SIDECAR_FORMAT,
        "schema_version": PACKED_SIDECAR_SCHEMA_VERSION,
        "kernel_layout_version": PACKED_KERNEL_LAYOUT_VERSION,
        "source": {
            "model_path": source.get("model_path"),
            "config_sha256": config_sha256,
            "index_sha256": index_sha256,
            "fp32_sidecar_path": str(fp32_root),
            "fp32_manifest_sha256": _sha256_file(
                fp32_root / FP32_SIDECAR_MANIFEST
            ),
        },
        "model": spec.to_dict(),
        "weight_dtype": "float32",
        "packing": {
            "output_block": PACKED_OUTPUT_BLOCK,
            "numa_node_count": numa_node_count,
            "local_intermediate_size": _local_intermediate(
                spec.intermediate_size, numa_node_count
            ),
            "layouts": {name: list(shape) for name, shape in shapes.items()},
        },
        "total_size_bytes": sum(entry["size_bytes"] for entry in layer_entries),
        "layers": layer_entries,
    }
    _atomic_write_json(output_root / PACKED_SIDECAR_MANIFEST, manifest)
    return manifest


def load_packed_manifest(
    sidecar_path: str | os.PathLike[str],
    *,
    source_model_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    root = Path(sidecar_path).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Packed CPU expert sidecar path must be a directory: {root}")
    manifest = _read_json(root / PACKED_SIDECAR_MANIFEST)
    if manifest.get("format") != PACKED_SIDECAR_FORMAT:
        raise ValueError(
            f"Unsupported packed CPU expert format: {manifest.get('format')!r}"
        )
    if manifest.get("schema_version") != PACKED_SIDECAR_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported packed CPU expert schema version: "
            f"{manifest.get('schema_version')!r}"
        )
    if manifest.get("kernel_layout_version") != PACKED_KERNEL_LAYOUT_VERSION:
        raise ValueError(
            "Packed CPU expert kernel layout does not match this runtime: "
            f"{manifest.get('kernel_layout_version')!r}"
        )
    if manifest.get("weight_dtype") != "float32":
        raise ValueError("Packed CPU expert manifest must declare weight_dtype=float32")
    spec = _spec_from_manifest(manifest)
    packing = manifest.get("packing")
    if not isinstance(packing, dict):
        raise ValueError("Packed CPU expert manifest packing must be an object")
    if packing.get("output_block") != PACKED_OUTPUT_BLOCK:
        raise ValueError(
            "Packed CPU expert output block does not match this runtime: "
            f"{packing.get('output_block')!r}"
        )
    numa_node_count = _positive_int(
        packing.get("numa_node_count"), "manifest numa_node_count"
    )
    expected_local_intermediate = _local_intermediate(
        spec.intermediate_size, numa_node_count
    )
    if packing.get("local_intermediate_size") != expected_local_intermediate:
        raise ValueError(
            "Packed CPU expert local intermediate size is inconsistent with "
            "the model and NUMA node count"
        )
    expected_layouts = {
        name: list(shape)
        for name, shape in _packed_shapes(spec, numa_node_count).items()
    }
    if packing.get("layouts") != expected_layouts:
        raise ValueError("Packed CPU expert manifest layout shapes are inconsistent")
    if source_model_path is not None:
        source_root = Path(source_model_path).expanduser().resolve()
        manifest_source = manifest.get("source")
        if not isinstance(manifest_source, dict):
            raise ValueError("Packed CPU expert manifest source must be an object")
        for filename, fingerprint_name in (
            ("config.json", "config_sha256"),
            ("model.safetensors.index.json", "index_sha256"),
        ):
            source_file = source_root / filename
            if not source_file.is_file():
                raise ValueError(
                    f"Packed CPU expert source model is missing {filename}: {source_root}"
                )
            expected = _sha256_file(source_file)
            if manifest_source.get(fingerprint_name) != expected:
                raise ValueError(
                    "Packed CPU expert sidecar does not match source model "
                    f"{fingerprint_name}: expected {expected}, got "
                    f"{manifest_source.get(fingerprint_name)!r}"
                )
    return manifest


def load_packed_expert_layer(
    sidecar_path: str | os.PathLike[str],
    layer_index: int,
    *,
    expected_num_experts: int,
    expected_hidden_size: int,
    expected_intermediate_size: int,
    expected_numa_node_count: int,
    source_model_path: str | os.PathLike[str] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map one layer's owner-EP and NUMA-TP tensors without repacking."""
    root = Path(sidecar_path).expanduser().resolve()
    manifest = load_packed_manifest(root, source_model_path=source_model_path)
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
            "Packed CPU expert dimensions do not match the runtime layer: "
            f"expected={expected_dimensions}, actual={actual_dimensions}"
        )
    packing = manifest.get("packing")
    if not isinstance(packing, dict):
        raise ValueError("Packed CPU expert manifest packing must be an object")
    numa_node_count = _positive_int(
        packing.get("numa_node_count"), "manifest numa_node_count"
    )
    if numa_node_count != expected_numa_node_count:
        raise ValueError(
            "Packed CPU expert NUMA node count does not match runtime topology: "
            f"artifact={numa_node_count}, runtime={expected_numa_node_count}"
        )
    if layer_index < 0 or layer_index >= spec.num_layers:
        raise ValueError(
            f"Packed CPU expert layer index must be in [0,{spec.num_layers}), "
            f"got {layer_index}"
        )
    layers = manifest.get("layers")
    if not isinstance(layers, list) or len(layers) != spec.num_layers:
        raise ValueError(f"Packed CPU expert sidecar must describe {spec.num_layers} layers")
    entries = {
        entry.get("layer_index"): entry
        for entry in layers
        if isinstance(entry, dict) and isinstance(entry.get("layer_index"), int)
    }
    entry = entries.get(layer_index)
    if not isinstance(entry, dict) or not isinstance(entry.get("file"), str):
        raise ValueError(f"Packed CPU expert sidecar is missing layer {layer_index}")
    layer_path = (root / entry["file"]).resolve()
    try:
        layer_path.relative_to(root)
    except ValueError as error:
        raise ValueError(
            f"Packed CPU expert layer escapes its root: {layer_path}"
        ) from error
    source = manifest.get("source")
    if not isinstance(source, dict):
        raise ValueError("Packed CPU expert manifest source must be an object")
    _validate_packed_layer_file(
        layer_path,
        layer_index=layer_index,
        spec=spec,
        config_sha256=str(source.get("config_sha256")),
        index_sha256=str(source.get("index_sha256")),
        numa_node_count=numa_node_count,
    )
    with safe_open(str(layer_path), framework="pt", device="cpu") as layer_file:
        return tuple(
            layer_file.get_tensor(name)
            for name in (OWNER_W13, OWNER_W2, NUMA_TP_W13, NUMA_TP_W2)
        )  # type: ignore[return-value]


def evict_packed_expert_layer_file_cache(
    sidecar_path: str | os.PathLike[str], layer_index: int
) -> bool:
    """Advise Linux that a copied packed layer no longer needs page cache."""
    if not hasattr(os, "posix_fadvise") or not hasattr(
        os, "POSIX_FADV_DONTNEED"
    ):
        return False
    root = Path(sidecar_path).expanduser().resolve()
    layer_path = (
        root / PACKED_LAYER_FILE_TEMPLATE.format(layer_index=layer_index)
    ).resolve()
    try:
        layer_path.relative_to(root)
    except ValueError as error:
        raise ValueError(
            f"Packed CPU expert layer escapes its root: {layer_path}"
        ) from error
    if not layer_path.is_file():
        raise ValueError(
            f"Packed CPU expert layer file does not exist: {layer_path}"
        )
    descriptor = os.open(layer_path, os.O_RDONLY)
    try:
        os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(descriptor)
    return True

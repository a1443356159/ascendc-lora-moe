# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Read-only physical page placement audit for packed CPU MoE weights."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from statistics import median
from typing import Any, Sequence

import torch

OWNER_SAMPLES_PER_EXPERT = 2
TP_SAMPLES_PER_NODE = 64
UNSAMPLED_NUMA_PAGE = -(2**63)


def audit_tensor_numa_placement(
    tensor: torch.Tensor,
    expected_nodes: Sequence[int],
    *,
    samples_per_region: int,
) -> dict[str, Any]:
    """Sample physical nodes for equal contiguous regions of one tensor."""
    if tensor.device.type != "cpu" or not tensor.is_contiguous():
        raise ValueError("NUMA page audit requires a contiguous CPU tensor")
    if not expected_nodes:
        raise ValueError("NUMA page audit requires at least one region")
    if tensor.numel() % len(expected_nodes):
        raise ValueError("Tensor elements must divide evenly across audit regions")
    if not hasattr(torch.ops._C_ascend, "cpu_moe_sample_tensor_numa_nodes"):
        raise RuntimeError(
            "NUMA page audit requires rebuilding the optional CPU MoE "
            "extension; missing cpu_moe_sample_tensor_numa_nodes"
        )
    region_elements = tensor.numel() // len(expected_nodes)
    region_offsets = [
        region * region_elements for region in range(len(expected_nodes) + 1)
    ]
    statuses = torch.ops._C_ascend.cpu_moe_sample_tensor_numa_nodes(
        tensor,
        region_offsets,
        samples_per_region,
    ).tolist()
    return summarize_numa_page_statuses(statuses, expected_nodes)


def summarize_numa_page_statuses(
    statuses: Sequence[Sequence[int]], expected_nodes: Sequence[int]
) -> dict[str, Any]:
    """Convert sampled Linux page statuses into a JSON-safe audit report."""
    if len(statuses) != len(expected_nodes):
        raise ValueError("NUMA page status rows must match expected nodes")
    matrix: dict[str, dict[str, int]] = {}
    actual_node_counts: dict[str, int] = {}
    mismatched_regions = []
    sampled_pages = 0
    local_pages = 0
    query_error_pages = 0
    region_ratios = []
    for region, (row, expected_node) in enumerate(
        zip(statuses, expected_nodes, strict=True)
    ):
        expected_key = str(expected_node)
        matrix_row = matrix.setdefault(expected_key, {})
        region_sampled = 0
        region_local = 0
        region_errors = 0
        region_actual: dict[str, int] = {}
        for raw_status in row:
            status = int(raw_status)
            if status == UNSAMPLED_NUMA_PAGE:
                continue
            region_sampled += 1
            sampled_pages += 1
            if status >= 0:
                actual_key = str(status)
                if status == expected_node:
                    region_local += 1
                    local_pages += 1
            else:
                actual_key = f"error:{status}"
                region_errors += 1
                query_error_pages += 1
            matrix_row[actual_key] = matrix_row.get(actual_key, 0) + 1
            actual_node_counts[actual_key] = (
                actual_node_counts.get(actual_key, 0) + 1
            )
            region_actual[actual_key] = region_actual.get(actual_key, 0) + 1
        ratio = region_local / region_sampled if region_sampled else 0.0
        region_ratios.append(ratio)
        if region_local != region_sampled:
            mismatched_regions.append(
                {
                    "region": region,
                    "expected_node": int(expected_node),
                    "sampled_pages": region_sampled,
                    "local_pages": region_local,
                    "query_error_pages": region_errors,
                    "local_ratio": ratio,
                    "actual_nodes": region_actual,
                }
            )
    return {
        "region_count": len(expected_nodes),
        "sampled_pages": sampled_pages,
        "local_pages": local_pages,
        "remote_pages": sampled_pages - local_pages - query_error_pages,
        "query_error_pages": query_error_pages,
        "local_ratio": local_pages / sampled_pages if sampled_pages else 0.0,
        "minimum_region_local_ratio": min(region_ratios, default=0.0),
        "median_region_local_ratio": median(region_ratios) if region_ratios else 0.0,
        "expected_actual_pages": matrix,
        "actual_node_counts": actual_node_counts,
        "mismatched_regions": mismatched_regions,
    }


def snapshot_cpu_moe_numa_page_placement(model: torch.nn.Module) -> dict[str, Any]:
    """Audit every packed NUMA-TP layer inside the EngineCore process."""
    layers = []
    for module in model.modules():
        method = getattr(module, "quant_method", None)
        backend = getattr(method, "backend", None)
        snapshot = getattr(backend, "snapshot_numa_page_placement", None)
        if not callable(snapshot):
            continue
        layer = snapshot()
        layer["layer_index"] = getattr(module, "layer_id", None)
        layer["layer_name"] = str(getattr(module, "layer_name", "unknown"))
        layers.append(layer)
    layers.sort(
        key=lambda layer: (
            layer.get("layer_index") is None,
            int(layer.get("layer_index") or 0),
            layer.get("layer_name", ""),
        )
    )
    if not layers:
        raise RuntimeError(
            "NUMA page audit did not find any packed_numa_tp CPU MoE layers"
        )
    return {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "worker_pid": os.getpid(),
        "owner_samples_per_expert": OWNER_SAMPLES_PER_EXPERT,
        "tp_samples_per_node": TP_SAMPLES_PER_NODE,
        "layer_count": len(layers),
        "layouts": _aggregate_layouts(layers),
        "layers": layers,
    }


def _aggregate_layouts(layers: Sequence[dict[str, Any]]) -> dict[str, Any]:
    aggregate: dict[str, dict[str, Any]] = {}
    for layer in layers:
        for name, report in layer.get("layouts", {}).items():
            destination = aggregate.setdefault(
                name,
                {
                    "sampled_pages": 0,
                    "local_pages": 0,
                    "remote_pages": 0,
                    "query_error_pages": 0,
                    "expected_actual_pages": {},
                    "layer_local_ratios": [],
                },
            )
            for field in (
                "sampled_pages",
                "local_pages",
                "remote_pages",
                "query_error_pages",
            ):
                destination[field] += int(report[field])
            destination["layer_local_ratios"].append(float(report["local_ratio"]))
            for expected, row in report["expected_actual_pages"].items():
                target_row = destination["expected_actual_pages"].setdefault(
                    expected, {}
                )
                for actual, count in row.items():
                    target_row[actual] = target_row.get(actual, 0) + int(count)
    for report in aggregate.values():
        sampled = report["sampled_pages"]
        ratios = report.pop("layer_local_ratios")
        report["local_ratio"] = report["local_pages"] / sampled if sampled else 0.0
        report["minimum_layer_local_ratio"] = min(ratios, default=0.0)
        report["median_layer_local_ratio"] = median(ratios) if ratios else 0.0
    return aggregate


def render_numa_page_audits_markdown(audits: Sequence[dict[str, Any]]) -> str:
    """Render before/after audit snapshots for the profile artifact."""
    lines = [
        "# CPU MoE NUMA Page Audit",
        "",
        (
            "Linux `move_pages` queried sampled pages without migrating them. "
            "Ratios include query errors in the denominator."
        ),
        "",
        "## Stage summary",
        "",
        "| Stage | Layout | Samples | Local | Remote | Errors | Local ratio | Min layer |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for audit in audits:
        stage = audit.get("stage", "unknown")
        for name, report in audit.get("layouts", {}).items():
            lines.append(
                f"| {stage} | `{name}` | {report['sampled_pages']} | "
                f"{report['local_pages']} | {report['remote_pages']} | "
                f"{report['query_error_pages']} | {report['local_ratio']:.3%} | "
                f"{report['minimum_layer_local_ratio']:.3%} |"
            )
    for audit in audits:
        lines.extend(("", f"## {audit.get('stage', 'unknown')}", ""))
        for name, report in audit.get("layouts", {}).items():
            lines.extend(
                (
                    f"### `{name}` expected → actual pages",
                    "",
                    "```json",
                    _compact_matrix(report["expected_actual_pages"]),
                    "```",
                    "",
                )
            )
    return "\n".join(lines).rstrip() + "\n"


def _compact_matrix(matrix: dict[str, dict[str, int]]) -> str:
    rows = []
    for expected in sorted(matrix, key=_node_sort_key):
        actual = ", ".join(
            f"{node}:{count}"
            for node, count in sorted(
                matrix[expected].items(), key=lambda item: _node_sort_key(item[0])
            )
        )
        rows.append(f"expected {expected} -> {actual}")
    return "\n".join(rows)


def _node_sort_key(value: str) -> tuple[bool, int | str]:
    try:
        return (False, int(value))
    except ValueError:
        return (True, value)

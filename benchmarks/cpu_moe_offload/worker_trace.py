#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""Render packed_numa_tp worker timelines and per-NUMA diagnostics."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


def _percentile(values: Iterable[float], fraction: float) -> float | None:
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _duration_ms(start_ns: int, end_ns: int) -> float:
    return max(0, end_ns - start_ns) / 1_000_000


def build_worker_trace_report(
    backend_metrics: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a Chrome trace and compact NUMA summary from worker rows."""
    fields = backend_metrics.get("worker_trace_fields") or []
    required = {
        "node",
        "local_rank",
        "cpu_id",
        "worker_start_ns",
        "node_barrier_enter_ns",
        "node_barrier_exit_ns",
        "w2_begin_ns",
        "global_barrier_enter_ns",
        "global_barrier_exit_ns",
        "reduction_begin_ns",
        "reduction_end_ns",
        "worker_done_ns",
    }
    if not required.issubset(fields):
        missing = sorted(required.difference(fields))
        raise ValueError(f"CPU MoE worker trace is missing fields: {missing}")
    field_index = {name: index for index, name in enumerate(fields)}

    calls: list[dict[str, Any]] = []
    for layer in backend_metrics.get("layers", []):
        for trace in layer.get("worker_traces", []):
            rows = trace.get("rows", [])
            if not rows:
                continue
            calls.append(
                {
                    "layer_index": layer.get("layer_index"),
                    "layer_name": layer.get("layer_name"),
                    **trace,
                }
            )
    all_rows = [row for call in calls for row in call["rows"]]
    if not all_rows:
        return {"traceEvents": [], "displayTimeUnit": "ms"}, {
            "schema_version": 1,
            "call_count": 0,
            "node_summaries": [],
            "slowest_calls": [],
        }
    origin_ns = min(row[field_index["worker_start_ns"]] for row in all_rows)

    events: list[dict[str, Any]] = []
    seen_threads: set[tuple[int, int]] = set()
    samples_by_node: dict[int, list[dict[str, Any]]] = defaultdict(list)
    call_summaries: list[dict[str, Any]] = []

    def value(row: list[int], name: str) -> int:
        return int(row[field_index[name]])

    def add_event(
        name: str,
        row: list[int],
        node: int,
        start_name: str,
        end_name: str,
        args: dict[str, Any],
    ) -> None:
        start_ns = value(row, start_name)
        end_ns = value(row, end_name)
        if start_ns < 0 or end_ns < start_ns:
            return
        events.append(
            {
                "name": name,
                "cat": "cpu_moe",
                "ph": "X",
                "pid": node,
                "tid": value(row, "cpu_id"),
                "ts": (start_ns - origin_ns) / 1_000,
                "dur": (end_ns - start_ns) / 1_000,
                "args": args,
            }
        )

    for call in calls:
        rows_by_node: dict[int, list[list[int]]] = defaultdict(list)
        for row in call["rows"]:
            logical_node = value(row, "node")
            node_ids = call.get("node_ids") or []
            node = (
                int(node_ids[logical_node])
                if 0 <= logical_node < len(node_ids)
                else logical_node
            )
            rows_by_node[node].append(row)
        call_node_summaries = []
        for node, rows in sorted(rows_by_node.items()):
            starts = [value(row, "worker_start_ns") for row in rows]
            w13_ends = [value(row, "node_barrier_enter_ns") for row in rows]
            w2_starts = [value(row, "w2_begin_ns") for row in rows]
            w2_ends = [value(row, "global_barrier_enter_ns") for row in rows]
            done = [value(row, "worker_done_ns") for row in rows]
            w13_ms = _duration_ms(min(starts), max(w13_ends))
            w2_ms = _duration_ms(min(w2_starts), max(w2_ends))
            hidden = int(call["hidden_size"])
            local_intermediate = int(call["local_intermediate_size"])
            top_k = int(call["top_k"])
            w13_bytes = top_k * 2 * local_intermediate * hidden * 4
            w2_bytes = top_k * hidden * local_intermediate * 4
            sample = {
                "layer_index": call.get("layer_index"),
                "call_index": call.get("call_index"),
                "node": node,
                "workers": len(rows),
                "worker_start_skew_ms": _duration_ms(min(starts), max(starts)),
                "w13_activation_makespan_ms": w13_ms,
                "node_barrier_wait_max_ms": max(
                    _duration_ms(
                        value(row, "node_barrier_enter_ns"),
                        value(row, "node_barrier_exit_ns"),
                    )
                    for row in rows
                ),
                "w2_makespan_ms": w2_ms,
                "global_barrier_wait_max_ms": max(
                    _duration_ms(
                        value(row, "global_barrier_enter_ns"),
                        value(row, "global_barrier_exit_ns"),
                    )
                    for row in rows
                ),
                "worker_lifetime_max_ms": _duration_ms(min(starts), max(done)),
                "w13_effective_gbps": w13_bytes / w13_ms / 1_000_000
                if w13_ms
                else None,
                "w2_effective_gbps": w2_bytes / w2_ms / 1_000_000
                if w2_ms
                else None,
            }
            samples_by_node[node].append(sample)
            call_node_summaries.append(sample)

        call_summaries.append(
            {
                "layer_index": call.get("layer_index"),
                "call_index": call.get("call_index"),
                "makespan_ms": _duration_ms(
                    min(value(row, "worker_start_ns") for row in call["rows"]),
                    max(value(row, "worker_done_ns") for row in call["rows"]),
                ),
                "nodes": call_node_summaries,
            }
        )
        for row in call["rows"]:
            logical_node = value(row, "node")
            node_ids = call.get("node_ids") or []
            node = (
                int(node_ids[logical_node])
                if 0 <= logical_node < len(node_ids)
                else logical_node
            )
            cpu_id = value(row, "cpu_id")
            if (node, cpu_id) not in seen_threads:
                events.append(
                    {
                        "name": "thread_name",
                        "ph": "M",
                        "pid": node,
                        "tid": cpu_id,
                        "args": {"name": f"CPU{cpu_id}/NUMA{node}"},
                    }
                )
                seen_threads.add((node, cpu_id))
            args = {
                "layer_index": call.get("layer_index"),
                "call_index": call.get("call_index"),
                "local_rank": value(row, "local_rank"),
            }
            add_event(
                "W13 + SiLU",
                row,
                node,
                "worker_start_ns",
                "node_barrier_enter_ns",
                args,
            )
            add_event(
                "node barrier",
                row,
                node,
                "node_barrier_enter_ns",
                "node_barrier_exit_ns",
                args,
            )
            add_event(
                "W2",
                row,
                node,
                "w2_begin_ns",
                "global_barrier_enter_ns",
                args,
            )
            add_event(
                "global barrier",
                row,
                node,
                "global_barrier_enter_ns",
                "global_barrier_exit_ns",
                args,
            )
            add_event(
                "reduction",
                row,
                node,
                "reduction_begin_ns",
                "reduction_end_ns",
                args,
            )

    metric_names = (
        "worker_start_skew_ms",
        "w13_activation_makespan_ms",
        "node_barrier_wait_max_ms",
        "w2_makespan_ms",
        "global_barrier_wait_max_ms",
        "worker_lifetime_max_ms",
        "w13_effective_gbps",
        "w2_effective_gbps",
    )
    node_summaries = []
    for node, samples in sorted(samples_by_node.items()):
        summary: dict[str, Any] = {
            "node": node,
            "samples": len(samples),
            "workers": sorted({sample["workers"] for sample in samples}),
        }
        for name in metric_names:
            values = [sample[name] for sample in samples if sample[name] is not None]
            summary[name] = {
                "p50": _percentile(values, 0.50),
                "p95": _percentile(values, 0.95),
                "max": max(values) if values else None,
            }
        node_summaries.append(summary)
    slowest_calls = sorted(
        call_summaries, key=lambda item: item["makespan_ms"], reverse=True
    )[:20]
    return (
        {"traceEvents": events, "displayTimeUnit": "ms"},
        {
            "schema_version": 1,
            "call_count": len(call_summaries),
            "node_summaries": node_summaries,
            "slowest_calls": slowest_calls,
        },
    )


def render_worker_trace_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# CPU MoE worker timeline summary",
        "",
        f"- Traced Decode layer calls: {summary['call_count']}",
        "- Times are software timestamps from persistent C++ workers.",
        "- Effective GB/s is logical FP32 expert-weight bytes divided by the "
        "node stage makespan; it is not a DDR PMU counter.",
        "",
        "| NUMA | samples | workers | W13+SiLU p50 ms | W2 p50 ms | "
        "node barrier p95 ms | global barrier p95 ms | W13 p50 GB/s | "
        "W2 p50 GB/s |",
        "|---:|---:|:---|---:|---:|---:|---:|---:|---:|",
    ]

    def fmt(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.3f}"

    for node in summary["node_summaries"]:
        lines.append(
            "| {node} | {samples} | {workers} | {w13} | {w2} | {node_wait} | "
            "{global_wait} | {w13_bw} | {w2_bw} |".format(
                node=node["node"],
                samples=node["samples"],
                workers=",".join(str(value) for value in node["workers"]),
                w13=fmt(node["w13_activation_makespan_ms"]["p50"]),
                w2=fmt(node["w2_makespan_ms"]["p50"]),
                node_wait=fmt(node["node_barrier_wait_max_ms"]["p95"]),
                global_wait=fmt(node["global_barrier_wait_max_ms"]["p95"]),
                w13_bw=fmt(node["w13_effective_gbps"]["p50"]),
                w2_bw=fmt(node["w2_effective_gbps"]["p50"]),
            )
        )
    lines.extend(
        [
            "",
            "## Slowest layer calls",
            "",
            "| layer | call | makespan ms | slowest NUMA | slowest node ms |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for call in summary["slowest_calls"]:
        slowest_node = max(
            call["nodes"], key=lambda item: item["worker_lifetime_max_ms"]
        )
        lines.append(
            f"| {call['layer_index']} | {call['call_index']} | "
            f"{call['makespan_ms']:.3f} | {slowest_node['node']} | "
            f"{slowest_node['worker_lifetime_max_ms']:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_worker_trace_outputs(
    output_dir: Path, backend_metrics: dict[str, Any]
) -> dict[str, Any]:
    chrome_trace, summary = build_worker_trace_report(backend_metrics)
    (output_dir / "cpu_worker_trace.json").write_text(
        json.dumps(chrome_trace, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    (output_dir / "cpu_worker_trace_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "cpu_worker_trace_summary.md").write_text(
        render_worker_trace_markdown(summary), encoding="utf-8"
    )
    return summary

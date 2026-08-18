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
        "w2_end_ns",
        "node_completion_publish_ns",
        "reduction_begin_ns",
        "reduction_end_ns",
        "worker_done_ns",
        "output_ready_return_ns",
        "linux_tid",
        "worker_start_thread_cpu_ns",
        "node_barrier_enter_thread_cpu_ns",
        "node_barrier_exit_thread_cpu_ns",
        "w2_begin_thread_cpu_ns",
        "w2_end_thread_cpu_ns",
        "worker_done_thread_cpu_ns",
        "worker_start_voluntary_context_switches",
        "worker_start_involuntary_context_switches",
        "worker_done_voluntary_context_switches",
        "worker_done_involuntary_context_switches",
        "dispatch_ns",
        "was_parked_at_dispatch",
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
            "schema_version": 3,
            "call_count": 0,
            "node_summaries": [],
            "worker_threads": [],
            "slowest_calls": [],
        }
    for row in all_rows:
        dispatch_ns = int(row[field_index["dispatch_ns"]])
        worker_start_ns = int(row[field_index["worker_start_ns"]])
        linux_tid = int(row[field_index["linux_tid"]])
        parked = int(row[field_index["was_parked_at_dispatch"]])
        if dispatch_ns < 0 or dispatch_ns > worker_start_ns:
            raise ValueError(
                "CPU MoE worker dispatch timestamp must precede worker start"
            )
        if linux_tid <= 0:
            raise ValueError("CPU MoE worker trace has an invalid Linux TID")
        if parked not in (0, 1):
            raise ValueError(
                "CPU MoE worker parked-at-dispatch flag must be zero or one"
            )
    origin_ns = min(row[field_index["dispatch_ns"]] for row in all_rows)

    events: list[dict[str, Any]] = []
    seen_threads: set[tuple[int, int]] = set()
    samples_by_node: dict[int, list[dict[str, Any]]] = defaultdict(list)
    samples_by_tid: dict[int, list[dict[str, Any]]] = defaultdict(list)
    call_summaries: list[dict[str, Any]] = []

    def value(row: list[int], name: str) -> int:
        return int(row[field_index[name]])

    def interval(
        row: list[int],
        wall_start_name: str,
        wall_end_name: str,
        cpu_start_name: str,
        cpu_end_name: str,
    ) -> dict[str, float]:
        wall_ms = _duration_ms(
            value(row, wall_start_name), value(row, wall_end_name)
        )
        thread_cpu_ms = _duration_ms(
            value(row, cpu_start_name), value(row, cpu_end_name)
        )
        return {
            "wall_ms": wall_ms,
            "thread_cpu_ms": thread_cpu_ms,
            "off_cpu_ms": max(0.0, wall_ms - thread_cpu_ms),
        }

    def add_event(
        name: str,
        row: list[int],
        node: int,
        start_name: str,
        end_name: str,
        args: dict[str, Any],
        cpu_start_name: str | None = None,
        cpu_end_name: str | None = None,
    ) -> None:
        start_ns = value(row, start_name)
        end_ns = value(row, end_name)
        if start_ns < 0 or end_ns < start_ns:
            return
        event_args = dict(args)
        if cpu_start_name is not None and cpu_end_name is not None:
            stage = interval(
                row,
                start_name,
                end_name,
                cpu_start_name,
                cpu_end_name,
            )
            event_args.update(
                {
                    "thread_cpu_ms": stage["thread_cpu_ms"],
                    "off_cpu_estimate_ms": stage["off_cpu_ms"],
                }
            )
        events.append(
            {
                "name": name,
                "cat": "cpu_moe",
                "ph": "X",
                "pid": node,
                "tid": value(row, "linux_tid"),
                "ts": (start_ns - origin_ns) / 1_000,
                "dur": (end_ns - start_ns) / 1_000,
                "args": event_args,
            }
        )

    def add_instant_event(
        name: str,
        row: list[int],
        node: int,
        timestamp_name: str,
        args: dict[str, Any],
    ) -> None:
        timestamp_ns = value(row, timestamp_name)
        if timestamp_ns < 0:
            return
        events.append(
            {
                "name": name,
                "cat": "cpu_moe",
                "ph": "i",
                "s": "t",
                "pid": node,
                "tid": value(row, "linux_tid"),
                "ts": (timestamp_ns - origin_ns) / 1_000,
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
            w2_ends = [value(row, "w2_end_ns") for row in rows]
            completion_publishes = [
                value(row, "node_completion_publish_ns")
                for row in rows
                if value(row, "node_completion_publish_ns") >= 0
            ]
            done = [value(row, "worker_done_ns") for row in rows]
            dispatch_delays = [
                _duration_ms(
                    value(row, "dispatch_ns"), value(row, "worker_start_ns")
                )
                for row in rows
            ]
            parked_workers = sum(
                value(row, "was_parked_at_dispatch") for row in rows
            )
            w13_intervals = [
                interval(
                    row,
                    "worker_start_ns",
                    "node_barrier_enter_ns",
                    "worker_start_thread_cpu_ns",
                    "node_barrier_enter_thread_cpu_ns",
                )
                for row in rows
            ]
            barrier_intervals = [
                interval(
                    row,
                    "node_barrier_enter_ns",
                    "node_barrier_exit_ns",
                    "node_barrier_enter_thread_cpu_ns",
                    "node_barrier_exit_thread_cpu_ns",
                )
                for row in rows
            ]
            w2_intervals = [
                interval(
                    row,
                    "w2_begin_ns",
                    "w2_end_ns",
                    "w2_begin_thread_cpu_ns",
                    "w2_end_thread_cpu_ns",
                )
                for row in rows
            ]
            worker_intervals = [
                interval(
                    row,
                    "worker_start_ns",
                    "worker_done_ns",
                    "worker_start_thread_cpu_ns",
                    "worker_done_thread_cpu_ns",
                )
                for row in rows
            ]
            voluntary_switches = [
                max(
                    0,
                    value(row, "worker_done_voluntary_context_switches")
                    - value(row, "worker_start_voluntary_context_switches"),
                )
                for row in rows
            ]
            involuntary_switches = [
                max(
                    0,
                    value(row, "worker_done_involuntary_context_switches")
                    - value(row, "worker_start_involuntary_context_switches"),
                )
                for row in rows
            ]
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
                "dispatch_delay_max_ms": max(dispatch_delays),
                "parked_worker_fraction": parked_workers / len(rows),
                "w13_activation_makespan_ms": w13_ms,
                "node_barrier_wait_max_ms": max(
                    _duration_ms(
                        value(row, "node_barrier_enter_ns"),
                        value(row, "node_barrier_exit_ns"),
                    )
                    for row in rows
                ),
                "w2_makespan_ms": w2_ms,
                "node_completion_publish_lag_ms": (
                    _duration_ms(max(w2_ends), max(completion_publishes))
                    if completion_publishes
                    else None
                ),
                "worker_lifetime_max_ms": _duration_ms(min(starts), max(done)),
                "w13_offcpu_max_ms": max(
                    item["off_cpu_ms"] for item in w13_intervals
                ),
                "node_barrier_offcpu_max_ms": max(
                    item["off_cpu_ms"] for item in barrier_intervals
                ),
                "w2_offcpu_max_ms": max(
                    item["off_cpu_ms"] for item in w2_intervals
                ),
                "worker_lifetime_offcpu_max_ms": max(
                    item["off_cpu_ms"] for item in worker_intervals
                ),
                "voluntary_context_switches_max": max(voluntary_switches),
                "involuntary_context_switches_max": max(
                    involuntary_switches
                ),
                "w13_effective_gbps": w13_bytes / w13_ms / 1_000_000
                if w13_ms
                else None,
                "w2_effective_gbps": w2_bytes / w2_ms / 1_000_000
                if w2_ms
                else None,
            }
            samples_by_node[node].append(sample)
            call_node_summaries.append(sample)
            for row, w13_stage, barrier_stage, w2_stage, worker_stage in zip(
                rows,
                w13_intervals,
                barrier_intervals,
                w2_intervals,
                worker_intervals,
                strict=True,
            ):
                linux_tid = value(row, "linux_tid")
                samples_by_tid[linux_tid].append(
                    {
                        "linux_tid": linux_tid,
                        "node": node,
                        "local_rank": value(row, "local_rank"),
                        "cpu_id": value(row, "cpu_id"),
                        "dispatch_delay_ms": _duration_ms(
                            value(row, "dispatch_ns"),
                            value(row, "worker_start_ns"),
                        ),
                        "was_parked_at_dispatch": value(
                            row, "was_parked_at_dispatch"
                        ),
                        "w13_offcpu_ms": w13_stage["off_cpu_ms"],
                        "node_barrier_offcpu_ms": barrier_stage["off_cpu_ms"],
                        "w2_offcpu_ms": w2_stage["off_cpu_ms"],
                        "worker_lifetime_offcpu_ms": worker_stage["off_cpu_ms"],
                        "voluntary_context_switches": max(
                            0,
                            value(
                                row,
                                "worker_done_voluntary_context_switches",
                            )
                            - value(
                                row,
                                "worker_start_voluntary_context_switches",
                            ),
                        ),
                        "involuntary_context_switches": max(
                            0,
                            value(
                                row,
                                "worker_done_involuntary_context_switches",
                            )
                            - value(
                                row,
                                "worker_start_involuntary_context_switches",
                            ),
                        ),
                    }
                )

        reduction_begins = [
            value(row, "reduction_begin_ns")
            for row in call["rows"]
            if value(row, "reduction_begin_ns") >= 0
        ]
        reduction_ends = [
            value(row, "reduction_end_ns")
            for row in call["rows"]
            if value(row, "reduction_end_ns") >= 0
        ]
        output_ready_returns = [
            value(row, "output_ready_return_ns")
            for row in call["rows"]
            if value(row, "output_ready_return_ns") >= 0
        ]
        if not output_ready_returns:
            raise ValueError(
                "CPU MoE worker trace has no output-ready return timestamp"
            )
        last_w2_end = max(value(row, "w2_end_ns") for row in call["rows"])
        output_ready_ns = max(output_ready_returns)
        call_summaries.append(
            {
                "layer_index": call.get("layer_index"),
                "call_index": call.get("call_index"),
                "makespan_ms": _duration_ms(
                    min(value(row, "worker_start_ns") for row in call["rows"]),
                    output_ready_ns,
                ),
                "output_ready_lag_ms": _duration_ms(
                    last_w2_end, output_ready_ns
                ),
                "reduction_ms": (
                    _duration_ms(min(reduction_begins), max(reduction_ends))
                    if reduction_begins and reduction_ends
                    else None
                ),
                "max_worker_offcpu_ms": max(
                    node["worker_lifetime_offcpu_max_ms"]
                    for node in call_node_summaries
                ),
                "max_dispatch_delay_ms": max(
                    node["dispatch_delay_max_ms"]
                    for node in call_node_summaries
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
            linux_tid = value(row, "linux_tid")
            if (node, linux_tid) not in seen_threads:
                events.append(
                    {
                        "name": "thread_name",
                        "ph": "M",
                        "pid": node,
                        "tid": linux_tid,
                        "args": {
                            "name": (
                                f"TID{linux_tid}/CPU{cpu_id}/NUMA{node}"
                            )
                        },
                    }
                )
                seen_threads.add((node, linux_tid))
            args = {
                "layer_index": call.get("layer_index"),
                "call_index": call.get("call_index"),
                "local_rank": value(row, "local_rank"),
                "linux_tid": linux_tid,
                "cpu_id": cpu_id,
            }
            add_event(
                "dispatch to callback",
                row,
                node,
                "dispatch_ns",
                "worker_start_ns",
                args,
            )
            add_event(
                "W13 + SiLU",
                row,
                node,
                "worker_start_ns",
                "node_barrier_enter_ns",
                args,
                "worker_start_thread_cpu_ns",
                "node_barrier_enter_thread_cpu_ns",
            )
            add_event(
                "node barrier",
                row,
                node,
                "node_barrier_enter_ns",
                "node_barrier_exit_ns",
                args,
                "node_barrier_enter_thread_cpu_ns",
                "node_barrier_exit_thread_cpu_ns",
            )
            add_event(
                "W2",
                row,
                node,
                "w2_begin_ns",
                "w2_end_ns",
                args,
                "w2_begin_thread_cpu_ns",
                "w2_end_thread_cpu_ns",
            )
            add_instant_event(
                "node completion",
                row,
                node,
                "node_completion_publish_ns",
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
            add_instant_event(
                "output ready",
                row,
                node,
                "output_ready_return_ns",
                args,
            )

    metric_names = (
        "worker_start_skew_ms",
        "dispatch_delay_max_ms",
        "parked_worker_fraction",
        "w13_activation_makespan_ms",
        "node_barrier_wait_max_ms",
        "w2_makespan_ms",
        "node_completion_publish_lag_ms",
        "worker_lifetime_max_ms",
        "w13_offcpu_max_ms",
        "node_barrier_offcpu_max_ms",
        "w2_offcpu_max_ms",
        "worker_lifetime_offcpu_max_ms",
        "voluntary_context_switches_max",
        "involuntary_context_switches_max",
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
    worker_threads = []
    worker_metric_names = (
        "dispatch_delay_ms",
        "w13_offcpu_ms",
        "node_barrier_offcpu_ms",
        "w2_offcpu_ms",
        "worker_lifetime_offcpu_ms",
        "voluntary_context_switches",
        "involuntary_context_switches",
    )
    for linux_tid, samples in samples_by_tid.items():
        first = samples[0]
        summary = {
            "linux_tid": linux_tid,
            "node": first["node"],
            "local_rank": first["local_rank"],
            "cpu_id": first["cpu_id"],
            "samples": len(samples),
        }
        for name in worker_metric_names:
            values = [float(sample[name]) for sample in samples]
            summary[name] = {
                "p50": _percentile(values, 0.50),
                "p95": _percentile(values, 0.95),
                "max": max(values),
            }
        summary["parked_at_dispatch_fraction"] = sum(
            int(sample["was_parked_at_dispatch"]) for sample in samples
        ) / len(samples)
        worker_threads.append(summary)
    worker_threads.sort(
        key=lambda item: item["worker_lifetime_offcpu_ms"]["p95"] or 0.0,
        reverse=True,
    )
    slowest_calls = sorted(
        call_summaries, key=lambda item: item["makespan_ms"], reverse=True
    )[:20]
    return (
        {"traceEvents": events, "displayTimeUnit": "ms"},
        {
            "schema_version": 3,
            "call_count": len(call_summaries),
            "node_summaries": node_summaries,
            "worker_threads": worker_threads,
            "slowest_calls": slowest_calls,
        },
    )


def render_worker_trace_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# CPU MoE worker timeline summary",
        "",
        f"- Traced Decode layer calls: {summary['call_count']}",
        "- Times are software timestamps from persistent C++ workers.",
        "- Off-CPU estimate is wall time minus Linux per-thread CPU time. It "
        "covers time descheduled or blocked, but does not identify the "
        "competing thread.",
        "- Context-switch counts are per-thread getrusage deltas for each "
        "Decode layer call.",
        "- Effective GB/s is logical FP32 expert-weight bytes divided by the "
        "node stage makespan; it is not a DDR PMU counter.",
        "",
        "| NUMA | samples | workers | W13+SiLU p50 ms | W2 p50 ms | "
        "node barrier p95 ms | completion publish p95 ms | W13 p50 GB/s | "
        "W2 p50 GB/s |",
        "|---:|---:|:---|---:|---:|---:|---:|---:|---:|",
    ]

    def fmt(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.3f}"

    for node in summary["node_summaries"]:
        lines.append(
            "| {node} | {samples} | {workers} | {w13} | {w2} | {node_wait} | "
            "{publish_lag} | {w13_bw} | {w2_bw} |".format(
                node=node["node"],
                samples=node["samples"],
                workers=",".join(str(value) for value in node["workers"]),
                w13=fmt(node["w13_activation_makespan_ms"]["p50"]),
                w2=fmt(node["w2_makespan_ms"]["p50"]),
                node_wait=fmt(node["node_barrier_wait_max_ms"]["p95"]),
                publish_lag=fmt(
                    node["node_completion_publish_lag_ms"]["p95"]
                ),
                w13_bw=fmt(node["w13_effective_gbps"]["p50"]),
                w2_bw=fmt(node["w2_effective_gbps"]["p50"]),
            )
        )
    lines.extend(
        [
            "",
            "## Scheduler delay by NUMA",
            "",
            "Each value is the distribution of the worst active worker in "
            "that NUMA node for one Decode layer call.",
            "",
            "| NUMA | dispatch max p50/p95 ms | parked p50 % | "
            "W13 off-CPU p50/p95 ms | barrier off-CPU p50/p95 ms | "
            "W2 off-CPU p50/p95 ms | lifetime off-CPU p50/p95 ms | "
            "voluntary CS p95 | involuntary CS p95 |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for node in summary["node_summaries"]:
        lines.append(
            "| {node} | {dispatch_p50}/{dispatch_p95} | {parked} | "
            "{w13_p50}/{w13_p95} | "
            "{barrier_p50}/{barrier_p95} | {w2_p50}/{w2_p95} | "
            "{life_p50}/{life_p95} | {voluntary} | {involuntary} |".format(
                node=node["node"],
                dispatch_p50=fmt(node["dispatch_delay_max_ms"]["p50"]),
                dispatch_p95=fmt(node["dispatch_delay_max_ms"]["p95"]),
                parked=fmt(
                    100.0 * node["parked_worker_fraction"]["p50"]
                ),
                w13_p50=fmt(node["w13_offcpu_max_ms"]["p50"]),
                w13_p95=fmt(node["w13_offcpu_max_ms"]["p95"]),
                barrier_p50=fmt(
                    node["node_barrier_offcpu_max_ms"]["p50"]
                ),
                barrier_p95=fmt(
                    node["node_barrier_offcpu_max_ms"]["p95"]
                ),
                w2_p50=fmt(node["w2_offcpu_max_ms"]["p50"]),
                w2_p95=fmt(node["w2_offcpu_max_ms"]["p95"]),
                life_p50=fmt(
                    node["worker_lifetime_offcpu_max_ms"]["p50"]
                ),
                life_p95=fmt(
                    node["worker_lifetime_offcpu_max_ms"]["p95"]
                ),
                voluntary=fmt(
                    node["voluntary_context_switches_max"]["p95"]
                ),
                involuntary=fmt(
                    node["involuntary_context_switches_max"]["p95"]
                ),
            )
        )
    lines.extend(
        [
            "",
            "## Worker threads with the largest scheduling delay",
            "",
            "| Linux TID | CPU | NUMA | rank | samples | lifetime off-CPU "
            "p50/p95/max ms | dispatch p95 ms | parked % | W13 p95 ms | "
            "barrier p95 ms | W2 p95 ms | "
            "voluntary/involuntary CS p95 |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for worker in summary["worker_threads"][:16]:
        lifetime = worker["worker_lifetime_offcpu_ms"]
        lines.append(
            f"| {worker['linux_tid']} | {worker['cpu_id']} | "
            f"{worker['node']} | {worker['local_rank']} | "
            f"{worker['samples']} | {fmt(lifetime['p50'])}/"
            f"{fmt(lifetime['p95'])}/{fmt(lifetime['max'])} | "
            f"{fmt(worker['dispatch_delay_ms']['p95'])} | "
            f"{100.0 * worker['parked_at_dispatch_fraction']:.1f} | "
            f"{fmt(worker['w13_offcpu_ms']['p95'])} | "
            f"{fmt(worker['node_barrier_offcpu_ms']['p95'])} | "
            f"{fmt(worker['w2_offcpu_ms']['p95'])} | "
            f"{fmt(worker['voluntary_context_switches']['p95'])}/"
            f"{fmt(worker['involuntary_context_switches']['p95'])} |"
        )
    lines.extend(
        [
            "",
            "## Slowest layer calls",
            "",
            "| layer | call | makespan ms | output-ready lag ms | "
            "reduction ms | max dispatch ms | max worker off-CPU ms | "
            "slowest NUMA | "
            "slowest node ms |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for call in summary["slowest_calls"]:
        slowest_node = max(
            call["nodes"], key=lambda item: item["worker_lifetime_max_ms"]
        )
        lines.append(
            f"| {call['layer_index']} | {call['call_index']} | "
            f"{call['makespan_ms']:.3f} | "
            f"{fmt(call['output_ready_lag_ms'])} | "
            f"{fmt(call['reduction_ms'])} | "
            f"{fmt(call['max_dispatch_delay_ms'])} | "
            f"{fmt(call['max_worker_offcpu_ms'])} | "
            f"{slowest_node['node']} | "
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

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from __future__ import annotations

import math
from statistics import mean, median
from typing import Any, Sequence

BUCKET_LABELS = {
    "multi_token_forward": "prefill",
    "single_token_forward": "decode",
}
OUTER_PHASES = ("d2h", "cpu", "h2d")


def build_profile_summary(
    request: dict[str, Any],
    phase_metrics: dict[str, Any],
    backend_metrics: dict[str, Any],
    runtime: dict[str, Any],
) -> dict[str, Any]:
    phase_layers = phase_metrics.get("layers", [])
    backend_layers = backend_metrics.get("layers", [])
    if not phase_metrics.get("enabled") or not backend_metrics.get("enabled"):
        raise ValueError("CPU profile metrics are not enabled")
    if not phase_layers or len(phase_layers) != len(backend_layers):
        raise ValueError("CPU phase and backend metrics must contain matching layers")
    for phase_layer, backend_layer in zip(phase_layers, backend_layers):
        if phase_layer["layer_index"] != backend_layer["layer_index"]:
            raise ValueError("CPU phase and backend metric layer order differs")

    buckets = {
        label: _summarize_bucket(bucket_name, phase_layers, backend_layers)
        for bucket_name, label in BUCKET_LABELS.items()
    }
    moe_total_ms = sum(bucket["outer_phases"]["moe_total"]["total_ms"] for bucket in buckets.values())
    request_wall_ms = float(request["wall_seconds"]) * 1000
    return {
        "schema_version": 1,
        "request": request,
        "runtime": runtime,
        "buckets": buckets,
        "request_accounting": {
            "request_wall_ms": request_wall_ms,
            "moe_total_ms": moe_total_ms,
            "moe_share_percent": _percentage(moe_total_ms, request_wall_ms),
            "non_moe_or_unattributed_ms": request_wall_ms - moe_total_ms,
        },
    }


def render_profile_markdown(summary: dict[str, Any]) -> str:
    request = summary["request"]
    runtime = summary["runtime"]
    expert_tensors = runtime.get("expert_tensors") or {}
    process_status = runtime.get("process_status") or {}
    lines = [
        "# CPU MoE HPC Profile",
        "",
        "## Workload and runtime",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Input tokens | {request['input_tokens']} |",
        f"| Output tokens | {request['output_tokens']} |",
        f"| Request wall | {_format_ms(request['wall_seconds'] * 1000)} |",
        f"| TTFT | {_format_optional_seconds(request.get('ttft_seconds'))} |",
        f"| Mean ITL | {_format_optional_seconds(request.get('mean_itl_seconds'))} |",
        f"| Decode tokens/s | {_format_optional(request.get('decode_tokens_per_second'))} |",
        f"| PyTorch threads | {runtime.get('torch_num_threads')} |",
        f"| PyTorch interop threads | {runtime.get('torch_num_interop_threads')} |",
        f"| Worker CPU affinity size | {len(runtime.get('cpu_affinity') or [])} |",
        f"| Worker CPUs allowed | `{process_status.get('Cpus_allowed_list')}` |",
        f"| Worker NUMA nodes allowed | `{process_status.get('Mems_allowed_list')}` |",
        f"| Worker threads | {process_status.get('Threads')} |",
        f"| Worker RSS / HWM | `{process_status.get('VmRSS')}` / `{process_status.get('VmHWM')}` |",
        f"| MoE layers | {runtime.get('layer_count')} |",
        f"| Backend | {expert_tensors.get('backend')} |",
        "| Experts / logical range | "
        f"{expert_tensors.get('num_experts')} / `{expert_tensors.get('expert_id_range')}` |",
        "| Top-K / resident NPU experts | "
        f"{expert_tensors.get('top_k')} / {expert_tensors.get('resident_npu_experts')} |",
        f"| W13 | `{expert_tensors.get('w13_shape')}` |",
        f"| W2 | `{expert_tensors.get('w2_shape')}` |",
        f"| Weight dtype/device | `{expert_tensors.get('weight_dtype')}` / `{expert_tensors.get('weight_device')}` |",
        "",
        "## Request accounting",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
    ]
    accounting = summary["request_accounting"]
    lines.extend(
        (
            f"| Request wall | {_format_ms(accounting['request_wall_ms'])} |",
            f"| Summed MoE time | {_format_ms(accounting['moe_total_ms'])} |",
            f"| MoE share | {accounting['moe_share_percent']:.3f}% |",
            f"| Non-MoE/unattributed | {_format_ms(accounting['non_moe_or_unattributed_ms'])} |",
            "",
        )
    )

    for label in ("prefill", "decode"):
        bucket = summary["buckets"][label]
        lines.extend(_render_bucket(label, bucket))
    return "\n".join(lines).rstrip() + "\n"


def _summarize_bucket(
    bucket_name: str,
    phase_layers: Sequence[dict[str, Any]],
    backend_layers: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    phase_buckets = [layer["buckets"][bucket_name] for layer in phase_layers]
    backend_buckets = [layer["buckets"][bucket_name] for layer in backend_layers]
    calls = [int(bucket["calls"]) for bucket in backend_buckets]
    tokens = [int(bucket["tokens"]) for bucket in backend_buckets]
    active_experts = [bucket["active_experts_mean"] for bucket in backend_buckets]
    if min(calls) != max(calls):
        raise ValueError(f"{bucket_name} calls differ across layers")

    outer_totals = {
        phase: sum(bucket["timing"][phase]["total_ms"] for bucket in phase_buckets)
        for phase in (*OUTER_PHASES, "total")
    }
    outer_total_ms = outer_totals["total"]
    outer_phases = {
        phase: {
            "total_ms": outer_totals[phase],
            "percent_of_moe": _percentage(outer_totals[phase], outer_total_ms),
        }
        for phase in OUTER_PHASES
    }
    residual_ms = outer_total_ms - sum(outer_totals[phase] for phase in OUTER_PHASES)
    outer_phases["observer_and_boundary"] = {
        "total_ms": residual_ms,
        "percent_of_moe": _percentage(residual_ms, outer_total_ms),
    }
    outer_phases["moe_total"] = {"total_ms": outer_total_ms, "percent_of_moe": 100.0}

    timing_names = tuple(backend_buckets[0]["timing"])
    backend_totals = {
        name: sum(bucket["timing"][name]["total_ms"] for bucket in backend_buckets)
        for name in timing_names
    }
    backend_total_ms = backend_totals["backend_total"]
    backend_breakdown = {
        name: {
            "total_ms": value,
            "percent_of_backend": _percentage(value, backend_total_ms),
        }
        for name, value in backend_totals.items()
        if name != "backend_total"
    }
    per_layer_call_ms = [
        float(bucket["timing"]["backend_total"]["mean_ms"] or 0.0)
        for bucket in backend_buckets
    ]
    slowest_layers = sorted(
        (
            {
                "layer_index": layer["layer_index"],
                "mean_ms_per_call": float(
                    bucket["timing"]["backend_total"]["mean_ms"] or 0.0
                ),
                "active_experts_mean": bucket["active_experts_mean"],
            }
            for layer, bucket in zip(backend_layers, backend_buckets)
        ),
        key=lambda item: (-item["mean_ms_per_call"], item["layer_index"]),
    )[:5]
    calls_per_layer = calls[0]
    return {
        "bucket_name": bucket_name,
        "calls_per_layer": calls_per_layer,
        "tokens_per_layer": tokens[0] if min(tokens) == max(tokens) else None,
        "routed_slots_per_layer": backend_buckets[0]["routed_slots"],
        "active_experts_per_call": _numeric_stats(active_experts),
        "outer_phases": outer_phases,
        "backend_breakdown": backend_breakdown,
        "backend_total_ms": backend_total_ms,
        "backend_outer_gap_ms": outer_totals["cpu"] - backend_total_ms,
        "backend_ms_per_step": (
            backend_total_ms / calls_per_layer if calls_per_layer else None
        ),
        "moe_ms_per_step": outer_total_ms / calls_per_layer if calls_per_layer else None,
        "moe_steps_per_second": (
            calls_per_layer / (outer_total_ms / 1000)
            if calls_per_layer and outer_total_ms
            else None
        ),
        "per_layer_backend_ms_per_call": _numeric_stats(per_layer_call_ms),
        "slowest_layers": slowest_layers,
    }


def _render_bucket(label: str, bucket: dict[str, Any]) -> list[str]:
    title = label.capitalize()
    active = bucket["active_experts_per_call"]
    layer_stats = bucket["per_layer_backend_ms_per_call"]
    lines = [
        f"## {title}",
        "",
        "| Workload metric | Value |",
        "| --- | ---: |",
        f"| Calls per layer | {bucket['calls_per_layer']} |",
        f"| Tokens per layer | {bucket['tokens_per_layer']} |",
        f"| Routed slots per layer | {bucket['routed_slots_per_layer']} |",
        f"| Active experts/call mean | {_format_optional(active['mean'])} |",
        f"| Active experts/call min/max | {_format_optional(active['min'])} / {_format_optional(active['max'])} |",
        f"| MoE ms/step | {_format_optional(bucket['moe_ms_per_step'])} |",
        f"| Backend ms/step | {_format_optional(bucket['backend_ms_per_step'])} |",
        f"| MoE steps/s | {_format_optional(bucket['moe_steps_per_second'])} |",
        "",
        f"### {title} outer phases",
        "",
        "| Phase | Total | % of MoE |",
        "| --- | ---: | ---: |",
    ]
    for name, values in bucket["outer_phases"].items():
        lines.append(
            f"| `{name}` | {_format_ms(values['total_ms'])} | {values['percent_of_moe']:.3f}% |"
        )
    lines.extend(
        (
            "",
            f"### {title} torch_reference breakdown",
            "",
            f"Detailed backend total: {_format_ms(bucket['backend_total_ms'])}; "
            f"outer-call gap: {_format_ms(bucket['backend_outer_gap_ms'])}.",
            "",
            "| Operation | Total | % of backend |",
            "| --- | ---: | ---: |",
        )
    )
    for name, values in bucket["backend_breakdown"].items():
        lines.append(
            f"| `{name}` | {_format_ms(values['total_ms'])} | {values['percent_of_backend']:.3f}% |"
        )
    lines.extend(
        (
            "",
            f"### {title} layer distribution",
            "",
            "| Statistic | Backend ms/call |",
            "| --- | ---: |",
            f"| Min | {layer_stats['min']:.3f} |",
            f"| Mean | {layer_stats['mean']:.3f} |",
            f"| P50 | {layer_stats['p50']:.3f} |",
            f"| P95 | {layer_stats['p95']:.3f} |",
            f"| Max | {layer_stats['max']:.3f} |",
            "",
            "Slowest layers:",
            "",
            "| Layer | Backend ms/call | Active experts/call |",
            "| ---: | ---: | ---: |",
        )
    )
    for item in bucket["slowest_layers"]:
        lines.append(
            f"| {item['layer_index']} | {item['mean_ms_per_call']:.3f} | "
            f"{_format_optional(item['active_experts_mean'])} |"
        )
    lines.append("")
    return lines


def _numeric_stats(values: Sequence[float | int | None]) -> dict[str, float | None]:
    present = [float(value) for value in values if value is not None]
    if not present:
        return {"min": None, "mean": None, "p50": None, "p95": None, "max": None}
    ordered = sorted(present)
    return {
        "min": ordered[0],
        "mean": mean(ordered),
        "p50": median(ordered),
        "p95": _percentile(ordered, 0.95),
        "max": ordered[-1],
    }


def _percentile(ordered: Sequence[float], fraction: float) -> float:
    if not ordered:
        raise ValueError("percentile requires at least one value")
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _percentage(value: float, total: float) -> float:
    return value / total * 100 if total else 0.0


def _format_ms(value: float) -> str:
    return f"{value:.3f} ms" if abs(value) < 1000 else f"{value / 1000:.3f} s"


def _format_optional(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _format_optional_seconds(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f} s"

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


def build_latency_only_comparison(
    requests: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize total performance without enabling CPU MoE observers."""
    if not requests:
        raise ValueError("Latency-only comparison requires at least one request")

    def summarize(name: str) -> dict[str, float | None]:
        values = [
            float(request[name])
            for request in requests
            if request.get(name) is not None
        ]
        if not values:
            return {"mean": None, "median": None, "min": None, "max": None}
        return {
            "mean": mean(values),
            "median": median(values),
            "min": min(values),
            "max": max(values),
        }

    return {
        "schema_version": 1,
        "profile_mode": "off",
        "repeat_count": len(requests),
        "wall_seconds": summarize("wall_seconds"),
        "ttft_seconds": summarize("ttft_seconds"),
        "mean_itl_seconds": summarize("mean_itl_seconds"),
        "decode_tokens_per_second": summarize("decode_tokens_per_second"),
        "runs": list(requests),
    }


def render_latency_only_markdown(comparison: dict[str, Any]) -> str:
    """Render observer-free request metrics for eager/compile comparison."""
    lines = [
        "# CPU MoE Observer-free Performance",
        "",
        "CPU MoE phase, backend, worker, scheduler, and NUMA-page profiling "
        "were disabled for these measurements.",
        "",
        "| Run | Request | TTFT | Mean ITL | Decode tok/s |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for request in comparison["runs"]:
        ttft = request.get("ttft_seconds")
        itl = request.get("mean_itl_seconds")
        throughput = request.get("decode_tokens_per_second")
        ttft_text = "n/a" if ttft is None else f"{ttft:.3f} s"
        itl_text = "n/a" if itl is None else f"{itl:.3f} s"
        throughput_text = "n/a" if throughput is None else f"{throughput:.3f}"
        lines.append(
            f"| {request['run_index']} | {request['wall_seconds']:.3f} s | "
            f"{ttft_text} | {itl_text} | {throughput_text} |"
        )
    lines.extend(
        (
            "",
            "## Aggregate",
            "",
            "| Metric | Mean | Median | Min | Max |",
            "| --- | ---: | ---: | ---: | ---: |",
        )
    )
    for key, label, unit in (
        ("wall_seconds", "Request", "s"),
        ("ttft_seconds", "TTFT", "s"),
        ("mean_itl_seconds", "Mean ITL", "s"),
        ("decode_tokens_per_second", "Decode throughput", "tok/s"),
    ):
        values = comparison[key]
        rendered = [
            "n/a" if values[name] is None else f"{values[name]:.3f} {unit}"
            for name in ("mean", "median", "min", "max")
        ]
        lines.append(f"| {label} | {' | '.join(rendered)} |")
    return "\n".join(lines).rstrip() + "\n"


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
    expert_tensors = runtime.get("expert_tensors") or {}
    hidden_size = expert_tensors.get("hidden_size")
    intermediate_size = expert_tensors.get("intermediate_size")
    if hidden_size is not None and intermediate_size is not None:
        for bucket in buckets.values():
            bucket["estimated_kernel"] = _estimate_kernel_rates(
                bucket, int(hidden_size), int(intermediate_size)
            )
    moe_total_ms = sum(
        bucket["outer_phases"]["moe_total"]["total_ms"]
        for bucket in buckets.values()
    )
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
    worker_affinity = runtime.get("cpu_moe_worker_affinity") or {}
    lines = [
        "# CPU MoE HPC Profile",
        "",
        "## Workload and runtime",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Execution mode | {request.get('execution_mode', 'eager')} |",
        f"| Profile mode | {request.get('profile_mode', 'detailed')} |",
        f"| Profile scope | {request.get('profile_scope', 'cpu_moe')} |",
        f"| Input tokens | {request['input_tokens']} |",
        f"| Output tokens | {request['output_tokens']} |",
        f"| Request wall | {_format_ms(request['wall_seconds'] * 1000)} |",
        f"| TTFT | {_format_optional_seconds(request.get('ttft_seconds'))} |",
        f"| Mean ITL | {_format_optional_seconds(request.get('mean_itl_seconds'))} |",
        f"| Decode tokens/s | {_format_optional(request.get('decode_tokens_per_second'))} |",
        f"| PyTorch threads | {runtime.get('torch_num_threads')} |",
        f"| PyTorch interop threads | {runtime.get('torch_num_interop_threads')} |",
        f"| EngineCore CPU affinity size | {len(runtime.get('cpu_affinity') or [])} |",
        f"| EngineCore CPUs allowed | `{process_status.get('Cpus_allowed_list')}` |",
        f"| Process NUMA nodes allowed | `{process_status.get('Mems_allowed_list')}` |",
        f"| Process threads | {process_status.get('Threads')} |",
        f"| Process RSS / HWM | `{process_status.get('VmRSS')}` / `{process_status.get('VmHWM')}` |",
        f"| CPU MoE workers observed | {worker_affinity.get('worker_count')} |",
        "| CPU MoE worker CPUs allowed | "
        f"`{worker_affinity.get('allowed_cpu_union')}` |",
        "| CPU MoE affinity mismatches | "
        f"{worker_affinity.get('mismatch_count')} |",
        f"| MoE layers | {runtime.get('layer_count')} |",
        f"| Backend | {expert_tensors.get('backend')} |",
        f"| Backend threads | {expert_tensors.get('backend_threads')} |",
        "| Backend NUMA topology | "
        f"`{expert_tensors.get('backend_topology')}` |",
        "| Persistent executor | "
        f"{expert_tensors.get('persistent_executor')} |",
        "| Executor workers/nodes/binds/submissions | "
        f"`{expert_tensors.get('executor_stats')}` |",
        "| Experts / logical range | "
        f"{expert_tensors.get('num_experts')} / `{expert_tensors.get('expert_id_range')}` |",
        "| Top-K / resident NPU experts | "
        f"{expert_tensors.get('top_k')} / {expert_tensors.get('resident_npu_experts')} |",
        f"| W13 | `{expert_tensors.get('w13_shape')}` |",
        f"| W2 | `{expert_tensors.get('w2_shape')}` |",
        "| Weight dtype/device | "
        f"`{expert_tensors.get('weight_dtype')}` / "
        f"`{expert_tensors.get('weight_device')}` |",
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


def build_repeated_profile_summary(
    summaries: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    if not summaries:
        raise ValueError("Repeated CPU profile requires at least one run")
    runs = [
        _build_run_comparison(index, summary)
        for index, summary in enumerate(summaries, start=1)
    ]
    first = runs[0]
    last = runs[-1]
    requests = [summary["request"] for summary in summaries]
    execution_modes = {
        request.get("execution_mode", "eager") for request in requests
    }
    profile_scopes = {
        request.get("profile_scope", "cpu_moe") for request in requests
    }
    if len(execution_modes) != 1 or len(profile_scopes) != 1:
        raise ValueError("Repeated CPU profile runs must use one profile scope")
    change_fields = (
        "request_wall_ms",
        "ttft_ms",
        "mean_itl_ms",
        "decode_tokens_per_second",
        "prefill_backend_ms",
        "prefill_weight_cast_ms",
        "prefill_gemm_ms",
        "decode_backend_ms_per_step",
        "decode_weight_cast_ms_per_step",
        "decode_gemm_ms_per_step",
    )
    return {
        "schema_version": 1,
        "execution_mode": execution_modes.pop(),
        "profile_scope": profile_scopes.pop(),
        "repeat_count": len(runs),
        "runs": runs,
        "first_to_last_change_percent": {
            name: _change_percent(first.get(name), last.get(name))
            for name in change_fields
        },
    }


def render_repeated_profile_markdown(comparison: dict[str, Any]) -> str:
    runs = comparison["runs"]
    lines = [
        "# CPU MoE Repeated HPC Profile",
        "",
        (
            f"The same deterministic request ran {comparison['repeat_count']} times "
            "inside one engine process. Metrics were reset before every request."
        ),
        f"Execution mode: `{comparison.get('execution_mode', 'eager')}`; "
        f"profile scope: `{comparison.get('profile_scope', 'cpu_moe')}`.",
        "",
        "## Run comparison",
        "",
        "| Run | Request | TTFT | ITL | Decode tok/s | Prefill backend | "
        "Prefill cast | Prefill GEMM | Decode backend/token | Decode cast/token | "
        "Decode GEMM/token |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: |",
    ]
    for run in runs:
        lines.append(
            f"| {run['run_index']} | {_format_ms(run['request_wall_ms'])} | "
            f"{_format_optional_ms(run['ttft_ms'])} | "
            f"{_format_optional_ms(run['mean_itl_ms'])} | "
            f"{_format_optional(run['decode_tokens_per_second'])} | "
            f"{_format_optional_ms(run['prefill_backend_ms'])} | "
            f"{_format_optional_ms(run['prefill_weight_cast_ms'])} | "
            f"{_format_optional_ms(run['prefill_gemm_ms'])} | "
            f"{_format_optional_ms(run['decode_backend_ms_per_step'])} | "
            f"{_format_optional_ms(run['decode_weight_cast_ms_per_step'])} | "
            f"{_format_optional_ms(run['decode_gemm_ms_per_step'])} |"
        )

    change = comparison["first_to_last_change_percent"]
    lines.extend(
        (
            "",
            "## First-to-last change",
            "",
            "Negative latency percentages are improvements; positive throughput "
            "percentages are improvements.",
            "",
            "| Metric | Change |",
            "| --- | ---: |",
            f"| Request wall | {_format_change(change['request_wall_ms'])} |",
            f"| TTFT | {_format_change(change['ttft_ms'])} |",
            f"| Mean ITL | {_format_change(change['mean_itl_ms'])} |",
            "| Decode tokens/s | "
            f"{_format_change(change['decode_tokens_per_second'])} |",
            f"| Prefill backend | {_format_change(change['prefill_backend_ms'])} |",
            "| Prefill cast | "
            f"{_format_change(change['prefill_weight_cast_ms'])} |",
            f"| Prefill GEMM | {_format_change(change['prefill_gemm_ms'])} |",
            "| Decode backend/token | "
            f"{_format_change(change['decode_backend_ms_per_step'])} |",
            "| Decode cast/token | "
            f"{_format_change(change['decode_weight_cast_ms_per_step'])} |",
            "| Decode GEMM/token | "
            f"{_format_change(change['decode_gemm_ms_per_step'])} |",
            "",
            "## Detailed reports",
            "",
        )
    )
    for run in runs:
        run_index = run["run_index"]
        lines.append(
            f"- [Run {run_index}](run-{run_index:02d}/cpu_profile_summary.md)"
        )
    return "\n".join(lines).rstrip() + "\n"


def _build_run_comparison(
    run_index: int, summary: dict[str, Any]
) -> dict[str, Any]:
    request = summary["request"]
    prefill = summary["buckets"]["prefill"]
    decode = summary["buckets"]["decode"]
    return {
        "run_index": run_index,
        "request_wall_ms": float(request["wall_seconds"]) * 1000,
        "ttft_ms": _seconds_to_ms(request.get("ttft_seconds")),
        "mean_itl_ms": _seconds_to_ms(request.get("mean_itl_seconds")),
        "decode_tokens_per_second": request.get("decode_tokens_per_second"),
        "prefill_backend_ms": prefill["backend_ms_per_step"],
        "prefill_weight_cast_ms": _operations_ms_per_step(
            prefill, "w13_weight_cast", "w2_weight_cast"
        ),
        "prefill_gemm_ms": _operations_ms_per_step(
            prefill, "w13_gemm", "w2_gemm"
        ),
        "decode_backend_ms_per_step": decode["backend_ms_per_step"],
        "decode_weight_cast_ms_per_step": _operations_ms_per_step(
            decode, "w13_weight_cast", "w2_weight_cast"
        ),
        "decode_gemm_ms_per_step": _operations_ms_per_step(
            decode, "w13_gemm", "w2_gemm"
        ),
    }


def _operations_ms_per_step(
    bucket: dict[str, Any], *names: str
) -> float | None:
    calls = int(bucket["calls_per_layer"])
    total = sum(bucket["backend_breakdown"][name]["total_ms"] for name in names)
    return total / calls if calls else None


def _seconds_to_ms(value: float | None) -> float | None:
    return None if value is None else float(value) * 1000


def _change_percent(first: float | None, last: float | None) -> float | None:
    if first is None or last is None or first == 0:
        return None
    return (last - first) / first * 100


def _format_optional_ms(value: float | None) -> str:
    return "n/a" if value is None else _format_ms(value)


def _format_change(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.3f}%"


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
    routing_distributions = _merge_bucket_distributions(backend_buckets)
    return {
        "bucket_name": bucket_name,
        "calls_per_layer": calls_per_layer,
        "tokens_per_layer": tokens[0] if min(tokens) == max(tokens) else None,
        "routed_slots_per_layer": backend_buckets[0]["routed_slots"],
        "tokens_per_forward": tokens[0] / calls_per_layer if calls_per_layer else None,
        "is_chunked_prefill": (
            bucket_name == "multi_token_forward" and calls_per_layer > 1
        ),
        "active_experts_per_call": _numeric_stats(active_experts),
        "routing_distributions": routing_distributions,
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
        f"| Tokens per forward | {_format_optional(bucket['tokens_per_forward'])} |",
        f"| Chunked Prefill | {bucket['is_chunked_prefill']} |",
        f"| Active experts/call mean | {_format_optional(active['mean'])} |",
        "| Active experts/call min/max | "
        f"{_format_optional(active['min'])} / {_format_optional(active['max'])} |",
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
            f"### {title} backend breakdown",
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
            f"| `{name}` | {_format_ms(values['total_ms'])} | "
            f"{values['percent_of_backend']:.3f}% |"
        )
    lines.append("")
    expert_m = bucket["routing_distributions"].get("expert_m")
    if expert_m and expert_m["count"]:
        lines.extend(
            (
                f"### {title} expert M distribution",
                "",
                "| Samples | Min | P25 | P50 | Mean | P75 | P95 | Max |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                f"| {expert_m['count']} | {_format_optional(expert_m['min'])} | "
                f"{_format_optional(expert_m['p25'])} | "
                f"{_format_optional(expert_m['p50'])} | "
                f"{_format_optional(expert_m['mean'])} | "
                f"{_format_optional(expert_m['p75'])} | "
                f"{_format_optional(expert_m['p95'])} | "
                f"{_format_optional(expert_m['max'])} |",
                "",
                f"Histogram: `{expert_m['histogram']}`",
                "",
            )
        )
    schedule_names = (
        ("node_routed_slots", "Routed slots/node"),
        ("node_active_experts", "Active experts/node"),
        ("node_max_expert_m", "Maximum expert M/node"),
        ("scheduler_team_size", "Decode team / Prefill projection shards"),
        ("scheduler_active_threads", "Active workers/node"),
        ("scheduler_waves", "Decode waves / Prefill task rounds"),
        ("node_makespan_us", "Node makespan (us)"),
        ("node_worker_tail_us", "Node worker tail (us)"),
    )
    present_schedule = [
        (name, label, bucket["routing_distributions"].get(name))
        for name, label in schedule_names
        if bucket["routing_distributions"].get(name, {}).get("count")
    ]
    if present_schedule:
        lines.extend(
            (
                f"### {title} NUMA scheduler distribution",
                "",
                "| Metric | Samples | Min | P50 | Mean | P95 | Max |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            )
        )
        for _, label, values in present_schedule:
            lines.append(
                f"| {label} | {values['count']} | "
                f"{_format_optional(values['min'])} | "
                f"{_format_optional(values['p50'])} | "
                f"{_format_optional(values['mean'])} | "
                f"{_format_optional(values['p95'])} | "
                f"{_format_optional(values['max'])} |"
            )
        lines.append("")
    estimated = bucket.get("estimated_kernel")
    if estimated and estimated["gemm_total_ms"]:
        lines.extend(
            (
                f"### {title} derived kernel rates",
                "",
                "These rates are derived from model shapes and attributed GEMM time; "
                "minimum bandwidth assumes each active expert weight is read once.",
                "",
                "| Metric | Value |",
                "| --- | ---: |",
                f"| Estimated FLOPs | {estimated['flops']:.0f} |",
                f"| Effective GFLOP/s | {estimated['gflops']:.3f} |",
                f"| Minimum weight bytes | {estimated['minimum_weight_bytes']:.0f} |",
                "| Minimum weight bandwidth | "
                f"{estimated['minimum_weight_bandwidth_gbps']:.3f} GB/s |",
                "",
            )
        )
    lines.extend(
        (
            f"### {title} layer distribution",
            "",
            "| Statistic | Backend ms/call |",
            "| --- | ---: |",
            f"| Min | {_format_optional(layer_stats['min'])} |",
            f"| Mean | {_format_optional(layer_stats['mean'])} |",
            f"| P50 | {_format_optional(layer_stats['p50'])} |",
            f"| P95 | {_format_optional(layer_stats['p95'])} |",
            f"| Max | {_format_optional(layer_stats['max'])} |",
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
        return {
            "min": None,
            "mean": None,
            "p25": None,
            "p50": None,
            "p75": None,
            "p95": None,
            "max": None,
        }
    ordered = sorted(present)
    return {
        "min": ordered[0],
        "mean": mean(ordered),
        "p25": _percentile(ordered, 0.25),
        "p50": median(ordered),
        "p75": _percentile(ordered, 0.75),
        "p95": _percentile(ordered, 0.95),
        "max": ordered[-1],
    }


def _merge_bucket_distributions(
    backend_buckets: Sequence[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    names = {
        name
        for bucket in backend_buckets
        for name in bucket.get("distributions", {})
    }
    merged: dict[str, dict[str, Any]] = {}
    for name in sorted(names):
        histogram: dict[int, int] = {}
        for bucket in backend_buckets:
            distribution = bucket.get("distributions", {}).get(name, {})
            for value, frequency in distribution.get("histogram", {}).items():
                integer = int(value)
                histogram[integer] = histogram.get(integer, 0) + int(frequency)
        values = [
            value
            for value in sorted(histogram)
            for _ in range(histogram[value])
        ]
        stats = _numeric_stats(values)
        merged[name] = {
            "count": len(values),
            "sum": sum(values),
            **stats,
            "histogram": {str(value): histogram[value] for value in sorted(histogram)},
        }
    return merged


def _estimate_kernel_rates(
    bucket: dict[str, Any], hidden_size: int, intermediate_size: int
) -> dict[str, float]:
    routed_slots = sum(
        int(distribution_value) * int(frequency)
        for distribution_value, frequency in bucket["routing_distributions"]
        .get("expert_m", {})
        .get("histogram", {})
        .items()
    )
    active_experts = int(
        bucket["routing_distributions"].get("expert_m", {}).get("count", 0)
    )
    gemm_total_ms = sum(
        bucket["backend_breakdown"].get(name, {}).get("total_ms", 0.0)
        for name in ("w13_gemm", "w2_gemm")
    )
    flops = float(6 * routed_slots * hidden_size * intermediate_size)
    minimum_weight_bytes = float(
        3 * active_experts * hidden_size * intermediate_size * 4
    )
    seconds = gemm_total_ms / 1000
    return {
        "routed_slots": float(routed_slots),
        "active_experts": float(active_experts),
        "gemm_total_ms": gemm_total_ms,
        "flops": flops,
        "gflops": flops / seconds / 1e9 if seconds else 0.0,
        "minimum_weight_bytes": minimum_weight_bytes,
        "minimum_weight_bandwidth_gbps": (
            minimum_weight_bytes / seconds / 1e9 if seconds else 0.0
        ),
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

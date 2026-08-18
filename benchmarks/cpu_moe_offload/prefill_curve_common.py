# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from __future__ import annotations

from statistics import mean, median, pstdev
from typing import Any, Sequence


def build_curve_point(
    *,
    backend: str,
    threads: int,
    input_tokens: int,
    summaries: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    if not summaries:
        raise ValueError("Prefill curve point requires at least one measured run")
    runs = [
        _extract_run(index, summary)
        for index, summary in enumerate(summaries, start=1)
    ]
    scalar_names = tuple(
        name
        for name, value in runs[0].items()
        if name != "run_index" and isinstance(value, (int, float))
    )
    aggregate = {
        name: median(float(run[name]) for run in runs)
        for name in scalar_names
    }
    aggregate["ttft_cov_percent"] = _cov_percent(
        [run["ttft_ms"] for run in runs]
    )
    aggregate["prefill_backend_cov_percent"] = _cov_percent(
        [run["prefill_backend_total_ms"] for run in runs]
    )
    return {
        "profile_mode": "detailed",
        "backend": backend,
        "threads": threads,
        "input_tokens": input_tokens,
        "repeat_count": len(runs),
        "runs": runs,
        "median": aggregate,
    }


def build_latency_curve_point(
    *,
    backend: str,
    threads: int,
    input_tokens: int,
    requests: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Build a Prefill/Decode point without CPU MoE instrumentation."""
    if not requests:
        raise ValueError("Latency curve point requires at least one measured run")
    runs = []
    for index, request in enumerate(requests, start=1):
        runs.append(
            {
                "run_index": index,
                "request_wall_ms": float(request["wall_seconds"]) * 1000,
                "ttft_ms": _optional_seconds_to_ms(
                    request.get("ttft_seconds")
                ),
                "mean_itl_ms": _optional_seconds_to_ms(
                    request.get("mean_itl_seconds")
                ),
                "decode_tokens_per_second": request.get(
                    "decode_tokens_per_second"
                ),
            }
        )
    aggregate = {
        name: _optional_median(run[name] for run in runs)
        for name in (
            "request_wall_ms",
            "ttft_ms",
            "mean_itl_ms",
            "decode_tokens_per_second",
        )
    }
    aggregate["ttft_cov_percent"] = _optional_cov_percent(
        run["ttft_ms"] for run in runs
    )
    aggregate["itl_cov_percent"] = _optional_cov_percent(
        run["mean_itl_ms"] for run in runs
    )
    return {
        "profile_mode": "off",
        "backend": backend,
        "threads": threads,
        "input_tokens": input_tokens,
        "repeat_count": len(runs),
        "runs": runs,
        "median": aggregate,
    }


def build_curve_summary(points: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not points:
        raise ValueError("Prefill curve requires at least one point")
    ordered = sorted(
        points,
        key=lambda point: (
            point["input_tokens"],
            point["backend"],
            point["threads"],
        ),
    )
    return {
        "schema_version": 1,
        "point_count": len(ordered),
        "points": ordered,
    }


def curve_csv_rows(curve: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for point in curve["points"]:
        rows.append(
            {
                "backend": point["backend"],
                "threads": point["threads"],
                "input_tokens": point["input_tokens"],
                "repeat_count": point["repeat_count"],
                **point["median"],
            }
        )
    return rows


def render_curve_markdown(curve: dict[str, Any]) -> str:
    if all(point.get("profile_mode") == "off" for point in curve["points"]):
        return _render_latency_curve_markdown(curve)
    lines = [
        "# CPU MoE Prefill Scaling Curve",
        "",
        "Every row reports the median of measured requests after an unmeasured "
        "warmup. Backend time is summed across all Prefill chunks.",
        "",
        "| Input | Backend | Threads | TTFT | Backend total | CPU MoE tok/s | "
        "GEMM total | GFLOP/s | Min GB/s | Active E | Expert M mean/P50/P95/max | "
        "Projection shards | Active workers/node | "
        "Task rounds/node max | Chunked |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | --- | ---: | ---: | ---: | --- |",
    ]
    for point in curve["points"]:
        values = point["median"]
        lines.append(
            f"| {point['input_tokens']} | `{point['backend']}` | "
            f"{point['threads']} | {_format_ms(values['ttft_ms'])} | "
            f"{_format_ms(values['prefill_backend_total_ms'])} | "
            f"{values['cpu_moe_tokens_per_second']:.3f} | "
            f"{_format_ms(values['prefill_gemm_total_ms'])} | "
            f"{values['effective_gflops']:.3f} | "
            f"{values['minimum_weight_bandwidth_gbps']:.3f} | "
            f"{values['active_experts_mean']:.3f} | "
            f"{values['expert_m_mean']:.3f}/{values['expert_m_p50']:.3f}/"
            f"{values['expert_m_p95']:.3f}/{values['expert_m_max']:.3f} | "
            f"{values['scheduler_team_size_mean']:.3f} | "
            f"{values['scheduler_active_threads_mean']:.3f} | "
            f"{values['scheduler_waves_max']:.3f} | "
            f"{bool(values['is_chunked_prefill'])} |"
        )
    lines.extend(
        (
            "",
            "## Stability",
            "",
            "| Input | Backend | Threads | Repeats | TTFT CoV | Backend CoV |",
            "| ---: | --- | ---: | ---: | ---: | ---: |",
        )
    )
    for point in curve["points"]:
        values = point["median"]
        lines.append(
            f"| {point['input_tokens']} | `{point['backend']}` | "
            f"{point['threads']} | {point['repeat_count']} | "
            f"{values['ttft_cov_percent']:.3f}% | "
            f"{values['prefill_backend_cov_percent']:.3f}% |"
        )
    lines.extend(
        (
            "",
            "## Interpretation guardrails",
            "",
            "- Compare non-chunked and chunked points separately.",
            "- Effective GFLOP/s uses attributed W13+W2 GEMM time.",
            "- Minimum GB/s assumes every active expert weight is read once; it is "
            "not a hardware-counter measurement.",
            "- Scheduler fields are exact for the current owner-NUMA policy; in "
            "Prefill, team/wave fields mean projection shards/task rounds. Node "
            "timings require a rebuilt extension that exposes them.",
            "",
        )
    )
    return "\n".join(lines)


def _render_latency_curve_markdown(curve: dict[str, Any]) -> str:
    lines = [
        "# CPU MoE Observer-free Prefill and Decode Curve",
        "",
        "Every input size ran in the same engine. CPU MoE profiling was "
        "disabled; TTFT represents end-to-end Prefill latency and mean ITL "
        "represents end-to-end Decode latency.",
        "",
        "| Input | Backend | Threads | TTFT | Mean ITL | Decode tok/s | "
        "Request wall | TTFT CoV | ITL CoV |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for point in curve["points"]:
        values = point["median"]
        lines.append(
            f"| {point['input_tokens']} | `{point['backend']}` | "
            f"{point['threads']} | {_format_optional_ms(values['ttft_ms'])} | "
            f"{_format_optional_ms(values['mean_itl_ms'])} | "
            f"{_format_optional(values['decode_tokens_per_second'])} | "
            f"{_format_optional_ms(values['request_wall_ms'])} | "
            f"{_format_optional(values['ttft_cov_percent'])}% | "
            f"{_format_optional(values['itl_cov_percent'])}% |"
        )
    lines.extend(
        (
            "",
            "Use identical NPU, CPUSET, packed sidecar, warmup, and repeats "
            "when comparing eager with compile.",
            "",
        )
    )
    return "\n".join(lines)


def _extract_run(run_index: int, summary: dict[str, Any]) -> dict[str, Any]:
    request = summary["request"]
    prefill = summary["buckets"]["prefill"]
    distributions = prefill.get("routing_distributions", {})
    expert_m = distributions.get("expert_m", {})
    estimated = prefill.get("estimated_kernel", {})
    backend_total_ms = float(prefill["backend_total_ms"])
    gemm_total_ms = sum(
        float(prefill["backend_breakdown"].get(name, {}).get("total_ms", 0.0))
        for name in ("w13_gemm", "w2_gemm")
    )
    input_tokens = int(request["input_tokens"])
    return {
        "run_index": run_index,
        "request_wall_ms": float(request["wall_seconds"]) * 1000,
        "ttft_ms": float(request.get("ttft_seconds") or 0.0) * 1000,
        "prefill_calls_per_layer": int(prefill["calls_per_layer"]),
        "tokens_per_forward": float(prefill.get("tokens_per_forward") or 0.0),
        "is_chunked_prefill": int(bool(prefill.get("is_chunked_prefill"))),
        "prefill_backend_total_ms": backend_total_ms,
        "prefill_backend_ms_per_forward": float(
            prefill.get("backend_ms_per_step") or 0.0
        ),
        "prefill_gemm_total_ms": gemm_total_ms,
        "cpu_moe_tokens_per_second": (
            input_tokens / (backend_total_ms / 1000) if backend_total_ms else 0.0
        ),
        "active_experts_mean": float(
            prefill["active_experts_per_call"].get("mean") or 0.0
        ),
        "expert_m_mean": float(expert_m.get("mean") or 0.0),
        "expert_m_p50": float(expert_m.get("p50") or 0.0),
        "expert_m_p95": float(expert_m.get("p95") or 0.0),
        "expert_m_max": float(expert_m.get("max") or 0.0),
        "effective_gflops": float(estimated.get("gflops") or 0.0),
        "minimum_weight_bandwidth_gbps": float(
            estimated.get("minimum_weight_bandwidth_gbps") or 0.0
        ),
        "node_routed_slots_p95": _distribution_value(
            distributions, "node_routed_slots", "p95"
        ),
        "scheduler_team_size_mean": _distribution_value(
            distributions, "scheduler_team_size", "mean"
        ),
        "scheduler_active_threads_mean": _distribution_value(
            distributions, "scheduler_active_threads", "mean"
        ),
        "scheduler_waves_max": _distribution_value(
            distributions, "scheduler_waves", "max"
        ),
        "node_makespan_p95_us": _distribution_value(
            distributions, "node_makespan_us", "p95"
        ),
        "node_worker_tail_p95_us": _distribution_value(
            distributions, "node_worker_tail_us", "p95"
        ),
    }


def _distribution_value(
    distributions: dict[str, Any], name: str, statistic: str
) -> float:
    return float(distributions.get(name, {}).get(statistic) or 0.0)


def _cov_percent(values: Sequence[float]) -> float:
    average = mean(values)
    return pstdev(values) / average * 100 if average else 0.0


def _optional_seconds_to_ms(value: float | None) -> float | None:
    return None if value is None else float(value) * 1000


def _optional_median(values) -> float | None:
    present = [float(value) for value in values if value is not None]
    return median(present) if present else None


def _optional_cov_percent(values) -> float | None:
    present = [float(value) for value in values if value is not None]
    return _cov_percent(present) if present else None


def _format_ms(value: float) -> str:
    return f"{value:.3f} ms" if abs(value) < 1000 else f"{value / 1000:.3f} s"


def _format_optional_ms(value: float | None) -> str:
    return "n/a" if value is None else _format_ms(value)


def _format_optional(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"

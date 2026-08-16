# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""Trace reconstruction and correlation helpers for CPU MoE Prefill replay."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from statistics import mean, median
from typing import Any


def representative_expert_counts(
    histogram: Mapping[str | int, int],
    *,
    active_experts: int,
    routed_slots: int,
    num_experts: int,
    seed: int,
) -> list[int]:
    """Build one deterministic layer whose quantiles match an aggregate trace.

    The full profile records a histogram over every active expert in all MoE
    layers.  Evenly-spaced empirical quantiles produce a representative layer;
    integer apportionment then preserves the exact number of routed slots.
    """
    if active_experts <= 0 or active_experts > num_experts:
        raise ValueError("active_experts must be in [1,num_experts]")
    if routed_slots < active_experts:
        raise ValueError("routed_slots must cover every active expert")
    expanded: list[int] = []
    for raw_value, frequency in sorted(
        histogram.items(), key=lambda item: int(item[0])
    ):
        value = int(raw_value)
        if value <= 0 or int(frequency) <= 0:
            raise ValueError("expert-M histogram entries must be positive")
        expanded.extend([value] * int(frequency))
    if not expanded:
        raise ValueError("expert-M histogram must not be empty")

    samples = [
        expanded[min(len(expanded) - 1, int((index + 0.5) * len(expanded) / active_experts))]
        for index in range(active_experts)
    ]
    scaled = [value * routed_slots / sum(samples) for value in samples]
    apportioned = [max(1, math.floor(value)) for value in scaled]
    delta = routed_slots - sum(apportioned)
    if delta > 0:
        order = sorted(
            range(active_experts),
            key=lambda index: (scaled[index] - math.floor(scaled[index]), samples[index]),
            reverse=True,
        )
        for index in range(delta):
            apportioned[order[index % active_experts]] += 1
    elif delta < 0:
        order = sorted(
            range(active_experts),
            key=lambda index: (scaled[index] - math.floor(scaled[index]), samples[index]),
        )
        cursor = 0
        while delta < 0:
            expert = order[cursor % active_experts]
            if apportioned[expert] > 1:
                apportioned[expert] -= 1
                delta += 1
            cursor += 1

    expert_ids = list(range(num_experts))
    random.Random(seed).shuffle(expert_ids)
    counts = [0] * num_experts
    for expert, count in zip(expert_ids, apportioned, strict=False):
        counts[expert] = count
    if sum(counts) != routed_slots:
        raise RuntimeError("representative route apportionment lost routed slots")
    return counts


def describe_counts(counts: Sequence[int]) -> dict[str, float]:
    active = sorted(int(value) for value in counts if value)
    if not active:
        raise ValueError("expert counts must contain an active expert")
    return {
        "active_experts": float(len(active)),
        "routed_slots": float(sum(active)),
        "mean": mean(active),
        "p50": median(active),
        "p95": _percentile(active, 0.95),
        "max": float(active[-1]),
    }


def build_consistency_report(
    replay_points: Sequence[dict[str, Any]],
    full_curve: dict[str, Any],
) -> dict[str, Any]:
    """Compare replay and full-model ordering using effective GFLOP/s."""
    full_lookup = {
        (point["backend"], int(point["threads"]), int(point["input_tokens"])): point
        for point in full_curve["points"]
    }
    pairs = []
    for replay in replay_points:
        key = (
            replay["backend"],
            int(replay["threads"]),
            int(replay["input_tokens"]),
        )
        full = full_lookup.get(key)
        if full is None:
            continue
        replay_gflops = float(replay["median"]["effective_gflops"])
        full_gflops = float(full["median"]["effective_gflops"])
        pairs.append(
            {
                "backend": key[0],
                "threads": key[1],
                "input_tokens": key[2],
                "replay_gflops": replay_gflops,
                "full_gflops": full_gflops,
                "replay_to_full_gflops_ratio": (
                    replay_gflops / full_gflops if full_gflops else 0.0
                ),
            }
        )
    if not pairs:
        raise ValueError("replay and full curve do not share any points")

    per_input = []
    for input_tokens in sorted({int(pair["input_tokens"]) for pair in pairs}):
        group = [
            pair
            for pair in pairs
            if pair["input_tokens"] == input_tokens
            and pair["backend"] == "packed_numa"
        ]
        if len(group) < 2:
            continue
        replay_values = [float(pair["replay_gflops"]) for pair in group]
        full_values = [float(pair["full_gflops"]) for pair in group]
        replay_winner = group[max(range(len(group)), key=replay_values.__getitem__)][
            "threads"
        ]
        full_winner = group[max(range(len(group)), key=full_values.__getitem__)][
            "threads"
        ]
        per_input.append(
            {
                "input_tokens": input_tokens,
                "point_count": len(group),
                "spearman": _spearman(replay_values, full_values),
                "pairwise_order_agreement": _pairwise_order_agreement(
                    replay_values, full_values
                ),
                "replay_winner_threads": replay_winner,
                "full_winner_threads": full_winner,
                "winner_matches": replay_winner == full_winner,
                "normalized_slowdown_mape_percent": _normalized_mape(
                    replay_values, full_values
                ),
            }
        )

    mean_spearman = mean(
        float(item["spearman"]) for item in per_input
    ) if per_input else 0.0
    pairwise_agreement = mean(
        float(item["pairwise_order_agreement"]) for item in per_input
    ) if per_input else 0.0
    winner_agreement = mean(
        1.0 if item["winner_matches"] else 0.0 for item in per_input
    ) if per_input else 0.0
    return {
        "schema_version": 1,
        "matched_points": pairs,
        "per_input": per_input,
        "aggregate": {
            "mean_spearman": mean_spearman,
            "pairwise_order_agreement": pairwise_agreement,
            "winner_agreement": winner_agreement,
            "consistent": (
                bool(per_input)
                and mean_spearman >= 0.70
                and pairwise_agreement >= 0.75
                and winner_agreement >= 0.75
            ),
        },
    }


def render_replay_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# CPU MoE Single-Layer Prefill Replay",
        "",
        "Measured time excludes FP32 sidecar loading and weight packing. Each "
        "point replays one representative MoE layer reconstructed from the "
        "full-profile expert-M histogram.",
        "",
        "| Input | Backend | Threads | Wall | GEMM | GFLOP/s | Active E | "
        "Expert M mean/P50/P95/max |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for point in result["points"]:
        values = point["median"]
        distribution = point["route_distribution"]
        lines.append(
            f"| {point['input_tokens']} | `{point['backend']}` | "
            f"{point['threads']} | {values['wall_ms']:.3f} ms | "
            f"{values['gemm_ms']:.3f} ms | "
            f"{values['effective_gflops']:.3f} | "
            f"{int(distribution['active_experts'])} | "
            f"{distribution['mean']:.3f}/{distribution['p50']:.3f}/"
            f"{distribution['p95']:.3f}/{distribution['max']:.0f} |"
        )
    consistency = result.get("consistency")
    if consistency:
        aggregate = consistency["aggregate"]
        verdict = "consistent" if aggregate["consistent"] else "not yet consistent"
        lines.extend(
            [
                "",
                "## Full-profile consistency",
                "",
                f"Overall verdict: **{verdict}**.",
                "",
                "| Input | Spearman | Pairwise ordering | Replay/full winner | "
                "Slowdown MAPE |",
                "| ---: | ---: | ---: | --- | ---: |",
            ]
        )
        for item in consistency["per_input"]:
            lines.append(
                f"| {item['input_tokens']} | {item['spearman']:.3f} | "
                f"{item['pairwise_order_agreement'] * 100:.1f}% | "
                f"{item['replay_winner_threads']}/{item['full_winner_threads']} | "
                f"{item['normalized_slowdown_mape_percent']:.1f}% |"
            )
        lines.extend(
            [
                "",
                f"Aggregate Spearman: {aggregate['mean_spearman']:.3f}; "
                f"pairwise agreement: {aggregate['pairwise_order_agreement'] * 100:.1f}%; "
                f"winner agreement: {aggregate['winner_agreement'] * 100:.1f}%.",
            ]
        )
    lines.extend(
        [
            "",
            "The replay is a scheduler/kernel regression gate, not a replacement "
            "for final NPU end-to-end TTFT validation.",
            "",
        ]
    )
    return "\n".join(lines)


def _percentile(values: Sequence[int], fraction: float) -> float:
    position = (len(values) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    return values[lower] * (1 - weight) + values[upper] * weight


def _ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(order):
        end = cursor + 1
        while end < len(order) and values[order[end]] == values[order[cursor]]:
            end += 1
        rank = (cursor + end - 1) / 2
        for position in range(cursor, end):
            ranks[order[position]] = rank
        cursor = end
    return ranks


def _spearman(lhs: Sequence[float], rhs: Sequence[float]) -> float:
    left = _ranks(lhs)
    right = _ranks(rhs)
    left_mean = mean(left)
    right_mean = mean(right)
    numerator = sum(
        (x - left_mean) * (y - right_mean) for x, y in zip(left, right)
    )
    left_norm = math.sqrt(sum((value - left_mean) ** 2 for value in left))
    right_norm = math.sqrt(sum((value - right_mean) ** 2 for value in right))
    return numerator / (left_norm * right_norm) if left_norm and right_norm else 0.0


def _pairwise_order_agreement(
    lhs: Sequence[float], rhs: Sequence[float]
) -> float:
    matches = 0
    comparisons = 0
    for first in range(len(lhs)):
        for second in range(first + 1, len(lhs)):
            left_delta = lhs[first] - lhs[second]
            right_delta = rhs[first] - rhs[second]
            matches += int(
                (left_delta == 0 and right_delta == 0)
                or (left_delta > 0 and right_delta > 0)
                or (left_delta < 0 and right_delta < 0)
            )
            comparisons += 1
    return matches / comparisons if comparisons else 0.0


def _normalized_mape(lhs: Sequence[float], rhs: Sequence[float]) -> float:
    left_best = max(lhs)
    right_best = max(rhs)
    if not left_best or not right_best:
        return 0.0
    left_slowdowns = [left_best / value for value in lhs]
    right_slowdowns = [right_best / value for value in rhs]
    return mean(
        abs(left - right) / right
        for left, right in zip(left_slowdowns, right_slowdowns)
    ) * 100

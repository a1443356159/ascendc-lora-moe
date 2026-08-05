# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REMOTE_IMAGE_TASKS = {
    "scene_classification": 1,
    "object_inventory": 1,
    "spatial_relation": 1,
    "detailed_caption": 1,
    "temporal_change_detection": 2,
}


@dataclass(frozen=True)
class RoutingProfileCase:
    id: str
    task: str
    prompt: str
    images: tuple[Path, ...] = ()
    max_tokens: int = 32


GENERAL_TEXT_CASES = (
    RoutingProfileCase("math-01", "general_math", "只输出结果：37乘以24等于多少？", max_tokens=8),
    RoutingProfileCase("math-02", "general_math", "只输出结果：125减去37再加18等于多少？", max_tokens=8),
    RoutingProfileCase("math-03", "general_math", "一个长方形长12米、宽7米，面积是多少？", max_tokens=16),
    RoutingProfileCase("math-04", "general_math", "数列2, 6, 12, 20的下一项是什么？简短回答。", max_tokens=16),
    RoutingProfileCase("math-05", "general_math", "把3/4写成百分数。只输出答案。", max_tokens=8),
    RoutingProfileCase("math-06", "general_math", "甲每小时走5公里，3小时走多少公里？", max_tokens=12),
    RoutingProfileCase("math-07", "general_math", "81的平方根是多少？只输出答案。", max_tokens=8),
    RoutingProfileCase("math-08", "general_math", "解方程2x+6=20，只输出x。", max_tokens=8),
    RoutingProfileCase("extract-01", "general_explanation", "从句子“北京今天最高温度28度”中提取城市和温度。", max_tokens=24),
    RoutingProfileCase("extract-02", "general_explanation", "将苹果、香蕉、汽车、梨按水果和非水果分类。", max_tokens=24),
    RoutingProfileCase("explain-01", "general_explanation", "用两句话解释下雨后地面为什么会变湿。", max_tokens=32),
    RoutingProfileCase("explain-02", "general_explanation", "简要说明植物为什么需要阳光。", max_tokens=32),
    RoutingProfileCase("summary-01", "general_explanation", "把这句话压缩到十个字以内：持续降雨导致河流水位快速上涨。", max_tokens=16),
    RoutingProfileCase("reason-01", "general_explanation", "所有松树都是植物，这是一棵松树。它是否是植物？说明理由。", max_tokens=24),
    RoutingProfileCase("format-01", "general_explanation", "用JSON给出姓名张三和年龄30，不要添加其他字段。", max_tokens=24),
    RoutingProfileCase("compare-01", "general_explanation", "用一句话说明地图和照片的主要区别。", max_tokens=24),
)


REMOTE_TEXT_CASES = (
    RoutingProfileCase("remote-01", "remote_domain_text", "遥感影像中水体通常可依据哪些光谱特征识别？", max_tokens=40),
    RoutingProfileCase("remote-02", "remote_domain_text", "简要区分耕地、林地和建设用地的典型影像纹理。", max_tokens=48),
    RoutingProfileCase("remote-03", "remote_domain_text", "近红外波段为什么适合监测植被？", max_tokens=40),
    RoutingProfileCase("remote-04", "remote_domain_text", "短波红外波段在火灾监测中有什么用途？", max_tokens=40),
    RoutingProfileCase("remote-05", "remote_domain_text", "什么是遥感影像变化检测？", max_tokens=40),
    RoutingProfileCase("remote-06", "remote_domain_text", "双时相影像做变化检测前为什么需要配准？", max_tokens=40),
    RoutingProfileCase("remote-07", "remote_domain_text", "洪水遥感评估通常需要提取哪些信息？", max_tokens=48),
    RoutingProfileCase("remote-08", "remote_domain_text", "如何利用卫星影像辅助评估森林火灾影响范围？", max_tokens=48),
    RoutingProfileCase("remote-09", "remote_domain_text", "滑坡在高分辨率遥感影像中可能有哪些表现？", max_tokens=48),
    RoutingProfileCase("remote-10", "remote_domain_text", "云和积雪在光学影像上容易混淆，如何辅助区分？", max_tokens=48),
    RoutingProfileCase("remote-11", "remote_domain_text", "NDVI的含义是什么？值较高通常代表什么？", max_tokens=40),
    RoutingProfileCase("remote-12", "remote_domain_text", "城市扩张监测适合比较哪些地物类别变化？", max_tokens=40),
    RoutingProfileCase("remote-13", "remote_domain_text", "SAR影像相比光学影像在灾害监测中有什么优势？", max_tokens=48),
    RoutingProfileCase("remote-14", "remote_domain_text", "遥感目标检测和场景分类的输出有什么区别？", max_tokens=40),
    RoutingProfileCase("remote-15", "remote_domain_text", "为什么大幅遥感影像常被切成小块进行推理？", max_tokens=40),
    RoutingProfileCase("remote-16", "remote_domain_text", "评价土地覆盖分类结果通常使用哪些指标？", max_tokens=48),
)


def load_manifest(path: Path) -> tuple[RoutingProfileCase, ...]:
    base = path.resolve().parent
    records: list[RoutingProfileCase] = []
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            if not raw_line.strip():
                continue
            try:
                value = json.loads(raw_line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON at {path}:{line_number}: {error}") from error
            if not isinstance(value, dict):
                raise ValueError(f"manifest record at line {line_number} must be an object")
            case_id = _required_string(value, "id", line_number)
            task = _required_string(value, "task", line_number)
            prompt = _required_string(value, "prompt", line_number)
            if case_id in seen_ids:
                raise ValueError(f"duplicate manifest id {case_id!r}")
            seen_ids.add(case_id)
            if task not in REMOTE_IMAGE_TASKS:
                raise ValueError(f"unknown remote image task {task!r} at line {line_number}")
            images_value = value.get("images")
            if not isinstance(images_value, list) or not all(
                isinstance(item, str) and item for item in images_value
            ):
                raise ValueError(f"images at line {line_number} must be a list of paths")
            expected_images = REMOTE_IMAGE_TASKS[task]
            if len(images_value) != expected_images:
                raise ValueError(
                    f"task {task!r} requires {expected_images} image(s), "
                    f"got {len(images_value)} at line {line_number}"
                )
            images = tuple((base / item).resolve() for item in images_value)
            missing = [str(item) for item in images if not item.is_file()]
            if missing:
                raise ValueError(f"missing manifest image(s): {', '.join(missing)}")
            max_tokens = value.get("max_tokens", 32)
            if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0:
                raise ValueError(f"max_tokens at line {line_number} must be a positive integer")
            records.append(
                RoutingProfileCase(
                    id=case_id,
                    task=task,
                    prompt=prompt,
                    images=images,
                    max_tokens=max_tokens,
                )
            )
    if not records:
        raise ValueError(f"manifest {path} contains no records")
    return tuple(records)


def select_cases(
    *,
    suite: str,
    manifest_cases: Sequence[RoutingProfileCase],
    profile_size: str,
    max_samples_per_task: int | None,
) -> tuple[RoutingProfileCase, ...]:
    if suite not in {"text", "remote", "all"}:
        raise ValueError(f"unknown routing profile suite {suite!r}")
    cases: list[RoutingProfileCase] = []
    if suite in {"text", "all"}:
        cases.extend(GENERAL_TEXT_CASES)
        cases.extend(REMOTE_TEXT_CASES)
    if suite in {"remote", "all"}:
        if not manifest_cases:
            raise ValueError(f"suite {suite!r} requires --manifest")
        cases.extend(manifest_cases)
    limit = 1 if profile_size == "smoke" else max_samples_per_task
    if limit is None:
        return tuple(cases)
    if limit <= 0:
        raise ValueError("max_samples_per_task must be positive")
    selected: list[RoutingProfileCase] = []
    counts: dict[str, int] = {}
    for case in cases:
        count = counts.get(case.task, 0)
        if count < limit:
            selected.append(case)
            counts[case.task] = count + 1
    return tuple(selected)


def group_cases(cases: Iterable[RoutingProfileCase]) -> dict[str, list[RoutingProfileCase]]:
    groups: dict[str, list[RoutingProfileCase]] = {}
    for case in cases:
        groups.setdefault(case.task, []).append(case)
    return groups


def canonical_worker_snapshot(worker_snapshots: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not worker_snapshots:
        raise ValueError("routing snapshot returned no workers")
    canonical = worker_snapshots[0]
    for rank, snapshot in enumerate(worker_snapshots[1:], start=1):
        _assert_snapshots_equal(canonical, snapshot, rank)
    return canonical


def merge_snapshots(snapshots: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not snapshots:
        return {"schema_version": 1, "enabled": True, "layers": []}
    merged = json.loads(json.dumps(snapshots[0]))
    for snapshot in snapshots[1:]:
        if len(snapshot["layers"]) != len(merged["layers"]):
            raise ValueError("cannot merge routing snapshots with different layer counts")
        for target_layer, source_layer in zip(merged["layers"], snapshot["layers"]):
            if target_layer["layer_index"] != source_layer["layer_index"]:
                raise ValueError("cannot merge routing snapshots with different layers")
            for bucket_name, target_bucket in target_layer["buckets"].items():
                source_bucket = source_layer["buckets"][bucket_name]
                for key in ("calls", "tokens", "routed_slots", "unique_experts_sum"):
                    target_bucket[key] += source_bucket[key]
                target_bucket["expert_counts"] = [
                    left + right
                    for left, right in zip(
                        target_bucket["expert_counts"], source_bucket["expert_counts"]
                    )
                ]
                if target_bucket["routing_mass"] is not None:
                    if source_bucket["routing_mass"] is None:
                        raise ValueError("cannot merge count and count_and_mass snapshots")
                    target_bucket["routing_mass"] = [
                        left + right
                        for left, right in zip(
                            target_bucket["routing_mass"], source_bucket["routing_mass"]
                        )
                    ]
    return merged


def summarize_snapshot(snapshot: dict[str, Any], top_ns: Sequence[int] = (8, 16, 32)) -> dict[str, Any]:
    layers = []
    for layer in snapshot.get("layers", []):
        buckets = {}
        for bucket_name, bucket in layer["buckets"].items():
            counts = bucket["expert_counts"]
            routing_mass = bucket["routing_mass"]
            routed_slots = sum(counts)
            total_routing_mass = sum(routing_mass) if routing_mass is not None else None
            ranking = sorted(range(len(counts)), key=lambda expert: (-counts[expert], expert))
            top = {}
            for size in top_ns:
                selected = ranking[: min(size, len(ranking))]
                top[str(size)] = {
                    "experts": selected,
                    "slot_coverage": (
                        sum(counts[index] for index in selected) / routed_slots
                        if routed_slots
                        else None
                    ),
                    "routing_mass_coverage": (
                        sum(routing_mass[index] for index in selected)
                        / total_routing_mass
                        if routing_mass is not None and total_routing_mass
                        else None
                    ),
                }
            buckets[bucket_name] = {
                "tokens": bucket["tokens"],
                "routed_slots": routed_slots,
                "top": top,
                "insufficient_samples": routed_slots < 4096,
            }
        layers.append(
            {
                "layer_index": layer["layer_index"],
                "layer_name": layer["layer_name"],
                "buckets": buckets,
            }
        )
    return {"schema_version": 1, "layers": layers}


def compare_snapshots(
    left_name: str,
    left: dict[str, Any],
    right_name: str,
    right: dict[str, Any],
    top_ns: Sequence[int] = (8, 16, 32),
) -> dict[str, Any]:
    if len(left.get("layers", [])) != len(right.get("layers", [])):
        raise ValueError("cannot compare snapshots with different layer counts")
    comparisons = []
    for left_layer, right_layer in zip(left.get("layers", []), right.get("layers", [])):
        if left_layer["layer_index"] != right_layer["layer_index"]:
            raise ValueError("cannot compare snapshots with different layers")
        bucket_comparisons = {}
        for bucket_name in left_layer["buckets"]:
            left_counts = left_layer["buckets"][bucket_name]["expert_counts"]
            right_counts = right_layer["buckets"][bucket_name]["expert_counts"]
            left_rank = sorted(
                range(len(left_counts)), key=lambda expert: (-left_counts[expert], expert)
            )
            right_rank = sorted(
                range(len(right_counts)), key=lambda expert: (-right_counts[expert], expert)
            )
            overlap = {}
            for size in top_ns:
                left_set = set(left_rank[:size])
                right_set = set(right_rank[:size])
                overlap[str(size)] = len(left_set & right_set) / max(1, size)
            bucket_comparisons[bucket_name] = {
                "overlap_at_n": overlap,
                "jensen_shannon_divergence": _jensen_shannon(left_counts, right_counts),
            }
        comparisons.append(
            {
                "layer_index": left_layer["layer_index"],
                "buckets": bucket_comparisons,
            }
        )
    return {
        "schema_version": 1,
        "left": left_name,
        "right": right_name,
        "layers": comparisons,
    }


def _assert_snapshots_equal(left: dict[str, Any], right: dict[str, Any], rank: int) -> None:
    if len(left.get("layers", [])) != len(right.get("layers", [])):
        raise ValueError(f"rank {rank} routing layer count differs from rank 0")
    for left_layer, right_layer in zip(left["layers"], right["layers"]):
        if left_layer["layer_index"] != right_layer["layer_index"]:
            raise ValueError(f"rank {rank} routing layer order differs from rank 0")
        for bucket_name in left_layer["buckets"]:
            left_bucket = left_layer["buckets"][bucket_name]
            right_bucket = right_layer["buckets"][bucket_name]
            for key in (
                "calls",
                "tokens",
                "routed_slots",
                "expert_counts",
                "unique_experts_sum",
            ):
                if left_bucket[key] != right_bucket[key]:
                    raise ValueError(
                        f"rank {rank} differs from rank 0 at layer "
                        f"{left_layer['layer_index']} bucket {bucket_name} field {key}"
                    )
            left_mass = left_bucket["routing_mass"]
            right_mass = right_bucket["routing_mass"]
            if left_mass is None or right_mass is None:
                if left_mass is not right_mass:
                    raise ValueError(f"rank {rank} routing mass availability differs")
            elif any(
                not math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-4)
                for a, b in zip(left_mass, right_mass)
            ):
                raise ValueError(
                    f"rank {rank} routing mass differs at layer "
                    f"{left_layer['layer_index']} bucket {bucket_name}"
                )


def _jensen_shannon(left: Sequence[int], right: Sequence[int]) -> float | None:
    left_total = sum(left)
    right_total = sum(right)
    if left_total == 0 or right_total == 0:
        return None
    left_prob = [value / left_total for value in left]
    right_prob = [value / right_total for value in right]
    midpoint = [(a + b) / 2 for a, b in zip(left_prob, right_prob)]

    def divergence(values: Sequence[float]) -> float:
        return sum(
            value * math.log2(value / middle)
            for value, middle in zip(values, midpoint)
            if value > 0 and middle > 0
        )

    return 0.5 * divergence(left_prob) + 0.5 * divergence(right_prob)


def _required_string(value: dict[str, Any], key: str, line_number: int) -> str:
    result = value.get(key)
    if not isinstance(result, str) or not result.strip():
        raise ValueError(f"{key} at line {line_number} must be a non-empty string")
    return result.strip()

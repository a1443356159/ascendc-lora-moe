# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import importlib.util
import json
import sys
from pathlib import Path

import pytest

COMMON_PATH = Path(__file__).parents[3] / "benchmarks" / "cpu_moe_offload" / "routing_profile_common.py"
SPEC = importlib.util.spec_from_file_location("cpu_moe_routing_profile_common", COMMON_PATH)
assert SPEC is not None and SPEC.loader is not None
COMMON = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = COMMON
SPEC.loader.exec_module(COMMON)


def _snapshot(counts=(4, 2, 1, 1)):
    empty = {
        "calls": 0,
        "tokens": 0,
        "routed_slots": 0,
        "expert_counts": [0, 0, 0, 0],
        "routing_mass": None,
        "unique_experts_sum": 0,
    }
    single = {
        "calls": 1,
        "tokens": 1,
        "routed_slots": sum(counts),
        "expert_counts": list(counts),
        "routing_mass": None,
        "unique_experts_sum": 4,
    }
    return {
        "schema_version": 1,
        "enabled": True,
        "layers": [
            {
                "layer_name": "model.layers.0.mlp.experts",
                "layer_index": 0,
                "num_experts": 4,
                "accumulator_device": "npu",
                "metrics": "count",
                "buckets": {
                    "multi_token_forward": empty,
                    "single_token_forward": single,
                },
            }
        ],
    }


def test_manifest_parses_relative_single_and_pair_images(tmp_path: Path):
    image_1 = tmp_path / "one.png"
    image_2 = tmp_path / "two.png"
    image_1.touch()
    image_2.touch()
    manifest = tmp_path / "cases.jsonl"
    manifest.write_text(
        "\n".join(
            (
                json.dumps(
                    {
                        "id": "scene-1",
                        "task": "scene_classification",
                        "prompt": "classify",
                        "images": ["one.png"],
                    }
                ),
                json.dumps(
                    {
                        "id": "change-1",
                        "task": "temporal_change_detection",
                        "prompt": "compare",
                        "images": ["one.png", "two.png"],
                        "max_tokens": 48,
                    }
                ),
            )
        ),
        encoding="utf-8",
    )

    cases = COMMON.load_manifest(manifest)
    assert [case.id for case in cases] == ["scene-1", "change-1"]
    assert cases[0].images == (image_1.resolve(),)
    assert cases[1].max_tokens == 48


@pytest.mark.parametrize(
    "record,error",
    [
        (
            {
                "id": "bad",
                "task": "temporal_change_detection",
                "prompt": "x",
                "images": ["one.png"],
            },
            "requires 2 image",
        ),
        (
            {
                "id": "bad",
                "task": "unknown",
                "prompt": "x",
                "images": ["one.png"],
            },
            "unknown remote image task",
        ),
    ],
)
def test_manifest_rejects_invalid_tasks(tmp_path: Path, record, error: str):
    (tmp_path / "one.png").touch()
    manifest = tmp_path / "cases.jsonl"
    manifest.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        COMMON.load_manifest(manifest)


def test_smoke_selection_takes_one_case_per_task():
    cases = COMMON.select_cases(
        suite="text",
        manifest_cases=(),
        profile_size="smoke",
        max_samples_per_task=None,
    )
    grouped = COMMON.group_cases(cases)
    assert set(grouped) == {"general_math", "general_explanation", "remote_domain_text"}
    assert all(len(items) == 1 for items in grouped.values())


def test_rank_snapshots_must_match_without_summing():
    canonical = COMMON.canonical_worker_snapshot([_snapshot(), _snapshot()])
    assert canonical["layers"][0]["buckets"]["single_token_forward"]["routed_slots"] == 8

    with pytest.raises(ValueError, match="rank 1 differs"):
        COMMON.canonical_worker_snapshot([_snapshot(), _snapshot((3, 3, 1, 1))])


def test_merge_summary_and_comparison_use_raw_counts():
    merged = COMMON.merge_snapshots([_snapshot(), _snapshot()])
    bucket = merged["layers"][0]["buckets"]["single_token_forward"]
    assert bucket["expert_counts"] == [8, 4, 2, 2]
    assert bucket["routed_slots"] == 16

    summary = COMMON.summarize_snapshot(merged, top_ns=(2,))
    top = summary["layers"][0]["buckets"]["single_token_forward"]["top"]["2"]
    assert top["experts"] == [0, 1]
    assert top["slot_coverage"] == pytest.approx(0.75)

    comparison = COMMON.compare_snapshots("a", _snapshot(), "b", _snapshot(), top_ns=(2,))
    values = comparison["layers"][0]["buckets"]["single_token_forward"]
    assert values["overlap_at_n"]["2"] == 1.0
    assert values["jensen_shannon_divergence"] == pytest.approx(0.0)


def test_summary_reports_optional_routing_mass_coverage():
    snapshot = _snapshot()
    bucket = snapshot["layers"][0]["buckets"]["single_token_forward"]
    bucket["routing_mass"] = [1.0, 0.5, 0.25, 0.25]

    summary = COMMON.summarize_snapshot(snapshot, top_ns=(2,))
    top = summary["layers"][0]["buckets"]["single_token_forward"]["top"]["2"]
    assert top["routing_mass_coverage"] == pytest.approx(0.75)

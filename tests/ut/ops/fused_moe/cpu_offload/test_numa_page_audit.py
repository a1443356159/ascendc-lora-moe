# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ops.fused_moe.cpu_offload.numa_page_audit import (
    UNSAMPLED_NUMA_PAGE,
    render_numa_page_audits_markdown,
    snapshot_cpu_moe_numa_page_placement,
    summarize_numa_page_statuses,
)


def test_summarize_numa_page_statuses_counts_local_remote_and_errors():
    report = summarize_numa_page_statuses(
        [
            [0, 0, 2, UNSAMPLED_NUMA_PAGE],
            [2, 3, -2, UNSAMPLED_NUMA_PAGE],
        ],
        [0, 2],
    )

    assert report["sampled_pages"] == 6
    assert report["local_pages"] == 3
    assert report["remote_pages"] == 2
    assert report["query_error_pages"] == 1
    assert report["local_ratio"] == pytest.approx(0.5)
    assert report["expected_actual_pages"] == {
        "0": {"0": 2, "2": 1},
        "2": {"2": 1, "3": 1, "error:-2": 1},
    }
    assert [region["region"] for region in report["mismatched_regions"]] == [0, 1]


def test_snapshot_aggregates_layers_and_renderer_exposes_matrix():
    class FakeBackend:
        def __init__(self, local_pages: int):
            self.local_pages = local_pages

        def snapshot_numa_page_placement(self):
            return {
                "topology": {"node_ids": [0, 2]},
                "layouts": {
                    "numa_tp_w13": {
                        "sampled_pages": 4,
                        "local_pages": self.local_pages,
                        "remote_pages": 4 - self.local_pages,
                        "query_error_pages": 0,
                        "local_ratio": self.local_pages / 4,
                        "expected_actual_pages": {
                            "0": {"0": self.local_pages, "2": 4 - self.local_pages}
                        },
                    }
                },
            }

    model = torch.nn.Module()
    for layer_index, local_pages in enumerate((4, 2)):
        layer = torch.nn.Module()
        layer.layer_id = layer_index
        layer.layer_name = f"layers.{layer_index}.mlp"
        layer.quant_method = SimpleNamespace(backend=FakeBackend(local_pages))
        model.add_module(f"layer_{layer_index}", layer)

    audit = snapshot_cpu_moe_numa_page_placement(model)
    report = audit["layouts"]["numa_tp_w13"]
    assert audit["layer_count"] == 2
    assert report["sampled_pages"] == 8
    assert report["local_pages"] == 6
    assert report["local_ratio"] == pytest.approx(0.75)
    assert report["minimum_layer_local_ratio"] == pytest.approx(0.5)
    assert report["expected_actual_pages"] == {"0": {"0": 6, "2": 2}}

    audit["stage"] = "after_load"
    markdown = render_numa_page_audits_markdown([audit])
    assert "after_load" in markdown
    assert "75.000%" in markdown
    assert "expected 0 -> 0:6, 2:2" in markdown

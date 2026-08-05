# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ops.fused_moe.routing_stats import (
    MULTI_TOKEN_BUCKET,
    SINGLE_TOKEN_BUCKET,
    MoERoutingStatsConfig,
    RoutedExpertStats,
    reset_moe_routing_stats,
    snapshot_moe_routing_stats,
)


def _layer() -> SimpleNamespace:
    return SimpleNamespace(
        layer_name="model.language_model.layers.7.mlp.experts",
        layer_id=7,
        global_num_experts=4,
    )


def _collector(*, metrics: str = "count") -> RoutedExpertStats:
    return RoutedExpertStats(
        MoERoutingStatsConfig(enabled=True, device="cpu", metrics=metrics),
        cpu_offload=True,
    )


def test_counts_mass_and_buckets_are_accumulated_exactly():
    collector = _collector(metrics="count_and_mass")
    collector.record(
        layer=_layer(),
        topk_ids=torch.tensor([[0, 2], [1, 0]], dtype=torch.int64),
        topk_weights=torch.tensor([[0.75, 0.25], [0.60, 0.40]]),
        in_profile_run=False,
    )
    collector.record(
        layer=_layer(),
        topk_ids=torch.tensor([[3, 0]], dtype=torch.int64),
        topk_weights=torch.tensor([[0.20, 0.80]]),
        in_profile_run=False,
    )

    snapshot = collector.snapshot()
    multi = snapshot["buckets"][MULTI_TOKEN_BUCKET]
    single = snapshot["buckets"][SINGLE_TOKEN_BUCKET]
    assert multi["calls"] == 1
    assert multi["tokens"] == 2
    assert multi["routed_slots"] == 4
    assert multi["expert_counts"] == [2, 1, 1, 0]
    assert multi["unique_experts_sum"] == 3
    assert multi["routing_mass"] == pytest.approx([1.15, 0.60, 0.25, 0.0])
    assert single["expert_counts"] == [1, 0, 0, 1]
    assert single["routing_mass"] == pytest.approx([0.80, 0.0, 0.0, 0.20])


def test_profile_runs_are_ignored_and_reset_clears_state():
    collector = _collector()
    arguments = {
        "layer": _layer(),
        "topk_ids": torch.tensor([[0, 1]], dtype=torch.int64),
        "topk_weights": torch.tensor([[0.5, 0.5]]),
    }
    collector.record(**arguments, in_profile_run=True)
    assert collector.snapshot()["buckets"][SINGLE_TOKEN_BUCKET]["calls"] == 0

    collector.record(**arguments, in_profile_run=False)
    collector.reset()
    bucket = collector.snapshot()["buckets"][SINGLE_TOKEN_BUCKET]
    assert bucket["calls"] == 0
    assert bucket["expert_counts"] == [0, 0, 0, 0]


def test_counters_created_during_inference_can_reset_outside_inference_mode():
    collector = _collector(metrics="count_and_mass")
    arguments = {
        "layer": _layer(),
        "topk_ids": torch.tensor([[0, 1]], dtype=torch.int64),
        "topk_weights": torch.tensor([[0.5, 0.5]]),
        "in_profile_run": False,
    }

    with torch.inference_mode():
        collector.record(**arguments)

    collector.reset()
    bucket = collector.snapshot()["buckets"][SINGLE_TOKEN_BUCKET]
    assert bucket["calls"] == 0
    assert bucket["expert_counts"] == [0, 0, 0, 0]
    assert bucket["routing_mass"] == [0.0, 0.0, 0.0, 0.0]


def test_disabled_collector_does_not_initialize_tensors():
    collector = RoutedExpertStats(MoERoutingStatsConfig(), cpu_offload=True)
    collector.record(
        layer=_layer(),
        topk_ids=torch.tensor([[0, 1]], dtype=torch.int64),
        topk_weights=torch.tensor([[0.5, 0.5]]),
        in_profile_run=False,
    )
    assert collector.accumulator_device is None
    assert collector.num_experts is None


def test_native_path_rejects_cpu_accumulator():
    collector = RoutedExpertStats(
        MoERoutingStatsConfig(enabled=True, device="cpu"), cpu_offload=False
    )
    with pytest.raises(ValueError, match="CPU routing statistics"):
        collector.resolved_device_type()


@pytest.mark.parametrize("field,value", [("device", "cuda"), ("metrics", "all")])
def test_config_rejects_unknown_values(field: str, value: str):
    kwargs = {field: value}
    with pytest.raises(ValueError, match="must be one of"):
        MoERoutingStatsConfig(**kwargs).validate()


def test_config_reads_environment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VLLM_ASCEND_MOE_ROUTING_STATS", "1")
    monkeypatch.setenv("VLLM_ASCEND_MOE_ROUTING_STATS_DEVICE", "cpu")
    monkeypatch.setenv("VLLM_ASCEND_MOE_ROUTING_STATS_METRICS", "count_and_mass")

    assert MoERoutingStatsConfig.from_env() == MoERoutingStatsConfig(
        enabled=True,
        device="cpu",
        metrics="count_and_mass",
    )


class _Model(torch.nn.Module):
    def __init__(self, collectors: list[RoutedExpertStats]) -> None:
        super().__init__()
        for index, collector in enumerate(collectors):
            module = torch.nn.Module()
            module.quant_method = SimpleNamespace(routing_stats=collector)
            self.add_module(f"moe_{index}", module)


def test_model_snapshot_sorts_layers_and_reset_walks_modules():
    collector_7 = _collector()
    collector_2 = _collector()
    layer_7 = _layer()
    layer_2 = SimpleNamespace(
        layer_name="model.language_model.layers.2.mlp.experts",
        layer_id=2,
        global_num_experts=4,
    )
    ids = torch.tensor([[0, 1]], dtype=torch.int64)
    weights = torch.tensor([[0.5, 0.5]])
    collector_7.record(
        layer=layer_7,
        topk_ids=ids,
        topk_weights=weights,
        in_profile_run=False,
    )
    collector_2.record(
        layer=layer_2,
        topk_ids=ids,
        topk_weights=weights,
        in_profile_run=False,
    )
    model = _Model([collector_7, collector_2])

    snapshot = snapshot_moe_routing_stats(model)
    assert [item["layer_index"] for item in snapshot["layers"]] == [2, 7]
    reset_moe_routing_stats(model)
    assert all(
        layer["buckets"][SINGLE_TOKEN_BUCKET]["calls"] == 0
        for layer in snapshot_moe_routing_stats(model)["layers"]
    )

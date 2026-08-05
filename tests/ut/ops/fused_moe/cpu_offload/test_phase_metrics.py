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

from vllm_ascend.ops.fused_moe.cpu_offload.phase_metrics import (
    CpuMoEPhaseMetrics,
    SINGLE_TOKEN_BUCKET,
)


def test_phase_metrics_aggregate_without_storing_samples():
    metrics = CpuMoEPhaseMetrics(enabled=True)
    layer = SimpleNamespace(layer_name="model.layers.3.mlp.experts", layer_id=3)
    metrics.record(
        layer=layer,
        tokens=1,
        active_experts=8,
        d2h_ms=1.0,
        cpu_ms=20.0,
        h2d_ms=2.0,
        total_ms=23.0,
    )
    metrics.record(
        layer=layer,
        tokens=1,
        active_experts=7,
        d2h_ms=3.0,
        cpu_ms=40.0,
        h2d_ms=4.0,
        total_ms=47.0,
    )

    bucket = metrics.snapshot()["buckets"][SINGLE_TOKEN_BUCKET]
    assert bucket["calls"] == 2
    assert bucket["tokens"] == 2
    assert bucket["active_experts_mean"] == 7.5
    assert bucket["timing"]["d2h"] == {
        "total_ms": 4.0,
        "mean_ms": 2.0,
        "min_ms": 1.0,
        "max_ms": 3.0,
    }
    assert bucket["timing"]["cpu"]["mean_ms"] == 30.0

    metrics.reset()
    reset_bucket = metrics.snapshot()["buckets"][SINGLE_TOKEN_BUCKET]
    assert reset_bucket["calls"] == 0
    assert reset_bucket["timing"]["total"]["mean_ms"] is None


def test_disabled_phase_metrics_ignore_records():
    metrics = CpuMoEPhaseMetrics(enabled=False)
    metrics.record(
        layer=SimpleNamespace(),
        tokens=1,
        active_experts=8,
        d2h_ms=1.0,
        cpu_ms=1.0,
        h2d_ms=1.0,
        total_ms=3.0,
    )
    bucket = metrics.snapshot()["buckets"][SINGLE_TOKEN_BUCKET]
    assert bucket["calls"] == 0
    assert bucket["active_experts_mean"] is None

# SPDX-License-Identifier: Apache-2.0

import importlib.util
from pathlib import Path

import pytest

MODULE_PATH = (
    Path(__file__).parents[3]
    / "benchmarks"
    / "cpu_moe_offload"
    / "worker_trace.py"
)
SPEC = importlib.util.spec_from_file_location("cpu_moe_worker_trace", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
worker_trace = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker_trace)


FIELDS = [
    "node",
    "local_rank",
    "cpu_id",
    "worker_start_ns",
    "node_barrier_enter_ns",
    "node_barrier_exit_ns",
    "w2_begin_ns",
    "global_barrier_enter_ns",
    "global_barrier_exit_ns",
    "reduction_begin_ns",
    "reduction_end_ns",
    "worker_done_ns",
]


def test_worker_trace_builds_numa_summary_and_chrome_events():
    backend_metrics = {
        "worker_trace_fields": FIELDS,
        "layers": [
            {
                "layer_index": 2,
                "layer_name": "model.layers.2.mlp",
                "worker_traces": [
                    {
                        "call_index": 0,
                        "tokens": 1,
                        "hidden_size": 10,
                        "local_intermediate_size": 5,
                        "top_k": 2,
                        "node_ids": [0, 2],
                        "rows": [
                            [0, 0, 0, 0, 1_000_000, 1_200_000, 1_200_000,
                             3_200_000, 3_400_000, 3_400_000, 3_500_000,
                             3_500_000],
                            [0, 1, 1, 100_000, 900_000, 1_200_000, 1_200_000,
                             3_000_000, 3_400_000, -1, -1, 3_400_000],
                            [1, 0, 24, 0, 2_000_000, 2_100_000, 2_100_000,
                             4_100_000, 4_200_000, -1, -1, 4_200_000],
                        ],
                    }
                ],
            }
        ],
    }

    chrome, summary = worker_trace.build_worker_trace_report(backend_metrics)

    assert summary["call_count"] == 1
    assert [node["node"] for node in summary["node_summaries"]] == [0, 2]
    node0 = summary["node_summaries"][0]
    assert node0["w13_activation_makespan_ms"]["p50"] == pytest.approx(1.0)
    assert node0["w2_makespan_ms"]["p50"] == pytest.approx(2.0)
    assert node0["w13_effective_gbps"]["p50"] == pytest.approx(0.0008)
    complete_events = [event for event in chrome["traceEvents"] if event["ph"] == "X"]
    assert {event["name"] for event in complete_events} == {
        "W13 + SiLU",
        "node barrier",
        "W2",
        "global barrier",
        "reduction",
    }


def test_worker_trace_rejects_incomplete_schema():
    with pytest.raises(ValueError, match="missing fields"):
        worker_trace.build_worker_trace_report(
            {"worker_trace_fields": ["node"], "layers": []}
        )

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
    "w2_end_ns",
    "node_completion_publish_ns",
    "reduction_begin_ns",
    "reduction_end_ns",
    "worker_done_ns",
    "output_ready_return_ns",
    "linux_tid",
    "worker_start_thread_cpu_ns",
    "node_barrier_enter_thread_cpu_ns",
    "node_barrier_exit_thread_cpu_ns",
    "w2_begin_thread_cpu_ns",
    "w2_end_thread_cpu_ns",
    "worker_done_thread_cpu_ns",
    "worker_start_voluntary_context_switches",
    "worker_start_involuntary_context_switches",
    "worker_done_voluntary_context_switches",
    "worker_done_involuntary_context_switches",
    "dispatch_ns",
    "was_parked_at_dispatch",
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
                            [
                                0, 0, 0, 0, 1_000_000, 1_200_000,
                                1_200_000, 3_200_000, 3_210_000, -1, -1,
                                3_200_000, -1, 1001, 0, 800_000, 850_000,
                                850_000, 2_350_000, 2_350_000, 10, 5, 12, 6,
                                0, 1,
                            ],
                            [
                                0, 1, 1, 100_000, 900_000, 1_200_000,
                                1_200_000, 3_000_000, -1, -1, -1, 3_000_000,
                                -1, 1002, 100_000, 700_000, 750_000, 750_000,
                                2_000_000, 2_000_000, 20, 7, 23, 9, 50_000, 0,
                            ],
                            [
                                1, 0, 24, 0, 2_000_000, 2_100_000,
                                2_100_000, 4_100_000, 4_110_000, 4_120_000,
                                4_200_000, 4_200_000, 4_250_000, 2001, 0,
                                1_500_000, 1_550_000, 1_550_000, 3_000_000,
                                3_100_000, 30, 10, 31, 12, 0, 1,
                            ],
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
    assert node0["node_completion_publish_lag_ms"]["p50"] == pytest.approx(
        0.01
    )
    assert node0["w13_effective_gbps"]["p50"] == pytest.approx(0.0008)
    assert node0["dispatch_delay_max_ms"]["p50"] == pytest.approx(0.05)
    assert node0["parked_worker_fraction"]["p50"] == pytest.approx(0.5)
    assert node0["w13_offcpu_max_ms"]["p50"] == pytest.approx(0.2)
    assert node0["node_barrier_offcpu_max_ms"]["p50"] == pytest.approx(
        0.25
    )
    assert node0["w2_offcpu_max_ms"]["p50"] == pytest.approx(0.55)
    assert node0["worker_lifetime_offcpu_max_ms"]["p50"] == pytest.approx(
        1.0
    )
    assert node0["voluntary_context_switches_max"]["p50"] == 3
    assert node0["involuntary_context_switches_max"]["p50"] == 2
    assert [worker["linux_tid"] for worker in summary["worker_threads"]] == [
        2001,
        1002,
        1001,
    ]
    assert summary["slowest_calls"][0]["output_ready_lag_ms"] == pytest.approx(
        0.15
    )
    complete_events = [event for event in chrome["traceEvents"] if event["ph"] == "X"]
    assert {event["name"] for event in complete_events} == {
        "dispatch to callback",
        "W13 + SiLU",
        "node barrier",
        "W2",
        "reduction",
    }
    assert {event["tid"] for event in complete_events} == {1001, 1002, 2001}
    assert any(
        event["args"].get("off_cpu_estimate_ms") == pytest.approx(0.55)
        for event in complete_events
    )
    instant_events = [event for event in chrome["traceEvents"] if event["ph"] == "i"]
    assert [event["name"] for event in instant_events] == [
        "node completion",
        "node completion",
        "output ready",
    ]
    markdown = worker_trace.render_worker_trace_markdown(summary)
    assert "Scheduler delay by NUMA" in markdown
    assert "| 2001 | 24 | 2 | 0 |" in markdown
    assert "dispatch max p50/p95 ms" in markdown
    assert "max worker off-CPU ms" in markdown


def test_worker_trace_rejects_incomplete_schema():
    with pytest.raises(ValueError, match="missing fields"):
        worker_trace.build_worker_trace_report(
            {"worker_trace_fields": ["node"], "layers": []}
        )

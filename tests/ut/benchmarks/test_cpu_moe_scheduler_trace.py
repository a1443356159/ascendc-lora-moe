# SPDX-License-Identifier: Apache-2.0

import importlib.util
import sys
from pathlib import Path

import pytest

MODULE_PATH = (
    Path(__file__).parents[3]
    / "benchmarks"
    / "cpu_moe_offload"
    / "scheduler_trace.py"
)
SPEC = importlib.util.spec_from_file_location(
    "cpu_moe_scheduler_trace", MODULE_PATH
)
assert SPEC is not None and SPEC.loader is not None
scheduler_trace = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = scheduler_trace
SPEC.loader.exec_module(scheduler_trace)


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


def _backend_metrics():
    return {
        "worker_trace_fields": FIELDS,
        "layers": [
            {
                "layer_index": 3,
                "worker_traces": [
                    {
                        "call_index": 7,
                        "rows": [
                            [
                                4,
                                0,
                                96,
                                990_000_000,
                                1_000_000_000,
                                1_010_000_000,
                                1_010_000_000,
                                1_011_000_000,
                                1_011_000_000,
                                -1,
                                -1,
                                1_011_000_000,
                                -1,
                                1001,
                                100_000_000,
                                110_000_000,
                                111_000_000,
                                111_000_000,
                                112_000_000,
                                112_000_000,
                                0,
                                0,
                                0,
                                1,
                                989_000_000,
                                0,
                            ]
                        ],
                    }
                ],
            }
        ],
    }


def test_parse_cpu_list_and_resolve_active_workers(tmp_path):
    assert scheduler_trace.worker_comm(96) == "vmoe_c96"
    assert scheduler_trace.parse_cpu_list("0-2,2,48") == [0, 1, 2, 48]
    with pytest.raises(ValueError, match="invalid CPU range"):
        scheduler_trace.parse_cpu_list("3-1")

    for cpu, node in ((0, 0), (1, 0), (2, 0), (48, 2), (49, 2)):
        (tmp_path / f"cpu{cpu}" / f"node{node}").mkdir(parents=True)
    assert scheduler_trace.resolve_decode_trace_cpus(
        "0-2,48-49", 2, sysfs_cpu_root=tmp_path
    ) == [0, 1, 48, 49]


def test_parse_trace_line_supports_switch_and_wakeup():
    switch = scheduler_trace.parse_trace_line(
        " worker-1001 [096] d... 1.001000: sched_switch: "
        "prev_comm=worker prev_pid=1001 prev_prio=120 prev_state=R+ ==> "
        "next_comm=cann-task next_pid=2001 next_prio=120"
    )
    assert switch is not None
    assert switch.kind == "sched_switch"
    assert switch.cpu == 96
    assert switch.fields["next_comm"] == "cann-task"
    assert switch.fields["next_pid"] == 2001

    wakeup = scheduler_trace.parse_trace_line(
        " cann-task-2001 [096] d... 1.008000: sched_wakeup: "
        "comm=worker pid=1001 prio=120 target_cpu=096"
    )
    assert wakeup is not None
    assert wakeup.kind == "sched_wakeup"
    assert wakeup.fields["pid"] == 1001


def test_scheduler_attribution_names_replacement_tasks():
    lines = [
        " vmoe_c96-9001 [096] d... 1.001000: sched_switch: "
        "prev_comm=vmoe_c96 prev_pid=9001 prev_prio=120 prev_state=R+ ==> "
        "next_comm=cann-task next_pid=2001 next_prio=120",
        " cann-task-2001 [096] d... 1.006000: sched_switch: "
        "prev_comm=cann-task prev_pid=2001 prev_prio=120 prev_state=S ==> "
        "next_comm=swapper/96 next_pid=0 next_prio=120",
        " swapper/96-0 [096] d... 1.008000: sched_wakeup: "
        "comm=vmoe_c96 pid=9001 prio=120 target_cpu=096",
        " swapper/96-0 [096] d... 1.009000: sched_switch: "
        "prev_comm=swapper/96 prev_pid=0 prev_prio=120 prev_state=R ==> "
        "next_comm=vmoe_c96 next_pid=9001 next_prio=120",
        " vmoe_c96-9001 [096] d... 1.011000: sched_switch: "
        "prev_comm=vmoe_c96 prev_pid=9001 prev_prio=120 prev_state=R ==> "
        "next_comm=python next_pid=3001 next_prio=120",
    ]
    events = [scheduler_trace.parse_trace_line(line) for line in lines]
    summary = scheduler_trace.build_scheduler_attribution(
        _backend_metrics(), [event for event in events if event is not None]
    )

    assert summary["parsed_scheduler_events"] == 5
    assert summary["worker_wakeup_events"] == 1
    assert summary["resolved_worker_mappings"] == 1
    assert summary["worker_tid_mappings"] == [
        {
            "comm": "vmoe_c96",
            "cpu": 96,
            "container_tid": 1001,
            "host_tid": 9001,
            "host_tid_candidates": [9001],
            "status": "resolved",
        }
    ]
    assert summary["barrier_off_cpu_ms"]["max"] == pytest.approx(9.0)
    assert summary["attributed_nonworker_runtime_ms"]["max"] == pytest.approx(
        8.0
    )
    assert summary["top_competitors"][0] == {
        "tid": 2001,
        "comm": "cann-task",
        "runtime_ms": pytest.approx(5.0),
    }
    slowest = summary["slowest_barriers"][0]
    assert slowest["container_worker_tid"] == 1001
    assert slowest["host_worker_tid"] == 9001
    assert slowest["replacement_runtime"][1]["tid"] == 0
    assert summary["scheduling_state_stats"]["runnable_preempted"] == {
        "count": 1,
        "total_ms": pytest.approx(8.0),
        "mean_ms": pytest.approx(8.0),
        "p95_ms": pytest.approx(8.0),
        "max_ms": pytest.approx(8.0),
    }
    markdown = scheduler_trace.render_scheduler_attribution_markdown(summary)
    assert "cann-task" in markdown
    assert "CPU MoE Linux Scheduler Attribution" in markdown


def test_scheduler_attribution_rejects_unmapped_container_tid():
    events = [
        scheduler_trace.parse_trace_line(
            " worker-1001 [096] d... 1.001000: sched_switch: "
            "prev_comm=worker prev_pid=1001 prev_prio=120 prev_state=R ==> "
            "next_comm=python next_pid=3001 next_prio=120"
        )
    ]
    summary = scheduler_trace.build_scheduler_attribution(
        _backend_metrics(), [event for event in events if event is not None]
    )

    assert summary["resolved_worker_mappings"] == 0
    assert summary["unresolved_worker_mappings"] == 1
    assert summary["attributed_nonworker_runtime_ms"]["max"] == 0
    assert summary["slowest_barriers"][0]["mapping_status"] == "unresolved"

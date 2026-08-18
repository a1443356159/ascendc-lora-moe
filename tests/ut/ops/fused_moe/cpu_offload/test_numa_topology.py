# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.

from pathlib import Path

import pytest

from vllm_ascend.ops.fused_moe.cpu_offload.backend_metrics import (
    describe_numa_tp_decode_schedule,
    describe_owner_numa_schedule,
    numa_tp_decode_task_assignments,
)
from vllm_ascend.ops.fused_moe.cpu_offload.numa_backend import (
    PackedNumaCpuMoEBackend,
)
from vllm_ascend.ops.fused_moe.cpu_offload.numa_topology import (
    discover_numa_topology,
    parse_cpu_set,
)


def _make_topology(root: Path, mapping: dict[int, int]) -> None:
    for cpu, node in mapping.items():
        (root / f"cpu{cpu}" / f"node{node}").mkdir(parents=True)


def test_parse_cpu_set_supports_ranges_and_singletons() -> None:
    assert parse_cpu_set("0-2,8,10-11") == (0, 1, 2, 8, 10, 11)


@pytest.mark.parametrize("value", ["", "1,,2", "3-1", "a", "1-2-3", "1,1"])
def test_parse_cpu_set_rejects_invalid_values(value: str) -> None:
    with pytest.raises(ValueError):
        parse_cpu_set(value)


def test_discovery_groups_cpus_and_balances_thread_limit(tmp_path: Path) -> None:
    _make_topology(tmp_path, {0: 0, 1: 0, 2: 0, 8: 2, 9: 2, 10: 2})

    topology = discover_numa_topology(
        "0-2,8-10",
        4,
        affinity={0, 1, 2, 8, 9, 10},
        sysfs_cpu_root=tmp_path,
    )

    assert topology.cpu_ids == (0, 1, 8, 9)
    assert topology.node_ids == (0, 2)
    assert topology.node_offsets == (0, 2, 4)
    assert topology.threads_per_node == (2, 2)


def test_discovery_uses_all_configured_cpus_when_threads_is_zero(
    tmp_path: Path,
) -> None:
    _make_topology(tmp_path, {4: 1, 5: 1, 12: 3})

    topology = discover_numa_topology(
        "4-5,12",
        0,
        affinity={4, 5, 12},
        sysfs_cpu_root=tmp_path,
    )

    assert topology.cpu_ids == (4, 5, 12)
    assert topology.node_offsets == (0, 2, 3)


def test_discovery_rejects_cpu_outside_process_affinity(tmp_path: Path) -> None:
    _make_topology(tmp_path, {0: 0, 1: 0})

    with pytest.raises(ValueError, match="subset of process affinity"):
        discover_numa_topology(
            "0-1", 2, affinity={0}, sysfs_cpu_root=tmp_path
        )


def test_discovery_rejects_too_many_threads(tmp_path: Path) -> None:
    _make_topology(tmp_path, {0: 0, 1: 0})

    with pytest.raises(ValueError, match="configured CPU count"):
        discover_numa_topology(
            "0-1", 3, affinity={0, 1}, sysfs_cpu_root=tmp_path
        )


def test_discovery_requires_one_node_per_cpu(tmp_path: Path) -> None:
    (tmp_path / "cpu0").mkdir()

    with pytest.raises(ValueError, match="exactly one NUMA node"):
        discover_numa_topology("0", 1, affinity={0}, sysfs_cpu_root=tmp_path)


def test_cpp_node_metrics_extend_and_validate_scheduler_observation() -> None:
    observation = describe_owner_numa_schedule([1, 2, 0, 4, 3], [4, 4])
    rows = [
        [4, 2, 3, 2, 4, 1, 100, 7],
        [6, 2, 4, 2, 4, 1, 120, 9],
    ]

    PackedNumaCpuMoEBackend._merge_cpp_node_metrics(observation, rows)

    assert observation["node_makespan_us"] == [100, 120]
    assert observation["node_worker_tail_us"] == [7, 9]


def test_prefill_schedule_uses_projection_sharded_phase_queues() -> None:
    observation = describe_owner_numa_schedule(
        [8, 2, 0, 4, 3],
        [2, 2],
        prefill=True,
        hidden_size=192,
        intermediate_size=192,
    )

    assert observation == {
        "node_routed_slots": [11, 6],
        "node_active_experts": [2, 2],
        "node_max_expert_m": [8, 4],
        "scheduler_team_size": [2, 2],
        "scheduler_active_threads": [2, 2],
        "scheduler_waves": [4, 4],
    }


def test_prefill_schedule_exposes_qwen_projection_task_rounds() -> None:
    observation = describe_owner_numa_schedule(
        [1] * 8,
        [24, 24, 24, 24],
        prefill=True,
        hidden_size=2048,
        intermediate_size=768,
    )

    assert observation["scheduler_team_size"] == [22, 22, 22, 22]
    assert observation["scheduler_active_threads"] == [24, 24, 24, 24]
    assert observation["scheduler_waves"] == [2, 2, 2, 2]


def test_prefill_schedule_requires_projection_sizes() -> None:
    with pytest.raises(ValueError, match="hidden/intermediate sizes"):
        describe_owner_numa_schedule([1, 2], [2, 2], prefill=True)


def test_numa_tp_decode_schedule_uses_every_node() -> None:
    observation = describe_numa_tp_decode_schedule(
        [1, 0, 1, 1],
        [2, 3],
        hidden_size=128,
        local_intermediate_size=64,
        decode_threads_per_numa=2,
    )

    assert observation["node_routed_slots"] == [3, 3]
    assert observation["node_active_experts"] == [3, 3]
    assert observation["node_max_expert_m"] == [1, 1]
    assert observation["scheduler_team_size"] == [2, 2]
    assert observation["scheduler_active_threads"] == [2, 2]
    assert observation["scheduler_waves"] == [12, 12]


def test_numa_tp_decode_schedule_expands_experts_beyond_output_groups() -> None:
    observation = describe_numa_tp_decode_schedule(
        [1],
        [24, 24],
        hidden_size=128,
        local_intermediate_size=8,
        decode_threads_per_numa=4,
    )

    assert observation["scheduler_team_size"] == [4, 4]
    assert observation["scheduler_active_threads"] == [4, 4]
    assert observation["scheduler_waves"] == [2, 2]


def test_numa_tp_decode_tasks_cover_every_slot_and_output_tile() -> None:
    assignments = numa_tp_decode_task_assignments(112, 8, 14)

    assert all(len(tasks) == 4 for tasks in assignments)
    assert sorted(task for worker in assignments for task in worker) == [
        (slot, begin, min(112, begin + 16))
        for slot in range(8)
        for begin in range(0, 112, 16)
    ]


def test_numa_tp_decode_tasks_keep_one_aligned_tail() -> None:
    assert numa_tp_decode_task_assignments(20, 1, 2) == [
        [(0, 0, 16)],
        [(0, 16, 20)],
    ]


@pytest.mark.parametrize(
    ("width", "routed_slots", "threads"),
    [(0, 1, 1), (18, 1, 1), (16, 0, 1), (16, 1, 0), (16, 1, 2)],
)
def test_numa_tp_decode_tasks_reject_invalid_work_grids(
    width: int, routed_slots: int, threads: int
) -> None:
    with pytest.raises(ValueError):
        numa_tp_decode_task_assignments(width, routed_slots, threads)


def test_cpp_node_metrics_reject_scheduler_drift() -> None:
    observation = describe_owner_numa_schedule([1, 2], [2, 2])
    rows = [
        [1, 1, 1, 4, 2, 1, 100, 7],
        [2, 1, 2, 2, 2, 1, 120, 9],
    ]

    with pytest.raises(RuntimeError, match="scheduler observation differs"):
        PackedNumaCpuMoEBackend._merge_cpp_node_metrics(observation, rows)

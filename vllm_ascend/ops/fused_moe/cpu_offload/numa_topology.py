# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Discover an explicit, balanced CPU topology for the NUMA MoE backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CpuMoENumaTopology:
    """CPU IDs grouped contiguously by NUMA node for the C++ scheduler."""

    cpu_ids: tuple[int, ...]
    node_ids: tuple[int, ...]
    node_offsets: tuple[int, ...]

    @property
    def threads(self) -> int:
        return len(self.cpu_ids)

    @property
    def node_count(self) -> int:
        return len(self.node_ids)

    @property
    def threads_per_node(self) -> tuple[int, ...]:
        return tuple(
            self.node_offsets[index + 1] - self.node_offsets[index]
            for index in range(self.node_count)
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "cpu_ids": list(self.cpu_ids),
            "node_ids": list(self.node_ids),
            "node_offsets": list(self.node_offsets),
            "threads_per_node": list(self.threads_per_node),
        }


def parse_cpu_set(value: str) -> tuple[int, ...]:
    """Parse Linux list syntax such as ``0-23,48,50-51``."""
    if not value.strip():
        raise ValueError("CPU MoE NUMA backend requires a non-empty CPU set")
    cpus: list[int] = []
    seen: set[int] = set()
    for raw_part in value.split(","):
        part = raw_part.strip()
        if not part:
            raise ValueError(f"CPU set contains an empty component: {value!r}")
        if "-" in part:
            bounds = part.split("-")
            if len(bounds) != 2 or not all(bound.isdecimal() for bound in bounds):
                raise ValueError(f"Invalid CPU range {part!r}")
            begin, end = (int(bound) for bound in bounds)
            if begin > end:
                raise ValueError(f"CPU range must be ascending, got {part!r}")
            component = range(begin, end + 1)
        else:
            if not part.isdecimal():
                raise ValueError(f"Invalid CPU ID {part!r}")
            component = (int(part),)
        for cpu in component:
            if cpu in seen:
                raise ValueError(f"CPU set contains duplicate CPU {cpu}")
            seen.add(cpu)
            cpus.append(cpu)
    return tuple(cpus)


def discover_numa_topology(
    cpu_set: str,
    threads: int,
    *,
    affinity: set[int] | None = None,
    sysfs_cpu_root: Path = Path("/sys/devices/system/cpu"),
) -> CpuMoENumaTopology:
    """Validate a CPU set and select ``threads`` CPUs evenly across nodes."""
    requested = parse_cpu_set(cpu_set)
    allowed = (
        set(os.sched_getaffinity(0))
        if affinity is None and hasattr(os, "sched_getaffinity")
        else set(requested if affinity is None else affinity)
    )
    unavailable = sorted(set(requested) - allowed)
    if unavailable:
        raise ValueError(
            "CPU MoE CPU set must be a subset of process affinity; unavailable "
            f"CPUs: {unavailable}"
        )
    selected_threads = len(requested) if threads == 0 else threads
    if selected_threads <= 0 or selected_threads > len(requested):
        raise ValueError(
            "CPU MoE threads must be in [1, configured CPU count], got "
            f"threads={threads}, cpus={len(requested)}"
        )

    grouped: dict[int, list[int]] = {}
    for cpu in requested:
        cpu_path = sysfs_cpu_root / f"cpu{cpu}"
        node_paths = sorted(cpu_path.glob("node[0-9]*"))
        if len(node_paths) != 1:
            raise ValueError(
                f"Expected exactly one NUMA node for CPU {cpu}, found {node_paths}"
            )
        node = int(node_paths[0].name.removeprefix("node"))
        grouped.setdefault(node, []).append(cpu)

    chosen: dict[int, list[int]] = {node: [] for node in sorted(grouped)}
    cursor = {node: 0 for node in chosen}
    while sum(len(cpus) for cpus in chosen.values()) < selected_threads:
        made_progress = False
        for node in chosen:
            index = cursor[node]
            if index >= len(grouped[node]):
                continue
            chosen[node].append(grouped[node][index])
            cursor[node] += 1
            made_progress = True
            if sum(len(cpus) for cpus in chosen.values()) == selected_threads:
                break
        if not made_progress:
            raise RuntimeError("Unable to select the requested CPU MoE threads")

    nonempty = [(node, cpus) for node, cpus in chosen.items() if cpus]
    cpu_ids: list[int] = []
    node_ids: list[int] = []
    node_offsets = [0]
    for node, cpus in nonempty:
        node_ids.append(node)
        cpu_ids.extend(cpus)
        node_offsets.append(len(cpu_ids))
    return CpuMoENumaTopology(
        cpu_ids=tuple(cpu_ids),
        node_ids=tuple(node_ids),
        node_offsets=tuple(node_offsets),
    )

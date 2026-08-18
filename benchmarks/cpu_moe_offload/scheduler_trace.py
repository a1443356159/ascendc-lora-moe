#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""Capture and attribute Linux scheduler events for CPU MoE workers."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import time
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator


TRACEFS_CANDIDATES = (
    Path("/sys/kernel/tracing"),
    Path("/sys/kernel/debug/tracing"),
)
WORKER_COMM_PREFIX = "vmoe_c"
_TRACE_LINE = re.compile(
    r"^\s*(?P<comm>.+)-(?P<pid>\d+)\s+"
    r"(?:\(\s*(?P<tgid>\d+|-+)\)\s+)?"
    r"\[(?P<cpu>\d+)\]\s+\S+\s+"
    r"(?P<timestamp>\d+\.\d+):\s+"
    r"(?P<event>sched_switch|sched_wakeup|sched_wakeup_new):\s+"
    r"(?P<body>.*)$"
)
_SWITCH_BODY = re.compile(
    r"prev_comm=(?P<prev_comm>.*?)\s+prev_pid=(?P<prev_pid>\d+)\s+"
    r"prev_prio=(?P<prev_prio>\d+)\s+prev_state=(?P<prev_state>\S+)\s+"
    r"==>\s+next_comm=(?P<next_comm>.*?)\s+next_pid=(?P<next_pid>\d+)\s+"
    r"next_prio=(?P<next_prio>\d+)"
)
_WAKEUP_BODY = re.compile(
    r"comm=(?P<comm>.*?)\s+pid=(?P<pid>\d+)\s+"
    r"prio=(?P<prio>\d+)\s+target_cpu=(?P<target_cpu>\d+)"
)


def _percentile(values: Iterable[float], fraction: float) -> float | None:
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def parse_cpu_list(value: str) -> list[int]:
    """Parse a Linux CPU list such as ``0-3,48,72-75``."""
    cpus: set[int] = set()
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            begin_text, end_text = item.split("-", 1)
            begin = int(begin_text)
            end = int(end_text)
            if begin < 0 or end < begin:
                raise ValueError(f"invalid CPU range: {item}")
            cpus.update(range(begin, end + 1))
        else:
            cpu = int(item)
            if cpu < 0:
                raise ValueError(f"invalid CPU: {item}")
            cpus.add(cpu)
    if not cpus:
        raise ValueError("CPU list must not be empty")
    return sorted(cpus)


def worker_comm(cpu: int) -> str:
    """Return the kernel ``comm`` assigned to a CPU MoE worker."""
    if cpu < 0:
        raise ValueError("worker CPU must be non-negative")
    name = f"{WORKER_COMM_PREFIX}{cpu}"
    if len(name.encode("ascii")) >= 16:
        raise ValueError(f"worker name exceeds Linux comm capacity: {name}")
    return name


def _cpu_node(cpu: int, sysfs_cpu_root: Path) -> int:
    node_links = sorted((sysfs_cpu_root / f"cpu{cpu}").glob("node[0-9]*"))
    if len(node_links) != 1:
        raise RuntimeError(
            f"CPU{cpu} must have exactly one NUMA node link under "
            f"{sysfs_cpu_root}"
        )
    return int(node_links[0].name.removeprefix("node"))


def resolve_decode_trace_cpus(
    cpu_list: str,
    threads_per_numa: int,
    *,
    sysfs_cpu_root: Path = Path("/sys/devices/system/cpu"),
) -> list[int]:
    """Select the fixed active decode workers from a backend CPU set."""
    if threads_per_numa <= 0:
        raise ValueError("threads_per_numa must be positive")
    by_node: dict[int, list[int]] = defaultdict(list)
    for cpu in parse_cpu_list(cpu_list):
        by_node[_cpu_node(cpu, sysfs_cpu_root)].append(cpu)
    selected: list[int] = []
    for node in sorted(by_node):
        selected.extend(sorted(by_node[node])[:threads_per_numa])
    return selected


def _trace_cpumask(cpus: Iterable[int]) -> str:
    mask = 0
    for cpu in cpus:
        if cpu < 0:
            raise ValueError("trace CPU IDs must be non-negative")
        mask |= 1 << cpu
    if mask == 0:
        raise ValueError("at least one trace CPU is required")
    groups = []
    while mask:
        groups.append(f"{mask & 0xFFFFFFFF:08x}")
        mask >>= 32
    return ",".join(reversed(groups))


def find_tracefs_root(explicit: Path | None = None) -> Path:
    candidates = (explicit,) if explicit is not None else TRACEFS_CANDIDATES
    for candidate in candidates:
        if candidate is not None and (candidate / "events/sched").is_dir():
            return candidate
    requested = str(explicit) if explicit is not None else ", ".join(
        str(path) for path in TRACEFS_CANDIDATES
    )
    raise RuntimeError(
        "tracefs is unavailable at "
        f"{requested}; as root, mount it with: "
        "mount -t tracefs nodev /sys/kernel/tracing"
    )


@dataclass(frozen=True)
class SchedulerEvent:
    kind: str
    timestamp_ns: int
    cpu: int
    reporter_comm: str
    reporter_pid: int
    fields: dict[str, Any]


def parse_trace_line(line: str) -> SchedulerEvent | None:
    """Parse one tracefs sched event from the default text format."""
    match = _TRACE_LINE.match(line)
    if match is None:
        return None
    kind = match.group("event")
    body = match.group("body")
    fields: dict[str, Any]
    if kind == "sched_switch":
        body_match = _SWITCH_BODY.fullmatch(body)
        if body_match is None:
            return None
        fields = body_match.groupdict()
        for key in ("prev_pid", "prev_prio", "next_pid", "next_prio"):
            fields[key] = int(fields[key])
    else:
        body_match = _WAKEUP_BODY.fullmatch(body)
        if body_match is None:
            return None
        fields = body_match.groupdict()
        for key in ("pid", "prio", "target_cpu"):
            fields[key] = int(fields[key])
    seconds, fraction = match.group("timestamp").split(".", 1)
    timestamp_ns = int(seconds) * 1_000_000_000 + int(
        (fraction + "000000000")[:9]
    )
    return SchedulerEvent(
        kind=kind,
        timestamp_ns=timestamp_ns,
        cpu=int(match.group("cpu")),
        reporter_comm=match.group("comm"),
        reporter_pid=int(match.group("pid")),
        fields=fields,
    )


def iter_scheduler_events(path: Path) -> Iterator[SchedulerEvent]:
    with path.open("r", encoding="utf-8", errors="replace") as trace_file:
        for line in trace_file:
            event = parse_trace_line(line)
            if event is not None:
                yield event


class TracefsSchedulerCapture:
    """Record scheduler events in an isolated tracefs instance."""

    def __init__(
        self,
        output_path: Path,
        cpus: Iterable[int],
        *,
        tracefs_root: Path | None = None,
        buffer_size_kb: int = 8192,
    ) -> None:
        if buffer_size_kb < 1024:
            raise ValueError("scheduler trace buffer must be at least 1024 KiB")
        self.output_path = output_path
        self.cpus = sorted(set(cpus))
        self.tracefs_root = find_tracefs_root(tracefs_root)
        self.buffer_size_kb = buffer_size_kb
        self.instance = self.tracefs_root / "instances" / (
            f"vllm_cpu_moe_{os.getpid()}_{time.monotonic_ns()}"
        )
        self.started_ns: int | None = None
        self.stopped_ns: int | None = None
        self.wakeup_filter: str | None = None
        self._active = False

    @staticmethod
    def validate_environment(tracefs_root: Path | None = None) -> Path:
        root = find_tracefs_root(tracefs_root)
        required = (
            root / "instances",
            root / "events/sched/sched_switch",
            root / "events/sched/sched_wakeup",
        )
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise RuntimeError(
                "tracefs is missing scheduler tracing support: "
                + ", ".join(missing)
            )
        if not os.access(root / "instances", os.W_OK):
            raise PermissionError(
                f"scheduler trace requires root write access to {root / 'instances'}"
            )
        return root

    def _write(self, relative: str, value: str) -> None:
        (self.instance / relative).write_text(value, encoding="ascii")

    def start(self) -> None:
        if self._active:
            raise RuntimeError("scheduler trace capture is already active")
        self.instance.mkdir()
        try:
            self._write("tracing_on", "0")
            self._write("buffer_size_kb", str(self.buffer_size_kb))
            self._write("tracing_cpumask", _trace_cpumask(self.cpus))
            trace_clock = self.instance / "trace_clock"
            clocks = trace_clock.read_text(encoding="ascii")
            available_clocks = {clock.strip("[]") for clock in clocks.split()}
            if "mono" not in available_clocks:
                raise RuntimeError(
                    "tracefs mono clock is unavailable; worker timestamps "
                    "cannot be aligned safely"
                )
            trace_clock.write_text("mono", encoding="ascii")
            self._write("events/sched/sched_switch/enable", "1")
            self.wakeup_filter = " || ".join(
                f'comm == "{worker_comm(cpu)}"' for cpu in self.cpus
            )
            self._write(
                "events/sched/sched_wakeup/filter", self.wakeup_filter
            )
            self._write("events/sched/sched_wakeup/enable", "1")
            self._write("trace", "\n")
            self.started_ns = time.monotonic_ns()
            self._write("tracing_on", "1")
            self._active = True
        except BaseException:
            self.close()
            raise

    def stop(self) -> dict[str, Any]:
        if not self._active:
            raise RuntimeError("scheduler trace capture is not active")
        stop_started_ns = time.perf_counter_ns()
        self._write("tracing_on", "0")
        self.stopped_ns = time.monotonic_ns()
        disabled_ns = time.perf_counter_ns()
        try:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            with (self.instance / "trace").open("rb") as source:
                with self.output_path.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
            exported_ns = time.perf_counter_ns()
            return {
                "tracefs_root": str(self.tracefs_root),
                "cpus": self.cpus,
                "buffer_size_kb_per_cpu": self.buffer_size_kb,
                "wakeup_filter": self.wakeup_filter,
                "started_monotonic_ns": self.started_ns,
                "stopped_monotonic_ns": self.stopped_ns,
                "capture_seconds": (
                    (self.stopped_ns - self.started_ns) / 1_000_000_000
                    if self.started_ns is not None
                    else None
                ),
                "disable_seconds": (disabled_ns - stop_started_ns)
                / 1_000_000_000,
                "export_seconds": (exported_ns - disabled_ns)
                / 1_000_000_000,
                "stop_seconds": (exported_ns - stop_started_ns)
                / 1_000_000_000,
                "raw_trace": str(self.output_path),
                "raw_trace_bytes": self.output_path.stat().st_size,
            }
        finally:
            self._active = False
            self.close()

    def close(self) -> None:
        if self.instance.exists():
            try:
                (self.instance / "tracing_on").write_text("0", encoding="ascii")
            except OSError:
                pass
            try:
                self.instance.rmdir()
            except OSError:
                pass


def _worker_barrier_intervals(
    backend_metrics: dict[str, Any],
) -> list[dict[str, Any]]:
    fields = backend_metrics.get("worker_trace_fields") or []
    required = {
        "node",
        "local_rank",
        "cpu_id",
        "linux_tid",
        "node_barrier_enter_ns",
        "node_barrier_exit_ns",
        "node_barrier_enter_thread_cpu_ns",
        "node_barrier_exit_thread_cpu_ns",
    }
    if not required.issubset(fields):
        missing = sorted(required.difference(fields))
        raise ValueError(f"worker trace lacks scheduler fields: {missing}")
    index = {name: position for position, name in enumerate(fields)}
    intervals: list[dict[str, Any]] = []
    for layer in backend_metrics.get("layers", []):
        for trace in layer.get("worker_traces", []):
            for row in trace.get("rows", []):
                start_ns = int(row[index["node_barrier_enter_ns"]])
                end_ns = int(row[index["node_barrier_exit_ns"]])
                cpu_start_ns = int(
                    row[index["node_barrier_enter_thread_cpu_ns"]]
                )
                cpu_end_ns = int(row[index["node_barrier_exit_thread_cpu_ns"]])
                if start_ns < 0 or end_ns < start_ns:
                    continue
                wall_ms = (end_ns - start_ns) / 1_000_000
                thread_cpu_ms = max(0, cpu_end_ns - cpu_start_ns) / 1_000_000
                intervals.append(
                    {
                        "layer_index": layer.get("layer_index"),
                        "call_index": trace.get("call_index"),
                        "node": int(row[index["node"]]),
                        "local_rank": int(row[index["local_rank"]]),
                        "cpu": int(row[index["cpu_id"]]),
                        "worker_comm": worker_comm(
                            int(row[index["cpu_id"]])
                        ),
                        "container_worker_tid": int(
                            row[index["linux_tid"]]
                        ),
                        "start_ns": start_ns,
                        "end_ns": end_ns,
                        "wall_ms": wall_ms,
                        "thread_cpu_ms": thread_cpu_ms,
                        "off_cpu_estimate_ms": max(0.0, wall_ms - thread_cpu_ms),
                    }
                )
    return intervals


def _resolve_worker_tid_mappings(
    intervals: Iterable[dict[str, Any]],
    events: Iterable[SchedulerEvent],
) -> tuple[dict[str, int], list[dict[str, Any]]]:
    """Resolve stable worker names to tracefs (host namespace) TIDs."""
    identities = {
        (row["worker_comm"], row["cpu"], row["container_worker_tid"])
        for row in intervals
    }
    expected = {(comm, cpu) for comm, cpu, _ in identities}
    candidates: dict[tuple[str, int], set[int]] = defaultdict(set)
    for event in events:
        if event.kind == "sched_switch":
            previous = (str(event.fields["prev_comm"]), event.cpu)
            following = (str(event.fields["next_comm"]), event.cpu)
            if previous in expected:
                candidates[previous].add(int(event.fields["prev_pid"]))
            if following in expected:
                candidates[following].add(int(event.fields["next_pid"]))
        else:
            target = (
                str(event.fields["comm"]),
                int(event.fields["target_cpu"]),
            )
            if target in expected:
                candidates[target].add(int(event.fields["pid"]))

    resolved: dict[str, int] = {}
    rows: list[dict[str, Any]] = []
    for comm, cpu, container_tid in sorted(
        identities, key=lambda item: (item[1], item[0], item[2])
    ):
        host_tids = sorted(candidates.get((comm, cpu), set()))
        status = (
            "resolved"
            if len(host_tids) == 1
            else ("not_observed" if not host_tids else "ambiguous")
        )
        if len(host_tids) == 1:
            resolved[comm] = host_tids[0]
        rows.append(
            {
                "comm": comm,
                "cpu": cpu,
                "container_tid": container_tid,
                "host_tid": host_tids[0] if len(host_tids) == 1 else None,
                "host_tid_candidates": host_tids,
                "status": status,
            }
        )
    return resolved, rows


def _state_category(previous_state: str) -> str:
    state = previous_state.rstrip("+")
    if state == "R":
        return "runnable_preempted"
    if state in {"S", "D", "I"}:
        return "sleeping_or_blocked"
    return "other"


def build_scheduler_attribution(
    backend_metrics: dict[str, Any], events: Iterable[SchedulerEvent]
) -> dict[str, Any]:
    """Attribute worker barrier wall time to tasks scheduled on its CPU."""
    intervals = _worker_barrier_intervals(backend_metrics)
    switches_by_cpu: dict[int, list[SchedulerEvent]] = defaultdict(list)
    wakeups_by_tid: dict[int, list[int]] = defaultdict(list)
    event_list: list[SchedulerEvent] = []
    parsed_events = 0
    for event in events:
        event_list.append(event)
        parsed_events += 1
        if event.kind == "sched_switch":
            switches_by_cpu[event.cpu].append(event)
    for cpu_events in switches_by_cpu.values():
        cpu_events.sort(key=lambda event: event.timestamp_ns)
    switch_timestamps = {
        cpu: [event.timestamp_ns for event in cpu_events]
        for cpu, cpu_events in switches_by_cpu.items()
    }
    host_tids, mapping_rows = _resolve_worker_tid_mappings(
        intervals, event_list
    )
    for event in event_list:
        if event.kind != "sched_switch":
            wakeups_by_tid[int(event.fields["pid"])].append(
                event.timestamp_ns
            )
    for timestamps in wakeups_by_tid.values():
        timestamps.sort()

    competitor_totals_ms: dict[tuple[int, str], float] = defaultdict(float)
    scheduling_periods: list[dict[str, Any]] = []
    attributed: list[dict[str, Any]] = []
    for interval in intervals:
        host_tid = host_tids.get(interval["worker_comm"])
        replacements: dict[tuple[int, str], float] = defaultdict(float)
        cpu_events = switches_by_cpu.get(interval["cpu"], [])
        timestamps = switch_timestamps.get(interval["cpu"], [])
        position = bisect_left(timestamps, interval["start_ns"])
        current_pid = host_tid
        current_comm = interval["worker_comm"]
        cursor_ns = interval["start_ns"]
        off_cpu_started_ns: int | None = None
        off_cpu_state: str | None = None
        while position < len(cpu_events):
            event = cpu_events[position]
            if event.timestamp_ns >= interval["end_ns"]:
                break
            if (
                host_tid is not None
                and current_pid is not None
                and current_pid != host_tid
                and event.timestamp_ns > cursor_ns
            ):
                duration_ms = (event.timestamp_ns - cursor_ns) / 1_000_000
                replacements[(current_pid, current_comm)] += duration_ms
                competitor_totals_ms[(current_pid, current_comm)] += (
                    duration_ms
                )

            previous_pid = int(event.fields["prev_pid"])
            next_pid = int(event.fields["next_pid"])
            if host_tid is not None and previous_pid == host_tid:
                off_cpu_started_ns = event.timestamp_ns
                off_cpu_state = str(event.fields["prev_state"])
            if (
                host_tid is not None
                and next_pid == host_tid
                and off_cpu_started_ns is not None
            ):
                worker_wakeups = wakeups_by_tid.get(host_tid, [])
                wakeup_position = bisect_left(
                    worker_wakeups, off_cpu_started_ns
                )
                wakeup_ns = (
                    worker_wakeups[wakeup_position]
                    if wakeup_position < len(worker_wakeups)
                    and worker_wakeups[wakeup_position]
                    <= event.timestamp_ns
                    else None
                )
                scheduling_periods.append(
                    {
                        "layer_index": interval["layer_index"],
                        "call_index": interval["call_index"],
                        "cpu": interval["cpu"],
                        "worker_comm": interval["worker_comm"],
                        "host_tid": host_tid,
                        "switch_out_ns": off_cpu_started_ns,
                        "switch_in_ns": event.timestamp_ns,
                        "duration_ms": (
                            event.timestamp_ns - off_cpu_started_ns
                        )
                        / 1_000_000,
                        "previous_state": off_cpu_state,
                        "category": _state_category(off_cpu_state or ""),
                        "wakeup_ns": wakeup_ns,
                        "blocked_before_wakeup_ms": (
                            (wakeup_ns - off_cpu_started_ns) / 1_000_000
                            if wakeup_ns is not None
                            else None
                        ),
                        "runnable_after_wakeup_ms": (
                            (event.timestamp_ns - wakeup_ns) / 1_000_000
                            if wakeup_ns is not None
                            else None
                        ),
                    }
                )
                off_cpu_started_ns = None
                off_cpu_state = None
            current_pid = next_pid
            current_comm = str(event.fields["next_comm"])
            cursor_ns = event.timestamp_ns
            position += 1
        if (
            host_tid is not None
            and current_pid is not None
            and current_pid != host_tid
            and interval["end_ns"] > cursor_ns
        ):
            duration_ms = (interval["end_ns"] - cursor_ns) / 1_000_000
            replacements[(current_pid, current_comm)] += duration_ms
            competitor_totals_ms[(current_pid, current_comm)] += duration_ms
        replacement_rows = [
            {"tid": tid, "comm": comm, "runtime_ms": runtime_ms}
            for (tid, comm), runtime_ms in sorted(
                replacements.items(), key=lambda item: item[1], reverse=True
            )
        ]
        attributed.append(
            {
                **interval,
                "host_worker_tid": host_tid,
                "mapping_status": (
                    "resolved" if host_tid is not None else "unresolved"
                ),
                "replacement_runtime": replacement_rows,
            }
        )

    off_cpu = [row["off_cpu_estimate_ms"] for row in attributed]
    attributed_runtime = [
        sum(item["runtime_ms"] for item in row["replacement_runtime"])
        for row in attributed
    ]
    worker_tids = set(host_tids.values())
    wakeup_count = sum(len(wakeups_by_tid.get(tid, [])) for tid in worker_tids)
    competitors = [
        {"tid": tid, "comm": comm, "runtime_ms": runtime_ms}
        for (tid, comm), runtime_ms in sorted(
            competitor_totals_ms.items(), key=lambda item: item[1], reverse=True
        )
    ]
    state_categories = sorted(
        {period["category"] for period in scheduling_periods}
    )
    state_stats = {}
    for category in state_categories:
        durations = [
            period["duration_ms"]
            for period in scheduling_periods
            if period["category"] == category
        ]
        state_stats[category] = {
            "count": len(durations),
            "total_ms": sum(durations),
            "mean_ms": sum(durations) / len(durations),
            "p95_ms": _percentile(durations, 0.95),
            "max_ms": max(durations),
        }
    return {
        "schema_version": 2,
        "parsed_scheduler_events": parsed_events,
        "switch_events": sum(len(items) for items in switches_by_cpu.values()),
        "worker_wakeup_events": wakeup_count,
        "worker_tid_mappings": mapping_rows,
        "resolved_worker_mappings": sum(
            row["status"] == "resolved" for row in mapping_rows
        ),
        "unresolved_worker_mappings": sum(
            row["status"] != "resolved" for row in mapping_rows
        ),
        "barrier_intervals": len(attributed),
        "barrier_off_cpu_ms": {
            "mean": sum(off_cpu) / len(off_cpu) if off_cpu else None,
            "p50": _percentile(off_cpu, 0.50),
            "p95": _percentile(off_cpu, 0.95),
            "max": max(off_cpu) if off_cpu else None,
        },
        "attributed_nonworker_runtime_ms": {
            "mean": (
                sum(attributed_runtime) / len(attributed_runtime)
                if attributed_runtime
                else None
            ),
            "p50": _percentile(attributed_runtime, 0.50),
            "p95": _percentile(attributed_runtime, 0.95),
            "max": max(attributed_runtime) if attributed_runtime else None,
        },
        "top_competitors": competitors[:50],
        "scheduling_periods": scheduling_periods,
        "scheduling_state_stats": state_stats,
        "slowest_barriers": sorted(
            attributed,
            key=lambda row: row["off_cpu_estimate_ms"],
            reverse=True,
        )[:100],
    }


def read_task_identity(
    tid: int, *, proc_root: Path = Path("/proc")
) -> dict[str, Any]:
    """Snapshot the process identity for a still-live scheduler task."""
    if tid == 0:
        return {"tid": 0, "tgid": 0, "name": "idle", "cmdline": ""}
    task_root = proc_root / str(tid)
    identity: dict[str, Any] = {"tid": tid}
    try:
        for line in (task_root / "status").read_text(
            encoding="utf-8", errors="replace"
        ).splitlines():
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            if key in {"Name", "Tgid", "Pid", "PPid", "Cpus_allowed_list"}:
                identity[key.lower()] = value.strip()
        cmdline = (task_root / "cmdline").read_bytes().replace(b"\0", b" ")
        identity["cmdline"] = cmdline.decode("utf-8", errors="replace").strip()
    except OSError:
        identity["exited_before_snapshot"] = True
    return identity


def _format_ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f} ms"


def render_scheduler_attribution_markdown(summary: dict[str, Any]) -> str:
    off_cpu = summary["barrier_off_cpu_ms"]
    attributed = summary["attributed_nonworker_runtime_ms"]
    capture = summary.get("capture") or {}
    lines = [
        "# CPU MoE Linux Scheduler Attribution",
        "",
        "## Capture coverage",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Parsed scheduler events | {summary['parsed_scheduler_events']} |",
        f"| `sched_switch` events | {summary['switch_events']} |",
        f"| Worker wakeup events | {summary['worker_wakeup_events']} |",
        f"| Worker barrier intervals | {summary['barrier_intervals']} |",
        f"| Resolved worker host-TID mappings | "
        f"{summary['resolved_worker_mappings']} |",
        f"| Unresolved worker host-TID mappings | "
        f"{summary['unresolved_worker_mappings']} |",
        "",
        "## Capture overhead",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Inference capture window | "
        f"{capture.get('capture_seconds', 0.0):.3f} s |",
        f"| Disable trace | {capture.get('disable_seconds', 0.0):.3f} s |",
        f"| Export raw trace | {capture.get('export_seconds', 0.0):.3f} s |",
        f"| Raw trace size | {capture.get('raw_trace_bytes', 0)} bytes |",
        "",
        "## Worker PID-namespace mapping",
        "",
        "| CPU | Worker comm | Container TID | Host TID | Status |",
        "| ---: | --- | ---: | ---: | --- |",
    ]
    for row in summary["worker_tid_mappings"]:
        host_tid = row["host_tid"] if row["host_tid"] is not None else "n/a"
        lines.append(
            f"| {row['cpu']} | `{row['comm']}` | {row['container_tid']} | "
            f"{host_tid} | {row['status']} |"
        )
    lines.extend(
        [
            "",
            "## Barrier scheduling delay",
            "",
            "| Metric | Mean | P50 | P95 | Max |",
            "| --- | ---: | ---: | ---: | ---: |",
            "| Worker wall minus thread CPU | "
            f"{_format_ms(off_cpu['mean'])} | "
            f"{_format_ms(off_cpu['p50'])} | "
            f"{_format_ms(off_cpu['p95'])} | "
            f"{_format_ms(off_cpu['max'])} |",
            "| Non-worker runtime observed on bound CPU | "
            f"{_format_ms(attributed['mean'])} | "
            f"{_format_ms(attributed['p50'])} | "
            f"{_format_ms(attributed['p95'])} | "
            f"{_format_ms(attributed['max'])} |",
            "",
            "## Worker switch-out states",
            "",
            "| State class | Periods | Total | Mean | P95 | Max |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
            *[
                f"| `{category}` | {stats['count']} | "
                f"{stats['total_ms']:.3f} ms | "
                f"{stats['mean_ms']:.3f} ms | "
                f"{stats['p95_ms']:.3f} ms | "
                f"{stats['max_ms']:.3f} ms |"
                for category, stats in summary[
                    "scheduling_state_stats"
                ].items()
            ],
            "",
            "## Top replacement tasks",
            "",
            "| TID | Comm | Overlap runtime | Process snapshot |",
            "| ---: | --- | ---: | --- |",
        ]
    )
    for row in summary["top_competitors"][:20]:
        identity = row.get("task_identity") or {}
        process = identity.get("tgid", "unknown")
        cmdline = identity.get("cmdline") or identity.get("name") or "unknown"
        cmdline = str(cmdline).replace("|", "\\|").replace("\n", " ")[:200]
        lines.append(
            f"| {row['tid']} | `{row['comm']}` | "
            f"{row['runtime_ms']:.3f} ms | TGID {process}: `{cmdline}` |"
        )
    lines.extend(
        [
            "",
            "## Slowest worker barriers",
            "",
            "| Layer | Call | CPU | Container TID | Host TID | Off-CPU | "
            "Top replacement |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in summary["slowest_barriers"][:30]:
        replacements = row["replacement_runtime"]
        top = (
            f"{replacements[0]['comm']}:{replacements[0]['tid']} "
            f"({replacements[0]['runtime_ms']:.3f} ms)"
            if replacements
            else "not captured"
        )
        lines.append(
            f"| {row['layer_index']} | {row['call_index']} | {row['cpu']} | "
            f"{row['container_worker_tid']} | "
            f"{row['host_worker_tid'] or 'n/a'} | "
            f"{row['off_cpu_estimate_ms']:.3f} ms | "
            f"`{top}` |"
        )
    lines.extend(
        [
            "",
            "`not captured` means either that worker's host-TID mapping was "
            "unresolved or the trace buffer did not contain enough switch "
            "events for the interval. Require resolved mappings, then "
            "increase the per-CPU buffer or verify the `mono` trace clock "
            "before drawing a conclusion.",
            "",
        ]
    )
    return "\n".join(lines)


def write_scheduler_trace_outputs(
    output_dir: Path,
    backend_metrics: dict[str, Any],
    raw_trace_path: Path,
    capture_metadata: dict[str, Any],
) -> dict[str, Any]:
    summary = build_scheduler_attribution(
        backend_metrics, iter_scheduler_events(raw_trace_path)
    )
    for competitor in summary["top_competitors"]:
        competitor["task_identity"] = read_task_identity(competitor["tid"])
    summary["capture"] = capture_metadata
    (output_dir / "scheduler_trace_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "scheduler_trace_summary.md").write_text(
        render_scheduler_attribution_markdown(summary), encoding="utf-8"
    )
    return summary

# CPU MoE Linux scheduler trace

## 1. Goal

The existing schema-v3 worker timeline proves that some `packed_numa_tp`
Decode workers spend `5--8 ms` off-CPU inside the NUMA-local W13-to-W2
barrier. It records the affected Linux TID and bound CPU, but it cannot name
the task which ran on that CPU while the worker was absent.

This benchmark-only trace adds that final attribution. During one measured
request it records kernel `sched_switch` events and `sched_wakeup` events
filtered to the uniquely named workers. The postprocessor intersects those
events with every worker's barrier interval and reports:

- the exact container-TID to tracefs host-TID mapping for every worker;
- which TID and `comm` replaced the MoE worker;
- how much of the barrier interval each replacement occupied;
- the replacement's TGID, process name and command line when it is still live;
- time for which the CPU ran the idle task;
- the slowest layer/call/worker/CPU combinations;
- capture coverage versus the independent `wall - thread CPU` estimate.

It does not change GEMV, weight placement, NUMA sharding, worker affinity,
barrier semantics or scheduler policy.

Container `gettid()` values cannot be compared directly with tracefs TIDs:
tracefs scheduler events use the host PID namespace. Each persistent worker is
therefore assigned a unique kernel `comm` (`vmoe_c<cpu>`). The postprocessor
matches that name and its fixed CPU in `sched_switch` before attributing any
runtime. An unresolved or ambiguous mapping is reported explicitly and never
falls back to the container TID.

The 2026-08-18 NPU3 run resolved `0/28` mappings because another runtime
component overwrote these worker names with generic `VLLM::Worker` names after
thread creation. The fail-closed behavior remains useful—it prevents false
attribution—but this mechanism must not currently be used to identify a
specific competing process. The project now uses the in-worker wall/thread-CPU
and involuntary-context-switch counters to establish preemption, and keeps this
trace only as an experimental diagnostic.

## 2. Capture mechanism and permissions

The host image currently has no `perf`, `trace-cmd` or `bpftrace`. The runner
therefore uses tracefs directly and creates a private instance under:

```text
/sys/kernel/tracing/instances/vllm_cpu_moe_<pid>_<timestamp>
```

Only CPUs used by active Decode workers are traced. With four workers on each
of seven NUMA nodes this is 28 CPUs, not the entire machine. The default tracefs
ring size is 8 MiB per online CPU; on the current 192-CPU host the private
instance may therefore reserve about 1.5 GiB even though only 28 rings receive
events. The instance is disabled and removed after its raw text trace has been
copied to the result directory.

Unrelated system wakeups are filtered in tracefs rather than written to the
raw trace. On the first unfiltered run they accounted for about one third of
909,187 events; removing them reduces export time without removing worker
switches, replacement-task transitions or matching worker wakeups.

Run as root. If tracefs is not mounted, mount it once on the host:

```bash
mountpoint /sys/kernel/tracing
mount -t tracefs nodev /sys/kernel/tracing
```

Do not run the second command when `mountpoint` already reports that tracefs
is mounted. The runner fails before loading the model if tracefs, scheduler
events or write permission are unavailable; it never mounts tracefs itself.

## 3. Real NPU profile

This version adds stable worker names to the optional CPU extension. Rebuild
that small extension once after switching to this branch; this does not rebuild
vLLM or the main vLLM Ascend plugin:

```bash
cd /workspace/lyt/vllm-ascend-kt
source /workspace/lyt/scripts/use-miniforge.sh
conda activate vllm-ascend-kt

python tools/build_cpu_moe_extension.py build_ext --inplace

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export ASCEND_RT_VISIBLE_DEVICES=3
export OMP_NUM_THREADS=1
export VLLM_ASCEND_CPU_MOE_PACKED_WEIGHTS_PATH=\
/workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct-cpu-experts-packed-n7

python benchmarks/cpu_moe_offload/run_cpu_profile.py \
  --model /workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct \
  --cpu-backend packed_numa_tp \
  --cpu-cpuset 0-23,48-191 \
  --cpu-threads 96 \
  --cpu-decode-threads-per-numa 4 \
  --cpu-decode-spin-us 5000 \
  --cpu-scheduler-trace \
  --input-tokens 128 \
  --output-tokens 16 \
  --repeats 1
```

`--cpu-scheduler-trace` implies `--cpu-worker-trace`. By default the runner
groups `--cpu-cpuset` through sysfs NUMA links and traces the first four active
worker CPUs in every node. The resolved list is written into capture metadata.
Override it only when reproducing a known topology:

```text
--scheduler-trace-cpus 0-3,48-51,72-75,96-99,120-123,144-147,168-171
```

If the observed replacement runtime covers much less than the independent
off-CPU estimate, or a slow barrier has no captured replacement, increase
`--scheduler-trace-buffer-kb` from `8192` to `16384`.
Start with one request because raw scheduler events are much larger than the
fixed worker timeline.

## 4. Outputs

Every `run-XX` directory additionally contains:

```text
scheduler_trace.txt           # raw tracefs events
scheduler_trace_summary.json  # machine-readable attribution
scheduler_trace_summary.md    # top competitors and slowest barriers
```

Read `scheduler_trace_summary.md` in this order:

1. require all worker PID-namespace mappings to be `resolved`;
2. compare worker `wall - thread CPU` with observed non-worker runtime;
3. inspect runnable-preempted versus sleeping/blocked switch-out states;
4. inspect the top replacement TID/comm;
5. distinguish `swapper/<cpu>:0` idle time from an actual runnable competitor;
6. confirm the slowest barriers have capture coverage before changing affinity.

Interpretation:

- `runnable_preempted` (`prev_state=R/R+`) means the worker remained runnable;
  this is expected when the current `TeamBarrier` calls
  `std::this_thread::yield()`, so zero worker wakeup events is not by itself a
  capture failure;
- `sleeping_or_blocked` (`S/D/I`) means the worker stopped being runnable;
  matching wakeup events then separate blocked time from post-wakeup runqueue
  delay;
- replacement runtime close to off-CPU time and a stable CANN/PyTorch/vLLM
  TID confirms same-CPU runqueue competition;
- mostly idle runtime after a worker switch-out points toward yield, blocking
  or wakeup latency rather than a competing compute thread;
- missing replacement runtime means capture loss or clock mismatch and is not
  evidence that the CPU was idle; IRQ, virtualization steal time and other
  execution not represented by `sched_switch` also appear as an attribution
  coverage gap;
- small scheduler delay with low bandwidth means the remaining bottleneck is
  GEMV, memory placement or shard shape rather than Linux scheduling.

The request wall clock now stops immediately when `llm.generate` returns.
Trace disable and raw-text export are reported separately as
`disable_seconds` and `export_seconds`; large-file export no longer inflates
TTFT, ITL or request wall time. The trace itself still adds scheduler-event
recording overhead. Use it for attribution only and use the matching untraced
run for headline throughput.

## 5. CPU-only parser test

```bash
cd /workspace/lyt/vllm-ascend-kt
TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
python -m pytest -q \
  tests/ut/benchmarks/test_cpu_moe_scheduler_trace.py \
  tests/ut/benchmarks/test_cpu_moe_worker_trace.py
```

The synthetic trace verifies CPU-list/NUMA selection, ftrace parsing, worker
TID matching, idle-time accounting and replacement-task aggregation without
requiring tracefs or an NPU.

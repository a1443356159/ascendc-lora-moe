# CPU MoE Linux scheduler trace

## 1. Goal

The existing schema-v3 worker timeline proves that some `packed_numa_tp`
Decode workers spend `5--8 ms` off-CPU inside the NUMA-local W13-to-W2
barrier. It records the affected Linux TID and bound CPU, but it cannot name
the task which ran on that CPU while the worker was absent.

This benchmark-only trace adds that final attribution. During one measured
request it records the kernel `sched_switch`, `sched_wakeup` and, when
available, `sched_wakeup_new` events. The postprocessor intersects those
events with every worker's barrier interval and reports:

- which TID and `comm` replaced the MoE worker;
- how much of the barrier interval each replacement occupied;
- the replacement's TGID, process name and command line when it is still live;
- time for which the CPU ran the idle task;
- the slowest layer/call/worker/CPU combinations;
- capture coverage versus the independent `wall - thread CPU` estimate.

It does not change GEMV, weight placement, NUMA sharding, worker affinity,
barrier semantics or scheduler policy.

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

Run as root. If tracefs is not mounted, mount it once on the host:

```bash
mountpoint /sys/kernel/tracing
mount -t tracefs nodev /sys/kernel/tracing
```

Do not run the second command when `mountpoint` already reports that tracefs
is mounted. The runner fails before loading the model if tracefs, scheduler
events or write permission are unavailable; it never mounts tracefs itself.

## 3. Real NPU profile

Use the already-built optional CPU extension and offline-packed artifact. No
extension rebuild is required for this Python-only scheduler trace:

```bash
cd /workspace/lyt/vllm-ascend-kt
source /workspace/lyt/scripts/use-miniforge.sh
conda activate vllm-ascend-kt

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

1. compare worker `wall - thread CPU` with observed non-worker runtime;
2. inspect the top replacement TID/TGID/command line;
3. check whether the same process repeatedly occupies several worker CPUs;
4. distinguish `swapper/<cpu>:0` idle time from an actual runnable competitor;
5. confirm the slowest barriers have capture coverage before changing affinity.

Interpretation:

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

The trace itself adds scheduler-event recording and large-file output. Use it
for attribution only; use the matching untraced run for headline throughput.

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

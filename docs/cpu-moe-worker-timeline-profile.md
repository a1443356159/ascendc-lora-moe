# CPU MoE per-worker timeline profiler

## 1. Purpose

Existing CPU MoE profile data reports one aggregate time per layer. In the
`packed_numa_tp` Decode path it cannot distinguish among these causes:

- one NUMA node is consistently slower;
- workers inside a node finish W13 at different times and wait at the node
  barrier;
- W2 finishes unevenly across NUMA nodes and delays output-ready publication;
- a worker is runnable but descheduled by another task;
- a worker voluntarily yields or blocks while waiting for a peer;
- the final single-worker reduction is material;
- logical weight bandwidth is low on every node rather than on one straggler.

This profiler adds a low-frequency software timeline at persistent-worker
phase boundaries. It is diagnostic instrumentation, not a default runtime
feature.

## 2. Instrumentation and overhead boundary

For each active Decode worker and MoE layer, C++ writes one fixed 26-column
`int64` row. Every worker owns its row, so collection needs no lock or atomic
queue. The recorded intervals are:

```text
worker start
  -> W13 + SiLU complete
  -> node barrier exit
  -> W2 complete
  -> node completion publish (one worker per node)
  -> reduction begin/end (only the last node worker)
  -> final useful write
```

The same row also records:

- the persistent worker's Linux TID, configured CPU, NUMA node and local rank;
- the exact per-worker generation-publication time and whether the worker was
  parked when the executor dispatched that layer;
- `CLOCK_THREAD_CPUTIME_ID` at worker start, W13 completion, node-barrier exit,
  W2 start/end and worker completion;
- per-thread voluntary and involuntary context-switch counters at worker start
  and completion, read with `getrusage(RUSAGE_THREAD)`.

For each interval, the renderer computes:

```text
off-CPU estimate = wall time - Linux thread CPU time
```

This distinguishes useful or spinning CPU time from time that the worker was
not executing. It does not identify the competing thread; kernel
`sched_switch` tracing would still be required for that final attribution.

There is no per-token route trace, per-GEMV event, printf, file I/O, or Python
callback inside the C++ worker loop. Context-switch counters are sampled only
twice per worker/layer. When the feature is disabled, the trace tensor is empty
and none of the thread CPU clock, TID or `getrusage` calls execute. When
enabled, Python copies the small fixed tensor after each layer forward;
therefore compare traced and untraced runs before treating small differences
as real performance changes.

The feature is limited to `packed_numa_tp` and `hidden_states.shape[0] == 1`.
Prefill keeps the existing aggregate profile.

## 3. Build and CPU correctness test

The operator ABI is now:

```text
cpu_moe_packed_forward_numa_tp_decode_last_arriver_sched_trace
```

The optional CPU MoE extension must be rebuilt once:

```bash
cd /workspace/lyt/vllm-ascend-kt
python tools/build_cpu_moe_extension.py build_ext --inplace

TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
python -m pytest -q \
tests/ut/ops/fused_moe/cpu_offload/test_numa_extension.py
```

An old `.so` fails explicitly with the missing operator name rather than
silently running without instrumentation.

## 4. Real profile command

Use NPU3 and the CPU set that excludes its CANN/ACL CPU block:

```bash
cd /workspace/lyt/vllm-ascend-kt
export ASCEND_RT_VISIBLE_DEVICES=3
export OMP_NUM_THREADS=1
export VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH=\
/workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct-cpu-experts-fp32

python benchmarks/cpu_moe_offload/run_cpu_profile.py \
  --model /workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct \
  --cpu-backend packed_numa_tp \
  --cpu-cpuset 0-23,48-191 \
  --cpu-threads 96 \
  --cpu-decode-threads-per-numa 4 \
  --cpu-worker-trace \
  --input-tokens 128 \
  --output-tokens 16 \
  --repeats 3
```

The runner automatically sets `VLLM_ASCEND_CPU_MOE_WORKER_TRACE=1`. The
environment variable defaults to `0`, accepts only `0/1`, is non-sensitive,
and is read once when the CPU MoE method is constructed.

## 5. Outputs and interpretation

Every `run-XX` directory contains:

```text
cpu_worker_trace.json
cpu_worker_trace_summary.json
cpu_worker_trace_summary.md
```

Open `cpu_worker_trace.json` in <https://ui.perfetto.dev/> or
`chrome://tracing`. Each process row represents a NUMA node. Each thread row is
an actual persistent-worker Linux TID and its name contains the configured CPU
and NUMA node. W13, node-barrier and W2 events include `thread_cpu_ms` and
`off_cpu_estimate_ms` arguments.

Read the Markdown table in this order:

1. `W13+SiLU p50 ms` and `W2 p50 ms`: node-local stage makespan;
2. `node barrier p95 ms`: imbalance among workers in the same NUMA node;
3. `completion publish p95 ms`: node-last-arriver publication overhead;
4. `W13/W2 p50 GB/s`: logical FP32 expert bytes divided by stage makespan;
5. `Scheduler delay by NUMA`: dispatch-to-callback delay, parked-worker ratio,
   worst-worker off-CPU time in W13, barrier, W2 and the full worker lifetime,
   plus voluntary/involuntary context switches;
6. `Worker threads with the largest scheduling delay`: the exact Linux TID,
   CPU and NUMA placement of recurring stragglers;
7. slowest layer calls: output-ready lag, reduction time, off-CPU time and
   whether the tail
   is concentrated in specific layers and nodes.

The GB/s values are effective lower-level software metrics, not physical DDR
read counters. A large node barrier identifies local load imbalance or page
placement as the immediate problem. A large output-ready lag identifies
completion publication or final reduction. Uniformly low GB/s with small
synchronization delays instead points toward the local GEMV/kernel or too-fine
shard shape.

Interpret the new scheduler fields conservatively:

- large off-CPU time plus nonzero involuntary context switches strongly
  indicates preemption or runnable contention on the bound CPU;
- large `dispatch max` when `parked` is high points toward wakeup/runqueue
  latency; the same delay with `parked` near zero means a hot runnable worker
  still failed to receive CPU promptly;
- large off-CPU time plus voluntary switches points toward `sched_yield`,
  blocking or an explicit sleep/wakeup path;
- large wall time with almost equal thread CPU time means the worker was
  executing, so the cost is computation, active spinning or coherence traffic
  rather than scheduler delay;
- a large start skew accompanied by W13 off-CPU time means the worker started
  the callback and was then descheduled; start skew alone cannot prove which
  runnable task displaced it.

For overhead control, run one otherwise identical profile without
`--cpu-worker-trace`. If the traced steady-state Decode backend time differs by
more than 5%, use the untraced run for headline throughput and the traced run
only for relative worker/NUMA diagnosis.

## 6. Historical schema-v1 result

The first NPU3 run below was captured before last-arriver completion and uses
the historical global-barrier schema. It remains useful as the baseline but is
not directly parseable by the current schema-v3 renderer:

```text
/workspace/lyt/results/cpu-moe-profile/
  20260817T045229Z-p0-in128-out16-r3
```

It captured 720 Decode layer calls per request. Across the three requests, the
28-worker start fan-out was `2.89-3.21 ms` at P50 and `14.19-15.91 ms` at P95.
NUMA7 was the final W2 arrival in 1131/2160 calls (52.4%), and NUMA5 in another
496 calls (23.0%). NUMA7 CPU171/local-rank3 alone reached `14.1-15.6 ms` P95
start delay, while workers on NUMA0-4 normally started within about `0.02 ms`.

Once started, the NUMA7 critical W13 worker normally completed in about
`1.2-1.35 ms`; it was not a slow compute node. The early nodes instead waited
`12-15 ms` at the global barrier at P95. An inferred synchronized compute path
was about `3.0-3.2 ms/layer` at P50, versus an observed `8.3-8.6 ms/layer`.
This identifies worker dispatch/wakeup skew as roughly half of Decode backend
wall time.

The traced run reached `1.687-1.820 token/s` in its stable range versus about
`1.897 token/s` median in the preceding untraced run, so trace overhead is
approximately 8%. Headline throughput therefore remains the untraced result;
the per-worker ordering and barrier diagnosis remain actionable.

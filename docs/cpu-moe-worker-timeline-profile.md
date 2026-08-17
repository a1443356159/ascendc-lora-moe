# CPU MoE per-worker timeline profiler

## 1. Purpose

Existing CPU MoE profile data reports one aggregate time per layer. In the
`packed_numa_tp` Decode path it cannot distinguish among these causes:

- one NUMA node is consistently slower;
- workers inside a node finish W13 at different times and wait at the node
  barrier;
- W2 finishes unevenly across NUMA nodes and creates a large global wait;
- the final single-worker reduction is material;
- logical weight bandwidth is low on every node rather than on one straggler.

This profiler adds a low-frequency software timeline at persistent-worker
phase boundaries. It is diagnostic instrumentation, not a default runtime
feature.

## 2. Instrumentation and overhead boundary

For each active Decode worker and MoE layer, C++ writes one fixed 12-column
`int64` row. Every worker owns its row, so collection needs no lock or atomic
queue. The recorded intervals are:

```text
worker start
  -> W13 + SiLU complete
  -> node barrier exit
  -> W2 complete
  -> global barrier exit
  -> reduction begin/end (only the owner worker)
  -> worker done
```

There is no per-token route trace, per-GEMV event, printf, file I/O, or Python
callback inside the C++ worker loop. When the feature is disabled, the trace
tensor is empty and no trace clock calls execute. When enabled, Python copies
the small fixed tensor after each layer forward; therefore compare traced and
untraced runs before treating small differences as real performance changes.

The feature is limited to `packed_numa_tp` and `hidden_states.shape[0] == 1`.
Prefill keeps the existing aggregate profile.

## 3. Build and CPU correctness test

The operator ABI is now:

```text
cpu_moe_packed_forward_numa_tp_decode_worker_trace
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
`chrome://tracing`. Each process row represents a NUMA node and each thread row
is the actual bound Linux CPU ID.

Read the Markdown table in this order:

1. `W13+SiLU p50 ms` and `W2 p50 ms`: node-local stage makespan;
2. `node barrier p95 ms`: imbalance among workers in the same NUMA node;
3. `global barrier p95 ms`: imbalance among NUMA nodes after W2;
4. `W13/W2 p50 GB/s`: logical FP32 expert bytes divided by stage makespan;
5. slowest layer calls: whether the tail is concentrated in specific layers
   and nodes.

The GB/s values are effective lower-level software metrics, not physical DDR
read counters. A large barrier on one node identifies load imbalance or page
placement as the immediate problem. Uniformly low GB/s with small barriers
instead points toward the local GEMV/kernel or too-fine shard shape.

For overhead control, run one otherwise identical profile without
`--cpu-worker-trace`. If the traced steady-state Decode backend time differs by
more than 5%, use the untraced run for headline throughput and the traced run
only for relative worker/NUMA diagnosis.

## 6. First real result

The first NPU3 run is stored at:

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

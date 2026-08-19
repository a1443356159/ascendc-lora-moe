# Qwen3-VL CPU MoE Offload Baseline

This directory contains a deliberately small offline harness for correctness and
single-request performance measurements of the CPU MoE offload MVP. It loads the
model once, runs the selected workload sequentially, and writes machine-readable
results after every request.

The workload is text-only. The runner initializes Qwen3-VL with
`language_model_only=True`, so image/video encoder cache profiling is skipped.

## Scope

The offload mode is restricted to the MVP configuration:

```text
one NPU, TP=1, EP=1, PP=1, eager mode
unquantized BF16 checkpoint with optional persistent FP32 CPU expert sidecar
all routed experts on the torch_reference CPU backend
```

The harness measures absolute behavior of the current reference backend. It is
not a production throughput benchmark. The offline API exposes TTFT, decode
duration, and mean ITL through vLLM request metrics, but not the per-token samples
needed for p50/p90/p99 ITL. Add an online streaming benchmark later when those
percentiles become an optimization acceptance criterion.

## Environment

Run from a real NPU container terminal, not the Codex sandbox:

```bash
source /workspace/lyt/use-miniforge.sh
conda activate vllm-ascend-kt

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export ASCEND_RT_VISIBLE_DEVICES=0
export SOC_VERSION=ascend910b2
export VLLM_VERSION=0.22.1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ALLOW_INSECURE_SERIALIZATION=1
export VLLM_BATCH_INVARIANT=0
export TASK_QUEUE_ENABLE=1
export OMP_NUM_THREADS=1
```

The routing-profile runner uses vLLM V1 `LLM.apply_model()` to reset and read
worker-local counters. vLLM serializes that callable with cloudpickle only when
`VLLM_ALLOW_INSECURE_SERIALIZATION=1`. Use this setting only for this trusted,
local offline runner; do not expose an engine with insecure serialization to
untrusted RPC clients.

The script sets the CPU MoE variables for `--mode offload`. Set timing logs
explicitly if needed:

```bash
export VLLM_ASCEND_CPU_MOE_LOG_TIMINGS=1
```

Use a local model path:

```bash
export CPU_MOE_MODEL=/path/to/Qwen3-VL-30B-A3B-Instruct
```

## Persistent FP32 CPU expert weights

The NPU side continues to load the original model in BF16. Only the 48 routed
MoE expert FFN layers can be stored in a separate FP32 CPU sidecar. Attention,
router, vision encoder, and dense NPU weights are not converted.

Validate the local checkpoint and estimate the output size without writing:

```bash
python tools/convert_cpu_moe_experts_fp32.py \
  --model "${CPU_MOE_MODEL}" \
  --output /path/to/Qwen3-VL-30B-A3B-Instruct-cpu-experts-fp32 \
  --dry-run
```

The current Qwen3-VL-30B-A3B checkpoint produces 48 layer files totaling about
108 GiB. Run the conversion once:

```bash
python tools/convert_cpu_moe_experts_fp32.py \
  --model "${CPU_MOE_MODEL}" \
  --output /path/to/Qwen3-VL-30B-A3B-Instruct-cpu-experts-fp32
```

An interrupted conversion can validate completed layers and continue with:

```bash
python tools/convert_cpu_moe_experts_fp32.py \
  --model "${CPU_MOE_MODEL}" \
  --output /path/to/Qwen3-VL-30B-A3B-Instruct-cpu-experts-fp32 \
  --resume
```

Enable persistent FP32 weights for CPU offload runs:

```bash
export VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH=\
/path/to/Qwen3-VL-30B-A3B-Instruct-cpu-experts-fp32
```

The original BF16 checkpoint is still the `--model` path. During weight
post-processing, each CPU expert layer is replaced by its validated FP32
sidecar tensors. With the variable unset, the original BF16 storage and
per-active-expert FP32 conversion remain unchanged. A configured sidecar never
falls back silently when its model fingerprint, dtype, shape, or layer files do
not match.

### Offline-packed `packed_numa_tp` weights

The FP32 sidecar still requires two full runtime packing passes: owner-EP for
Prefill and intermediate-sharded NUMA-TP for Decode. Prepare both layouts once
when repeated engine startup matters. Use the same CPU set and runtime thread
count that will be used by vLLM:

```bash
python tools/convert_cpu_moe_experts_packed.py \
  --model "${CPU_MOE_MODEL}" \
  --fp32-sidecar \
    /workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct-cpu-experts-fp32 \
  --output \
    /workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct-cpu-experts-packed-n7 \
  --cpu-set 0-143,168-191 \
  --runtime-threads 24 \
  --threads 24 \
  --dry-run
```

Remove `--dry-run` to write the files. The converter prints progress for each
layer and phase; `--resume` validates finished files before continuing. The
artifact contains both packed copies and is therefore about twice the FP32
sidecar size. It is compatible with another CPU set only when the resolved
NUMA node count is unchanged.

At runtime, select the packed artifact instead of the row-major FP32 sidecar:

```bash
unset VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH
export VLLM_ASCEND_CPU_MOE_PACKED_WEIGHTS_PATH=\
/workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct-cpu-experts-packed-n7
```

Only `packed_numa_tp` accepts this variable. Each layer maps its four validated
safetensors tensors as read-only sources and skips both online packing
operators. Persistent topology-bound workers then copy the already-packed
owner-EP and NUMA-TP shards into anonymous runtime memory. These first writes
recreate physical NUMA placement for the current process; NUMA page ownership
cannot be persisted in the artifact itself. The source checkpoint fingerprint,
model dimensions, dtype, kernel layout version, and runtime NUMA node count
must all match.

The engine logs bytes, elapsed time, and copy bandwidth for every relocated
layer. This adds one sequential startup copy and a transient source/destination
memory peak, but it does not transpose or repack weights. The owner copy places
each complete expert on its Prefill owner node, while the NUMA-TP copy places
each Decode shard on the node represented by its leading index. This version
still does not bypass the original vLLM checkpoint loader.

To verify physical placement rather than infer it from bandwidth, add
`--cpu-numa-page-audit` to `run_cpu_profile.py`. The profiler queries sampled
pages after engine load, after configured warmups, and after measured requests,
then writes `numa_page_audit.json` and `numa_page_audit_summary.md`. Linux
`move_pages` is used in query-only mode; pages are not migrated and audit time
is outside request timing. See `docs/cpu-moe-numa-page-audit.md` for the exact
command and expected-node to actual-node matrix interpretation.

If the model is not present yet, download it from ModelScope with the workspace
helper. It uses a separate Python environment under `/workspace/lyt/.venvs`, so
it does not change the vLLM environment:

```bash
/workspace/lyt/scripts/download-qwen3-vl-30b-a3b-instruct.sh
export CPU_MOE_MODEL=/workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct
```

## Inspect a workload without loading the model

```bash
python benchmarks/cpu_moe_offload/run_offline.py \
  --model "${CPU_MOE_MODEL}" \
  --suite all \
  --print-plan
```

## Correctness smoke test

This runs two deterministic arithmetic prompts and one short natural-language
prompt. Arithmetic passes when the expected integer appears in a non-empty
completion.

```bash
python benchmarks/cpu_moe_offload/run_offline.py \
  --model "${CPU_MOE_MODEL}" \
  --mode offload \
  --suite correctness
```

## Staged performance tests

Start with short requests:

```bash
python benchmarks/cpu_moe_offload/run_offline.py \
  --model "${CPU_MOE_MODEL}" \
  --mode offload \
  --suite smoke
```

The smoke suite contains:

| Case | Input | Output | Purpose |
| --- | ---: | ---: | --- |
| p0 | 128 | 16 | startup smoke |
| p1 | 1K | 128 | initial decode baseline |
| p2 | 4K | 32 | medium prefill |

Run the long-context gates separately:

```bash
python benchmarks/cpu_moe_offload/run_offline.py \
  --model "${CPU_MOE_MODEL}" \
  --mode offload \
  --suite long
```

The long suite contains p3 (16K/1) and p4 (16K/128). The target p5 case is
intentionally excluded. Run it only after p4 finishes and its decode rate gives
an acceptable projected duration. When P4 metrics are available, `summary.md`
automatically estimates the P5 duration from P4 TTFT and mean ITL:

```bash
python benchmarks/cpu_moe_offload/run_offline.py \
  --model "${CPU_MOE_MODEL}" \
  --mode offload \
  --cases p5 \
  --allow-p5
```

`ignore_eos=True` is used only for performance cases so their requested output
length is stable. Correctness prompts respect EOS.

## Startup profiling budget

The default vLLM `LLM` configuration can profile thousands of language-model
tokens during startup. That is prohibitively slow when every routed expert uses
the CPU reference backend. This runner instead uses:

| Selected workload | Default `max_num_batched_tokens` |
| --- | ---: |
| correctness only | 128 |
| p0 only | 128 |
| any larger performance case | at most 1024 |

Long prompts are handled through chunked prefill. Override the budget when a
specific scheduler configuration is part of the measurement:

```bash
python benchmarks/cpu_moe_offload/run_offline.py \
  --model "${CPU_MOE_MODEL}" \
  --mode offload \
  --suite long \
  --max-num-batched-tokens 2048
```

Offload mode also forces `VLLM_BATCH_INVARIANT=0`: the current Ascend
batch-invariant linear path only accepts 2D inputs and is not compatible with
the Qwen3-VL CPU MoE MVP.

## Full-NPU reference

When a full-NPU baseline requires two devices, it can be recorded with:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1

python benchmarks/cpu_moe_offload/run_offline.py \
  --model "${CPU_MOE_MODEL}" \
  --mode baseline \
  --suite correctness \
  --tensor-parallel-size 2 \
  --enable-expert-parallel
```

This is useful for output-quality reference, but it is not an apples-to-apples
performance comparison with the one-NPU offload MVP. Preserve the topology in
the result metadata.

## Outputs

Each invocation creates:

```text
/workspace/lyt/results/cpu-moe-offload/<timestamp>-<mode>-<suite>/
├── environment.json
├── results.jsonl
├── run.json
└── summary.md
```

`results.jsonl` is appended after every request so partial results survive a
later long-running case failure. Approximate peak RSS is sampled across the
driver process and its child processes. NPU memory should be recorded separately
with `npu-smi` until a stable programmatic sampler is added.

## CPU-only helper tests

```bash
pytest -q tests/ut/benchmarks/test_cpu_moe_offload_common.py
```

## Routed-expert heatmaps

`run_routing_profile.py` collects logical routed-expert frequencies without
moving expert computation to CPU. The primary profiling mode uses the existing
two-NPU full-model topology (`TP=2`, expert parallelism enabled) and keeps the
histogram counters on NPU until each task group finishes.

Inspect the built-in text smoke workload without loading a model:

```bash
python benchmarks/cpu_moe_offload/run_routing_profile.py \
  --model "${CPU_MOE_MODEL}" \
  --mode npu \
  --suite text \
  --profile-size smoke \
  --print-plan
```

Run the full built-in text profile on two NPUs:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1

python benchmarks/cpu_moe_offload/run_routing_profile.py \
  --model "${CPU_MOE_MODEL}" \
  --mode npu \
  --suite text \
  --profile-size full
```

Remote-sensing images are supplied through a local JSONL manifest. The
repository does not download or bundle a dataset. Paths are resolved relative
to the manifest:

```json
{"id":"scene-001","task":"scene_classification","prompt":"判断主要场景类别并给出依据。","images":["images/scene-001.png"],"max_tokens":32}
{"id":"change-001","task":"temporal_change_detection","prompt":"指出两期影像最明显的变化。","images":["images/before.png","images/after.png"],"max_tokens":48}
```

Supported image tasks are `scene_classification`, `object_inventory`,
`spatial_relation`, `detailed_caption`, and `temporal_change_detection`. The
first four require one image; temporal change detection requires two.

```bash
python benchmarks/cpu_moe_offload/run_routing_profile.py \
  --model "${CPU_MOE_MODEL}" \
  --mode npu \
  --suite all \
  --manifest /path/to/remote-sensing-cases.jsonl \
  --profile-size full
```

The default `count` mode launches one histogram update per MoE layer. Use
`--stats-metrics count_and_mass` only when routing-weight mass is required.
Worker-local snapshots, task aggregates, Top-8/16/32 slot coverage, optional
routing-mass coverage, and the general-vs-remote distribution comparison are
written below:

```text
/workspace/lyt/results/moe-routing-profile/<run>/routing_stats/
```

## CPU MoE HPC profile

CPU performance profiling is intentionally separate from routed-expert task
analysis. `run_cpu_profile.py` loads one engine and executes the same
deterministic token workload three times by default. It disables routing
histograms and enables detailed operation timing inside the selected CPU
backend. Prefix caching is disabled, and the phase/backend counters are reset
before every request, so each run is measured independently.

Inspect the plan without loading the model:

```bash
python benchmarks/cpu_moe_offload/run_cpu_profile.py \
  --model "${CPU_MOE_MODEL}" \
  --print-plan
```

Build and select the optimized packed backend (this does not rebuild the main
vLLM Ascend extension):

```bash
python tools/build_cpu_moe_extension.py build_ext --inplace

export VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH=\
/workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct-cpu-experts-fp32

python benchmarks/cpu_moe_offload/run_cpu_profile.py \
  --model "${CPU_MOE_MODEL}" \
  --cpu-backend packed_neon \
  --cpu-threads 20 \
  --input-tokens 128 \
  --output-tokens 16 \
  --repeats 3
```

`packed_neon` requires the FP32 sidecar and fails closed when it is missing.
The sidecar remains row-major on disk. Each layer is packed once during model
loading into `[E,N/4,K,4]`; inference then executes route bucketing, dynamic
expert-parallel W13/SwiGLU/W2 tasks, and weighted reduction in one C++ call.
The default backend remains `torch_reference`.

### Large-scale NUMA backend

`packed_numa` keeps the same packed FP32 kernels but changes scheduling and
weight placement. Experts are deterministically sharded across the selected
NUMA nodes. One process-wide executor creates and pins its workers once, then
all 48 MoE layers reuse it. Decode retains the cooperative expert path and
assigns at most four local workers to one expert. Prefill uses phased per-node
atomic queues for W13 input packing, Gate/Up projection ranges, activation,
W2 input packing, and W2 projection ranges. Projection work is split into
four-column-aligned ranges of about 96 columns, so workers can cooperate on an
expert without creating nested thread teams. Node barriers only separate true
W13/activation/W2 dependencies. After W2, active workers own distinct tokens
for weighted reduction. Only workers used by the current routing plan wake up.
Weight-packing threads remain pinned while first-touching each expert's output
pages.

The phased scheduler changes the optional extension ABI. Rebuild the small CPU
extension after switching to this branch; `packed_numa` fails closed if only
the older whole-expert operator is installed.

The backend requires an explicit CPU list so it cannot silently occupy CANN,
ACL, or IRQ cores. On the current 8-node machine, NPU0 uses node6 cores
144–167. A first large-scale experiment can use the other seven nodes:

```bash
python tools/build_cpu_moe_extension.py build_ext --inplace

export VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH=\
/workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct-cpu-experts-fp32

python benchmarks/cpu_moe_offload/run_cpu_profile.py \
  --model "${CPU_MOE_MODEL}" \
  --cpu-backend packed_numa \
  --cpu-cpuset 0-143,168-191 \
  --cpu-threads 168 \
  --input-tokens 128 \
  --output-tokens 16 \
  --repeats 3
```

Confirm the real CANN binding before copying this CPU list. Threads smaller
than the listed CPU count are selected evenly across its NUMA nodes. Use
`packed_neon --cpu-threads 20` as the existing same-model baseline. Validate
the rebuilt persistent path with 24 threads first, then profile 168 threads;
do not assume all cores are beneficial until the real result confirms it. The
profile records the resolved CPU IDs, node offsets, threads per node, and
persistent executor worker/bind/submission statistics. See
`docs/cpu-moe-prefill-scheduling-numa-sharding-plan.md` for the current
scheduler and acceptance details.

### Decode-first NUMA tensor parallel backend

`packed_numa_tp` is an opt-in experiment that shards every expert's
intermediate dimension across all selected NUMA nodes. Single-token Decode
reads node-local W13/W2 shards on every node and reduces partial outputs;
multi-token Prefill retains the proven `packed_numa` phased owner-EP path.
The first version intentionally keeps both packed layouts, so expect roughly
twice the packed CPU expert memory and a longer model load.

After rebuilding the optional extension, replace `--cpu-backend packed_numa`
with `--cpu-backend packed_numa_tp` in the profile command above. Keep the
model, CPU set, thread count, input/output lengths, and repeats identical for
the baseline comparison. Detailed architecture, limitations, and acceptance
criteria are in `docs/cpu-moe-numa-tp-implementation.md`.

#### Decode weighted-reduction microbenchmark

The standalone benchmark compares the previous column-major scalar reduction
with the production row-major NEON helper. Its defaults reproduce the
Qwen3-VL-30B-A3B Decode shape: 7 NUMA shards, Top-K 8 and hidden size 2048.

```bash
g++ -O3 -march=native -std=c++17 \
  -I csrc/cpu_moe \
  benchmarks/cpu_moe_offload/benchmark_weighted_reduction.cpp \
  -o /tmp/cpu_moe_weighted_reduction_benchmark
taskset -c 0 /tmp/cpu_moe_weighted_reduction_benchmark
```

The benchmark exits non-zero unless the optimized and reference FP32 outputs
are exactly equal. It isolates memory access and vectorization only; use the
full detailed profile's `weighted_reduction` field for end-to-end acceptance.

The lightweight Decode experiment additionally accepts:

```text
--cpu-decode-threads-per-numa 4
--cpu-decode-spin-us 5000
```

This limits only the active M=1 NUMA-TP workers on each node. The persistent
pool and multi-token Prefill still use `--cpu-threads` and the full selected
topology. Start with 4; test 2 and 8 only if the first complete profile is
competitive. See `docs/cpu-moe-lightweight-numa-tp.md` for the exact stop
gate and comparison commands.

The spin budget keeps those active Decode workers polling between nearby MoE
layers before they fall back to condition-variable sleep. `5000` microseconds
is the default; use `0` to reproduce the old sleep-after-each-layer baseline.
See `docs/cpu-moe-hybrid-spin-executor.md` for the synchronization design,
resource cost, and A/B acceptance criteria.

Run the default P0 workload (`128` input tokens, `16` forced output tokens):

```bash
export ASCEND_RT_VISIBLE_DEVICES=0

python benchmarks/cpu_moe_offload/run_cpu_profile.py \
  --model "${CPU_MOE_MODEL}" \
  --input-tokens 128 \
  --output-tokens 16 \
  --repeats 3
```

`--repeats` defaults to `3`. Run 1 includes the first measured access to the
loaded CPU expert weights; Runs 2 and 3 show whether page cache, NUMA
first-touch, or another warm-state effect changes performance. This is one
model load followed by three requests, not three model startups.

The profiler writes:

```text
/workspace/lyt/results/cpu-moe-profile/<run>/
├── environment.json
├── requests.json
├── cpu_profile.json
├── cpu_profile_summary.md
├── run-01/
│   ├── request.json
│   ├── cpu_profile.json
│   └── cpu_profile_summary.md
├── run-02/
│   └── ...
└── run-03/
    └── ...
```

The top-level summary compares request latency, TTFT, ITL, decode throughput,
prefill/decode backend time, weight-cast time, and GEMM time across the three
runs. Each per-run summary reports request accounting, prefill/decode
D2H/CPU/H2D phases, per-layer distributions, slowest layers, and the following
backend operations:

```text
validation, output_init, expert_discovery, dispatch_gather,
w13_weight_cast, w13_gemm, activation, w2_weight_cast, w2_gemm,
weighted_reduction, output_cast, unattributed
```

Detailed backend timing is controlled by
`VLLM_ASCEND_CPU_MOE_PROFILE_DETAILED=1`. The runner enables it automatically;
normal CPU-offload execution leaves it disabled and follows the uninstrumented
backend path.

For `packed_numa_tp`, add `--cpu-worker-trace` to diagnose Decode scaling. The
runner then enables `VLLM_ASCEND_CPU_MOE_WORKER_TRACE=1` and writes three extra
files in every `run-XX` directory:

```text
cpu_worker_trace.json          # open in Perfetto or chrome://tracing
cpu_worker_trace_summary.json  # per-NUMA/TID scheduler percentiles
cpu_worker_trace_summary.md    # NUMA, bandwidth and off-CPU diagnosis
```

Each persistent worker records fixed phase boundaries for W13+SiLU, the
node-local dependency barrier, W2, node completion and final reduction. In
trace mode it also records Linux TID, per-worker generation dispatch time,
parked state, per-thread CPU time at the phase boundaries, and whole-layer
voluntary/involuntary context-switch deltas. The summary reports dispatch to
callback delay and `wall - thread CPU` off-CPU estimates by NUMA and worker
TID. No per-microkernel event, logging, lock, or Python callback is used inside
the worker loop. The reported effective GB/s is based on logical FP32 weight
bytes, not a hardware DDR counter. See
`docs/cpu-moe-worker-timeline-profile.md` for the exact command and
interpretation.

To identify which task actually runs on a worker CPU during the measured
`wall - thread CPU` gap, run the same `packed_numa_tp` profile as root with:

```text
--cpu-scheduler-trace --repeats 1
```

This implies `--cpu-worker-trace` and uses an isolated tracefs instance to
capture `sched_switch/sched_wakeup` only on the active Decode worker CPUs. It
writes `scheduler_trace.txt`, `scheduler_trace_summary.json` and
`scheduler_trace_summary.md` under `run-01`. No `perf` package is required.
The trace changes measurement overhead and is for attribution, not headline
throughput. Mount/permission requirements, the full NPU3 command and report
interpretation are documented in `docs/cpu-moe-linux-scheduler-trace.md`.

For `packed_neon`, W13/activation/W2 timings partition the parallel expert wall
time in proportion to accumulated per-expert task time. For phased
`packed_numa` Prefill, the duration of each phase is the maximum node duration;
Decode retains the per-expert cooperative timing. The reported phases remain
additive percentages of backend wall time rather than summed worker CPU time.

### Prefill scaling curve

`run_prefill_curve.py` executes the planned 128/512/2048/4096-token Prefill
matrix. It uses one unmeasured warmup and three measured requests per point,
forces one output token, and sets the scheduler token budget to the largest
input so the main curve is not silently chunked. One engine is reused across
all input sizes for a backend/thread configuration. A fresh child process is
still required when the persistent thread topology changes.

Inspect the complete matrix without loading a model:

```bash
python benchmarks/cpu_moe_offload/run_prefill_curve.py \
  --model "${CPU_MOE_MODEL}" \
  --cpu-cpuset 0-143,168-191 \
  --print-plan
```

Run the full curve:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1
export VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH=\
/workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct-cpu-experts-fp32

python benchmarks/cpu_moe_offload/run_prefill_curve.py \
  --model "${CPU_MOE_MODEL}" \
  --cpu-cpuset 0-143,168-191 \
  --input-tokens 128 512 2048 4096 \
  --numa-threads 24 96 168 \
  --warmup-runs 1 \
  --repeats 3
```

To reuse one engine while measuring the current `packed_numa_tp` backend with
an offline packed sidecar, select that backend explicitly and skip the legacy
reference engine:

The offline runtime now requires strict NUMA placement. Every owner expert and
TP shard receives a persistent `MPOL_BIND` policy, is migrated with strict
checking, and has every resident page verified before model loading continues.
The sidecar file cache is advised away before and after each layer. Existing
sidecars remain compatible, but the optional CPU extension must be rebuilt.
See [the strict placement design](../../docs/cpu-moe-strict-numa-placement.md).

```bash
export ASCEND_RT_VISIBLE_DEVICES=3
export OMP_NUM_THREADS=1
unset VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH
export VLLM_ASCEND_CPU_MOE_PACKED_WEIGHTS_PATH=\
/workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct-cpu-experts-packed-n7

python benchmarks/cpu_moe_offload/run_prefill_curve.py \
  --model /workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct \
  --cpu-cpuset 0-23,48-191 \
  --numa-backend packed_numa_tp \
  --input-tokens 128 2048 4096 \
  --numa-threads 96 \
  --output-tokens 1 \
  --warmup-runs 1 \
  --repeats 3 \
  --max-model-len 8192 \
  --max-num-batched-tokens 4096 \
  --skip-packed-neon-reference
```

This creates one engine process and reuses its loaded model for every input
size. Each input size still receives its own warmup and measured repetitions.

The default matrix loads three `packed_numa` engines and one `packed_neon/20`
reference engine. The reference engine only measures the 128 and 4096
endpoints. Add `--skip-packed-neon-reference` when only the NUMA scaling curve
is needed.

Every measured report includes the expert-M histogram, current owner-NUMA
projection-shard/task-round decisions, derived GFLOP/s, and a lower-bound
weight bandwidth. The phased optional CPU extension also records each node's
worker makespan and tail wait. An older extension must be rebuilt before this
branch can run `packed_numa`, preventing accidental comparison with the old
whole-expert scheduler.

Results are written incrementally, so completed configurations remain usable
if a later engine fails:

```text
/workspace/lyt/results/cpu-moe-prefill-curve/<run>/
├── matrix_plan.json
├── prefill_curve_summary.json
├── prefill_curve_summary.csv
├── prefill_curve_summary.md
├── packed_numa-t24/
│   ├── environment.json
│   ├── case_summary.json
│   └── in128-out1-r3/
│       ├── cpu_profile.json
│       └── cpu_profile_summary.md
└── ...
```

Do not compare a row marked `Chunked=True` directly with the single-forward
curve. The report records actual forward count and tokens per forward so an
unexpected scheduler split is visible.

### CPU-only single-layer replay

`run_prefill_replay.py` uses a completed full Prefill curve as a routing trace,
reconstructs one representative layer from its expert-M histogram, and runs
the real packed CPU operator at the model's full `H=2048`, `I=768`, `E=128`,
Top-K=8 shape. It loads one FP32 sidecar layer directly and loads the optional
CPU `.so` without importing vLLM, torch-npu, or initializing CANN.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
python benchmarks/cpu_moe_offload/run_prefill_replay.py \
  --trace-root /workspace/lyt/results/cpu-moe-prefill-curve/\
20260816T134739Z-p0-prefill-curve \
  --weights /workspace/lyt/models/\
Qwen3-VL-30B-A3B-Instruct-cpu-experts-fp32/layer-000.safetensors \
  --cpu-cpuset 0-143,168-191 \
  --input-tokens 128 512 2048 4096 \
  --numa-threads 24 96 168 \
  --warmup-runs 1 \
  --repeats 3
```

The report compares replay and full-curve GFLOP/s with Spearman rank,
pairwise-order agreement, winner agreement, and normalized-slowdown error.
At 128 tokens, the first calibration found that packed_neon/20 and
packed_numa/24 replayed within about 4% and 1% of the full result. Across the
complete matrix, however, the 24-thread error reached 33%, while 96/168-thread
single-layer replay overestimated full-model throughput by roughly 2.8–3.0x
and reversed the thread ranking. This makes replay a fast single-layer
kernel/scheduler regression gate, not a substitute for the full 48-layer
NUMA-residency and end-to-end NPU curve.

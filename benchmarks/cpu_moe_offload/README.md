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

For `packed_neon`, W13/activation/W2 timings partition the parallel expert
wall time in proportion to accumulated per-expert task time. They therefore
remain additive percentages of backend wall time rather than summed worker
CPU time.

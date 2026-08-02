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
unquantized BF16 experts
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
export VLLM_BATCH_INVARIANT=0
export TASK_QUEUE_ENABLE=1
export OMP_NUM_THREADS=1
```

The script sets the CPU MoE variables for `--mode offload`. Set timing logs
explicitly if needed:

```bash
export VLLM_ASCEND_CPU_MOE_LOG_TIMINGS=1
```

Use a local model path:

```bash
export CPU_MOE_MODEL=/path/to/Qwen3-VL-30B-A3B-Instruct
```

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

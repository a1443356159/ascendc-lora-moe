# AscendC grouped-LoRA and MoE GMM patches

This repository is a minimal delivery of the task-specific changes. It does
not vendor the full vLLM Ascend source tree, model weights, Python environments,
build outputs, raw profiler traces, or unrelated development branches.

## Base revision

- Original repository: `https://github.com/Hapekiro22/vllm-ascend-kt.git`
- Required base commit: `8e480f8de6e2fe136f958c9ea2cf35a7afaf24a0`
- Base commit title: `perf(moe): vectorize NUMA Decode reduction`

Access to the original repository is controlled by its owner. The patches are
intended to be applied to the exact base revision above.

## Patch series

Apply the files under `patches/` in numeric order:

1. `0001-perf-lora-add-grouped-multi-LoRA-dispatch.patch`
   adds grouped multi-LoRA dispatch, fused shrink/expand kernels, fallback
   controls, benchmarks, and correctness coverage.
2. `0002-perf-moe-use-cumulative-grouped-matmul-metadata.patch`
   adds cumulative MoE routing metadata, the guarded GMM dispatcher,
   benchmarks, profiling tools, documentation, and tests.
3. `0003-refactor-moe-organize-GMM-benchmark-tooling.patch`
   consolidates the service workload and metrics code, strengthens profiler
   cleanup and validation, and documents the acceptance workflow.

~~~bash
git clone <base-repository> vllm-ascend
cd vllm-ascend
git checkout 8e480f8de6e2fe136f958c9ea2cf35a7afaf24a0
git am --keep-cr --3way /path/to/ascendc-lora-moe/patches/000*.patch
~~~

`--keep-cr` preserves a pre-existing CRLF test file represented in the patch
series; `--3way` provides a safe fallback if surrounding context differs.

The resulting source tree must have this tree object ID (commit IDs can differ
because `git am` creates new committer metadata):

~~~text
b0806e83440a5f55e8da393266126d83669d5d23
~~~

## Runtime switches

The patch series keeps independently selectable fallbacks:

~~~bash
export VLLM_ASCEND_LORA_KERNEL=auto       # auto | grouped | legacy
export VLLM_ASCEND_MOE_GMM_KERNEL=legacy # auto | optimized | legacy
~~~

MoE `auto` intentionally remains on the legacy path until an entry is promoted
after the complete correctness and performance acceptance suite.

## Verification snapshot

- Related CPU tests: 68 passed, 11 skipped.
- NPU2:8012 optimized smoke: five LoRA adapters, 5/5 warmup requests and 5/5
  scored requests succeeded; all responses were HTTP 200 and non-empty.
- The smoke service was stopped after verification; NPU2 and port 8012 were
  released.

See the patch documentation and benchmark scripts for the full acceptance
protocol and measured profiling comparison.

# LoRA Adapters Guide

## Overview

Like vLLM, vllm-ascend supports LoRA as well. The usage and more details can be found in [vLLM official document](https://docs.vllm.ai/en/latest/features/lora/).

You can refer to [Supported Models](https://docs.vllm.ai/en/latest/models/supported_models/) to find which models support LoRA in vLLM.

You can run LoRA with ACLGraph mode now. Please refer to [Graph Mode Guide](./graph_mode.md) for a better LoRA performance.

Address for downloading models:

- base model: <https://www.modelscope.cn/models/vllm-ascend/Llama-2-7b-hf/files>
- lora model: <https://www.modelscope.cn/models/vllm-ascend/llama-2-7b-sql-lora-test/files>

## Example

We provide a simple LoRA example here, which enables the ACLGraph mode by default.

```shell
vllm serve meta-llama/Llama-2-7b \
    --enable-lora \
    --lora-modules '{"name": "sql-lora", "path": "/path/to/lora", "base_model_name": "meta-llama/Llama-2-7b"}'
```

## Custom LoRA Operators

vllm-ascend provides two dense LoRA backends:

- `legacy` uses the existing `bgmv_shrink`, `bgmv_expand`, `sgmv_shrink`, and
  `sgmv_expand` AscendC operators.
- `grouped` orders token rows by the resident LoRA slot and uses Ascend grouped
  matmul for the A and B projections. It supports FP16 and BF16, Base/LoRA
  mixtures, multiple resident adapters, arbitrary legal vLLM rank, packed
  linear slices, embeddings, and logits. MoE expert LoRA is not included.

For latency-sensitive rank-32 packed QKV projections, the grouped backend also
has a fused Vector Core path. One launch processes up to three unequal slices,
loads the activation once, skips Base rows in the kernel, and supports both
in-place accumulation and overwrite. Other shapes keep using grouped GMM or
fall back to the legacy operators.

Select the backend before starting the service:

```shell
export VLLM_ASCEND_LORA_KERNEL=auto  # auto, grouped, or legacy
```

`auto` is the default. It uses only shapes that are at least 5% faster in the
offline dispatch table and falls back to legacy for every other shape.
`grouped` forces the new path for correctness testing and benchmarking.
`legacy` is the immediate rollback option and requires no model or API change.

The initial Ascend 910B2 evidence covers rank-32 QKV decode shapes: BF16 token
buckets 1 through 64 and FP16 token buckets 1 through 256. vLLM compiles one
dynamic backbone before deriving the fixed-size FULL ACL Graphs, so the graph's
operator topology cannot depend on the example token count used for that
compilation. The fused QKV decision therefore uses only capture-stable dtype,
rank, dimension buckets, and slice count; it deliberately excludes token count
and the request's adapter distribution. The same kernel is safe for larger
prefill inputs, but those sizes are not included in the decode speedup claim.

The grouped metadata and output buffers have fixed capacities, so layers reuse
the same mapping during eager execution and ACL Graph capture/replay. LoRA slot
`-1` is Base: Base rows are placed after grouped rows and excluded by the GMM
group list, so they neither access a LoRA weight nor require a zero-weight
replica.

To regenerate dispatch evidence on an idle NPU, run:

```shell
python benchmarks/lora/benchmark_grouped_lora.py \
  --tokens 1 4 8 16 32 64 256 2048 --rank 32 \
  --hidden-size 2048 --output-slices 4096 512 512 \
  --json-output grouped_lora_results.json
```

The JSON reports shrink, expand, and combined latency for legacy, grouped GMM,
and the fused path. A dispatch entry is valid only when both fused phases are
at least 5% faster than their legacy counterparts.

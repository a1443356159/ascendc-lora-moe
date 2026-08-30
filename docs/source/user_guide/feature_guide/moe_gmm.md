# MoE grouped-matmul dispatch

VLLM_ASCEND_MOE_GMM_KERNEL controls the MoE routing metadata and grouped
matmul path:

- legacy (default) keeps per-expert count metadata.
- optimized requires a validated optimized entry and fails during model
  initialization if the configuration is unsupported.
- auto enables an optimized entry only when it is present in the offline
  dispatch table; all other configurations use legacy.

The initial optimized entry is deliberately narrow:

| Device | Communication | Quantization | EP size | Dynamic EPLB |
| --- | --- | --- | ---: | --- |
| A2/910B | AllGather | W8A8 | 1 | disabled |

This entry is available to optimized mode for correctness and profiling. The
auto table remains empty until the same shape is at least 5% faster than legacy
in the offline benchmark and passes the end-to-end acceptance suite.

For this entry, MoeInitRoutingCustom emits cumulative per-expert row offsets
directly. GMM1 and GMM2 consume the same type-0 metadata, so the MLP path does
not launch a separate Cumsum. MC2, multi-card EP, dynamic EPLB, other
quantization modes, and other device generations keep the existing count-mode
metadata unless a future validated table entry explicitly enables them.

The selection is resolved when the token dispatcher is created, before FULL
graph capture. It does not autotune, branch by request, or allocate conversion
tensors during graph replay.

~~~bash
export VLLM_ASCEND_MOE_GMM_KERNEL=legacy
export VLLM_ASCEND_MOE_GMM_KERNEL=optimized
export VLLM_ASCEND_MOE_GMM_KERNEL=auto
~~~

Keep the LoRA backend fixed while comparing MoE modes:

~~~bash
export VLLM_ASCEND_LORA_KERNEL=auto
~~~

## Benchmark and profiling tools

The tools under `benchmarks/ops` share one deterministic mixed-LoRA workload,
so service throughput and profiler captures use the same prompt, model rotation,
request construction, and percentile calculation.

| Tool | Purpose |
| --- | --- |
| `benchmark_moe_gmm.py` | Compare count and cumulative metadata across routed-row buckets and expert distributions. |
| `start_moe_gmm_multilora.sh` | Start the fixed single-NPU acceptance service; the MoE mode defaults to `legacy`. |
| `benchmark_moe_gmm_service.py` | Run one warmup and three scored c16 service rounds by default. |
| `profile_moe_gmm_service.py` | Capture a profiler window and request profiler shutdown whenever the capture block exits. |
| `summarize_moe_gmm_service.py` | Compare throughput, latency, and fixed-output acceptance gates. |
| `summarize_moe_gmm_profile.py` | Aggregate routing, GMM, TensorMove, Cumsum, and AI CPU operators from `op_summary` CSV files. |

Start the service on the reserved NPU and port, with LoRA held at `auto`:

~~~bash
bash benchmarks/ops/start_moe_gmm_multilora.sh 2 8012 0.80 auto legacy
~~~

Run the formal workload after the server is ready. Repeat it with a restarted
`optimized` service to obtain the paired result:

~~~bash
python benchmarks/ops/benchmark_moe_gmm_service.py legacy \
  --result-root /workspace/yyy/results/moe_gmm_service
python benchmarks/ops/benchmark_moe_gmm_service.py optimized \
  --result-root /workspace/yyy/results/moe_gmm_service
~~~

All workload sizes remain configurable from the command line. The acceptance
defaults are 64 requests, concurrency 16, a 300-word prompt, 128 output tokens,
one warmup round, and three scored rounds.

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

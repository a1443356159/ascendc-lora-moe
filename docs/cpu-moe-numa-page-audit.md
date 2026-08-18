# CPU MoE物理NUMA页审计

## 目标

性能提升只能说明NUMA重落页方向有效，不能证明每个运行时tensor的物理页都位于预期节点。
本实验在EngineCore进程内使用Linux`move_pages`查询模式抽样物理页：`nodes=NULL`且
`flags=0`，只读取页面状态，不迁移页面。

审计覆盖`packed_numa_tp`的四套运行时tensor：

- `owner_w13/owner_w2`：每个expert是一个region，预期node为
  `topology.node_ids[expert_id % node_count]`；
- `numa_tp_w13/numa_tp_w2`：首维每个node shard是一个region，预期node为对应的真实Linux
  NUMA node ID。

owner布局每个expert均匀抽样2个完整页，TP布局每个node shard均匀抽样64个完整页。当前
48层、128 experts、7个node的模型每个阶段总计约查询67584页，不扫描全部约五千万页。

## 构建

该实验增加了一个轻量CPU扩展op，切换分支后需要重新编译，但不需要重新转换已有packed
sidecar：

```bash
cd /workspace/lyt/vllm-ascend-kt
python tools/build_cpu_moe_extension.py build_ext --inplace
```

先运行CPU扩展测试：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q \
  tests/ut/ops/fused_moe/cpu_offload/test_numa_extension.py \
  -k 'numa_page_sampler or rehome_prepacked_weights'
```

## 真实模型命令

选择空闲NPU并加载现有7-node packed sidecar：

```bash
source /workspace/lyt/use-miniforge.sh
conda activate vllm-ascend-kt
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export ASCEND_RT_VISIBLE_DEVICES=3
export SOC_VERSION=ascend910b2
export OMP_NUM_THREADS=1
unset VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH
export VLLM_ASCEND_CPU_MOE_PACKED_WEIGHTS_PATH=\
/workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct-cpu-experts-packed-n7

python benchmarks/cpu_moe_offload/run_cpu_profile.py \
  --model /workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct \
  --cpu-backend packed_numa_tp \
  --cpu-cpuset 0-23,48-191 \
  --cpu-threads 96 \
  --cpu-decode-threads-per-numa 4 \
  --cpu-decode-spin-us 5000 \
  --cpu-numa-page-audit \
  --input-tokens 128 \
  --output-tokens 32 \
  --warmup-runs 1 \
  --repeats 3 \
  --max-model-len 4096 \
  --max-num-batched-tokens 128
```

审计发生在三个边界：

1. `after_load`：engine加载完成、执行warmup之前；
2. `after_warmup`：一次不计时warmup之后；
3. `after_requests`：三轮正式request之后。

每次审计结束会立即写文件，即使后续请求失败也保留已经完成的placement结果：

```text
numa_page_audit.json
numa_page_audit_summary.md
```

正式request的wall、TTFT、ITL和backend计时不包含页查询时间。

## 结果解释

Markdown首先给出每个stage和layout的汇总：

```text
Samples / Local / Remote / Errors / Local ratio / Min layer
```

随后给出expected-node到actual-node矩阵：

```text
expected 0 -> 0:12288
expected 2 -> 2:12288
...
```

理想结果满足：

- 四个layout的`query_error_pages=0`；
- expected→actual矩阵接近纯对角线；
- aggregate local ratio和minimum layer local ratio均接近100%；
- 三个stage的结果基本不变。

若`after_load`比例低而`after_warmup`提高，说明Linux AutoNUMA或实际计算正在迁移页面；若
TP布局接近100%而owner布局较低，可解释Decode稳定但Prefill跨request持续变快；若四套布局
从加载后均接近100%，剩余`67.6 GB/s`到独立kernel约`133 GB/s`的差距应转向线程竞争、
真实kernel执行与规约开销，而不是继续调整first-touch。

这是抽样审计，不是对每一个物理页的穷举证明；但它直接查询约6.8万页/阶段，足以发现整套
shard集中、node映射错误、特定层异常和warmup后大规模迁移。

## 首次真实结果与后续修复

NPU 4运行`20260818T133047Z-p0-in128-out32-r3`后，查询错误为0、worker affinity mismatch
为0，但四套布局仅约53%--58%本地，且三阶段基本不变。这证明绑核first-touch没有形成严格
物理placement。完整矩阵和性能分析见结果目录中的`numa_page_audit_summary.md`。

后续`fix/cpu-moe-strict-numa-placement`不再只依赖抽样：加载时给每个expert/shard VMA设置
持久`MPOL_BIND`，严格迁移并扫描全部物理页；本审计继续用于观察warmup/request之后是否
漂移。实现和验证命令见[严格NUMA权重摆放](./cpu-moe-strict-numa-placement.md)。

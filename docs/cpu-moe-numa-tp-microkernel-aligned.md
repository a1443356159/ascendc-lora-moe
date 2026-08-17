# CPU MoE NUMA-TP Microkernel 对齐实验

## 1. 目标

分支：`feature/cpu-moe-numa-tp-microkernel-aligned`

本分支从提交 `3ae677f6` 的轻量 NUMA-TP 实现继续，只验证静态 output range 是否因
没有匹配 `1x16` GEMV microkernel 而限制每 NUMA 的有效带宽。不改变 FP32 TP 权重
布局、persistent executor、每 NUMA 默认4个 Decode workers、barrier 数量、最终规约
或 Prefill owner-EP 回退路径。

## 2. 问题形状

Qwen3-VL-30B-A3B 的 intermediate size 为768。7路 NUMA-TP padding 后每 node 为：

```text
I_local = 112
```

上一分支仅按 packed weight 的4列基本 block 平均分配：

```text
28 + 28 + 28 + 28
```

但 Decode GEMV 快路径一次计算16列。每个28列 worker range 实际执行：

```text
1x16 + 1x4 + 1x4 + 1x4
```

因此 W13 每个 Gate/Up projection 中有48/112、约43%的权重走单输出向量 tail kernel。
这会缩短连续权重流、降低独立 load/FMA 数量和 memory-level parallelism；将权重页面
放到多个 NUMA 并不会自动填满内存控制器。

## 3. 实现

本分支把 `kGemvOutputBlock=16` 提升为 packed GEMM 公共常量，C++ 和 Python 调度镜像
均以16列 group 划分连续范围。采用 quotient/remainder 且把 remainder 分给前面的
workers，因此112列、4 workers 得到：

```text
[0,32), [32,64), [64,96), [96,112)
```

四个范围全部由 `1x16` kernel 完成。2048列 W2 输出保持四段512列。对于不能整除16
但仍四列对齐的任意宽度，最多只在整个 projection 末尾保留一个 `1x4` tail range。
active worker 数也限制为不超过可用16列 groups，避免窄 shape 产生空任务。

新 operator ABI 为：

```text
cpu_moe_packed_forward_numa_tp_decode_aligned
```

因此必须重编 optional extension，旧 `.so` 不会静默运行上一版。

## 4. 验证

重编并先跑 CPU 数值测试：

```bash
cd /workspace/lyt/vllm-ascend-kt
python tools/build_cpu_moe_extension.py build_ext --inplace

TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
python -m pytest -q \
tests/ut/ops/fused_moe/cpu_offload/test_numa_extension.py
```

随后只跑一个 NPU3 完整 profile，不做线程矩阵：

```bash
export ASCEND_RT_VISIBLE_DEVICES=3
export VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH=\
/workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct-cpu-experts-fp32

python benchmarks/cpu_moe_offload/run_cpu_profile.py \
  --model /workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct \
  --cpu-backend packed_numa_tp \
  --cpu-cpuset 0-23,48-191 \
  --cpu-threads 96 \
  --cpu-decode-threads-per-numa 4 \
  --input-tokens 128 \
  --output-tokens 16 \
  --repeats 3
```

比较上一分支修正 CPUSET 后的中位数：约 `1.84 token/s`、`402 ms backend/token`、
约 `19 GB/s` 最低有效权重带宽。主要观察 W13；上一版典型约303 ms/token。

## 5. 停止条件

- 数值错误：立即停止，不进行 NPU profile；
- W13 和最低有效权重带宽没有稳定改善：说明16列 tail 不是主瓶颈，停止 FP32 NUMA-TP；
- 有改善但稳定 Decode 仍不能接近 owner-EP 的约 `2.9 token/s`：不继续扩大当前优化，
  转入 INT8 CPU expert 权重与 GEMV/GEMM kernel；
- 只有稳定结果超过 owner-EP，才考虑删除双 packed layout、优化规约并扩展多请求 Decode。

## 6. 实测结论

用户完成扩展重编、CPU 数值测试和 NPU3 三轮完整 profile：

```text
/workspace/lyt/results/cpu-moe-profile/
  20260817T042017Z-p0-in128-out16-r3/

Decode token/s       : 1.630 / 1.897 / 1.930
backend/token        : 473   / 388   / 377 ms
minimum weight BW    : 16.0  / 19.7  / 20.4 GB/s
```

相对上一版正确 CPUSET 的中位数约 `1.84 token/s`、`402 ms/token`、`19.0 GB/s`，
本版中位数约为 `1.90 token/s`、`388 ms/token`、`19.7 GB/s`，改善只有约3%到4%。
Run 3 的 W13 从上一版约303 ms/token 降到约278 ms/token，但 W2 也有相近幅度变化，
无法排除机器状态波动。该结果证明 `1x4` tail 有损失，但不是聚合带宽不足的主因。

Prefill 再次表现为 Run 1/2 异常慢到约29/25秒、Run 3恢复到约4.5秒；本分支不修改
Prefill，这说明当前环境还存在权重驻留、NUMA straggler 或外部带宽争抢，而现有报告
只保留全局最大 worker 时间，无法定位具体节点。

本实验触发停止条件，不再继续盲调 FP32 NUMA-TP。下一步先增加低扰动 per-worker
timeline、per-NUMA phase/barrier 汇总和权重页放置观测；取得可解释的数据后，再决定
直接进入 INT8 或修复明确的 NUMA 基础设施问题。

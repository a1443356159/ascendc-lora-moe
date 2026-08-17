# CPU MoE 轻量 Decode NUMA-TP 实验

## 1. 目标与分支

分支：`feature/cpu-moe-lightweight-numa-tp`

本轮只回答一个问题：第一版 NUMA-TP 失败，主要是 NUMA-TP 方向本身不适合当前
Qwen3-VL MoE，还是细粒度调度成本掩盖了带宽收益。

上一版在 96 threads、7 NUMA 下稳态只有约 `0.77 token/s`，而 owner-EP
`packed_numa` 基线约为 `2.9 token/s`。profile 显示 W13/W2 仍占主要时间，但每个
node 的 local intermediate 只有 112，上一版却在 W13、activation、W2 三阶段使用
全量 worker、原子任务队列和多轮 barrier。对 M=1 GEMV 而言，这些工作太碎。

本分支不实现 INT8；它是进入 INT8 之前的一次有明确停止条件的低风险调度实验。

## 2. 新执行方式

权重布局和数学分片保持不变：每个 NUMA 保存所有 experts 的一段 intermediate
权重，所有 nodes 对同一 top-k experts 计算 partial output，最后求和。

M=1 Decode 改为：

1. 每个 NUMA 默认只唤醒 4 个 persistent workers，而不是唤醒该 node 的全部线程；
2. worker 按四列对齐的连续范围静态分割 local intermediate，不再原子抢任务；
3. 同一个 worker 连续完成自己范围内所有 top-k 的 Gate、Up 和 SwiGLU；
4. node 内只做一次 barrier，确认完整 intermediate shard 已生成；
5. worker 按连续 hidden ranges 完成所有 top-k 的 W2；
6. 全局只做一次 barrier，随后由一个 worker 顺序规约 node/slot partial outputs。

与第一版相比，热路径删除了三组 atomic queues，将每层 6 次 node barrier 和 3 次
global barrier 降到各 1 次。最后规约暂时保持单线程，是因为实测它约占 12%，而先把
它并行化会重新引入全队同步；只有 GEMV 时间明显下降后才值得继续优化规约。

多 token Prefill 完全不变，仍回退到 `packed_numa` phased owner-EP 路径。
`VLLM_ASCEND_CPU_MOE_THREADS` 仍决定完整 persistent pool 和 Prefill 拓扑；新参数只
控制单 token Decode 每个 NUMA 实际参与的 worker 数。

## 3. 配置

新增非敏感环境变量：

```bash
export VLLM_ASCEND_CPU_MOE_DECODE_THREADS_PER_NUMA=4
```

范围为 1..64，默认 4。实际活跃数还会取以下三者的最小值：

```text
配置值、该 node 可用 worker 数、local intermediate 的四元素 block 数
```

因此不会产生空列分片。profile 脚本对应参数为
`--cpu-decode-threads-per-numa`。

## 4. 构建与 CPU 正确性

新路径使用独立 operator ABI
`cpu_moe_packed_forward_numa_tp_decode_static`。必须重编 optional CPU extension；
旧 `.so` 会报告缺少 operator，不会静默运行旧实现。

```bash
cd /workspace/lyt/vllm-ascend-kt
python tools/build_cpu_moe_extension.py build_ext --inplace

TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
python -m pytest -q \
tests/ut/ops/fused_moe/cpu_offload/test_numa_extension.py
```

该测试覆盖 FP32/BF16 的 M=1 NUMA-TP 数值结果和多 token Prefill 回退。不要在数值
测试失败时启动完整模型 profile。

## 5. 完整模型测试

先只测试默认 4 threads/node，避免重复支付约数十分钟的模型加载和 warmup：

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

NPU3 的主线程位于 `26-45`，因此示例排除完整的 `24-47` NUMA CPU block。换 NPU 或
容器后必须重新确认 CANN/ACL/IRQ 绑定。比较 Run 2/3 的 Decode tok/s、backend/token、
W13、W2 和 weighted reduction。

如果 4 threads/node 达到至少 `2.5 token/s`，再分别测试 2 和 8，其他参数保持完全
一致：

```bash
--cpu-decode-threads-per-numa 2
--cpu-decode-threads-per-numa 8
```

如果 4 threads/node 仍明显低于 `2.5 token/s`，没有必要继续做完整参数矩阵。

## 6. 验收与停止条件

- 正确性：CPU extension 数值测试必须通过，端到端输出不能异常；
- 最低恢复目标：相对失败版 `0.77 token/s` 有显著恢复；
- 继续 NUMA-TP 的门槛：2/4/8 中最佳稳态结果至少超过 owner-EP 基线 10%；
- 若最佳结果不能超过 owner-EP，则停止当前 FP32 NUMA-TP，不再继续 tree reduction、
  grouped TP 或动态线程调参，下一步转入已确认可接受精度的 INT8 CPU expert 权重与
  GEMV/GEMM kernel。

该门槛刻意较高：NUMA-TP 同时保存 owner/TP 两套 packed FP32 权重，加载时间和内存
成本都更高；仅仅追平 `packed_numa` 不足以证明其工程价值。

## 7. 实测结果与后续假设

用户完成 optional extension 重编和 CPU 数值正确性测试后，在 NPU3 上运行了两轮
128-in/16-out、96-pool-threads、4-decode-threads-per-NUMA、3-repeat profile。

第一轮错误沿用了 NPU0 的 CPUSET `0-143,168-191`，与 NPU3 的 `26-45` 主线程区域
重叠，结果只能用于确认调度改造的相对收益：

```text
/workspace/lyt/results/cpu-moe-profile/
  20260817T034242Z-p0-in128-out16-r3/

Run 2/3 Decode       : 1.588 / 1.664 token/s
backend/token        : 491 / 454 ms
minimum weight BW    : 15.4 / 16.7 GB/s
```

相对第一版 NUMA-TP 的约 `0.77 token/s` 和 `1.21 s/backend step`，少量静态 workers
与轻量 barrier 使 backend 缩短约 61%，证明原 atomic queues 和多阶段同步确实是
重大开销；但仍明显落后 owner-EP 的约 `2.9 token/s`。

第二轮改用适合 NPU3 的 CPUSET `0-23,48-191`：

```text
/workspace/lyt/results/cpu-moe-profile/
  20260817T035645Z-p0-in128-out16-r3/

Decode token/s       : 1.838 / 2.321 / 1.828
backend/token        : 402 / 296 / 408 ms
minimum weight BW    : 19.0 / 26.3 / 18.6 GB/s
```

CPUSET 修正使典型 Decode 再提升约 10%，但 Run 1/2 Prefill 分别异常达到约 25/24 秒，
整轮存在明显系统波动，不能把 Run 2 的 `2.321 token/s` 当成稳定值。以中位数看仍只有
约 `1.84 token/s`、`402 ms/backend step`，没有达到继续门槛。

重新核对 kernel 后发现本轮静态调度只按四列对齐：Qwen 的 `I_local=112` 被4个
workers 分成 `28+28+28+28`，而 Decode 快路径是 `1x16` microkernel。每个 worker
实际执行 `16+4+4+4`，使 W13 约 43% 的权重落入较弱的 `1x4` tail kernel；短权重流
也难以产生足够的 outstanding memory requests。该实现因此尚不能代表 NUMA-TP 的
合理带宽上限。

下一轮只验证一个收敛假设：按16列 microkernel group 静态分配为
`32+32+32+16`，消除 W13 `1x4` tail。若有效权重带宽和稳定 Decode 仍不能超过
owner-EP，则结束 FP32 NUMA-TP 并转入 INT8。该实验在
`feature/cpu-moe-numa-tp-microkernel-aligned` 分支继续，详见
`docs/cpu-moe-numa-tp-microkernel-aligned.md`。

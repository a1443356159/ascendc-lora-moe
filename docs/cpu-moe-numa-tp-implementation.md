# CPU MoE Decode-first NUMA Tensor Parallel 实现

## 1. 当前状态

分支：`feature/cpu-moe-numa-tp`

本分支增加实验 backend `packed_numa_tp`，参考 KTransformers 的 NUMA-aware
Tensor Parallel 设计，把每个 routed expert 的 intermediate dimension 切到所有选定
NUMA nodes。第一版以 Decode `M=1` 为唯一优化目标；多 token Prefill 继续执行已经
验证的 `packed_numa` owner-EP phased scheduler，避免在一次实验中混合两种尚未分别
归因的性能变化。

该 backend 默认不启用，不改变 `torch_reference`、`packed_neon` 或
`packed_numa` 的行为。

真实 96-thread、7-NUMA、128-in/16-out 三轮 profile 已完成。实现通过端到端
正确性，但没有达到性能验收门槛：稳态 Decode 约为 `0.77 token/s`、
`1.21 s/backend step`，而相同线程数的 `packed_numa` owner-EP 基线约为
`2.62 token/s`、`237 ms/backend step`。因此该 backend 保持实验状态，不作为推荐
配置；结果保存在：

```text
/workspace/lyt/results/cpu-moe-profile/
  20260817T024348Z-p0-in128-out16-r3/
```

## 2. 权重布局

原始 FP32 sidecar 每层包含：

```text
W13: [E, 2I, H]
W2 : [E, H, I]
```

假设选定 `P` 个 NUMA nodes，local intermediate shard 取四元素对齐的
`I_local = align4(ceil(I/P))`：

```text
TP W13: [P, E, 2I_local/4, H, 4]
TP W2 : [P, E, H/4, I_local, 4]
```

每个 node-major slice 由绑核到该 NUMA 的 packing worker first-touch。尾 shard不足
`I_local` 的位置填零，因此所有节点使用同一 kernel shape，规约后仍严格等价于原始
FFN：

```text
partial_node = W2_node(SiLU(W13_gate_node(x)) * W13_up_node(x))
expert_output = sum(partial_node)
```

实验 backend 同时保留一份 owner-EP packed 权重供 Prefill 使用。因此 packed CPU
expert 权重约为原 `packed_numa` 的两倍；当前约 108 GB FP32 expert sidecar 对应约
216 GB packed runtime 权重。该双布局只用于隔离实验，NUMA-TP 成为稳定路径后再根据
Prefill 对比结果决定是否删除 owner 布局。

## 3. Decode 执行

单 token forward 在每个 NUMA node 上执行相同的 top-k experts，但只读取本地
intermediate shard：

1. W13 Gate/Up 按约 96 个输出列切成 node-local 原子队列任务；
2. activation 按 local intermediate ranges 并行；
3. W2 按约 96 个 hidden 输出列并行，生成 `[node, slot, H]` partial output；
4. 全部 persistent workers 按 hidden column 唯一分工，累加 NUMA partials 和 routing
   weights；
5. FP32 accumulation 后恢复输入 dtype。

线程池、CPU affinity 和拓扑复用现有进程级 persistent NUMA executor。新路径不创建
嵌套 OpenMP team；OpenMP 只在模型加载时用于 NUMA-local 权重 packing。

多 token forward 直接调用现有 `cpu_moe_packed_forward_numa_phased`。因此第一版可以
独立比较 Decode TP，而不会改变当前 Prefill 数学路径和调度策略。

## 4. 构建与配置

切换分支后必须重编小型 optional CPU extension；旧 `.so` 缺少新 ABI 时 backend 会
明确报错，不会静默回退：

```bash
cd /workspace/lyt/vllm-ascend-kt
python tools/build_cpu_moe_extension.py build_ext --inplace
```

配置：

```bash
export VLLM_ASCEND_CPU_MOE_BACKEND=packed_numa_tp
export VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH=\
/workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct-cpu-experts-fp32
export VLLM_ASCEND_CPU_MOE_CPUSET=0-143,168-191
export VLLM_ASCEND_CPU_MOE_THREADS=96
```

`CPUSET` 必须排除 CANN/ACL/IRQ 和当前 NPU 已绑定的 CPU。上述列表只适用于此前 NPU0
绑定 node6 的实测环境，换 NPU 或容器后必须重新确认。

## 5. 验证顺序

重编后先运行 CPU-only 数值测试：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
python -m pytest -q \
tests/ut/ops/fused_moe/cpu_offload/test_numa_extension.py
```

随后在 NPU 环境分别运行相同的三轮 profile：

```bash
python benchmarks/cpu_moe_offload/run_cpu_profile.py \
  --model /workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct \
  --cpu-backend packed_numa_tp \
  --cpu-cpuset 0-143,168-191 \
  --cpu-threads 96 \
  --input-tokens 128 \
  --output-tokens 16 \
  --repeats 3
```

基线只把 `--cpu-backend` 改为 `packed_numa`，其余参数必须相同。主要比较：

- Decode backend/token 与 Decode tok/s；
- W13、W2 和 weighted reduction；
- Run 2/3 稳态中位数；
- Prefill backend 是否保持在 5% 误差范围内；
- 总 packed 权重和主机常驻内存是否符合预期。

## 6. 第一版限制与停止条件

- TP 只用于 `hidden_states.shape[0] == 1`；continuous batching 的多 token Decode
  当前会走 Prefill/owner 路径，需在取得单请求收益后单独扩展；
- 跨 NUMA 规约第一版是共享内存 column-parallel flat reduction，尚未实现 KT 风格的
  分层/tree reduce-scatter；
- local shard 使用统一 padding，当前 Qwen `I=768`、7 nodes 时每 node 为 112，
  padding 很小，但任意模型形状仍未开放；
- CPU 权重暂为 FP32，尚未叠加 BF16/INT8/INT4 kernel；
- 没有实现 CPU/NPU overlap、expert deferral 或动态 NPU residency；
- 如果数值不一致、Decode backend 提升不足 15%，或规约超过 backend 的 15%，不将
  `packed_numa_tp` 设为推荐路径，保留 `packed_numa` 回退并先分析规约/带宽数据。

本轮已经触发“Decode backend 提升不足 15%”停止条件。稳态 profile 中 W13/W2 GEMV
合计约占 backend 的 80%，flat reduction 约占 12%；7 路切分把 `I=768` 缩到每 node
`I_local=112`，同时每层引入细粒度原子队列和多阶段 barrier，调度/同步成本超过了
本地带宽收益。若后续重开该方向，应先在单层 replay 中验证 2/4 路 grouped TP、
粗粒度 node-local GEMV 和轻量 reduction，不能直接延续当前 7 路实现。

后续实验已在 `feature/cpu-moe-lightweight-numa-tp` 分支按“保留 7 路权重分片、减少
每节点活跃线程与同步次数”的方式重开，设计和测试门槛见
`docs/cpu-moe-lightweight-numa-tp.md`。本文件以上内容仍用于记录第一版失败实现，
不能作为新分支的运行说明。

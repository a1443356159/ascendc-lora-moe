# CPU MoE 大规模 NUMA 并行实现计划

> 该文档记录第一版 OpenMP 实验设计。24/168 线程实测后，运行时
> 已转向持久化小团队调度；当前设计见
> `docs/cpu-moe-persistent-numa-pool-plan.md`。

## 1. 目标与边界

本分支从 `feature/cpu-moe-packed-neon-backend` 的 `46af7196` 开始，只优化
CPU routed-expert 计算，不包含 NPU residency、动态 placement 或 prefetch。

目标硬件为 8 个 NUMA node、每 node 24 个物理核的 Kunpeng 920。第一版目标是：

- decode 时在 NUMA 之间并行 active experts，并在 NUMA 内并行单个 GEMV；
- prefill 时继续使用 NUMA 间 expert 并行和 NUMA 内多线程 GEMM；
- 每个 expert 的 W13/W2 packed 权重由其 owner NUMA 首次触页；
- 显式避开分配给 CANN/NPU runtime 的 CPU cores；
- 保留 `torch_reference` 和 `packed_neon`，新路径默认关闭且可直接回退。

## 2. 当前限制

现有 `packed_neon` 使用一个 OpenMP team 动态分发 active experts，但每个 expert
内部强制 `GemmSerial(threads=1)`。单 token decode 通常只有 8 个 active experts，
所以即使配置 96 或 192 个线程，核心计算也只能有效占用约 8 个核。

此外，现有并行打包按连续 output blocks 分配任务，没有保证同一 expert 的 packed
权重位于固定 NUMA；运行时线程也没有和权重 owner NUMA 建立稳定关系。

## 3. 对外配置

新增 opt-in backend：

```text
VLLM_ASCEND_CPU_MOE_BACKEND=packed_numa
```

新增一个集中定义的非敏感环境变量：

```text
VLLM_ASCEND_CPU_MOE_CPUSET=0-143,168-191
```

它明确列出 CPU MoE 可以占用的物理 CPU，必须是当前进程 affinity 的子集。
`packed_numa` 要求显式配置该变量，防止默认抢占 CANN main/ACL/IRQ cores。
`VLLM_ASCEND_CPU_MOE_THREADS` 表示总 CPU worker 数；为 0 时使用 cpuset 中全部
CPU，小于 cpuset 大小时按 NUMA node 均衡选择。

以当前 NPU0 绑定为例，node6 的 144–167 由 CANN/IRQ 使用时，建议先测试：

```bash
export VLLM_ASCEND_CPU_MOE_CPUSET=0-143,168-191
export VLLM_ASCEND_CPU_MOE_THREADS=168
```

实际默认值必须根据真实 profile 决定，不能仅凭 CPU 利用率确定。

## 4. 拓扑和权重放置

Python 在 backend 初始化时：

1. 解析 cpuset 的单点与闭区间语法；
2. 与 `sched_getaffinity(0)` 交叉校验；
3. 从 `/sys/devices/system/cpu/cpu*/node*` 读取 CPU→NUMA 映射；
4. 按 node 排序并均衡选出配置的总线程数；
5. 向 C++ 传递按 node 连续排列的 `cpu_ids` 和 `node_offsets`。

逻辑 expert 的 owner 固定为：

```text
owner_node_index = expert_id % selected_numa_node_count
```

W13 和 W2 使用相同 owner。打包输出分配后，目标 NUMA 的线程只写自己 experts
的页面，通过 first-touch 建立本地物理页。布局仍为 `[E,N/4,K,4]`，因此不会
改变 checkpoint、FP32 sidecar 或 kernel 的数学语义。

## 5. 运行时线程模型

每次 fused MoE 调用只建立一个总 OpenMP team。team 中线程按 `node_offsets`
形成 NUMA 子团队并绑定到指定 CPU：

```text
global OpenMP team
├── NUMA team 0: local experts -> cooperative W13/activation/W2
├── NUMA team 1: local experts -> cooperative W13/activation/W2
└── ...
```

同一 NUMA 的 active experts 依次执行，不同 NUMA 同时执行。单个 expert 内：

1. 子团队并行 pack activation；
2. 子团队沿 M/N tile 协作执行 W13；
3. 子团队并行执行 SwiGLU；
4. 子团队协作执行 W2；
5. 进入该 node 的下一个 active expert。

NUMA 子团队使用独立可复用 barrier，不在每个 expert phase 做全局 barrier；所有
experts 完成后只做一次全局同步，再按 token 并行 weighted reduction。

线程在 operator 入口保存原 affinity，绑定到指定 CPU，并在退出前恢复，避免污染
同一进程中 vLLM/CANN 的其他 OpenMP 调用。任何绑核失败都会 fail closed。

## 6. Kernel 接口调整

在现有 `packed_gemm` 中增加不创建嵌套 OpenMP region 的线程级入口：

- `PackInputThread`：一个 NUMA 子团队分担 activation packing；
- `GemvThread`：M=1 时按 N 分片；
- `PackedGemmThread`：M>1 时按已有 M/N grid 分片。

现有 `Gemm`、`GemmSerial`、`packed_neon` 行为保持不变。新 fused op 独立注册为：

```text
cpu_moe_pack_weight_numa
cpu_moe_packed_forward_numa
```

这样旧 `.so` 会因缺少新 op 明确报错，而不会误用旧调度器。

## 7. Profile 与验收

`run_cpu_profile.py` 增加：

```text
--cpu-backend packed_numa
--cpu-cpuset 0-143,168-191
--cpu-threads 168
```

输出环境记录 cpuset。建议同一模型、同一 P0 负载比较：

1. `packed_neon`, 20 threads；
2. `packed_numa`, 24/48/96/168 threads；
3. 分别记录三轮 TTFT、ITL、decode GEMM、prefill GEMM 和波动。

CPU-only 验收包括：

- cpuset 解析、affinity 子集、NUMA 分组和均衡选核单元测试；
- 多 NUMA packed layout 与原权重一致；
- FP32/BF16、不同 token/top-k 的 fused 输出与 reference 一致；
- 非法 CPU、重复 CPU、空 NUMA team、线程数超限均明确报错；
- `packed_neon` 既有测试保持通过。

不在本实现中声称真实 NUMA 加速已经成立。最终性能结论必须来自用户在真实 NPU
容器中重编小型 CPU extension 后运行的三轮 profile。

## 8. 回退与后续

回退只需设置：

```bash
export VLLM_ASCEND_CPU_MOE_BACKEND=packed_neon
unset VLLM_ASCEND_CPU_MOE_CPUSET
```

如果多 NUMA 数据表明 scaling 受内存带宽、跨 socket coherency 或 reduction 限制，
下一步再分别评估 expert owner 的热度均衡、输出分层归并和持久 worker pool。第一版
不同时引入异步传输、量化或 prefetch，以便明确归因性能变化。

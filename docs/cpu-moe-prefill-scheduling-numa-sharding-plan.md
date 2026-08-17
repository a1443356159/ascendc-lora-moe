# CPU MoE Prefill 曲线、动态二维调度与 NUMA 权重切片计划

## 执行状态（2026-08-16）

2026-08-17：阶段三已在独立分支 `feature/cpu-moe-numa-tp` 开始实现。第一版采用
Decode-first 双布局：单 token 使用 intermediate-sharded NUMA-TP，多 token继续使用
当前 owner-EP phased Prefill，以便分别归因。实现和验证命令见
`docs/cpu-moe-numa-tp-implementation.md`；在真实 Decode profile 达到验收门槛前仍为
实验 backend。

阶段一完整曲线已经完成。128/512/2048/4096 tokens 下，`packed_numa/24`
均快于 96/168 线程；同时 `packed_neon/20` 在 128 和 4096 两个端点仍明显快于
NUMA backend。完整结果位于：

```text
/workspace/lyt/results/cpu-moe-prefill-curve/
20260816T134739Z-p0-prefill-curve/prefill_curve_summary.md
```

新增 CPU-only 单层 replay 后，128-token 的 20/24 线程有效 GFLOP/s 与完整测试
分别相差约 4%/1%；但完整矩阵中 24 线程最大误差达到 33%，96/168 线程则会高估
约 2.8–3.0 倍并反转线程排序。这说明单层 kernel 不是完整模型大线程退化的充分
模型，48 层权重驻留后的 NUMA locality/内存压力仍需完整曲线验证。replay 只作为
快速算子回归门禁，不能替代端到端验收。

基于完整曲线，阶段二的 whole-expert 动态队列没有恢复多线程 scaling，因此在
`feature/cpu-moe-kt-task-scheduler` 继续实现 KT 风格的分阶段投影任务调度：

- Prefill 每个 NUMA node 分别建立 W13 pack、Gate/Up、activation、W2 pack、
  W2 的原子任务队列；
- active experts 仍按 M 从大到小排列，但计算任务再按 96 个输出列切分，M/cache
  blocking 继续由 packed kernel 内部决定；
- Gate 和 Up 使用独立 projection tasks，W13 阶段完成后才进入 activation，随后
  进入 W2；同步点只存在于真实的数据依赖边界；
- W2 完成后由所有 active workers 按 token 唯一分配 weighted reduction，不再由
  EngineCore 调用线程串行规约；
- Decode 保留原有 1/2/4-worker cooperative path；
- 新 operator 使用 `cpu_moe_packed_forward_numa_phased` 名称，旧 extension 必须
  重编，避免静默执行旧 whole-expert 路径。

这一版尚未实现 NUMA intermediate-dimension 权重切片，也没有把 activation 与
W13 microkernel 融合。固定 96 列只是内部初始任务粒度，必须由 replay 和完整
128/512/2048/4096 曲线校准后才能视为稳定策略。

## 1. 背景与当前结论

当前 `packed_numa` 已使用进程级持久线程池，消除了每个 MoE layer 重建
OpenMP team、重复绑核和大规模线程唤醒造成的主要固定开销。在相同的
128-token input、16-token output、三轮 P0 profile 中，当前结果为：

| Backend | Threads | Prefill backend | Prefill GEMM | Decode backend/token | Decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| `packed_numa` persistent | 24 | 5.207 s | 4.877 s | 209.5 ms | 2.943 |
| `packed_numa` persistent | 96 | 6.213 s | 5.845 s | 246.1 ms | 2.569 |
| `packed_numa` persistent | 168 | 6.329 s | 5.493 s | 236.2 ms | 2.646 |

128-token Prefill 每层产生 1024 个 routed slots，但被分散到平均约 87 个
active experts，每个 expert 的平均 `M` 只有约 12。当前负载仍由大量 tiny-M
GEMM 组成，不能代表长上下文 Prefill，也无法据此确定大 GEMM 的线程策略。

Decode 的 `M=1`，每层只有 8 个 active experts。它主要受 expert 权重读取和
NUMA 内存带宽限制；增加核心数并不会增加内存控制器数量，反而可能增加缓存竞争、
同步和节点尾部等待。

KTransformers 的设计提供了三个可借鉴方向：

- 按每个 expert 的 token 数在低算术强度 GEMV 和高吞吐 GEMM kernel 之间切换；
- 将一层 MoE 切成细粒度任务，通过动态队列同时利用 expert 间和 expert 内并行；
- 跨 NUMA 切分每个 expert 的 FFN 权重，各节点只读取本地分片并规约输出。

参考资料：

- [KTransformers SOSP 2025 论文](https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf)
- [KTransformers AMX kernel 说明](https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/AMX.md)
- [KT-Kernel 当前实现说明](https://github.com/kvcache-ai/ktransformers/blob/main/kt-kernel/README.md)

## 2. 总体目标与边界

本计划按顺序完成三个阶段：

1. 补全 Prefill 性能曲线，找到实际 `M` 分布、线程扩展拐点和瓶颈；
2. 基于实测数据实现动态二维调度，同时调节 expert 并发和 expert 内并行；
3. 实现独立、可回退的 NUMA 权重切片 backend，验证跨 NUMA Tensor Parallel。

共同边界：

- 只优化 CPU routed-expert FFN，不改变 router、Top-K 和模型数学语义；
- 继续使用离线 FP32 CPU expert sidecar，不改变 NPU 侧权重精度；
- 保留 `torch_reference`、`packed_neon` 和当前 `packed_numa` 作为正确性与性能回退；
- 新路径默认关闭，unsupported shape、layout、topology 必须 fail closed；
- 本计划不同时实现 expert prefetch、动态 NPU residency、权重量化或跨 layer pipeline；
- 不修改上游 `/workspace/lyt/vllm-0.22.1`，除非插件边界被源码证明确实不足；
- NPU 模型 profile 由用户在真实设备环境中执行，CPU-only 测试可在开发过程中执行。

## 3. 阶段一：补全 Prefill 性能曲线

### 3.1 目标

建立可重复的 Prefill benchmark matrix，回答以下问题：

- input tokens 增大后，每层 active expert 数和每个 expert 的 `M` 如何变化；
- 24、96、168 线程在什么 `M` 范围开始产生正向扩展；
- 当前耗时来自 GEMM、activation/reduction，还是 node/team 尾部等待；
- Prefill 在什么位置从 tiny-M 调度问题转为真正的计算吞吐问题；
- 大 Prefill 是否应继续走 CPU，还是为后续 NPU 大 Prefill 路径保留阈值。

### 3.2 固定测试矩阵

核心输入规模：

| Input tokens | 用途 |
| ---: | --- |
| 128 | 当前小请求回归点，主要观察 tiny-M |
| 512 | 中等 Prefill，观察 expert `M` 开始增长后的变化 |
| 2048 | 长 Prefill，观察多线程 GEMM 是否开始获益 |
| 4096 | 大 Prefill，测试全机计算和内存带宽上限 |

每个点使用：

- 确定性纯文本输入和固定 seed；
- `output_tokens=1` 的 Prefill-only 曲线，避免 Decode 放大测试时间；
- 三次 measured requests，另设一次不进入结果的 warmup；
- `max_num_batched_tokens >= input_tokens`，保证默认曲线不被隐式 chunk；
- 同时保留现有 `128/16/r3` 作为端到端和 Decode 回归测试；
- `packed_numa` 分别测试 24、96、168 线程；
- `packed_neon/20` 至少测试 128 和 4096 两个端点作为旧 backend 参考。

如果 4096 tokens 不能在单次 forward 中执行，结果必须明确记录 chunk size、每次
forward token 数和 chunk 数，不能把 chunked Prefill 与单次 Prefill 混为同一曲线。

### 3.3 新增观测指标

除现有 TTFT、backend、W13/W2 GEMM 和 reduction 外，补充：

- 每层和全请求的 expert `M`：min、P25、P50、P75、P95、max 和直方图；
- active experts、routed slots 和每个 NUMA node 的 routed work；
- 每次 forward 的实际 token 数和是否发生 chunking；
- 调度器选择的 team size、expert concurrency、wave/task 数；
- 每个 NUMA node 的 busy time、makespan 和尾部等待；
- worker 唤醒数、实际参与计算的 worker 数和 persistent submissions；
- 按 kernel shape 推导的 FLOPs、有效 GFLOP/s 和最低权重读取带宽；
- 三轮 median、min/max 和变异系数，避免只比较单轮结果。

输出至少包含机器可读 JSON/CSV 和一个聚合 Markdown：

```text
results/cpu-moe-prefill-curve/<timestamp>/
├── prefill_curve.json
├── prefill_curve.csv
├── prefill_curve_summary.md
└── <input>-tokens/<threads>-threads/run-*/...
```

### 3.4 阶段一验收

- 四个 input 规模、三个 persistent thread 规模均有三轮有效数据；
- 能从报告中直接看到 expert `M` 分布和实际调度决策；
- 单次 Prefill 与 chunked Prefill 不会被错误聚合；
- 现有 `128/16` CPU profile 输出保持兼容；
- 根据曲线给出动态调度的初始分段，但不在数据产生前硬编码阈值。

阶段一建议形成独立提交：

```text
perf(moe): add CPU Prefill scaling benchmark matrix
```

## 4. 阶段二：动态二维调度

### 4.1 目标

替换当前按 node 统一 team size、按 wave 执行的静态策略。调度器应根据每次
forward 中每个 expert 的真实 `M`，同时决定：

- 同一 NUMA node 同时运行多少个 experts；
- 每个 expert 使用多少个 worker；
- 一个大 expert 如何沿 `M/N` tile 切成多个任务；
- 何时使用专用 `M=1` GEMV，何时使用 packed GEMM。

### 4.2 任务模型

每个 NUMA node 保留独立的持久 worker 子池和本地任务队列。第一版禁止跨 node
窃取需要访问远端权重的任务，只允许 node 内动态领取任务。

当前实现将一个 expert 拆为以下依赖阶段：

```text
gathered activation
        |
        v
W13 Gate+Up tiles -> fused activation tiles
        |
        v
W2 output-column tiles
        |
        v
routing-weighted reduction
```

- W13 Gate/Up task 分别计算同一 intermediate-column range；两类任务共享已经
  cache-blocked 的 expert input，但暂不做 fused Gate+Up microkernel；
- activation task 负责同一 intermediate-column range，阶段间通过 node-local
  barrier 保证 W13 输出完整；
- W2 沿输出列切任务，避免不同 worker 对同一输出做原子累加；
- 全 node 只在 W13→activation→W2 的真实数据依赖处同步，不再设置 expert wave；
- 每个阶段使用原子 fetch-add 动态领取任务，避免慢 expert 固定占有一个 worker；
- weighted reduction 由 token owner 独占输出行，不使用原子加或跨 worker 规约。

### 4.3 动态策略

策略阈值必须来自阶段一曲线和独立 kernel benchmark。预期行为而非预设常数为：

| Workload | 调度倾向 |
| --- | --- |
| `M=1` Decode | 专用 GEMV；expert 间并行为主；每 expert 极少 worker |
| tiny-M Prefill | 多 expert 并行；每 expert 1–2 worker |
| medium-M Prefill | expert 并行与 tile 并行混合 |
| large-M Prefill | 降低 expert concurrency；增加单 expert 的 M/N tile 并行 |

调度器使用工作量而不是 active expert 数平均分配。候选 cost 至少包含
`M`、W13/W2 tile 数和 projection 类型。热点 expert 应被拆成更多任务，空闲 worker
从本 node 队列继续领取工作，避免一个大 expert 决定整层尾延迟。

第一版只增加一个 opt-in backend/value，不增加一组面向用户的 threshold 环境变量。
阈值以具名常量或不可变配置集中管理；经过多模型验证后才考虑公开调优接口。

### 4.4 可观测性和正确性

调度统计至少包括：

- 不同 `M` bucket 的 expert 数；
- W13/W2 task 数和每 task tile 范围；
- team-size/task-size 分布；
- 每 node worker busy ratio、queue steal/count 和 makespan；
- barrier wait、node tail 和主线程等待时间；
- GEMV 与 GEMM kernel 命中次数。

正确性测试覆盖：

- FP32/BF16 input 和 output；
- `M=1`、小 M、跨 MC 边界的大 M；
- expert 数少于、等于和大于 worker 数；
- 路由严重倾斜、空 node、非整齐 tile 尾块；
- 连续 forward、executor 复用和 topology mismatch；
- 与 `torch_reference` 的数值对齐。

### 4.5 阶段二性能门槛

以三轮 median 比较当前最佳 backend：

- `128/16` Decode backend 不允许回退超过 5%；
- 128-token Prefill 不允许回退超过 5%；
- 512、2048、4096 中至少一个点提升 10% 以上；
- 96/168 线程不再仅因线程数增大出现明显的 activation/barrier 尾部膨胀；
- 如果未达到门槛，新 backend 保持实验性且不替换 `packed_numa`。

阶段二建议形成独立提交：

```text
perf(moe): add dynamic two-dimensional CPU expert scheduling
```

## 5. 阶段三：NUMA 权重切片

### 5.1 目标与设计动机

当前 owner-EP 布局把一个完整 expert 放在一个 NUMA node。Decode 每层只有 8 个
active experts，且路由可能不均衡，因此无法稳定使用全部 NUMA 内存带宽。

新增独立的 NUMA-sharded backend，将每个 expert 的 intermediate dimension `I`
切到所有选定 NUMA nodes：

```text
W13: [2I, H] -> node-local [2I_s, H]
W2:  [H, I]  -> node-local [H, I_s]
```

每个 node 使用本地 W13 shard 计算 `Gate/Up -> activation_s`，再使用对应的 W2
列 shard 得到 `[M,H]` partial output。所有 node partial outputs 相加即为原 expert
输出。输入 activation 和最终 partial output 很小，expert 大权重不发生远端读取。

### 5.2 权重格式与加载

- 保留现有 canonical FP32 sidecar，不改变 checkpoint 语义；
- 新增带版本的 packed-shard manifest，记录模型标识、shape、dtype、layout version、
  shard count、alignment 和源权重 fingerprint；
- shard 按 intermediate blocks 均衡划分，并满足当前 packed lane/vector alignment；
- 通过 node-local worker first-touch 分配每个 shard 的物理页；
- manifest、topology 或 fingerprint 不匹配时明确报错，不静默重新解释权重；
- 第一版允许从 canonical sidecar 在加载阶段 pack，是否持久化 packed shards 由启动
  时间和磁盘占用数据决定。

### 5.3 执行与规约

- 所有 NUMA nodes 同时处理同一批 active experts 的本地 shard；
- node 内继续复用阶段二的动态任务队列；
- 每 node 先完成本地 routing-weighted accumulation，再按 `[tokens,H]` 规约，避免
  传递每个 expert 的完整 partial output；
- 规约使用独立 buffer，不允许多个 node 对同一 cache line 做细粒度原子累加；
- Decode 优先验证 tree/分层规约；大 Prefill 同时测串行、并行和分层规约成本；
- profile 必须把本地 GEMM、partial accumulation、跨 node reduction 分开计时。

### 5.4 Owner-EP 与 NUMA-TP 的选择

NUMA-TP 预期最有利于 `M=1` Decode，因为它能让一个 expert 同时使用多个 node 的
本地内存带宽。但 2048/4096-token Prefill 的 `[tokens,H]` partial output 更大，
规约可能抵消收益。因此第一版不能删除 owner-EP，也不预设 NUMA-TP 对所有阶段更快。

第三阶段按以下决策执行：

1. 以独立 backend 对比 owner-EP 和 NUMA-TP 的完整曲线；
2. 如果 NUMA-TP 同时赢得 Decode 和大 Prefill，则作为后续统一布局候选；
3. 如果 NUMA-TP 只改善 Decode，则评估双布局的内存成本与收益；
4. 如果双布局不值得，则保留启动时 backend 选择，或将大 Prefill 交给后续 NPU 路径；
5. 不在没有 profile 的情况下引入运行时三级缓存或动态搬移权重。

### 5.5 阶段三验收

- shard 重组后的 W13/W2 与 canonical FP32 权重逐元素一致；
- 不同 shard count、不能整除的 `I` 和尾块均与 reference 数值对齐；
- 运行时只读取 node-local shard，远端访问通过 topology/affinity 检查和计数验证；
- Decode 分别报告 local GEMV、partial accumulation、reduction 和总 backend 时间；
- 完整复跑阶段一曲线，明确 NUMA-TP 对各 Prefill 规模的收益或回退；
- 只有达到 Decode backend 至少 15% 提升且正确性不变，才考虑作为推荐路径；
- 未达到门槛时保留实验 backend，不影响现有回退路径。

阶段三建议形成独立提交：

```text
perf(moe): add NUMA-sharded CPU expert execution
```

## 6. 实施顺序与停止条件

严格按以下顺序执行：

```text
Prefill 曲线与可观测性
        |
        v
用真实 M 分布确定调度策略
        |
        v
动态二维调度与完整曲线回归
        |
        v
NUMA 权重切片与规约
        |
        v
决定 owner-EP、NUMA-TP 或分阶段路径
```

停止条件：

- 阶段一数据不足时，不进入调度阈值实现；
- 阶段二数值或 128-token 回归不通过时，不叠加 NUMA shard；
- NUMA-TP 的 GEMM 收益小于 reduction/同步成本时，不将其设为默认；
- 每阶段必须能独立回退和单独归因，不能把调度、sharding、量化、prefetch 合成一次
  无法解释的性能提交。

## 7. 分支、提交与开发日志

建议在当前 persistent executor 工作形成稳定提交后，按依赖关系使用三个堆叠分支：

```text
feature/cpu-moe-prefill-curve
  -> feature/cpu-moe-dynamic-2d-scheduler
  -> feature/cpu-moe-numa-weight-sharding
```

每个提交必须按照 `AGENTS.md`：

- 使用 Conventional Commit 并包含 sign-off；
- 同提交更新 `docs/cpu-moe-offload-development-log.md`；
- 只记录实际执行的测试，未执行的 NPU 测试必须明确标注；
- 不经用户明确授权不 commit、不 push、不启动 NPU profile。

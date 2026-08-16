# CPU MoE 持久化 NUMA 线程池实现计划

## 1. 背景和实测结论

`packed_numa` 第一版每个 MoE layer 进入一个新的全局 OpenMP
parallel region，并在算子进出时对每个 worker 执行 affinity 保存、
绑核和恢复。Qwen3-VL-30B-A3B 每个 decode token 需要经过 48 个
MoE layer，这种固定开销被放大。

相同 128/16 P0 负载的三轮平均值：

| 实现 | Request | ITL | Decode backend/token | Decode GEMM/token |
| --- | ---: | ---: | ---: | ---: |
| `packed_neon/20` | 9.72 s | 358 ms | 224 ms | 213 ms |
| `packed_numa/24` | 12.30 s | 495 ms | 366 ms | 271 ms |
| `packed_numa/168` | 27.62 s | 1213 ms | 1104 ms | 410 ms |

24 和 168 线程使用相同 7 个 NUMA node 和相同 expert owner 规则。
降低总线程数后 backend 比 GEMM 本身恢复得更多，说明主要回归来自
大线程团队的管理、同步和跨 socket coherency，而不是已证实的远端
权重带宽问题。

## 2. 目标与边界

本分支保留 `torch_reference` 和 `packed_neon` 回退路径，只替换显式选择
`packed_numa` 时的运行时调度。

目标：

- EngineCore 进程内相同拓扑的 48 个 MoE layer 共享一个 executor；
- worker 只创建一次并只绑核一次，空闲时通过 condition variable
  睡眠；
- 每层只唤醒实际参与 expert 计算的 worker；
- decode 优先 expert 间并行，单 expert 只使用小团队；
- prefill 根据实际 expert `M` 和本 node 的 active expert 数调整团队；
- gather 和 weighted reduction 不再启动全部 NUMA worker；
- 保持 expert owner、NUMA first-touch packed 权重和数学语义不变。

本轮不实现 NPU residency、prefetch、量化、多请求并发或跨 layer
pipeline。

## 3. Executor 生命周期

`packed_numa` 在第一层准备权重时初始化 C++ executor。Executor 是该
EngineCore 进程的有意图的可变共享状态，具有以下限制：

- 一个进程只允许一组 `cpu_ids/node_offsets`；
- 后续 47 层必须使用完全相同的拓扑，不一致立即报错；
- executor 持有每 CPU 一个 `std::thread`，线程启动时绑到唯一
  CPU，不在 operator 边界恢复 affinity；
- executor 在进程退出时停止并 join 所有 worker；
- forward 提交是同步且串行的，与当前单请求 MVP 一致。

初始化/查询 operator 返回 worker 数、NUMA node 数、绑核成功数和累计
submission 数，用于验证线程没有每层重建。

## 4. 调度策略

Expert 权重 owner 保持：

```text
owner_node = expert_id % selected_node_count
```

每个 node 根据本次路由独立规划统一 team size。首先根据该 node
最大 expert `M` 得到理想值：

| Expert M | 理想线程数 |
| ---: | ---: |
| 1 | 4 |
| 2–16 | 2 |
| 17–64 | 4 |
| 65–256 | 8 |
| >256 | 16 |

然后使用下式优先保证 active experts 同时执行：

```text
team_size = min(ideal_team_size,
                max(1, node_threads / local_active_experts))
```

当 active experts 多于 node threads 时，每 expert 使用一线程并分 wave
执行。同一 wave 内的 experts 并行；一个 expert 的 W13、SwiGLU 和 W2
由其小团队协作。只唤醒该 node 规划所需的前缀 worker，没有命中
expert 的 node 不唤醒。

## 5. Operator 数据流

调用线程负责低算量阶段：

1. 验证 tensor shape/dtype/layout；
2. 统计 expert counts，构造 stable slot permutation 和 node plans；
3. 串行 gather/转 FP32；
4. 向持久 executor 提交一个 expert-compute job；
5. 串行 routing-weighted reduction 和输出 dtype 转换。

gather/reduction 的数据量远小于 expert 权重读取。先用串行紧凑循环避免
为 decode 的几 KB 工作唤醒 168 线程；若后续大 batch profile 证明它们成为
瓶颈，再单独增加持久池的阈值并行路径。

## 6. 同步和正确性

- 主线程保持 tensor 强引用，executor 返回前 worker 只保存当次调用的
  raw pointer；
- 同 expert team 只在 W13→activation 和 activation→W2 数据依赖处
  barrier；
- wave 结束时只在当前 node 的 active workers 之间 barrier；
- 主线程等待本次所有 active workers 完成后才做 reduction；
- 异常拓扑、绑核失败、团队为空或 executor 并发重入都 fail closed。

## 7. 验证计划

CPU-only：

- 现有 FP32/BF16、不同 token/top-k 数值对齐；
- 连续两次 forward 与 reference 一致；
- 第二个 backend 复用同一 executor，affinity bind count 不增长；
- submission count 按 forward 次数增长；
- Python 单元测、C++ syntax-only、`compileall` 和 `git diff --check`。

用户重编小型 CPU extension 后手动执行：

1. CPU-only NUMA extension tests；
2. `packed_numa/24` 三轮 128/16 profile；
3. 正确性确认后再跑 `packed_numa/168`；
4. 对比 executor submissions/binds、decode backend/GEMM、prefill backend/GEMM
   和波动。

本计划不预先承诺 168 线程加速。验收首先要求消除随线程团队规模
增长的固定回归，再根据真实结果调整 team-size 阈值。

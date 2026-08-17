# CPU MoE Decode 混合自旋执行器

## 背景与证据

`packed_numa_tp` 已经复用持久化线程，但旧执行器在每一层结束后立即让 worker 进入
`condition_variable`。下一层提交时，控制线程再逐个获取 worker mutex、更新任务并
`notify_one()`。真实 NPU3 profile（`20260817T045229Z-p0-in128-out16-r3`）显示：

- 每层 28 个活跃 worker 的启动扇出 P50 为 `2.89-3.21 ms`，P95 为
  `14.19-15.91 ms`；
- NUMA7 最后到达 W2 global barrier 的比例为 52.4%，但其真正开始后的 critical W13
  compute 通常只有 `1.2-1.35 ms`；
- 同一 token 内相邻 MoE 层间隔中位数约 `3.74 ms`，而 token 边界约 `9-10 ms`。

因此当前首要问题不是再切 GEMV，而是避免热 Decode 层之间反复进入内核等待队列。

## 参考 KTransformers 的实现思想

KTransformers CPU worker pool 使用持久线程和分级等待：worker 完成任务后先轮询原子
任务状态；只有连续空闲超过约 50 ms 才进入条件变量休眠。这样热流水中的相邻任务不
需要 futex 唤醒，长时间无任务时又不会永久占用核心。

本实现只借用这个执行器思想，不照搬 50 ms 参数。当前实测层间隔远小于 50 ms，且
NPU 与 CPU 共机运行，所以使用更保守的、可配置的 `5 ms` 默认值。

## 第一版方案

新增非敏感环境变量：

```bash
VLLM_ASCEND_CPU_MOE_DECODE_SPIN_US=5000
```

取值范围为 `0..50000` 微秒，只在 `packed_numa_tp` 的单 token Decode 路径使用：

- `0`：完全关闭短时自旋，作为旧行为 A/B 基线；
- `5000`：默认值，覆盖大多数同 token 层间隔；
- 超时后：worker 重新进入条件变量，不跨较长 token/NPU 空档持续空转。

执行器把每个 worker 的任务指针、generation、parked 和 stop 状态改为原子发布。活跃
worker 完成一层后按本次提交的预算轮询 generation；若下一层已经提交就直接执行，若
预算耗尽则以无丢唤醒的顺序标记 parked 并睡眠。提交线程仅在 worker 已 parked 时调用
`notify_one()`，不再逐 worker 获取 mutex。

只有上一层实际参与 Decode 的 worker 会短时自旋。当前配置为 7 个 NUMA 节点、每节点
4 个 worker，即最多 28 个；其余持久 worker 保持睡眠。Prefill 的 owner-EP 调用不传
自旋预算，行为不变。

## 正确性边界

- `Run` 仍由全局 run mutex 串行化，保持单个栈上 `RunContext` 的生命周期安全；
- generation 使用 release/acquire 发布任务指针；
- worker 在 park 前先发布 `parked=true`，再复查 generation，避免提交发生在“检查无
  任务”和真正 sleep 之间造成丢唤醒；
- 异常收集、完成计数、线程绑核和 NUMA topology 约束保持不变；
- operator ABI 使用新名字，旧扩展会明确报缺少算子而不是静默退回旧等待策略。

## 验证与停止条件

实现后先完成 CPU 数值测试和 Python 单测，再由用户重编 optional CPU extension 并在
NPU3 进行 A/B：

1. `spin_us=0` 复现旧等待基线；
2. `spin_us=5000` 做无 trace 三轮性能测试；
3. 只在诊断轮开启 worker trace，验证 P50 启动扇出和 NUMA7 拖尾是否下降。

成功标准是无 trace Decode backend wall 至少改善 10%，同时数值测试通过。若启动扇出
明显下降但端到端不足 10%，说明下一个瓶颈已转移到 GEMV/规约；若启动扇出没有下降，
则停止继续调自旋参数并检查 worker 是否在层间超过预算或受到系统调度抢占。

## 资源代价

最坏情况下，28 个活跃 worker 在每层后各轮询 5 ms。它消耗专用 CPU 时间，但轮询只读
小型原子状态，不扫描 expert 权重，因此不应直接产生大量 DDR 流量。CPUSET 必须继续
排除 NPU runtime 使用的核心；如果实际机器存在共享租户或 CPU 抢占，应使用 `0` 关闭
或缩短预算。

# CPU MoE Decode NUMA优化阶段性结果

## 目的与口径

本文档记录2026-08-18完成的CPU MoE Decode核心分配和权重NUMA布局优化，把
“worker在哪个CPU上运行”和“权重物理页在哪个NUMA node”两类问题分开记录。

共同工作负载为Qwen3-VL-30B-A3B-Instruct、48个MoE层、128个expert、Top-K=8、
FP32 CPU expert权重和`packed_numa_tp` backend。主要测试使用96个persistent worker、
7个NUMA node和每node 4个Decode worker，输入均为128 token。

早期记录使用NPU 3和16个输出token，后期严格页审计使用NPU 4和32个输出token。
因此：

- Decode backend/token、GEMM/token和推导权重带宽可用于跨阶段判断CPU路径；
- 端到端ITL和tokens/s会受NPU、CPUSET和输出长度影响，严格`mbind`的端到端收益应
  优先比较同为NPU 4、in128/out32的页审计baseline和最终结果；
- 全部数据都来自开启详细指标的profile，其中少量Python统计开销不代表正式运行上限。

## 阶段时间线

### 阶段0：Ascend绑核覆盖CPU MoE worker

代表结果：

```text
/workspace/lyt/results/cpu-moe-profile/
20260818T031248Z-p0-in128-out16-r1
```

`20260818T080428Z-p0-in128-out16-r1`以几乎相同的`1.568 token/s`复现性能，并直接
记录了根因：后端虽然配置了96个worker和7个NUMA node，但Ascend在warmup后对
EngineCore PID执行`taskset -acp`，把进程内全部CPU MoE worker都改成仅允许在
`26-45`这20个CPU上运行。所谓的96线程跨NUMA计算实际上没有发生，并且整进程
`migratepages`还可能改变已经first-touch的权重页。

### 阶段1：保留persistent worker亲和性

对应提交：`1cbe8181 fix(moe): preserve NUMA workers during Ascend CPU binding`

代表结果：

```text
/workspace/lyt/results/cpu-moe-profile/
20260818T100923Z-p0-in128-out16-r1
```

修复后Ascend CPU binding只调整非`vmoe_c*`线程，CPU MoE worker继续绑定自己的单个CPU；
CPU MoE开启时跳过整进程`migratepages`，并在启动后逐线程验证affinity。结果为
96个worker全部可见、affinity mismatch=0。

这一步修复的是“计算核心分配”，没有修复file-backed packed权重的物理页布局。

### 阶段2：packed权重匿名重落页

对应提交：

- `cc13a29a fix(moe): restore NUMA locality for packed weights`
- `a1524811 docs(moe): record packed NUMA locality results`

代表结果：

```text
/workspace/lyt/results/cpu-moe-profile/
20260818T125414Z-p0-in128-out16-r3
```

原始sidecar由safetensors以file-backed mmap方式读取，磁盘文件只保存逻辑NUMA维度，
不保存物理页归属。这一阶段把owner和NUMA-TP四套权重复制到新匿名tensor，
并让后续使用它们的绑核worker完成first-touch。Decode最低权重带宽从约38 GB/s
上升到约67.5 GB/s。

但CPU affinity + first-touch仍只是本地优先策略，当本地node有内存压力时内核可以回退到
远端node。这一阶段还没有严格的物理页证据。

### 阶段3：页审计证明first-touch不完整

对应提交：`7b44463f test(moe): audit packed weight NUMA pages`

代表结果：

```text
/workspace/lyt/results/cpu-moe-profile/
20260818T133047Z-p0-in128-out32-r3
```

进程内使用`move_pages(nodes=NULL)`抽样查询物理页，不迁移页面。96个worker的affinity
mismatch仍为0，但请求结束后四套布局只有：

| 布局 | 本地率 |
| --- | ---: |
| owner W13 | 57.845% |
| owner W2 | 52.759% |
| NUMA-TP W13 | 54.362% |
| NUMA-TP W2 | 53.664% |

这证明线程亲和性已正确，但约一半权重页仍不在预期node。该结果是后续严格
`mbind`的同配置NPU 4 baseline。

### 阶段4：严格NUMA策略及`maxnode` Bug修复

对应提交：

- `f6aa9f3a fix(moe): enforce strict NUMA weight placement`
- `666bc2fb fix(moe): use a complete NUMA policy mask`

严格版为四套权重分配page-aligned匿名mmap，按owner expert或TP shard设置
`MPOL_BIND | MPOL_F_STATIC_NODES`，拷贝后使用`MPOL_MF_MOVE | MPOL_MF_STRICT`收敛布局，
并检查每一个4 KiB页。

第一版把`mbind` syscall的`maxnode`错理解为“目标node + 1”，导致node 0以
`maxnode=1`启动时返回`EINVAL`。该次启动没有产生性能数据。`666bc2fb`改为传入
完整1024-bit nodemask宽度，但仍只置位单个目标node。

最终结果：

```text
/workspace/lyt/results/cpu-moe-profile/
20260818T152117Z-p0-in128-out32-r3
```

after-load、after-warmup和after-requests三个阶段的owner W13/W2、NUMA-TP W13/W2均为
100% local、0 remote、0 error，所有单层最低率也是100%。

## Decode整体性能演进

阶段0使用`031248` Run 1，阶段1使用`100923` Run 1，阶段2使用`125414` Run 3。
阶段3和4均使用NPU 4、in128/out32的Run 3，是严格布局前后最可比的A/B。

| 阶段 | Decode tok/s | ITL | CPU MoE/token | Backend/token | GEMM/token | 最低权重带宽 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0. worker被压到20核 | 1.568 | 637.75 ms | 561.71 ms | 505.47 ms | 485.22 ms | 14.94 GB/s |
| 1. worker亲和性修复 | 3.053 | 327.54 ms | 243.01 ms | 210.13 ms | 190.60 ms | 38.03 GB/s |
| 2. 匿名first-touch重落页 | 4.168 | 239.95 ms | 156.93 ms | 126.82 ms | 107.35 ms | 67.52 GB/s |
| 3. 页审计baseline，本地率约55% | 3.747 | 266.87 ms | 158.52 ms | 124.17 ms | 104.96 ms | 69.05 GB/s |
| 4. 严格布局100% local | 4.320 | 231.47 ms | 120.30 ms | 85.40 ms | 66.19 ms | 109.51 GB/s |

三次关键归因：

| 可比阶段 | Decode tok/s | ITL | Backend | GEMM | 权重带宽 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 核心亲和性修复：0 → 1 | +94.7% | -48.6% | -58.4% | -60.7% | +154.6% |
| first-touch重落页：1 → 2 | +36.5% | -26.7% | -39.6% | -43.7% | +77.6% |
| 严格布局，同NPU 4：3 → 4 | +15.3% | -13.3% | -31.2% | -36.9% | +58.6% |

从最早可复现的错误绑核到最终严格布局，Decode从1.568提高到4.320 token/s，
backend从505.47 ms/token降到85.40 ms/token。该首尾对比跨了NPU和输出长度，
用于表达项目阶段性进展，不应当作严格的单变量benchmark。

## 当前Decode时间分解

以最终`152117` Run 3为准，端到端ITL为231.47 ms/token：

| 部分 | 时间/token | 占backend | 占CPU MoE | 占端到端ITL |
| --- | ---: | ---: | ---: | ---: |
| W13 GEMM | 45.48 ms | 53.3% | 37.8% | 19.6% |
| W2 GEMM | 20.71 ms | 24.2% | 17.2% | 8.9% |
| GEMM合计 | 66.19 ms | 77.5% | 55.0% | 28.6% |
| weighted reduction | 17.13 ms | 20.1% | 14.2% | 7.4% |
| backend其他 | 2.08 ms | 2.4% | 1.7% | 0.9% |
| backend外层间隙 | 15.98 ms | - | 13.3% | 6.9% |
| D2H | 13.56 ms | - | 11.3% | 5.9% |
| H2D | 5.01 ms | - | 4.2% | 2.2% |
| observer/boundary | 0.36 ms | - | 0.3% | 0.2% |
| CPU MoE合计 | 120.30 ms | - | 100.0% | 52.0% |
| MoE之外的模型和引擎路径 | 111.17 ms | - | - | 48.0% |

这个表中的85.40 ms是整个CPU backend，不是GEMM之外的额外时间；其中66.19 ms
就是GEMM。同样，端到端非CPU MoE部分是约111 ms/token，早期NPU 3、out16结果中才是
约83--84 ms/token。

reduction在五个阶段中始终约为17 ms/token。随着GEMM加速，它已从backend的约3%
上升到20%，证明它是下一个独立瓶颈，而不是严格NUMA修复新增的回归。

## Prefill的同步变化

严格布局同时修复了Prefill使用的owner W13/W2，因此不只影响Decode。同为NPU 4的
阶段3 → 4，Prefill backend从1088.95 ms降到778.40 ms（-28.5%），GEMM从
1004.11 ms降到699.97 ms（-30.3%），推导最低权重带宽从79.02 GB/s提高到
113.36 GB/s（+43.5%）。

## 当前结论与后续顺序

1. CPU worker affinity和权重物理页是两个独立问题；两者都已经用运行时检查闭环。
2. 四套权重三个阶段均100% local，Decode已经达到约109.5 GB/s。NUMA布局不再是
   当前主要未知项。
3. GEMM仍占backend的77.5%，但相对独立正确local placement微基准约133 GB/s，可见
   余量已缩小。后续应先用精确Decode shape验证kernel和外部tiling上限。
4. weighted reduction稳定占17 ms/token，而算术量很小，是低风险优先项。
5. backend外层约16 ms/token包含详细profile的Python统计；修改生产调度前应先用
   关闭详细指标的运行分离真实开销。


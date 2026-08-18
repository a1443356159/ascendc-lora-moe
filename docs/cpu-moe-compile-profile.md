# CPU MoE Compile模式详细Profile

## 目标与边界

该功能用于解释PIECEWISE compile模式下的端到端时间，而不是把CPU kernel编译进
ACLGraph。当前图切分保持不变：`vllm::moe_forward`和
`vllm::moe_forward_shared`整个MoE runner留在图外，MoE层之间的NPU子图继续由
vLLM-Ascend compile并通过ACLGraph重放。

`--execution-mode compile --profile-mode detailed`只在这个图外CPU MoE区间采集：

- NPU hidden state、Top-K ID和权重的D2H；
- CPU backend总时间及W13 GEMM、activation、W2 GEMM、weighted reduction等明细；
- CPU结果的H2D；
- 每层CPU-offload总时间，以及请求总时间减去全部已计时offload区间后的
  non-MoE/unattributed时间。

它不会打开逐调用日志、worker timeline、tracefs scheduler trace或NUMA page audit。这些
observer仍不允许与compile详细profile组合，以免把调度跟踪开销混入本次分解。

## 实现要点

observer-free compile仍使用原来的opaque CPU边界。详细profile改走图外Python计时路径，
但CPU结果不会通过`.to(NPU)`创建临时设备tensor。每个MoE layer继续按
device、dtype、shape和stride复用固定地址NPU输出buffer，并通过`copy_`覆盖内容，保证后续
ACLGraph capture/replay看到的输入地址稳定。

因此两种模式的用途不同：

- `compile/off`用于测量尽可能接近真实运行的端到端性能；
- `compile/detailed`用于分解CPU MoE瓶颈，计时observer本身可能使性能略慢，不能把它的
  tokens/s直接当作最终compile性能。

## 运行环境

```bash
source /workspace/lyt/miniforge3/etc/profile.d/conda.sh
conda activate vllm-ascend-kt
cd /workspace/lyt/vllm-ascend-kt

export ASCEND_RT_VISIBLE_DEVICES=6
export SOC_VERSION=ascend910b2
export OMP_NUM_THREADS=1
unset VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH
export VLLM_ASCEND_CPU_MOE_PACKED_WEIGHTS_PATH=\
/workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct-cpu-experts-packed-n7
```

NPU 6只是已验证拓扑下的示例。运行前确认设备空闲；若更换NPU，也要避开它的本地CPU核并
相应修改`--cpu-cpuset`。

## 推荐测试

以下命令只加载一次模型，预热一次，然后对同一个128-token输入和32-token输出测量三次：

```bash
python benchmarks/cpu_moe_offload/run_cpu_profile.py \
  --model /workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct \
  --execution-mode compile \
  --profile-mode detailed \
  --cpu-backend packed_numa_tp \
  --cpu-cpuset 0-95,120-191 \
  --cpu-threads 96 \
  --cpu-decode-threads-per-numa 4 \
  --cpu-decode-spin-us 5000 \
  --input-tokens 128 \
  --output-tokens 32 \
  --warmup-runs 1 \
  --repeats 3 \
  --max-model-len 4096 \
  --max-num-batched-tokens 128 \
  --gpu-memory-utilization 0.9 \
  --output-root /workspace/lyt/results/cpu-moe-compile-profile
```

如果需要在同一个engine中观察128/2048/4096 Prefill和后续Decode，可运行：

```bash
python benchmarks/cpu_moe_offload/run_prefill_curve.py \
  --model /workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct \
  --input-tokens 128 2048 4096 \
  --output-tokens 32 \
  --execution-mode compile \
  --profile-mode detailed \
  --numa-backend packed_numa_tp \
  --numa-threads 96 \
  --cpu-cpuset 0-95,120-191 \
  --cpu-decode-threads-per-numa 4 \
  --cpu-decode-spin-us 5000 \
  --warmup-runs 1 \
  --repeats 3 \
  --max-model-len 8192 \
  --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.9 \
  --skip-packed-neon-reference \
  --output-root /workspace/lyt/results/cpu-moe-compile-profile-curve
```

## 结果判读

单点测试顶层及每个`run-XX`目录均生成`cpu_profile_summary.md`和JSON原始数据。报告会显式
标记：

```text
Execution mode: compile
Profile mode: detailed
Profile scope: graph_external_cpu_moe
```

Decode重点看：

- `MoE total/token`：48层从Top-K之后的D2H开始、到H2D完成为止的CPU offload总成本；
- `backend/token`及GEMM、weighted reduction明细：CPU计算内部成本；
- D2H/H2D：同步传输成本；
- `Non-MoE/unattributed`除以实际Decode步数：compile后的NPU、Python和框架剩余成本。

`Non-MoE/unattributed`是请求wall time减去已计时CPU-offload区间的剩余量，不是一个单独
埋点，因此包含图外router/Top-K与MoE wrapper、NPU子图、采样、调度以及尚未细分的运行时
开销。最终性能仍应与同配置`compile/off`结果交叉验证。

## NPU 6详细Profile结果

提交`484b9dbf`在NPU 6完成128-token输入、32-token输出、一次warmup和三次测量。原始结果位于：

```text
/workspace/lyt/results/cpu-moe-compile-profile/
  20260818T175352Z-p0-in128-out32-r3/
```

Run 2/3稳定值为约`191.4 ms ITL / 5.22 tok/s`，TTFT为`1.22--1.26 s`。同一compile实现关闭
observer时此前约为`168 ms / 5.93 tok/s`；因此详细profile结果用于时间归因，不能作为最终
吞吐。Run 3每个Decode token的主要时间为：

| 区间 | 时间 |
| --- | ---: |
| CPU offload总计 | 123.76 ms |
| D2H | 13.06 ms |
| CPU phase | 105.10 ms |
| H2D | 5.42 ms |
| CPU backend | 86.75 ms |
| W13 GEMV | 45.97 ms |
| W2 GEMV | 21.31 ms |
| Weighted reduction | 17.31 ms |
| Backend外层差值 | 18.35 ms |
| ITL减去CPU offload | 约67.8 ms |

`backend外层差值`包含详细metrics返回、Python/C++边界和指标聚合，可能解释observer-on相对
observer-off的大部分约23 ms差距。不能把它全部视为生产执行开销。

本次profile还直接确认：persistent executor每个NUMA实际拥有13--14个worker，但Decode
team固定为4个active worker。GEMV最低估算聚合带宽只有约`107.7 GB/s`，与单NUMA实验中
4-worker未打满节点带宽的现象一致。因此下一阶段优先增加node内expert/output-tile任务并行，
而不是先替换1x16 GEMV微内核。

另一个待办是CPU亲和性存在重叠：EngineCore允许CPU为`122-141`，NUMA5的CPU MoE worker
使用`120-133`，两者重叠`122-133`共12核。当前数据没有显示它是首要瓶颈，暂不修改；后续
扩大Decode active team或分析NUMA straggler时必须重新隔离并做A/B。

## 限制

- 仅支持`packed_numa_tp`、单NPU、TP/EP/PP为1；
- 固定输出buffer当前按layer和shape复用，不支持同一layer、同shape的并发请求；
- 详细profile不支持worker/scheduler/page-audit observer；
- 真实ACLGraph行为必须在NPU上验证，本提交只执行CPU-only测试和参数检查。

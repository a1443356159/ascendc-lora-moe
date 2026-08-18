# CPU MoE PIECEWISE Compile实验

## 目标

验证关闭全部CPU MoE profiling后，vLLM-Ascend的编译/ACLGraph路径能否降低单请求Decode中
约百毫秒级的非CPU-MoE时间，并改善端到端ITL和tokens/s。

这不是把CPU kernel编译进ACLGraph。实验将每层完整的
`NPU -> D2H -> CPU MoE -> H2D -> NPU`异构区间注册为一个opaque自定义算子。由于vLLM在它
外层已经使用opaque的`vllm::moe_forward`/`vllm::moe_forward_shared`封装整个MoE runner，
Dynamo看不到嵌套的CPU边界；因此`PIECEWISE`必须在这两个外层runner op处切分，同时保留
内层CPU边界作为运行时契约。CPU传输、persistent NUMA executor和CPU权重均留在图外，
MoE层之间的NPU子图由现有vLLM-Ascend编译和ACLGraph机制处理。每层为每种实际shape持有一个
强引用的静态NPU输出buffer；H2D通过`copy_`覆盖该buffer，保证下游ACLGraph capture与replay
始终读取相同设备地址。

实验默认关闭，仅支持当前`packed_numa_tp`路径。端到端A/B必须使用`--profile-mode off`关闭
全部observer。后续分支也支持`--profile-mode detailed`只采集图外CPU MoE phase/backend
数据；该模式的用途、命令和限制见[Compile模式详细Profile](./cpu-moe-compile-profile.md)。

## 环境

若当前shell还没有激活环境，可只初始化当前shell，不执行`conda init`：

```bash
source /workspace/lyt/miniforge3/etc/profile.d/conda.sh
conda activate vllm-ascend-kt
cd /workspace/lyt/vllm-ascend-kt
```

本实验只增加Python图边界，不修改CPU扩展ABI，因此不需要重新编译
`vllm_ascend._cpu_moe_ext`。继续使用已经严格NUMA放置的packed sidecar：

```bash
export ASCEND_RT_VISIBLE_DEVICES=4
export SOC_VERSION=ascend910b2
export OMP_NUM_THREADS=1
unset VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH
export VLLM_ASCEND_CPU_MOE_PACKED_WEIGHTS_PATH=\
/workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct-cpu-experts-packed-n7
```

运行前应确认NPU 4空闲；若改用其他NPU，要同时避开该NPU的本地24核。本文的CPUSET
`0-95,120-191`是为NPU 4保留`96-119`。

## A/B测试

两个模式都关闭CPU MoE profiling并使用相同请求。每个命令只加载一次模型，先预热一次，
再连续测量三次。

### 128/2048/4096 Prefill + 32-token Decode曲线

`run_prefill_curve.py`会在一个engine中依次执行三个输入长度，每个长度独立warmup一次并测量
三次；因此每个execution mode只加载一次模型。Eager对照：

```bash
python benchmarks/cpu_moe_offload/run_prefill_curve.py \
  --model /workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct \
  --input-tokens 128 2048 4096 \
  --output-tokens 32 \
  --execution-mode eager \
  --profile-mode off \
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
  --output-root /workspace/lyt/results/cpu-moe-compile-eager-curve
```

Compile实验只把`--execution-mode eager`替换为`compile`，并使用另一个输出目录：

```bash
python benchmarks/cpu_moe_offload/run_prefill_curve.py \
  --model /workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct \
  --input-tokens 128 2048 4096 \
  --output-tokens 32 \
  --execution-mode compile \
  --profile-mode off \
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
  --output-root /workspace/lyt/results/cpu-moe-compile-piecewise-curve
```

汇总文件是顶层的`prefill_curve_summary.md`：TTFT代表端到端Prefill，mean ITL和Decode
tokens/s代表32-token Decode。三个输入使用同一个engine，但为避免前一输入的KV/request状态
影响统计，每个点仍建立独立请求并重置本点的测量结果。

### Eager对照

```bash
python benchmarks/cpu_moe_offload/run_cpu_profile.py \
  --model /workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct \
  --execution-mode eager \
  --profile-mode off \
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
  --output-root /workspace/lyt/results/cpu-moe-compile-eager
```

### PIECEWISE compile实验

```bash
python benchmarks/cpu_moe_offload/run_cpu_profile.py \
  --model /workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct \
  --execution-mode compile \
  --profile-mode off \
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
  --output-root /workspace/lyt/results/cpu-moe-compile-piecewise
```

Compile模式显式使用：

```json
{
  "cudagraph_mode": "PIECEWISE",
  "cudagraph_capture_sizes": [1],
  "splitting_ops": [
    "<vLLM默认attention与KV-cache切分点>",
    "vllm::moe_forward",
    "vllm::moe_forward_shared",
    "vllm_ascend::cpu_moe_offload_numa_tp"
  ]
}
```

只捕获size 1是因为本轮目标是单请求Decode，避免为无关batch size增加启动时间和显存。

## 结果判读

每轮结果写入：

```text
cpu_profile_summary.md
cpu_profile.json
requests.json
environment.json
```

`--profile-mode off`报告只包含request wall、TTFT、mean ITL和Decode tokens/s，不再输出
MoE分阶段时间。主要比较Run 2/3的稳定值：

- Compile能够启动并完成生成，输出不是空值；
- Mean ITL下降、Decode tokens/s提高；
- TTFT可能因首次编译/图捕获增加，不能用它单独否定Decode收益；
- `environment.json`应分别记录`execution_mode=eager/compile`、profile observer为0；
- Compile日志应显示`PIECEWISE`及CPU MoE splitting op，而不是回退为`NONE`。

如果Compile在模型初始化、Dynamo trace或ACLGraph capture时报错，保存最上方根因及
`environment.json`。本实验的第一目标就是判断当前Ascend PIECEWISE路径是否能承载每层CPU
graph boundary；不能运行也是有效结论，不应静默回退到eager后报告性能。

## NPU 6实验结果

提交`546726ec`在NPU 6、96个CPU MoE worker、7个NUMA node、每node 4个Decode worker下完成
128/2048/4096输入和32-token输出的单engine测试。日志明确出现`PIECEWISE=1`和
`Replaying aclgraph`，所有九个请求均`is_corrupted=false`。

| Input | TTFT | Mean ITL | Decode tok/s | ITL CoV |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 1.124 s | 173.487 ms | 5.764 | 1.280% |
| 2048 | 7.687 s | 168.695 ms | 5.928 | 0.199% |
| 4096 | 16.104 s | 167.570 ms | 5.968 | 0.703% |

相对此前严格NUMA布局后、开启详细observer的最佳128-token结果`231.470 ms/4.320 tok/s`，
新结果ITL降低约25%、吞吐提高约33%。这不是严格A/B，因为新结果关闭了observer；精确compile
收益仍需同配置observer-free eager对照。旧详细profile的CPU MoE约`120 ms/token`，据此估算
compile后非CPU-MoE部分从约`111 ms`降至约`48--53 ms/token`。

Compile阶段耗时`20.66 s`，engine的profile、KV cache和warmup初始化共`45.59 s`；这是启动
成本，不进入稳定请求ITL。原始汇总位于
`results/cpu-moe-compile-piecewise-curve/20260818T171940Z-p0-prefill-curve/`。

## 当前限制

- 只支持`packed_numa_tp`、TP/EP/PP均为1、单请求；
- CPU边界仍同步执行，不能隐藏D2H、CPU计算或H2D；
- 整个MoE runner暂时留在图外，不只CPU kernel和设备传输；实验评估的是MoE层之间其余NPU
  子图的编译收益；
- 静态输出buffer按层、device、dtype、shape和stride缓存；当前实验只支持单请求，不允许同一
  层并发覆盖同一个buffer；
- 已在NPU 6验证单请求Decode capture/replay；尚未验证并发请求或其他capture size。

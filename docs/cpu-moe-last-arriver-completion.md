# CPU MoE Decode last-arriver completion

## 目标

本阶段只解决 `packed_numa_tp` Decode 的完成同步，不修改 GEMV、权重布局、NUMA 分片、
Prefill 调度或 5 ms worker 混合等待策略。

旧路径在所有 worker 完成 W2 后进入一次跨 NUMA `TeamBarrier`，随后由固定 worker 做最终
规约；即使输出所需的所有 partial 已经就绪，执行器也必须等待每个 worker 离开 barrier 和
callback。timeline 中看到的约 5 ms tail 正位于这段“全员释放”路径。

本阶段把完成条件改为：**最后一个完成有效计算的 worker 决定输出何时可用，而不是等待
所有 worker 完成统一释放动作。** 这是两阶段同步优化中的第一步；更细粒度的 NUMA 任务
队列和流水化留到真实 A/B 证明仍有必要后再做。

## 实现

每个 Decode layer 使用两级单向完成计数：

1. 每个 NUMA node 的 worker 完成 W2 后，对 node-local completion counter 做一次
   `fetch_add(acq_rel)`；非最后到达者立即退出 callback，不再进入跨 NUMA barrier。
2. 每个 node 的最后到达者对 global completed-node counter 做一次 `fetch_add(acq_rel)`。
3. 最后完成的 node worker 直接读取所有 node partial，完成带 routing weight 的最终规约，
   然后向持久执行器发布 `output_ready=true`。

acquire/release 链保证最后规约 worker 能看到所有 W2 partial。发布完成之后，callback 不再
访问 operator 栈对象、tensor buffer 或 trace row。

`PersistentNumaExecutor::RunUntilOutputReady` 使用堆上共享 `RunContext`。它允许 operator
在输出完成后返回，即使少量早到 worker 仍在执行 callback 返回后的完成记账。执行器保存
该 context；下一次提交在覆盖 worker task pointer 前先等待旧 context 的 `remaining==0`。
正常 Transformer Decode 在两次 CPU MoE 之间还有 NPU 计算，这段 drain 可被层间 NPU
时间隐藏，同时仍保持对象生命周期安全。异常路径继续同步 drain 后再抛出。

Prefill 和原 `PersistentNumaExecutor::Run` 保持同步完成语义，不受本改动影响。

## Trace schema v3

前13列保留last-arriver阶段边界：

```text
w2_begin_ns
w2_end_ns
node_completion_publish_ns   # 每个 NUMA 只有最后到达 worker非-1
reduction_begin_ns           # 全局最后到达 worker非-1
reduction_end_ns
worker_done_ns               # worker最后一次有效写入完成
output_ready_return_ns       # executor解除等待并返回operator的时刻
```

随后追加Linux TID、每worker generation dispatch时间/parked状态、各阶段thread CPU time和
整层自愿/非自愿context-switch计数，用于区分真实计算、active wait、唤醒延迟和off-CPU
调度延迟。完整26列定义及解释见`cpu-moe-worker-timeline-profile.md`。

汇总不再报告已经删除的 `global barrier wait`，改为：

- `completion publish p95`：node最后一个W2完成到node completion发布的延迟；
- `output-ready lag`：全局最后一个W2完成到executor真正返回的延迟，包含规约和完成通知；
- `reduction ms`：最后一个node worker的输出规约时间。

历史 schema v1 的 trace 文件仍可保留用于基线分析，但不能用新 renderer 直接解析。

## 验证

本分支修改了 optional CPU extension ABI，必须由用户明确执行一次重编：

```bash
cd /workspace/lyt/vllm-ascend-kt
python tools/build_cpu_moe_extension.py build_ext --inplace

TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
python -m pytest -q \
tests/ut/ops/fused_moe/cpu_offload/test_numa_extension.py
```

数值测试同时覆盖 `spin_us=0/5000`、FP32/BF16、Decode/Prefill，并额外执行 back-to-back
Decode，验证提前 output-ready 后下一次 context 复用安全。trace 测试要求每个 NUMA
恰有一个 completion publisher、全局恰有一个 reduction owner。

真实 NPU3 profile 使用与 hybrid-spin 基线完全一致的参数：

```bash
cd /workspace/lyt/vllm-ascend-kt
export ASCEND_RT_VISIBLE_DEVICES=3
export OMP_NUM_THREADS=1
export VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH=\
/workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct-cpu-experts-fp32

python benchmarks/cpu_moe_offload/run_cpu_profile.py \
  --model /workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct \
  --cpu-backend packed_numa_tp \
  --cpu-cpuset 0-23,48-191 \
  --cpu-threads 96 \
  --cpu-decode-threads-per-numa 4 \
  --cpu-worker-trace \
  --input-tokens 128 \
  --output-tokens 16 \
  --repeats 3
```

重点比较：

- output-ready layer makespan 和 Decode backend ms/token；
- `output-ready lag` 是否只剩最终规约，而不再出现约 5 ms 全员释放 tail；
- 无 trace Decode token/s 是否稳定提升；
- 数值结果和 Prefill 性能是否保持。

如果 5 ms tail 消失但端到端改善很小，再进入第二步细粒度同步/任务分配；如果 tail 仍在，
先用 schema v3 确认它发生在dispatch、W13、node barrier、W2、node completion
publication还是最终规约，不继续盲改。

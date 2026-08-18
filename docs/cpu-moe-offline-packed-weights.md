# CPU MoE 离线 packed 权重

## 目标

`packed_numa_tp`当前每次启动都会对48层FP32 expert权重生成两套运行时布局：

- Prefill使用owner-EP布局`[E,N/4,K,4]`；
- Decode使用按NUMA切分intermediate维的node-major NUMA-TP布局。

离线packed sidecar将这两套结果一次生成、逐层持久化。运行时直接映射四个
safetensors张量，不再调用`cpu_moe_pack_weight_numa`或
`cpu_moe_pack_weights_numa_tp`。

第一版只消除post-load packing。vLLM仍会先执行正常checkpoint加载，然后在
`process_weights_after_loading()`中替换CPU expert参数；跳过原始BF16 expert加载属于后续
独立优化，不能与本特性混为一谈。

## Artifact约束

每层文件包含：

```text
owner_w13_weight
owner_w2_weight
numa_tp_w13_weight
numa_tp_w2_weight
```

manifest和每个layer header共同校验：

- 源模型`config.json`与`safetensors.index.json`的SHA256；
- 模型层数、expert数、hidden size和intermediate size；
- FP32 dtype与四列output block；
- packed kernel layout版本；
- NUMA node count；
- layer编号、文件名和精确tensor shape。

NUMA-TP的数值分片只依赖node count，不依赖具体Linux CPU ID。因此更换CPU列表后，如果
解析得到的node数量相同，artifact仍可使用；node数量变化时必须重新转换。

## 转换

先确认已有FP32 sidecar：

```bash
export CPU_MOE_MODEL=/workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct
export CPU_MOE_FP32=\
/workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct-cpu-experts-fp32
export CPU_MOE_PACKED=\
/workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct-cpu-experts-packed-n7
```

只验证并估算磁盘占用：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
python tools/convert_cpu_moe_experts_packed.py \
  --model "${CPU_MOE_MODEL}" \
  --fp32-sidecar "${CPU_MOE_FP32}" \
  --output "${CPU_MOE_PACKED}" \
  --cpu-set 0-143,168-191 \
  --runtime-threads 24 \
  --threads 24 \
  --dry-run
```

正式转换时删除`--dry-run`。转换器会输出每层的load、owner-EP pack、NUMA-TP pack和write
阶段，以及累计运行时间。中断后使用完全相同的参数并增加`--resume`；已有layer会先完整
校验，错误或来源不一致时直接失败，不会静默覆盖。

`--cpu-set`和`--runtime-threads`应与后续vLLM运行配置一致。也可用
`--numa-nodes N`直接指定逻辑分片数，但前者更不容易配错。

## 运行

离线artifact只支持`packed_numa_tp`：

```bash
unset VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH
export VLLM_ASCEND_CPU_MOE_PACKED_WEIGHTS_PATH="${CPU_MOE_PACKED}"
export VLLM_ASCEND_CPU_MOE_BACKEND=packed_numa_tp
export VLLM_ASCEND_CPU_MOE_CPUSET=0-143,168-191
export VLLM_ASCEND_CPU_MOE_THREADS=24
```

随后使用原有`run_cpu_profile.py`或服务启动命令。运行时会验证artifact中的NUMA node count
与`CPUSET + THREADS`解析出的拓扑一致。不要同时设置FP32 sidecar和packed sidecar变量；
配置会将其视为歧义并拒绝启动。

## 性能与内存边界

- 两套布局都为FP32，磁盘和运行时虚拟地址空间约为单份FP32 sidecar的两倍；
- safetensors映射避免重新转置和复制，但冷文件页仍需要由磁盘读入；
- 启动profile会触碰路由命中的expert页，首次请求仍可能承担尚未触碰页面的major fault；
- warm page cache重启收益应明显高于冷启动；
- 本特性不改变Prefill/Decode kernel、调度和数值精度。

验收时分别记录模型load、48层post-load finalize和engine profile时间，并与在线pack路径比较，
不能只看总启动时间推断收益。

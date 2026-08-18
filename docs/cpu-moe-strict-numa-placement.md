# CPU MoE严格NUMA权重摆放

## 问题

`20260818T133047Z-p0-in128-out32-r3`首次直接查询了运行时packed权重的物理页。
96个persistent worker均保持单CPU affinity且查询错误为0，但四套布局只有约
`53%--58%`页面位于预期NUMA；warmup和三轮request后没有显著恢复：

| 布局 | after load | after requests |
| --- | ---: | ---: |
| owner W13 | 57.454% | 57.845% |
| owner W2 | 53.011% | 52.759% |
| NUMA-TP W13 | 53.158% | 54.362% |
| NUMA-TP W2 | 52.520% | 53.664% |

旧加载器把匿名tensor执行`MADV_DONTNEED`后交给绑核worker复制，依赖Linux默认
first-touch。CPU affinity只决定线程在哪个CPU运行；默认内存策略在本地节点压力较大时
允许向远端node回退，因此不会因为页面位置错误而报错。当前219 GiB sidecar还会在复制时
形成大量file page cache，进一步挤压本地匿名页。

CPU MoE模式已经保留`vmoe_c*`线程affinity并跳过Ascend整进程`migratepages`；本修复不再
修改该控制流，而是为权重虚拟地址本身设置持久策略。

## 严格加载协议

离线packed sidecar格式和数值布局不变。每层加载执行：

1. 对当前layer文件调用`posix_fadvise(POSIX_FADV_DONTNEED)`，清理历史page cache；
2. mmap四个独立、page-aligned、匿名runtime storage；
3. owner W13/W2按完整expert region设置`MPOL_BIND`，物理node为
   `node_ids[expert_id % node_count]`；
4. NUMA-TP W13/W2按首维shard region设置`MPOL_BIND`，物理node为对应
   `topology.node_ids`；
5. persistent worker按原owner/TP规则复制，数值和packed layout不变；
6. 对所有region再次执行`mbind(MPOL_BIND | MPOL_F_STATIC_NODES,
   MPOL_MF_MOVE | MPOL_MF_STRICT)`；
7. 分批用`move_pages(nodes=NULL)`查询每一个4 KiB物理页。任何远端页、未驻留页或查询错误
   都使模型加载失败；
8. source tensor释放后再次fadvise整个layer文件，避免下一层复制与已驻留runtime权重争抢
   本地内存。

`MPOL_BIND`随VMA持续存在，不只是一次迁移。未来重新缺页仍受相同node mask约束。迁移和
全页检查只发生在模型启动阶段，不进入Prefill或Decode请求计时。

`mbind`v6 ABI中的`maxnode`是nodemask的可读位数，不是当前region目标node
加一。目标鲲鹏内核会拒绝不足以覆盖机器NUMA拓扑的掩码宽度；扩展统一传入
1024-bit的已分配掩码，其中仍只设置单个目标node bit。这不会放宽物理页的
允许node集合。

Qwen3-VL当前四套FP32 packed权重合计218.25 GiB。七节点布局每node需要约
`30.94--31.78 GiB`；机器每node约254 GiB，大量占用来自可回收FilePages，因此物理容量
足够。若内核仍无法满足严格策略，错误会包含tensor、region、目标node、bytes和errno，
不会静默运行远端布局。

## 构建与CPU测试

新ABI名为`cpu_moe_strict_rehome_prepacked_weights_numa`，必须重编轻量CPU扩展；不需要重新
转换packed sidecar：

```bash
cd /workspace/lyt/vllm-ascend-kt
python tools/build_cpu_moe_extension.py build_ext --inplace

TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q \
  tests/ut/ops/fused_moe/cpu_offload/test_numa_extension.py \
  -k 'strict_rehome or numa_page_sampler'
```

扩展测试同时检查数值保持、storage替换、owner/TP真实物理node、重复node拒绝和非整页region
拒绝。

## NPU 4真实验证

NPU 4运行时使用CPU `96-119`，CPU MoE使用其余七个NUMA：

```bash
export ASCEND_RT_VISIBLE_DEVICES=4
export SOC_VERSION=ascend910b2
export OMP_NUM_THREADS=1
unset VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH
export VLLM_ASCEND_CPU_MOE_PACKED_WEIGHTS_PATH=\
/workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct-cpu-experts-packed-n7

python benchmarks/cpu_moe_offload/run_cpu_profile.py \
  --model /workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct \
  --cpu-backend packed_numa_tp \
  --cpu-cpuset 0-95,120-191 \
  --cpu-threads 96 \
  --cpu-decode-threads-per-numa 4 \
  --cpu-decode-spin-us 5000 \
  --cpu-numa-page-audit \
  --input-tokens 128 \
  --output-tokens 32 \
  --warmup-runs 1 \
  --repeats 3 \
  --max-model-len 4096 \
  --max-num-batched-tokens 128
```

严格加载器已经全页验证，profile抽样仍在`after_load/after_warmup/after_requests`三个边界
检查长期稳定性。验收条件：

- 四个layout的Errors均为0；
- aggregate和minimum-layer local ratio接近100%；
- expected→actual矩阵为对角线；
- 三个stage没有明显漂移；
- worker affinity mismatch为0。

若启动因`mbind`或strict verification失败，先记录具体node和errno，不应关闭严格模式继续跑
性能。若布局正确后Decode仍约69 GB/s，下一瓶颈才转向kernel、同步、规约或INT8带宽优化。

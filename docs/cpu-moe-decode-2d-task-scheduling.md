# CPU MoE Decode NUMA内二维任务调度

## 目标

Qwen3-VL-30B-A3B在7路NUMA-TP下，每个node的本地intermediate宽度为112。旧Decode调度只按
输出通道切分，因此W13只有7个16-column分片；即使persistent executor在每个node上拥有
13--14个worker，也最多只能激活7个，常用配置则固定只激活4个。

本实验保持以下内容不变：

- NUMA-TP权重shape、packing和严格物理页放置；
- 现有NEON `1x16` GEMV微内核；
- 7个NUMA node之间的TP方式和最终规约；
- W13/SwiGLU与W2之间唯一的node-local barrier；
- last-arriver output-ready协议。

只把单个NUMA内的Decode工作从一维output-range展开为二维
`(routed slot, output tile)`任务。

## 调度方式

W13任务数：

```text
top_k * ceil(local_intermediate / 16)
= 8 * 7
= 56 tasks/node
```

每个W13任务连续完成同一个routed slot、同一个tile的Gate、Up和SwiGLU，避免Gate/Up之后
再增加barrier。W2任务数为：

```text
top_k * ceil(hidden / 16)
= 8 * 128
= 1024 tasks/node
```

worker使用静态步进分配：

```text
task = local_rank, local_rank + active_threads, ...
```

没有共享原子任务队列，也没有新增全局或NUMA内同步点。不同任务写入独立的16-float输出
cache line；W13完成后仍使用原有node-local barrier保证完整intermediate对W2可见。

每个node实际激活的worker数量为：

```text
min(node persistent workers,
    VLLM_ASCEND_CPU_MOE_DECODE_THREADS_PER_NUMA,
    max(W13 task count, W2 task count))
```

默认Decode线程上限仍保持4，以避免未经验证地改变默认运行资源。真实性能测试应显式比较
4、8、12及node可用worker上限；当前96-thread/7-node拓扑的实际上限是每node 13--14个。

## 独立实验依据

单NUMA TP7临时原型仅改变任务展开，在24线程时得到：

| 阶段 | 旧调度 | 二维任务 | 提升 |
| --- | ---: | ---: | ---: |
| W13 | 31.51 GB/s | 61.22 GB/s | 1.94x |
| W2 | 32.54 GB/s | 71.37 GB/s | 2.19x |
| W13+W2 | 0.692 ms | 0.343 ms | 2.02x |

同核数stream-read和shape sweep表明，旧`1x16`微内核已接近其实际激活核心的带宽上限；因此
本阶段不增加专用W13/W2微内核。

## 验证

CPU-only测试覆盖：

- TP7下56个W13任务无遗漏、无重复并均匀分给14个worker；
- 不能整除16的尾tile保持4-column对齐；
- 原来只有一个output tile时，两个routed slot能够激活两个worker；
- FP32/BF16 NUMA-TP数值路径和back-to-back Decode仍由extension回归覆盖。

扩展重编后，建议先运行定向正确性测试，再用相同NPU、CPUSET和packed sidecar分别测试
`decode_threads_per_numa=4/8/12/14`。详细profile必须同时检查W13、W2、reduction、ITL以及
worker trace；不能只根据单个GEMV阶段选择线程数。

## 已知限制

- 当前使用固定16-column tile；尚未实现动态tile大小或1x8 W13 tail微内核。
- 线程上限仍由显式配置控制，不自动根据系统竞争动态调整。
- 增大active team可能放大EngineCore与NUMA5 worker的CPU affinity重叠；该竞争已记录，但本
  分支不同时修改亲和性，以保持实验变量单一。
- 本改动主要面向单token Decode；多token Prefill继续走owner-EP调度，不受影响。

# Qwen3-VL CPU MoE Offload 开发日志

> 最后更新：2026-08-18
> 当前源码：`/workspace/lyt/vllm-ascend-kt`
> 用途：按分支和提交记录实现内容、验证结果、遗留问题与下一步。该文档记录项目历史，不替代提交信息和测试日志。

## 维护规则

本项目的每个 Git 提交都必须在同一个提交中更新本文档，并在对应分支章节追加一条记录。记录至少包含：

- Conventional Commit 标题；已经存在的历史提交同时记录 commit SHA；
- 变更目标及主要文件；
- 行为或接口变化；
- 实际运行的测试及结果；
- 未执行的 NPU/模型测试；
- 已知限制与下一步。

包含日志记录的提交无法在自身内容中稳定写入自己的 SHA，因为修改文档并 amend
会再次改变 SHA。因此当前提交使用 `THIS COMMIT` 标识，并用 Conventional Commit
标题唯一对应；后续提交可以在不额外制造日志修补提交的前提下补充历史 SHA。
尚未提交的工作使用 `WORKTREE`，但不能把 `WORKTREE` 记录直接提交。不要声称未执行的测试已经通过。

## 分支总览

| 分支 | 基点 | 用途 | 状态 |
| --- | --- | --- | --- |
| `origin/baseline-v0.22.1rc1` | `5f6faa0c` | vLLM-Ascend 0.22.1rc1 / CANN 9.0.0 基线 | 历史基线 |
| `feature/qwen3-vl-cpu-moe-offload-mvp` | `5f6faa0c` | Qwen3-VL routed experts CPU offload MVP | MVP 已完成 |
| `feature/moe-routing-observability` | `6419aef8` | NPU expert 热力图和 CPU phase metrics | observability 已提交 |
| `feature/cpu-moe-offline-fp32-weights` | `3bde9578` | 离线 FP32 CPU expert 权重及持久化加载 | 已提交并实测 |
| `feature/cpu-moe-packed-neon-backend` | `ed628dc3` | packed NEON kernel 和 expert-parallel CPU backend | 基线已提交 |
| `feature/cpu-moe-numa-parallel` | `46af7196` | 跨 NUMA expert 分片与 NUMA 内 cooperative kernel | 已集成到 persistent 分支里程碑 |
| `feature/cpu-moe-persistent-numa-pool` | `c83e3d45` | 持久 NUMA executor、Prefill scaling/replay 与动态队列 | 已提交 |
| `feature/cpu-moe-kt-task-scheduler` | `c83e3d45` | KT 风格 Prefill 分阶段投影任务调度 | `THIS COMMIT` |
| `fix/cpu-moe-preserve-numa-affinity` | `1cbe8181` | 修复Ascend自动绑核覆盖CPU MoE跨NUMA worker与权重placement | 已提交 |
| `fix/cpu-moe-numa-local-packed-load` | `1cbe8181` | 离线packed权重启动时按执行拓扑重建物理NUMA placement | 已实现并实测 |
| `feature/cpu-moe-numa-page-audit` | `a1524811` | 直接抽样验证owner-EP与NUMA-TP运行时物理页位置 | `THIS COMMIT` |
| `perf/cpu-moe-decode-2d-tasks` | `ad640558` | Decode NUMA内expert/output-tile二维任务展开 | `THIS COMMIT` |

## `origin/baseline-v0.22.1rc1`

### `5f6faa0c` — Prepare v0.22.1rc1 release notes

- 作为本项目 vLLM-Ascend 兼容基线。
- 配套上游 vLLM `v0.22.1`、CANN/NNAL 9.0.0、torch/torch-npu 2.10.0。
- 项目文档记录过两张 Ascend 910B2、TP=2/EP 的 Qwen3-VL 多模态 baseline；当前 `/workspace/lyt` 环境下若需引用该结果，应重新确认模型路径、命令和原始日志。

## `feature/qwen3-vl-cpu-moe-offload-mvp`

### `65a6aa7d` — `feat(moe): add CPU expert offload MVP`

目标：建立默认关闭、正确性优先的 Qwen3-VL CPU routed-expert 路径。

主要变化：

- 增加 `CpuMoEBackend`、factory 和 `TorchReferenceCpuMoEBackend`；
- CPU 保存 BF16 expert 权重，active expert 计算时临时转 FP32；
- 增加 `ExpertPlacement`，MVP 固定 `resident_npu_experts=0`；
- 增加 CPU MoE 配置和默认关闭的环境变量；
- 增加 method routing、支持范围检查和权重 metadata 工具；
- 在 Ascend fused MoE 接入 CPU offload method；
- 增加 reference 数值、routing、配置、placement 和权重工具单元测试。

已验证：

```text
pytest -q tests/ut/ops/fused_moe/cpu_offload tests/ut/test_envs.py
27 passed
```

环境重建后确认的核心版本：

```text
torch          2.10.0+cpu
torch-npu      2.10.0
vLLM           0.22.1+empty
vllm-ascend    0.1.dev3739+g65a6aa7d1 (editable)
transformers   5.5.4
triton-ascend  3.2.1
```

尚未在当前工作区验证：

- 真实 Qwen3-VL checkpoint 的 CPU Parameter 加载；
- 单层 NPU/CPU 数值对齐；
- 完整模型首 token；
- CPU offload 的 TTFT、decode latency 和内存基线。

### `4ea0829f` — `test(moe): add CPU offload correctness and performance baseline`

目标：在开始真实模型集成前，建立可重复的质量和性能记录工具。

已实现改动：

- 新增离线 correctness harness：两道固定数学题和一个短文本生成；
- 新增 P0–P5 分阶段 workload，P5 16K/1024 需要显式授权参数；
- 记录环境、Git SHA、包版本、TTFT、decode tok/s、平均 ITL、总耗时和近似进程树 RSS；
- 每个请求完成后追加 JSONL，长测失败时保留已有结果；
- 自动生成 Markdown 汇总；
- 增加纯 CPU helper 单元测试和运行说明。

提交文件：

```text
benchmarks/cpu_moe_offload/common.py
benchmarks/cpu_moe_offload/run_offline.py
benchmarks/cpu_moe_offload/README.md
tests/ut/benchmarks/test_cpu_moe_offload_common.py
```

提交时待验证：

- Ruff（当前环境尚未安装 lint requirements）；
- 真实 NPU correctness 和性能运行由用户在容器终端执行。

已完成的 CPU-only 验证：

```text
python -m compileall -q benchmarks/cpu_moe_offload \
  tests/ut/benchmarks/test_cpu_moe_offload_common.py

TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q \
  tests/ut/ops/fused_moe/cpu_offload \
  tests/ut/test_envs.py \
  tests/ut/benchmarks/test_cpu_moe_offload_common.py

36 passed
```

`--suite all --print-plan` 已确认能在导入 vLLM 和加载模型前输出正确的
correctness、P0–P4 workload 以及最低 context 长度。P5 guard 有单元测试覆盖。

提交后真实 NPU 验证：

```text
模型：Qwen/Qwen3-VL-30B-A3B-Instruct
模式：单 NPU、TP=PP=1、EP 关闭、128 experts 全部 CPU、torch_reference
multiply：888，PASS，TTFT 49.67 s，decode 0.247 tok/s
inventory：106，PASS，TTFT 47.81 s，decode 0.247 tok/s
short_explanation：输出正常，PASS，TTFT 34.97 s，decode 0.247 tok/s
模型加载：1642.20 s
峰值进程树 RSS：62.38 GiB
```

原始结果：
`/workspace/lyt/results/cpu-moe-offload/20260802T084344Z-offload-correctness/`。

该运行确认真实 checkpoint CPU expert 权重加载、完整模型首 token 和连续 decode
均能完成。尚未完成单层 CPU/NPU 数值对齐或全 NPU 输出对照。

### `6419aef8` — `perf(moe): reduce CPU offload startup profiling`

目标：避免纯文本测试为 Qwen3-VL 执行最大图片和大 token batch 的启动 profiling。

主要变化：

- 使用 `language_model_only=True`，跳过图片/视频 encoder cache profiling；
- correctness-only 和 p0-only 默认 `max_num_batched_tokens=128`；
- 包含较大性能 case 时默认上限为 1024，长输入通过 chunked prefill 处理；
- 增加 `--max-num-batched-tokens`，允许性能基线显式覆盖 scheduler budget；
- offload 模式固定 `VLLM_BATCH_INVARIANT=0`，避免 Qwen3-VL 3D linear 输入进入
  当前仅支持 2D 的 Ascend batch-invariant Triton 实现；
- `--print-plan` 输出纯文本模式、chunked prefill 和实际 profiling budget；
- 增加 profile budget helper 单元测试和运行说明。

CPU-only 验证：

```text
38 passed, 14 warnings in 0.19s
python -m compileall：通过
correctness --print-plan：language_model_only=true，max_num_batched_tokens=128
smoke --print-plan：language_model_only=true，max_num_batched_tokens=1024
git diff --check：通过
```

尚未在真实 NPU 上复测优化后的启动时间。

### Workspace 工具 — ModelScope 模型下载

新增 `/workspace/lyt/scripts/download-qwen3-vl-30b-a3b-instruct.sh`：

- 默认下载 `Qwen/Qwen3-VL-30B-A3B-Instruct`；
- 默认模型目录为 `/workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct`；
- 使用 `/workspace/lyt/.venvs/modelscope-download` 独立工具环境，不改动
  `vllm-ascend-kt` 环境或 root shell 配置；
- ModelScope 缓存位于 `/workspace/lyt/.cache/modelscope`；
- 支持自定义模型 ID、输出目录、revision 和 dry-run；
- 下载结束后检查 `config.json` 和 safetensors 权重是否存在。

已验证 Bash 语法、默认 dry-run 和自定义参数 dry-run。模型已实际下载至默认目录，
占用约 58 GiB，并成功用于上述 correctness 运行。

该脚本位于 workspace 公共目录，不属于 `vllm-ascend-kt` Git 仓库。

## `feature/moe-routing-observability`

### `3bde9578` — `feat(moe): add routing and CPU profiling tools`

- 新分支：`feature/moe-routing-observability`，基于 `6419aef8`。
- 将 expert 频率统计从 CPU offload 专用逻辑提升为 native Ascend MoE 与 CPU offload 共用的 observer。
- 大规模热力图使用两卡全 NPU（TP=2、EP enabled），默认只在 NPU 累计 logical expert counts，任务结束时通过 `LLM.apply_model()` 拉取 snapshot。
- CPU offload 只保留小规模 correctness/profile，并增加无额外 NPU synchronize 的 D2H/CPU/H2D 聚合时间。
- 新增通用文本、遥感领域文本以及本地遥感 JSONL manifest runner；遥感图像支持场景分类、目标清点、空间关系、详细描述和双时相变化检测。
- 输出按任务保存 worker 原始 snapshot、canonical snapshot、Top-8/16/32 coverage、general/remote overlap 和 Jensen-Shannon divergence。
- 提交前重新执行的 CPU-only 验证：48 个相关单元测试通过，14 个既有
  `torch.jit.script_method` deprecation warnings；`git diff --check` 通过。
- 本次提交没有启动模型、没有初始化 CANN，也没有执行真实 NPU 测试。
- 完整运行方法见 `moe-routing-heatmap-and-cpu-profile-guide.md`。
- 修复首个任务组完成后 reset 统计 Tensor 失败的问题：累加器在首次 inference
  forward 中显式创建为普通 Tensor，因此可以由 inference mode 外的
  `LLM.apply_model()` 安全执行原地清零。
- 将 CPU 性能分析从 routing runner 完全拆分：`run_routing_profile.py` 只保留
  两卡 NPU 路由分布，新的 `run_cpu_profile.py` 只执行一个固定 128/16 P0，禁用
  routing histogram，并输出外层phase、reference backend内部operation、逐层
  分布和最慢层的JSON/Markdown HPC报告。

提交后完成的真实 CPU profile：

```text
结果目录：/workspace/lyt/results/cpu-moe-profile/20260802T135408Z-p0-in128-out16
请求总耗时：139.04 s
TTFT：73.31 s
平均 ITL：4.38 s/token
CPU MoE 占请求：98.43%
Decode 权重 BF16→FP32 转换：27.68%
Decode W13/W2 GEMM：69.30%
```

该结果确认第一阶段 CPU 性能优化应先消除在线 expert 权重转换，再优化 Decode
小 M GEMV；D2H/H2D 目前不是首要瓶颈。

## `feature/cpu-moe-offline-fp32-weights`

### `9a5ac480` — `docs(moe): move development log into repository`

目标：让 CPU MoE 项目开发日志与源码提交保持原子同步。

主要变化：

- 将 workspace 文档迁入仓库内的 `docs/cpu-moe-offload-development-log.md`；
- 补记 `3bde9578` observability/profile 提交的真实 SHA、验证结果与提交后性能结论；
- 在分支总览中登记 `feature/cpu-moe-offline-fp32-weights`；
- 在 `AGENTS.md` 的项目专属规则中增加“每个提交必须同步更新开发日志”的硬性要求；
- 保留 workspace 原文档，避免现有外部链接立即失效，后续以仓库内文档为唯一维护源。

验证：

```text
git diff --check
文档维护规则和当前分支记录人工核对
```

未执行：Python 单元测试、模型加载、离线权重转换和 NPU 测试；本提交只修改文档与开发规则。

### `ed628dc3` — `feat(moe): add persistent FP32 CPU expert weights`

目标：将 CPU routed experts 离线转换并持久化为 FP32，运行时直接读取 FP32
expert 权重，消除每个 token 的 BF16→FP32 完整权重转换；NPU 侧模型继续使用
原始 BF16 checkpoint。

主要变化：

- 新增 `tools/convert_cpu_moe_experts_fp32.py`，只识别并转换 Qwen3-VL 的 48 层
  `gate_up_proj/down_proj`，不转换 attention、router、vision encoder、embedding
  或其他 dense/NPU 权重；
- sidecar 使用 48 个逐层 safetensors 文件和一个原子写入的 `manifest.json`，
  直接持久化 CPU backend 所需的 `[E,2I,H]`、`[E,H,I]` FP32 布局；
- 转换器支持 `--dry-run` 和经过 layer metadata、shape、dtype、source fingerprint
  校验的 `--resume`，默认拒绝覆盖非空输出；
- 新增 `VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH`。未配置时保持 BF16 active-expert
  临时转换；配置后在 `process_weights_after_loading` 按层用 sidecar FP32 tensor
  替换 CPU expert Parameter；
- FP32 backend 直接返回 expert weight view，不执行 `.float()`；BF16 legacy 路径
  继续只转换当前 active expert；
- 标准模型加载仍先加载原始 BF16 CPU experts，再按层替换为 FP32。这是为了避免
  第一阶段修改 vLLM checkpoint loader，当前不优化启动 I/O；
- CPU profile 和 correctness runner 增加 sidecar 路径环境记录；
- CPU profile 默认在同一 engine 内连续执行 3 个完全相同的 128/16 请求；每轮请求
  前分别清零 phase/backend 计数器，逐轮输出完整明细，并在顶层 summary 对比冷态与
  稳态的 TTFT、ITL、吞吐、cast 和 GEMM 时间；
- 更新 README 和 `AGENTS.md`，明确允许显式 sidecar 的完整 CPU expert FP32 常驻，
  但禁止扩展为缓存层、淘汰或隐式 fallback。

CPU-only 验证：

```text
73 passed, 14 warnings in 0.33s
python -m compileall：通过
git diff --check：通过
真实 Qwen3-VL checkpoint --dry-run：48 layers，预计 108.00 GiB
离线 CLI dry-run 未激活 vLLM/NPU plugin
CPU profile --print-plan：默认 requests=3
```

Ruff 未执行：当前环境没有 `ruff` 可执行文件。14 个 warning 均为环境中既有的
`torch.jit.script_method` deprecation warning。

未执行：约 108 GiB 的完整 FP32 转换、真实 sidecar 模型加载、NPU correctness、
CPU profile 对照。以上大文件写入和 NPU 测试等待用户明确执行。

提交前已由用户完成后续真实验证：

- 完整 sidecar 已生成到
  `/workspace/lyt/models/Qwen3-VL-30B-A3B-Instruct-cpu-experts-fp32`，包含
  48 个逐层文件和 manifest；
- 使用 sidecar 成功加载真实模型并在同一 engine 内完成三次固定 128/16 profile；
- 三轮 request wall 为 106.227/106.634/105.317 s，TTFT 为
  58.149/59.089/57.139 s，ITL 为 3.205/3.170/3.212 s；
- Prefill cast 为 159.501/170.016/160.259 ms，Decode cast 为
  14.513/14.048/14.758 ms/token，确认在线完整权重转换已消除；
- 稳态差异小于 2%，W13/W2 GEMM 约占 backend 的 95%，下一瓶颈已稳定转移到
  CPU GEMM/GEMV；
- 结果位于
  `/workspace/lyt/results/cpu-moe-profile/20260805T045523Z-p0-in128-out16-r3`。

未单独执行新的 NPU correctness 对照；上述真实 profile 完成了模型加载和推理，
但不替代后续 optimized backend 的显式数值对照。

## 下一阶段

## `feature/cpu-moe-packed-neon-backend`

### `3071478e` — `perf(moe): add standalone packed CPU kernels`

目标：将独立 benchmark 中验证过的 Kunpeng 920 GEMV/GEMM 内核引入仓库，同时避免
因 CPU-only 修改触发完整的 vLLM Ascend/CANN 算子构建。

主要变化：

- 新增持久化 `[N/4,K,4]` FP32 权重布局、M=1 的 1x16 NEON GEMV、动态 M GEMM
  以及用于外层 expert parallel 的串行入口；
- M>1 路径使用 MC=120、KC=512、NC=192 和动态 M micro-kernel，保留 benchmark
  已验证的分块策略；
- 新增 PyTorch custom op：`cpu_moe_pack_weight` 和 `cpu_moe_packed_gemm`；
- 新增独立构建入口 `tools/build_cpu_moe_extension.py`。它只编译两个 CPU 源文件并
  生成 `vllm_ascend/_cpu_moe_ext*.so`，不依赖 torch-npu/CANN，也不重新编译主
  `vllm_ascend_C`；
- 新增显式 extension loader。未构建、非 AArch64 或 operator 注册失败时均给出
  fail-closed 错误；默认 reference backend 不加载该二进制；
- 当前 `.so` 是本机生成物，不纳入 Git；容器重建后需重新执行独立构建命令。

验证：

```text
独立扩展 build_ext --inplace：通过，约 30 秒
代表性 shape 手工验证：(M,N,K)=(1,1536,2048)、(11,1536,2048)、
  (12,1536,2048)、(13,2048,768)、(121,192,128)
最大绝对误差：M=1 为 3.74e-4，其余测试 shape 为 0
pytest test_packed_extension.py：11 passed，14 个既有 warning
git diff --check：通过
```

未执行 NPU 测试、完整模型加载或性能 profile；本提交只建立 CPU kernel 和独立
二进制边界。

### `46af7196` — `perf(moe): add expert-parallel packed backend`

目标：将 packed GEMV/GEMM 正式接入 Qwen3-VL CPU offload，在单次 C++ operator
调用中完成整个 routed MoE，并使用专家间并行取代 reference backend 的串行专家
循环。

主要变化：

- 新增显式 `packed_neon` backend；默认仍为 `torch_reference`，只有用户选择优化
  backend 时才加载独立 CPU extension；
- `packed_neon` 强制要求已有 FP32 sidecar，不允许从 BF16 权重在线转换或静默回退；
- 每层 sidecar 加载完成后一次性将 W13/W2 从 `[E,N,K]` 打包为
  `[E,N/4,K,4]`，运行时只读取 packed FP32 常驻权重；
- 新增 fused C++ MoE operator：先把 routed slots 按 expert 稳定分桶，再用一个
  OpenMP team 动态调度 active expert；每个 expert task 串行执行自身的
  W13→SwiGLU→W2，避免嵌套 OpenMP，最后按 token 无竞争归并；
- M=1 expert task 直接走专用 GEMV；M>1 根据每个 expert 实际 token 数走动态 M
  GEMM，因此 decode 自然形成 expert parallel，prefill 也按实际路由负载调度；
- 新增 `VLLM_ASCEND_CPU_MOE_THREADS`，范围 0..256，0 使用进程 affinity CPU 数；
  当前 node6 profile 建议显式设置 20；
- fused operator 支持 BF16/FP32 activation、FP32 权重和 FP32 累加，输出恢复输入
  dtype；routing IDs/weights、权重 layout 和 shape 均 fail closed 校验；
- detailed profile 继续复用既有 13 项 schema。W13/activation/W2 按各 expert task
  累积工作量对并行 expert wall time做比例归因，使报告仍可加和到 backend wall；
- `run_cpu_profile.py` 新增 `--cpu-backend`、`--cpu-threads`，报告标题改为通用
  backend breakdown；README 增加独立构建和 optimized profile 命令。

验证：

```text
独立扩展三源文件强制重编译：通过；未编译 vllm_ascend_C/AscendC kernels
pytest CPU MoE + profile common + envs：82 passed，14 个既有 warning
python -m compileall：通过
packed profile --print-plan：backend=packed_neon，threads=20
git diff --check：通过
```

额外 CPU-only 数值验证：

```text
小 shape：FP32/BF16，tokens=1/2/7/19，对 reference oracle 通过
Qwen shape：H=2048，I=768，E=4，top-k=4，tokens=1/16
BF16 max abs diff：0.5 / 0.03125（大幅值输出的一档 BF16 舍入差异）
BF16 mean abs diff：2.44e-4 / 1.43e-6
该缩小 expert 数验证覆盖真实 W13/W2 shape，但不等价于完整 128-expert profile
```

未执行：完整 48 层/128 experts sidecar 打包、真实模型 optimized/reference 输出
对照、真实 NPU 请求和三轮性能 profile。独立扩展 `.so` 为本机 build artifact，不
纳入 Git；容器重建后需按 README 重编译。

## 下一阶段

1. 使用真实 sidecar 启动 `packed_neon`，记录 48 层启动打包时间和内存峰值。
2. 先做短输出 optimized/reference correctness，再运行三次 128/16 CPU profile。
3. 对比 decode GEMV、prefill GEMM、dispatch/reduction 和外层 D2H/H2D 的新占比。
4. 根据 profile 决定下一步优先做 NUMA first-touch、并行任务粒度还是 buffer 复用。

## `feature/cpu-moe-numa-parallel`

### `c83e3d45`（集成阶段）— `perf(moe): add persistent NUMA prefill scheduler`

目标：突破原 `packed_neon` 在 decode 时“一 expert 一线程、最多约 Top-K 个有效核”
的并行上限，在多 NUMA 上并行 experts，并用 NUMA 内线程团队协作单个 GEMV/GEMM。

主要变化：

- 新增默认关闭的 `packed_numa` backend，保留 `packed_neon` 和
  `torch_reference` 回退路径；
- 新增 `VLLM_ASCEND_CPU_MOE_CPUSET`，要求用户显式给出 CPU MoE 可占用的
  Linux CPU list，防止静默抢占 CANN/ACL/IRQ cores；
- Python 拓扑模块校验进程 affinity，从 sysfs 读取 CPU→NUMA 映射，并在总线程数
  小于 cpuset 时按 NUMA 均衡选核；
- expert 按逻辑 ID 对 selected NUMA node 数取模稳定分片，W13/W2 保持相同 owner；
- 新增 NUMA-aware packed weight op。打包前丢弃可安全重建的输出物理页，线程绑核
  后仅写 owner node 的 experts，通过 first-touch 建立本地 packed 权重；
- 新增单一总 OpenMP team 和 NUMA 子团队 barrier。不同 NUMA 并行 experts，
  同一 NUMA 的全部 cores 协作 activation packing、W13、SwiGLU 和 W2；
- 为原 GEMM 增加不创建嵌套 OpenMP region 的 `PackInputThread`、`GemvThread`、
  `PackedGemmThread` 入口；现有 serial/parallel API 行为不变；
- operator 结束前恢复每个线程的原 affinity，绑核或 team size 不符合要求时
  fail closed；
- CPU profile 新增 `--cpu-backend packed_numa` 和 `--cpu-cpuset`，在结果中记录
  resolved CPU IDs、node offsets 和每 node 线程数；
- 新增完整设计与验收文档 `docs/cpu-moe-numa-parallel-plan.md`。

实际完成的无 NPU 验证：

```text
python -m compileall：通过
pytest CPU MoE + benchmark helpers + envs：103 passed, 7 skipped, 14 warnings
C++ 四个源文件 -fsyntax-only：通过
C++ 新增 NUMA 源文件 -Wall -Wextra -Werror -fsyntax-only：通过
packed_numa --print-plan：通过（168 threads，0-143,168-191）
git diff --check：通过
```

7 个 skipped 是新增 NUMA C++ operator 数值测试；当前安装的 `_cpu_moe_ext.so`
仍是上一个提交的二进制，测试按设计等待重编后再执行。14 个 warning 均为环境中
既有的 `torch.jit.script_method` deprecation warning。

未执行：独立 CPU extension 重编、NUMA C++ 数值测试、真实模型加载、NPU
correctness 和三轮性能 profile。`format.sh ci` 也未执行，因为当前环境没有
`pre-commit`，本轮没有安装依赖。遵照项目约束，本轮没有重编仓库或启动 NPU。

已知限制与下一步：

- 第一版 expert owner 使用稳定 modulo，不根据热度或每次路由动态迁移；
- activation/output workspace 很小，依赖运行线程 first-touch，不单独做 NUMA allocator；
- 每次 operator 进入/退出执行线程 affinity 保存与恢复，真实 profile 后再决定是否
  值得引入持久 worker pool；
- 下一步由用户重编小型扩展，先跑 CPU-only NUMA 数值测试，再比较
  `packed_neon/20` 与 `packed_numa/24/48/96/168` 的三轮 P0 profile。

## `feature/cpu-moe-persistent-numa-pool`

### `c83e3d45` — `perf(moe): add persistent NUMA prefill scheduler`

目标：根据 `packed_numa/24` 和 `/168` 实测消除每层大 OpenMP team、
重复 affinity 系统调用和全团队小阶段 barrier，同时保留 NUMA-local
packed 权重。

实测动机（三轮平均）：

```text
packed_neon/20: request=9.72s, ITL=358ms, decode backend=224ms/token
packed_numa/24: request=12.30s, ITL=495ms, decode backend=366ms/token
packed_numa/168: request=27.62s, ITL=1213ms, decode backend=1104ms/token
```

主要变化：

- 新增 EngineCore 进程级单拓扑持久 NUMA executor，48 个 MoE layer 复用
  同一组 `std::thread` worker；
- worker 启动时只绑核一次，空闲时睡眠，每层只通知当前路由计划
  实际使用的 node/thread；
- 一个进程只允许一组 `cpu_ids/node_offsets`，后续 backend 拓扑不一致
  时 fail closed，防止 48 层意外建立多个线程池；
- decode `M=1` 理想每 expert 4 线程；prefill 根据最大实际 expert M
  选择 2/4/8/16 线程，再被本 node active-expert 并发度上限约束；
- 同 node 的 experts 按 wave 并行，小团队只在 W13→SwiGLU→W2
  真实数据依赖点同步，wave 结束只做 node-local barrier；
- gather/BF16→FP32 和 weighted reduction 改为调用线程上的紧凑循环，
  不再为 decode 小数据唤醒全部 worker；
- 新 fused op 名称带 `persistent`，旧 `_cpu_moe_ext.so` 会明确提示需要重编，
  不会静默继续跑旧 OpenMP 路径；
- executor stats 记录 workers/nodes/affinity binds/submissions，CPU profile markdown
  直接展示，用于确认 binds 不随 layer/token 增长；
- 新增 `docs/cpu-moe-persistent-numa-pool-plan.md`，并将旧 OpenMP 方案文档
  标注为历史实验设计。

实际完成的无 NPU 验证：

```text
pytest CPU MoE + benchmark helpers + envs:
  重编前 103 passed, 9 skipped, 14 warnings
  用户重编后 112 passed, 14 warnings
pytest test_numa_extension.py: 9 passed, 14 warnings
python -m compileall: 通过
C++ 五个扩展源文件 -fsyntax-only: 通过
C++ persistent/NUMA 源文件 -Wall -Wextra -Werror -fsyntax-only: 通过
packed_numa/168 --print-plan: 通过
git diff --check: 通过
```

用户完成了独立 CPU extension 重编，助手未主动启动构建。首次新扩展
测试为 `8 passed, 1 failed`；唯一失败是 C++ `std::invalid_argument`
被 PyTorch 正确映射为 Python `ValueError`，而测试错误期待
`RuntimeError`。修正断言后新 NUMA 测试 9 项全部通过，完整集合
112 项全部通过。14 个 warning 均为环境中既有
`torch.jit.script_method` deprecation warning。

未执行：真实 NPU 请求和 24/168 线程性能 profile。
`ruff`/`format.sh ci` 未执行，因为当前环境
没有 `ruff`/`pre-commit`，本轮没有安装依赖。

已知限制与下一步：

- executor 当前为单拓扑、同步单 submission，与单卡 TP/EP/PP=1 MVP 一致；
- team-size 阈值是基于独立 GEMM/GEMV 结果和当前 profile 的首版策略，
  必须用真实 24/168 结果校准；
- gather/reduction 暂时串行，只有大 batch profile 证明它们成为瓶颈时才
  增加阈值并行路径；
- 下一步跑 `packed_numa/24`，正确性和 binds/submissions 符合预期后
  直接跑 `/168`。

### `c83e3d45`（集成阶段）— `perf(moe): add persistent NUMA prefill scheduler`

目标：在进入动态二维调度前补齐 Prefill 的 input-size/thread scaling 曲线，记录
每个 expert 的真实 `M` 分布和当前 persistent owner-NUMA 调度决策。

新增计划和实测依据：

- 新增 `docs/cpu-moe-prefill-scheduling-numa-sharding-plan.md`，依次规划
  Prefill 曲线、动态二维调度和 NUMA intermediate-dimension 权重切片；
- persistent 24/96/168 线程的 128/16 三轮平均分别为：Prefill backend
  5.207/6.213/6.329 秒，Decode backend 209.5/246.1/236.2 毫秒/token；
- 128-token Prefill 平均约 87 个 active experts、每 expert `M` 约 12，不能代表
  长上下文 GEMM，因此二维调度阈值必须等待更大 input 的真实曲线；
- 计划固定测试 128/512/2048/4096 tokens，并保留 packed_neon/20 的
  128/4096 两个端点参考。

主要变化：

- 新增 `run_prefill_curve.py`。父进程按 `packed_numa/24/96/168` 和
  `packed_neon/20` 建立矩阵；同一 backend/thread 子进程只加载一次模型并依次
  执行全部 input sizes，避免每个曲线点重复启动 EngineCore；
- 每个点默认执行一次不计入结果的 warmup 和三次 measured request，使用
  `output_tokens=1` 隔离 Prefill，并令 token budget 覆盖最大 input；
- `run_cpu_profile.py` 抽取可复用的 engine/workload/profile runner，新增
  `--warmup-runs` 和 exact `--output-dir`，原单点命令保持兼容；
- 修复 Prefill-only 请求没有 Decode calls 时 summary/Markdown 对空 bucket 的处理；
- backend metrics 增加 expert-M 直方图与 P25/P50/P75/P95，记录每 node routed
  slots、active experts、最大 M、team size、active workers 和 wave count；
- current C++ persistent operator 可选返回每 node worker makespan/tail；Python
  同时兼容已安装的二返回值旧扩展和重编后的三返回值扩展，并校验 C++/Python
  调度决策一致；
- 报告根据 Qwen FFN shape 和 attributed W13/W2 时间计算有效 GFLOP/s，以及
  “每 active expert 权重至少读取一次”的带宽下界；
- 新增 JSON/CSV/Markdown 聚合曲线和逐点目录，矩阵每完成一个子进程即增量写盘；
- README 增加完整矩阵命令、输出结构和 chunked/non-chunked 对比约束。

实际完成的无 NPU 验证：

```text
pytest CPU MoE + benchmark helpers + envs：107 passed，14 warnings
新增 Prefill curve common tests：2 passed，14 warnings
python -m compileall（benchmark/CPU MoE/tests）：通过
numa_fused_moe.cpp -Wall -Wextra -Werror -fsyntax-only：通过
run_prefill_curve.py --print-plan：4 个 engine processes、14 个 curve points
git diff --check：通过
```

首次 pytest 未设置 `TORCH_DEVICE_BACKEND_AUTOLOAD=0`，torch 自动加载
`torch_npu` 失败；按 CPU-only 测试约束禁用 device backend autoload 后上述测试通过。
首次 C++ `-Werror` 将 PyTorch 头文件作为普通 include，触发第三方 unused-parameter
warning；改为 `-isystem` 后项目源文件严格静态编译通过。

未执行：optional CPU extension 重编、真实 node makespan 采集、任何 NPU 模型加载或
128/512/2048/4096 曲线。旧扩展仍可直接运行曲线并获得 expert-M 和精确的当前调度
计划，但 node makespan/tail 只有用户重编小型扩展后才会出现。

下一步：用户重编 optional CPU extension 后执行完整 Prefill matrix。取得曲线前不
实现动态二维调度阈值；曲线产出后以 M 分布、GFLOP/s、带宽下界和 NUMA tail 决定
tiny/medium/large-M 的任务粒度。

### `c83e3d45`（集成阶段）— `perf(moe): add persistent NUMA prefill scheduler`

目标：用分钟内可完成的 CPU-only replay 判断其能否替代完整 48 层曲线，并在真实
曲线结论基础上消除 Prefill 固定 wave barrier。

完整曲线结论：

```text
input  packed_numa/24  packed_numa/96  packed_numa/168  packed_neon/20
128       96.7 GF/s       90.4 GF/s        91.4 GF/s       147.5 GF/s
512      114.9 GF/s       87.1 GF/s        94.7 GF/s          -
2048     114.9 GF/s       78.0 GF/s        85.1 GF/s          -
4096     116.3 GF/s       77.5 GF/s        84.3 GF/s       221.0 GF/s
```

主要变化：

- 新增 `run_prefill_replay.py` 和纯 Python correlation helper。replay 从完整曲线
  的 expert-M 直方图确定性重建一个代表层，使用真实 Qwen shape 和一层 FP32
  sidecar，直接加载独立 CPU `.so`，不导入 vLLM/torch-npu、不初始化 CANN；
- 输出单层 wall/GEMM/GFLOP/s，并用 Spearman、pairwise ordering、winner
  agreement 和 normalized slowdown MAPE 与完整曲线比较；
- 首轮 14 点 replay 的 128-token 20/24 线程与完整结果相差约 4%/1%，但完整矩阵
  中 24 线程最大误差为 33%，96/168 线程高估约 2.8–3.0 倍；aggregate Spearman
  为 -0.625、winner agreement 为 0%；
  因此明确把 replay 定位为单层 kernel/scheduler regression gate，而不是完整
  NUMA residency 或端到端验收替代品；
- Prefill 调度改为每 NUMA node 一个原子 expert claim counter，active experts
  按 M 降序排列；每个 persistent worker 完成整个 W13/SwiGLU/W2 后立即领取下一
  expert，不再等待固定 wave barrier；
- Prefill 第一版每 expert 一个 worker，避免在尚未可信的单层大线程 scaling 上
  引入 tile 阈值；Decode 继续使用原 cooperative team/wave path，避免 M=1 回退；
- Python scheduler observation 同步支持 `prefill=True`，继续严格校验 C++ node
  metrics；修复大规模计时中 `expert_wall_ns * work_ns` 的 int64 乘法溢出；
- 新增 replay route-budget/correlation tests、Prefill scheduler mirror test，以及
  重编扩展后验证 C++ 动态队列 metric 的数值测试。

已完成的 CPU-only 验证：

```text
单点 replay：packed_numa/24, input=128，97.57 GFLOP/s（完整曲线 96.71）
完整 replay：14 points，约 80 秒完成，生成 JSON/Markdown consistency report
pytest replay + topology + reference：27 passed，14 warnings
pytest benchmarks + CPU MoE（排除等待重编的新 extension test）：111 passed，14 warnings
numa_fused_moe.cpp -Wall -Wextra -Werror -fsyntax-only：通过
python -m compileall + git diff --check：通过
```

14 个 warning 均为环境中既有 `torch.jit.script_method` deprecation warning。

遵照仓库约束，本轮未重编 optional CPU extension、未加载模型、未启动 NPU。C++
动态队列的数值测试和 replay-after 需要用户重编独立 CPU `.so` 后执行。最终性能
验收仍使用完整 128/512/2048/4096 Prefill curve；replay 只用于快速发现算子回退。

提交前整体验证（2026-08-16）：

```text
pytest selected CPU MoE/NUMA/profile/curve/replay suites：68 passed，14 warnings
python -m compileall（benchmark/CPU MoE/tests）：通过
C++ packed/persistent/NUMA/binding 源文件 -fopenmp -Wall -Wextra -Werror
  -fsyntax-only：通过
git diff --check：通过
```

该回归使用用户此前重编并安装的 optional CPU extension，包含 NUMA operator 数值、
持久 executor 复用和动态 Prefill queue metric 测试。14 个 warning 仍为环境中既有的
`torch.jit.script_method` deprecation warning。本次整理没有重编 extension、没有加载
模型，也没有启动 NPU；真实硬件性能数据沿用上文已记录的用户实测结果。

## `feature/cpu-moe-kt-task-scheduler`

### `THIS COMMIT` — `perf(moe): add phased CPU expert task scheduling`

目标：突破 whole-expert queue 中“一个 expert 最多使用一个 worker”的上限，让
Prefill 在 96/168 threads 下能同时利用 expert 间和 projection 内并行；Decode
继续使用已经验证过的 cooperative GEMV 路径。

主要变化：

- packed GEMM 新增 caller-owned `PackedGemmOutputRange`，计算四列对齐的独立
  output-column range，不创建嵌套线程团队，M/MC/KC blocking 仍由 kernel 内部处理；
- Prefill 每个 owner NUMA node 按 W13 input pack、Gate/Up projection、activation、
  W2 input pack、W2 projection 建立原子 fetch-add 任务队列；
- projection 以 96 列为初始任务粒度，W13 每 expert 产生
  `2 × ceil(I/96)` 个计算任务，W2 产生 `ceil(H/96)` 个计算任务；
- node-local barrier 只放在阶段真实依赖边界，不再由一个 worker 执行完整
  W13/SwiGLU/W2，也不恢复 expert wave barrier；
- 所有 node 完成 W2 后，active persistent workers 按 token 唯一分配 weighted
  reduction；每个输出行只有一个 owner，不需要原子累加；
- C++/Python 调度镜像把原 `team size/waves` 指标在 Prefill 下解释为
  projection shards/task rounds，并继续严格校验扩展返回值；
- 新 operator ABI 为 `cpu_moe_packed_forward_numa_phased`，旧 `.so` 会明确要求重编，
  避免性能测试误跑旧 whole-expert implementation；
- Decode 路径、权重格式、NUMA expert owner 和用户配置保持不变。

当前完成的无 NPU 验证：

```text
C++ packed/persistent/NUMA/binding 源文件 -fopenmp -Wall -Wextra -Werror
  -fsyntax-only：通过
pytest CPU MoE + benchmark helpers + envs：115 passed，10 skipped，14 warnings
python -m compileall（benchmark/CPU MoE/tests）：通过
git diff --check：通过
```

未执行：optional CPU extension 重编、新 phased operator 数值测试、replay-after、
真实模型加载、NPU correctness 和完整 Prefill 曲线。新 extension 数值测试已覆盖
FP32/BF16、M=1/7/33、投影分片指标和 persistent executor 复用，但要在用户重编
小型 `.so` 后才能执行。10 个 skipped 均来自等待新 ABI 重编的 NUMA extension
module；14 个 warning 均为环境既有的 `torch.jit.script_method` deprecation warning。
`ruff`、`clang-format` 和 `pre-commit` 当前环境均未安装，因此没有运行
`bash format.sh ci`，本轮没有擅自安装开发依赖。

已知限制与下一步：

- 96 列任务粒度是基于当前 packed kernel `NC=192` 的首版值，尚未由真实曲线校准；
- W13 Gate/Up 尚未融合成单个 microkernel，activation 仍单独遍历中间 buffer；
- 仍是 owner-NUMA 完整 expert 权重，未实现 intermediate-dimension NUMA 切片；
- 重编后先跑 CPU-only 数值测试和单层 replay，再由用户执行完整
  24/96/168-thread Prefill curve，未满足阶段二门槛时不替换稳定分支。

## `feature/cpu-moe-numa-tp`

### `THIS COMMIT` — `perf(moe): add decode-first NUMA tensor parallelism`

目标：参考 KTransformers 的 NUMA-aware TP，把每个 CPU expert 的 intermediate
dimension 切到所有选定 NUMA nodes，优先让 Decode `M=1` 使用全机本地内存带宽；
保留现有 Prefill owner-EP 路径作为独立回退和性能基线。

主要变化：

- 新增实验 backend `packed_numa_tp`，默认关闭，复用现有 CPUSET、线程数、FP32
  sidecar 和 persistent NUMA executor 配置；
- 加载时把 W13/W2 分别打包为 node-major intermediate shards，node-local packing
  workers first-touch 对应物理页，不能整除的尾 shard 明确补零；
- Decode 按 W13 projection、activation、W2 projection 建立每 NUMA 原子任务队列，
  所有 nodes 处理同一 top-k experts 的本地 shard，最后按 hidden columns 并行规约
  partial outputs 和 routing weights；
- packed GEMV 新增 caller-owned output-range entry，避免 persistent worker 内创建
  嵌套 OpenMP team；
- 多 token forward 继续调用当前 `packed_numa` phased owner-EP operator。实验期同时
  保存 TP/owner 两套 packed 权重，换取 Prefill 与 Decode 变化可单独归因；
- profile CLI 接受 `packed_numa_tp`，配置、双布局内存成本、构建/测试命令、验收门槛
  和当前限制记录在 `docs/cpu-moe-numa-tp-implementation.md`；
- 新增配置、调度镜像、TP shard 重组、尾 padding、FP32/BF16 Decode 正确性以及
  Prefill 回退测试。

提交前完成的静态和无 NPU 验证：

```text
Python compileall：通过
pytest CPU MoE + profile/curve/replay helpers：107 passed，5 skipped，14 warnings
packed_gemm.cpp、torch_binding.cpp、numa_tp_fused_moe.cpp
  -fopenmp -Wall -Wextra -Werror -fsyntax-only：通过
run_cpu_profile.py packed_numa_tp --print-plan：通过
git diff --check：通过
```

14 个 warning 均为环境既有 `torch.jit.script_method` deprecation warning；5 个
skipped 均来自当时尚未重编的新 NUMA-TP operator 用例。随后用户在共享环境中完成
optional CPU extension 重编、CPU 数值正确性检查，并在 NPU3 上完成真实模型
128-in/16-out、96-thread、3-repeat profile。端到端输出未损坏，证明权重分片和规约
数学路径可执行。结果：

```text
/workspace/lyt/results/cpu-moe-profile/
  20260817T024348Z-p0-in128-out16-r3/cpu_profile_summary.md
```

稳态 Run 2/3 Decode 为约 `0.77 token/s`、`1.21 s/backend step`；相同 96-thread
`packed_numa` owner-EP 基线约为 `2.62 token/s`、`237 ms/backend step`。NUMA-TP
Decode backend 约慢 5.1 倍，未达到验收门槛。Run 2 中 W13、W2、flat reduction
分别约占 backend 的 66%、14%、12%，有效 GEMM 仅约 `3.75 GFLOP/s`、最低权重带宽
约 `7.51 GB/s`。

已知限制与下一步：

- 第一版只优化单 token Decode，多 token continuous-batching Decode 会走 owner path；
- 7 路 TP 把本模型 `I=768` 切成 `I_local=112`，细粒度 output-range 任务、每阶段
  原子队列以及 node/global barriers 主导 Decode，当前实现不得设为默认 backend；
- flat shared-memory reduction 尚未替换为 tree/reduce-scatter，实测约占 backend 12%；
- 双 packed layout 约使用 2 倍 CPU expert runtime 权重，稳定后再决定保留哪个布局；
- 本分支停留为可回退实验记录。若以后继续，先用单层 replay 验证 2/4 路 grouped TP、
  粗粒度 node-local GEMV 和轻量 reduction；在 replay 超过 owner-EP 前不再运行完整模型。

## `feature/cpu-moe-lightweight-numa-tp`

### `THIS COMMIT` — `perf(moe): reduce decode NUMA-TP scheduling overhead`

目标：在进入 INT8 CPU expert 权重量化前，用一次受控实验确认第一版 NUMA-TP 的
`0.77 token/s` 是否主要由过度调度造成。保留 intermediate-dimension NUMA 权重分片
与 Prefill owner-EP 回退，只重做 M=1 Decode 调度。

主要变化：

- 新增 `VLLM_ASCEND_CPU_MOE_DECODE_THREADS_PER_NUMA`，默认 4、范围 1..64；完整
  persistent pool 和 Prefill 仍由 `VLLM_ASCEND_CPU_MOE_THREADS` 控制；
- Decode 每个 NUMA 只唤醒少量 worker，以四列对齐连续静态范围分割 W13/activation/
  W2，不再使用三组 atomic fetch-add task queues；
- Gate/Up 与 activation 在同一个 worker 上连续执行，node 内仅在 W2 前保留一次数据
  依赖 barrier；所有 node 完成 partial output 后只做一次 global barrier；
- 最终规约暂由一个 worker 完成连续输出写入，避免为实测约 12% 的阶段重新引入多轮
  同步；后续是否并行化由本轮 GEMV 收益决定；
- 新 ABI 名为 `cpu_moe_packed_forward_numa_tp_decode_static`，旧 `.so` 会明确要求重编；
- profile CLI、环境快照和调度指标记录每 NUMA Decode 线程上限；新增配置边界、静态
  worker cap 和调度指标测试；
- `docs/cpu-moe-lightweight-numa-tp.md` 记录设计、重编/测试命令和停止条件：若
  2/4/8 threads/node 中最佳结果不能超过 owner-EP 稳态基线 10%，停止 FP32 NUMA-TP，
  下一阶段转入 INT8 CPU expert 权重与 kernel。

当前 CPU-only 验证：

```text
Python compileall：通过
配置与 NUMA 调度镜像 pytest：通过
numa_tp_fused_moe.cpp -Wall -Wextra -Werror -fsyntax-only：通过
```

遵照仓库约束，本轮未重编 optional CPU extension、未加载完整模型、未启动 NPU。
新 ABI 数值测试和真实 Decode profile 等待用户重编后执行。

用户随后完成扩展重编、CPU 数值测试和两轮真实 NPU3 profile。第一轮使用了与 NPU3
`26-45` 主线程重叠的旧 CPUSET `0-143,168-191`，Run 2/3 为
`1.588/1.664 token/s`、`491/454 ms backend/token`；尽管 CPUSET 无效，该结果仍证明
轻量调度相对第一版 `0.77 token/s` 恢复约 2.1 倍。

第二轮改用排除 NPU3 NUMA block 的 `0-23,48-191`，三轮 Decode 分别为：

```text
token/s               1.838 / 2.321 / 1.828
backend/token (ms)     402   / 296   / 408
minimum weight GB/s    19.0  / 26.3  / 18.6
```

结果目录为 `20260817T034242Z-p0-in128-out16-r3` 和
`20260817T035645Z-p0-in128-out16-r3`。修正 CPUSET 后典型值再提高约 10%，但第二轮
Run 1/2 Prefill 异常慢到约 25/24 秒，Run 2 Decode 不能视为稳定上限；中位数约
`1.84 token/s`，仍低于 owner-EP 约 `2.9 token/s`。

最终代码复核发现静态范围与 microkernel 不匹配：`I_local=112` 被4个 workers 分成
四段28列，而 GEMV 快路径为 `1x16`，导致 W13 约43%权重使用 `1x4` tail。下一分支
只尝试按16列 group 分为 `32+32+32+16`；若仍不能显著提高有效权重带宽，则结束
FP32 NUMA-TP，进入 INT8 CPU expert kernel。

## `feature/cpu-moe-numa-tp-microkernel-aligned`

### `THIS COMMIT` — `perf(moe): align NUMA-TP decode ranges to GEMV kernels`

目标：只验证轻量 NUMA-TP 的28列 worker ranges 是否因破坏 `1x16` GEMV 快路径而
限制聚合带宽，不同时修改线程数、NUMA 权重布局、同步或规约。

主要变化：

- 将 `kGemvOutputBlock=16` 提升为 packed GEMM 公共常量；
- C++ 静态调度按16列 group 做 quotient/remainder 分配，Qwen 的112列严格得到
  `32+32+32+16`，不再是四段28列；
- active worker cap 同样按16列 groups 计算，窄 shape 不产生空 worker；
- Python 调度镜像新增连续 range helper，测试112列 W13、2048列 W2 和单一尾 group；
- operator ABI 更新为 `cpu_moe_packed_forward_numa_tp_decode_aligned`，确保用户重编；
- 专项设计、构建/profile 命令和停止条件记录在
  `docs/cpu-moe-numa-tp-microkernel-aligned.md`。

真实 profile 尚未执行；本分支只允许先重编 optional CPU extension并完成 CPU 数值测试，
随后使用 NPU3 正确 CPUSET `0-23,48-191` 跑一个4 threads/node 对照点。

用户随后完成 CPU 数值测试和真实 profile，结果目录为
`20260817T042017Z-p0-in128-out16-r3`：三轮 Decode 分别为
`1.630/1.897/1.930 token/s`，backend 为 `473/388/377 ms/token`，最低有效权重带宽为
`16.0/19.7/20.4 GB/s`。相对上一版中位数只改善约3%到4%，远低于 owner-EP；
`1x4` tail 不是带宽不足的主因。

Prefill Run 1/2 再次异常慢到约29/25秒，Run 3恢复到约4.5秒。由于本分支完全不修改
Prefill，该波动指向 NUMA 页面放置、node straggler 或外部资源争抢。现有 C++ 虽临时
保存每 worker W13/W2 时间，最终只输出全局最大值，不能再支持可靠根因判断。下一阶段
先实现低扰动 per-worker phase timeline 和 per-NUMA barrier/placement 诊断，不继续
依据推算带宽盲调 kernel。

## `feature/cpu-moe-worker-timeline-profile`

### `THIS COMMIT` — `perf(moe): add per-worker NUMA timeline profiling`

目标：停止依据全局最大值和推算带宽盲调 Decode kernel，以低扰动数据回答哪个 NUMA、
哪个 worker、哪一个 barrier 造成 `packed_numa_tp` 扩展性和带宽异常。

主要变化：

- 新增非敏感开关 `VLLM_ASCEND_CPU_MOE_WORKER_TRACE`，默认0、仅接受0/1，仅在
  `packed_numa_tp` 单 token Decode profile 中启用；
- C++ persistent worker 每层只向独占固定行写12个 phase-boundary 时间戳，覆盖
  W13+SiLU、node barrier、W2、global barrier、owner reduction 和总生命周期；无锁、
  无原子队列、无日志、无 per-microkernel event；
- operator ABI 更新为
  `cpu_moe_packed_forward_numa_tp_decode_worker_trace`，防止旧扩展静默缺失数据；
- Python collector 保留 layer/call/NUMA/local-rank/CPU ID 和 shape 元数据，reset 后不
  泄漏上一轮 request；
- `run_cpu_profile.py --cpu-worker-trace` 在每个 `run-XX` 生成 Perfetto/Chrome trace、
  JSON per-NUMA percentile 以及 Markdown 汇总；汇总包含 node 内/跨 node barrier、
  W13/W2 makespan、逻辑 FP32 weight GB/s 和最慢 layer call；
- `docs/cpu-moe-worker-timeline-profile.md` 记录构建、NPU3 实测命令、结果解释和5%扰动
  对照门槛。

当前无 NPU 验证：

```text
CPU MoE、profile helpers 和 worker trace renderer：129 passed，6 skipped
numa_tp_fused_moe.cpp -Wall -Wextra -Werror -fsyntax-only：通过
Python compileall 与 profile --print-plan：通过
git diff --check：通过
```

遵照仓库约束，本轮没有重编 optional CPU extension、没有启动 NPU。扩展 CPU 数值测试
和真实三轮 profile 等待用户执行。

用户随后完成扩展重编、CPU正确性测试和NPU3三轮真实profile，结果目录为
`20260817T045229Z-p0-in128-out16-r3`。每轮采集720个Decode层调用，三轮合计2160个
样本。28个活跃worker的启动扇出P50为`2.89-3.21 ms`，P95为`14.19-15.91 ms`；
NUMA7在52.4%的调用中最后到达W2 global barrier，NUMA5占23.0%。NUMA7的
CPU171/local-rank3启动延迟P95达到`14.1-15.6 ms`，而NUMA0-4内部通常约`0.02 ms`。

NUMA7一旦启动，critical W13 compute通常只需约`1.2-1.35 ms`，证明它不是慢计算
节点。早到NUMA的global barrier等待P95达到`12-15 ms`。按实际worker compute重建的
同步执行路径P50约`3.0-3.2 ms/layer`，实际为`8.3-8.6 ms/layer`，worker逐个唤醒和
启动错位约占Decode backend wall的一半。当前`PersistentNumaExecutor`虽然持久化了
线程生命周期，但每层仍通过per-worker mutex/condition-variable依次唤醒，成为明确
根因。

带trace三轮Decode为`1.741/1.687/1.820 token/s`，backend为
`416/449/412 ms/token`；相对上一轮无trace中位数约有8%扰动，因此headline吞吐仍以
无trace结果为准。下一分支参考KTransformers WorkerPool的混合等待思路，只让28个
Decode活跃worker在层间短时轮询共享generation，超时后再进入睡眠。

## `feature/cpu-moe-hybrid-spin-executor`

### `THIS COMMIT` — `perf(moe): keep decode NUMA workers hot between layers`

目标：解决timeline已经确认的Decode worker逐个唤醒和跨NUMA启动拖尾，不再在证据指向
调度开销时继续盲调GEMV。参考KTransformers持久worker“先轮询任务状态、长时间空闲再
休眠”的思想，但根据本机约`3.74 ms`的同token层间隔使用保守的`5 ms`默认预算，而非
照搬其约`50 ms`等待窗口。

主要变化：

- `PersistentNumaExecutor`用原子任务指针、generation、parked和stop发布工作；热worker
  完成一层后轮询generation，命中下一层时不进入futex；
- 自旋超时后仍进入condition variable。worker先发布parked并复查generation，提交者仅在
  cold parked路径获取对应park mutex并通知，避免“检查后、真正睡眠前”的丢唤醒；
- 只有上次实际参与`packed_numa_tp` Decode的worker短时自旋，当前典型配置最多28个；
  owner-EP Prefill继续以0预算调用，行为不变；
- 新增非敏感环境变量`VLLM_ASCEND_CPU_MOE_DECODE_SPIN_US`，默认`5000`、合法范围
  `0..50000`微秒，`0`作为旧sleep-after-each-layer行为的A/B基线；
- 新operator ABI为`cpu_moe_packed_forward_numa_tp_decode_hybrid_spin`，防止未重编的旧
  extension静默忽略自旋配置；
- `run_cpu_profile.py`新增`--cpu-decode-spin-us`，并将参数写入print-plan、environment和
  argument快照；
- CPU数值测试同时覆盖`spin_us=0/5000`，配置测试覆盖边界值和非法值；
- 详细设计、资源代价、A/B步骤与10%停止门槛记录在
  `docs/cpu-moe-hybrid-spin-executor.md`。

当前无NPU验证：

```text
CPU MoE与benchmark helper：122 passed，10 skipped，14 warnings
persistent_numa_pool.cpp -Wall -Wextra -Werror -fsyntax-only：通过
numa_tp_fused_moe.cpp -Wall -Wextra -Werror -fsyntax-only：通过
Python compileall与packed_numa_tp --print-plan：通过
git diff --check：通过
```

10个skip中的NUMA-TP新ABI数值测试按设计等待optional CPU extension重编；14个warning均
为环境既有`torch.jit.script_method`弃用提示。本轮遵照仓库约束，没有重编extension、
没有启动NPU。下一步由用户重编后先跑CPU数值正确性，再在NPU3分别以`spin_us=0`和
`5000`做无trace三轮profile；若性能改善后再开一轮worker trace验证启动扇出是否下降。

### `docs(moe): record hybrid spin worker trace results`

用户随后重编extension并完成NPU3实测。无trace结果目录为
`20260817T115610Z-p0-in128-out16-r3`：Decode为
`1.852/1.833/1.836 token/s`，backend为`404.2/402.3/403.7 ms/token`。相对历史
无自旋结果没有达到10%门槛，稳定性能基本不变。

带worker trace结果目录为`20260817T121012Z-p0-in128-out16-r3`：Decode为
`1.868/1.882/1.868 token/s`，backend为`403.7/400.5/403.9 ms/token`。与旧trace
`20260817T045229Z-p0-in128-out16-r3`对比：

- 28个worker的跨NUMA启动扇出P50由`2.89-3.21 ms`降至`1.68-1.74 ms`；
- 启动扇出P95由`14.19-15.91 ms`降至`1.93-1.96 ms`，最大值由`26.7-32.9 ms`
  降至`6.9-9.0 ms`；
- layer makespan P95由`15.84-18.21 ms`降至`8.83-8.92 ms`，原来固定拖尾的NUMA7
  不再占据多数last-W2 arrival；
- 但layer makespan P50只由`8.29-8.61 ms`降至`8.11-8.19 ms`，所以稳定吞吐改善很小。

进一步从原始固定时间戳按每个layer call计算
`max(global_barrier_exit)-max(global_barrier_enter)`，发现global barrier release tail
由旧版本P50约`0.022 ms`、P95约`0.037-0.043 ms`，退化为新版本几乎恒定的
P50约`5.025 ms`、P95约`5.035 ms`。该值与Decode worker的`5000 us`自旋窗口完全对齐。

根因判断：混合自旋已经有效消除condition-variable唤醒长尾，但`TeamBarrier`仍在热等待
循环调用`std::this_thread::yield()`（Linux `sched_yield`）。部分barrier waiter主动退出
CPU调度后，新的runnable自旋worker使其不能在generation更新后立即恢复，形成约5 ms
release拖尾。executor必须等待所有worker离开callback，因此每个MoE层都支付该尾延迟；
Qwen3-VL共48层，理论累积上限约`240 ms/token`。这一数字是软件timeline推算，不是修复
后的性能承诺。

下一分支只修复这个已定位的同步交互：将hot `TeamBarrier`等待改成AArch64用户态
`yield`指令（非Linux `sched_yield`），并复用同一个CPU-relax helper；不调整GEMV、
NUMA切片或自旋预算。修复后必须用相同trace验证release tail回到微秒级，再看无trace
端到端收益。

## 放弃的实验：`fix/cpu-moe-hot-barrier-relax`

### `docs(moe): preserve rejected hot barrier experiment`

实验提交`5caf24fd`曾将Prefill/Decode共用`TeamBarrier`的
`std::this_thread::yield()`替换为AArch64用户态`yield` busy-poll，并以新ABI强制重编。
完整失败分支及其结果提交`66d8ff26`保留用于复盘，没有合入当前hybrid-spin基线。

用户在NPU3完成三轮带trace profile，目录为
`20260817T123923Z-p0-in128-out16-r3`：

```text
Decode token/s        0.550 / 0.550 / 0.550
Decode backend/token  1.760 / 1.761 / 1.770 s
Prefill backend       25.277 / 24.289 / 24.374 s
最低有效权重带宽     约4.17 GB/s
```

相对当前hybrid-spin约`1.87 token/s`、`0.40 s backend/token`和`18.9 GB/s`，Decode
吞吐下降约71%、backend慢约4.4倍。global barrier release tail P50仍为
`5.025-5.026 ms`，证明移除Linux`sched_yield`没有修复该指标；跨NUMA start fanout P50
反而由约`1.7 ms`恶化到约`15 ms`。NUMA4-7的W13/W2 P50增至约`14-15/12-16 ms`，
持续跨NUMA busy-poll破坏了任务启动对齐和memory-bound expert权重带宽。

因此此前“5 ms release tail由`std::this_thread::yield()`直接造成”的判断被实测否定。
当前分支继续使用`2dccf99a`中的原TeamBarrier和任务间5 ms hybrid-spin。若再次研究barrier，
只考虑有界轮询加阻塞、WFE/SEV或futex等低一致性流量方案，并先在单层replay验证，禁止
未经快速门槛直接运行完整模型。

## `feature/cpu-moe-last-arriver-completion`

### `THIS COMMIT` — `perf(moe): publish decode output from the last arriver`

目标：执行两阶段同步优化的第一步。删除 `packed_numa_tp` Decode 的跨NUMA全员
`TeamBarrier`，让最后一个完成有效W2计算的node worker直接规约并发布output-ready；
本轮不修改GEMV、NUMA权重切片、Prefill或更细粒度任务队列。

主要变化：

- 每个NUMA使用node-local W2 completion counter，每个node的最后到达者再发布到全局
  completed-node counter；非最后到达worker不再等待统一barrier release；
- 全局最后到达node的worker完成最终routing-weight规约，并通过新
  `PersistentNumaExecutor::RunUntilOutputReady`发布输出可用；
- `RunContext`改为堆上共享所有权。output-ready返回后，下一次提交覆盖worker context前
  必须先drain上一轮残余callback，从而把释放尾延迟隐藏在两层CPU MoE之间的NPU计算中，
  同时避免tensor、lambda capture和task pointer悬空；异常路径保持同步drain；
- 原同步`Run`和Prefill行为保持不变；新operator ABI为
  `cpu_moe_packed_forward_numa_tp_decode_last_arriver`，避免旧扩展静默使用旧同步；
- worker trace升级为schema v2：删除global-barrier字段，新增W2 end、每node completion
  publish、全局output-ready lag和reduction时间；
- CPU扩展数值测试增加back-to-back Decode context复用，并校验每node恰有一个publisher、
  全局恰有一个reduction owner；
- 设计、并发所有权、构建/profile命令和第二阶段进入条件记录在
  `docs/cpu-moe-last-arriver-completion.md`。

当前无NPU验证：

```text
CPU MoE与benchmark helper：141 passed，10 skipped，14 warnings
persistent_numa_pool.cpp -Wall -Wextra -Werror -fsyntax-only：通过
numa_tp_fused_moe.cpp -Wall -Wextra -Werror -fsyntax-only：通过
Python compileall与git diff --check：通过
```

10个skip包含等待optional CPU extension新ABI重编的NUMA-TP测试；14个warning均为环境既有
`torch.jit.script_method`弃用提示。遵照仓库约束，本轮不重编extension、不启动NPU；
新ABI数值测试和真实NPU3三轮profile等待用户执行。

用户随后重编extension并完成NPU3三轮带trace profile，结果目录为
`20260817T135908Z-p0-in128-out16-r3`。Decode为
`1.834/1.859/1.820 token/s`，backend为`399.8/395.4/408.6 ms/token`；相对
hybrid-spin基线`20260817T121012Z-p0-in128-out16-r3`的中位数约
`1.868 token/s`、`403.7 ms/token`没有形成端到端有效提升。

原global-barrier版本的layer末尾release lag P50/P95约为
`5.025/5.036 ms`。last-arriver将output-ready前的对应尾延迟降至约
`0.382/0.407 ms`，证明最终规约和output发布本身不需要5 ms；但下一层worker start skew
从约`1.706/1.940 ms`恶化到`6.741/6.900 ms`，node barrier最大等待从
`1.791/2.642 ms`恶化到`6.273/7.543 ms`。因此本轮只是把调度债务从上一层退出阶段搬到
下一层启动/W13阶段，没有消除根因。

仓库外CPU-only实验`/workspace/lyt/cpu-moe-sync-bench`进一步确认：独占CPU上的28-worker
barrier和persistent pool尾延迟只有约`0.01 ms`；给每个worker绑定CPU增加一个持续
runnable竞争线程后，barrier尾延迟立即进入`7.5-21 ms`范围，busy polling比
`sched_yield`更差。这证明同CPU runqueue竞争可以复现同一类毫秒级拖尾，但尚不能证明
真实vLLM/CANN运行时中具体由哪个线程竞争。

为避免继续根据wall timestamp猜测，本提交同时把worker trace升级为schema v3：

- 固定行从13列扩展为26列，增加每worker generation发布时间/parked状态、Linux TID、
  W13/barrier/W2边界的
  `CLOCK_THREAD_CPUTIME_ID`和整层前后的`getrusage(RUSAGE_THREAD)`上下文切换计数；
- renderer按`wall - thread CPU`输出W13、node barrier、W2和worker lifetime的off-CPU
  估计，并分别汇总到NUMA和具体Linux TID；
- Perfetto lane改用真实Linux TID，事件参数携带绑定CPU、thread CPU time和off-CPU估计；
- Markdown新增调度延迟表、最慢worker/TID表以及自愿/非自愿context switch分布；
- operator ABI改为
  `cpu_moe_packed_forward_numa_tp_decode_last_arriver_sched_trace`，确保旧extension不会静默
  返回13列trace；正常未开启worker trace时不执行新增clock/getrusage/syscall采样。

这一trace能回答“5 ms发生在哪个阶段、worker是否真正占用CPU、是否伴随自愿或非自愿
切换”，但不能直接给出抢占者身份；若确认大量off-CPU且仍需归因到具体CANN/PyTorch线程，
再使用内核`sched_switch/sched_wakeup`工具。

本轮新增trace的CPU-only验证：worker renderer与CPU MoE/backend benchmark单元测试通过，
Python `compileall`通过，`persistent_numa_pool.cpp`和`numa_tp_fused_moe.cpp`分别通过
`-Wall -Wextra -Werror -fsyntax-only`，`git diff --check`通过。遵照仓库约束没有重编
optional extension、没有启动NPU；新26列ABI的扩展数值测试和真实NPU3 profile等待用户执行。

首次schema-v3真实profile启动于`20260817T152235Z-p0-in128-out16-r1`。EngineCore在
`15:30:54`完成初始化并打印`Run 1/1: resetting metrics`，但到`15:40`仍未生成
`run-01`。宿主机只读诊断显示：EngineCore有263线程、RSS约235 GiB，NPU3 AICore为0%，
234线程睡在`futex_wait_queue_me`，仅3个线程runnable；3秒采样只消耗约3.06个CPU core，
同时主线程等待futex。这与正常上一轮32.5秒请求完全不符，确认是CPU worker同步停滞而非
权重加载或trace统计变慢。

根因是新增dispatch trace错误复用了generation发布前的`parked`快照来决定是否notify：
submitter读到`parked=false`后，worker可能恰好发布`parked=true`并在旧generation谓词上
睡眠；submitter随后发布新generation却因旧快照为false不notify，造成永久丢唤醒。少量
已经进入node barrier的worker因参与者缺失持续等待，形成宿主机观察到的“3个核心活跃、
其余worker睡眠”。

修复后，generation前的parked值只作为trace标签；generation release发布后必须重新
acquire读取`state->parked`，严格恢复原no-lost-wakeup协议：要么submitter看到parked并
notify，要么worker的condition-variable谓词看到新generation而不睡眠。新增2048次
back-to-back persistent submission压力回归测试；修复源码重新通过C++
`-Werror -fsyntax-only`，Python renderer/backend测试通过。压力测试需在用户重编修复后的
optional extension后再次执行。该故障运行必须终止，重编后再做真实profile。

## `feature/cpu-moe-offline-packed-weights`

### `THIS COMMIT` — `perf(moe): load offline-packed CPU expert weights`

目标：消除`packed_numa_tp`每次engine启动时对48层FP32 expert权重执行的两次全量在线
packing。离线一次生成Prefill owner-EP和Decode NUMA-TP布局，运行时直接映射并严格校验，
不修改CPU kernel、调度或数值精度。

主要变化：

- 新增`packed_weights.py`，用与C++相同的四列output block和intermediate NUMA-shard规则
  生成owner W13/W2与NUMA-TP W13/W2；layout version独立编码，后续ABI变化必须显式升级；
- 每层保存一个原子替换的safetensors文件；manifest与layer metadata共同记录源模型
  config/index SHA256、模型维度、FP32 dtype、四个tensor shape、NUMA node count和layout版本；
- 新增`convert_cpu_moe_experts_packed.py`，支持`--dry-run`、逐层分阶段进度、累计时间和
  `--resume`；可从运行时CPU set与threads解析实际NUMA node count，减少人工配错；
- 新增`VLLM_ASCEND_CPU_MOE_PACKED_WEIGHTS_PATH`。仅`packed_numa_tp`接受该变量，并拒绝与
  原FP32 sidecar变量同时设置；默认未设置时完全保留在线packing路径；
- `PackedNumaTpCpuMoEBackend.load_prepacked_weights()`直接加载两套布局，初始化既有persistent
  executor，但不调用`cpu_moe_pack_weight_numa`或`cpu_moe_pack_weights_numa_tp`；
- runtime按源模型fingerprint、kernel layout、模型shape和NUMA node count fail closed；CPU ID
  可变化，但解析出的node count不同必须重新转换；
- 使用和启动说明记录在`docs/cpu-moe-offline-packed-weights.md`以及benchmark README。

真实FP32 sidecar只读dry-run结果：

```text
CPU set: 0-143,168-191
runtime threads: 24
resolved nodes: [0,1,2,3,4,5,7]
threads per node: [4,4,4,3,3,3,3]
layers: 48
estimated packed artifact: 218.25 GiB
```

CPU-only验证：

```text
CPU MoE与相关benchmark helper回归：155 passed，14 warnings
Python pack与当前已编译C++ owner和NUMA-TP pack逐元素一致：通过
Python compileall：通过
git diff --check：通过
```

提交前再次使用当前环境复核以下相关测试：

```text
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q \
  tests/ut/device_allocator/test_cpu_binding.py \
  tests/ut/benchmarks/test_cpu_moe_profile_common.py \
  tests/ut/benchmarks/test_cpu_moe_prefill_curve_driver.py \
  tests/ut/ops/fused_moe/cpu_offload
结果：218 passed，14 warnings
```

14个warning均为环境既有`torch.jit.script_method`弃用提示。遵照仓库约束，本轮没有重编
optional extension、没有写入218.25 GiB正式artifact、没有启动NPU。第一版仍让vLLM正常
读取原始checkpoint后再替换expert参数；它消除post-load packing，但不跳过原BF16 expert
checkpoint I/O。下一步由用户执行正式离线转换，然后比较在线/离线路径的模型load、48层
finalize、profile和总启动时间。

## `feature/cpu-moe-last-arriver-completion` 收尾

### `THIS COMMIT` — `perf(moe): finalize NUMA-TP decode execution workflow`

本提交将此前在同一ABI和运行路径上连续验证的三部分工作整理为可追溯基线：Decode
last-arriver output-ready、schema-v3 worker timeline与丢唤醒修复，以及离线packed权重直接
加载。它们共同构成后续Linux scheduler trace实验的起点；新实验不会继续叠加在未提交工作区。

提交前实际验证：

```text
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q \
  tests/ut/benchmarks/test_cpu_moe_worker_trace.py \
  tests/ut/ops/fused_moe/cpu_offload/test_config_and_placement.py \
  tests/ut/ops/fused_moe/cpu_offload/test_numa_extension.py \
  tests/ut/ops/fused_moe/cpu_offload/test_reference_backend.py \
  tests/ut/ops/fused_moe/cpu_offload/test_packed_weights.py
结果：78 passed，14 warnings
git diff --check：通过
```

第一次未设置`TORCH_DEVICE_BACKEND_AUTOLOAD=0`的CPU-only pytest在加载`torch_npu`时因当前
沙箱不可见NPU运行库而终止，未进入测试收集；禁用设备后端自动加载后上述测试全部通过。
本提交没有重编optional extension、没有启动模型服务或NPU测试。真实NPU结果沿用本节上方
已经记录的用户运行；已知限制是last-arriver没有消除约5--8 ms的worker off-CPU拖尾，
离线packed artifact仍需要约218.25 GiB磁盘空间。

下一步从本提交建立独立scheduler-trace分支，采集真实进程的`sched_switch`、`sched_wakeup`
和worker TID/CPU映射，自动回答拖尾worker被哪个线程或内核执行实体替换，而不修改GEMV、
NUMA切片和同步协议。

## `feature/cpu-moe-scheduler-trace`

### `THIS COMMIT` — `perf(moe): attribute worker stalls with scheduler trace`

目标：在不修改CPU MoE计算、权重布局和同步协议的前提下，把schema-v3 worker timeline中
已经确认的约5--8 ms barrier off-CPU区间归因到Linux实际调度的替代任务，结束根据wall
timestamp猜测竞争来源的循环。

主要变化：

- 新增benchmark-only `scheduler_trace.py`，直接使用tracefs private instance采集
  `sched_switch`、`sched_wakeup`和可用时的`sched_wakeup_new`，不依赖当前镜像缺少的
  `perf`、`trace-cmd`或`bpftrace`；
- 默认根据`--cpu-cpuset`的sysfs NUMA链接选择每node前
  `--cpu-decode-threads-per-numa`个固定Decode worker CPU，只记录实际活跃CPU；支持显式CPU
  override和每CPU buffer配置；
- `run_cpu_profile.py --cpu-scheduler-trace`在每个measured request前启用trace、请求结束后立即
  停止并复制raw trace；该选项自动启用既有26列`--cpu-worker-trace`；
- 后处理使用共同的`CLOCK_MONOTONIC`时间基准，把每个CPU上的run segment与具体
  layer/call/worker barrier区间求交，输出非worker runtime、idle runtime、top replacement
  TID/comm和最慢barrier；对仍存活任务额外快照TGID、进程名、命令行和CPU allowed list；
- 每个`run-XX`新增`scheduler_trace.txt`、`scheduler_trace_summary.json`和
  `scheduler_trace_summary.md`；完整权限、NPU3命令、buffer边界和解释规则记录在
  `docs/cpu-moe-linux-scheduler-trace.md`；
- 新增CPU-only合成trace测试，覆盖CPU list/NUMA active-worker解析、switch/wakeup文本解析、
  worker TID匹配、idle核算和替代任务聚合。

实现边界：tracefs需要宿主机root且必须已经挂载；runner只检查并使用，不自动mount。默认
8 MiB ring按所有online CPU分配；当前192-CPU机器的private instance可能保留约1.5 GiB，
但只有28个活跃CPU写入事件。scheduler trace本身有开销，仅用于归因，吞吐仍以相同配置的
untraced profile为准。本提交不增加运行时环境变量，也不修改optional C++ extension，因此
不需要重新编译CPU算子。

CPU-only验证：

```text
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q tests/ut/benchmarks
结果：33 passed，14 warnings
Python compileall：通过
git diff --check：通过
```

14个warning均为环境既有`torch.jit.script_method`弃用提示。当前沙箱没有挂载可写tracefs，
没有启动模型服务、没有采集真实scheduler trace、没有运行NPU测试。下一步由用户在宿主机
用NPU3执行单次P0 trace，首先比较`wall - thread CPU`与captured replacement runtime覆盖率，
随后再根据top TID/TGID决定CPU隔离、IRQ affinity或调度策略实验。

### `THIS COMMIT` — `test(moe): harden scheduler PID attribution`

目标：修复首次真实trace暴露的容器TID与tracefs宿主机TID不可直接比较问题，避免把worker
自身运行时间误报为replacement/idle runtime，并把大体积raw trace导出耗时从请求wall time
中剥离。

主要变化：

- persistent NUMA executor为每个固定CPU worker设置唯一、稳定且不超过Linux `comm`长度的
  `vmoe_c<cpu>`线程名；不改变线程亲和性、任务分配、barrier或GEMV计算；
- scheduler后处理通过`worker comm + bound CPU`从`sched_switch/sched_wakeup`建立容器TID到
  tracefs宿主机TID的一次性映射；映射未观察到或存在歧义时明确标记为unresolved且拒绝旧的
  容器TID fallback，防止再次生成看似完整但实际错误的idle归因；
- tracefs在内核侧把`sched_wakeup`过滤为28个唯一worker comm，不再导出首次运行中约30万条
  无关wakeup事件；完整`sched_switch`仍保留，以重建worker离核期间的全部replacement链；
- barrier归因从已解析的宿主机TID重建每个off-CPU period，记录`prev_state`并区分
  `runnable_preempted`与`sleeping_or_blocked`，同时保留replacement runtime和wakeup延迟字段；
- `run_cpu_profile.py`在`llm.generate`返回时立即冻结request wall clock；trace disable、raw文本
  导出与capture window分别写入metadata和Markdown，不再把此前约30秒的149 MiB导出时间计入
  推理wall；
- 更新Linux scheduler trace文档和合成测试。回归样例明确使用不同的container TID和host
  TID，并增加unresolved映射不得产生伪归因的失败保护。

CPU-only验证：

```text
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q \
  tests/ut/benchmarks/test_cpu_moe_scheduler_trace.py \
  tests/ut/benchmarks/test_cpu_moe_worker_trace.py
结果：通过
旧149 MiB raw trace离线重放：0/28 mappings resolved，replacement runtime强制为0，符合预期
```

未执行：optional CPU extension重编、扩展数值测试、真实trace复测和任何NPU模型加载。C++
线程名变更要求用户先运行`python tools/build_cpu_moe_extension.py build_ext --inplace`。
已知限制：tracefs只记录active worker CPU，因此由其他CPU发出的wakeup可能不可见；当前
`TeamBarrier`使用`std::this_thread::yield()`，其关键拖尾应首先由`prev_state=R/R+`和
`sched_switch`直接判定，worker wakeup计数为0不再被单独视为采集失败。

用户重编extension后在NPU3完成真实单request复测：

```text
result: /workspace/lyt/results/cpu-moe-profile/
        20260818T080428Z-p0-in128-out16-r1
request wall / TTFT: 18.119 s / 8.554 s
Decode: 1.568 token/s, backend 504.367 ms/token, GEMM 484.163 ms/token
worker barrier off-CPU: mean 1.569 ms, P95 6.444 ms, max 10.446 ms
PID mapping: 0/28 resolved
trace capture / raw export: 18.120 s / 37.625 s
```

唯一worker名称没有出现在raw trace；运行时后续把线程`comm`覆盖为通用的
`VLLM::Worker`/`VLLM::Worker_TP`，因此`comm + CPU`方案无法可靠区分CPU MoE worker与
进程内其他线程。fail-closed逻辑正确阻止了旧实现把容器TID当宿主机TID后生成伪造的
replacement/idle归因，但“具体是谁抢占”仍不可用。raw trace中虽有大量其他runnable实体，
在host TID未解析前不能归属到特定barrier。

本阶段到此保留为诊断工具，不再继续投入PID namespace映射。已有worker内部
`wall - CLOCK_THREAD_CPUTIME_ID`和`ru_nivcsw`足以判断是否发生调度抢占；下一步转到独立
CPU微基准验证低优先级`SCHED_RR`或真正独占cpuset能否保护固定Decode worker，随后在新分支
做默认关闭的生产A/B开关。

## `fix/cpu-moe-preserve-numa-affinity`

### `1cbe8181` — `fix(moe): preserve NUMA workers during Ascend CPU binding`

目标：修复完整vLLM启动末期的Ascend CPU binding通过`taskset -acp`覆盖全部persistent
CPU MoE worker亲和性，并通过整进程`migratepages`潜在破坏NUMA expert权重placement的问题。
本分支从`0eba9f77`建立，不包含后续`SCHED_RR`实验。

根因证据：

- `20260818T080428Z-p0-in128-out16-r1`的profile summary实际记录
  `Worker CPU affinity size=20`、`Worker CPUs allowed=26-45`，而测试配置要求CPU MoE使用
  `0-23,48-191`；
- 运行时只读检查确认96个`vmoe_c*`线程的`Cpus_allowed_list`全部变成`26-45`；
- Ascend在warmup之后调用`bind_cpus()`，原实现对EngineCore PID执行`taskset -acp`，其中
  `-a`会覆盖进程内所有已存在线程；
- 旧worker timeline中的CPU/NUMA是配置拓扑标签，不是实时`sched_getcpu()`结果；Linux
  scheduler trace在目标CPU上0/28 worker可解析，与worker实际不在那些CPU上吻合。

本结论修正上一节“`vmoe_c*`名称被运行时覆盖”的推断：最新运行中`/proc`仍能看到这些
名称；它们没有出现在旧raw trace的真正原因，是trace只采集了计划CPU，而worker已被迁移到
`26-45`。因此此前具体抢占者归因失败首先是CPU采集范围错误，不是线程名生命周期问题。

该问题可以解释此前20/24线程优于96/168线程、跨NUMA带宽不扩展、大量非自愿切换和约
5--10 ms barrier拖尾。此前完整vLLM跨NUMA性能结论需要在修复后重新测量；独立kernel
benchmark和不触发Ascend自动绑核的replay不因此失效。

主要变化：

- CPU MoE开启时，Ascend CPU binding枚举EngineCore进程线程，只把非`vmoe_c*`线程放到
  NPU main CPU池；ACL/release专用绑核与NPU IRQ绑核保持不变；
- 单线程绑定使用`os.sched_setaffinity()`，避免为上百个线程各启动一次`taskset`子进程；
- 跳过整进程`migratepages`，保护离线packed/NUMA first-touch形成的CPU expert权重placement；
- 绑定完成后读取每个`vmoe_c<cpu>`的实际affinity，必须精确等于名称编码的单个CPU，否则
  engine初始化立即失败；
- profile不再把EngineCore主线程affinity误标成worker affinity，新增实际CPU MoE worker
  数量、CPU union和mismatch计数。

CPU-only验证：

```text
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q \
  tests/ut/device_allocator/test_cpu_binding.py \
  tests/ut/ops/fused_moe/cpu_offload \
  tests/ut/benchmarks
结果：245 passed，14 warnings
Python py_compile：通过
git diff --check：通过
```

首次未关闭Torch设备后端自动加载的pytest在当前shell中加载`torch_npu`失败，未进入测试；
显式source CANN环境并设置`TORCH_DEVICE_BACKEND_AUTOLOAD=0`后测试通过。14个warning均为既有
`torch.jit.script_method`弃用提示。当前环境没有安装ruff，因此未执行ruff；没有重编optional
CPU extension，也没有启动模型服务或NPU测试。

下一步：用户用`SCHED_OTHER`先重跑24/96线程baseline。新的profile必须显示CPU MoE worker
affinity mismatch为0，worker CPU union与配置拓扑一致；确认后再重新评估多NUMA scaling、
内存带宽和此前约5 ms调度拖尾。

补充测试工具变化：`run_prefill_curve.py`新增`--numa-backend packed_numa_tp`，允许离线
packed sidecar在同一个engine中依次执行128/2048/4096 token曲线，每个输入独立预热并重复
测量，避免为仅改变输入长度额外加载三次模型。worker参数构造同时补齐新profile trace字段，
并确保`packed_numa_tp`继承显式CPUSET。新增driver单元测试覆盖单engine矩阵和worker参数。

## `fix/cpu-moe-numa-local-packed-load`

### `cc13a29a` — `fix(moe): restore NUMA locality for packed weights`

目标：修复离线packed sidecar只保存逻辑node维度、运行时却把safetensors文件映射直接用于
计算，导致物理页由page cache和首次缺页线程决定的问题。此前独立7-NUMA Decode shape测试
显示正确local placement约`133.06 GB/s`，集中在一个NUMA时约`34.24 GB/s`；完整vLLM在
`20260818T100923Z-p0-in128-out16-r1`约为`38.03 GB/s`，与集中放置对照高度一致。

主要变化：

- 新增`cpu_moe_rehome_prepacked_weights_numa`扩展op，把四个只读file-backed packed tensor
  复制到新的匿名CPU tensor；目标页在复制前执行`MADV_DONTNEED`，确保后续写入承担
  first-touch；
- 复制完全复用persistent NUMA executor和同一份`CpuMoENumaTopology`。owner-EP布局按
  `expert_id % node_count`由Prefill owner节点写入；NUMA-TP布局按首维node shard由对应
  Decode节点写入；
- 每个节点内的固定worker均分连续数据，复制完成前调用同步返回；不重新转置、不重新pack、
  不修改数值格式；
- 离线加载不再把safetensors映射直接装入layer，而是把它仅作为源，layer最终持有匿名
  NUMA-local owner权重，backend持有匿名NUMA-local TP权重；
- 启动日志逐层记录重落页GiB、耗时和有效GiB/s，避免大模型启动复制表现为无进度卡住；
- 文档明确磁盘artifact不能持久化物理NUMA页归属，以及启动顺序复制和临时内存峰值的代价。

CPU-only验证：

```text
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q \
  tests/ut/ops/fused_moe/cpu_offload \
  tests/ut/benchmarks/test_cpu_moe_profile_common.py \
  tests/ut/benchmarks/test_cpu_moe_prefill_curve_driver.py \
  tests/ut/device_allocator/test_cpu_binding.py
结果：209 passed，12 skipped，14 warnings

torch_binding.cpp：g++ -std=c++17 -fopenmp -Wall -Wextra -Werror \
  -fsyntax-only通过
Python compileall：通过
git diff --check：通过
```

12个skip包含等待新op重编后的扩展数值测试；14个warning均为环境既有TorchScript弃用提示。
遵照仓库约束，没有重编optional CPU extension，没有启动模型或NPU测试。已知代价是加载时
同时持有file-backed源和匿名目标，峰值RSS/page cache可能接近最终packed权重的两倍；每个
大分片边界处最多有极少数allocator非整页边界不能由`MADV_DONTNEED`重新first-touch，对
Qwen3-VL实际数GB级分片可忽略。下一步由用户重编扩展后先跑扩展正确性测试，再用相同
CPUSET重跑Decode profile，核对worker affinity mismatch为0、逐层重落页日志和Decode GEMV
聚合带宽是否脱离此前约`38 GB/s`的集中放置水平。

### `THIS COMMIT` — `docs(moe): record packed NUMA locality results`

用户重编轻量CPU扩展后，在NPU3、96个persistent worker、7个NUMA node、每node 4个
Decode worker的相同配置下完成三轮真实profile：

```text
/workspace/lyt/results/cpu-moe-profile/
20260818T125414Z-p0-in128-out16-r3
```

与修复前`20260818T100923Z-p0-in128-out16-r1`对比：

| 指标 | 修复前 | 修复后稳定值 | 变化 |
| --- | ---: | ---: | ---: |
| Decode tokens/s | 3.053 | 4.16 | +36% |
| ITL | 327.5 ms | 240.5 ms | -27% |
| Decode backend/token | 210.1 ms | 126.5 ms | -40% |
| Decode GEMM/token | 190.6 ms | 107.2 ms | -44% |
| Decode最低权重带宽 | 38.0 GB/s | 67.6 GB/s | +78% |

三轮Decode为`4.126/4.149/4.168 token/s`，从第一轮即稳定；96个CPU MoE worker的
affinity mismatch为0。该结果强烈支持“旧file-backed packed权重物理页集中或远端”是
主要瓶颈之一，但不能直接证明每个tensor page的实际node。当前带宽仍只有独立正确local
placement微基准`133.06 GB/s`的约一半。

Prefill backend为`2.728/1.538/1.226 s`，其中W2 GEMM从`1.912 s`依次降到
`0.629/0.274 s`。这种跨request热化可能来自残余页面迁移、内存冷态或计时归因，不能只用
性能结果区分。最终RSS/HWM约`248/252 GB`，高于修复前约`171 GB`，符合匿名运行时权重
全部物化的预期；启动到首轮结束约6分钟，没有观察到相对旧运行的明显启动回退。

下一步不再盲跑同一profile。新增进程内物理页审计：用Linux`move_pages`查询而不迁移，分别
抽样owner-EP与NUMA-TP权重，输出expected-node到actual-node矩阵和local ratio；在加载后及
warmup后各采集一次，以判断剩余`67.6 -> 133 GB/s`差距是否仍由物理placement造成。

## `feature/cpu-moe-numa-page-audit`

### `THIS COMMIT` — `test(moe): audit packed weight NUMA pages`

目标：把“NUMA placement是否正确”从性能推断变成直接、可重复的进程内物理页抽样实验，并
且不把查询开销混入正式request计时。

主要变化：

- optional CPU扩展新增`cpu_moe_sample_tensor_numa_nodes`。它接收连续tensor、等分region边界
  和每region样本数，选择region内部的完整物理页并通过`move_pages(pid=0,nodes=NULL)`批量
  查询；不申请目标node、不迁移页面；
- owner-EP按完整expert划分region并使用`expert_id % node_count`映射到真实Linux node ID；
  W13/W2每expert抽2页；
- NUMA-TP按首维node shard划分region，W13/W2每shard抽64页；当前模型每stage合计约
  67584个页样本；
- EngineCore侧汇总每层和全模型的sample/local/remote/error、local ratio、最差layer以及
  expected→actual矩阵；仅记录不完全local的region详情，避免正确结果产生过大的JSON；
- profile新增`--cpu-numa-page-audit`，只允许`packed_numa_tp`。分别在`after_load`、可选
  `after_warmup`和`after_requests`采集，且每次完成立即持久化JSON和Markdown；
- audit位于request timer之外，不修改page policy或CPU worker调度。已有packed sidecar格式
  不变，无需重新离线转换，只需重编轻量CPU扩展；
- 完整命令、输出字段和判读方式记录在`docs/cpu-moe-numa-page-audit.md`。

CPU-only验证：

```text
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q \
  tests/ut/ops/fused_moe/cpu_offload \
  tests/ut/benchmarks/test_cpu_moe_profile_common.py \
  tests/ut/benchmarks/test_cpu_moe_prefill_curve_driver.py \
  tests/ut/device_allocator/test_cpu_binding.py
结果：212 passed，14 skipped，14 warnings

torch_binding.cpp：g++ -std=c++17 -fopenmp -Wall -Wextra -Werror \
  -fsyntax-only通过
Python compileall、profile --print-plan、git diff --check：通过
本机直接syscall查询匿名页：返回成功，物理node status=7
```

14个skip包含等待重编后的新页审计op测试；14个warning均为既有TorchScript弃用提示。遵照
仓库约束没有重编optional extension、没有启动模型或NPU测试。已知限制：这是均匀抽样而非
扫描全部页面；容器若禁止`move_pages`会明确以errno失败，不能静默输出伪造的local ratio。
下一步由用户重编扩展并执行文档中的单engine三阶段审计命令。

用户随后在NPU 4、CPUSET `0-95,120-191`、96个persistent worker、每node 4个Decode worker
下完成`20260818T133047Z-p0-in128-out32-r3`。页查询错误为0且96个worker affinity mismatch
为0，但after-load四套布局本地率仅为`57.454%/53.011%/53.158%/52.520%`；请求结束后仍为
`57.845%/52.759%/54.362%/53.664%`。expected→actual矩阵显示node 2/6/7大量回退到其他
node，证明旧first-touch只是本地优先而非严格放置。

稳定Run 2/3的Prefill backend约`1.08--1.09 s`、Decode backend约`124 ms/token`、Decode
GEMM约`105 ms/token`、最低权重带宽约`69 GB/s`。CPU backend没有相对前一轮明显回退，但
当前数据仍混入约一半远端页，不能作为正确local placement上限。

## `fix/cpu-moe-strict-numa-placement`

### `f6aa9f3a` — `fix(moe): enforce strict NUMA weight placement`

目标：把离线packed运行时权重的NUMA归属从可回退first-touch升级为持久、可验证的加载不变量；
错误布局必须阻止engine启动，不能继续产生不可解释的带宽数据。

主要变化：

- 四套runtime权重改用独立page-aligned匿名mmap storage，不再依赖PyTorch allocator复用页；
- owner布局按`expert_id % node_count`、TP布局按首维shard，对每个完整region设置绝对Linux
  node的`MPOL_BIND | MPOL_F_STATIC_NODES`；
- persistent worker复制后再次执行`MPOL_MF_MOVE | MPOL_MF_STRICT`，把可能的本地分配回退
  收敛为显式迁移或带tensor/region/node/errno的加载失败；
- 扩展分批查询每一个4 KiB物理页，任何remote或error均拒绝返回权重；新ABI名为
  `cpu_moe_strict_rehome_prepacked_weights_numa`，旧`.so`会明确要求重编；
- 每层sidecar在映射前和复制后调用`posix_fadvise(POSIX_FADV_DONTNEED)`，减少219 GiB
  file page cache与约218 GiB匿名runtime权重争抢本地node；
- 已有CPU MoE模式继续保留worker affinity并跳过Ascend整进程`migratepages`；没有新增配置
  开关，离线`packed_numa_tp`默认即为严格模式；
- packed artifact格式不变，不需要重新转换；设计、构建、NPU 4验证和失败判读记录在
  `docs/cpu-moe-strict-numa-placement.md`。

CPU-only验证：

```text
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest：213 passed，16 skipped，14 warnings
torch_binding.cpp -Wall -Wextra -Werror（屏蔽Torch header既有unused-parameter）：通过
Python compileall：通过
```

遵照仓库约束，本轮未重编optional CPU extension、未加载完整模型、未启动NPU测试。新增C++
数值与真实物理页测试包含在16个skip中，将在用户重编后执行；真实验收要求四套layout在
after-load、warmup和requests三个阶段均接近100%本地。14个warning均为环境既有
TorchScript弃用提示。已知代价是启动阶段对约五千七百万页做全量查询，并可能为纠正远端页
执行迁移；request热路径没有新增检查或系统调用。

下一步：用户重编轻量扩展，先跑strict rehome CPU测试，再用NPU 4相同命令执行三阶段页审计
和三轮性能profile。若严格`mbind`明确报告某node容量不足，再评估INT8；不得回退到静默远端
布局。

### `666bc2fb` — `fix(moe): use a complete NUMA policy mask`

用户重编后首次在NPU 4启动严格加载，模型源权重读取完成后、第一层第一个
owner W13 region设置策略时失败：

```text
mbind failed for owner_w13 region=0 node=0 bytes=12582912 flags=0
errno=22 (Invalid argument)
```

这不是node容量不足，也没有进入大规模拷贝或全页验证。对同一个匿名页直接执行
`mbind` syscall的最小实验表明，该八NUMA鲲鹏内核对`maxnode=1`返回`EINVAL`，
而相同mode和nodemask在`maxnode=8/64/1024`时均成功。原实现错把`maxnode`理解为
“目标node + 1”；它实际是内核可从nodemask读取的位数，部分内核要求覆盖完整
机器拓扑。

修复后所有region使用扩展ABI既有的1024-bit node-ID宽度，nodemask仍只置位单个
目标node，因此不会放宽`MPOL_BIND`允许的物理node集合。本次修复不修改packed
artifact或Python ABI，无需重新转换权重，但需再次重编轻量CPU扩展。应先只运行
`strict_rehome`的CPU回归测试；其通过后才重跑完整NPU模型，避免再次浪费加载时间。

用户明确授权后已重编轻量CPU扩展。单独`strict_rehome`CPU回归为
`2 passed, 25 deselected`；它覆盖node 0的策略绑定、数值保持、storage替换和真实
物理页归属。完整CPU-only验证：

```text
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest：229 passed，14 warnings
torch_binding.cpp -std=c++17 -fopenmp -Wall -Wextra -Werror
  -Wno-unused-parameter -fsyntax-only：通过
Python compileall、git diff --check：通过
```

14个warning均为环境既有TorchScript弃用提示。本轮没有加载完整模型或启动NPU测试。

### `THIS COMMIT` — `docs(moe): summarize NUMA decode optimization results`

整理`docs/cpu-moe-decode-numa-optimization-results.md`，把2026-08-18的Decode NUMA优化分成四类
技术状态：Ascend覆盖worker affinity、保留96个persistent worker单CPU亲和性、
file-backed权重first-touch重落页，以及经过`maxnode` Bug修复的严格`mbind`布局。

文档引用`031248/100923/125414/133047/152117`五组原始profile，记录了每阶段
Decode tokens/s、ITL、CPU MoE、backend、GEMM和推导带宽；同时保留了页审计
仅53%--58%本地到四套权重三阶段100%本地的直接证据。严格同配置A/B中，
Decode GEMM从104.96降到66.19 ms/token，带宽从69.05提高到109.51 GB/s。

最终Run 3按端到端ITL、CPU MoE外层、backend、W13/W2 GEMM、reduction、D2H/H2D和
MoE之外路径重新分解。文档明确85.40 ms是包含66.19 ms GEMM的整个backend，
当前端到端非CPU MoE部分约111 ms/token；稳定约17 ms/token的weighted reduction已成为
下一个独立瓶颈。本提交仅新增结果文档，不修改运行时代码。

## `exp/cpu-moe-compile-probe`

### `THIS COMMIT` — `perf(moe): probe piecewise compile around CPU offload`

目标：关闭所有CPU MoE profiling后，用最小实验判断vLLM-Ascend PIECEWISE compile/ACLGraph
能否降低当前单请求Decode约111 ms/token的非CPU-MoE时间，而不让编译器进入CPU kernel或
捕获跨设备传输。

主要变化：

- 新增默认关闭的`VLLM_ASCEND_CPU_MOE_COMPILE_EXPERIMENT`；仅允许`packed_numa_tp`，并强制
  phase、detailed、worker trace和逐层timing observer全部关闭；
- 将完整`D2H -> owner-EP/NUMA-TP CPU MoE -> H2D`注册成
  `vllm_ascend::cpu_moe_offload_numa_tp`opaque自定义算子。一个边界在图外根据真实M选择
  Prefill owner路径或Decode NUMA-TP路径，避免Dynamo对动态M的Python分支建图；
- 自定义边界提供FakeTensor shape/dtype/device契约，返回与NPU hidden state相同的tensor；
  它不改变C++扩展ABI，因此无需重编轻量CPU扩展；
- profile runner新增`--execution-mode eager|compile`和`--profile-mode detailed|off`。compile
  模式使用`PIECEWISE`、仅捕获size 1，并把CPU边界列入`splitting_ops`；
- Prefill curve driver同步支持execution/profile mode，可在单次模型加载中依次运行
  128/2048/4096 Prefill并为每个输入继续生成32 token；observer-free曲线同时汇总TTFT、
  mean ITL、Decode throughput及稳定性；
- observer-free报告只输出request wall、TTFT、ITL和Decode throughput的逐轮及聚合值，允许
  相同配置做eager/compile A/B；
- 完整环境、命令、结果字段、回退判读和限制记录在
  `docs/cpu-moe-compile-experiment.md`。

CPU-only验证：

```text
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest：48 passed，14 warnings
FakeTensor直接调用边界：输出shape/device/dtype契约通过
profile及单engine三输入curve compile/off --print-plan：通过
Python py_compile、git diff --check：通过
```

14个warning均为环境既有TorchScript弃用提示。当前环境没有ruff，因此未执行ruff；遵照仓库
约束没有启动模型、初始化NPU或执行ACLGraph测试。已知风险是当前Ascend PIECEWISE是否接受
包含CPU参数和跨设备实现的split op只能由真实NPU集成测试确认；如果平台拒绝该边界，实验
必须保留根因，不能静默把compile结果当作eager。

下一步：用户在同一空闲NPU、同一CPUSET和同一packed sidecar上分别运行observer-free eager
与compile命令。优先比较Run 2/3的ITL和tokens/s；首次compile/capture时间只计入启动或预热，
不与稳定Decode混淆。

首次启动三输入Compile curve时，父进程正确选择`packed_numa_tp`，但worker子进程命令漏传
`--numa-backend`，使子进程使用默认`packed_numa`并在模型加载前被compile配置校验拒绝。
修复后matrix driver显式透传NUMA backend；回归测试直接检查生成的worker命令包含
`--numa-backend packed_numa_tp`。该失败没有启动engine、加载权重或占用NPU。

第二次启动进入`NPUModelRunner`初始化后，被PIECEWISE dispatcher拒绝：显式
`splitting_ops`只有CPU边界和Ascend追加的MLA/DSA op，覆盖了vLLM默认attention切分点。
错误虽然同时打印`compilation_mode=3`，但3已经是`VLLM_COMPILE`；实际失败条件是
`is_attention_compiled_piecewise()`为false。修复改为从当前vLLM `CompilationConfig`取得全部
默认attention op，保留两个unified KV-cache update切分点，最后追加CPU MoE边界；不再用
CPU边界覆盖框架默认列表。FakeTensor/配置测试同时断言attention、KV update和CPU三类切分点
均存在。

第三次启动完成权重加载并进入`profile_cudagraph_memory`，随后在ACLGraph captured stream上
执行D2H同步拷贝，CANN以`aclrtMemcpy=107030`和`Not allow to synchronize captured-stream`
拒绝。根因不是设备选择或权重加载，而是vLLM的`vllm::moe_forward`本身已经是opaque custom
op；新增的`vllm_ascend::cpu_moe_offload_numa_tp`嵌套在其真实实现内，Dynamo外层FX图无法看到
它，因而此前的splitting op没有形成实际graph break。

修复把`vllm::moe_forward`和`vllm::moe_forward_shared`加入PIECEWISE切分点，使整个MoE runner
保持eager，杜绝D2H/CPU/H2D路径进入ACLGraph；内层CPU op继续保留为运行时边界及后续细粒度
拆分基础。代价是当前实验不会捕获MoE内部router/finalize NPU操作，只捕获MoE层之间的NPU
子图。回归测试显式断言默认attention、KV-cache、两个外层MoE runner和内层CPU边界全部存在。

外层切分修复后的真实NPU 6运行已经完成所有ACLGraph capture，但首次请求在CPU边界D2H处报告
`507011`。CANN debug plog证明D2H只是同步时暴露此前的异步错误：真正首错是下游
`AddRmsNormBias` AIVEC kernel发生`The DDR address ... is out of range`，随后model stream进入abort。
根因是内层CPU边界用`output_cpu.to(NPU)`为每层、每次调用新分配输出；而Ascend
`ACLGraphWrapper`不复制piecewise子图输入，只记录capture时地址并假定replay地址不变。capture
期间的CPU输出释放后，下游graph仍重放旧地址，形成use-after-free式设备地址故障。

下一步在同一实验分支让CPU MoE覆盖写回外层`vllm::moe_forward`已经声明为mutable的
`hidden_states`静态NPU buffer，并返回同一个tensor。不能用额外`synchronize()`掩盖该问题；
必须从数据流上保证eager边界前后地址稳定。

地址稳定修复不直接覆盖输入tensor：虽然外层runner把`hidden_states`声明为mutable，但其
custom-op返回值仍按独立输出建模，直接返回输入会制造未声明的input/output alias。改为每个
MoE backend按`device/dtype/shape/stride`缓存强引用的独立NPU输出buffer，CPU结果通过跨设备
`copy_`写入该buffer；capture和后续replay均返回同一对象。内层CPU op改为显式mutate传入的
output且不返回tensor，使dispatcher schema与真实副作用一致。该设计保留单请求实验约束；
未来若支持同shape并发请求，需要按执行slot而非只按shape分配静态buffer。

CPU-only验证：CPU MoE配置、benchmark driver和编译边界组合回归`53 passed`；包含真实FX
`should_split`、mutable void schema、FakeTensor wrapper返回同一output对象以及同shape地址复用
的定向文件为`44 passed`；`py_compile`和`git diff --check`通过。没有启动模型或NPU，下一步
必须用相同NPU 6 compile命令确认capture后首次request不再出现`AddRmsNormBias`失效地址。

NPU 6真实验证成功。日志确认`PIECEWISE=1`、完成ACLGraph capture并进入`Replaying aclgraph`；
128/2048/4096输入的Decode中位数分别为`5.764/5.928/5.968 tok/s`，ITL为
`173.487/168.695/167.570 ms`，ITL CoV均不超过1.28%，九个请求均未损坏。相对严格NUMA后
开启详细observer的最佳`4.320 tok/s/231.470 ms`，吞吐约提高33%、ITL约降低25%；由于observer
配置不同，该百分比只作为方向性结果，下一步需要compile模式的图外CPU-only detailed profile
分离CPU MoE与剩余时间。Compile本身耗时20.66秒，engine初始化阶段共45.59秒。

## `exp/cpu-moe-compile-profile`

### `THIS COMMIT` — `feat(moe): profile graph-external CPU offload in compile mode`

目标：在不关闭PIECEWISE compile/ACLGraph的情况下，精确分解图外CPU MoE时间，替代根据旧
eager profile推算compile模式CPU MoE和non-MoE成本。

主要变化：

- compile配置现在允许phase metrics与detailed backend metrics成对开启；逐调用timing日志和
  worker trace仍被拒绝，避免图内或调度级observer干扰；
- `AscendCpuOffloadFusedMoEMethod`在compile+detailed时于外层MoE graph break内测量D2H、
  CPU backend和H2D，并继续采集W13/W2 GEMM、activation、weighted reduction及scheduler
  distribution等backend明细；
- profile路径继续把CPU结果`copy_`到按layer/shape缓存的固定地址NPU buffer，避免重新引入
  ACLGraph replay悬空地址问题；compile+off的无观测opaque边界保持不变；
- profile和Prefill curve driver允许`compile+detailed`，但拒绝同时启用worker、tracefs
  scheduler或NUMA page audit；request及Markdown报告新增execution mode和
  `graph_external_cpu_moe`范围标记；
- 新增`docs/cpu-moe-compile-profile.md`，记录设计边界、单engine命令、字段解释和限制。

CPU-only验证：

```text
CPU MoE与benchmark pytest：195 passed，14 warnings
compile+detailed profile --print-plan：通过
Python py_compile、git diff --check：通过
```

14个warning均为环境既有TorchScript弃用提示。本提交没有启动模型、初始化NPU或运行真实
ACLGraph；当前环境未安装ruff，因此未执行ruff。下一步由用户在空闲NPU上运行文档中的
repeat-3详细profile，再与同配置compile/off端到端结果交叉分析observer开销和non-MoE
剩余时间。

### `THIS COMMIT` — `docs(moe): record compile profile bottlenecks`

NPU 6真实`compile+detailed`测试完成。128-token输入和32-token输出的Run 2/3稳定在约
`191.4 ms ITL / 5.22 tok/s`，TTFT为`1.22--1.26 s`。由于同一compile实现关闭observer时约为
`168 ms / 5.93 tok/s`，本轮只用于归因，不把observer-on吞吐作为性能回退。

Run 3每个Decode token测得CPU offload总计`123.76 ms`：D2H `13.06 ms`、CPU phase
`105.10 ms`、H2D `5.42 ms`。CPU backend为`86.75 ms`，其中W13/W2 GEMV分别为
`45.97/21.31 ms`，weighted reduction为`17.31 ms`；backend外层还有`18.35 ms`，包含
metrics返回、Python/C++边界和指标聚合，可能解释详细profile的大部分额外开销。

调度数据确认96个persistent worker分布到7个NUMA、每node 13--14个，但Decode每node只激活
4个worker。GEMV最低估算聚合带宽约`107.7 GB/s`，因此下一步优先进行node内
expert/output-tile二维任务分解，而不是先替换微内核。

亲和性审计还发现EngineCore的`122-141`与NUMA5 CPU MoE worker的`120-133`重叠12核。
当前不修改：现有profile没有证明它是主要瓶颈，后续扩大active team或分析straggler时再做
隔离A/B。详细表格、原始结果路径和判读限制已追加到`docs/cpu-moe-compile-profile.md`。

本提交仅修改文档；没有重新运行模型、NPU或CPU测试。`git diff --check`通过。

## `perf/cpu-moe-decode-2d-tasks`

### `THIS COMMIT` — `perf(moe): expand NUMA Decode GEMV tasks`

目标：消除7路NUMA-TP Decode中按output range切分造成的node内并行上限。Qwen3本地
intermediate宽度112只有7个16-column group；旧实现因此最多使用7个worker，常用配置只用
4个，而persistent executor每node实际已有13--14个worker。

主要变化：

- W13改为`(routed slot, local-intermediate tile)`二维任务，真实shape产生56个等粒度任务；
- 每个W13任务连续完成Gate、Up与对应SwiGLU tile，不增加activation依赖barrier；
- W2改为`(routed slot, hidden tile)`二维任务，真实shape产生1024个任务；
- worker按local rank静态步进领取任务，不使用atomic queue，不增加同步点；
- active worker不再受单expert output group数限制，只受node worker数、显式Decode线程上限和
  总任务数限制；默认线程上限仍为4，真实测试显式扫描4/8/12/14；
- Python scheduler observation同步报告active workers和二维任务rounds；新增任务覆盖、尾tile、
  参数错误以及extension worker-count回归；
- 新增`docs/cpu-moe-decode-2d-task-scheduling.md`记录设计、独立原型数据、验证方式和限制。

实现依据是独立单NUMA原型：TP7在24线程时W13/W2从`31.51/32.54 GB/s`提高到
`61.22/71.37 GB/s`，合计kernel时间从约`0.692 ms`降至`0.343 ms`。该结果没有改变权重
布局、物理放置、packing或1x16微内核，因此本分支不同时开发新kernel。

CPU-only验证：关闭Torch device backend自动加载后，排除依赖新二进制的extension用例，CPU
MoE回归`133 passed`；profile/prefill报告回归`9 passed`；Python `py_compile`和
`git diff --check`通过。当前环境没有ruff。遵照共享环境约束，没有重编optional CPU extension、
启动模型或运行NPU；C++数值与worker trace测试需用户重编后执行。

已知风险：提高active team可能暴露已记录的EngineCore/NUMA5 affinity重叠；本分支暂不混入
亲和性修复。下一步在同一NPU和CPUSET下对比每node 4/8/12/14线程，选择端到端ITL而非单个
GEMV最高带宽作为默认值。

## `perf/cpu-moe-vectorized-reduction`

### `THIS COMMIT` — `perf(moe): vectorize NUMA Decode reduction`

目标：优化严格NUMA-TP Decode最后一个worker执行的weighted reduction。当前
compile+detailed基线`20260819T015106Z-p0-in128-out32-r3/run-03`中，该阶段约为
`13.25 ms/token`（约`0.276 ms/layer`）；旧实现对每个hidden column依次跨越
`7 NUMA × 8 routed slots`的56个相隔2048-float的partial row，既维持56条离散内存流，又没有
显式向量化。

主要变化：

- 新增共享`WeightedReducePartials` helper，按`(NUMA, routed slot)`顺序连续扫描完整partial
  row，并以4组128-bit NEON FMA处理16个hidden column；非AArch64及尾部维度保留标量路径；
- 每个输出column仍严格按照node-major、slot-major顺序累加，不改变FP32计算次序；BF16只在
  FP32归约完成后转换一次；
- FP32输出直接作为累加buffer；BF16复用W2全部完成后已不再读取的`input_float`空间，未新增
  allocation、线程、barrier或跨NUMA同步；
- extension ABI更新为`cpu_moe_packed_forward_numa_tp_decode_vectorized_reduce`，使未重编的
  旧二进制明确报缺少operator，而不是静默继续运行旧归约；
- 新增独立benchmark，直接include生产helper，对比旧column-major reference，并要求FP32结果
  exact equal；README记录编译和运行方式。

CPU-only验证：

```text
Qwen3 Decode shape (nodes=7, topk=8, hidden=2048, CPU0)：
  reference 197.633 us，optimized 24.364 us，8.112x，max_error=0
非16倍数tail shape (hidden=2051)：
  reference 182.573 us，optimized 29.208 us，6.251x，max_error=0
benchmark以-Wall -Wextra -Werror编译：通过
numa_tp_fused_moe.cpp以-Wall -Wextra -Werror -fsyntax-only：通过
相关Python文件py_compile：通过
配置及NUMA topology CPU-only pytest：75 passed，14 warnings
git diff --check：通过
```

14个warning均为环境既有TorchScript弃用提示。当前环境没有`clang-format`，因此未运行该
工具。microbenchmark只隔离访问顺序和NEON，不能把8.1倍直接解释为端到端提升。

用户重编extension后的NPU 6真实`compile+detailed`结果位于
`20260819T040430Z-p0-in128-out32-r3`。三轮Decode稳定为`7.269--7.291 tok/s`；相对同配置旧
实现的三轮中位数，weighted reduction从`13.25`降至`5.36 ms/token`，降低59.5%、加速
2.47倍；CPU backend从`47.79`降至`38.36 ms/token`，MoE从`89.86`降至
`72.52 ms/token`，ITL从`164.90`降至`137.43 ms`，吞吐从`6.064`提高到
`7.276 tok/s`。Prefill backend中位数约`701.1 -> 697.1 ms`，未观察到回退。

真实加速低于local microbenchmark，符合最后一个worker仍需跨7个NUMA读取partial row的预期。
当前Decode backend中W13/W2/reduction约为`21.09/10.00/5.36 ms/token`。下一步先用
`compile+profile-off`确认无observer实际速度；算子侧另起分支尝试让W2任务按routing weight
生成node-local partial，将最终跨NUMA归约从56行缩减到7行。

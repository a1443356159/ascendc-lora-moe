# Qwen3-VL CPU MoE Offload 开发日志

> 最后更新：2026-08-05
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
| `feature/cpu-moe-packed-neon-backend` | `ed628dc3` | packed NEON kernel 和 expert-parallel CPU backend | 当前开发分支 |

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

### `THIS COMMIT` — `perf(moe): add expert-parallel packed backend`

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

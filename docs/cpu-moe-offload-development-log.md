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
| `feature/cpu-moe-offline-fp32-weights` | `3bde9578` | 离线 FP32 CPU expert 权重及持久化加载 | 当前开发分支 |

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

### `THIS COMMIT` — `docs(moe): move development log into repository`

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

## 下一阶段

1. 实现只转换 48 层 routed experts 的离线 FP32 sidecar 工具。
2. 保持 NPU attention、router、vision encoder 和 dense 权重为原始 BF16。
3. 增加显式 sidecar 路径并在 CPU expert `process_weights_after_loading` 阶段按层替换为 FP32。
4. 用 synthetic safetensors 完成 CPU-only 单元测试，不自动执行约 108 GiB 的真实模型转换。
5. 由用户决定何时执行真实转换、模型加载和 NPU/CPU profile 对照。

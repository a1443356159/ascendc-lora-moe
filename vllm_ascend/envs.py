#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# This file is mainly Adapted from vllm-project/vllm/vllm/envs.py
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

import os
from collections.abc import Callable
from typing import Any

# The begin-* and end* here are used by the documentation generator
# to extract the used env vars.


def _parse_boolean_flag(name: str, default: str) -> bool:
    value = os.getenv(name, default)
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1, got {value!r}")
    return value == "1"


def _parse_choice_flag(name: str, default: str, choices: tuple[str, ...]) -> str:
    value = os.getenv(name, default).lower()
    if value not in choices:
        choices_text = ", ".join(choices)
        raise ValueError(f"{name} must be one of {choices_text}, got {value!r}")
    return value

# begin-env-vars-definition

env_variables: dict[str, Callable[[], Any]] = {
    # max compile thread number for package building. Usually, it is set to
    # the number of CPU cores. If not set, the default value is None, which
    # means all number of CPU cores will be used.
    "MAX_JOBS": lambda: os.getenv("MAX_JOBS", None),
    # The build type of the package. It can be one of the following values:
    # Release, Debug, RelWithDebugInfo. If not set, the default value is Release.
    "CMAKE_BUILD_TYPE": lambda: os.getenv("CMAKE_BUILD_TYPE"),
    # Whether to compile custom kernels. If not set, the default value is True.
    # If set to False, the custom kernels will not be compiled.
    # This configuration option should only be set to False when running UT
    # scenarios in an environment without an NPU. Do not set it to False in
    # other scenarios.
    "COMPILE_CUSTOM_KERNELS": lambda: bool(int(os.getenv("COMPILE_CUSTOM_KERNELS", "1"))),
    # The CXX compiler used for compiling the package. If not set, the default
    # value is None, which means the system default CXX compiler will be used.
    "CXX_COMPILER": lambda: os.getenv("CXX_COMPILER", None),
    # The C compiler used for compiling the package. If not set, the default
    # value is None, which means the system default C compiler will be used.
    "C_COMPILER": lambda: os.getenv("C_COMPILER", None),
    # The version of the Ascend chip. It's used for package building.
    # If not set, we will query chip info through `npu-smi`.
    # Please make sure that the version is correct.
    "SOC_VERSION": lambda: os.getenv("SOC_VERSION", None),
    # If set, vllm-ascend will print verbose logs during compilation
    "VERBOSE": lambda: bool(int(os.getenv("VERBOSE", "0"))),
    # The home path for CANN toolkit. If not set, the default value is
    # /usr/local/Ascend/ascend-toolkit/latest
    "ASCEND_HOME_PATH": lambda: os.getenv("ASCEND_HOME_PATH", None),
    # The path for HCCL library, it's used by pyhccl communicator backend. If
    # not set, the default value is libhccl.so.
    "HCCL_SO_PATH": lambda: os.getenv("HCCL_SO_PATH", None),
    # The version of vllm is installed. This value is used for developers who
    # installed vllm from source locally. In this case, the version of vllm is
    # usually changed. For example, if the version of vllm is "0.9.0", but when
    # it's installed from source, the version of vllm is usually set to "0.9.1".
    # In this case, developers need to set this value to "0.9.0" to make sure
    # that the correct package is installed.
    "VLLM_VERSION": lambda: os.getenv("VLLM_VERSION", None),
    # Whether to enable MatmulAllReduce fusion kernel when tensor parallel is enabled.
    # this feature is supported in A2, and eager mode will get better performance.
    "VLLM_ASCEND_ENABLE_MATMUL_ALLREDUCE": lambda: bool(int(os.getenv("VLLM_ASCEND_ENABLE_MATMUL_ALLREDUCE", "0"))),
    # Whether to enable FlashComm optimization when tensor parallel is enabled.
    # This feature will get better performance when concurrency is large.
    # DEPRECATED: use additional_config.enable_flashcomm1 instead.
    "VLLM_ASCEND_ENABLE_FLASHCOMM1": lambda: bool(int(os.getenv("VLLM_ASCEND_ENABLE_FLASHCOMM1", "0"))),
    # Whether to enable FLASHCOMM2. Setting it to 0 disables the feature, while setting it to 1 or above enables it.
    # The specific value set will be used as the O-matrix TP group size for flashcomm2.
    # For a detailed introduction to the parameters and the differences and applicable scenarios
    # between this feature and FLASHCOMM1, please refer to the feature guide in the documentation.
    "VLLM_ASCEND_FLASHCOMM2_PARALLEL_SIZE": lambda: int(os.getenv("VLLM_ASCEND_FLASHCOMM2_PARALLEL_SIZE", 0)),
    # Whether to enable msMonitor tool to monitor the performance of vllm-ascend.
    "MSMONITOR_USE_DAEMON": lambda: bool(int(os.getenv("MSMONITOR_USE_DAEMON", "0"))),
    # Whether to enable MLAPO optimization for DeepSeek W8A8 series models.
    # This option is enabled by default. MLAPO can improve performance, but
    # it will consume more NPU memory. If reducing NPU memory usage is a higher priority
    # for your DeepSeek W8A8 scene, then disable it.
    "VLLM_ASCEND_ENABLE_MLAPO": lambda: bool(int(os.getenv("VLLM_ASCEND_ENABLE_MLAPO", "1"))),
    # Whether to enable weight cast format to FRACTAL_NZ.
    # 0: close nz;
    # 1: only quant case enable nz;
    # 2: enable nz as long as possible.
    "VLLM_ASCEND_ENABLE_NZ": lambda: int(os.getenv("VLLM_ASCEND_ENABLE_NZ", 1)),
    # Dense Multi-LoRA compute backend. Valid values are auto, grouped, and
    # legacy. "auto" enables only shapes in the offline benchmark dispatch
    # table, "grouped" forces Ascend grouped matmul for supported shapes, and
    # "legacy" retains BGMV/SGMV. Default: auto. Non-sensitive and read once
    # when the Punica wrapper is constructed.
    "VLLM_ASCEND_LORA_KERNEL": lambda: _parse_choice_flag(
        "VLLM_ASCEND_LORA_KERNEL", "auto", ("auto", "grouped", "legacy")
    ),
    # MoE grouped-matmul dispatch backend. Valid values are auto, optimized,
    # and legacy. "auto" enables only entries in the offline-validated
    # support table, "optimized" requires a supported entry, and "legacy"
    # preserves count-mode routing metadata. Default: legacy. Non-sensitive
    # and read once when the AllGather token dispatcher is constructed.
    "VLLM_ASCEND_MOE_GMM_KERNEL": lambda: _parse_choice_flag(
        "VLLM_ASCEND_MOE_GMM_KERNEL", "legacy", ("auto", "optimized", "legacy")
    ),
    # Whether to anbale dynamic EPLB
    "DYNAMIC_EPLB": lambda: os.getenv("DYNAMIC_EPLB", "false").lower(),
    # Whether to enable fused MC2 (`dispatch_gmm_combine_decode` / `dispatch_ffn_combine`).
    # 0, or not set: default ALLTOALL and MC2 will be used.
    # 1: ALLTOALL and MC2 might be replaced by `dispatch_ffn_combine` operator.
    # `dispatch_ffn_combine` can be used only for moe layer with W8A8, EP<=32, non-mtp, non-dynamic-eplb.
    # 2: MC2 might be replaced by `dispatch_gmm_combine_decode` operator.
    # `dispatch_gmm_combine_decode` can be used only for **decode node** moe layer
    # with W8A8. And MTP layer must be W8A8.
    "VLLM_ASCEND_ENABLE_FUSED_MC2": lambda: int(os.getenv("VLLM_ASCEND_ENABLE_FUSED_MC2", "0")),
    # DEPRECATED: VLLM_ASCEND_BALANCE_SCHEDULING env var will be removed in a future release.
    # Use --additional-config '{"enable_balance_scheduling": true}' instead.
    "VLLM_ASCEND_BALANCE_SCHEDULING": lambda: bool(int(os.getenv("VLLM_ASCEND_BALANCE_SCHEDULING", "0"))),
    # use fused op transpose_kv_cache_by_block, default is True
    "VLLM_ASCEND_FUSION_OP_TRANSPOSE_KV_CACHE_BY_BLOCK": lambda: bool(
        int(os.getenv("VLLM_ASCEND_FUSION_OP_TRANSPOSE_KV_CACHE_BY_BLOCK", "1"))
    ),
    # Control the aclrtMemcpyBatchAsync compile path for KV cache offloading.
    # "1": force enable, "0": force disable, None: auto-detect from CANN headers.
    "VLLM_ASCEND_ENABLE_BATCH_MEMCPY": lambda: os.getenv("VLLM_ASCEND_ENABLE_BATCH_MEMCPY", None),
    # Whether to offload routed MoE experts to CPU. The MVP is disabled by
    # default, accepts 0 or 1, and is not sensitive.
    "VLLM_ASCEND_CPU_MOE_OFFLOAD": lambda: _parse_boolean_flag("VLLM_ASCEND_CPU_MOE_OFFLOAD", "0"),
    # CPU MoE backend name. Valid values: torch_reference, packed_neon,
    # packed_numa, and packed_numa_tp. The default is torch_reference, and the
    # value is not sensitive.
    "VLLM_ASCEND_CPU_MOE_BACKEND": lambda: os.getenv("VLLM_ASCEND_CPU_MOE_BACKEND", "torch_reference"),
    # CPU worker threads used by packed backends. Valid range: 0..256; 0
    # resolves to the configured/process CPU affinity count. Default: 0.
    # Non-sensitive and consulted only during CPU MoE backend construction.
    "VLLM_ASCEND_CPU_MOE_THREADS": lambda: int(os.getenv("VLLM_ASCEND_CPU_MOE_THREADS", "0")),
    # Active persistent workers per NUMA node for packed_numa_tp M=1 Decode.
    # Valid range: 1..64. Default: 4. The value is non-sensitive and is read
    # once when the experimental CPU MoE backend is constructed.
    "VLLM_ASCEND_CPU_MOE_DECODE_THREADS_PER_NUMA": lambda: int(
        os.getenv("VLLM_ASCEND_CPU_MOE_DECODE_THREADS_PER_NUMA", "4")
    ),
    # Short busy-wait budget after a packed_numa_tp M=1 Decode layer. Valid
    # range: 0..50000 microseconds; 0 disables polling. Default: 5000. The
    # value is non-sensitive and read once during CPU MoE backend construction.
    "VLLM_ASCEND_CPU_MOE_DECODE_SPIN_US": lambda: int(
        os.getenv("VLLM_ASCEND_CPU_MOE_DECODE_SPIN_US", "5000")
    ),
    # Explicit Linux CPU-list assigned to packed NUMA backends, for example
    # "0-143,168-191". Empty disables NUMA scheduling. Default: empty.
    # Non-sensitive and read once during CPU MoE backend construction.
    "VLLM_ASCEND_CPU_MOE_CPUSET": lambda: os.getenv(
        "VLLM_ASCEND_CPU_MOE_CPUSET", ""
    ),
    # Number of routed experts kept resident on NPU. The MVP supports only 0.
    # The default is 0, and the value is not sensitive.
    "VLLM_ASCEND_CPU_MOE_NUM_NPU_EXPERTS": lambda: int(
        os.getenv("VLLM_ASCEND_CPU_MOE_NUM_NPU_EXPERTS", "0")
    ),
    # Whether to log CPU MoE transfer and compute timings. The MVP accepts 0
    # or 1, defaults to 0, and the value is not sensitive.
    "VLLM_ASCEND_CPU_MOE_LOG_TIMINGS": lambda: _parse_boolean_flag(
        "VLLM_ASCEND_CPU_MOE_LOG_TIMINGS", "0"
    ),
    # Experimental graph boundary for CPU MoE offload. Valid values: 0/1;
    # default: 0. Non-sensitive. When enabled, PIECEWISE compilation must
    # exclude the complete D2H -> CPU MoE -> H2D boundary from ACLGraph.
    "VLLM_ASCEND_CPU_MOE_COMPILE_EXPERIMENT": lambda: _parse_boolean_flag(
        "VLLM_ASCEND_CPU_MOE_COMPILE_EXPERIMENT", "0"
    ),
    # Whether to collect logical routed-expert frequency statistics. Valid
    # values: 0/1; default: 0. Non-sensitive. Collection adds work to every
    # MoE layer, so it remains opt-in.
    "VLLM_ASCEND_MOE_ROUTING_STATS": lambda: _parse_boolean_flag(
        "VLLM_ASCEND_MOE_ROUTING_STATS", "0"
    ),
    # Accumulator location for routed-expert statistics. Valid values:
    # auto/cpu/npu; default: auto. Non-sensitive. "auto" keeps native Ascend
    # MoE statistics on NPU and reuses CPU copies in CPU-offload mode.
    "VLLM_ASCEND_MOE_ROUTING_STATS_DEVICE": lambda: os.getenv(
        "VLLM_ASCEND_MOE_ROUTING_STATS_DEVICE", "auto"
    ),
    # Routed-expert metrics. Valid values: count/count_and_mass; default:
    # count. Non-sensitive. count_and_mass also accumulates routing weights.
    "VLLM_ASCEND_MOE_ROUTING_STATS_METRICS": lambda: os.getenv(
        "VLLM_ASCEND_MOE_ROUTING_STATS_METRICS", "count"
    ),
    # Collect aggregate D2H / CPU backend / H2D phase timings without adding
    # explicit NPU synchronizations. Valid values: 0/1; default: 0.
    # Non-sensitive.
    "VLLM_ASCEND_CPU_MOE_COLLECT_PHASE_METRICS": lambda: _parse_boolean_flag(
        "VLLM_ASCEND_CPU_MOE_COLLECT_PHASE_METRICS", "0"
    ),
    # Collect detailed torch_reference backend timings for offline HPC
    # profiling. Valid values: 0/1; default: 0. Non-sensitive. This adds
    # perf_counter calls around individual backend operations.
    "VLLM_ASCEND_CPU_MOE_PROFILE_DETAILED": lambda: _parse_boolean_flag(
        "VLLM_ASCEND_CPU_MOE_PROFILE_DETAILED", "0"
    ),
    # Collect a fixed-size per-worker timeline for packed_numa_tp M=1 Decode.
    # Valid values: 0/1; default: 0. Non-sensitive and read once during CPU
    # MoE method construction. The trace adds a small number of clock reads
    # per worker and layer and is intended only for offline profiling.
    "VLLM_ASCEND_CPU_MOE_WORKER_TRACE": lambda: _parse_boolean_flag(
        "VLLM_ASCEND_CPU_MOE_WORKER_TRACE", "0"
    ),
    # Local directory containing persistent FP32 routed-expert sidecar
    # weights for the CPU MoE backend. Empty means the original BF16
    # checkpoint path with per-active-expert conversion. Non-sensitive.
    "VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH": lambda: os.getenv(
        "VLLM_ASCEND_CPU_MOE_FP32_WEIGHTS_PATH", ""
    ),
    # Local directory containing offline-packed owner-EP and NUMA-TP FP32
    # routed-expert weights. Valid only with packed_numa_tp. Empty keeps the
    # existing online packing path. Default: empty. Non-sensitive and read
    # once while CPU MoE weights are finalized.
    "VLLM_ASCEND_CPU_MOE_PACKED_WEIGHTS_PATH": lambda: os.getenv(
        "VLLM_ASCEND_CPU_MOE_PACKED_WEIGHTS_PATH", ""
    ),
}

# end-env-vars-definition


def __getattr__(name: str):
    # lazy evaluation of environment variables
    if name in env_variables:
        return env_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(env_variables.keys())

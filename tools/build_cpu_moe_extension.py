# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Build only the optional CPU MoE extension, without rebuilding Ascend ops."""

from __future__ import annotations

import platform
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

ROOT = Path(__file__).resolve().parents[1]
CPU_MOE_CSRC = ROOT / "csrc" / "cpu_moe"

if platform.machine() not in {"aarch64", "arm64"}:
    raise RuntimeError(
        "The packed CPU MoE extension currently supports only AArch64, got "
        f"{platform.machine()!r}"
    )

setup(
    name="vllm-ascend-cpu-moe-extension",
    ext_modules=[
        CppExtension(
            name="vllm_ascend._cpu_moe_ext",
            sources=[
                str(CPU_MOE_CSRC / "packed_gemm.cpp"),
                str(CPU_MOE_CSRC / "fused_moe.cpp"),
                str(CPU_MOE_CSRC / "numa_fused_moe.cpp"),
                str(CPU_MOE_CSRC / "numa_tp_fused_moe.cpp"),
                str(CPU_MOE_CSRC / "persistent_numa_pool.cpp"),
                str(CPU_MOE_CSRC / "torch_binding.cpp"),
            ],
            include_dirs=[str(CPU_MOE_CSRC)],
            extra_compile_args=[
                "-O3",
                "-ffast-math",
                "-mcpu=tsv110",
                "-fopenmp",
            ],
            extra_link_args=["-fopenmp"],
        )
    ],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=True)},
)

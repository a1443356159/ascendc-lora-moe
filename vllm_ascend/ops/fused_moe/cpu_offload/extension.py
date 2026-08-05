# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Loader for the optional, independently built CPU MoE extension."""

from __future__ import annotations

import importlib
import platform

import torch

CPU_MOE_EXTENSION_MODULE = "vllm_ascend._cpu_moe_ext"


def ensure_cpu_moe_extension_loaded() -> None:
    """Load the packed kernels without importing the main Ascend extension."""
    machine = platform.machine()
    if machine not in {"aarch64", "arm64"}:
        raise RuntimeError(
            "The packed CPU MoE backend supports only AArch64, got "
            f"{machine!r}"
        )
    try:
        importlib.import_module(CPU_MOE_EXTENSION_MODULE)
    except ImportError as error:
        raise RuntimeError(
            "The packed CPU MoE extension is not built. Run "
            "`python tools/build_cpu_moe_extension.py build_ext --inplace` "
            "from the vllm-ascend repository."
        ) from error
    required_ops = (
        "cpu_moe_pack_weight",
        "cpu_moe_packed_gemm",
        "cpu_moe_packed_forward",
    )
    missing_ops = [name for name in required_ops if not hasattr(torch.ops._C_ascend, name)]
    if missing_ops:
        raise RuntimeError(
            "The CPU MoE extension did not register operators: "
            + ", ".join(missing_ops)
        )

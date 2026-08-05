# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.

from __future__ import annotations

import platform

import pytest
import torch

from vllm_ascend.ops.fused_moe.cpu_offload.extension import (
    ensure_cpu_moe_extension_loaded,
)


@pytest.fixture(scope="module", autouse=True)
def _load_extension() -> None:
    if platform.machine() not in {"aarch64", "arm64"}:
        pytest.skip("packed CPU MoE kernels require AArch64")
    try:
        ensure_cpu_moe_extension_loaded()
    except RuntimeError as error:
        if "is not built" in str(error):
            pytest.skip(str(error))
        raise


def test_pack_weight_layout_for_multiple_experts() -> None:
    weight = torch.arange(2 * 8 * 3, dtype=torch.float32).reshape(2, 8, 3)

    packed = torch.ops._C_ascend.cpu_moe_pack_weight(weight, 2)

    assert packed.shape == (2, 2, 3, 4)
    torch.testing.assert_close(packed[1, 1, :, :], weight[1, 4:8, :].T)


@pytest.mark.parametrize("tokens", [1, 2, 3, 5, 11, 12, 13, 33, 121])
def test_packed_gemm_matches_pytorch(tokens: int) -> None:
    generator = torch.Generator().manual_seed(tokens)
    hidden = torch.randn(tokens, 64, generator=generator)
    weight = torch.randn(96, 64, generator=generator)
    packed = torch.ops._C_ascend.cpu_moe_pack_weight(weight, 4)

    actual = torch.ops._C_ascend.cpu_moe_packed_gemm(hidden, packed, 4)

    torch.testing.assert_close(actual, hidden @ weight.T, rtol=2e-5, atol=2e-4)


def test_packed_gemm_rejects_non_float_input() -> None:
    weight = torch.randn(8, 4)
    packed = torch.ops._C_ascend.cpu_moe_pack_weight(weight, 1)

    with pytest.raises(RuntimeError, match="input must use float32"):
        torch.ops._C_ascend.cpu_moe_packed_gemm(
            torch.ones(1, 4, dtype=torch.bfloat16), packed, 1
        )

# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.

from __future__ import annotations

import platform

import pytest
import torch

from vllm_ascend.ops.fused_moe.cpu_offload.backend_metrics import (
    BACKEND_TIMING_NAMES,
    CpuMoEBackendMetrics,
)
from vllm_ascend.ops.fused_moe.cpu_offload.extension import (
    ensure_cpu_moe_extension_loaded,
)
from vllm_ascend.ops.fused_moe.cpu_offload.packed_backend import (
    PackedNeonCpuMoEBackend,
)
from vllm_ascend.ops.fused_moe.cpu_offload.reference_backend import (
    TorchReferenceCpuMoEBackend,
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


@pytest.mark.parametrize(("tokens", "topk"), [(1, 3), (2, 2), (7, 3), (33, 2)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_packed_backend_matches_reference(
    tokens: int, topk: int, dtype: torch.dtype
) -> None:
    generator = torch.Generator().manual_seed(tokens * 10 + topk)
    hidden_states = torch.randn(tokens, 64, generator=generator, dtype=dtype)
    topk_ids = torch.randint(0, 8, (tokens, topk), generator=generator)
    topk_weights = torch.softmax(
        torch.randn(tokens, topk, generator=generator), dim=-1
    )
    w13_weight = torch.randn(8, 64, 64, generator=generator)
    w2_weight = torch.randn(8, 64, 32, generator=generator)
    expected = TorchReferenceCpuMoEBackend().forward(
        hidden_states, topk_ids, topk_weights, w13_weight, w2_weight
    )
    backend = PackedNeonCpuMoEBackend(threads=4)
    packed_w13, packed_w2 = backend.prepare_weights(w13_weight, w2_weight)

    actual = backend.forward(
        hidden_states, topk_ids, topk_weights, packed_w13, packed_w2
    )

    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    assert actual.dtype == dtype


def test_packed_backend_records_cpp_timings() -> None:
    metrics = CpuMoEBackendMetrics(enabled=True)
    backend = PackedNeonCpuMoEBackend(threads=2, detailed_metrics=metrics)
    w13, w2 = backend.prepare_weights(torch.ones(2, 8, 4), torch.ones(2, 4, 4))

    backend.forward(
        torch.ones(2, 4, dtype=torch.bfloat16),
        torch.tensor([[0, 1], [1, 0]]),
        torch.full((2, 2), 0.5),
        w13,
        w2,
    )

    bucket = metrics.snapshot()["buckets"]["multi_token_forward"]
    assert bucket["calls"] == 1
    assert set(bucket["timing"]) == set(BACKEND_TIMING_NAMES)
    assert bucket["timing"]["backend_total"]["total_ms"] > 0


def test_packed_backend_rejects_bf16_persistent_weights() -> None:
    backend = PackedNeonCpuMoEBackend(threads=1)

    with pytest.raises(ValueError, match="requires CPU FP32 w13_weight"):
        backend.prepare_weights(
            torch.ones(2, 8, 4, dtype=torch.bfloat16),
            torch.ones(2, 4, 4, dtype=torch.bfloat16),
        )

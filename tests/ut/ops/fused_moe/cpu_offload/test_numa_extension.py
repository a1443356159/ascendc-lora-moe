# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.

from __future__ import annotations

import os
import platform
from pathlib import Path

import pytest
import torch

from vllm_ascend.ops.fused_moe.cpu_offload.backend_metrics import (
    CpuMoEBackendMetrics,
)
from vllm_ascend.ops.fused_moe.cpu_offload.extension import (
    ensure_cpu_moe_extension_loaded,
)
from vllm_ascend.ops.fused_moe.cpu_offload.numa_backend import (
    PackedNumaCpuMoEBackend,
)
from vllm_ascend.ops.fused_moe.cpu_offload.reference_backend import (
    TorchReferenceCpuMoEBackend,
)


def _available_test_cpus() -> tuple[list[int], list[int], str]:
    affinity = sorted(os.sched_getaffinity(0))
    grouped: dict[int, list[int]] = {}
    for cpu in affinity:
        nodes = list(Path(f"/sys/devices/system/cpu/cpu{cpu}").glob("node[0-9]*"))
        if len(nodes) == 1:
            grouped.setdefault(int(nodes[0].name[4:]), []).append(cpu)
    selected = [(node, cpus[:2]) for node, cpus in sorted(grouped.items()) if cpus]
    if len(selected) < 2:
        pytest.skip("NUMA extension test requires at least two visible NUMA nodes")
    selected = selected[:2]
    cpu_ids = [cpu for _, cpus in selected for cpu in cpus]
    offsets = [0]
    for _, cpus in selected:
        offsets.append(offsets[-1] + len(cpus))
    return cpu_ids, offsets, ",".join(str(cpu) for cpu in cpu_ids)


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
    if not hasattr(
        torch.ops._C_ascend, "cpu_moe_packed_forward_numa_phased"
    ):
        pytest.skip(
            "optional CPU MoE extension has not been rebuilt for the "
            "phased packed_numa executor"
        )


def test_numa_pack_preserves_expert_layout() -> None:
    cpu_ids, node_offsets, _ = _available_test_cpus()
    weight = torch.arange(4 * 8 * 3, dtype=torch.float32).reshape(4, 8, 3)

    packed = torch.ops._C_ascend.cpu_moe_pack_weight_numa(
        weight, cpu_ids, node_offsets
    )

    assert packed.shape == (4, 2, 3, 4)
    for expert in range(4):
        torch.testing.assert_close(packed[expert, 1], weight[expert, 4:8].T)


@pytest.mark.parametrize(("tokens", "topk"), [(1, 4), (7, 3), (33, 2)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_numa_backend_matches_reference(
    tokens: int, topk: int, dtype: torch.dtype
) -> None:
    cpu_ids, _, cpu_set = _available_test_cpus()
    generator = torch.Generator().manual_seed(tokens * 10 + topk)
    hidden_states = torch.randn(tokens, 128, generator=generator, dtype=dtype)
    topk_ids = torch.randint(0, 8, (tokens, topk), generator=generator)
    topk_weights = torch.softmax(
        torch.randn(tokens, topk, generator=generator), dim=-1
    )
    w13_weight = torch.randn(8, 256, 128, generator=generator)
    w2_weight = torch.randn(8, 128, 128, generator=generator)
    expected = TorchReferenceCpuMoEBackend().forward(
        hidden_states, topk_ids, topk_weights, w13_weight, w2_weight
    )
    backend = PackedNumaCpuMoEBackend(threads=len(cpu_ids), cpu_set=cpu_set)
    packed_w13, packed_w2 = backend.prepare_weights(w13_weight, w2_weight)

    actual = backend.forward(
        hidden_states, topk_ids, topk_weights, packed_w13, packed_w2
    )

    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    assert actual.dtype == dtype


def test_persistent_executor_is_reused_across_backends_and_forwards() -> None:
    cpu_ids, node_offsets, cpu_set = _available_test_cpus()
    anchor = torch.empty(0)
    initial = torch.ops._C_ascend.cpu_moe_init_persistent_numa_executor(
        anchor, cpu_ids, node_offsets
    ).tolist()
    first = PackedNumaCpuMoEBackend(threads=len(cpu_ids), cpu_set=cpu_set)
    second = PackedNumaCpuMoEBackend(threads=len(cpu_ids), cpu_set=cpu_set)
    weight13 = torch.randn(4, 16, 8)
    weight2 = torch.randn(4, 8, 8)
    packed13, packed2 = first.prepare_weights(weight13, weight2)
    second.prepare_weights(weight13, weight2)
    after_init = torch.ops._C_ascend.cpu_moe_init_persistent_numa_executor(
        anchor, cpu_ids, node_offsets
    ).tolist()

    hidden_states = torch.randn(1, 8)
    topk_ids = torch.tensor([[0, 1]])
    topk_weights = torch.tensor([[0.25, 0.75]])
    first.forward(hidden_states, topk_ids, topk_weights, packed13, packed2)
    first.forward(hidden_states, topk_ids, topk_weights, packed13, packed2)
    after_forward = (
        torch.ops._C_ascend.cpu_moe_init_persistent_numa_executor(
            anchor, cpu_ids, node_offsets
        ).tolist()
    )

    assert initial[:3] == after_init[:3]
    assert after_init[0] == len(cpu_ids)
    assert after_init[2] == len(cpu_ids)
    assert after_forward[2] == after_init[2]
    assert after_forward[3] == after_init[3] + 2


def test_prefill_reports_projection_sharded_task_queues() -> None:
    cpu_ids, _, cpu_set = _available_test_cpus()
    metrics = CpuMoEBackendMetrics(True)
    backend = PackedNumaCpuMoEBackend(
        threads=len(cpu_ids), cpu_set=cpu_set, detailed_metrics=metrics
    )
    weight13 = torch.randn(8, 256, 128)
    weight2 = torch.randn(8, 128, 128)
    packed13, packed2 = backend.prepare_weights(weight13, weight2)
    hidden_states = torch.randn(8, 128)
    topk_ids = torch.arange(8).repeat(8, 1)
    topk_weights = torch.full((8, 8), 1 / 8)

    backend.forward(
        hidden_states, topk_ids, topk_weights, packed13, packed2
    )

    bucket = metrics.snapshot()["buckets"]["multi_token_forward"]
    assert bucket["distributions"]["scheduler_team_size"]["min"] == 2
    assert bucket["distributions"]["scheduler_team_size"]["max"] == 2


def test_persistent_executor_rejects_a_second_process_topology() -> None:
    cpu_ids, node_offsets, _ = _available_test_cpus()
    changed_cpu_ids = list(cpu_ids)
    changed_cpu_ids[0], changed_cpu_ids[1] = (
        changed_cpu_ids[1],
        changed_cpu_ids[0],
    )

    with pytest.raises(ValueError, match="different CPU topology"):
        torch.ops._C_ascend.cpu_moe_init_persistent_numa_executor(
            torch.empty(0), changed_cpu_ids, node_offsets
        )

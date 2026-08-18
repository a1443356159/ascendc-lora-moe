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
from vllm_ascend.ops.fused_moe.cpu_offload.numa_tp_backend import (
    PackedNumaTpCpuMoEBackend,
)
from vllm_ascend.ops.fused_moe.cpu_offload.reference_backend import (
    TorchReferenceCpuMoEBackend,
)

WAKEUP_STRESS_SUBMISSIONS = 2048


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


def _require_numa_tp_extension() -> None:
    missing = [
        name
        for name in (
            "cpu_moe_pack_weights_numa_tp",
            "cpu_moe_strict_rehome_prepacked_weights_numa",
            "cpu_moe_sample_tensor_numa_nodes",
            "cpu_moe_packed_forward_numa_tp_decode_last_arriver_sched_trace",
        )
        if not hasattr(torch.ops._C_ascend, name)
    ]
    if missing:
        pytest.skip(f"optional CPU MoE extension is missing NUMA-TP ops: {missing}")


def _unpack_rows(packed: torch.Tensor) -> torch.Tensor:
    return packed.permute(0, 2, 1).reshape(packed.shape[0] * 4, packed.shape[1])


def _physical_node_ids(
    cpu_ids: list[int], node_offsets: list[int]
) -> list[int]:
    nodes = []
    for offset in node_offsets[:-1]:
        cpu = cpu_ids[offset]
        node_paths = list(
            Path(f"/sys/devices/system/cpu/cpu{cpu}").glob("node[0-9]*")
        )
        assert len(node_paths) == 1
        nodes.append(int(node_paths[0].name.removeprefix("node")))
    return nodes


def test_rehome_prepacked_weights_preserves_values_and_replaces_storage() -> None:
    _require_numa_tp_extension()
    cpu_ids, node_offsets, _ = _available_test_cpus()
    node_ids = _physical_node_ids(cpu_ids, node_offsets)
    generator = torch.Generator().manual_seed(20260818)
    # Every owner expert and leading TP shard occupies whole pages so each
    # region can carry an independent Linux mbind policy.
    owner_w13 = torch.randn(4, 1, 256, 4, generator=generator)
    owner_w2 = torch.randn(4, 1, 256, 4, generator=generator)
    tp_w13 = torch.randn(2, 4, 1, 128, 4, generator=generator)
    tp_w2 = torch.randn(2, 4, 1, 128, 4, generator=generator)
    sources = (owner_w13, owner_w2, tp_w13, tp_w2)

    relocated = (
        torch.ops._C_ascend.cpu_moe_strict_rehome_prepacked_weights_numa(
            *sources, cpu_ids, node_offsets, node_ids
        )
    )

    assert len(relocated) == len(sources)
    for source, actual in zip(sources, relocated, strict=True):
        torch.testing.assert_close(actual, source)
        assert actual.is_contiguous()
        assert actual.data_ptr() != source.data_ptr()

    owner_expected = [node_ids[index % len(node_ids)] for index in range(4)]
    for tensor in relocated[:2]:
        statuses = torch.ops._C_ascend.cpu_moe_sample_tensor_numa_nodes(
            tensor,
            [index * tensor.numel() // 4 for index in range(5)],
            1,
        )
        assert statuses[:, 0].tolist() == owner_expected
    for tensor in relocated[2:]:
        statuses = torch.ops._C_ascend.cpu_moe_sample_tensor_numa_nodes(
            tensor,
            [index * tensor.numel() // 2 for index in range(3)],
            1,
        )
        assert statuses[:, 0].tolist() == node_ids


def test_rehome_prepacked_weights_rejects_wrong_tp_node_count() -> None:
    _require_numa_tp_extension()
    cpu_ids, node_offsets, _ = _available_test_cpus()
    node_ids = _physical_node_ids(cpu_ids, node_offsets)

    with pytest.raises(RuntimeError, match="leading dimension"):
        torch.ops._C_ascend.cpu_moe_strict_rehome_prepacked_weights_numa(
            torch.empty(4, 6, 8, 4),
            torch.empty(4, 2, 12, 4),
            torch.empty(1, 4, 3, 8, 4),
            torch.empty(1, 4, 2, 6, 4),
            cpu_ids,
            node_offsets,
            node_ids,
        )


def test_strict_rehome_rejects_duplicate_physical_nodes() -> None:
    _require_numa_tp_extension()
    cpu_ids, node_offsets, _ = _available_test_cpus()
    node_ids = _physical_node_ids(cpu_ids, node_offsets)

    with pytest.raises(RuntimeError, match="must be unique"):
        torch.ops._C_ascend.cpu_moe_strict_rehome_prepacked_weights_numa(
            torch.empty(4, 1, 256, 4),
            torch.empty(4, 1, 256, 4),
            torch.empty(2, 4, 1, 128, 4),
            torch.empty(2, 4, 1, 128, 4),
            cpu_ids,
            node_offsets,
            [node_ids[0], node_ids[0]],
        )


def test_strict_rehome_rejects_non_page_aligned_regions() -> None:
    _require_numa_tp_extension()
    cpu_ids, node_offsets, _ = _available_test_cpus()
    node_ids = _physical_node_ids(cpu_ids, node_offsets)

    with pytest.raises(RuntimeError, match="whole number of pages"):
        torch.ops._C_ascend.cpu_moe_strict_rehome_prepacked_weights_numa(
            torch.empty(4, 1, 8, 4),
            torch.empty(4, 1, 8, 4),
            torch.empty(2, 4, 1, 8, 4),
            torch.empty(2, 4, 1, 8, 4),
            cpu_ids,
            node_offsets,
            node_ids,
        )


def test_numa_page_sampler_returns_resident_nodes_without_moving_pages() -> None:
    _require_numa_tp_extension()
    tensor = torch.ones(2 * 1024 * 1024, dtype=torch.float32)

    statuses = torch.ops._C_ascend.cpu_moe_sample_tensor_numa_nodes(
        tensor,
        [0, tensor.numel() // 2, tensor.numel()],
        8,
    )

    assert tuple(statuses.shape) == (2, 8)
    assert statuses.dtype == torch.int64
    assert torch.all(statuses >= 0)


def test_numa_page_sampler_rejects_incomplete_regions() -> None:
    _require_numa_tp_extension()
    tensor = torch.ones(4096, dtype=torch.float32)

    with pytest.raises(RuntimeError, match="tensor.numel"):
        torch.ops._C_ascend.cpu_moe_sample_tensor_numa_nodes(
            tensor,
            [0, tensor.numel() - 1],
            1,
        )


def test_numa_tp_pack_preserves_intermediate_shards_and_zero_padding() -> None:
    _require_numa_tp_extension()
    cpu_ids, node_offsets, _ = _available_test_cpus()
    w13 = torch.arange(2 * 24 * 8, dtype=torch.float32).reshape(2, 24, 8)
    w2 = torch.arange(2 * 8 * 12, dtype=torch.float32).reshape(2, 8, 12)

    packed_w13, packed_w2 = torch.ops._C_ascend.cpu_moe_pack_weights_numa_tp(
        w13, w2, cpu_ids, node_offsets
    )

    assert packed_w13.shape == (2, 2, 4, 8, 4)
    assert packed_w2.shape == (2, 2, 2, 8, 4)
    node0_w13 = _unpack_rows(packed_w13[0, 0])
    node1_w13 = _unpack_rows(packed_w13[1, 0])
    torch.testing.assert_close(node0_w13[:8], w13[0, :8])
    torch.testing.assert_close(node0_w13[8:], w13[0, 12:20])
    torch.testing.assert_close(node1_w13[:4], w13[0, 8:12])
    torch.testing.assert_close(node1_w13[4:8], torch.zeros(4, 8))
    torch.testing.assert_close(node1_w13[8:12], w13[0, 20:24])
    torch.testing.assert_close(node1_w13[12:], torch.zeros(4, 8))
    node1_w2 = _unpack_rows(packed_w2[1, 0])
    torch.testing.assert_close(node1_w2[:, :4], w2[0, :, 8:12])
    torch.testing.assert_close(node1_w2[:, 4:], torch.zeros(8, 4))


@pytest.mark.parametrize("tokens", [1, 7])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("decode_spin_us", [0, 5000])
def test_numa_tp_backend_matches_reference_and_preserves_prefill(
    tokens: int, dtype: torch.dtype, decode_spin_us: int
) -> None:
    _require_numa_tp_extension()
    cpu_ids, _, cpu_set = _available_test_cpus()
    generator = torch.Generator().manual_seed(100 + tokens)
    hidden_states = torch.randn(tokens, 128, generator=generator, dtype=dtype)
    topk_ids = torch.stack(
        [torch.randperm(8, generator=generator)[:4] for _ in range(tokens)]
    )
    topk_weights = torch.softmax(
        torch.randn(tokens, 4, generator=generator), dim=-1
    )
    w13_weight = torch.randn(8, 256, 128, generator=generator)
    w2_weight = torch.randn(8, 128, 128, generator=generator)
    expected = TorchReferenceCpuMoEBackend().forward(
        hidden_states, topk_ids, topk_weights, w13_weight, w2_weight
    )
    backend = PackedNumaTpCpuMoEBackend(
        threads=len(cpu_ids),
        cpu_set=cpu_set,
        decode_threads_per_numa=1,
        decode_spin_us=decode_spin_us,
    )
    packed_w13, packed_w2 = backend.prepare_weights(w13_weight, w2_weight)

    actual = backend.forward(
        hidden_states, topk_ids, topk_weights, packed_w13, packed_w2
    )

    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    assert actual.dtype == dtype
    if tokens == 1:
        # The output-ready call may return before non-critical workers have
        # unwound. A back-to-back Decode call must drain the prior context
        # before reusing it and preserve the numerical result.
        repeated = backend.forward(
            hidden_states, topk_ids, topk_weights, packed_w13, packed_w2
        )
        torch.testing.assert_close(repeated, expected, rtol=2e-3, atol=2e-3)


def test_numa_tp_decode_collects_fixed_worker_timeline() -> None:
    _require_numa_tp_extension()
    cpu_ids, _, cpu_set = _available_test_cpus()
    metrics = CpuMoEBackendMetrics(False, worker_trace_enabled=True)
    backend = PackedNumaTpCpuMoEBackend(
        threads=len(cpu_ids),
        cpu_set=cpu_set,
        decode_threads_per_numa=2,
        detailed_metrics=metrics,
    )
    generator = torch.Generator().manual_seed(2026)
    # One 16-column W13 tile per routed slot. The old output-only partition
    # could activate only one worker/node; the two-dimensional schedule must
    # use both available workers for the two routed slots.
    w13_weight = torch.randn(4, 16, 128, generator=generator)
    w2_weight = torch.randn(4, 128, 8, generator=generator)
    packed_w13, packed_w2 = backend.prepare_weights(w13_weight, w2_weight)

    backend.forward(
        torch.randn(1, 128, generator=generator),
        torch.tensor([[0, 1]], dtype=torch.int64),
        torch.tensor([[0.25, 0.75]], dtype=torch.float32),
        packed_w13,
        packed_w2,
    )

    traces = metrics.snapshot()["worker_traces"]
    assert len(traces) == 1
    rows = traces[0]["rows"]
    assert len(rows) == 4
    assert all(len(row) == 26 for row in rows)
    assert {row[2] for row in rows}.issubset(set(cpu_ids))
    assert all(
        row[3] <= row[4] <= row[5] <= row[6] <= row[7] <= row[11]
        for row in rows
    )
    assert sum(row[8] >= 0 for row in rows) == 2
    assert sum(row[9] >= 0 for row in rows) == 1
    assert sum(row[12] >= 0 for row in rows) == 1
    assert all(row[13] > 0 for row in rows)
    assert all(
        row[14] <= row[15] <= row[16] <= row[17] <= row[18] <= row[19]
        for row in rows
    )
    assert all(row[20] <= row[22] and row[21] <= row[23] for row in rows)
    assert all(0 <= row[24] <= row[3] and row[25] in (0, 1) for row in rows)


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


def test_persistent_executor_repeated_submissions_do_not_lose_wakeup() -> None:
    cpu_ids, node_offsets, cpu_set = _available_test_cpus()
    backend = PackedNumaCpuMoEBackend(
        threads=len(cpu_ids), cpu_set=cpu_set
    )
    generator = torch.Generator().manual_seed(17817)
    weight13 = torch.randn(4, 16, 8, generator=generator)
    weight2 = torch.randn(4, 8, 8, generator=generator)
    packed13, packed2 = backend.prepare_weights(weight13, weight2)
    hidden_states = torch.randn(1, 8, generator=generator)
    topk_ids = torch.tensor([[0, 1]])
    topk_weights = torch.tensor([[0.25, 0.75]])
    anchor = torch.empty(0)
    before = torch.ops._C_ascend.cpu_moe_init_persistent_numa_executor(
        anchor, cpu_ids, node_offsets
    ).tolist()

    for _ in range(WAKEUP_STRESS_SUBMISSIONS):
        output = backend.forward(
            hidden_states, topk_ids, topk_weights, packed13, packed2
        )

    after = torch.ops._C_ascend.cpu_moe_init_persistent_numa_executor(
        anchor, cpu_ids, node_offsets
    ).tolist()
    assert torch.isfinite(output).all()
    assert after[3] == before[3] + WAKEUP_STRESS_SUBMISSIONS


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

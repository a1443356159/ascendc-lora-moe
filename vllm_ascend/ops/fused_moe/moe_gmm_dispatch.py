# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from __future__ import annotations

from dataclasses import dataclass

from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import AscendDeviceType

MOE_GMM_KERNEL_MODES = ("auto", "optimized", "legacy")
ALLGATHER_COMM_METHOD = "allgather"


@dataclass(frozen=True, slots=True)
class MoeGmmDispatchKey:
    """Static properties used to select cumulative MoE group metadata."""

    device_type: AscendDeviceType
    quant_type: QuantType
    ep_size: int
    dynamic_eplb: bool
    comm_method: str = ALLGATHER_COMM_METHOD


# Optimized mode may force entries whose operator contracts are supported.
# Auto promotion is separate and requires measured speedup of at least 5%.
_CUMULATIVE_GROUP_LIST_SUPPORTED_KEYS = frozenset(
    {
        MoeGmmDispatchKey(
            device_type=AscendDeviceType.A2,
            quant_type=QuantType.W8A8,
            ep_size=1,
            dynamic_eplb=False,
        )
    }
)

_CUMULATIVE_GROUP_LIST_AUTO_TABLE: frozenset[MoeGmmDispatchKey] = frozenset()


def supports_cumulative_group_list(key: MoeGmmDispatchKey) -> bool:
    return key in _CUMULATIVE_GROUP_LIST_SUPPORTED_KEYS


def select_group_list_type(mode: str, key: MoeGmmDispatchKey) -> int:
    """Return the group-list type selected once for an AllGather dispatcher.

    Type 0 is cumulative (prefix sums); type 1 contains per-expert counts.
    """

    if mode not in MOE_GMM_KERNEL_MODES:
        choices = ", ".join(MOE_GMM_KERNEL_MODES)
        raise ValueError(f"MoE GMM kernel mode must be one of {choices}, got {mode!r}")
    if mode == "legacy":
        return 1
    if mode == "optimized":
        if supports_cumulative_group_list(key):
            return 0
        raise ValueError(
            "VLLM_ASCEND_MOE_GMM_KERNEL=optimized is unsupported for "
            f"device={key.device_type.name}, quant={key.quant_type.value}, "
            f"ep_size={key.ep_size}, dynamic_eplb={key.dynamic_eplb}, "
            f"comm_method={key.comm_method}"
        )
    return 0 if key in _CUMULATIVE_GROUP_LIST_AUTO_TABLE else 1


__all__ = [
    "ALLGATHER_COMM_METHOD",
    "MOE_GMM_KERNEL_MODES",
    "MoeGmmDispatchKey",
    "select_group_list_type",
    "supports_cumulative_group_list",
]

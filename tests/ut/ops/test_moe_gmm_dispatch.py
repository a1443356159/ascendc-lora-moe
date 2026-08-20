# SPDX-License-Identifier: Apache-2.0

import pytest

from vllm_ascend import envs
from vllm_ascend.ops.fused_moe.moe_gmm_dispatch import (
    MoeGmmDispatchKey,
    select_group_list_type,
    supports_cumulative_group_list,
)
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import AscendDeviceType


def _key(**overrides) -> MoeGmmDispatchKey:
    values = {
        "device_type": AscendDeviceType.A2,
        "quant_type": QuantType.W8A8,
        "ep_size": 1,
        "dynamic_eplb": False,
    }
    values.update(overrides)
    return MoeGmmDispatchKey(**values)


def test_initial_auto_table_supports_single_card_a2_w8a8():
    key = _key()
    assert supports_cumulative_group_list(key)
    assert select_group_list_type("auto", key) == 1
    assert select_group_list_type("optimized", key) == 0


def test_env_defaults_to_legacy(monkeypatch):
    monkeypatch.delenv("VLLM_ASCEND_MOE_GMM_KERNEL", raising=False)
    assert envs.VLLM_ASCEND_MOE_GMM_KERNEL == "legacy"


def test_env_rejects_invalid_mode(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_MOE_GMM_KERNEL", "invalid")
    with pytest.raises(ValueError, match="must be one of"):
        _ = envs.VLLM_ASCEND_MOE_GMM_KERNEL


@pytest.mark.parametrize(
    "overrides",
    [
        {"device_type": AscendDeviceType.A3},
        {"quant_type": QuantType.NONE},
        {"ep_size": 2},
        {"dynamic_eplb": True},
        {"comm_method": "mc2"},
    ],
)
def test_auto_falls_back_for_unsupported_entries(overrides):
    assert select_group_list_type("auto", _key(**overrides)) == 1


def test_legacy_always_uses_count_metadata():
    assert select_group_list_type("legacy", _key()) == 1
    assert select_group_list_type("legacy", _key(dynamic_eplb=True)) == 1


def test_optimized_rejects_unsupported_entry():
    with pytest.raises(ValueError, match="optimized is unsupported"):
        select_group_list_type("optimized", _key(ep_size=2))


def test_invalid_mode_is_rejected():
    with pytest.raises(ValueError, match="must be one of"):
        select_group_list_type("invalid", _key())

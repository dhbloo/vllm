# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    mxfp4_round_up_hidden_size_and_intermediate_size,
)
from vllm.models.kimi_k3.nvidia.model import (
    _get_min_moe_intermediate_per_partition,
)


def test_k3_tp16_marlin_keeps_native_192_width():
    config = SimpleNamespace(hidden_act="situ")
    vllm_config = SimpleNamespace(kernel_config=SimpleNamespace(moe_backend="marlin"))

    minimum = _get_min_moe_intermediate_per_partition(
        config, vllm_config, tp_size=16, moe_intermediate_size=3072
    )
    rounded = mxfp4_round_up_hidden_size_and_intermediate_size(
        Mxfp4MoeBackend.MARLIN,
        hidden_size=7168,
        intermediate_size=3072 // 16,
        activation=MoEActivation.SITU,
    )

    assert minimum == 192
    assert rounded == (7168, 192)


def test_marlin_rounding_stays_generic_outside_k3_tp16_situ():
    assert mxfp4_round_up_hidden_size_and_intermediate_size(
        Mxfp4MoeBackend.MARLIN,
        hidden_size=7168,
        intermediate_size=192,
        activation=MoEActivation.SILU,
    ) == (7168, 256)

    config = SimpleNamespace(hidden_act="situ")
    vllm_config = SimpleNamespace(kernel_config=SimpleNamespace(moe_backend="marlin"))
    assert (
        _get_min_moe_intermediate_per_partition(
            config, vllm_config, tp_size=8, moe_intermediate_size=3072
        )
        == 256
    )


def test_explicit_k3_moe_partition_minimum_wins():
    config = SimpleNamespace(hidden_act="situ", min_moe_intermediate_per_partition=320)
    vllm_config = SimpleNamespace(kernel_config=SimpleNamespace(moe_backend="marlin"))

    assert (
        _get_min_moe_intermediate_per_partition(
            config, vllm_config, tp_size=16, moe_intermediate_size=3072
        )
        == 320
    )

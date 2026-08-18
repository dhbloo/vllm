# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Test modular OAI Triton MoE
"""

from __future__ import annotations

import pytest
import torch

from tests.utils import wait_for_gpu_memory_to_clear
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.utils.import_utils import has_triton_kernels

if not has_triton_kernels():
    pytest.skip(
        "triton_kernels not found, skipping all related tests",
        allow_module_level=True,
    )

from triton_kernels.matmul_ogs import FlexCtx, PrecisionConfig
from triton_kernels.numerics import InFlexData
from triton_kernels.numerics_details.mxfp import downcast_to_mxfp, upcast_from_mxfp
from triton_kernels.tensor import FP4, convert_layout, wrap_torch_tensor
from triton_kernels.tensor_details import layout
from triton_kernels.testing import assert_close

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe.all2all_utils import (
    maybe_make_prepare_finalize,
)
from vllm.model_executor.layers.fused_moe.config import mxfp4_w4a16_moe_quant_config
from vllm.model_executor.layers.fused_moe.experts.gpt_oss_triton_kernels_moe import (
    OAITritonExperts,
    UnfusedOAITritonExperts,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernel
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

from .utils import make_dummy_moe_config, shuffle_weight

MNK = [
    (1, 512, 384),
    (1, 2880, 2880),
    (2, 512, 384),
    (2, 2880, 2880),
    (16, 2880, 2880),
]


def deepseek_v4_flash_moe_topology():
    """MoE sizes for the DeepSeek-V4-Flash`.
    Default weights from: ``deepseek-ai/DeepSeek-V4-Flash`.
    ``moe_intermediate_size``, ``n_routed_experts``, and ``num_experts_per_tok``.
    """
    defaults = {
        "hidden_size": 4096,
        "moe_intermediate_size": 2048,
        "n_routed_experts": 256,
        "num_experts_per_tok": 6,
    }

    return defaults


def scaled_deepseek_v4_flash_problem(
    *,
    dim_scale: int = 8,
    expert_scale: int = 8,
):
    """Smaller K/N/E for kernel tests; keeps production top_k and K:N ratio (~2:1)."""
    t = deepseek_v4_flash_moe_topology()
    k = max(128, t["hidden_size"] // dim_scale)
    n = max(64, t["moe_intermediate_size"] // dim_scale)
    num_experts = max(t["num_experts_per_tok"], t["n_routed_experts"] // expert_scale)
    topk = t["num_experts_per_tok"]
    return k, n, num_experts, topk


def unshuffle_weight(w: torch.Tensor):
    first = w[..., ::2]
    second = w[..., 1::2]
    return torch.concat((first, second), dim=-1)


def make_weights(dtype, k, n, e, strided_w2: bool = False):
    w1 = torch.randn((e, k, 2 * n), dtype=dtype, device="cuda")
    w1_bias = torch.randn((e, 2 * n), dtype=dtype, device="cuda")

    w2 = torch.randn((e, n, k), dtype=dtype, device="cuda")
    w2_bias = torch.randn((e, k), dtype=dtype, device="cuda")

    w1_tri = w1.clone()
    w2_tri = w2.clone()

    w1_bias_tri = w1_bias.clone()
    w2_bias_tri = w2_bias.clone()
    w1_bias_tri = w1_bias_tri.to(torch.float32)
    w2_bias_tri = w2_bias_tri.to(torch.float32)

    # shuffle weights
    w1_tri = shuffle_weight(w1_tri)
    w1_bias_tri = shuffle_weight(w1_bias_tri)

    # quant triton_weights
    w1_tri, w1_scale_tri = downcast_to_mxfp(w1_tri, torch.uint8, axis=1)
    w1 = upcast_from_mxfp(w1_tri, w1_scale_tri, dtype, axis=1)
    w1 = unshuffle_weight(w1)

    w2_tri, w2_scale_tri = downcast_to_mxfp(w2_tri, torch.uint8, axis=1)
    w2 = upcast_from_mxfp(w2_tri, w2_scale_tri, dtype, axis=1)

    num_warps = 8
    w1_layout, w1_layout_opts = layout.make_default_matmul_mxfp4_w_layout(mx_axis=1)
    w1_scale_layout, w1_scale_layout_opts = (
        layout.make_default_matmul_mxfp4_w_scale_layout(mx_axis=1, num_warps=num_warps)
    )
    if strided_w2:
        w2_layout, w2_layout_opts = layout.StridedLayout, {}
        w2_scale_layout, w2_scale_layout_opts = layout.StridedLayout, {}
    else:
        w2_layout, w2_layout_opts = w1_layout, w1_layout_opts
        w2_scale_layout, w2_scale_layout_opts = w1_scale_layout, w1_scale_layout_opts

    w1_tri = convert_layout(wrap_torch_tensor(w1_tri, FP4), w1_layout, **w1_layout_opts)
    w1_scale_tri = convert_layout(
        wrap_torch_tensor(w1_scale_tri),
        w1_scale_layout,
        **w1_scale_layout_opts,
    )

    w2_tri = convert_layout(wrap_torch_tensor(w2_tri, FP4), w2_layout, **w2_layout_opts)
    w2_scale_tri = convert_layout(
        wrap_torch_tensor(w2_scale_tri),
        w2_scale_layout,
        **w2_scale_layout_opts,
    )

    w1_precision_config = PrecisionConfig(
        weight_scale=w1_scale_tri, flex_ctx=FlexCtx(rhs_data=InFlexData())
    )
    w2_precision_config = PrecisionConfig(
        weight_scale=w2_scale_tri, flex_ctx=FlexCtx(rhs_data=InFlexData())
    )

    return (
        w1,
        w2,
        w1_bias,
        w2_bias,
        w1_tri,
        w2_tri,
        w1_bias_tri,
        w2_bias_tri,
        w1_precision_config,
        w2_precision_config,
    )


def swiglu(x, alpha: float = 1.702, limit: float = 1.0):
    # Note we add an extra bias of 1 to the linear layer
    x_glu, x_linear = torch.chunk(x, 2, dim=-1)
    if limit is not None:
        x_glu = x_glu.clamp(max=limit)
    out_glu = x_glu * torch.sigmoid(alpha * x_glu)
    if limit is not None:
        x_linear = x_linear.clamp(min=-limit, max=limit)
    return out_glu * (x_linear + 1)


def situ(x, beta: float, linear_beta: float):
    gate, up = torch.chunk(x.float(), 2, dim=-1)
    gate = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    up = linear_beta * torch.tanh(up / linear_beta)
    return (gate * up).to(x.dtype)


def torch_moe_impl(
    hidden_states: torch.Tensor,  # (M, K)
    w1: torch.Tensor,  # (E, K, 2N)
    w2: torch.Tensor,  # (E, N, K)
    w1_bias: torch.Tensor | None,  # (E, 2N)
    w2_bias: torch.Tensor | None,  # (E, K)
    topk_weights: torch.Tensor,  # (M, topk)
    topk_ids: torch.Tensor,  # (M, topk)
    activation: MoEActivation = MoEActivation.SWIGLUOAI,
    situ_beta: float = 4.0,
    situ_linear_beta: float = 25.0,
):
    w1 = w1[topk_ids, ...]
    if w1_bias is not None:
        w1_bias = w1_bias[topk_ids, ...]
    hidden_states = torch.einsum("bekc,bk->bec", w1, hidden_states)
    if w1_bias is not None:
        hidden_states = hidden_states + w1_bias
    if activation == MoEActivation.SWIGLUOAI:
        hidden_states = swiglu(hidden_states, limit=7)
    elif activation == MoEActivation.SITU:
        hidden_states = situ(hidden_states, situ_beta, situ_linear_beta)
    else:
        raise ValueError(f"Unsupported activation: {activation}")

    w2 = w2[topk_ids, ...]
    if w2_bias is not None:
        w2_bias = w2_bias[topk_ids, ...]
    hidden_states = torch.einsum("bekc,bek->bec", w2, hidden_states)
    if w2_bias is not None:
        hidden_states = hidden_states + w2_bias

    # Weighted sum of experts
    hidden_states = torch.einsum("bec,be->bc", hidden_states, topk_weights)
    return hidden_states


def oai_triton_moe_impl(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: PrecisionConfig,
    w2_scale: PrecisionConfig,
    w1_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
    num_experts: int,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    unfused: bool = False,
    activation: MoEActivation = MoEActivation.SWIGLUOAI,
    situ_beta: float = 4.0,
    situ_linear_beta: float = 25.0,
) -> torch.Tensor:
    quant_config = mxfp4_w4a16_moe_quant_config(
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
    )
    moe_config = make_dummy_moe_config(activation=activation)
    moe_config.activation_situ_beta = situ_beta
    moe_config.activation_situ_linear_beta = situ_linear_beta

    if unfused:
        fused_experts = UnfusedOAITritonExperts(moe_config, quant_config)
    else:
        fused_experts = OAITritonExperts(moe_config, quant_config)

    mk = FusedMoEKernel(
        maybe_make_prepare_finalize(
            moe=moe_config,
            quant_config=quant_config,
            allow_new_interface=True,
            use_monolithic=False,
        ),
        fused_experts,
    )

    return mk.apply(
        hidden_states=x,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=activation,
        global_num_experts=num_experts,
        expert_map=None,
        apply_router_weight_on_input=False,
    )


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="This test is skipped on non-CUDA platform."
)
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("m,n,k", MNK)
@pytest.mark.parametrize("num_experts", [32, 128])
@pytest.mark.parametrize("topk", [4])
@pytest.mark.parametrize("unfused", [True, False])
def test_oai_triton_moe(
    dtype: torch.dtype,
    m: int,
    n: int,
    k: int,
    num_experts: int,
    topk: int,
    unfused: bool,
    workspace_init,
):
    wait_for_gpu_memory_to_clear(devices=[0], threshold_ratio=0.1)
    set_random_seed(0)
    (
        w1,
        w2,
        w1_bias,
        w2_bias,
        w1_tri,
        w2_tri,
        w1_bias_tri,
        w2_bias_tri,
        w1_precision_config,
        w2_precision_config,
    ) = make_weights(dtype, k, n, num_experts)

    x = torch.randn((m, k), dtype=dtype, device="cuda")
    router_logits = torch.randn(m, num_experts, device="cuda", dtype=dtype)
    topk_weights, topk_ids = torch.topk(router_logits, k=topk, dim=-1, sorted=True)
    topk_weights = torch.nn.functional.softmax(topk_weights, dim=-1)

    with set_current_vllm_config(VllmConfig()):
        out_ref = torch_moe_impl(x, w1, w2, w1_bias, w2_bias, topk_weights, topk_ids)

        out = oai_triton_moe_impl(
            x,
            w1_tri,
            w2_tri,
            w1_precision_config,
            w2_precision_config,
            w1_bias_tri,
            w2_bias_tri,
            num_experts,
            topk_weights,
            topk_ids,
            unfused,
        )

    assert_close(ref=out_ref, tri=out, maxtol=0.025, rmstol=0.005)


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="This test is skipped on non-CUDA platform."
)
@pytest.mark.parametrize("m,k,topk", [(1, 512, 4), (16, 512, 4), (16, 3584, 16)])
def test_oai_triton_moe_situ(m: int, k: int, topk: int, workspace_init):
    wait_for_gpu_memory_to_clear(devices=[0], threshold_ratio=0.1)
    set_random_seed(0)
    dtype = torch.bfloat16
    n, num_experts = 192, 32
    situ_beta, situ_linear_beta = 4.0, 25.0
    (
        w1,
        w2,
        _w1_bias,
        _w2_bias,
        w1_tri,
        w2_tri,
        _w1_bias_tri,
        _w2_bias_tri,
        w1_precision_config,
        w2_precision_config,
    ) = make_weights(dtype, k, n, num_experts)

    x = torch.randn((m, k), dtype=dtype, device="cuda")
    router_logits = torch.randn(m, num_experts, device="cuda", dtype=dtype)
    topk_weights, topk_ids = torch.topk(router_logits, k=topk, dim=-1, sorted=True)
    topk_weights = torch.nn.functional.softmax(topk_weights, dim=-1)

    with set_current_vllm_config(VllmConfig()):
        out_ref = torch_moe_impl(
            x,
            w1,
            w2,
            None,
            None,
            topk_weights,
            topk_ids,
            activation=MoEActivation.SITU,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
        )
        out = oai_triton_moe_impl(
            x,
            w1_tri,
            w2_tri,
            w1_precision_config,
            w2_precision_config,
            None,
            None,
            num_experts,
            topk_weights,
            topk_ids,
            activation=MoEActivation.SITU,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
        )

    assert_close(ref=out_ref, tri=out, maxtol=0.025, rmstol=0.005)


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="This test is skipped on non-CUDA platform."
)
def test_unfused_oai_triton_experts_apply_direct_deepseek_v4_topology(workspace_init):
    """Exercise ``UnfusedOAITritonExperts.apply`` with explicit workspaces.

    Same MoE topology as ``launch_dsv4.sh`` / DeepSeek-V4-Flash ``config.json``,
    with linear dimensions and expert count scaled down for test GPU memory.
    """
    wait_for_gpu_memory_to_clear(devices=[0], threshold_ratio=0.1)
    set_random_seed(0)

    k, n, num_experts, topk = scaled_deepseek_v4_flash_problem()
    m = 7
    dtype = torch.bfloat16

    (
        w1,
        w2,
        w1_bias,
        w2_bias,
        w1_tri,
        w2_tri,
        w1_bias_tri,
        w2_bias_tri,
        w1_precision_config,
        w2_precision_config,
    ) = make_weights(dtype, k, n, num_experts)

    x = torch.randn((m, k), dtype=dtype, device="cuda")
    router_logits = torch.randn(m, num_experts, device="cuda", dtype=dtype)
    topk_weights, topk_ids = torch.topk(router_logits, k=topk, dim=-1, sorted=True)
    topk_weights = torch.nn.functional.softmax(topk_weights, dim=-1)

    quant_config = mxfp4_w4a16_moe_quant_config(
        w1_bias=w1_bias_tri,
        w2_bias=w2_bias_tri,
        w1_scale=w1_precision_config,
        w2_scale=w2_precision_config,
    )
    moe_config = make_dummy_moe_config(
        num_experts=num_experts,
        experts_per_token=topk,
        hidden_dim=k,
        intermediate_size=n,
    )
    experts = UnfusedOAITritonExperts(moe_config, quant_config)

    if not UnfusedOAITritonExperts._supports_current_device():
        pytest.skip("UnfusedOAITritonExperts does not support this device")

    _, _, N, K, top_k = experts.moe_problem_size(x, w1_tri, w2_tri, topk_ids)
    assert top_k == topk
    ws13_shape, ws2_shape, out_shape = experts.workspace_shapes(
        m,
        N,
        K,
        topk,
        num_experts,
        num_experts,
        None,
        MoEActivation.SWIGLUOAI,
    )
    workspace13 = torch.empty(ws13_shape, dtype=dtype, device="cuda")
    workspace2 = torch.empty(ws2_shape, dtype=dtype, device="cuda")
    output = torch.empty(out_shape, dtype=dtype, device="cuda")

    with set_current_vllm_config(VllmConfig()):
        out_ref = torch_moe_impl(x, w1, w2, w1_bias, w2_bias, topk_weights, topk_ids)
        experts.apply(
            output=output,
            hidden_states=x,
            w1=w1_tri,
            w2=w2_tri,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SWIGLUOAI,
            global_num_experts=num_experts,
            expert_map=None,
            a1q_scale=None,
            a2_scale=None,
            workspace13=workspace13,
            workspace2=workspace2,
            expert_tokens_meta=None,
            apply_router_weight_on_input=False,
        )

    assert_close(ref=out_ref, tri=output, maxtol=0.025, rmstol=0.005)

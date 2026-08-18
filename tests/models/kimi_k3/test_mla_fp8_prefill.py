# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

import vllm.models.kimi_k3.nvidia.mla as kimi_mla
from vllm.models.kimi_k3.nvidia.mla import MultiHeadLatentAttention
from vllm.platforms import current_platform


@pytest.mark.parametrize(
    ("prefill_dtype", "expected_attention_dtype"),
    [
        (torch.bfloat16, torch.bfloat16),
        (current_platform.fp8_dtype(), current_platform.fp8_dtype()),
    ],
)
def test_fp8_cache_prefill_uses_backend_query_dtype(
    monkeypatch: pytest.MonkeyPatch,
    prefill_dtype: torch.dtype,
    expected_attention_dtype: torch.dtype,
) -> None:
    num_tokens = 2
    num_heads = 2
    nope_dim = 4
    rope_dim = 2
    value_dim = 3

    q = torch.randn(num_tokens, num_heads, nope_dim + rope_dim, dtype=torch.bfloat16)
    k_nope = torch.randn(num_tokens, num_heads, nope_dim, dtype=torch.bfloat16)
    value = torch.randn(num_tokens, num_heads, value_dim, dtype=torch.bfloat16)
    projection = torch.cat((k_nope, value), dim=-1).flatten(start_dim=1)
    k_pe = torch.randn(num_tokens, rope_dim, dtype=torch.bfloat16)
    captured: dict[str, torch.Tensor] = {}

    def fake_fused_insert(
        q: torch.Tensor,
        k_nope: torch.Tensor,
        k_pe: torch.Tensor,
        kv_c_normed: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        *args,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del kv_c_normed, kv_cache, slot_mapping, args
        full_k = torch.cat((k_nope, k_pe[:, None, :].expand(-1, num_heads, -1)), dim=-1)
        fp8_dtype = current_platform.fp8_dtype()
        return q.to(fp8_dtype), full_k.to(fp8_dtype), value.to(fp8_dtype)

    class PrefillBackend:
        @staticmethod
        def supports_out() -> bool:
            return False

        @staticmethod
        def run_prefill_new_tokens(*, q, k, v, return_softmax_lse, out):
            assert not return_softmax_lse
            assert out is None
            captured.update(q=q, k=k, v=v)
            return torch.zeros(num_tokens, num_heads, value_dim, dtype=torch.bfloat16)

    monkeypatch.setattr(
        kimi_mla, "fused_mla_qkv_quant_kv_cache_fp8_insert", fake_fused_insert
    )
    layer = SimpleNamespace(
        kv_cache_dtype="fp8",
        kv_cache=torch.zeros(1, 1, 8, dtype=current_platform.fp8_dtype()),
        kv_b_proj=lambda _: (projection,),
        num_local_heads=num_heads,
        qk_nope_head_dim=nope_dim,
        v_head_dim=value_dim,
        _one_scale=torch.ones(1),
        _k_scale_inv=torch.ones(1),
    )
    metadata = SimpleNamespace(
        prefill=SimpleNamespace(
            chunked_context=None,
            q_data_type=prefill_dtype,
            prefill_backend=PrefillBackend(),
        )
    )
    output = torch.empty(num_tokens, num_heads * value_dim, dtype=torch.bfloat16)

    MultiHeadLatentAttention._forward_prefill_fused(
        layer,
        q,
        torch.randn(num_tokens, 8, dtype=torch.bfloat16),
        k_pe,
        None,
        None,
        torch.arange(num_tokens),
        metadata,
        output,
    )

    assert captured["q"].dtype == expected_attention_dtype
    assert captured["k"].dtype == expected_attention_dtype
    assert captured["v"].dtype == expected_attention_dtype

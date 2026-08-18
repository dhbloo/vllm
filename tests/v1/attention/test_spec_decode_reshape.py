# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.v1.attention.backends.utils import reshape_attn_lse_for_spec_decode


def test_reshape_attn_lse_for_multitoken_spec_decode():
    # FlashMLA returns [batch, heads, speculative_sequence]. The flattened
    # token order must match output.view(batch * sequence, heads, head_dim).
    lse = torch.arange(2 * 3 * 4).view(2, 3, 4)

    actual = reshape_attn_lse_for_spec_decode(lse)
    expected = lse.permute(0, 2, 1).reshape(8, 3)

    assert actual.shape == (8, 3)
    assert actual.is_contiguous()
    assert torch.equal(actual, expected)


def test_reshape_attn_lse_keeps_flat_decode_layout():
    lse = torch.arange(12).view(4, 3)
    assert reshape_attn_lse_for_spec_decode(lse) is lse

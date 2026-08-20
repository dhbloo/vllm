# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import torch.nn as nn

from vllm.model_executor.models import qwen3_dflash


def test_qwen3_dflash_uses_global_target_layer_offset(monkeypatch):
    """Draft attention names must not overlap target layers under PP."""
    captured = {}

    class FakeModel(nn.Module):
        def __init__(self, *, start_layer_id, **kwargs):
            super().__init__()
            captured["start_layer_id"] = start_layer_id

    class FakeHead(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

    monkeypatch.setattr(qwen3_dflash, "DFlashQwen3Model", FakeModel)
    monkeypatch.setattr(qwen3_dflash, "ParallelLMHead", FakeHead)
    monkeypatch.setattr(qwen3_dflash, "LogitsProcessor", lambda *args, **kwargs: None)

    draft_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            draft_vocab_size=None,
            vocab_size=163840,
            hidden_size=7168,
            logit_scale=1.0,
        )
    )
    target_model_config = SimpleNamespace(
        get_total_num_hidden_layers=lambda: 93,
        get_num_layers=lambda _: 47,
        get_vocab_size=lambda: 163840,
    )
    vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(draft_model_config=draft_config),
        model_config=target_model_config,
        parallel_config=SimpleNamespace(pipeline_parallel_size=2),
    )

    qwen3_dflash.DFlashQwen3ForCausalLM(vllm_config=vllm_config)

    assert captured["start_layer_id"] == 93

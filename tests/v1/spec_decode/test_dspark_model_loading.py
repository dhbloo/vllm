# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest

from vllm.v1.worker.gpu.spec_decode.dspark import utils as dspark_utils

pytestmark = pytest.mark.cpu_test


def test_dspark_loader_restores_draft_quant_config(monkeypatch):
    draft_quant_config = object()
    captured = {}

    def fake_replace(config, **updates):
        values = vars(config).copy()
        values.update(updates)
        return SimpleNamespace(**values)

    draft_model = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=None),
        lm_head=None,
    )

    def fake_get_model(*, vllm_config, model_config):
        captured["quant_config"] = vllm_config.quant_config
        captured["model_config"] = model_config
        return draft_model

    monkeypatch.setattr(dspark_utils, "replace", fake_replace)
    monkeypatch.setattr(dspark_utils, "get_model", fake_get_model)
    monkeypatch.setattr(
        dspark_utils, "get_draft_quant_config", lambda _: draft_quant_config
    )
    monkeypatch.setattr(
        "vllm.model_executor.models.qwen3_dflash.dflash_has_any_non_causal",
        lambda _: False,
    )

    draft_model_config = SimpleNamespace(hf_config=SimpleNamespace())
    vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            draft_model_config=draft_model_config,
            attention_backend=None,
            kv_cache_dtype=None,
        ),
        attention_config=SimpleNamespace(backend="FLASHMLA"),
        cache_config=SimpleNamespace(),
        quant_config=object(),
    )
    target_model = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=None),
        lm_head=None,
    )

    assert dspark_utils.load_dspark_model(target_model, vllm_config) is draft_model
    assert captured == {
        "quant_config": draft_quant_config,
        "model_config": draft_model_config,
    }

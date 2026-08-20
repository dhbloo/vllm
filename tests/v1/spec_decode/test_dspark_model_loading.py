# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch.nn as nn

from vllm.model_executor.models import qwen3_dspark
from vllm.v1.worker.gpu.spec_decode.dspark import utils as dspark_utils
from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils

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
        captured["attention_backend"] = vllm_config.attention_config.backend
        captured["cache_dtype"] = vllm_config.cache_config.cache_dtype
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
    monkeypatch.setattr(
        eagle_utils,
        "get_pp_group",
        lambda: SimpleNamespace(world_size=1),
    )

    draft_model_config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="qwen3"), use_mla=False
    )
    vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            draft_model_config=draft_model_config,
            attention_backend=None,
            kv_cache_dtype=None,
        ),
        attention_config=SimpleNamespace(backend="FLASHMLA"),
        cache_config=SimpleNamespace(cache_dtype="fp8_ds_mla"),
        quant_config=object(),
    )
    target_model = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=object()),
        lm_head=None,
    )

    assert dspark_utils.load_dspark_model(target_model, vllm_config) is draft_model
    assert captured == {
        "quant_config": draft_quant_config,
        "model_config": draft_model_config,
        "attention_backend": None,
        "cache_dtype": "auto",
    }


def test_dspark_backend_resolution():
    target_backend = SimpleNamespace(name="FLASHMLA")
    explicit_backend = SimpleNamespace(name="FLASH_ATTN")
    qwen3_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3"))
    deepseek_config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="deepseek_v4")
    )

    assert (
        dspark_utils._resolve_dspark_attention_backend(
            qwen3_config, None, target_backend
        )
        is None
    )
    assert (
        dspark_utils._resolve_dspark_attention_backend(
            deepseek_config, None, target_backend
        )
        is target_backend
    )
    assert (
        dspark_utils._resolve_dspark_attention_backend(
            qwen3_config, explicit_backend, target_backend
        )
        is explicit_backend
    )


def test_dspark_cache_resolution_preserves_explicit_dtype(monkeypatch):
    monkeypatch.setattr(
        dspark_utils,
        "replace",
        lambda config, **updates: SimpleNamespace(**(vars(config) | updates)),
    )
    target_cache_config = SimpleNamespace(cache_dtype="fp8_ds_mla")
    qwen3_config = SimpleNamespace(use_mla=False)

    resolved = dspark_utils._resolve_dspark_cache_config(
        target_cache_config, qwen3_config, "fp8_ds_mla"
    )

    assert resolved.cache_dtype == "fp8_ds_mla"


def test_qwen3_dspark_uses_global_target_layer_offset(monkeypatch):
    captured = {}

    class FakeModel(nn.Module):
        def __init__(self, *, start_layer_id, **kwargs):
            super().__init__()
            captured["start_layer_id"] = start_layer_id

    class FakeHead(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

    monkeypatch.setattr(qwen3_dspark, "Qwen3DSparkModel", FakeModel)
    monkeypatch.setattr(qwen3_dspark, "ParallelLMHead", FakeHead)
    monkeypatch.setattr(qwen3_dspark, "LogitsProcessor", lambda *args, **kwargs: None)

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

    qwen3_dspark.Qwen3DSparkForCausalLM(vllm_config=vllm_config)

    assert captured["start_layer_id"] == 93

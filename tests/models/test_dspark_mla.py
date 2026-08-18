# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.models import qwen3_dspark
from vllm.model_executor.models.qwen3_dspark import DSparkMarkovHead
from vllm.model_executor.models.registry import ModelRegistry
from vllm.models.kimi_k3.nvidia import dspark_mla
from vllm.models.kimi_k3.nvidia.dspark_mla import K3DSparkForCausalLM, K3DSparkModel
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator


def test_dspark_mla_uses_compile_free_model_entrypoint():
    assert ModelRegistry._try_load_model_cls("K3DSparkModel") is K3DSparkForCausalLM
    assert not issubclass(K3DSparkModel, TorchCompileWithNoGuardsWrapper)


@pytest.mark.parametrize(
    ("checkpoint_name", "runtime_name", "shard_id"),
    [
        (
            "layers.0.self_attn.q_a_proj.weight",
            "model.layers.0.self_attn.fused_qkv_a_proj.weight",
            0,
        ),
        (
            "layers.0.self_attn.kv_a_proj_with_mqa.weight",
            "model.layers.0.self_attn.fused_qkv_a_proj.weight",
            1,
        ),
        (
            "layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.gate_up_proj.weight",
            0,
        ),
        (
            "layers.0.mlp.up_proj.weight",
            "model.layers.0.mlp.gate_up_proj.weight",
            1,
        ),
        ("context_proj.weight", "model.context_proj.weight", None),
    ],
)
def test_dspark_mla_checkpoint_weight_mapping(checkpoint_name, runtime_name, shard_id):
    assert K3DSparkForCausalLM.hf_to_vllm_mapper._map_name_with_shard(
        checkpoint_name
    ) == (runtime_name, shard_id)


def test_dspark_mla_shares_frozen_target_weights_and_skips_training_head():
    assert not K3DSparkForCausalLM.has_own_embed_tokens
    assert not K3DSparkForCausalLM.has_own_lm_head
    assert set(K3DSparkForCausalLM.checkpoint_skip_substrs) == {
        "confidence_head",
        "embed_tokens",
        "lm_head",
    }


@pytest.mark.cpu_test
def test_dspark_markov_head_is_replicated(
    monkeypatch: pytest.MonkeyPatch,
):
    from vllm.model_executor.layers import logits_processor, vocab_parallel_embedding

    monkeypatch.setattr(
        vocab_parallel_embedding, "get_tensor_model_parallel_rank", lambda: 3
    )
    monkeypatch.setattr(
        vocab_parallel_embedding,
        "get_tensor_model_parallel_world_size",
        lambda: 8,
    )
    monkeypatch.setattr(
        logits_processor,
        "get_current_vllm_config",
        lambda: SimpleNamespace(model_config=None),
    )

    head = DSparkMarkovHead(128, 128, 8, prefix="markov_head")
    assert head.markov_w2.tp_size == 1
    assert head.markov_w1.weight.shape == (128, 8)
    assert head.markov_w2.weight.shape == (128, 8)

    def fail_collective(*args, **kwargs):
        raise AssertionError("replicated Markov head must not invoke TP collectives")

    monkeypatch.setattr(
        vocab_parallel_embedding,
        "tensor_model_parallel_all_reduce",
        fail_collective,
    )
    logits_processor = LogitsProcessor(128)
    monkeypatch.setattr(logits_processor, "_gather_logits", fail_collective)

    markov_embed = head.embed(torch.tensor([1, 2]))
    bias = head.bias(markov_embed, logits_processor)
    assert markov_embed.shape == (2, 8)
    assert bias.shape == (2, 128)


@pytest.mark.cpu_test
def test_dspark_markov_head_fuses_projection_and_bias_add_in_place(
    monkeypatch: pytest.MonkeyPatch,
):
    from vllm.model_executor.layers import logits_processor

    monkeypatch.setattr(
        logits_processor,
        "get_current_vllm_config",
        lambda: SimpleNamespace(model_config=None),
    )
    monkeypatch.setattr(qwen3_dspark.current_platform, "is_cuda", lambda: True)

    head = DSparkMarkovHead(130, 130, 8, prefix="markov_head")
    with torch.no_grad():
        head.markov_w1.weight.normal_()
        head.markov_w2.weight.normal_()
    processor = LogitsProcessor(130)
    markov_embed = head.embed(torch.tensor([1, 2]))
    base_logits = torch.randn(2, 130)
    expected = base_logits + head.bias(markov_embed, processor)
    base_logits_ptr = base_logits.data_ptr()

    actual = head.add_bias(base_logits, markov_embed, processor)

    assert actual.data_ptr() == base_logits_ptr
    torch.testing.assert_close(actual, expected)


@pytest.mark.cpu_test
@pytest.mark.parametrize("topk", [False, True])
def test_dspark_adaptive_confidence_preserves_step_major_pairing(topk: bool):
    class DummyModel:
        def __init__(self):
            self.confidence_inputs = None

        def compute_draft_logits(self, hidden: torch.Tensor) -> torch.Tensor:
            return torch.cat((hidden, hidden + 1, hidden + 2), dim=-1)

        def markov_embed(self, token_ids: torch.Tensor) -> torch.Tensor:
            return token_ids.float().unsqueeze(-1)

        def add_markov_bias(
            self, logits: torch.Tensor, markov_embed: torch.Tensor
        ) -> torch.Tensor:
            return logits

        def apply_markov_bias_gathered(
            self,
            markov_embed: torch.Tensor,
            logits: torch.Tensor,
            values: torch.Tensor,
            index: torch.Tensor,
        ) -> torch.Tensor:
            return logits.scatter(1, index, values)

        def compute_confidence(
            self, hidden: torch.Tensor, markov_embed: torch.Tensor
        ) -> torch.Tensor:
            self.confidence_inputs = (hidden.clone(), markov_embed.clone())
            return hidden.squeeze(-1) * 10 + markov_embed.squeeze(-1)

    num_reqs = 3
    n_spec = 2
    max_num_reqs = 4
    speculator = object.__new__(DSparkSpeculator)
    speculator._draft_topk = 2 if topk else None
    speculator.num_speculative_steps = n_spec
    speculator.max_num_reqs = max_num_reqs
    speculator.sample_indices = torch.tensor([0, 1, 2, 0, 3, 4, 5, 0])
    speculator.sample_idx_mapping = torch.zeros(num_reqs * n_spec, dtype=torch.int64)
    speculator.sample_pos = torch.ones(num_reqs * n_spec, dtype=torch.int64)
    speculator.enable_adaptive_verification = True
    speculator.input_buffers = SimpleNamespace(input_ids=torch.tensor([10, 20, 30]))
    speculator._anchor_idx = torch.arange(num_reqs)
    speculator.draft_tokens = torch.empty(max_num_reqs, n_spec, dtype=torch.int64)
    speculator.draft_token_confidence_probs = torch.empty(max_num_reqs, n_spec)
    speculator.model = DummyModel()
    speculator._sample_logits = lambda logits, idx_map, sample_pos, step: (
        torch.arange(num_reqs) + 100 + step * 10
    )
    head_hidden = torch.arange(num_reqs * n_spec, dtype=torch.float32).unsqueeze(-1)

    speculator._sample_sequential(num_reqs, head_hidden)

    hidden, markov_embed = speculator.model.confidence_inputs
    torch.testing.assert_close(hidden.squeeze(-1), torch.arange(6.0))
    torch.testing.assert_close(
        markov_embed.squeeze(-1),
        torch.tensor([10.0, 20.0, 30.0, 100.0, 101.0, 102.0]),
    )
    torch.testing.assert_close(
        speculator.draft_token_confidence_probs[:num_reqs],
        torch.tensor([[10.0, 130.0], [30.0, 141.0], [50.0, 152.0]]),
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("scale", "soft_cap", "noncontiguous"),
    [(1.0, 10.0, False), (0.75, None, False), (1.0, None, True)],
)
def test_dspark_markov_head_falls_back_when_inplace_is_not_safe(
    monkeypatch: pytest.MonkeyPatch,
    scale: float,
    soft_cap: float | None,
    noncontiguous: bool,
):
    from vllm.model_executor.layers import logits_processor

    monkeypatch.setattr(
        logits_processor,
        "get_current_vllm_config",
        lambda: SimpleNamespace(model_config=None),
    )
    monkeypatch.setattr(qwen3_dspark.current_platform, "is_cuda", lambda: True)

    head = DSparkMarkovHead(128, 128, 8, prefix="markov_head")
    with torch.no_grad():
        head.markov_w1.weight.normal_()
        head.markov_w2.weight.normal_()
    processor = LogitsProcessor(128, scale=scale, soft_cap=soft_cap)
    markov_embed = head.embed(torch.tensor([1, 2]))
    base_logits = torch.randn(128, 2).t() if noncontiguous else torch.randn(2, 128)
    original_base_logits = base_logits.clone()
    expected = base_logits + head.bias(markov_embed, processor)

    actual = head.add_bias(base_logits, markov_embed, processor)

    torch.testing.assert_close(base_logits, original_base_logits)
    torch.testing.assert_close(actual, expected)


@pytest.mark.cpu_test
def test_k3_dspark_uses_replicated_markov_head(monkeypatch: pytest.MonkeyPatch):
    markov_head_calls = []
    context_kv_proj_calls = []

    class DummyModule(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

    def make_markov_head(*args, **kwargs):
        markov_head_calls.append((args, kwargs))
        return DummyModule()

    def make_context_kv_proj(*args, **kwargs):
        context_kv_proj_calls.append((args, kwargs))
        return DummyModule()

    monkeypatch.setattr(dspark_mla, "get_draft_quant_config", lambda _: None)
    monkeypatch.setattr(dspark_mla, "ReplicatedLinear", DummyModule)
    monkeypatch.setattr(dspark_mla, "MergedColumnParallelLinear", make_context_kv_proj)
    monkeypatch.setattr(dspark_mla, "RMSNorm", DummyModule)
    monkeypatch.setattr(dspark_mla, "K3DSparkDecoderLayer", DummyModule)
    monkeypatch.setattr(dspark_mla, "DSparkMarkovHead", make_markov_head)

    config = SimpleNamespace(
        target_hidden_size=16,
        num_target_layers=2,
        hidden_size=8,
        kv_lora_rank=3,
        qk_rope_head_dim=1,
        rms_norm_eps=1e-6,
        num_hidden_layers=1,
        vocab_size=128,
        draft_vocab_size=128,
        markov_rank=4,
    )
    vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_config=config)
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16),
    )

    K3DSparkModel(vllm_config=vllm_config, start_layer_id=0, prefix="model")

    assert len(markov_head_calls) == 1
    assert context_kv_proj_calls == [
        (
            (8, [4]),
            {
                "bias": False,
                "return_bias": False,
                "quant_config": None,
                "prefix": "model.layers.0.self_attn.fused_qkv_a_proj",
                "disable_tp": True,
            },
        )
    ]


def test_context_kv_weights_are_loaded_as_merged_linear_shards():
    weights = [
        (
            "layers.0.self_attn.kv_a_proj_with_mqa.weight_packed",
            torch.arange(4),
        ),
        (
            "layers.1.self_attn.kv_a_proj_with_mqa.weight_scale",
            torch.tensor(0.5),
        ),
    ]

    duplicated = dspark_mla._duplicate_context_kv_weights(weights, 2)
    mapped = list(K3DSparkForCausalLM.hf_to_vllm_mapper.apply(duplicated))

    assert [name for name, _ in mapped] == [
        "model.layers.0.self_attn.fused_qkv_a_proj.weight_packed",
        "model.context_kv_proj.weight_packed",
        "model.layers.1.self_attn.fused_qkv_a_proj.weight_scale",
        "model.context_kv_proj.weight_scale",
    ]
    assert [weight.shard_id for _, weight in mapped] == [1, 0, 1, 1]
    assert mapped[0][1].data_ptr() == mapped[1][1].data_ptr()
    assert mapped[2][1].data_ptr() == mapped[3][1].data_ptr()

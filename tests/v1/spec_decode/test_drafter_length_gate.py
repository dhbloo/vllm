# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.v1.worker.gpu.model_runner import GPUModelRunner

pytestmark = pytest.mark.cpu_test


def _runner(*, draft_max_model_len: int, num_query_per_req: int = 4):
    return SimpleNamespace(
        speculator=SimpleNamespace(
            max_model_len=draft_max_model_len,
            num_query_per_req=num_query_per_req,
        ),
        speculative_config=SimpleNamespace(max_model_len=draft_max_model_len),
        num_speculative_steps=3,
        req_states=SimpleNamespace(
            max_seq_len=np.array([64, 120, 200], dtype=np.int32)
        ),
    )


def _input_batch(*, upper_bounds: list[int], idx_mapping: list[int]):
    return SimpleNamespace(
        num_reqs=len(upper_bounds),
        seq_lens_cpu_upper_bound=torch.tensor(upper_bounds, dtype=torch.int32),
        idx_mapping_np=np.array(idx_mapping, dtype=np.intp),
    )


def test_v2_drafter_length_gate_includes_query_window():
    runner = _runner(draft_max_model_len=128)
    fits = GPUModelRunner._input_fits_in_drafter

    assert fits(runner, _input_batch(upper_bounds=[124], idx_mapping=[0]))
    assert not fits(runner, _input_batch(upper_bounds=[125], idx_mapping=[0]))


def test_v2_drafter_length_gate_ignores_requested_maximum():
    """Gate on the live length, not on prompt_len + max_tokens.

    An unset max_tokens is clamped to the whole remaining context, so a
    requested ceiling always reaches max_model_len and can never leave room
    for the drafter query window. Gating on it disables speculation for every
    uncapped request from its first decode step.
    """
    runner = _runner(draft_max_model_len=128)
    batch = _input_batch(upper_bounds=[32, 48], idx_mapping=[0, 1])

    assert GPUModelRunner._input_fits_in_drafter(runner, batch)
    runner.req_states.max_seq_len[1] = 128
    assert GPUModelRunner._input_fits_in_drafter(runner, batch)


def test_v2_drafter_length_gate_rejects_empty_batch():
    runner = _runner(draft_max_model_len=128)
    batch = _input_batch(upper_bounds=[], idx_mapping=[])

    assert not GPUModelRunner._input_fits_in_drafter(runner, batch)

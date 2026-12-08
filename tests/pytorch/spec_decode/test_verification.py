# Copyright (c) OpenMMLab. All rights reserved.
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lmdeploy.messages import SpeculativeConfig
from lmdeploy.pytorch.compact_state import SSMStateCursor, SSMStateMetadata
from lmdeploy.pytorch.engine.logits_process import SamplingInputsDelta
from lmdeploy.pytorch.model_inputs import ModelInputsDelta
from lmdeploy.pytorch.spec_decode.verification import BatchVerificationPolicy, select_verification_inputs
from lmdeploy.pytorch.strategies.ar.model_inputs import merge_model_inputs
from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs, ARSpecExtraOutputs
from lmdeploy.pytorch.strategies.ar_spec.step_inputs import ARSpecStepInputs, _reindex_model_inputs_arspec
from lmdeploy.pytorch.strategies.base.model_inputs import make_dummy_inputs


@pytest.mark.parametrize('batch,expected', [(1, 3), (4, 3), (5, 2), (16, 2), (17, 1), (100, 1)])
def test_batch_policy_boundaries(batch, expected):
    policy = BatchVerificationPolicy(3, [(4, 3), (16, 2), (32, 1)])
    assert policy.select(batch) == expected
    assert policy.query_lengths == (4, 3, 2)


@pytest.mark.parametrize('buckets', [[], [[0, 1]], [[4, 0]], [[4, 4]], [[4, 2], [4, 1]],
                                     [[4, 2], [2, 1]], [[True, 1]], [[4]], [[4, 1.0]]])
def test_invalid_policy_rejected(buckets):
    with pytest.raises(ValueError):
        SpeculativeConfig('dspark', num_speculative_tokens=3, verification_batch_sizes=buckets)


def test_method_gate():
    with pytest.raises(ValueError, match='dspark'):
        SpeculativeConfig('eagle3', verification_batch_sizes=[[8, 1]])


def test_cli_config_round_trip():
    from argparse import ArgumentParser

    from lmdeploy.cli.utils import ArgumentHelper, get_speculative_config
    parser = ArgumentParser()
    ArgumentHelper.add_spec_group(parser)
    args = parser.parse_args(['--speculative-algorithm', 'dspark', '--speculative-num-draft-tokens', '3',
                              '--speculative-verification-batch-sizes', '[[4,3],[16,1]]'])
    config = get_speculative_config(args)
    assert config.num_speculative_tokens == 3 and config.verification_batch_sizes == [[4, 3], [16, 1]]
    with pytest.raises(ValueError, match='requires'):
        get_speculative_config(parser.parse_args(['--speculative-verification-batch-sizes', '[[4,1]]']))


@pytest.mark.parametrize('setting', ['enable_prefix_caching', 'enable_microbatch', 'enable_replayssm'])
def test_dynamic_validation_precedes_model_download(setting):
    from lmdeploy.messages import PytorchEngineConfig
    from lmdeploy.pytorch.config import CacheConfig, DistConfig
    from lmdeploy.pytorch.spec_decode.config import build_specdecode_config
    engine = PytorchEngineConfig(**{setting: True})
    with pytest.raises(ValueError, match='Batch verification requires'):
        build_specdecode_config('unused', SpeculativeConfig('dspark', verification_batch_sizes=[[4, 1]]),
                                engine, CacheConfig(8, 64, 0, 0), DistConfig())


def test_warmup_covers_every_batch_width_and_state_variant(monkeypatch):
    from lmdeploy.pytorch import envs
    from lmdeploy.pytorch.config import CacheConfig, DistConfig
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
    from lmdeploy.pytorch.strategies.ar_spec.model_inputs import ARSpecModelInputsStrategy
    from lmdeploy.pytorch.strategies.base.model_inputs import MakeDummyMeta
    monkeypatch.setattr(envs, 'skip_warmup', False)
    monkeypatch.setattr(torch.cuda, 'stream', lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    agent = object.__new__(BaseModelAgent)
    agent.rank, agent.stream = 1, None
    agent.all_context = nullcontext
    agent.cache_config = CacheConfig(8, 64, 0, 0)
    agent.dist_config = DistConfig()
    agent.model_config = SimpleNamespace(vocab_size=32)
    agent.verification_policy = BatchVerificationPolicy(3, [(2, 3), (4, 2), (8, 1)])
    agent.make_dummy_meta = MakeDummyMeta(use_ssm=True, compact_bank_width=5)
    strategy = ARSpecModelInputsStrategy(3)
    agent.inputs_strategy = SimpleNamespace(
        make_dummy=lambda *args, **kwargs: strategy.make_dummy(*args, **(kwargs | {'device': 'cpu'})),
        make_dummy_extra_inputs=strategy.make_dummy_extra_inputs)
    agent.patched_model = SimpleNamespace(get_capture_batch_sizes=lambda: [1, 4, 8],
                                          get_decode_warmup_variants=lambda: [{}, {'variant': 1}])
    agent._warmup_prefill = lambda: None
    agent.spec_agent = SimpleNamespace(warmup=lambda *args: None)
    calls = []
    def forward(inputs, decode_warmup_kwargs):
        assert inputs.ssm_state_meta.output_state_ids.shape[1] == inputs.max_q_seqlen
        calls.append((inputs.seq_length.numel(), inputs.max_q_seqlen, bool(decode_warmup_kwargs)))
    agent._forward_impl = forward
    agent.warmup()
    assert set(calls) == {(batch, width, variant) for batch in (1, 4, 8)
                         for width in (2, 3, 4) for variant in (False, True)}


def make_inputs(batch=2, device='cpu'):
    inputs = make_dummy_inputs(batch, 4, True, device=device)
    inputs.is_dummy = False
    inputs.input_ids = torch.arange(batch * 4, device=device).reshape(1, -1)
    inputs.history_lengths.fill_(100)
    inputs.max_kv_seqlen = 104
    inputs.sum_kv_seqlen = 104 * batch
    inputs.mrope_pos_ids = (inputs.history_lengths[:, None] + torch.arange(4, device=device)).flatten().repeat(3, 1)
    inputs.state_offsets = torch.arange(1, batch + 1, device=device)
    banks = torch.arange(1, batch * 5 + 1, device=device).reshape(batch, 5)
    inputs.ssm_state_meta = SSMStateMetadata(banks, banks[:, 0].contiguous(), banks[:, 1:].contiguous())
    extras = ARSpecExtraInputs(output_draft_token_ids=inputs.input_ids.reshape(batch, 4)[:, 1:].clone(),
                              num_rejected_tokens=torch.zeros(batch, dtype=torch.long, device=device))
    return inputs, extras


class ReferenceCursor:
    """CPU oracle for committed state identity, with no CUDA kernel dependency."""
    def advance(self, state, request_ids, consumed, width=None):
        current = state.output_state_ids.gather(1, (consumed - 1)[:, None]).squeeze(1)
        outputs = torch.stack([bank[bank != selected][:width] for bank, selected in zip(state.state_ids, current)])
        return replace(state, input_state_ids=current, output_state_ids=outputs)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='requires CUDA compact state kernel'))])
def test_length_transitions_advance_only_verified_committed_prefix(device):
    inputs, extras = make_inputs(device=device)
    cursor = ReferenceCursor() if device == 'cpu' else SSMStateCursor(3, device=device)
    steps = ARSpecStepInputs(_num_spec_tokens=3, ssm_state_cursor=cursor)
    offsets = torch.zeros(2, dtype=torch.long, device=device)
    for length in (3, 1, 2, 3):
        execution, verification = select_verification_inputs(inputs, extras, length)
        assert inputs.input_ids.shape == (1, 8) and inputs.max_q_seqlen == 4
        assert execution.input_ids.numel() == 2 * (length + 1)
        assert verification.output_draft_token_ids.shape == (2, length)
        assert execution.ssm_state_meta.output_state_ids.shape == (2, length + 1)
        # First row accepts the complete window; second rejects every candidate.
        # Unverified suffixes are never counted as rejections.
        rejected = torch.tensor([0, length], device=device)
        consumed = length + 1 - rejected
        expected_state = execution.ssm_state_meta.output_state_ids.gather(1, (consumed - 1)[:, None]).squeeze(1)
        next_extras = verification.clone(num_rejected_tokens=rejected,
                                         output_draft_token_ids=torch.full((2, 3), 20, device=device))
        delta = SamplingInputsDelta(num_ignore_eos=torch.zeros_like(offsets), random_offsets=offsets)
        expected_offsets = offsets + consumed
        steps.step_decode(execution, next_extras, SimpleNamespace(clone=lambda: None), delta,
                          torch.tensor([10, 11], device=device), None, None)
        updated = steps.model_inputs
        torch.testing.assert_close(updated.history_lengths, inputs.history_lengths + consumed)
        torch.testing.assert_close(updated.ssm_state_meta.input_state_ids, expected_state)
        torch.testing.assert_close(updated.mrope_pos_ids.reshape(3, 2, 4)[0, :, 0], updated.history_lengths)
        torch.testing.assert_close(steps.sampling_delta.random_offsets, expected_offsets)
        assert updated.ssm_state_meta.output_state_ids.shape == (2, 4)
        assert updated.seq_length.tolist() == [4, 4]
        assert updated.input_ids.tolist() == [[10, 20, 20, 20, 11, 20, 20, 20]]
        inputs, extras, offsets = updated, next_extras, steps.sampling_delta.random_offsets


def test_reindex_and_merge_keep_full_candidate_capacity():
    inputs, extras = make_inputs()
    execution, _ = select_verification_inputs(inputs, extras, 1)
    assert execution.max_q_seqlen == 2
    merged = merge_model_inputs(inputs, inputs)
    delta = ModelInputsDelta(torch.tensor([3, 0, 1]), None, np.array([3, 0, 1]), 4, 104, 312)
    selected = _reindex_model_inputs_arspec(merged, delta, 3)
    assert selected.input_ids.shape == (1, 12)
    assert selected.ssm_state_meta.output_state_ids.shape == (3, 4)
    torch.testing.assert_close(selected.input_ids.reshape(3, 4), inputs.input_ids.reshape(2, 4)[[1, 0, 1]])


@pytest.mark.parametrize('prompt_lengths', [[1], [1, 1], [1, 3], [8, 2]])
@pytest.mark.parametrize('length', [1, 2, 3])
def test_first_verification_after_prefill_preserves_kv_length_bounds(prompt_lengths, length):
    batch = len(prompt_lengths)
    inputs = make_dummy_inputs(batch, max(prompt_lengths), False)
    inputs.is_dummy = False
    inputs.seq_length = torch.tensor(prompt_lengths)
    inputs.input_ids = torch.zeros(1, sum(prompt_lengths), dtype=torch.long)
    inputs.history_lengths = torch.arange(batch) * 10  # Also cover continuation/chunked prefill.
    inputs.max_kv_seqlen = int((inputs.history_lengths + inputs.seq_length).max())
    inputs.sum_kv_seqlen = int((inputs.history_lengths + inputs.seq_length).sum())
    drafts = torch.full((batch, 3), 20)
    extras = ARSpecExtraInputs(output_draft_token_ids=drafts)
    delta = SamplingInputsDelta(num_ignore_eos=torch.zeros(batch, dtype=torch.long),
                                random_offsets=torch.zeros(batch, dtype=torch.long))
    steps = ARSpecStepInputs(_num_spec_tokens=3)
    steps.merge_prefill(inputs, extras, SimpleNamespace(clone=lambda: None), delta,
                        torch.full((batch,), 10), None, ARSpecExtraOutputs(draft_token_ids=drafts))
    execution, _ = select_verification_inputs(steps.model_inputs, steps.extra_inputs, length)
    actual_kv_lengths = execution.history_lengths + execution.seq_length
    assert execution.sum_kv_seqlen == int(actual_kv_lengths.sum())
    assert execution.max_kv_seqlen == int(actual_kv_lengths.max())
    assert execution.input_ids.numel() == batch * (length + 1)

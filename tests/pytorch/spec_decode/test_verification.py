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


@pytest.mark.parametrize('buckets', [[], [[0, 1]], [[4, -1]], [[4, 4]], [[4, 2], [4, 1]],
                                     [[4, 2], [2, 1]], [[True, 1]], [[4]], [[4, 1.0]]])
def test_invalid_policy_rejected(buckets):
    with pytest.raises(ValueError):
        SpeculativeConfig('dspark', num_speculative_tokens=3, verification_batch_sizes=buckets)


@pytest.mark.parametrize('explicit', [False, True])
def test_anchor_only_metrics_include_every_decode_step(explicit):
    from lmdeploy.metrics.stats import SpeculativeDecodingStats
    from lmdeploy.pytorch.engine.engine_loop import EngineLoop
    from lmdeploy.pytorch.engine.model_agent.agent import BatchedOutputs
    from lmdeploy.pytorch.messages import MessageStatus

    loop = EngineLoop.__new__(EngineLoop)
    loop.config = SimpleNamespace(num_speculative_tokens=3, enable_metrics=True)
    loop.seq_strategy = SimpleNamespace(update_running=lambda **kw: None)
    loop.scheduler = SimpleNamespace(cache_routed_experts=lambda rows: None)
    msg = SimpleNamespace(session_id=1, status=MessageStatus.RUNNING, num_token_ids=1, generated_ids=[1],
                          resp=SimpleNamespace(data=None, _input_logprobs=None, first_token_timestamp=1),
                          resp_cache=False, sampling_param=SimpleNamespace(num_logprobs=0), engine_events=[],
                          cached_tokens=0, remote_prefill_cached_tokens=None, routed_experts=None,
                          return_logits=False, return_ce_loss=False, prefill_trace=None)
    stats = SpeculativeDecodingStats(num_spec_tokens=3)
    for k, tokens in [(0, [1]), (3, [2, 3, 4, -1])]:
        batch = BatchedOutputs(torch.tensor([tokens]), stopped=torch.tensor([False]),
                               verified_lengths=torch.tensor([k]) if explicit else None)
        out = loop._make_infer_outputs(batch, [msg], model_inputs=None, delta=None)[1]
        stats.update_from_output(out)
    assert (stats.num_drafts, stats.num_draft_tokens, stats.num_accepted_tokens) == (2, 3, 2)
    assert 1 + stats.num_accepted_tokens / stats.num_drafts == 2

    prefill = SimpleNamespace(is_decoding=False, logits_indices=None, is_chunk=False)
    assert loop._make_infer_outputs(batch, [msg], prefill, delta=None)[1].req_metrics.spec_info is None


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


@pytest.mark.parametrize('setting', ['enable_microbatch', 'enable_replayssm'])
def test_dynamic_validation_precedes_model_download(setting):
    from lmdeploy.messages import PytorchEngineConfig
    from lmdeploy.pytorch.config import CacheConfig, DistConfig
    from lmdeploy.pytorch.spec_decode.config import build_specdecode_config
    engine = PytorchEngineConfig(**{setting: True})
    with pytest.raises(ValueError, match='Batch verification requires'):
        build_specdecode_config('unused', SpeculativeConfig('dspark', verification_batch_sizes=[[4, 1]]),
                                engine, CacheConfig(8, 64, 0, 0), DistConfig())


@pytest.mark.parametrize('adaptive,eager,dp', [(False, False, 1), (True, False, 1),
                                              (True, True, 2), (True, False, 2)])
def test_warmup_covers_every_batch_width_and_state_variant(monkeypatch, adaptive, eager, dp):
    from lmdeploy.pytorch import envs
    from lmdeploy.pytorch.config import CacheConfig
    from lmdeploy.pytorch.engine.model_agent import agent as worker
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
    from lmdeploy.pytorch.model_inputs import DPMeta
    from lmdeploy.pytorch.spec_decode.adaptive_verification import AdaptiveVerification
    from lmdeploy.pytorch.strategies.ar_spec.model_inputs import ARSpecModelInputsStrategy
    from lmdeploy.pytorch.strategies.base.model_inputs import MakeDummyMeta
    monkeypatch.setattr(envs, 'skip_warmup', False)
    monkeypatch.setattr(torch.cuda, 'stream', lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    agent = object.__new__(BaseModelAgent)
    agent.rank, agent.stream = 1, None
    agent.all_context = nullcontext
    agent.cache_config = CacheConfig(8, 64, 0, 0)
    agent.dist_config = SimpleNamespace(dp=dp, world_size=dp)
    agent.dist_ctx = SimpleNamespace(cpu_group=None)
    monkeypatch.setattr(worker.dist, 'barrier', lambda group: None)
    monkeypatch.setattr(DPMeta, 'build', lambda n, counts: DPMeta(tp_sizes=counts, moe_tp_sizes=counts))
    agent.model_config = SimpleNamespace(vocab_size=32)
    agent.verification_policy = BatchVerificationPolicy(3, [(2, 3), (4, 2), (8, 1)])
    agent.make_dummy_meta = MakeDummyMeta(use_ssm=True, compact_bank_width=5)
    strategy = ARSpecModelInputsStrategy(3)
    agent.inputs_strategy = SimpleNamespace(
        make_dummy=lambda *args, **kwargs: strategy.make_dummy(*args, **(kwargs | {'device': 'cpu'})),
        make_dummy_extra_inputs=strategy.make_dummy_extra_inputs)
    config = SimpleNamespace(index_topk=2048, index_kpool=4)
    variants = ({'kpool_all_fit': False}, {'kpool_all_fit': True})
    agent.patched_model = SimpleNamespace(
        backend_config=SimpleNamespace(device_type='cuda', eager_mode=eager),
        get_model=lambda: SimpleNamespace(config=config, get_decode_warmup_variants=lambda: variants),
        get_capture_batch_sizes=lambda: [1, 4, 8],
        get_decode_warmup_variants=lambda: ({},) if eager else variants)
    agent._warmup_prefill = lambda: None
    agent.adaptive = AdaptiveVerification(3) if adaptive else None
    projected = []
    agent.get_logits = lambda h: projected.append(h.numel())
    agent.spec_agent = SimpleNamespace(warmup=lambda *args: None,
                                       profile_costs={}, context_costs={}, projection_costs={}, mixed_profile_costs={},
                                       update_main_model_outputs=lambda out, _: (out['hidden_states'], out))

    def profile(forward):
        forward()
        return 1.5 if calls[-1][-1] else 2.5

    monkeypatch.setattr(worker, 'profile_forward', profile)
    calls = []
    mixed = []

    def forward(inputs, decode_warmup_kwargs):
        assert inputs.ssm_state_meta.output_state_ids.shape[1] == inputs.max_q_seqlen
        calls.append((inputs.seq_length.numel(), inputs.max_q_seqlen, decode_warmup_kwargs['kpool_all_fit']))
        if dp > 1 and not inputs.dp_meta.dp_is_decoding:
            mixed.append(calls[-1])
        return {'hidden_states': inputs.input_ids}

    agent._forward_impl = forward
    agent.warmup()
    widths = (1, 2, 3, 4) if adaptive else (2, 3, 4)
    assert set(calls) == {(batch, width, variant) for batch in (1, 4, 8)
                          for width in widths for variant in (False, True)}
    if adaptive:
        assert agent.adaptive.costs.target == {(b, w): 2.5 for b in (1, 4, 8) for w in widths}
        assert agent.adaptive.costs.target_all_fit == {(b, w): 1.5 for b in (1, 4, 8) for w in widths}
        assert agent.adaptive.costs.target_projection == {(b, w): 2.5 for b in (1, 4, 8) for w in widths}
        assert sorted(projected) == sorted(b * w for b in (1, 4, 8) for w in widths for _ in range(2))
        assert agent.adaptive.costs.kpool_limit == 2051
        assert agent.adaptive.costs.use_graphs == (not eager)
        costs = agent.adaptive.costs
        assert costs.mixed_target == (costs.target if dp > 1 and not eager else {})
        assert set(mixed) == {(b, w, False) for b, w in costs.mixed_target}
        if dp > 1:
            assert costs.mixed_draft is agent.spec_agent.mixed_profile_costs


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
    """CPU oracle for committed state identity, with no CUDA kernel
    dependency."""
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


@pytest.mark.parametrize('k', [0, 3, 5, 8])
@pytest.mark.parametrize('with_output', [True, False])
def test_retained_window_owns_padded_ids_and_preserves_target_dtype(k, with_output):
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecModelAgentStrategy
    inputs = make_dummy_inputs(2, k + 1, True)
    target = torch.tensor([1, 2], dtype=torch.int32)
    draft = torch.arange(2 * k).reshape(2, k)
    extra = ARSpecExtraInputs(output_draft_token_ids=draft, num_rejected_tokens=torch.tensor([k, 0]))
    delta = SamplingInputsDelta(num_ignore_eos=torch.zeros(2), random_offsets=torch.zeros(2))
    outputs = ARSpecModelAgentStrategy(8).make_extra_outputs(extra) if with_output else None
    steps = ARSpecStepInputs(_num_spec_tokens=8)
    steps.step_decode(inputs, extra, SimpleNamespace(clone=lambda: None), delta, target, None, outputs)
    expected = torch.full((2, 9), -1, dtype=target.dtype)
    expected[:, 0] = target
    expected[:, 1:1 + k] = draft
    if outputs is not None:
        outputs.draft_token_ids.fill_(999)
    torch.testing.assert_close(steps.model_inputs.input_ids.reshape(2, 9), expected)
    assert steps.extra_inputs.output_draft_token_ids.shape == (2, k)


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


@pytest.mark.parametrize('method', ['deepseek_mtp', 'hy3_mtp', 'qwen3_5_mtp', 'dspark'])
def test_dynamic_draft_cli(method):
    from argparse import ArgumentParser

    from lmdeploy.cli.utils import ArgumentHelper, get_speculative_config
    parser = ArgumentParser()
    ArgumentHelper.add_spec_group(parser)
    args = parser.parse_args(['--speculative-algorithm', method, '--speculative-num-draft-tokens', '3',
                              '--speculative-draft-batch-sizes', '[[2,3],[4,0]]',
                              '--speculative-verification-batch-sizes', '[[1,2],[4,1]]'])
    config = get_speculative_config(args)
    assert BatchVerificationPolicy.from_config(config, 'draft_batch_sizes').select(3) == 0
    assert BatchVerificationPolicy.from_config(config, 'verification_batch_sizes').select(3) == 1


def test_mixed_proposals_never_verify_reserved_slots_after_merge_or_reindex():
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecModelAgentStrategy
    strategy = ARSpecModelAgentStrategy(3)
    inputs, extras = make_inputs(batch=1)
    inputs.ssm_state_meta = None
    steps = ARSpecStepInputs(_num_spec_tokens=3)
    delta = SamplingInputsDelta(num_ignore_eos=torch.zeros(1, dtype=torch.long),
                                random_offsets=torch.zeros(1, dtype=torch.long))
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecStoppingCriteria
    stopping = ARSpecStoppingCriteria(torch.tensor([100]))
    for length in (3, 0):
        drafts = extras.clone(output_draft_token_ids=torch.arange(length).reshape(1, length))
        host = strategy.make_extra_outputs(drafts)
        assert host.draft_token_ids.size(1) == 3
        steps.merge_prefill(inputs.clone(is_decoding=False, mrope_pos_ids=None), drafts, stopping, delta,
                            torch.tensor([7]), None, host)
    steps.reindex(ModelInputsDelta(torch.tensor([1, 0]), None, np.array([1, 0]), 4, 108, 216))
    execution, verified = select_verification_inputs(steps.model_inputs, steps.extra_inputs, 3)
    assert execution.input_ids.tolist() == [[7, 7]]
    assert verified.output_draft_token_ids.shape == (2, 0)
    # Both rows can grow a fresh window immediately, including the row with no previous proposal.
    proposals = verified.clone(num_rejected_tokens=torch.tensor([0, 0]),
                               output_draft_token_ids=torch.tensor([[3, 4], [5, 6]]))
    steps.step_decode(execution, proposals, steps.stopping_criteria, steps.sampling_delta,
                      torch.tensor([1, 2]), None, strategy.make_extra_outputs(proposals))
    execution, verified = select_verification_inputs(steps.model_inputs, steps.extra_inputs, 3)
    assert execution.input_ids.tolist() == [[1, 3, 4, 2, 5, 6]]
    assert verified.output_draft_token_ids.tolist() == [[3, 4], [5, 6]]


@pytest.mark.parametrize('incoming,limit', [(0, 3), (3, 0), (1, 3), (3, 2), (3, 3)])
def test_greedy_target_tokens_match_serial_decode(incoming, limit):
    """Target transition f(x)=x+1.

    One row matches; the other misses immediately.
    """
    import asyncio

    from lmdeploy.pytorch.backends.default.rejection_sampling import torch_greedy_rejection_sample
    from lmdeploy.pytorch.engine.logits_process import SamplingInputs
    from lmdeploy.pytorch.spec_decode.guided_spec_helper import GuidedSpecHelper
    from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent
    inputs, extra = make_inputs()
    retained = torch.tensor([[1, 2, 3, 4], [5, 7, 8, 9]])
    inputs.input_ids = retained.view(1, -1)
    extra.output_draft_token_ids = retained[:, 1:1 + incoming]
    execution, extra = select_verification_inputs(inputs, extra, limit)
    target_ids = execution.input_ids.flatten() + 1
    extra.target_logits = torch.nn.functional.one_hot(target_ids, 12).float()
    agent = object.__new__(SpecModelAgent)
    agent.specdecode_config = SimpleNamespace(model_config=None)
    agent.guided_helper = GuidedSpecHelper()
    agent.misc_config = SimpleNamespace(logprobs_mode='raw_logprobs')
    agent.rejection_sampler = lambda logits, ids, _: torch_greedy_rejection_sample(logits.argmax(-1), ids)
    sampling = SamplingInputs(batch_size=2, logits_processors=[[], []], max_num_logprobs=1)
    out = asyncio.run(agent.async_sampling_logits(execution, extra, sampling))
    count = min(incoming, limit) + 1
    assert out.output_token_ids[0].tolist() == list(range(2, 2 + count))
    assert out.output_token_ids[1].tolist() == [6] + [-1] * (count - 1)
    assert out.num_rejected_tokens.tolist() == [0, count - 1]
    assert out.next_token_ids.tolist() == [count + 1, 6]


def _broadcast_dynamic_widths(rank, rendezvous):
    from datetime import timedelta

    import torch.distributed as dist

    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecModelAgentStrategy

    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        strategy = ARSpecModelAgentStrategy(3)
        ctx = SimpleNamespace(attn_tp_group=SimpleNamespace(gpu_group=dist.group.WORLD))
        for verify, draft in [(3, 0), (0, 2), (2, 1)]:
            inputs = make_dummy_inputs(2, verify + 1, True, device='cpu')
            extra = ARSpecExtraInputs()
            if rank == 0:
                ids = torch.tensor([4, 5])
                extra.last_token_indices = torch.tensor([0, verify + 1])
                extra.num_rejected_tokens = torch.tensor([verify, verify])
                extra.output_token_ids = torch.full((2, verify + 1), -1)
                extra.output_token_ids[:, 0] = ids
            else:
                ids, extra = strategy.make_dummy_next_token(inputs, None, extra)
            with strategy.broadcast_next_token(ids, extra, ctx):
                pass
            assert ids.tolist() == [4, 5]
            assert extra.output_token_ids.tolist() == [[4] + [-1] * verify, [5] + [-1] * verify]
            extra.output_draft_token_ids = torch.full((2, draft), rank + 1)
            with strategy.post_broadcast(extra, ctx):
                pass
            assert extra.output_draft_token_ids.tolist() == [[1] * draft] * 2
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason='requires Gloo')
def test_tp_follower_uses_actual_verification_and_proposal_shapes(tmp_path):
    from tests.pytorch.distributed_test_utils import spawn_with_timeout

    spawn_with_timeout(_broadcast_dynamic_widths, ((tmp_path / 'rdzv').as_uri(),), timeout=60)

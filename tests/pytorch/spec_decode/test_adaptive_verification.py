# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from argparse import ArgumentParser
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from test_verification import ReferenceCursor, make_inputs

from lmdeploy.cli.utils import ArgumentHelper, get_speculative_config
from lmdeploy.messages import SpeculativeConfig
from lmdeploy.pytorch.backends.default.rejection_sampling import DefaultRejectionSamplingImpl
from lmdeploy.pytorch.engine.logits_process import SamplingInputs
from lmdeploy.pytorch.engine.model_agent import agent as agent_module
from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
from lmdeploy.pytorch.spec_decode.adaptive_verification import AdaptiveVerification, draft_log_odds
from lmdeploy.pytorch.spec_decode.guided_spec_helper import GuidedSpecHelper
from lmdeploy.pytorch.spec_decode.reject_sampler import RejectionSampler
from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent
from lmdeploy.pytorch.spec_decode.verification import AutoSpeculativePolicy, BatchVerificationPolicy
from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecModelAgentStrategy, ARSpecStoppingCriteria
from lmdeploy.pytorch.strategies.ar_spec.step_inputs import ARSpecStepInputs


def test_cli_allows_combined_policies_and_gaps():
    parser = ArgumentParser()
    ArgumentHelper.add_spec_group(parser)
    args = parser.parse_args(['--speculative-algorithm', 'dspark', '--enable-adaptive-verification',
                              '--speculative-num-draft-tokens', '4', '--num-speculative-tokens-per-batch-size',
                              '[[7,9,0],[1,2,8],[4,5,2]]'])
    cfg = get_speculative_config(args)
    policy = BatchVerificationPolicy.from_config(cfg, 'draft_batch_sizes')
    assert cfg.enable_adaptive_verification
    assert [policy.select(b) for b in range(1, 11)] == [4, 4, 4, 2, 2, 2, 0, 0, 0, 0]


@pytest.mark.parametrize('ranges', [[], [[2, 3, 1]], [[1, 3, 0], [3, 4, 2]], [[1, 2, -1]], [[1, 0, 1]]])
def test_invalid_dynamic_sd_schedule(ranges):
    with pytest.raises(ValueError):
        SpeculativeConfig('qwen3_5_mtp', num_speculative_tokens_per_batch_size=ranges)


def test_allocate_by_survival_and_measured_cost():
    policy = AdaptiveVerification(3)
    probs = np.array([[0.99, 0.99, 0.99], [0.02, 1., 1.]])
    # A linear timing curve makes the profitable heterogeneous budget transparent.
    costs = (1 + np.arange(4)[:, None] * 0.3) * np.arange(3)[None, :]
    np.testing.assert_array_equal(policy.select(probs, np.array([3, 3]), costs), [3, 0])
    np.testing.assert_array_equal(policy.select(probs, np.array([1, 3]), costs), [1, 0])
    costs[1:] *= 100
    np.testing.assert_array_equal(policy.select(probs, np.array([3, 3]), costs), [0, 0])
    assert policy.select(np.empty((2, 0)), np.zeros(2, dtype=int), costs).tolist() == [0, 0]


def test_estimator_updates_only_observed_positions():
    policy = AdaptiveVerification(3)
    features = np.zeros((3, 3))
    for _ in range(100):
        policy.observe(features, np.full(3, 3), np.ones(3, dtype=int))
    assert policy.bias[0] > -0.2 and policy.bias[1] < -0.2 and policy.bias[2] == -0.2
    logits = torch.tensor([[7., 2., 1.], [-torch.inf, 0., -torch.inf]])
    features = draft_log_odds(logits, logits.argmax(-1, keepdim=True))
    torch.testing.assert_close(features[0], torch.tensor([7.]) - torch.logsumexp(logits[0, 1:], 0))
    assert features[1] == 40


def test_auto_proposal_budget_with_shorter_verification():
    cfg = SpeculativeConfig('dspark', num_speculative_tokens=3, auto_k=True, enable_adaptive_verification=True)
    policy = AutoSpeculativePolicy(cfg.num_speculative_tokens)
    policy.select(2)
    policy.observe(torch.ones(2, 2), None, 1., proposal_k=3)
    assert policy.samples[2][3].observations == 1 and policy.samples[2][1].observations == 0


@pytest.mark.parametrize('adaptive,automatic', [(False, False), (True, False), (True, True)])
def test_mixed_verification_worker_preserves_states_and_proposal_budget(monkeypatch, adaptive, automatic):
    inputs, extra = make_inputs(batch=3)
    extra.preserve_drafts = True
    if not adaptive:
        extra.output_draft_token_ids[1, :] = -1
        extra.mixed_draft_lengths = True
    inputs.input_ids[0, 10] = 19  # The third request rejects its second candidate.
    extra.output_draft_token_ids[2, 1] = 19
    extra.draft_features = torch.tensor([[1., 1., 1.], [0., 0., 0.], [1., 1., 1.]])
    sampling = SamplingInputs(batch_size=3, logits_processors=[[], [], []],
                              random_offsets=torch.zeros(3, dtype=torch.long),
                              num_ignore_eos=torch.zeros(3, dtype=torch.long), max_num_logprobs=1,
                              session_ctx=[{'id': i} for i in range(3)])
    stop = ARSpecStoppingCriteria(torch.tensor([8, 1, 8]))
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.rank, agent.need_output = 0, True
    agent.model_config = SimpleNamespace(enable_replayssm=False)
    agent.cache_engine = agent.state_cache_engine = agent.memdecode_agent = agent.kv_connector = None
    agent.agent_strategy = ARSpecModelAgentStrategy(3)
    agent.step_inputs = ARSpecStepInputs(_num_spec_tokens=3, ssm_state_cursor=ReferenceCursor())
    agent.dist_ctx = SimpleNamespace(dist_config=SimpleNamespace(attn_tp=1, dp=1))
    manager = SimpleNamespace(current_context=lambda: agent.dist_ctx)
    monkeypatch.setattr(agent_module, 'get_dist_manager', lambda: manager)
    agent._get_inputs_from_delta = Mock(return_value=(inputs, extra, stop, sampling))
    agent.dynamic_sd = True
    agent.draft_policy = None if automatic else BatchVerificationPolicy(3, [(2, 3), (3, 1)])
    spec = SpecModelAgent.__new__(SpecModelAgent)
    spec._enabled, spec.num_spec_tokens = True, 3
    spec.cache_engine = None
    spec.specdecode_config = SimpleNamespace(method='dspark', dspark=SimpleNamespace(enable_confidence_head=True,
                                                                                     sample_from_anchor=True))
    spec.guided_helper = GuidedSpecHelper(None)
    spec.misc_config = SimpleNamespace(logprobs_mode='raw_logprobs')
    spec.rejection_sampler = RejectionSampler.__new__(RejectionSampler)
    torch.nn.Module.__init__(spec.rejection_sampler)
    spec.rejection_sampler._impl = DefaultRejectionSamplingImpl()
    agent.spec_agent = spec
    agent.adaptive = AdaptiveVerification(3) if adaptive else None
    if adaptive:
        for b in (1, 2, 3):
            for width in range(1, 5):
                agent.adaptive.costs.target[b, width] = b * (0.9 + (width - 1) * 0.3)
                agent.adaptive.costs.context[b, width] = b * 0.05
            agent.adaptive.costs.draft[b, 1] = b * 0.05
    calls = []

    async def forward(view, return_logits, **kwargs):
        assert return_logits and (view.input_ids >= 0).all()
        assert view.ssm_state_meta.output_state_ids.shape == (len(view.seq_length), view.max_q_seqlen)
        calls.append((view.state_offsets.tolist(), view.input_ids.numel()))
        tokens = (view.input_ids + 1) % 32
        return dict(logits=torch.nn.functional.one_hot(tokens, 32).float() * 10,
                    model_metas=[{'row': int(i)} for i in view.state_offsets])

    async def draft(view, x, sampling_inputs):
        assert x.draft_length == 1
        assert [c['id'] + 1 for c in sampling_inputs.session_ctx] == view.state_offsets.tolist()
        return x.clone(output_draft_token_ids=x.next_token_ids[:, None] + 1, draft_features=None)

    agent._async_model_forward = forward
    spec.async_model_forward = draft
    outputs = []
    agent._push_output = outputs.append
    asyncio.run(agent._async_step(None, delta=Mock(), return_logits=True, speculative_k=1 if automatic else None,
                                 cache_inputs=SimpleNamespace(ssm_state_access_id=1, pd_export=False,
                                                              kv_restore_plan=None,
                                                              kv_save_plan=None, state_restore_plan=None,
                                                              state_save_plan=None, decode_save_plan=None)))
    assert calls == [([2], 1), ([1, 3], 8)]
    out, = outputs
    assert out.next_token_ids.tolist() == [[1, 2, 3, 4], [5, -1, -1, -1], [9, 10, -1, -1]]
    assert out.verified_lengths.tolist() == [3, 0, 3]
    assert out.stopped.tolist() == [False, True, False]
    assert out.logprobs.indices[:, 0].reshape(3, 4).tolist() == out.next_token_ids.tolist()
    assert agent.step_inputs.model_inputs.history_lengths.tolist() == [104, 101, 102]
    assert agent.step_inputs.sampling_delta.random_offsets.tolist() == [4, 1, 2]
    assert agent.step_inputs.extra_inputs.output_draft_token_ids.tolist() == [[5], [6], [11]]
    assert agent.step_inputs.model_inputs.model_metas == [{'row': 1}, {'row': 2}, {'row': 3}]


def test_merge_retains_each_rows_confidence_and_length_through_reordering():
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs

    def extra(ids):
        ids = torch.tensor(ids, dtype=torch.long)
        return ARSpecExtraInputs(output_draft_token_ids=ids, draft_features=ids.float() / 10,
                                 num_rejected_tokens=ids.new_zeros(len(ids)), preserve_drafts=True)

    merged = extra([[1, 2]]).merge(extra([[], []])).merge(extra([[3, 4, 5]]))
    kept = merged.update(SimpleNamespace(indices=torch.tensor([3, 1, 0])))
    assert kept.mixed_draft_lengths
    assert kept.common_draft_length == 0
    assert kept.output_draft_token_ids.tolist() == [[3, 4, 5], [-1, -1, -1], [1, 2, -1]]
    torch.testing.assert_close(kept.draft_features, kept.output_draft_token_ids.clamp_min(0).float() / 10)

    # Reindexing may discard the shortest row. A conservative bound is safe
    # even across further merges, without reading any device token values.
    merged = extra([[1, 2]]).merge(extra([[3, 4, 5]]))
    kept = merged.select_rows(torch.tensor([1])).merge(extra([[6, 7, 8, 9]]))
    assert kept.mixed_draft_lengths and kept.common_draft_length == 2
    assert kept.clone().merge(extra([[1]])).common_draft_length == 1
    assert extra([[1, 2, 3]]).merge(kept).common_draft_length == 2
    assert (kept.output_draft_token_ids[:, :kept.common_draft_length] >= 0).all()


@pytest.mark.parametrize('head_type', ['vanilla', 'gated', 'rnn'])
@pytest.mark.parametrize('confidence,with_markov', [(False, False), (True, False), (True, True)])
def test_dspark_features_with_and_without_checkpoint_head(head_type, confidence, with_markov):
    from transformers import Qwen3Config

    from lmdeploy.pytorch.model_inputs import BuildModelContext, SpecModelBuildContext
    from lmdeploy.pytorch.models.dspark_heads import compute_dspark_proposal_ids
    from lmdeploy.pytorch.models.patch import build_model_context
    from lmdeploy.pytorch.models.qwen3_dspark import Qwen3DSparkModel

    cfg = Qwen3Config(vocab_size=32, hidden_size=8, num_hidden_layers=0, num_attention_heads=2,
                      num_key_value_heads=1, head_dim=4, draft_vocab_size=32, markov_rank=4,
                      markov_head_type=head_type, dspark_sample_from_anchor=False,
                      dspark_draft_query_len=4, dspark_num_speculative_tokens=3, adaptive_verification=True,
                      enable_confidence_head=confidence, confidence_head_with_markov=with_markov)
    ctx = SpecModelBuildContext(target_aux_hidden_state_layers=(0,), speculative_mask_token_id=31)
    with build_model_context(BuildModelContext(spec_model_ctx=ctx)):
        model = Qwen3DSparkModel(cfg, ctx_mgr=None, dtype=torch.float32, device='cpu')
    with torch.no_grad():
        for p in model.parameters():
            if p.is_floating_point():
                p.fill_(0.02)
    if confidence:
        weight = torch.arange(8 + 4 * with_markov)[None].float() * 0.25
        model.load_weights([('confidence_head.proj.weight', weight),
                            ('confidence_head.proj.bias', torch.tensor([0.3]))])
        assert model._loaded_dspark_weights >= {'confidence_head.weight', 'confidence_head.bias'}
    ids = torch.tensor([[1, 0, 0], [4, 0, 0]])
    hidden = torch.arange(48).float().reshape(1, 6, 8) / 100
    features = []
    with torch.inference_mode():
        proposals = compute_dspark_proposal_ids(model, hidden, ids, 3, features)
        torch.testing.assert_close(proposals, compute_dspark_proposal_ids(model, hidden, ids, 3))
        # The first proposal of a separate-anchor model consumes hidden row 1.
        head_hidden = hidden.reshape(2, 3, 8)[:, 1]
        state = model.init_sequential_state(2, torch.float32, ids.device)
        embedding, _ = model.markov_head.transition(ids[:, 0], head_hidden, state)
        if confidence:
            x = torch.cat([head_hidden, embedding], -1) if with_markov else head_hidden
            expected = (x @ weight.T + 0.3).sigmoid()
        else:
            logits = model.compute_base_logits(head_hidden) + model.markov_head.markov_w2(embedding)
            expected = draft_log_odds(logits, proposals[:, :1])
        torch.testing.assert_close(features[0], expected)
    outputs = model.get_outputs_cudagraph(dict(hidden_states=hidden, draft_token_ids=proposals,
                                              draft_features=torch.cat(features, -1)), input_ids=ids[:1])
    torch.testing.assert_close(outputs['draft_features'], torch.cat(features, -1)[:1])


def test_mtp_outputs_include_selected_token_features():
    from lmdeploy.pytorch.spec_decode.proposers.deepseek_mtp import DeepseekMTP
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs

    proposer = DeepseekMTP.__new__(DeepseekMTP)
    proposer.model = SimpleNamespace()
    proposer.get_logits = lambda hidden: hidden
    proposer.guided_helper = GuidedSpecHelper(None)
    proposer.adaptive_verification = True
    scores = torch.tensor([[[0., 2.], [3., 2.], [1., 7.], [2., 8.]]])
    output = dict(hidden_states=scores, model_metas=None)
    extra = ARSpecExtraInputs(last_token_indices=torch.tensor([1, 3]))
    ids, _, _ = asyncio.run(proposer.get_outputs(output, None, extra))
    assert ids.tolist() == [[0], [1]]
    torch.testing.assert_close(output['draft_features'], torch.tensor([[1.], [6.]]))


def _broadcast_lengths(rank, rendezvous):
    from datetime import timedelta

    import torch.distributed as dist

    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        agent = BaseModelAgent.__new__(BaseModelAgent)
        agent.need_output = rank == 0
        agent.adaptive = AdaptiveVerification(3)
        agent.spec_agent = SimpleNamespace(specdecode_config=SimpleNamespace(method='qwen3_5_mtp'))
        agent.dist_ctx = SimpleNamespace(attn_tp_group=SimpleNamespace(gpu_group=dist.group.WORLD))
        inputs, extra = make_inputs()
        extra.draft_features = torch.tensor([[25., 25., 25.], [-25., -25., -25.]]) if not rank else None
        if not rank:
            for b in (1, 2):
                for w in range(1, 5):
                    agent.adaptive.costs.target[b, w] = b * (1 + (w - 1) * 0.4)
                    agent.adaptive.costs.draft[b, w] = b * 0.01
                agent.adaptive.costs.projection[b, 1] = b * 0.01
        lengths, _ = agent._verification_lengths(inputs, extra, 2, True)
        assert lengths.tolist() == [3, 0]
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason='requires Gloo')
def test_two_tp_ranks_execute_leaders_verification_lengths(tmp_path):
    from tests.pytorch.distributed_test_utils import spawn_with_timeout

    spawn_with_timeout(_broadcast_lengths, ((tmp_path / 'rdzv').as_uri(),), timeout=60)


@pytest.mark.parametrize('method', ['deepseek_mtp', 'dspark'])
def test_profiled_costs_include_next_draft_on_original_budget(method):
    from lmdeploy.pytorch.spec_decode.adaptive_verification import ForwardCosts

    profile = ForwardCosts()
    for b in (1, 3):
        for w in range(1, 5):
            profile.target[b, w] = b * w
            profile.draft[b, w] = b * (0.2 + w)
            profile.context[b, w] = b * (0.1 * w)
        profile.projection[b, 1] = 0.5 * b
    for next_k in (0, 2):
        costs = profile.group_costs(2, 3, next_k, method, 1)
        assert costs[:, 0].tolist() == [0.] * 4
        for k in range(4):
            if method == 'dspark':
                draft = 0.1 * (k + 1) + (0.2 + next_k + 1 if next_k else 0.)
            else:
                draft = 0.2 + k + 1 + max(0, next_k - 1) * 1.2 + 0.5 * next_k
            np.testing.assert_allclose(costs[k], np.arange(3) * (k + 1 + draft))


@pytest.mark.parametrize('batch', [1, 2, 8, 32])
def test_adaptive_matches_explicit_budget_search(batch):
    rng = np.random.default_rng(5236 + batch)
    policy = AdaptiveVerification(8)
    for common in [False, True]:
        for overhead in [0.01, 1., 10.]:
            probabilities = rng.uniform(.1, .99, (batch, 8))
            available = np.full(batch, 8) if common else rng.integers(0, 9, size=batch)
            costs = overhead + np.arange(batch + 1) * np.linspace(.01, .15, 9)[:, None]
            costs[:, 0] = 0
            survival = np.cumprod(probabilities, axis=1)
            prefix = np.column_stack((np.ones(batch), 1 + survival.cumsum(axis=1)))

            def score(lengths):
                groups = np.bincount(lengths, minlength=9)
                return prefix[np.arange(batch), lengths].sum() / costs[np.arange(9), groups].sum()

            lengths = np.zeros(batch, dtype=int)
            reference = max(score(np.full(batch, k)) for k in range(available.min() + 1))
            for slot in np.argsort(-survival.ravel(), kind='stable'):
                row, pos = divmod(slot, 8)
                if pos < available[row]:
                    lengths[row] += 1
                    reference = max(reference, score(lengths))
            actual = policy.select(probabilities, available, costs)
            assert (actual <= available).all()
            assert score(actual) == pytest.approx(reference)


def test_mixed_budget_preserves_group_sizes_across_blocks():
    # The optimal split comes after the first block of budget transitions.
    batch, width = 512, 16
    probs = np.ones((batch, width))
    probs[300:] = 0.
    costs = (1 + np.arange(width + 1)[:, None] * .5) * np.arange(batch + 1)
    lengths = AdaptiveVerification(width).select(probs, np.full(batch, width), costs)
    np.testing.assert_array_equal(lengths, np.where(np.arange(batch) < 300, width, 0))


@pytest.mark.parametrize('preserve', [True, False])
@pytest.mark.parametrize('empty_first', [True, False])
@pytest.mark.parametrize('old_width', [0, 8])
def test_empty_history_does_not_change_live_drafts(preserve, empty_first, old_width):
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs

    def extra(width):
        ids = torch.arange(width).unsqueeze(0)
        return ARSpecExtraInputs(output_draft_token_ids=ids, num_rejected_tokens=torch.tensor([1]),
                                 draft_features=ids.float() if preserve else None, preserve_drafts=preserve)

    empty = extra(old_width).select_rows(torch.empty(0, dtype=torch.long))
    live = extra(3)
    result = empty.merge(live) if empty_first else live.merge(empty)
    torch.testing.assert_close(result.output_draft_token_ids, live.output_draft_token_ids)
    torch.testing.assert_close(result.num_rejected_tokens, live.num_rejected_tokens)
    assert not result.mixed_draft_lengths
    if preserve:
        assert result.common_draft_length == 3
        torch.testing.assert_close(result.draft_features, live.draft_features)
        mixed = live.merge(extra(0))
        assert mixed.mixed_draft_lengths and mixed.common_draft_length == 0
        retained = empty.merge(mixed)
        assert retained.mixed_draft_lengths and retained.common_draft_length == 0
        torch.testing.assert_close(retained.output_draft_token_ids, mixed.output_draft_token_ids)
    else:
        assert live.merge(extra(0)).output_draft_token_ids.shape == (2, 0)

# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_verification import make_inputs

from lmdeploy.pytorch.spec_decode.adaptive_verification import AdaptiveVerification, DistributedVerification


def _policy():
    policy = AdaptiveVerification(3)
    for batch in (1, 4):
        for width in range(1, 5):
            policy.costs.target[batch, width] = batch + width
            policy.costs.context[batch, width] = 0.1
            policy.costs.draft[batch, width] = width * 0.1
    return policy


def test_cost_table_reuses_interpolation(monkeypatch):
    costs = _policy().costs
    reference = costs._interpolate(3, 3, 2, 'dspark', 0)
    small = costs.group_costs(1, 3, 2, 'dspark', 0)
    monkeypatch.setattr(costs, '_interpolate', lambda *args: pytest.fail('repeated interpolation'))
    full = costs.group_costs(3, 3, 2, 'dspark', 0)
    np.testing.assert_allclose(reference, full)
    assert np.shares_memory(small, full)


@pytest.mark.parametrize('available', [0, 1, 3])
@pytest.mark.parametrize('prefill', [False, True])
@pytest.mark.parametrize('confidence', [0., 1.])
def test_ep8_shared_width(available, prefill, confidence):
    config = SimpleNamespace(dspark=SimpleNamespace(enable_confidence_head=True, sample_from_anchor=True))
    policy = _policy()
    batches = [1, 2, 4, 3, 1, 1, 1, 1]
    steps = []
    inputs = []
    for i, batch in enumerate(batches):
        view, extra = make_inputs(batch)
        view.is_dummy = i not in [1, 2, 3]
        view.is_decoding = not (i == 3 and prefill)
        if i == 1:
            extra.output_draft_token_ids[1, available:] = -1
            extra.mixed_draft_lengths = True
        if not view.is_dummy and view.is_decoding:
            extra.draft_features = torch.full((batch, 3), confidence)
        step = DistributedVerification.prepare(view, extra, None if view.is_dummy else (2 if i == 2 else 1),
                                               policy, config)
        steps.append(step)
        inputs.append(view)
    votes = torch.tensor([s.values() for s in steps])
    verified = available if confidence else 0
    for view, step in zip(inputs, steps):
        meta = SimpleNamespace(is_decoding=torch.tensor([int(v.is_decoding) for v in inputs]),
                               is_dummy=torch.tensor([int(v.is_dummy) for v in inputs]),
                               batch_size=torch.tensor(batches), num_tokens=torch.tensor(batches) * 4)
        result = step.resolve(view, meta, votes)
        assert step.extra.draft_length == 2
        assert step.verified == verified
        assert result.max_q_seqlen == (verified + 1 if view.is_decoding else 4)
        assert meta.num_tokens.tolist() == [b * (4 if i == 3 and prefill else verified + 1)
                                           for i, b in enumerate(batches)]
        torch.testing.assert_close(meta.draft_num_tokens, meta.num_tokens)
        assert (result.input_ids >= 0).all()
        assert view.max_q_seqlen == 4


def test_uniform_graph_can_outperform_survival_order():
    # The high-confidence row's second token sorts ahead of row 2's first.
    # The cheapest high-throughput plan verifies one token on both rows.
    probs = np.array([[1., 1.], [.7, 0.]])
    costs = np.array([[0., 1., 1.], [0., 1., 1.1], [0., 3., 3.]])
    selected = AdaptiveVerification(2).select(probs, np.array([2, 2]), costs)
    assert selected.tolist() == [1, 1]


def test_glm_flash_anchor_confidences_follow_actual_markov_path():
    from transformers import Qwen3Config

    from lmdeploy.pytorch.model_inputs import BuildModelContext, SpecModelBuildContext
    from lmdeploy.pytorch.models.dspark_heads import compute_dspark_proposal_ids
    from lmdeploy.pytorch.models.patch import build_model_context
    from lmdeploy.pytorch.models.qwen3_dspark import Qwen3DSparkModel

    cfg = Qwen3Config(vocab_size=32, hidden_size=8, num_hidden_layers=0, num_attention_heads=2,
                       num_key_value_heads=1, head_dim=4, draft_vocab_size=32, markov_rank=4,
                       markov_head_type='vanilla', dspark_sample_from_anchor=True,
                       dspark_draft_query_len=8, dspark_num_speculative_tokens=8, adaptive_verification=True,
                       enable_confidence_head=True, confidence_head_with_markov=True)
    ctx = SpecModelBuildContext(target_aux_hidden_state_layers=(19, 27, 31, 35, 39, 43),
                                speculative_mask_token_id=31)
    with build_model_context(BuildModelContext(spec_model_ctx=ctx)):
        model = Qwen3DSparkModel(cfg, ctx_mgr=None, dtype=torch.float32, device='cpu')
    gen = torch.Generator().manual_seed(5236)
    with torch.no_grad():
        for param in model.parameters():
            if param.is_floating_point():
                param.normal_(generator=gen)
    hidden = torch.randn(2, 8, 8, generator=gen)
    ids = torch.full((2, 8), 31)
    ids[:, 0] = torch.tensor([7, 13])
    full = compute_dspark_proposal_ids(model, hidden.flatten(0, 1), ids, 8)
    for width in (8, 3, 1, 5, 2, 4):
        scores = []
        packed = hidden[:, :width].reshape(1, -1, 8)
        tokens = compute_dspark_proposal_ids(model, packed, ids[:, :width], width, scores)
        assert torch.equal(full[:, :width], tokens)
        prev = ids[:, 0]
        for i, score in enumerate(scores):
            markov = model.markov_head.markov_w1(prev)
            expected = model.confidence_head(torch.cat((hidden[:, i], markov), dim=-1)).sigmoid()
            torch.testing.assert_close(score, expected)
            prev = tokens[:, i]
        assert len(scores) == width


def test_dp_calibration_preserves_only_real_log_odds():
    config = SimpleNamespace(dspark=SimpleNamespace(enable_confidence_head=False, sample_from_anchor=True))
    view, extra = make_inputs(2)
    extra.mixed_draft_lengths = True
    extra.output_draft_token_ids[1, 2] = -1
    extra.draft_features = torch.tensor([[1., 2., 3.], [-1., -2., 0.]])
    policy = _policy()
    tp = _policy()
    step = DistributedVerification.prepare(view, extra, 3, policy, config)
    expected = extra.draft_features[:, :2].numpy()
    np.testing.assert_equal(step.fit_features, expected)
    for _ in range(100):
        lengths, accepted = np.array([2, 2]), np.array([2, 0])
        policy.observe(step.fit_features, lengths, accepted)
        tp.observe(expected, lengths, accepted)
    assert policy.slope != .5
    assert policy.bias[0] != -.2 and policy.bias[2] == -.2
    assert policy.slope == tp.slope
    np.testing.assert_equal(policy.bias, tp.bias)
    view.is_dummy = True
    assert DistributedVerification.prepare(view, extra, 3, policy, config).fit_features is None
    view.is_dummy, view.is_decoding = False, False
    assert DistributedVerification.prepare(view, extra, 3, policy, config).fit_features is None
    view.is_decoding = True
    config.dspark.enable_confidence_head = True
    assert DistributedVerification.prepare(view, extra, 3, policy, config).fit_features is None


@pytest.mark.parametrize('tokens,remaining,eos,observed,positive', [
    ([[0, 1, -1, -1], [3, -1, -1, -1]], [8, 8], None, [2, 1, 0], [1, 0, 0]),
    # Three drafts accepted, but the first token is EOS. The other row hits its length limit.
    ([[0, 1, 2, 3], [3, 4, 5, 6]], [8, 2], 0, [2, 1, 0], [2, 1, 0]),
    # The first rejection is observable when the replacement itself is EOS.
    ([[0, 1, -1, -1], [3, 4, 5, 6]], [8, 0], 1, [1, 1, 0], [1, 0, 0]),
    ([[0, 1, 2, 3], [3, 4, 5, 6]], [-1, 1], None, [1, 0, 0], [1, 0, 0]),
])
def test_dp_worker_calibrates_from_verified_output(monkeypatch, tokens, remaining, eos, observed, positive):
    import asyncio
    from unittest.mock import AsyncMock, Mock

    from lmdeploy.pytorch.engine.model_agent import agent as worker
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent, BatchedOutputs
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecStoppingCriteria

    ctx = SimpleNamespace(dist_config=SimpleNamespace(dp=2, attn_tp=1))
    monkeypatch.setattr(worker, 'get_dist_manager', lambda: SimpleNamespace(current_context=lambda: ctx))
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.rank, agent.need_output = 0, True
    agent.cache_engine = agent.kv_connector = agent.memdecode_agent = None
    agent.step_inputs = Mock()
    agent.adaptive = _policy()
    config = SimpleNamespace(dspark=SimpleNamespace(enable_confidence_head=False, sample_from_anchor=True))
    agent.spec_agent = SimpleNamespace(specdecode_config=config)
    view, extra = make_inputs(2)
    view.ssm_state_meta = None
    extra.draft_features = torch.full((2, 3), 4.)
    stop = ARSpecStoppingCriteria(torch.tensor(remaining))
    agent._get_inputs_from_delta = Mock(return_value=(view, extra, stop, Mock()))

    async def gather(inputs, step):
        meta = SimpleNamespace(is_dummy=torch.tensor([0, 1]), is_decoding=torch.tensor([1, 1]),
                               batch_size=torch.tensor([2, 1]), num_tokens=torch.tensor([8, 4]))
        result = step.resolve(inputs, meta, torch.tensor([step.values()] * 2))
        result.dp_meta = SimpleNamespace(dp_is_decoding=True)
        return result, False

    agent._prepare_dp_v1 = gather
    agent._async_model_forward = AsyncMock(return_value={})
    tokens = torch.tensor(tokens)
    words = torch.full((2, 1), eos) if eos is not None else None
    result = SimpleNamespace(output_token_ids=tokens, num_rejected_tokens=(tokens < 0).sum(-1))
    stopped, stop_pos, after = stop.step(tokens[:, 0], words, extra_inputs=result)
    outputs = BatchedOutputs(tokens, stopped, stop_pos=stop_pos)
    agent._generation_outputs = AsyncMock(return_value=(view, extra, after, None, tokens[:, 0], outputs, None))
    agent._push_output = Mock()
    asyncio.run(agent._async_step(None, delta=Mock()))
    assert outputs.verified_lengths.tolist() == [3, 3]
    assert agent.adaptive.steps == 1
    np.testing.assert_equal(agent.adaptive.info[:, -1], observed)
    prediction = agent.adaptive.probabilities(np.full((1, 3), 4.))[0]
    np.testing.assert_allclose(agent.adaptive.info[:, 4] + prediction * observed, positive, atol=1e-6)


@pytest.mark.parametrize('graphs', [False, True])
def test_replay_costs_round_up_only_graph_forwards(graphs):
    policy = AdaptiveVerification(1)
    costs = policy.costs
    costs.use_graphs = graphs
    for b in (1, 16, 32):
        costs.target[b, 1] = b * 10.
        costs.context[b, 1] = b
        costs.draft[b, 1] = b * 100.
    for batch, bucket in [(16, 16), (17, 32), (31, 32), (32, 32)]:
        row = costs.group_costs(batch, 0, 1, 'dspark', 0)
        # Context KV writes always run on the real rows.
        assert row[0, batch] == 110 * (bucket if graphs else batch) + batch


def test_graph_bucket_can_change_tp_verification_groups():
    policy = AdaptiveVerification(1)
    costs = policy.costs
    costs.use_graphs = True
    for b in (1, 16, 32):
        for w in (1, 2):
            costs.target[b, w] = 1. if w == 1 else 4.
            costs.context[b, w] = 0.
        costs.draft[b, 1] = 16. if b == 32 else 1.
    probs = np.ones((17, 1))
    probs[-1] = 0.
    available = np.ones(17, dtype=int)
    replay = costs.group_costs(17, 1, 1, 'dspark', 0)
    np.testing.assert_equal(policy.select(probs, available, replay), [1] * 16 + [0])
    eager = costs.group_costs(17, 1, 1, 'dspark', 0, graph=False)
    assert len(set(policy.select(probs, available, eager))) == 1


def _kpool_policy():
    policy = _policy()
    costs = policy.costs
    costs.use_graphs = True
    costs.kpool_limit = 2051
    for b, width in costs.target:
        costs.target[b, width] = 1. if width == 1 else 100.
        costs.target_all_fit[b, width] = 1.
    return policy


def test_tp_kpool_graph_choice_uses_each_candidate_kv_bound():
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.adaptive = _kpool_policy()
    agent.need_output = True
    config = SimpleNamespace(method='dspark', dspark=SimpleNamespace(enable_confidence_head=True,
                                                                    sample_from_anchor=True))
    agent.spec_agent = SimpleNamespace(specdecode_config=config)
    view, extra = make_inputs(1)
    extra.draft_features = torch.ones(1, 3)
    for bound, best in [(2051, 3), (2052, 2), (2053, 1), (2054, 0), (None, 0), (0, 0), (-1, 0), (2051, 3)]:
        view.max_kv_seqlen = bound
        lengths, _ = agent._verification_lengths(view, extra, 3, False)
        assert lengths.tolist() == [best]


@pytest.mark.parametrize('bound,decoding,expected', [
    (2051, True, 3), (2052, True, 0), (None, True, 0), (2051, False, 0)
])
@pytest.mark.parametrize('graphs', [True, False])
def test_dp_kpool_uses_common_bound_even_if_leader_has_short_context(bound, decoding, expected, graphs):
    config = SimpleNamespace(dspark=SimpleNamespace(enable_confidence_head=True, sample_from_anchor=True))
    policy = _kpool_policy()
    policy.costs.use_graphs = graphs
    views, steps = [], []
    for batch in (4, 2, 1):
        view, extra = make_inputs(batch)
        view.is_dummy = batch == 1
        view.is_decoding = batch != 2 or decoding
        extra.draft_features = torch.ones(batch, 3)
        steps.append(DistributedVerification.prepare(view, extra, 3, policy, config))
        views.append(view)
    votes = torch.tensor([s.values() for s in steps])
    for view, step in zip(views, steps):
        meta = SimpleNamespace(is_decoding=torch.tensor([1, int(decoding), 1]),
                               is_dummy=torch.tensor([0, 0, 1]), batch_size=torch.tensor([4, 2, 1]),
                               max_kv_seqlen=torch.tensor([104, bound, 4]) if bound else None,
                               num_tokens=torch.tensor([16, 8, 4]))
        step.resolve(view, meta, votes)
        assert step.verified == expected


@pytest.mark.parametrize('batch', [16, 17, 31, 32])
def test_target_projection_only_charges_unpadded_tokens(batch):
    policy = AdaptiveVerification(1)
    costs = policy.costs
    costs.use_graphs = True
    for b in (1, 16, 32):
        for w in (1, 2):
            costs.target[b, w] = 10.
            costs.target_projection[b, w] = .25 * b * w
            costs.context[b, w] = 1.
        costs.draft[b, 1] = 1.
    rates = costs.group_costs(batch, 1, 1, 'dspark', 0)
    np.testing.assert_allclose(rates[:, batch], [12 + .25 * batch, 12 + .5 * batch])
    if batch == 17:
        selected = policy.select(np.full((batch, 1), .33), np.ones(batch, dtype=int), rates)
        assert selected.tolist() == [1] * batch


@pytest.mark.parametrize('graph', [False, True])
@pytest.mark.parametrize('next_k', [0, 1, 3])
def test_mtp_replay_buckets_and_unpadded_projection(graph, next_k):
    costs = AdaptiveVerification(1).costs
    costs.use_graphs = graph
    for b in (1, 16, 32):
        for w in (1, 2):
            costs.target[b, w] = .5
            costs.draft[b, w] = b * w
        costs.projection[b, 1] = .1 * b
    table = costs.group_costs(17, 1, next_k, 'qwen3_5_mtp', 0)
    for v in (0, 1):
        expected = .5 + (32 if graph else 17) * (v + 1 + max(0, next_k - 1)) + 1.7 * next_k
        assert table[v, 17] == pytest.approx(expected)


@pytest.mark.parametrize('proposal,expected', [(0, 0), (1, 1)])
def test_mixed_dp_uses_largest_query_batch_and_decode_proposal(proposal, expected):
    config = SimpleNamespace(dspark=SimpleNamespace(enable_confidence_head=True, sample_from_anchor=True))
    views, steps = [], []
    for n in (1, 32):
        policy = AdaptiveVerification(3)
        costs = policy.costs
        costs.use_graphs = True
        for b in (1, 32):
            for w in range(1, 5):
                costs.target[b, w] = .01
                costs.mixed_target[b, w] = w - .1
                costs.context[b, w] = .1
                # Deliberately inconsistent local measurements. Every
                # peer must use the padded query rank's common curve.
                costs.draft[b, w] = .01
                costs.mixed_draft[b, w] = .1 * b if n == 32 and w == 1 else .01
        view, extra = make_inputs(n)
        view.is_decoding = n == 1
        extra.draft_features = torch.full((n, 3), .5)
        steps.append(DistributedVerification.prepare(view, extra, proposal if n == 1 else 3, policy, config))
        views.append(view)
    votes = torch.tensor([s.values() for s in steps])
    for view, step in zip(views, steps):
        meta = SimpleNamespace(is_decoding=torch.tensor([1, 0]), is_dummy=torch.tensor([0, 0]),
                               batch_size=torch.tensor([1, 32]), num_tokens=torch.tensor([4, 128]))
        step.resolve(view, meta, votes)
        assert (step.proposal, step.verified) == (proposal, expected)

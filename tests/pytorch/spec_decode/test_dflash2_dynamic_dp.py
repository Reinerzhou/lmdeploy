# Copyright (c) OpenMMLab. All rights reserved.
"""Shared DFlash2 windows for four replicas with two attention ranks each."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch
from test_dflash2_dynamic import _extra

from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync
from lmdeploy.pytorch.spec_decode.adaptive_verification import AdaptiveVerification, DistributedVerification
from lmdeploy.pytorch.strategies.base.model_inputs import make_dummy_inputs


def _policy():
    policy = AdaptiveVerification(7)
    costs = policy.costs
    costs.use_graphs = True
    for batch in (1, 4):
        for width in range(1, 9):
            costs.target[batch, width] = batch + width
            costs.mixed_target[batch, width] = batch + width + 1
            costs.target_all_fit[batch, width] = batch + width / 2
            costs.context[batch, width] = .1
        for width in (6, 8):
            costs.draft[batch, width] = batch * 2.
            costs.mixed_draft[batch, width] = batch * 3.
            costs.projection[batch, width] = batch * .5
    costs.kpool_limit = 512
    return policy


def _decode(batch):
    rows = torch.arange(1, batch + 1)
    extra = _extra(rows.tolist(), 7)
    view = make_dummy_inputs(batch, 8, True)
    view.is_dummy = False
    view.input_ids = torch.cat((rows[:, None] + 1, extra.output_draft_token_ids), 1).reshape(1, -1)
    return view, extra


def test_head_and_anchor_charged_at_padded_query_batch():
    costs = _policy().costs
    eager, replay = torch.tensor(costs.block_query_times(2, 7, 1, 'dflash')).view(2, 8)
    assert eager.tolist() == [0, -1, -1, -1, -1, 7000000, -1, 7000000]
    assert replay.tolist() == [0, -1, -1, -1, -1, 10000000, -1, 10000000]
    # The local TP projection sees two real rows while the transformer
    # still replays its four-row graph. Mixed eager cost is unchanged.
    costs.local_draft_head = True
    local, smaller = torch.tensor(costs.block_query_times(2, 7, 1, 'dflash')).view(2, 8)
    torch.testing.assert_close(eager, local)
    assert smaller.tolist() == [0, -1, -1, -1, -1, 9000000, -1, 9000000]


@pytest.mark.parametrize('full,score,want', [(True, -40., 5), (False, -40., 0), (False, 40., 5)])
@pytest.mark.parametrize('prefill', [True, False])
def test_shared_prefix_constrained_by_other_replica(full, score, want, prefill):
    policy = _policy()
    config = SimpleNamespace(method='dflash')
    views, votes = [], []
    batches = [1, 1, 3, 3, 4, 4, 2, 2]
    for rank, batch in enumerate(batches):
        view, extra = _decode(batch)
        owner = rank % 2 == 0
        view.is_dummy = rank in (4, 5) and not prefill
        view.is_decoding = rank not in (4, 5) or not prefill
        # Replica 0 is switching from K=5. Its verification prefix must
        # constrain the leader even if the two disagree about the mode.
        if rank < 2:
            extra.output_draft_token_ids[:, 5:] = -1
            extra.mixed_draft_lengths = True
            extra.common_draft_length = 5
        leader = rank == 2
        if not owner:
            extra.proposal = None
        extra.draft_features = torch.full((batch, 7), score) if leader and not full else None
        step = DistributedVerification.prepare(view, extra, 7 if leader else 5, policy, config,
                                               owner=owner, full_window=full if leader else owner)
        assert (step.fit_features is not None) == (leader and not full)
        assert bool(sum(step.expected)) == (leader and not full)
        views.append(view)
        votes.append(step)
    gathered = torch.tensor([step.values() for step in votes])
    for rank, (view, step) in enumerate(zip(views, votes)):
        meta = SimpleNamespace(batch_size=torch.tensor(batches), num_tokens=torch.tensor(batches) * 8,
                               is_decoding=torch.tensor([v.is_decoding for v in views]),
                               is_dummy=torch.tensor([v.is_dummy for v in views]),
                               max_kv_seqlen=torch.full((8,), 256))
        old = step.extra.proposal
        out = step.resolve(view, meta, gathered)
        assert step.proposal == 7 and step.limit == 5 and step.verified == want and step.full_window is full
        assert step.extra.draft_length == 7
        assert meta.num_tokens.tolist() == [b * (1 + want if v.is_decoding else 8) for b, v in zip(batches, views)]
        torch.testing.assert_close(meta.num_tokens, meta.draft_num_tokens)
        assert out.max_q_seqlen == (want + 1 if view.is_decoding else 8)
        if old is not None and view.is_decoding and not view.is_dummy:
            rows = torch.arange(1, batches[rank] + 1)
            q = step.extra.proposal
            q.validate(step.extra.output_draft_token_ids, out.input_ids.reshape(len(rows), -1), rows * 2, rows)
            torch.testing.assert_close(q.candidate_probs, old.candidate_probs[:, :want])
            assert old.selected_ids.size(1) == 7


@pytest.mark.parametrize('local,leader,case,measured', [
    ((7, True), (7, True), 'normal', True),
    ((7, False), (7, False), 'normal', True),
    ((7, True), (7, False), 'normal', False),
    ((7, False), (7, True), 'normal', False),
    ((7, True), (5, True), 'normal', False),
    ((5, False), (5, False), 'reindex', False),
    ((7, False), (7, False), 'prefill', False),
    ((7, True), (7, True), 'short_peer', False),
    ((7, False), (7, False), 'short_peer', False),
    ((7, False), (7, False), 'low_score', True),
])
def test_dp_step_only_times_executed_mode(monkeypatch, local, leader, case, measured):
    from lmdeploy.pytorch.engine.model_agent import agent as worker

    ctx = SimpleNamespace(dist_config=SimpleNamespace(dp=4, attn_tp=2))
    monkeypatch.setattr(worker, 'get_dist_manager', lambda: SimpleNamespace(current_context=lambda: ctx))
    timer = Mock()
    monkeypatch.setattr(worker, '_DecodeStepTimer', timer)
    agent = worker.BaseModelAgent.__new__(worker.BaseModelAgent)
    agent.rank, agent.need_output = 0, True
    agent.cache_engine = agent.kv_connector = agent.memdecode_agent = None
    agent.step_inputs = Mock()
    agent.adaptive = _policy()
    cfg = SimpleNamespace(method='dflash', auto_k_profile=[(1, 7), (4, 5)])
    agent.spec_agent = SimpleNamespace(specdecode_config=cfg)
    view, extra = _decode(1)
    prefill = case == 'prefill'
    score = -40. if case == 'low_score' else 40.
    if case == 'reindex':
        # A reindex dropped every shorter row, so the actual valid
        # prefix is wider than the historical lower bound after a merge.
        extra.mixed_draft_lengths = True
        extra.common_draft_length = 5
    extra.draft_features.fill_(score)
    stop = SimpleNamespace(num_appendable_ids=torch.tensor([32]))
    agent._get_inputs_from_delta = Mock(return_value=(view, extra, stop, Mock()))

    async def gather(inputs, step):
        other, drafts = _decode(2)
        drafts.draft_features.fill_(score)
        if case == 'short_peer':
            drafts.output_draft_token_ids[:, 5:] = -1
            drafts.mixed_draft_lengths = True
            drafts.common_draft_length = 5
        peer = DistributedVerification.prepare(other, drafts, leader[0], agent.adaptive, cfg, full_window=leader[1])
        meta = SimpleNamespace(is_dummy=torch.tensor([0, 0, 0]), is_decoding=torch.tensor([1, 1, int(not prefill)]),
                               batch_size=torch.tensor([1, 2, 1]), num_tokens=torch.tensor([8, 16, 8]))
        result = step.resolve(inputs, meta, torch.tensor([step.values(), peer.values(), step.values()]))
        result.dp_meta = SimpleNamespace(dp_is_decoding=not prefill)
        return result, False

    agent._prepare_dp_v1 = gather
    agent._async_model_forward = AsyncMock(return_value={})
    width = {'low_score': 0, 'short_peer': 5}.get(case, leader[0] if leader[1] else 7)
    tokens = torch.zeros(1, 1 + width, dtype=torch.long)
    outputs = worker.BatchedOutputs(tokens, torch.tensor([False]), stop_pos=torch.tensor([-1]))
    agent._generation_outputs = AsyncMock(return_value=(view, extra, Mock(), None, tokens[:, 0], outputs, None))
    agent._push_output = Mock()
    asyncio.run(agent._async_step(None, delta=Mock(), speculative_k=local[0], speculative_full_window=local[1]))
    assert outputs.spec_decode_ms is (timer.return_value if measured else None)
    assert (outputs.verified_lengths is None) == leader[1]
    if not leader[1]:
        assert outputs.verified_lengths.item() == width
    assert agent.adaptive.steps == int(not leader[1] and not local[1] and case != 'low_score')


@pytest.mark.parametrize('active,start,turns', [(1, 1, 0), (3, 5, 3), (7, 8, 0), (15, 11, 1),
                                               (16, 1, 7), (26, 16, 0), (31, 13, 3)])
def test_aligned_refills_keep_a_local_deadline(active, start, turns):
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.config = SimpleNamespace(dp=4, max_batches=32, max_prefill_token_num=8192, prefill_interval=16,
                                   auto_k_profile=[(1, 7), (16, 5)])
    maker._decode_count = 0
    maker._has_pending_last_long_context_chunk = lambda: False
    maker._last_forward_kind = 'decode'
    maker.scheduler = SimpleNamespace(has_waiting=lambda: True, num_ready=lambda: 0, num_running=lambda: active,
                                     waiting=[SimpleNamespace(num_token_ids=700)])
    maker.observe_dp_round(start - 1)
    for _ in range(turns):
        assert not maker.do_prefill_default()
        maker._advance_dp_round(None)
    assert maker.do_prefill_default()
    maker._decode_count = 0
    for _ in range(3 if active < 16 else 7):
        maker.observe_dp_round(0)
        if maker.do_prefill_default():
            break
    assert maker.do_prefill_default()
    maker._advance_dp_round(SimpleNamespace(is_dummy=True))
    assert maker._next_dp_round is None


@pytest.mark.parametrize('tokens,count,profile,turns', [(4096, 1, True, 0), (700, 3, True, 0),
                                                       (700, 1, False, 0), (700, 1, True, 1)])
def test_alignment_respects_waiting_and_interval(tokens, count, profile, turns):
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.config = SimpleNamespace(dp=4, max_batches=32, max_prefill_token_num=8192, prefill_interval=1,
                                   auto_k_profile=[(1, 7)] if profile else None)
    maker._decode_count = 0
    maker._has_pending_last_long_context_chunk = lambda: False
    maker.scheduler = SimpleNamespace(has_waiting=lambda: True, num_ready=lambda: 0, num_running=lambda: 4,
                                     waiting=[SimpleNamespace(num_token_ids=tokens)] * count)
    maker.observe_dp_round(0)
    if turns:
        assert not maker.do_prefill_default()
    assert maker.do_prefill_default()

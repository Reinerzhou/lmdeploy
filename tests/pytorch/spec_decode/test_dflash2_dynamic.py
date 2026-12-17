# Copyright (c) OpenMMLab. All rights reserved.
"""DFlash2 variable-width state and selection contracts."""
import asyncio
from argparse import ArgumentParser
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.cli.utils import ArgumentHelper, get_speculative_config
from lmdeploy.messages import SpeculativeConfig
from lmdeploy.pytorch.compact_state import SSMStateCursor, SSMStateMetadata
from lmdeploy.pytorch.engine.logits_process import SamplingInputsDelta
from lmdeploy.pytorch.model_inputs import ModelInputsDelta
from lmdeploy.pytorch.models.qwen3_dflash2 import CandidateSelector, DFlash2DraftModel, DFlash2SelectorGraph
from lmdeploy.pytorch.spec_decode.adaptive_verification import ForwardCosts
from lmdeploy.pytorch.spec_decode.proposal import CandidateProposal
from lmdeploy.pytorch.spec_decode.proposers.base import ProposalContext
from lmdeploy.pytorch.spec_decode.proposers.dflash import DFlash
from lmdeploy.pytorch.spec_decode.verification import AutoSpeculativePolicy, select_verification_inputs
from lmdeploy.pytorch.spec_decode.verification_groups import merge_verification_groups
from lmdeploy.pytorch.strategies.ar_spec.model_agent import (
    ARSpecExtraInputs,
    ARSpecModelAgentStrategy,
    ARSpecStoppingCriteria,
)
from lmdeploy.pytorch.strategies.ar_spec.step_inputs import ARSpecStepInputs
from lmdeploy.pytorch.strategies.base.model_inputs import make_dummy_inputs


def test_dynamic_block_includes_anchor():
    parser = ArgumentParser()
    ArgumentHelper.add_spec_group(parser)
    args = ['--speculative-algorithm', 'dflash', '--speculative-dflash-block-size', '8',
            '--speculative-auto-k', '--enable-adaptive-verification', '--speculative-auto-k-profile']
    cfg = get_speculative_config(parser.parse_args([*args, '[[1,7],[64,5],[128,3]]']))
    assert cfg.num_speculative_tokens == 7
    assert cfg.auto_k_profile[-1] == [128, 3]
    with pytest.raises(ValueError):
        get_speculative_config(parser.parse_args([*args, '[[1,8]]']))
    with pytest.raises(ValueError, match='DFlash2'):
        SpeculativeConfig('dflash', auto_k=True)
    assert SpeculativeConfig('dflash', dflash_block_size=8).num_speculative_tokens == 7


@pytest.mark.parametrize('rows,committed,steps', [(1, 6, 256), (2, 6, 128), (3, 6, 128), (4, 6, 64),
                                                 (1, 3, 64), (128, 6, 64)])
def test_productive_blocks_probe_by_row_support(rows, committed, steps):
    policy = AutoSpeculativePolicy(7, [(1, 7), (64, 5), (128, 7)], dflash=True)
    for _ in range(steps):
        assert policy.select_step(rows) == (7, True)
        policy.observe(torch.ones(rows, committed), None, 1., proposal_k=7)
    assert policy.select_step(rows) == (7, False)
    assert policy.trials[rows].threshold == pytest.approx(committed * 1.03)


def test_recent_rejections_end_low_load_hold():
    policy = AutoSpeculativePolicy(7, [(1, 7), (64, 5)], dflash=True)
    for n in (8, 8, 2):
        for _ in range(64):
            assert policy.select_step(1) == (7, True)
            policy.observe(torch.ones(1, n), None, 1., proposal_k=7)
    assert policy.select_step(1) == (7, False)


def _extra(rows, k):
    seq = torch.tensor(rows)
    ids = seq[:, None] + torch.arange(k)[None, :]
    candidates = torch.stack((ids, ids + 1), -1)
    probs = torch.tensor([.75, .25]).expand_as(candidates)
    q = CandidateProposal(candidates, probs, ids.clone(), seq + 1, seq * 2, seq > 0, seq)
    return ARSpecExtraInputs(output_draft_token_ids=ids, draft_features=ids.float(),
                             num_rejected_tokens=torch.zeros_like(seq), proposal=q, preserve_drafts=True)


@pytest.mark.parametrize('order', [[0, 1, 2], [2, 1, 0], [1, 2], []])
@pytest.mark.parametrize('mirror', [True, False])
def test_dflash2_reindex_identity_preserves_only_retained_rows(order, mirror):
    rows = torch.tensor([1, 3, 5])
    extra = _extra(rows.tolist(), 7)
    extra.target_logits = torch.ones(3, 8, 16)
    extra.draft_length = 5
    inputs = make_dummy_inputs(3, 8, True)
    inputs.is_dummy = False
    inputs.input_ids = torch.cat((rows[:, None] + 1, extra.output_draft_token_ids), 1).reshape(1, -1)
    inputs.state_offsets = rows
    inputs.history_lengths = rows * 2
    inputs.mrope_pos_ids = torch.arange(72).reshape(3, 24)
    bank = torch.arange(27).reshape(3, 9)
    inputs.ssm_state_meta = SSMStateMetadata(bank, bank[:, 0].contiguous(), bank[:, 1:].contiguous())
    sampling = SamplingInputsDelta(num_ignore_eos=rows, random_offsets=rows.clone())
    steps = ARSpecStepInputs(model_inputs=inputs, extra_inputs=extra, sampling_delta=sampling,
                             stopping_criteria=ARSpecStoppingCriteria(rows + 30), _num_spec_tokens=7)
    idx = torch.tensor(order, dtype=torch.long)
    blocks = idx[:, None] + 11
    delta = ModelInputsDelta(indices=idx, indice_cpu=idx.numpy() if mirror else None, block_offsets=blocks,
                             max_q_seqlen=8, max_kv_seqlen=40, sum_kv_seqlen=40 * len(order),
                             num_ignored_history=idx + 10)
    steps.apply_delta(delta)
    retained = steps.extra_inputs
    out = steps.model_inputs
    reused = mirror and order == [0, 1, 2]
    assert (retained.proposal is extra.proposal) == reused
    assert (out.ssm_state_meta is inputs.ssm_state_meta) == reused
    assert retained.target_logits is None and retained.draft_length is None
    assert out.block_offsets is blocks and out.max_kv_seqlen == 40
    torch.testing.assert_close(out.num_ignored_history, idx + 10)
    torch.testing.assert_close(out.ssm_state_meta.state_ids, bank[idx])
    torch.testing.assert_close(out.mrope_pos_ids, inputs.mrope_pos_ids.view(3, 3, 8)[:, idx].reshape(3, -1))
    torch.testing.assert_close(steps.stopping_criteria.num_appendable_ids, rows[idx] + 30)
    torch.testing.assert_close(steps.sampling_delta.random_offsets, rows[idx])
    steps.sampling_delta.random_offsets.add_(1)
    torch.testing.assert_close(sampling.random_offsets, rows)
    retained.proposal.validate(retained.output_draft_token_ids, out.input_ids.reshape(-1, 8), out.history_lengths,
                               rows[idx])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA compact state rebinding')
def test_dflash2_identity_rebinds_fresh_cuda_bank():
    with torch.device('cuda'):
        rows = torch.tensor([1, 3, 5])
        extra = _extra([1, 3, 5], 7)
        bank = torch.arange(10, 37).reshape(3, 9)
        inputs = make_dummy_inputs(3, 8, True, device='cuda')
        inputs.is_dummy = False
        inputs.state_offsets = rows
        inputs.ssm_state_meta = SSMStateMetadata(bank, bank[:, 0].contiguous(), bank[:, 1:].contiguous(),
                                                partial_bank=True)
        steps = ARSpecStepInputs(model_inputs=inputs, extra_inputs=extra, _num_spec_tokens=7,
                                 stopping_criteria=ARSpecStoppingCriteria(rows + 30),
                                 sampling_delta=SamplingInputsDelta(num_ignore_eos=rows, random_offsets=rows.clone()),
                                 ssm_state_cursor=SSMStateCursor(8))
        delta = ModelInputsDelta(torch.arange(3), rows[:, None], torch.arange(3, device='cpu').numpy(),
                                 8, 40, 120, ssm_state_ids=bank + 100)
    steps.apply_delta(delta)
    state = steps.model_inputs.ssm_state_meta
    assert steps.extra_inputs.proposal is extra.proposal
    assert not state.partial_bank and inputs.ssm_state_meta.partial_bank
    torch.testing.assert_close(state.state_ids, delta.ssm_state_ids)
    torch.testing.assert_close(state.input_state_ids, bank[:, 0])
    torch.testing.assert_close(inputs.ssm_state_meta.state_ids, bank)


@pytest.mark.parametrize('left,right', [(3, 7), (7, 5), (7, 7)])
def test_reindex_and_slice_keep_conditional_q(left, right):
    extra = _extra([4, 2], left).merge(_extra([1], right))
    assert extra.output_draft_token_ids.shape == (3, max(left, right))
    assert torch.equal(extra.output_draft_token_ids, extra.proposal.selected_ids)
    assert (extra.proposal.candidate_probs.sum(-1) == (extra.output_draft_token_ids >= 0)).all()
    current = extra.select_rows(torch.tensor([2, 0]))
    rows = torch.tensor([1, 4])
    inputs = make_dummy_inputs(2, 8, True)
    inputs.input_ids = torch.cat((rows[:, None] + 1, rows[:, None] + torch.arange(7)), 1).view(1, -1)
    for k in (0, 1, min(left, right)):
        window, selected = select_verification_inputs(inputs, current, k)
        q = selected.proposal
        assert q.selected_ids.shape == (2, k)
        q.validate(selected.output_draft_token_ids, window.input_ids.reshape(2, k + 1), rows * 2, rows)
        scratch = torch.full((3, 7, 16), -1.)
        dense = q.dense(16, scratch)
        assert dense.is_contiguous()
        torch.testing.assert_close(dense.sum(-1), torch.ones(2, k))
        assert (scratch.view(-1)[dense.numel():] == -1).all()
    assert current.proposal.selected_ids.size(1) == max(left, right)


@pytest.mark.parametrize('k', [0, 5, 7])
def test_verification_views_read_owned_proposal_without_recopying(k, monkeypatch):
    extra = _extra([4, 2], 7)
    saved = extra.proposal.clone()
    inputs = make_dummy_inputs(2, 8, True)
    monkeypatch.setattr(CandidateProposal, 'clone', lambda self: pytest.fail('proposal was copied'))
    model_inputs, view = select_verification_inputs(inputs, extra, k)
    logits = torch.randn(1, 2 * (k + 1), 16)
    strategy = ARSpecModelAgentStrategy.__new__(ARSpecModelAgentStrategy)
    sliced = strategy.slice_extra_inputs(view, model_inputs, dict(logits=logits))
    assert sliced is not view and sliced.proposal is view.proposal
    assert sliced.target_logits.shape == logits.shape[1:] and view.target_logits is None
    assert sliced.proposal.selected_ids.shape == (2, k)
    sliced.proposal.dense(16)
    consumed = sliced.clone(proposal=None)
    assert consumed.proposal is None
    torch.testing.assert_close(extra.proposal.selected_ids, saved.selected_ids)
    torch.testing.assert_close(extra.proposal.candidate_probs, saved.candidate_probs)


def test_grouped_verification_restores_fresh_proposals():
    results = []
    for rows, width in [([2], 1), ([1, 3], 4)]:
        extra = _extra(rows, 5)
        extra.output_token_ids = torch.ones(len(rows), width, dtype=torch.long)
        remaining = ARSpecStoppingCriteria(num_appendable_ids=torch.tensor(rows))
        results.append((extra, remaining, extra.proposal.anchor_ids, None, None))
    extra = merge_verification_groups(results, [1, 0, 2], 8, ARSpecModelAgentStrategy(7))[0]
    rows = torch.tensor([1, 2, 3])
    extra.proposal.validate(extra.output_draft_token_ids, extra.next_token_ids[:, None], rows * 2, rows)
    torch.testing.assert_close(extra.draft_features, _extra([1, 2, 3], 5).draft_features)
    assert extra.num_rejected_tokens.tolist() == [4, 7, 4]


def test_dflash_warmup_and_costs_include_anchor():
    config = SimpleNamespace(num_speculative_tokens=7, target_layer_ids=(1, 4),
                             auto_k_profile=[(1, 7), (32, 5), (64, 3)])
    plan = DFlash(config).get_warmup_plan(4, SimpleNamespace(hidden_size=16), [1, 4],
                                          SimpleNamespace(block_size=64, max_prefill_token_num=8192))
    assert [(case.batch_size, case.max_q_seqlen) for case in plan.cases if case.is_decoding] == [
        (b, k + 1) for b in [1, 4] for k in (7, 5, 3)]
    costs = ForwardCosts(target={(1, n): 2 for n in range(1, 9)}, context={(1, n): n for n in range(1, 9)},
                         draft={(1, n): 3 * n for n in (4, 6, 8)}, projection={(1, n): n for n in (4, 6, 8)})
    assert costs.group_costs(1, 7, 5, 'dflash', 1)[2, 1] == 2 + 3 + 18 + 6


def _selector(adaptive, device='cpu'):
    cfg = SimpleNamespace(hidden_size=8, vocab_size=16, adaptive_verification=adaptive,
                          dflash_config={'selector_rank': 4, 'selector_top_k': 4})
    selector = CandidateSelector(cfg, dtype=torch.float32, device=device)
    for parameter in selector.parameters():
        parameter.data.normal_(std=.1)
    return selector


@pytest.mark.parametrize('k', [1, 3, 5, 7])
@pytest.mark.parametrize('rank', [0, 1])
def test_variable_width_proposal(monkeypatch, k, rank):
    from lmdeploy.pytorch.spec_decode.proposers import dflash
    monkeypatch.setattr(dflash, 'get_tp_world_rank', lambda _: (2, rank))
    proposer = DFlash(SimpleNamespace(num_speculative_tokens=7, mask_token_id=9))
    proposer.adaptive_verification = True
    torch.manual_seed(4)
    selector = _selector(True)
    # Exercise real candidate selection on CPU with its reference RNG.
    # The captured GPU test below uses the production stateless RNG path.
    proposer.model = SimpleNamespace(select_proposal=lambda *args: selector.select(*args[:5]))
    inputs = make_dummy_inputs(2, 4, True)
    inputs.is_dummy = False
    inputs.history_lengths[:] = torch.tensor([16, 9])
    anchors = torch.tensor([3, 6])
    extra = ARSpecExtraInputs(next_token_ids=anchors, draft_length=k, target_hidden_states=torch.zeros(1, 8, 8))
    sampling = SimpleNamespace(max_top_k=1, sequence_ids=torch.tensor([7, 9]), temperature=None, random_seeds=None,
                               random_offsets=None, response_formats=None, session_ctx=None)
    hidden = torch.randn(1, 2 * (k + 1), 8)
    logits = torch.randn(1, 2 * k, 16)

    def forward(query, cache_engine):
        assert query.seq_length.tolist() == [k + 1, k + 1]
        assert query.input_ids.view(2, k + 1)[:, 0].tolist() == anchors.tolist()
        return dict(hidden_states=hidden)

    proposer._forward = forward
    proposer.get_logits = lambda value: logits
    proposer._materialize_context = lambda *a: None
    monkeypatch.setattr('lmdeploy.pytorch.spec_decode.adaptive_verification.profile_forward',
                        lambda fn: 1.5 if fn() is None else 0.)
    assert proposer.profile_head(hidden, 2, k) == 1.5
    result = asyncio.run(proposer.propose(inputs, extra, sampling, ProposalContext(object(), k)))
    assert result.output_draft_token_ids.shape == result.draft_features.shape == (2, k)
    if rank:
        assert result.proposal is None
        return
    result.proposal.validate(result.output_draft_token_ids, anchors[:, None], torch.tensor([20, 13]),
                             sampling.sequence_ids)
    top, candidates = logits.view(2, k, -1).topk(selector.top_k)
    previous = torch.cat([anchors[:, None], result.output_draft_token_ids[:, :-1]], dim=1)
    query = selector.hidden_projection(hidden.view(2, k + 1, 8)[:, 1:]) * selector.predecessor_codebook[previous]
    scores = top + (query[:, :, None] * selector.successor_codebook[candidates]).sum(-1)
    features = torch.logit(scores.double().softmax(-1).amax(-1)).clamp(-40, 40)
    torch.testing.assert_close(result.draft_features, features.float(), atol=1e-6, rtol=1e-5)
    selector.adaptive_verification = False
    baseline = selector.select(hidden.view(2, k + 1, 8)[:, 1:], logits.view(2, k, -1), anchors,
                               torch.ones(2), torch.ones(2, dtype=torch.bool))
    for current, expected in zip((result.output_draft_token_ids, result.proposal.candidate_ids,
                                  result.proposal.candidate_probs), baseline):
        torch.testing.assert_close(current, expected)


def test_conditional_confidence_temperature_ties_and_invalid():
    scores = torch.tensor([[[1., 1., 1.], [100., 40., 0.], [7., -torch.inf, -torch.inf],
                            [0., 0., 2.], [4., torch.nan, 0.], [4., torch.inf, 0.], [-torch.inf] * 3]])
    temperature = torch.tensor([.5, 0., 2.])
    feature = _selector(True)._confidence_feature(scores.expand(3, -1, -1), temperature)
    expected = torch.tensor([[0., 40., 40., v] for v in [4., 2., 1.]])
    expected[2, 1] = 30.
    expected[:, [0, 3]] -= torch.tensor(2.).log()
    torch.testing.assert_close(feature[:, :4], expected)
    assert feature[:, 4:].isnan().all()


@pytest.mark.parametrize('adaptive,top_k', [(True, 4), (True, 1), (False, 4)])
@pytest.mark.parametrize('steps', [5, 7])
@torch.inference_mode()
def test_selector_replay_matches_padded_selection_on_cpu(monkeypatch, adaptive, top_k, steps):
    import lmdeploy.pytorch.nn.multinomial_sampling as sampling

    # Exercise the same mixed-policy inputs without a device-specific sampler.
    def sample(scores, seeds, offsets, order):
        idx = (seeds + offsets) % scores.size(-1)
        return order.gather(-1, idx[:, None]).squeeze(-1)

    monkeypatch.setattr(sampling, 'multinomial_sampling', sample)
    torch.manual_seed(91)
    selector = _selector(adaptive)
    selector.top_k = top_k
    graph = DFlash2SelectorGraph(selector, 4, steps, 8, 16, torch.float32, torch.bfloat16, 'cpu')

    def replay():
        graph.outputs = graph._run()

    graph.graph = SimpleNamespace(replay=replay)
    if adaptive:
        assert graph.logits is None
        assert graph.candidates.shape == graph.unary.shape == (4, steps, top_k)
        addresses = graph.candidates.data_ptr(), graph.unary.data_ptr()
    previous = None
    for n in (4, 1, 3, 2):
        rows = torch.arange(n)
        logits = torch.randn(n, steps, 16)
        logits[:, :, :2] = 3.  # Also cover ties after FP32 to BF16 conversion.
        args = (torch.randn(n, steps, 8), logits, rows, torch.ones(n), rows % 2 == 0, rows + 13, rows + 9)
        actual = graph.replay(*args)
        expected = selector.select(args[0], logits.bfloat16(), *args[2:])
        torch.testing.assert_close(actual, expected)
        if adaptive:
            assert addresses == (graph.candidates.data_ptr(), graph.unary.data_ptr())
        if previous is not None:
            torch.testing.assert_close(*previous, atol=0, rtol=0)
        previous = actual, tuple(value.clone() for value in actual)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA graph replay')
def test_selector_graph_switches_width_without_aliasing():
    torch.manual_seed(17)
    selector = _selector(True, 'cuda')
    model = SimpleNamespace(selector_graphs={}, candidate_selector=selector)
    with torch.inference_mode():
        for batch in (1, 4):
            for k in (7, 5, 3):
                graph = DFlash2SelectorGraph(selector, batch, k, 8, 16, torch.float32, torch.float32, 'cuda')
                graph.capture()
                model.selector_graphs[batch, k] = graph
        previous = None
        for n, k in ((1, 7), (3, 3), (2, 5), (1, 3), (4, 7)):
            args = [torch.randn(n, k, 8, device='cuda'), torch.randn(n, k, 16, device='cuda'),
                    torch.arange(n, device='cuda'), torch.ones(n, device='cuda'),
                    torch.arange(n, device='cuda') % 2 == 0, torch.arange(n, device='cuda') + 9,
                    torch.arange(n, device='cuda') + 3]
            actual = DFlash2DraftModel.select_proposal(model, *args)
            expected = selector.select(*args)
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a, b)
            if previous is not None:
                for a, b in zip(*previous):
                    torch.testing.assert_close(a, b)
            previous = actual, [part.clone() for part in actual]

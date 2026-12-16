# Copyright (c) OpenMMLab. All rights reserved.
"""DFlash2 AV policy, device layout, distributed admission, and recovery."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lmdeploy.pytorch.compact_state import SSMStateMetadata
from lmdeploy.pytorch.spec_decode.packed_verification import (
    AcceptanceEstimator,
    DraftConfidence,
    PackedBatch,
    PackedState,
    PackedVerification,
    VerificationLayout,
    allocate_prefixes,
    capture_sizes,
    choose_budget,
    cost_table,
    padded_tokens,
)
from lmdeploy.pytorch.spec_decode.reject_sampler import RejectionSampler
from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs
from lmdeploy.pytorch.strategies.base.model_inputs import make_dummy_inputs


def test_fit_against_direct_newton_solve():
    # The reference builds a full, regularized logistic-regression matrix.
    fit = AcceptanceEstimator(7, 'cpu')
    design, residual, weights = [], [], []
    rng = np.random.default_rng(42)
    for i in range(100):
        x = rng.normal(0, 1.3, (8, 7)).astype(np.float32)
        x[i % 8, i % 7] = np.nan
        verified = rng.integers(0, 8, 8)
        accepted = rng.integers(0, verified + 1)
        features = torch.from_numpy(x)
        predicted = fit.predict(features)
        assert predicted[~features.isfinite()].eq(0.).all()
        for row in range(8):
            for k in range(min(verified[row], accepted[row] + 1)):
                if not np.isfinite(x[row, k]):
                    continue
                design.append([x[row, k], *np.eye(7)[k]])
                prob = 1 / (1 + np.exp(.2 - x[row, k] * .5))
                residual.append(int(k < accepted[row]) - prob)
                weights.append(prob*(1 - prob))
        fit.step(features, predicted, torch.from_numpy(verified), torch.from_numpy(accepted))
        if i < 99:
            assert fit.slope.item() == .5
            torch.testing.assert_close(fit.bias, torch.full((7,), -.2))
    mat = np.stack(design)
    info = (mat.T * weights) @ mat + np.eye(8) * .001
    grad = mat.T @ residual
    delta = np.linalg.solve(info, grad)[0] * len(mat) / (len(mat) + 50.)
    if delta < -.5:
        delta = 0.
    counts = mat[:, 1:].sum(0)
    bias = (grad[1:] - info[1:, 0]*delta) / info.diagonal()[1:] * counts / (counts + 50.)
    assert fit.slope.item() == pytest.approx(.5 + delta, abs=2e-6)
    np.testing.assert_allclose(fit.bias, bias - .2, atol=2e-6)
    assert not fit.stats.any() and fit.steps == 0


def test_observe_only_graded_positions():
    fit = AcceptanceEstimator(4, 'cpu')
    x = torch.zeros(4, 4)
    x[1, 0] = float('nan')
    fit.step(x, fit.predict(x), torch.tensor([4, 4, 2, 0]), torch.tensor([0, 1, 2, 0]))
    assert fit.stats[-1].tolist() == [2, 2, 0, 0]
    assert fit.stats.isfinite().all()
    fit.stats[3].fill_(-1e5)
    fit._refit()
    assert fit.slope.item() == .5
    fit.stats[3].fill_(float('inf'))
    fit._refit()
    assert fit.slope.item() == .5 and fit.bias.isfinite().all()


def test_cost_table_graph_buckets_and_eager_tail():
    table = cost_table({2: 2., 4: 1., 8: 4., 12: 7., 16: 9.}, 18, 8)
    np.testing.assert_equal(table, [2]*5 + [4]*4 + [7]*4 + [7.5, 8., 8.5, 9., 9.5, 10.])
    assert cost_table({1: 0.}, 4, 1).min() == 1e-6
    with pytest.raises(ValueError):
        cost_table({}, 8, 8)


@pytest.mark.parametrize('batch', [1, 3, 8, 32])
def test_budget_and_current_prefixes(batch):
    rng = np.random.default_rng(2026)
    for _ in range(32):
        current, stale = rng.choice([0., .25, .5, .75, 1.], (2, batch, 7)).astype(np.float32)
        cap = rng.integers(0, 8, batch)
        draft = .2 + np.arange(batch + 1) * .1
        verify = .3 + np.arange(batch * 8 + 1) * .3
        def ranked(prob):
            return sorted([(-np.prod(prob[i, :k+1]), i, k) for i, n in enumerate(cap)
                           for k in range(n)])
        scores = ranked(stale)
        gain = [batch]
        for score, _, _ in scores:
            gain.append(gain[-1] - score)
        expected = max(range(len(gain)), key=lambda j: gain[j] / (draft[batch] + verify[batch + j]))
        assert choose_budget(stale, cap, draft, verify) == expected
        for budget in [0, expected, int(cap.sum()), int(cap.sum() // 2)]:
            counts = np.bincount([i for _, i, _ in ranked(current)[:budget]], minlength=batch)
            actual = allocate_prefixes(torch.from_numpy(current), torch.from_numpy(cap), budget)
            np.testing.assert_equal(actual.numpy(), counts)


def test_confidence_history_and_merged_request_order():
    def make(prob, remaining, step, last=None):
        p = torch.tensor(prob)[:, None].repeat(1, 7)
        conf = DraftConfidence.publish(p, torch.tensor(remaining), step, last)
        return ARSpecExtraInputs(output_draft_token_ids=torch.zeros_like(p).long(),
                                 num_rejected_tokens=torch.zeros(len(prob), dtype=torch.long),
                                 draft_confidence=conf, preserve_drafts=True)
    first = make([.2, .1], [99, 18], 0)
    old = make([.4, .3], [5, 0], 1, first.draft_confidence)
    new = make([.7], [10], 2)
    actual = old.merge(new).select_rows(torch.tensor([2, 1, 0]), [2, 1, 0]).draft_confidence
    stale, limit = actual.budget_inputs(3)
    np.testing.assert_allclose(stale[:, 0], [1., .3, .4])
    np.testing.assert_equal(limit, [7, 0, 4])
    np.testing.assert_allclose(actual.current[:, 0], [.7, .3, .4])
    np.testing.assert_allclose(old.draft_confidence.budget_inputs(2)[0][:, 0], [.2, .1])


@pytest.mark.parametrize('lengths', [[7, 5, 3], [0, 0, 0], [7, 7, 7], [0, 7, 3], [0]])
def test_token_axis_and_state_banks(lengths):
    n = len(lengths)
    history = 62 + torch.arange(n) * 5
    x = make_dummy_inputs(n, 8, True)
    x.history_lengths = history
    x.input_ids = torch.arange(8*n).view(1, -1)
    x.block_offsets = torch.arange(n * 3).view(n, -1) + 1
    tokens = n + sum(lengths)
    layout = VerificationLayout.build(torch.tensor(lengths), 8, tokens)
    if lengths == [7, 5, 3]:
        assert layout.offsets.tolist() == [0, 8, 14, 18]
    packed = layout.pack(x)
    assert packed.input_ids.shape == (1, tokens)
    assert packed.seq_length.tolist() == [1] * tokens
    assert packed.packed_q_lengths.tolist() == [1 + v for v in lengths]
    assert packed.input_ids.flatten().tolist() == [i*8+j for i, v in enumerate(lengths) for j in range(v+1)]
    assert packed.target_position_ids.flatten().tolist() == [
        int(history[i])+j for i, v in enumerate(lengths) for j in range(v+1)]
    size = padded_tokens(capture_sizes([1, 2, 4, 8], 8), tokens)
    tail = size - tokens
    padded = torch.cat([packed.packed_q_lengths, torch.zeros(2, dtype=torch.long)])
    attention = SimpleNamespace(kv_seqlens=torch.nn.functional.pad(packed.history_lengths + 1, (0, tail)),
                                block_offsets=torch.nn.functional.pad(packed.block_offsets, (0, 0, 0, tail)))
    bank = torch.arange(1, (n + 2)*8+1).view(-1, 8)
    state = SSMStateMetadata(bank, torch.zeros(n+2, dtype=torch.long), bank)
    groups, masked = PackedState.build(size, padded, attention, state)
    assert groups.kv_lengths.tolist() == (history + torch.tensor(lengths) + 1).tolist() + [0, 0]
    assert groups.blocks[:n].tolist() == x.block_offsets.tolist()
    assert groups.expand[groups.compact[:tokens]].tolist() == list(range(tokens))
    assert masked.output_state_ids.gt(0).sum(-1).tolist() == padded.tolist()
    assert state.output_state_ids.gt(0).all()
    assert (groups.offsets[1:] - groups.offsets[:-1]).tolist() == padded.tolist()


@pytest.mark.parametrize('mixed,eager', [(False, False), (True, False), (False, True)])
def test_dp4_tp2_ep8_one_gather_refills_only_full_graphs(mixed, eager):
    policy = PackedVerification(8)
    if not eager:
        policy.graphs = [1, 2, 4, 8, 16, 32]
    inputs = make_dummy_inputs(3, 8, True)
    inputs.is_dummy = False
    extra = SimpleNamespace(draft_confidence=SimpleNamespace(current=torch.tensor([[.9]*7, [.8]*7, [.5]*7])))
    plan = PackedBatch(policy, inputs, extra, 2, 2, None, available=torch.tensor([7, 5, 3]))
    assert len(plan.values()) == 3
    votes = torch.tensor([[0, 9, 14], [0, 0, 0], [2, 4, 15], [2, 0, 0],
                          [4, 0, 0], [4, 0, 0], [6, 1, 7], [6, 0, 0]])
    meta = SimpleNamespace(is_decoding=torch.tensor([1]*6 + [int(not mixed)]*2),
                           batch_size=torch.tensor([2, 2, 3, 3, 1, 1, 1, 1]),
                           global_is_decoding=not mixed, num_tokens=torch.tensor([16]*6 + [21]*2))
    packed = plan.resolve(inputs, meta, votes)
    refill = not mixed and not eager
    assert packed.input_ids.numel() == (16 if refill else 7)
    assert meta.num_tokens.tolist() == ([16]*4+[1, 1, 8, 8] if refill else
                                        [11, 11, 7, 7, 1, 1] + [21 if mixed else 2]*2)
    assert meta.draft_num_tokens.tolist()[:4] == [16, 16, 24, 24]
    assert plan.layout.verified.sum() == plan.budget
    assert plan.restore(packed).input_ids.shape == (1, 24)


def test_recovery_uses_target_bonus_at_admission_boundary():
    # First row accepts all V, then rejects the excluded draft. The random
    # recovered value at V must never replace the independent target bonus.
    result = (torch.tensor([[1, 2, 8, -1], [5, -1, -1, -1], [6, 2, 3, 4]]),
              torch.tensor([1, 3, 0]), torch.tensor([8, 5, 4]))
    output, rejected, last = RejectionSampler._truncate(result, torch.tensor([2, 3, 0]), torch.tensor([9, 2, 4]))
    assert output.tolist() == [[1, 2, 9, -1], [5, -1, -1, -1], [4, -1, -1, -1]]
    assert rejected.tolist() == [1, 3, 3]
    assert last.tolist() == [9, 5, 4]

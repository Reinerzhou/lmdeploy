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

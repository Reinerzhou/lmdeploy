# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from argparse import ArgumentParser
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import torch

from lmdeploy.cli.utils import ArgumentHelper, get_speculative_config
from lmdeploy.messages import SpeculativeConfig
from lmdeploy.pytorch.engine.engine_loop import EngineLoop
from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync
from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent, BatchedOutputs, _DecodeStepTimer
from lmdeploy.pytorch.messages import MessageStatus
from lmdeploy.pytorch.spec_decode.verification import (
    AutoSpeculativePolicy,
    _committed_tokens,
    verification_query_lengths,
)


@pytest.mark.parametrize('batch,width', [(1, 1), (1, 9), (32, 9), (64, 4), (128, 6)])
def test_count_committed_tokens_with_padding_and_stops(batch, width):
    generator = torch.Generator().manual_seed(7)
    # Include strided CPU views and rows with fewer valid tokens than the stop index.
    tokens = torch.randint(-1, 2, (batch, width * 2), generator=generator)[:, ::2]
    lengths = (tokens >= 0).sum(1)
    for stops in (None, torch.full((batch,), -1), torch.zeros(batch, dtype=torch.long),
                  torch.randint(-1, width, (batch,), generator=generator)):
        expected = lengths if stops is None else torch.where(stops < 0, lengths, torch.minimum(lengths, stops + 1))
        assert _committed_tokens(tokens, stops) == int(expected.sum())


def test_auto_k_config():
    parser = ArgumentParser()
    ArgumentHelper.add_spec_group(parser)
    config = get_speculative_config(parser.parse_args(['--speculative-algorithm', 'dspark', '--speculative-auto-k']))
    assert config.auto_k and config.draft_batch_sizes is None and config.verification_batch_sizes is None
    assert not SpeculativeConfig('deepseek_mtp').auto_k
    with pytest.raises(ValueError, match='requires'):
        get_speculative_config(parser.parse_args(['--speculative-auto-k']))
    with pytest.raises(ValueError, match='dspark'):
        SpeculativeConfig('eagle3', auto_k=True)
    for key in ('draft_batch_sizes', 'verification_batch_sizes'):
        with pytest.raises(ValueError, match='mutually exclusive'):
            SpeculativeConfig('dspark', auto_k=True, **{key: [[1, 1]]})
    with pytest.raises(ValueError, match='positive integer'):
        SpeculativeConfig('qwen3_5_mtp', num_speculative_tokens=0, auto_k=True)


@pytest.mark.parametrize('active,waiting,interval,profile,turns', [
    (0, [700], 16, True, 0),
    (7, [700], 16, True, 0),
    (8, [700] * 4, 16, True, 0),
    (32, [700], 16, True, 3),
    (32, [700], 1, True, 1),
    (32, [128] * 8, 16, True, 0),
    (32, [4096], 16, True, 0),
    (32, [700], 16, False, 0),
    (64, [700], 16, True, 16),
    (64, [8192], 16, True, 0),
])
def test_profile_bounds_small_prefill_deferral(active, waiting, interval, profile, turns):
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.config = SimpleNamespace(max_prefill_token_num=8192, max_batches=128, prefill_interval=interval,
                                   auto_k_profile=[[1, 8]] if profile else None)
    maker._decode_count = 0
    maker._has_pending_last_long_context_chunk = lambda: False
    maker.scheduler = SimpleNamespace(has_waiting=lambda: True, num_ready=lambda: 0, num_running=lambda: active,
                                     waiting=[SimpleNamespace(num_token_ids=n) for n in waiting])
    for _ in range(turns):
        assert not maker.do_prefill_default()
    assert maker.do_prefill_default()
    maker._decode_count = 0
    maker._has_pending_last_long_context_chunk = lambda: True
    assert maker.do_prefill_default()
    maker._has_pending_last_long_context_chunk = lambda: False
    maker.scheduler.has_waiting = lambda: False
    assert not maker.do_prefill_default()
    assert maker._decode_count == 0


@pytest.mark.parametrize('capacity,expected', [(1, (2, 1)), (4, (5, 3, 2, 1)), (7, (8, 5, 3, 2, 1))])
def test_auto_graph_widths(capacity, expected):
    assert verification_query_lengths(None, None, capacity + 1, auto_k=True) == expected


@pytest.mark.parametrize('rows_for_three', [17, 24])
def test_online_bucket_compares_committed_tokens_per_row(rows_for_three):
    # The same graph can run 17 or 24 requests. A wider sample must
    # not win just because it happened to have more active requests.
    policy = AutoSpeculativePolicy(8)
    for k in policy.candidates:
        batch = rows_for_three if k == 3 else 17
        elapsed = {3: 3.2, 5: 4.}.get(k, 10.)
        for _ in range(2):
            assert policy.select(batch) == k
            policy.observe(torch.ones(batch, k + 1), None, elapsed)
    assert policy.select(17) == 5


def test_learns_by_batch_from_time_acceptance_and_stops():
    policy = AutoSpeculativePolicy(3)
    for batch in (1, 8):
        for k in policy.candidates:
            for _ in range(2):
                assert policy.select(batch) == k
                tokens = torch.ones(batch, 1 + k, dtype=torch.long)
                if k == 3:
                    tokens[:, -2:] = -1  # Two rejected proposals.
                stops = torch.full((batch,), 0 if batch == 8 else -1)
                policy.observe(tokens, stops, milliseconds=1 + 0.2 * k)
    assert policy.select(1) == 2
    assert policy.select(8) == 0
    # The same batch size can switch K again when the workload changes.
    for _ in range(450):
        k = policy.select(1)
        tokens = torch.full((1, k + 1), -1)
        tokens[:, 0] = 0
        policy.observe(tokens, None, milliseconds=1 + k)
    assert policy.select(1) == 0


@pytest.mark.parametrize('method,adaptive,initial', [
    ('dspark', True, 8),
    ('dspark', False, 3),
    ('deepseek_mtp', True, 3),
])
def test_prefill_draft_does_not_limit_shared_adaptive_verification(method, adaptive, initial):
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.auto_speculation = AutoSpeculativePolicy(8)
    maker.config = SimpleNamespace(enable_decode_checkpoints=False)
    maker.scheduler = Mock()
    spec = SimpleNamespace(method=method, enable_adaptive_verification=adaptive, num_speculative_tokens=8)
    maker.executor = SimpleNamespace(forward_async=AsyncMock(), specdecode_config=spec)
    maker.do_prefill = lambda: True
    inputs = Mock(is_decoding=False, is_dummy=False, is_chunk=False)
    maker._make_forward_inputs = lambda *_: dict(running=[SimpleNamespace(pd_prompt_tokens=None)], inputs=inputs,
                                                  delta=None, cache_inputs=None)
    prefill, _ = asyncio.run(maker.send_next_inputs())
    assert prefill['speculative_k'] == initial
    if initial == 8:
        assert not maker.auto_speculation.samples

    # The merged decode still explores according to the active batch.
    maker.do_prefill = lambda: False
    maker._make_forward_inputs = lambda *_: dict(running=[object()] * 64, inputs=None, delta=Mock(), cache_inputs=None)
    decode, _ = asyncio.run(maker.send_next_inputs())
    assert decode['speculative_k'] == 3
    assert 64 in maker.auto_speculation.samples


def test_prefetched_results_train_the_measured_width():
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.auto_speculation = AutoSpeculativePolicy(1)
    maker.config = SimpleNamespace(enable_decode_checkpoints=False)
    maker.scheduler = Mock()
    maker.do_prefill = lambda: False
    maker._make_forward_inputs = lambda *_: dict(running=[object()], inputs=None, delta=Mock(), cache_inputs=None)
    maker.executor = SimpleNamespace(forward_async=AsyncMock())
    loop = EngineLoop.__new__(EngineLoop)
    loop.scheduler, loop.inputs_maker = maker.scheduler, maker
    loop._make_infer_outputs = Mock()

    def dispatch():
        packet, _ = asyncio.run(maker.send_next_inputs())
        return packet['speculative_k']

    def complete(k, status=MessageStatus.RUNNING):
        out = BatchedOutputs(torch.zeros(1, k + 1), stopped=None, spec_decode_ms=1.0)
        loop._finish_forward_output(out, [SimpleNamespace(status=status)], None, None)

    assert dispatch() == dispatch() == 0
    complete(0, MessageStatus.STOPPED)
    assert maker.auto_speculation.samples[1][0].observations == 0
    complete(0)
    complete(0)
    assert dispatch() == 1
    complete(0)  # A delayed result from the prior width.
    assert dispatch() == 1
    assert maker.auto_speculation.samples[1][1].observations == 0
    complete(1)
    complete(1)
    assert dispatch() == 1


@pytest.mark.parametrize('live', [0, 24, 25, 31, 32])
def test_profile_prefetch_counts_only_live_rows_in_the_dispatch_bucket(live):
    policy = AutoSpeculativePolicy(8, [(32, 8)])
    loop = EngineLoop.__new__(EngineLoop)
    loop.scheduler = Mock()
    loop.inputs_maker = SimpleNamespace(auto_speculation=policy)
    loop._make_infer_outputs = Mock()
    running = [SimpleNamespace(status=MessageStatus.RUNNING if i < live else MessageStatus.STOPPED)
               for i in range(32)]
    tokens = torch.ones(32, 9, dtype=torch.long)
    tokens[:live, 2:] = -1
    stops = torch.full((32,), -1)
    stops[0] = 0
    saved = tokens.clone()
    out = BatchedOutputs(tokens, stopped=None, stop_pos=stops, measured_proposal_k=8, spec_decode_ms=2.)
    assert policy.select_step(32) == (8, True)
    loop._finish_forward_output(out, running, None, None)
    block = policy.trials[32].block
    if live <= 24:
        assert block.observations == 0
    else:
        assert block.observations == 1 and block.milliseconds == 2.
        assert block.tokens == pytest.approx((2 * live - 1) / live)
    assert set(policy.trials) == {32}
    torch.testing.assert_close(tokens, saved)


def test_timing_crosses_worker_output_as_milliseconds(monkeypatch):
    start, end = Mock(), Mock()
    events = Mock(side_effect=[start, end])
    monkeypatch.setattr(torch.cuda, 'Event', events)
    timer = _DecodeStepTimer()
    start.record.assert_called_once()
    timer.end.record()
    start.elapsed_time.return_value = 2.5
    out = BatchedOutputs(torch.tensor([[1]]), None, spec_decode_ms=timer)
    assert out.to_cpu().to_numpy().to_tensor().spec_decode_ms == 2.5
    start.elapsed_time.assert_called_once_with(end)


@pytest.mark.parametrize('available,requested', [(0, 0), (1, 3), (3, 1), (3, 3)])
@pytest.mark.parametrize('mode', ['classic', 'full', 'mixed', 'merged'])
def test_worker_profiles_only_matching_verify_and_draft_widths(monkeypatch, available, requested, mode):
    from lmdeploy.pytorch.engine.model_agent import agent as agent_module
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs, ARSpecModelAgentStrategy
    from lmdeploy.pytorch.strategies.base.model_inputs import make_dummy_inputs

    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.rank, agent.need_output = 0, True
    agent.cache_engine = agent.kv_connector = agent.memdecode_agent = None
    agent.agent_strategy = ARSpecModelAgentStrategy(3)
    agent.step_inputs = Mock()
    model_inputs = make_dummy_inputs(1, 4, True, device='cpu')
    model_inputs.is_dummy = False
    proposals = ARSpecExtraInputs(output_draft_token_ids=torch.zeros(1, available, dtype=torch.long))
    if mode != 'classic':
        agent.adaptive = Mock()
        proposals.mixed_draft_lengths = mode in ('mixed', 'merged')
        if mode == 'merged':
            proposals.common_draft_length = min(available, 1)
        agent._verification_lengths = Mock(return_value=(np.array([min(available, requested)]), None))
    agent._get_inputs_from_delta = Mock(return_value=(model_inputs, proposals, Mock(), Mock()))
    dist_context = SimpleNamespace(dist_config=SimpleNamespace(attn_tp=1, dp=1))
    monkeypatch.setattr(agent_module, 'get_dist_manager', lambda: SimpleNamespace(current_context=lambda: dist_context))
    timer = Mock()
    monkeypatch.setattr(agent_module, '_DecodeStepTimer', timer)
    width = min(available, requested) + 1

    async def forward(inputs, **kwargs):
        assert inputs.max_q_seqlen == inputs.input_ids.numel() == width
        return {'logits': torch.zeros(1, width, 8)}

    async def postprocess(logits, all_logits, inputs, sampling, stopping, metas, broadcast, *, extra_inputs, **kwargs):
        assert extra_inputs.output_draft_token_ids.shape == (1, width - 1)
        assert extra_inputs.draft_length == requested
        tokens = torch.ones(1, width, dtype=torch.long)
        return inputs, extra_inputs, stopping, None, tokens[:, 0], BatchedOutputs(tokens, None)

    agent._async_model_forward = forward
    agent._step_postprocess_with_output = postprocess
    outputs = []
    agent._push_output = outputs.append
    asyncio.run(agent._async_step(None, delta=Mock(), speculative_k=requested,
                                  speculative_full_window=mode != 'classic'))
    if mode != 'classic':
        fallback = proposals.mixed_draft_lengths and not 0 < requested <= proposals.common_draft_length
        assert agent._verification_lengths.called == fallback
        assert (outputs[0].verified_lengths is not None) == fallback
    if mode == 'classic':
        measured = available == requested
    else:
        measured = not fallback and available >= requested
    assert timer.called == measured
    assert outputs[0].spec_decode_ms is (timer.return_value if measured else None)


def test_dspark_starts_with_three_and_reuses_nearby_batches():
    policy = AutoSpeculativePolicy(8)
    assert {3, 5, 8}.issubset(policy.candidates)
    assert verification_query_lengths(None, None, 9, auto_k=True) == tuple(
        sorted((k + 1 for k in policy.candidates), reverse=True))
    for batch in [64, 62]:
        assert policy.select(batch) == 3
        policy.observe(torch.zeros(batch, 2), None, 1.5, proposal_k=3)
    assert policy.select(63) == 5
    assert policy.select(32) == 3


def test_profile_keeps_trial_across_nearby_refills():
    policy = AutoSpeculativePolicy(7, [(1, 7), (64, 5), (128, 3)])
    for i in range(64):
        n = (118, 126, 112, 125)[i % 4]
        assert policy.select_step(n) == (3, True)
        policy.observe(torch.ones(n, 4), None, 4)
    assert policy.select_step(128) == (7, True)
    assert policy.trials[112] is policy.trials[120] is policy.trials[128]
    assert policy.select_step(104) == (3, True)
    assert policy.trials[104] is not policy.trials[128]
    assert policy.select_step(64) == (5, True)
    policy = AutoSpeculativePolicy(7, [(120, 5), (128, 3)])
    assert policy.select_step(120) == (5, True)
    assert policy.select_step(128) == (3, True)
    assert policy.trials[120] is not policy.trials[128]


def test_profile_cli_and_dispatch():
    parser = ArgumentParser()
    ArgumentHelper.add_spec_group(parser)
    args = ['--speculative-algorithm', 'dspark', '--speculative-num-draft-tokens', '8', '--speculative-auto-k',
            '--enable-adaptive-verification', '--speculative-auto-k-profile', '[[1,8],[8,5],[64,3]]']
    spec = get_speculative_config(parser.parse_args(args))
    assert spec.auto_k_profile == [[1, 8], [8, 5], [64, 3]]
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.auto_speculation = AutoSpeculativePolicy(8, spec.auto_k_profile)
    maker.config = SimpleNamespace(enable_decode_checkpoints=False)
    maker.scheduler = Mock()
    maker.do_prefill = lambda: False
    maker.executor = SimpleNamespace(forward_async=AsyncMock(), specdecode_config=spec)
    for batch, expected in [(1, 8), (8, 5), (62, 3), (128, 3)]:
        maker._make_forward_inputs = lambda *_, n=batch: dict(running=[object()] * n, inputs=None, delta=Mock(),
                                                              cache_inputs=None)
        packet, _ = asyncio.run(maker.send_next_inputs())
        assert packet['speculative_k'] == expected
        assert packet['speculative_full_window']
    for missing in ('--speculative-auto-k', '--enable-adaptive-verification'):
        with pytest.raises(ValueError, match='requires'):
            get_speculative_config(parser.parse_args([x for x in args if x != missing]))
    with pytest.raises(ValueError, match='requires'):
        get_speculative_config(parser.parse_args(args[-2:]))


@pytest.mark.parametrize('profile', [[], [[1, 0]], [[2, 3], [2, 1]], [[1, 9]], [[1, True]], [[1, 3, 5]]])
def test_invalid_auto_profile(profile):
    with pytest.raises(ValueError):
        SpeculativeConfig('dspark', num_speculative_tokens=8, auto_k=True, enable_adaptive_verification=True,
                          auto_k_profile=profile)


def test_profile_compares_adaptive_and_full_windows_and_ignores_delayed_samples():
    policy = AutoSpeculativePolicy(8, [(1, 8), (32, 3)])
    loop = EngineLoop.__new__(EngineLoop)
    loop.scheduler = Mock()
    loop.inputs_maker = SimpleNamespace(auto_speculation=policy)
    loop._make_infer_outputs = Mock()

    def complete(k, adaptive, ms, n=32):
        tokens = torch.ones(n, 3 if adaptive else k + 1)
        out = BatchedOutputs(tokens, stopped=None, measured_proposal_k=k, spec_decode_ms=ms,
                             verified_lengths=torch.full((n,), 2) if adaptive else None)
        loop._finish_forward_output(out, [SimpleNamespace(status=MessageStatus.RUNNING)] * n, None, None)

    for _ in range(64):
        assert policy.select_step(32) == (3, True)
        complete(3, False, 2)
    assert policy.select_step(32) == (8, True)
    complete(3, False, .01)  # delayed timing from the previous width
    complete(8, False, float('nan'))
    for _ in range(8):
        assert policy.select_step(32) == (8, True)
        complete(8, False, 2)
    assert policy.trials[32].incumbent == (8, True)
    for _ in range(64):
        assert policy.select_step(32) == (8, True)
        complete(8, False, 2)
    for _ in range(4):
        assert policy.select_step(32) == (3, True)
        complete(3, False, 1)  # 4 tokens/ms loses to 4.5 only after a whole block.
    for _ in range(64):
        assert policy.select_step(32) == (8, True)
        complete(8, False, 2)
    for _ in range(8):
        assert policy.select_step(32) == (8, False)
        complete(8, True, .5)  # same proposal, three actual committed tokens
    assert policy.trials[32].incumbent == (8, False)
    assert policy.select_step(1) == (8, True)


def test_profile_hysteresis_normalizes_rows_and_respects_stops():
    policy = AutoSpeculativePolicy(8, [(64, 8)])
    for _ in range(64):
        assert policy.select_step(57) == (8, True)
        policy.observe(torch.ones(57, 9), torch.full((57,), 2), 1., proposal_k=8)
    for _ in range(4):
        assert policy.select_step(64) == (8, False)
        policy.observe(torch.ones(64, 9), torch.full((64,), 2), .99, proposal_k=8, adaptive=True)
    assert policy.select_step(64) == (8, True)


@pytest.mark.parametrize('noisy', [False, True])
def test_profile_rejects_one_lucky_block_or_within_baseline_variation(noisy):
    policy = AutoSpeculativePolicy(8, [(1, 8)])
    for step in range(64):
        assert policy.select_step(1) == (8, True)
        length = 8 if noisy and step < 16 else 4
        policy.observe(torch.ones(1, length), None, 1., proposal_k=8)
    # Six tokens per step beats the average by >3%. For a noisy baseline
    # this is within normal variation. Otherwise require confirmation.
    for _ in range(4):
        assert policy.select_step(1) == (8, False)
        policy.observe(torch.ones(1, 6), None, 1., proposal_k=8, adaptive=True)
    if not noisy:
        for _ in range(4):
            assert policy.select_step(1) == (8, False)
            policy.observe(torch.ones(1, 4), None, 1., proposal_k=8, adaptive=True)
    assert policy.select_step(1) == (8, True)


def test_profile_aborts_unmeasurable_probe_and_discards_late_result():
    policy = AutoSpeculativePolicy(8, [(1, 3)])
    for _ in range(64):
        assert policy.select_step(1) == (3, True)
        policy.observe(torch.ones(1, 4), None, 1., proposal_k=3)
    for _ in range(16):
        assert policy.select_step(1) == (8, True)
    assert policy.select_step(1) == (3, True)
    policy.observe(torch.ones(1, 9), None, .01, proposal_k=8)
    assert policy.trials[1].block.observations == 0
    for _ in range(64):
        assert policy.select_step(1) == (3, True)
        policy.observe(torch.ones(1, 4), None, 1., proposal_k=3)
    assert policy.select_step(1) == (3, False)


def _profile_steps(policy, mode, steps, rate=1.):
    k, full = mode
    tokens = torch.ones(64, k + 1)
    for _ in range(steps):
        assert policy.select_step(64) == mode
        policy.observe(tokens, None, (k + 1) / rate, proposal_k=k, adaptive=not full)


@pytest.mark.parametrize('confirming', [False, True])
@pytest.mark.parametrize('steps', [1, 2, 3])
def test_stop_probe_once_even_perfect_remaining_steps_cannot_win(confirming, steps):
    policy = AutoSpeculativePolicy(8, [(64, 8)])
    _profile_steps(policy, (8, True), 64)
    if confirming:
        _profile_steps(policy, (8, False), 4, 1.2)
    # At most 36 tokens per row in four steps, with 36 ms already spent.
    _profile_steps(policy, (8, False), steps, steps / 4)
    assert policy.select_step(64) == (8, True)
    policy.observe(torch.ones(64, 9), None, .01, proposal_k=8, adaptive=True)
    trial = policy.trials[64]
    assert trial.block.observations == 0 and trial.losses == 1


def test_probe_bound_allows_a_short_adaptive_prefix_to_recover():
    policy = AutoSpeculativePolicy(8, [(64, 8)])
    _profile_steps(policy, (8, True), 64)
    assert policy.select_step(64) == (8, False)
    # Only two committed tokens now. The next three steps can still
    # contribute nine each, enough to win at 29 tokens / 25 ms.
    policy.observe(torch.ones(64, 2), None, 22., proposal_k=8, adaptive=True)
    _profile_steps(policy, (8, False), 3, 9.)
    _profile_steps(policy, (8, False), 4, 1.2)
    assert policy.trials[64].incumbent == (8, False)


def _promote_five():
    policy = AutoSpeculativePolicy(8, [(64, 8), (128, 5)])
    _profile_steps(policy, (8, True), 64)
    _profile_steps(policy, (8, False), 4)
    _profile_steps(policy, (8, True), 64)
    _profile_steps(policy, (5, True), 8, 1.2)
    assert policy.trials[64].incumbent == (5, True)
    return policy


@pytest.mark.parametrize('sustained', [True, False])
def test_changed_k_must_sustain_progress_outside_the_trial(sustained):
    policy = _promote_five()
    # One fast block would inflate the aggregate rate. The other three
    # blocks measure the sustained gain on a new set of steps.
    _profile_steps(policy, (5, True), 4, 2.)
    _profile_steps(policy, (5, True), 12, 1.1 if sustained else 1.01)
    trial = policy.trials[64]
    assert trial.fallback is None
    assert trial.incumbent == (5 if sustained else 8, True)
    assert len(trial.rates) == (4 if sustained else 0)
    policy.observe(torch.ones(64, 9), None, .01, proposal_k=8 if sustained else 5)
    assert trial.block.observations == 0


def test_unmeasurable_new_k_falls_back_to_measured_mode():
    policy = _promote_five()
    for _ in range(16):
        assert policy.select_step(64) == (5, True)
    assert policy.select_step(64) == (8, True)
    policy.observe(torch.ones(64, 6), None, .01, proposal_k=5)
    trial = policy.trials[64]
    assert trial.incumbent == (8, True) and trial.fallback is None
    assert not trial.rates and not trial.block.observations


def test_recheck_verification_mode_at_unchanged_k():
    policy = AutoSpeculativePolicy(8, [(64, 8)])
    _profile_steps(policy, (8, True), 64)
    _profile_steps(policy, (8, False), 8, 1.2)
    trial = policy.trials[64]
    assert trial.incumbent == (8, False)
    _profile_steps(policy, (8, False), 16, .95)
    assert trial.incumbent == (8, True)
    assert trial.fallback is None


@pytest.mark.parametrize('rate', [1., .75, 1.25])
def test_profile_limits_repeated_probes_but_responds_to_changed_rate(rate):
    policy = AutoSpeculativePolicy(8, [(64, 8), (128, 5)])
    for windows, mode in [(1, (8, False)), (1, (5, True)), (2, (8, False)), (3, (5, True))]:
        _profile_steps(policy, (8, True), 64 * windows)
        _profile_steps(policy, mode, 4)
    _profile_steps(policy, (8, True), 64, rate)
    if rate == 1.:
        _profile_steps(policy, (8, True), 192)
    assert policy.select_step(64) == (8, False)


@pytest.mark.parametrize('capacity', [3, 8])
def test_online_exploration_recovers_from_continuous_merges(capacity):
    policy = AutoSpeculativePolicy(capacity)
    previous = policy.candidates[0]
    chosen = []
    for _ in range(200):
        # Three retained rows have the previous width. A new row always
        # arrives with a full draft. Only a matching uniform step is timed.
        k = policy.select(4)
        chosen.append(k)
        if previous == k == capacity:
            policy.observe(torch.ones(4, k + 1), None, 1., proposal_k=k)
        previous = k
    assert set(chosen) == set(policy.candidates)
    assert policy.samples[4][capacity].observations >= 2
    assert all(s.observations == 0 for k, s in policy.samples[4].items() if k != capacity)
    assert policy.select(8) == policy.candidates[0]
    # Once the burst subsides, unmeasured widths should still be retried.
    for _ in range(500):
        k = policy.select(4)
        policy.observe(torch.ones(4, k + 1), None, 1., proposal_k=k)
    assert all(s.observations >= 2 for s in policy.samples[4].values())


def test_online_missing_feedback_never_fabricates_samples():
    policy = AutoSpeculativePolicy(8)
    choices = [policy.select(1) for _ in range(300)]
    assert set(choices[:16 * len(policy.candidates)]) == set(policy.candidates)
    assert set(choices[150:]) == set(policy.candidates)
    assert not any(s.observations for s in policy.samples[1].values())


@pytest.mark.parametrize('method,adaptive', [('dspark', False), ('dspark', True), ('qwen3_5_mtp', True)])
def test_prefill_only_reads_the_decode_budget(method, adaptive):
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    policy = maker.auto_speculation = AutoSpeculativePolicy(3)
    for k in policy.candidates:
        for _ in range(2):
            assert policy.select(1) == k
            policy.observe(torch.ones(1, k + 1), None, 1.)
    maker.config = SimpleNamespace(enable_decode_checkpoints=False)
    maker.scheduler = Mock()
    spec = SimpleNamespace(method=method, enable_adaptive_verification=adaptive, num_speculative_tokens=3)
    maker.executor = SimpleNamespace(forward_async=AsyncMock(), specdecode_config=spec)
    maker.do_prefill = lambda: True
    inputs = Mock(is_decoding=False, is_dummy=False, is_chunk=True, is_last_chunk=False)
    maker._make_forward_inputs = lambda *_: dict(running=[SimpleNamespace(pd_prompt_tokens=None)], inputs=inputs,
                                                  delta=None, cache_inputs=None)
    before = policy._dispatches.copy()
    for _ in range(16):
        packet, _ = asyncio.run(maker.send_next_inputs())
        assert 'speculative_k' not in packet
    inputs.is_last_chunk = True
    packet, _ = asyncio.run(maker.send_next_inputs())
    assert packet['speculative_k'] == 3
    assert policy._dispatches == before
    assert policy.samples[1][3].unanswered == policy.samples[1][3].retry_at == 0
    assert policy.select(1) == 3


def test_unanswered_profile_refills_drafts_without_promoting_a_probe():
    policy = AutoSpeculativePolicy(8, [(128, 3)])
    for _ in range(16):
        assert policy.select_step(128) == (3, True)
    assert policy.select_step(128) == (8, True)
    policy.observe(torch.ones(128, 9), None, .01, proposal_k=8)
    trial = policy.trials[128]
    assert trial.block.observations == 0 and trial.probe is None
    assert policy.select_step(128) == (3, True)
    policy.observe(torch.ones(128, 4), None, 1., proposal_k=3)
    assert trial.unanswered == 0 and trial.block.observations == 1


def _promote_short_adaptive(batch, k):
    policy = AutoSpeculativePolicy(8, [(batch, k)])
    for _ in range(200):
        proposal, full = policy.select_step(batch)
        ms = 8. if proposal > k else 2. if full else 1.
        policy.observe(torch.ones(batch, proposal + 1), None, ms, proposal_k=proposal, adaptive=not full)
        if policy.trials[batch].incumbent == (k, False):
            return policy
    pytest.fail('The adaptive challenger did not win')


@pytest.mark.parametrize('batch,k,verified', [(8, 5, 5), (128, 3, 3), (8, 5, 2)])
def test_short_adaptive_profile_keeps_learning_across_prefills(monkeypatch, batch, k, verified):
    from lmdeploy.pytorch.engine.model_agent import agent as worker
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs
    from lmdeploy.pytorch.strategies.base.model_inputs import make_dummy_inputs

    def retained(n, width):
        return ARSpecExtraInputs(output_draft_token_ids=torch.ones(n, width, dtype=torch.long),
                                 preserve_drafts=True, draft_features=torch.ones(n, width),
                                 num_rejected_tokens=torch.zeros(n, dtype=torch.long))

    policy = _promote_short_adaptive(batch, k)
    trial = policy.trials[batch]
    cursor = trial.cursor
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.rank, agent.need_output = 0, True
    agent.cache_engine = agent.kv_connector = agent.memdecode_agent = None
    agent.step_inputs = agent.adaptive = Mock()
    view = make_dummy_inputs(batch, 9, True, device='cpu')
    view.is_dummy = False
    ctx = SimpleNamespace(dist_config=SimpleNamespace(attn_tp=1, dp=1))
    monkeypatch.setattr(worker, 'get_dist_manager', lambda: SimpleNamespace(current_context=lambda: ctx))
    monkeypatch.setattr(worker, '_DecodeStepTimer', Mock)
    outputs = []
    agent._push_output = outputs.append
    agent._async_model_forward = AsyncMock(return_value={})
    agent._verification_lengths = Mock(return_value=(np.full(batch, verified), None))

    async def generate(inputs, output, extra, *args, verification=None):
        assert verification is None
        assert inputs.max_q_seqlen == verified + 1 and extra.draft_length == k
        tokens = torch.ones(batch, verified + 1, dtype=torch.long)
        return inputs, extra, None, None, tokens[:, 0], BatchedOutputs(tokens, None), None

    agent._generation_outputs = generate

    async def run():
        for _ in range(64):
            assert policy.select_step(batch) == (k, False)
            extra = retained(batch - 1, k).merge(retained(1, 8))
            agent._get_inputs_from_delta = lambda *_: (view, extra, Mock(), Mock())
            await agent._async_step(None, delta=Mock(), speculative_k=k)
            out = outputs.pop()
            assert out.spec_decode_ms is not None and out.measured_proposal_k == k
            assert (out.verified_lengths == verified).all()
            # Hold the winning rate constant when verification shortens.
            ms = (verified + 1) / (k + 1)
            policy.observe(out.next_token_ids, None, ms, proposal_k=out.measured_proposal_k, adaptive=True)

        # A row that consumed the wider prefill draft cannot time the short policy.
        agent._verification_lengths.return_value = (np.array([k] * (batch - 1) + [8]), None)
        tokens = torch.ones(batch, 9, dtype=torch.long)
        agent._verify_groups = AsyncMock(return_value=(extra, None, None, tokens[:, 0],
                                                        BatchedOutputs(tokens, None), None))
        await agent._async_step(None, delta=Mock(), speculative_k=k)
        assert outputs.pop().spec_decode_ms is None

    asyncio.run(run())
    assert trial.cursor == cursor + 1


def test_unmeasurable_adaptive_baseline_recovers_without_reusing_late_samples():
    policy = _promote_short_adaptive(8, 5)
    trial = policy.trials[8]
    cursor = trial.cursor
    for _ in range(5):
        assert policy.select_step(8) == (5, False)
        policy.observe(torch.ones(8, 4), None, 1., proposal_k=5, adaptive=True)
    assert trial.block.observations == 1 and len(trial.rates) == 1 and trial.baseline.tokens == 16
    for _ in range(16):
        assert policy.select_step(8) == (5, False)
    assert policy.select_step(8) == (8, True)
    policy.observe(torch.ones(8, 4), None, .01, proposal_k=5, adaptive=True)
    policy.observe(torch.ones(8, 9), None, .01, proposal_k=8)
    assert trial.block.observations == trial.baseline.tokens == 0 and not trial.rates
    for _ in range(64):
        assert policy.select_step(8) == (5, True)
        policy.observe(torch.ones(8, 6), None, 1., proposal_k=5)
    assert trial.cursor == cursor + 1

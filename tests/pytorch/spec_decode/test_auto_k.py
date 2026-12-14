# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from argparse import ArgumentParser
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch

from lmdeploy.cli.utils import ArgumentHelper, get_speculative_config
from lmdeploy.messages import SpeculativeConfig
from lmdeploy.pytorch.engine.engine_loop import EngineLoop
from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync
from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent, BatchedOutputs, _DecodeStepTimer
from lmdeploy.pytorch.messages import MessageStatus
from lmdeploy.pytorch.spec_decode.verification import AutoSpeculativePolicy, verification_query_lengths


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


@pytest.mark.parametrize('capacity,expected', [(1, (2, 1)), (4, (5, 3, 2, 1)), (7, (8, 5, 3, 2, 1))])
def test_auto_graph_widths(capacity, expected):
    assert verification_query_lengths(None, None, capacity + 1, auto_k=True) == expected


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
def test_worker_profiles_only_matching_verify_and_draft_widths(monkeypatch, available, requested):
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
    asyncio.run(agent._async_step(None, delta=Mock(), speculative_k=requested))
    assert timer.called == (available == requested)
    assert outputs[0].spec_decode_ms is (timer.return_value if available == requested else None)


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

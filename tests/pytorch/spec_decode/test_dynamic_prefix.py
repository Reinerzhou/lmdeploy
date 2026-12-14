# Copyright (c) OpenMMLab. All rights reserved.
"""Dynamic budgets retain local prefix-cache admission and cache-hit
offsets."""
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.messages import PytorchEngineConfig, SpeculativeConfig
from lmdeploy.pytorch.config import CacheConfig, DistConfig, DSparkConfig, SpecDecodeConfig
from lmdeploy.pytorch.engine.logits_process import SamplingInputsDelta
from lmdeploy.pytorch.engine.model_agent.agent import BatchedOutputs
from lmdeploy.pytorch.spec_decode.config import build_specdecode_config
from lmdeploy.pytorch.spec_decode.verification import select_verification_inputs
from lmdeploy.pytorch.strategies.ar_spec import ARSpecStrategyFactory
from lmdeploy.pytorch.strategies.ar_spec.model_agent import (
    ARSpecExtraInputs,
    ARSpecModelAgentStrategy,
    ARSpecStoppingCriteria,
)
from lmdeploy.pytorch.strategies.ar_spec.step_inputs import ARSpecStepInputs
from tests.pytorch.engine.test_compact_inputs_maker import _maker


@pytest.mark.parametrize('method', ['deepseek_mtp', 'qwen3_5_mtp', 'hy3_mtp', 'dspark'])
@pytest.mark.parametrize('mode',
                         ['draft', 'verification', 'both', 'auto', 'dynamic', 'adaptive', 'combined', 'auto_adaptive'])
def test_dynamic_config_accepts_local_prefix_cache(monkeypatch, method, mode):
    tables = dict(auto_k=mode in ('auto', 'auto_adaptive'),
                  enable_adaptive_verification=mode in ('adaptive', 'combined', 'auto_adaptive'))
    if mode in ('dynamic', 'combined'):
        tables['num_speculative_tokens_per_batch_size'] = [(1, 2, 3), (3, 8, 0)]
    if mode in ('draft', 'both'):
        tables['draft_batch_sizes'] = [(2, 3), (8, 0)]
    if mode in ('verification', 'both'):
        tables['verification_batch_sizes'] = [(4, 1), (8, 0)]
    config = SpeculativeConfig(method, num_speculative_tokens=3, **tables)
    cache = CacheConfig(8, 64, 0, 0, enable_prefix_caching=True)
    calls = []

    def from_config(**kwargs):
        calls.append(kwargs)
        dspark = DSparkConfig(target_layer_ids=(1,), mask_token_id=7, sample_from_anchor=True,
                              draft_query_len=3, verify_block_len=4, checkpoint_block_capacity=8,
                              draft_vocab_size=32, markov_rank=4, markov_head_type='vanilla',
                              enable_confidence_head=True, confidence_head_with_markov=True)
        return SimpleNamespace(num_speculative_tokens=kwargs['num_speculative_tokens'], dspark=dspark,
                               model_config=SimpleNamespace(hf_config=SimpleNamespace()))

    monkeypatch.setattr(SpecDecodeConfig, 'from_config', from_config)
    resolved = build_specdecode_config('unused', config, PytorchEngineConfig(enable_prefix_caching=True),
                                       cache, DistConfig(tp=2))
    assert len(calls) == 1 and calls[0]['target_cache_cfg'] is cache
    assert cache.enable_prefix_caching
    if method == 'dspark':
        assert resolved.dspark.dynamic_verify_policy == ('adaptive' if config.enable_adaptive_verification else 'fixed')
    assert resolved.enable_adaptive_verification == config.enable_adaptive_verification
    assert resolved.num_speculative_tokens_per_batch_size == config.num_speculative_tokens_per_batch_size
    assert resolved.auto_k == config.auto_k
    assert resolved.draft_batch_sizes == config.draft_batch_sizes
    assert resolved.verification_batch_sizes == config.verification_batch_sizes


@pytest.mark.parametrize('method', ['qwen3_5_mtp', 'dspark'])
@pytest.mark.parametrize('initial_k', [0, 3])
def test_cache_hit_prefill_enters_variable_width_decode(method, initial_k):
    maker = _maker(4, budget=2048, requests=1, prefix=True, block_size=64,
                   checkpoint_budget=2, save_alignment=1024)
    scheduler = maker.scheduler
    factory = ARSpecStrategyFactory(SimpleNamespace(bos_token_id=0), SimpleNamespace(
        method=method, num_speculative_tokens=3, dspark=SimpleNamespace(draft_query_len=3)))
    scheduler.seq_meta.strategy = factory.build_sequence_strategy()
    # ExecutorBase sets this identity lookahead before constructing the scheduler.
    scheduler.seq_meta.prefix_cache_token_lookahead = int(method == 'qwen3_5_mtp')
    scheduler.cache_config.prefix_cache_token_lookahead = scheduler.seq_meta.prefix_cache_token_lookahead
    maker.engine_strategy = factory.build_engine_strategy(scheduler.cache_config, scheduler.scheduler_config)
    tokens = list(range(1100))
    producer = scheduler.add_session(0).add_sequence(tokens)
    packet = maker._make_forward_inputs(True)
    slot = producer.prefix_cache.pending_save.slot
    assert maker.state_checkpoints.publish_save(producer)
    ticket = packet['cache_inputs'].ssm_state_access_id
    maker.compact_state_manager.acknowledge(ticket)
    maker.state_checkpoints.complete_forward(ticket)
    scheduler.end_session(0)

    reader = scheduler.add_session(1).add_sequence(tokens[:1025] + [9000] * 63)
    packet = maker._make_forward_inputs(True)
    inputs = packet['inputs']
    assert reader.num_history_ids == 1024
    assert inputs.history_lengths.tolist() == [1024]
    assert inputs.seq_length.tolist() == [64]
    assert inputs.ssm_source_state_ids.tolist() == [slot]
    assert slot not in inputs.ssm_state_meta.state_ids.tolist()[0]

    # Exercise real cache-hit token/position metadata through worker step inputs.
    # Compact state device binding and numerical restoration require GPU tests.
    inputs = inputs.clone(ssm_state_meta=None)
    strategy = ARSpecModelAgentStrategy(3)
    drafts = ARSpecExtraInputs(output_draft_token_ids=torch.full((1, initial_k), 20),
                               num_rejected_tokens=torch.zeros(1, dtype=torch.long))
    steps = ARSpecStepInputs(_num_spec_tokens=3)
    delta = SamplingInputsDelta(num_ignore_eos=torch.zeros(1, dtype=torch.long),
                                random_offsets=torch.zeros(1, dtype=torch.long))
    stopping = ARSpecStoppingCriteria(num_appendable_ids=torch.tensor([32]))
    steps.merge_prefill(inputs, drafts, stopping, delta,
                        torch.tensor([10]), None, strategy.make_extra_outputs(drafts))
    scheduler.activate_seqs([reader])
    maker.update_running_seqs([reader], inputs)
    pending = BatchedOutputs(torch.tensor([[10]]), torch.tensor([False]), stop_pos=torch.tensor([-1]),
                             extra_outputs=strategy.make_extra_outputs(drafts))
    previous_inputs, previous_delta = inputs, None
    history = 1088
    for limit, next_k in ((3, 0), (0, 1), (1, 3), (3, 3)):
        # EngineLoop prefetches the scheduler delta before committing the previous result.
        metadata, rows, evicted = maker.create_model_inputs_delta()
        assert rows == [reader] and not evicted
        scheduler.seq_meta.strategy.update_running(rows, pending, previous_inputs, previous_delta)
        previous_inputs, previous_delta = None, metadata
        steps.apply_delta(metadata.to_device('cpu'))
        available = steps.extra_inputs.output_draft_token_ids.size(1)
        length = min(limit, available)
        execution, extra = select_verification_inputs(steps.model_inputs, steps.extra_inputs, limit)
        assert execution.history_lengths.tolist() == [history]
        assert execution.input_ids.numel() == length + 1
        # Prefetch plans a conservative upper bound. The executed rows use the exact history.
        assert execution.max_kv_seqlen == execution.sum_kv_seqlen == metadata.max_kv_seqlen - 3 + length
        assert execution.max_kv_seqlen >= history + length + 1
        assert reader.num_history_ids == history
        assert (execution.input_ids >= 0).all()
        # Reject all proposals: neither discarded candidates nor reserved slots advance the prefix.
        extra = extra.clone(num_rejected_tokens=torch.tensor([length]),
                            output_draft_token_ids=torch.full((1, next_k), 20))
        steps.step_decode(execution, extra, steps.stopping_criteria, steps.sampling_delta,
                          torch.tensor([10]), None, strategy.make_extra_outputs(extra))
        tokens = torch.full((1, length + 1), -1)
        tokens[0, 0] = 10
        pending = BatchedOutputs(tokens, torch.tensor([False]), stop_pos=torch.tensor([-1]),
                                 extra_outputs=strategy.make_extra_outputs(extra))
        history += 1
        assert steps.model_inputs.history_lengths.tolist() == [history]

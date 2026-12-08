# Copyright (c) OpenMMLab. All rights reserved.
"""Batch-level target verification; draft and state capacity remain fixed."""
from dataclasses import dataclass, replace

import torch


@dataclass(frozen=True)
class BatchVerificationPolicy:
    """Select K using inclusive, strictly increasing batch upper bounds.

    The final bucket also covers larger batches. K=0 and per-request widths
    are deliberately unsupported in this first implementation.
    """

    capacity: int
    buckets: list[tuple[int, int]]

    def __post_init__(self):
        if not self.buckets:
            raise ValueError('verification_batch_sizes must contain at least one [batch_upper_bound, K] pair.')
        previous = 0
        for entry in self.buckets:
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                raise ValueError('Each verification bucket must be [batch_upper_bound, K].')
            bound, length = entry
            if (type(bound) is not int or bound <= previous or type(length) is not int
                    or not 1 <= length <= self.capacity):
                raise ValueError('Verification bounds must increase and K must be in [1, num_speculative_tokens].')
            previous = bound
        object.__setattr__(self, 'buckets', tuple(tuple(entry) for entry in self.buckets))

    def select(self, batch_size: int) -> int:
        if batch_size <= 0:
            raise ValueError('Verification requires a non-empty batch.')
        for bound, length in self.buckets:
            if batch_size <= bound:
                return length
        return self.buckets[-1][1]

    @property
    def query_lengths(self) -> tuple[int, ...]:
        return tuple(sorted({length + 1 for _, length in self.buckets}, reverse=True))


def select_verification_inputs(inputs, extra_inputs, length: int):
    """Create an execution view without modifying retained full-width drafts.

    Rejection counts refer only to this verification window. Unverified draft
    suffixes never participate in acceptance or history/state advancement.
    """
    if not inputs.is_decoding:
        return inputs, extra_inputs
    width = length + 1
    old_width = inputs.max_q_seqlen
    if not 2 <= width <= old_width:
        raise ValueError('Verification width must fit the retained candidate window.')
    if width == old_width:
        return inputs, extra_inputs
    batch = inputs.seq_length.numel()
    mrope = inputs.mrope_pos_ids
    if mrope is not None:
        mrope = mrope.reshape(3, batch, old_width)[:, :, :width].reshape(3, -1).contiguous()
    state = inputs.ssm_state_meta
    if state is not None:
        state = replace(state, output_state_ids=state.output_state_ids[:, :width].contiguous())
    execution = inputs.clone(
        input_ids=inputs.input_ids.reshape(batch, old_width)[:, :width].reshape(1, -1).contiguous(),
        seq_length=torch.full_like(inputs.seq_length, width),
        max_q_seqlen=width,
        max_kv_seqlen=inputs.max_kv_seqlen - old_width + width,
        sum_kv_seqlen=inputs.sum_kv_seqlen + batch * (width - old_width),
        mrope_pos_ids=mrope,
        ssm_state_meta=state,
        logits_indices=None,
        seq_logit_length=None,
    )
    return execution, extra_inputs.clone(
        output_draft_token_ids=extra_inputs.output_draft_token_ids[:, :length].contiguous())

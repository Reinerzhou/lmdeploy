# Copyright (c) OpenMMLab. All rights reserved.
"""Batch-level proposal and verification budgets for speculative decoding."""
from dataclasses import dataclass, replace

import torch


@dataclass(frozen=True)
class BatchVerificationPolicy:
    """Select K using inclusive, strictly increasing batch upper bounds.

    The final bucket also covers larger batches. Zero selects a target-only token.
    """

    capacity: int
    buckets: list[tuple[int, int]]

    def __post_init__(self):
        if type(self.capacity) is not int or self.capacity < 1:
            raise ValueError('num_speculative_tokens must be a positive integer.')
        if not isinstance(self.buckets, (list, tuple)) or not self.buckets:
            raise ValueError('The batch schedule must contain at least one [batch_upper_bound, K] pair.')
        previous = 0
        for entry in self.buckets:
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                raise ValueError('Each verification bucket must be [batch_upper_bound, K].')
            bound, length = entry
            if (type(bound) is not int or bound <= previous or type(length) is not int
                    or not 0 <= length <= self.capacity):
                raise ValueError('Verification bounds must increase and K must be in [0, num_speculative_tokens].')
            previous = bound
        object.__setattr__(self, 'buckets', tuple(tuple(entry) for entry in self.buckets))

    @classmethod
    def from_config(cls, config, field):
        buckets = getattr(config, field, None)
        return None if buckets is None else cls(config.num_speculative_tokens, buckets)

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


def verification_query_lengths(verify_policy, draft_policy, default_width):
    # The previous batch supplies the available draft length. The current
    # batch supplies the verification limit. Their minimum can come from either.
    widths = {width for policy in (verify_policy, draft_policy) if policy is not None
              for width in policy.query_lengths}
    return tuple(sorted(widths, reverse=True)) or (default_width,)


def select_verification_inputs(inputs, extra_inputs, length: int):
    """Create an execution view without modifying retained full-width drafts.

    Rejection counts refer only to this verification window. Unverified draft suffixes never participate in acceptance
    or history/state advancement.
    """
    if not inputs.is_decoding:
        return inputs, extra_inputs
    length = min(length, extra_inputs.output_draft_token_ids.size(1))
    width = length + 1
    old_width = inputs.max_q_seqlen
    if not 1 <= width <= old_width:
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

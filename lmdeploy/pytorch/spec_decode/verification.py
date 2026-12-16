# Copyright (c) OpenMMLab. All rights reserved.
"""Batch-level proposal and verification budgets for speculative decoding."""
from dataclasses import dataclass, field, replace
from math import isfinite
from statistics import median

import numpy as np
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
        schedule = getattr(config, 'num_speculative_tokens_per_batch_size', None)
        if field == 'draft_batch_sizes' and schedule is not None:
            if not isinstance(schedule, (tuple, list)) or not schedule:
                raise ValueError('Dynamic SD requires at least one [start, end, K] range.')
            if any(not isinstance(row, (tuple, list)) or len(row) != 3
                   or any(type(n) is not int for n in row) for row in schedule):
                raise ValueError('Each Dynamic SD range must contain three integers.')
            ordered = sorted(schedule)
            if ordered[0][0] != 1:
                raise ValueError('Dynamic SD ranges must start at batch size 1.')
            buckets = []
            for i, (start, end, k) in enumerate(ordered):
                if end < start or k < 0 or (i and ordered[i - 1][1] >= start):
                    raise ValueError('Dynamic SD ranges must be non-overlapping, with start <= end and K >= 0.')
                upper = ordered[i + 1][0] - 1 if i + 1 < len(ordered) else end
                buckets.append((upper, min(k, config.num_speculative_tokens)))
            return cls(config.num_speculative_tokens, buckets)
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


def auto_k_candidates(capacity: int) -> tuple[int, ...]:
    """Bound graph warmup to logarithmically many widths, including both
    endpoints."""
    # Include the widely used three- and five-token operating points
    # within an eight-token DSpark window.
    if capacity == 8:
        return (3, 5, 8, 2, 4, 1, 0)
    return (0, *(1 << i for i in range((capacity - 1).bit_length())), capacity)


@dataclass
class _WidthSample:
    observations: int = 0
    last_step: int = 0
    tokens: float = 0.0
    milliseconds: float = 0.0
    unanswered: int = 0
    retry_at: int = 0


def profiled_draft_lengths(capacity, profile):
    """Capture only the measured winners and the initial prefill width."""
    return tuple(sorted({capacity, *(k for _, k in profile)}, reverse=True))


@dataclass
class _ProfileTrial:
    """Compare one alternative to the incumbent in a stable decode bucket.

    A mode is (proposal K, full verification window). Sampling an adaptive prefix and verifying the full width have
    different costs at the same K.
    """
    incumbent: tuple[int, bool]
    alternatives: tuple[int, ...]
    probe: tuple[int, bool] | None = None
    cursor: int = 0
    block: _WidthSample = field(default_factory=_WidthSample)
    baseline: _WidthSample = field(default_factory=_WidthSample)
    rates: list[float] = field(default_factory=list)
    threshold: float = 0.
    lower_bound: float = 0.
    required_rate: float = 0.
    confirming: bool = False
    dispatches: int = 0
    unanswered: int = 0
    fallback: tuple[int, bool] | None = None
    losses: int = 0
    skip_windows: int = 0
    baseline_windows: int = 1
    window_tokens: float = 0.

    def _reset_samples(self):
        self.probe = None
        self.block = _WidthSample()
        self.baseline = _WidthSample()
        self.window_tokens = 0.
        self.rates.clear()
        self.confirming = False
        self.dispatches = 0
        self.unanswered = 0

    def _reject(self):
        if self.fallback is not None:
            self.incumbent = self.fallback
            self.fallback = None
        # Allow an initial resample at the usual cadence. Then wait for
        # at most four baseline windows between unsuccessful probes.
        self.losses = min(4, self.losses + 1)
        self.skip_windows = self.losses - 1
        self._reset_samples()

    def _start_probe(self):
        mean = self.baseline.tokens / self.baseline.milliseconds
        # A significant change in the incumbent's rate invalidates the
        # loss streak, even at the end of the last skipped window.
        if self.losses and not self.lower_bound <= mean <= self.threshold:
            self.losses = self.skip_windows = 0
        if self.skip_windows:
            self.skip_windows -= 1
            self._reset_samples()
            return
        rates = sorted(self.rates)
        quartile = len(rates) // 4
        self.lower_bound = min(.97 * mean, rates[quartile - 1])
        self.required_rate = 1.03 * mean
        self.threshold = max(self.required_rate, rates[-quartile])
        current, full = self.incumbent
        k = self.alternatives[self.cursor % len(self.alternatives)]
        self.probe = (k, not full if k == current else True)
        self.cursor += 1

    def select(self) -> tuple[int, bool]:
        # Mixed or prefetched steps may never return an eligible timing.
        # Bound time spent on a challenger even if no observation arrives.
        if self.probe is not None:
            if self.dispatches >= 16:
                self._reject()
            else:
                self.dispatches += 1
        if self.probe is None:
            if self.unanswered >= 16:
                # A refill alone cannot make a mixed adaptive workload
                # measurable. Restart its baseline in full-window mode,
                # dropping partial adaptive samples and keeping the cursor.
                k, full = self.incumbent
                if self.fallback is not None:
                    self._reject()
                elif not full:
                    self.incumbent = (k, True)
                    self.losses = self.skip_windows = 0
                    self._reset_samples()
                self.unanswered = 0
                return self.alternatives[0], True
            self.unanswered += 1
        return self.probe or self.incumbent

    def observe(self, mode, tokens_per_row, milliseconds):
        if mode != (self.probe or self.incumbent):
            return
        self.unanswered = 0
        block = self.block
        block.tokens += tokens_per_row
        block.milliseconds += milliseconds
        block.observations += 1
        remaining = 4 - block.observations
        if remaining:
            if self.probe is not None:
                # Even instantaneous steps accepting every draft can commit
                # at most K drafts and one target token per row each.
                max_tokens = block.tokens + remaining * (mode[0] + 1)
                if max_tokens <= self.threshold * block.milliseconds:
                    self._reject()
            return
        self.block = _WidthSample()
        rate = block.tokens / block.milliseconds
        if self.probe is None:
            self.rates.append(rate)
            self.baseline.tokens += block.tokens
            self.window_tokens += block.tokens
            self.baseline.milliseconds += block.milliseconds
            if self.fallback is not None and len(self.rates) == 4:
                # A lucky streak can outlast two blocks. Recheck the new mode
                # on fresh steps before committing the rest of this window.
                if median(self.rates) <= self.required_rate:
                    self._reject()
                else:
                    self.fallback = None
            elif len(self.rates) % 16 == 0:
                # A few easy tokens on a single request can promote a
                # slower mode. Collect more evidence only while the full
                # draft is productive. Keep the usual cadence on rejection.
                capacity = self.alternatives[0]
                productive = (self.incumbent == (capacity, True)
                              and self.window_tokens >= 64 * (1 + capacity / 2))
                self.window_tokens = 0.
                if not productive or len(self.rates) >= 16 * self.baseline_windows:
                    self._start_probe()
        elif rate <= self.threshold:
            self._reject()
        elif self.confirming:
            self.fallback = self.incumbent
            self.incumbent = self.probe
            self.losses = 0
            self._reset_samples()
        else:
            self.confirming = True


def _committed_tokens(tokens: torch.Tensor, stop_pos: torch.Tensor | None, active: list[bool] | None = None) -> int:
    """Count completed CPU output tokens, including the stop token itself."""
    valid = tokens.numpy() >= 0
    if active is not None:
        valid &= np.asarray(active)[:, None]
    # Most steps have no stop. Avoid allocating and reducing per-row counts
    # on the scheduler thread until a sequence actually finishes.
    if stop_pos is not None:
        stops = stop_pos.numpy()
        if (stops >= 0).any():
            lengths = np.count_nonzero(valid, axis=1)
            limits = np.where(stops >= 0, stops + 1, valid.shape[1])
            return int(np.minimum(lengths, limits).sum())
    return int(np.count_nonzero(valid))


class AutoSpeculativePolicy:
    """Compare committed tokens per millisecond at a similar active batch
    size."""

    def __init__(self, capacity: int, profile: list[tuple[int, int]] | None = None, *, dflash: bool = False):
        self.profile = profile
        self.dflash = dflash
        self.trials: dict[int, _ProfileTrial] = {}
        self.candidates = (profiled_draft_lengths(capacity, profile) if profile else auto_k_candidates(capacity))
        self.samples: dict[int, dict[int, _WidthSample]] = {}
        self._dispatches: dict[int, int] = {}

    @staticmethod
    def _bucket(batch_size: int) -> int:
        # Nearby high-concurrency batches share graphs and often have
        # too few consecutive steps to collect a complete set of probes.
        return batch_size if batch_size <= 16 else (batch_size + 7) // 8 * 8

    def select_step(self, batch_size: int) -> tuple[int, bool]:
        """Return draft length and whether to verify the whole uniform
        prefix."""
        if not self.profile:
            return self._select_online(batch_size), False
        bucket = self._bucket(batch_size)
        if bucket not in self.trials:
            # Nearest calibration point in log space. Active decode rows
            # approximate client concurrency only while the queue is full.
            point, k = min(self.profile, key=lambda p: max(p[0] / bucket, bucket / p[0]))
            # Refilling a large decode batch crosses adjacent eight-row
            # buckets repeatedly. Near the same calibrated power-of-two
            # batch, share one trial to avoid switching K on each refill.
            # Keep the individual bucket for checking prefetched outputs.
            key = bucket
            if point >= 128 and point & (point - 1) == 0 and 7 * point <= 8 * bucket <= 8 * point:
                key = point
            if key not in self.trials:
                # DFlash2's conditional block selection is particularly
                # noisy with very few rows. Aim for 256 row observations
                # before probing a productive full block, at most 4 windows.
                windows = (4 + bucket - 1) // bucket if self.dflash else 1
                self.trials[key] = _ProfileTrial((k, True), self.candidates, baseline_windows=windows)
            self.trials[bucket] = self.trials[key]
        return self.trials[bucket].select()

    def select(self, batch_size: int) -> int:
        return self.select_step(batch_size)[0]

    def prefill_length(self, batch_size: int) -> int:
        """Read the online draft budget without dispatching a decode trial."""
        return self._select_online(batch_size, advance=False)

    def _select_online(self, batch_size: int, *, advance=True) -> int:
        batch_size = self._bucket(batch_size)
        if batch_size not in self.samples:
            if not advance:
                return self.candidates[0]
            self.samples[batch_size] = {k: _WidthSample() for k in self.candidates}
        widths = self.samples[batch_size]
        # Continuous merges can make a particular width impossible to time.
        # Bound its trial in dispatches, independently of valid observations.
        step = self._dispatches.get(batch_size, 0) + 1
        interval = 32 * len(widths)
        ready = [k for k, sample in widths.items() if sample.retry_at <= step]
        if not ready:
            # No timings from an entire pass. Retry in the same order.
            ready = [min(widths, key=lambda k: widths[k].retry_at)]
        for k in ready:
            if widths[k].observations < 2:
                break
        else:
            k = min(ready, key=lambda k: widths[k].last_step)
            if step - widths[k].last_step <= interval:
                k = max(ready, key=lambda k: widths[k].tokens / widths[k].milliseconds)
        if not advance:
            return k
        self._dispatches[batch_size] = step
        sample = widths[k]
        sample.unanswered += 1
        if sample.unanswered >= 16:
            sample.unanswered = 0
            sample.retry_at = step + interval
        return k

    def observe(self, tokens: torch.Tensor, stop_pos: torch.Tensor | None, milliseconds: float,
                proposal_k: int | None = None, *, adaptive: bool = False, active: list[bool] | None = None):
        """Consume completed CPU outputs; ignore truncated positions after a
        stop."""
        if milliseconds <= 0 or not isfinite(milliseconds):
            return
        batch_size, width = tokens.shape
        if not batch_size:
            return
        bucket = self._bucket(batch_size)
        live = batch_size
        if active is not None and not all(active):
            # A prefetched batch may contain completed rows. Only learn
            # from the survivors when they still represent the same bucket.
            live = sum(active)
            if not self.profile or self._bucket(live) != bucket:
                return
        else:
            active = None
        k = width - 1 if proposal_k is None else proposal_k
        # Several active sizes share a bucket. Compare progress per request
        # so a trial cannot win solely by running with more active rows.
        committed = _committed_tokens(tokens, stop_pos, active) / live
        if self.profile:
            self.trials[bucket].observe((k, not adaptive), committed, milliseconds)
            return
        widths = self.samples[bucket]
        sample = widths[k]
        weight = 1.0 if sample.observations == 0 else 0.25
        sample.tokens += weight * (committed - sample.tokens)
        sample.milliseconds += weight * (milliseconds - sample.milliseconds)
        sample.observations += 1
        sample.last_step = self._dispatches[bucket]
        sample.unanswered = sample.retry_at = 0


def verification_query_lengths(verify_policy, draft_policy, default_width, *, auto_k=False, adaptive=False):
    if adaptive:
        return tuple(range(default_width, 0, -1))
    if auto_k:
        return tuple(k + 1 for k in sorted(auto_k_candidates(default_width - 1), reverse=True))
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
    proposal = getattr(extra_inputs, 'proposal', None)
    return execution, extra_inputs.clone(
        proposal=proposal.prefix(length) if proposal is not None else None,
        draft_features=extra_inputs.draft_features[:, :length] if extra_inputs.draft_features is not None else None,
        output_draft_token_ids=extra_inputs.output_draft_token_ids[:, :length].contiguous())

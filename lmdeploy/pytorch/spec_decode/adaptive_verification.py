# Copyright (c) OpenMMLab. All rights reserved.
"""Acceptance estimation and cost-based allocation for speculative
verification."""
from dataclasses import dataclass, field

import numpy as np
import torch


def profile_forward(forward):
    """Measure steady-state GPU forward time after the shape has been
    warmed."""
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    replays = 5
    for _ in range(replays):
        forward()
    end.record()
    end.synchronize()
    return max(start.elapsed_time(end) / replays, 1e-6)


def draft_log_odds(logits, tokens):
    """Log odds of the selected token calculated in FP32 without rounding q to
    one."""
    values = logits.float()
    chosen = values.gather(-1, tokens)
    others = values.scatter(-1, tokens, -torch.inf).logsumexp(dim=-1, keepdim=True)
    return (chosen - others).clamp(-40, 40)


@dataclass
class ForwardCosts:
    """Measured target and proposer forward times by active batch and query
    width."""
    target: dict = field(default_factory=dict)
    draft: dict = field(default_factory=dict)
    context: dict = field(default_factory=dict)
    projection: dict = field(default_factory=dict)

    _tables: dict = field(default_factory=dict, init=False, repr=False)

    def group_costs(self, batch, capacity, next_k, method, anchor_extra):
        """Reuse measured curves across requests until the next engine
        warmup."""
        key = (method, next_k, anchor_extra)
        table = self._tables.get(key)
        if table is None or table.shape[0] <= capacity or table.shape[1] <= batch:
            size = max(batch, max((b for b, _ in self.target), default=0))
            width = max(capacity, table.shape[0] - 1 if table is not None else 0)
            table = self._interpolate(size, width, next_k, method, anchor_extra)
            self._tables[key] = table
        return table[:capacity + 1, :batch + 1]

    def _interpolate(self, batch, capacity, next_k, method, anchor_extra):
        """Interpolate missing batch sizes.

        Index [k,n] costs one uniform group of n rows.
        """
        rows = np.arange(1, batch + 1)

        def curve(table, width):
            points = sorted((b, value) for (b, w), value in table.items() if w == width)
            if not points:
                raise RuntimeError(f'Missing adaptive verification warmup profile for query width {width}.')
            return np.interp(rows, *zip(*points))

        result = np.zeros((capacity + 1, batch + 1))
        for k in range(capacity + 1):
            target = curve(self.target, k + 1)
            if method == 'dspark':
                draft = curve(self.context, k + 1)
                if next_k:
                    draft = draft + curve(self.draft, next_k + anchor_extra)
            else:
                draft = curve(self.draft, k + 1)
                if next_k:
                    draft = draft + (next_k - 1) * curve(self.draft, 1) + next_k * curve(self.projection, 1)
            result[k, 1:] = target + draft
        return result


class AdaptiveVerification:
    """Estimate conditional acceptance and maximize expected committed tokens
    per millisecond."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.slope = 0.5
        self.bias = np.full(capacity, -0.2)
        self.costs = ForwardCosts()
        self.info = np.zeros((capacity, 6))
        self.steps = 0

    def probabilities(self, features):
        score = self.slope * features + self.bias[:features.shape[1]]
        return 1 / (1 + np.exp(-np.clip(score, -40, 40)))

    def observe(self, features, verified, accepted):
        """Only the accepted prefix and its first rejection have observable
        labels."""
        position = np.arange(features.shape[1])
        observed = (position < verified[:, None]) & (position <= accepted[:, None])
        pred = self.probabilities(features)
        weight = observed * pred * (1 - pred)
        residual = observed * ((position < accepted[:, None]) - pred)
        stats = (weight * features**2, weight * features, weight, residual * features, residual, observed)
        self.info[:len(position)] += np.stack([v.sum(axis=0) for v in stats], axis=1)
        self.steps += 1
        if self.steps == 100:
            xx, xb, bb, gx, gb, count = self.info.T
            # Eliminate the diagonal intercept block of the regularized
            # Newton system. Damp poorly observed positions separately.
            bb = bb + 1e-3
            n = count.sum()
            delta = (gx.sum() - (xb * gb / bb).sum()) / (1e-3 + xx.sum() - (xb**2 / bb).sum())
            delta *= n / (n + 50)
            if not np.isfinite(delta) or self.slope + delta < 0:
                delta = 0.
            self.slope += delta
            update = (gb - xb * delta) / bb * count / (count + 50)
            self.bias += np.where(np.isfinite(update), update, 0.)
            self.info.fill(0)
            self.steps = 0

    def select(self, probabilities, available, costs):
        """Evaluate budgets in stable survival order.

        Charge each launched width group once.
        """
        batch, width = probabilities.shape
        survival = np.cumprod(np.clip(probabilities, 0, 1), axis=1)
        # The survival ordering can miss a profitable single graph when
        # confidence differs across rows. Always compare the best uniform prefix.
        common = int(available.min())
        uniform = (batch + np.r_[0, survival[:, :common].sum(axis=0).cumsum()]) / costs[:common + 1, batch]
        best = int(uniform.argmax())
        if batch == 1:
            return np.array([best])
        # Any mixed plan launches at least two groups. Even verifying all
        # available candidates cannot beat this bound at low occupancy.
        valid = np.arange(width) < available[:, None]
        upper_tokens = batch + survival.sum(where=valid, dtype=np.float64)
        if 2 * costs[:, 1:batch].min() * uniform[best] >= upper_tokens:
            return np.full(batch, best)
        slots = np.flatnonzero(valid)
        order = slots[np.argsort(-survival.ravel()[slots], kind='stable')]
        if not order.size:
            return np.zeros(batch, dtype=int)
        positions = order % width
        # Each admission moves one request from group k to k+1. Evaluate
        # all budgets using the measured costs for the resulting group sizes.
        total = np.empty(order.size + 1)
        total[0] = costs[0, batch]
        sizes = np.zeros(width + 1, dtype=np.intp)
        sizes[0] = batch
        # Bound the temporary matrix for unusually long draft windows.
        block = max(1, 65536 // (width + 1))
        groups = np.arange(width + 1)[:, None]
        for start in range(0, order.size, block):
            moves = positions[start:start + block]
            steps = np.zeros((width + 1, moves.size), dtype=np.intp)
            columns = np.arange(moves.size)
            steps[moves, columns] = -1
            steps[moves + 1, columns] = 1
            steps[:, 0] += sizes
            np.cumsum(steps, axis=1, out=steps)
            total[start + 1:start + 1 + moves.size] = costs[groups, steps].sum(axis=0)
            sizes = steps[:, -1]
        expected = batch + np.r_[0, np.cumsum(survival.ravel()[order])]
        scores = expected / total
        budget = scores.argmax()
        if uniform[best] >= scores[budget]:
            return np.full(batch, best)
        return np.bincount(order[:budget] // width, minlength=batch)


@dataclass
class DistributedVerification:
    """Choose one target width and one DSpark query width per EP step.

    All ranks exchange the same number of integers through the existing DP metadata gather. Only real decode rows
    contribute expected token counts. Use the busiest decode rank's timing curve since graphs pad to its batch.
    """

    extra: object
    proposal: int
    limit: int
    expected: list[int]
    latency: list[int]
    verified: int = 0
    fit_features: np.ndarray | None = None

    @classmethod
    def prepare(cls, inputs, extra, proposal, policy, config):
        capacity = policy.capacity
        if proposal is None:
            proposal = capacity
        if not inputs.is_decoding or inputs.is_dummy:
            zeros = [0] * (capacity + 1)
            return cls(extra, proposal, capacity, zeros, zeros)
        batch, width = extra.output_draft_token_ids.shape
        available = width
        if extra.mixed_draft_lengths:
            available = int((extra.output_draft_token_ids >= 0).sum(-1).min().item())
        expected = np.zeros(capacity + 1)
        expected[0] = batch
        fit_features = None
        if available:
            probs = extra.draft_features[:, :available].float().cpu().numpy()
            if not config.dspark.enable_confidence_head:
                # Retain local, unpadded log odds. Only expected token
                # counts and costs participate in the DP exchange.
                fit_features = probs
                probs = policy.probabilities(probs)
            expected[1:available + 1] = np.cumprod(probs, axis=1).sum(axis=0)
        costs = policy.costs.group_costs(batch, capacity, proposal, 'dspark',
                                         int(not config.dspark.sample_from_anchor))
        return cls(extra, proposal, available, np.rint(expected.cumsum() * 1e6).astype(int).tolist(),
                   np.maximum(1, np.rint(costs[:, batch] * 1e6)).astype(int).tolist(), fit_features=fit_features)

    def values(self):
        return [self.proposal, self.limit, *self.expected, *self.latency]

    def resolve(self, inputs, meta, gathered):
        """Update token counts before building DP metadata and graph
        padding."""
        votes = gathered.numpy()
        decoding = meta.is_decoding.bool().numpy()
        active = ~meta.is_dummy.bool().numpy()
        real_decode = active & decoding
        batches = meta.batch_size.numpy()
        voters = real_decode if real_decode.any() else active
        leader = int((voters * batches).argmax())
        self.proposal = int(votes[leader, 0])
        if real_decode.any():
            end = int(votes[real_decode, 1].min()) + 1
            expected = votes[real_decode, 2:2 + end].sum(axis=0)
            start = 2 + len(self.expected)
            self.verified = int(np.argmax(expected / votes[leader, start:start + end]))
        self.extra = self.extra.clone(draft_length=self.proposal)
        if inputs.is_decoding:
            from .verification import select_verification_inputs
            inputs, self.extra = select_verification_inputs(inputs, self.extra, self.verified)
        counts = torch.where(meta.is_decoding.bool(), meta.batch_size * (1 + self.verified), meta.num_tokens)
        meta.num_tokens = counts
        meta.draft_num_tokens = counts
        return inputs

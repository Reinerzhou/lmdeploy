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

    def group_costs(self, batch, capacity, next_k, method, anchor_extra):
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
        valid = np.arange(width) < available[:, None]
        slots = np.flatnonzero(valid)
        order = slots[np.argsort(-survival.ravel()[slots], kind='stable')]
        if not order.size:
            return np.zeros(batch, dtype=int)
        positions = order % width
        # Each admission moves one request from group k to k+1. Evaluate
        # all budgets using the measured costs for the resulting group sizes.
        changes = np.zeros(order.size)
        for k in range(width + 1):
            steps = (positions == k - 1).astype(int) - (positions == k)
            affected = np.flatnonzero(steps)
            start = batch if k == 0 else 0
            sizes = start + np.cumsum(steps[affected])
            changes[affected] += costs[k, sizes] - costs[k, sizes - steps[affected]]
        total = costs[0, batch] + np.r_[0, np.cumsum(changes)]
        expected = batch + np.r_[0, np.cumsum(survival.ravel()[order])]
        budget = np.argmax(expected / total)
        return np.bincount(order[:budget] // width, minlength=batch)

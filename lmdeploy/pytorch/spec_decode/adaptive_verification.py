# Copyright (c) OpenMMLab. All rights reserved.
"""Acceptance estimation and cost-based allocation for speculative
verification."""
from dataclasses import dataclass, field, replace
from functools import partial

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


def warmup_mixed_forward(forward, inputs, **kwargs):
    """Warm a local decode forward with a peer in prefill, outside the full
    graph."""
    mixed = inputs.clone(dp_meta=replace(inputs.dp_meta, dp_is_decoding=False))
    call = partial(forward, mixed, **kwargs)
    call()
    return call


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
    use_graphs: bool = False
    target_all_fit: dict = field(default_factory=dict)
    target_projection: dict = field(default_factory=dict)
    kpool_limit: int = 0
    mixed_target: dict = field(default_factory=dict)
    mixed_draft: dict = field(default_factory=dict)
    local_draft_head: bool = False

    _tables: dict = field(default_factory=dict, init=False, repr=False)
    _queries: dict = field(default_factory=dict, init=False, repr=False)

    def block_query_times(self, batch, capacity, anchor_extra, method):
        """Time one padded block query, including the shared head for
        DFlash2."""
        key = (batch, capacity, anchor_extra, self.use_graphs, method, self.local_draft_head)
        if key not in self._queries:
            # Widths not warmed by Auto K cannot be selected. Keep a fixed
            # vector size across ranks, including prefill and dummy ranks.
            eager = [0] + [-1] * capacity
            replay = eager.copy()
            for k in range(1, capacity + 1):
                width = k + anchor_extra
                points = sorted((b, t) for (b, w), t in self.draft.items() if w == width)
                if points:
                    rows, times = zip(*points)
                    idx = min(np.searchsorted(rows, batch), len(rows) - 1)
                    # DFlash2 profiles its target head and conditional selector
                    # outside the draft transformer. DSpark includes its head.
                    projection = ([self.projection[b, width] for b in rows] if method == 'dflash'
                                  else [0.] * len(rows))
                    head = np.interp(batch, rows, projection) if self.local_draft_head else projection[idx]
                    replay[k] = round((times[idx] + head) * 1e6)
                    if self.mixed_draft:
                        times = [self.mixed_draft[b, width] for b in rows]
                    eager[k] = round(np.interp(batch, rows, np.add(times, projection)) * 1e6)
            self._queries[key] = eager + replay if self.use_graphs else eager
        return self._queries[key]

    def all_fit_width(self, inputs):
        """Largest TP query width taking the short-context path."""
        if not self.kpool_limit or inputs.max_kv_seqlen is None or inputs.max_kv_seqlen < inputs.max_q_seqlen:
            return 0
        # select_verification_inputs replaces the reserved query width with
        # the chosen prefix plus the target token, also for TP subgroups.
        history = inputs.max_kv_seqlen - inputs.max_q_seqlen
        return max(0, min(inputs.max_q_seqlen, self.kpool_limit - history))

    def group_costs(self, batch, capacity, next_k, method, anchor_extra, *, all_fit_width=0, graph=True):
        """Reuse measured curves across requests until the next engine
        warmup."""
        graph = graph and self.use_graphs
        key = (method, next_k, anchor_extra, all_fit_width, graph)
        table = self._tables.get(key)
        if table is None or table.shape[0] <= capacity or table.shape[1] <= batch:
            size = max(batch, max((b for b, _ in self.target), default=0))
            width = max(capacity, table.shape[0] - 1 if table is not None else 0)
            table = self._interpolate(size, width, next_k, method, anchor_extra, all_fit_width, graph)
            self._tables[key] = table
        return table[:capacity + 1, :batch + 1]

    def _interpolate(self, batch, capacity, next_k, method, anchor_extra, all_fit_width=0, graph=False):
        """Round graph replays up to their capture buckets and interpolate
        eager work.

        Index [k,n] costs one uniform group of n rows.
        """
        rows = np.arange(1, batch + 1)

        def curve(table, width, replay=False):
            points = sorted((b, value) for (b, w), value in table.items() if w == width)
            if not points:
                raise RuntimeError(f'Missing adaptive verification warmup profile for query width {width}.')
            sizes, times = zip(*points)
            if replay and graph:
                # Match CUDAGraphRunner._get_capture_tokens independently
                # for the target and draft runners' measured capture sizes.
                return np.take(times, np.searchsorted(sizes, rows), mode='clip')
            return np.interp(rows, sizes, times)

        result = np.zeros((capacity + 1, batch + 1))
        for k in range(capacity + 1):
            table = self.target_all_fit if k + 1 <= all_fit_width else self.target
            if not graph and self.mixed_target:
                table = self.mixed_target
            target = curve(table, k + 1, replay=True)
            if self.target_projection:
                target = target + curve(self.target_projection, k + 1)
            if method in ('dspark', 'dflash'):
                draft = curve(self.context, k + 1)
                if next_k:
                    draft = draft + curve(self.draft, next_k + anchor_extra, replay=True)
                    if method == 'dflash':
                        draft = draft + curve(self.projection, next_k + anchor_extra, replay=True)
            else:
                draft = curve(self.draft, k + 1, replay=True)
                if next_k:
                    draft = draft + (next_k - 1) * curve(self.draft, 1, replay=True)
                    draft = draft + next_k * curve(self.projection, 1)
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
        return np.where(np.isfinite(features), 1 / (1 + np.exp(-np.clip(score, -40, 40))), 0.)

    def observe_output(self, features, verified, output, remaining):
        """Limit training labels to the emitted prefix."""
        accepted = (output.next_token_ids >= 0).sum(-1) - 1
        # Keep one host transfer. A stop inside the accepted prefix includes the stop token;
        # a stop on a replacement still provides a real rejection label.
        accepted, stop_pos, remaining = torch.stack((accepted, output.stop_pos, remaining)).cpu().numpy()
        observed = np.minimum(verified, np.maximum(remaining, 0))
        observed = np.where(stop_pos >= 0, np.minimum(observed, stop_pos + 1), observed)
        self.observe(features, observed, accepted)

    def observe(self, features, verified, accepted):
        """Only the accepted prefix and its first rejection have observable
        labels."""
        position = np.arange(features.shape[1])
        observed = (position < verified[:, None]) & (position <= accepted[:, None]) & np.isfinite(features)
        pred = self.probabilities(features)
        features = np.where(observed, features, 0.)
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
    """Choose one target width and one block query width per EP step.

    All ranks exchange the same number of integers through the existing DP metadata gather. Only real decode rows
    contribute expected token counts. Use the busiest decode rank's timing curve since graphs pad to its batch.
    """

    extra: object
    proposal: int
    limit: int
    expected: list[int]
    latency: list[int]
    query_times: list[int]
    verified: int = 0
    fit_features: np.ndarray | None = None
    kpool_limit: int = 0
    owner: bool = True
    full_window: bool = False

    @classmethod
    def prepare(cls, inputs, extra, proposal, policy, config, *, owner=True, full_window=False):
        capacity = policy.capacity
        if proposal is None:
            proposal = capacity
        method = getattr(config, 'method', 'dspark')
        dflash = method == 'dflash'
        # The common decode flag and KV bound are known only after the
        # gather. Send the leader's possible curves in the same collective:
        # mixed prefill, optional full graph, then the optional short path.
        costs = policy.costs
        modes = [(False, 0)]
        if costs.use_graphs:
            modes.append((True, 0))
        if costs.kpool_limit:
            modes.append((costs.use_graphs, capacity + 1))
        anchor = int(dflash or not config.dspark.sample_from_anchor)
        batch = inputs.seq_length.numel()
        queries = (costs.block_query_times(batch, capacity, anchor, method) if owner
                   else [0] * ((capacity + 1) * (1 + int(costs.use_graphs))))
        # Only the TP owner holds the conditional proposal and real scores.
        # A full-window vote needs only the known valid prefix, without a
        # device-to-host copy or a per-row probability fit.
        decode = owner and inputs.is_decoding and not inputs.is_dummy
        available = capacity
        if decode:
            available = extra.output_draft_token_ids.size(1)
            if extra.mixed_draft_lengths:
                common = getattr(extra, 'common_draft_length', 0)
                if full_window and common:
                    available = min(common, available)
                else:
                    available = int((extra.output_draft_token_ids >= 0).sum(-1).min().item())
        if not decode or full_window:
            zeros = [0] * (capacity + 1)
            return cls(extra, proposal, available, zeros, zeros * len(modes), queries, kpool_limit=costs.kpool_limit,
                       owner=owner, full_window=full_window)
        expected = np.zeros(capacity + 1)
        expected[0] = batch
        fit_features = None
        if available:
            probs = extra.draft_features[:, :available].float().cpu().numpy()
            if dflash or not config.dspark.enable_confidence_head:
                # Retain local, unpadded log odds. Only expected token
                # counts and costs participate in the DP exchange.
                fit_features = probs
                probs = policy.probabilities(probs)
            expected[1:available + 1] = np.cumprod(probs, axis=1).sum(axis=0)
        # Target and context use local decode rows. The shared block
        # query is charged separately after resolving the global plan.
        times = [costs.group_costs(batch, capacity, 0, method, anchor,
                                   graph=graph, all_fit_width=width)[:, batch] for graph, width in modes]
        latency = np.maximum(1, np.rint(np.concatenate(times) * 1e6)).astype(int).tolist()
        return cls(extra, proposal, available, np.rint(expected.cumsum() * 1e6).astype(int).tolist(),
                   latency, queries, fit_features=fit_features, kpool_limit=costs.kpool_limit)

    def values(self):
        return [self.proposal, self.limit, int(self.owner), int(self.full_window),
                *self.expected, *self.latency, *self.query_times]

    def resolve(self, inputs, meta, gathered):
        """Update token counts before building DP metadata and graph
        padding."""
        votes = gathered.numpy()
        decoding = meta.is_decoding.bool().numpy()
        owners = votes[:, 2].astype(bool)
        active = ~meta.is_dummy.bool().numpy() & owners
        real_decode = active & decoding
        batches = meta.batch_size.numpy()
        has_decode = real_decode.any()
        voters = real_decode if has_decode else active
        leader = int((voters * batches).argmax())
        self.proposal = int(votes[leader, 0])
        self.full_window = bool(votes[leader, 3])
        if has_decode:
            self.limit = int(votes[real_decode, 1].min())
            if self.full_window:
                self.verified = min(self.proposal, self.limit)
            else:
                query_rank = int((batches * owners).argmax())
                self.verified = self._adaptive_length(meta, votes, real_decode, leader, query_rank, self.limit)
        self.extra = self.extra.clone(draft_length=self.proposal, proposal=self.extra.proposal)
        if inputs.is_decoding:
            from .verification import select_verification_inputs
            inputs, self.extra = select_verification_inputs(inputs, self.extra, self.verified)
        counts = torch.where(meta.is_decoding.bool(), meta.batch_size * (1 + self.verified), meta.num_tokens)
        meta.num_tokens = counts
        meta.draft_num_tokens = counts
        return inputs

    def _adaptive_length(self, meta, votes, real_decode, leader, query_rank, limit):
        # The busiest decode owner chooses the mode. Only participants
        # requesting adaptive verification have scored their drafts. All
        # active replicas constrain the legal prefix, including full votes.
        size = len(self.expected)
        end = limit + 1
        expected = votes[real_decode & (votes[:, 3] == 0), 4:4 + end].sum(axis=0)
        start = 4 + size
        all_decode = meta.is_decoding.bool().all().item()
        graph = all_decode and len(self.query_times) > size
        if all_decode:
            if graph:
                start += size
            # Both eager and graph decode use the common, unsliced KV
            # upper bound. Mixed DP never takes the short path.
            bounds = getattr(meta, 'max_kv_seqlen', None)
            if self.kpool_limit and bounds is not None and 0 < int(bounds.max()) <= self.kpool_limit:
                start += size
        # prepare_query pads to max(all batches), even during mixed
        # prefill/decode. Use the same rank's timings on every peer.
        query_start = 4 + size + len(self.latency) + (size if graph else 0)
        query = votes[query_rank, query_start + self.proposal]
        if query < 0:
            raise RuntimeError(f'Missing block draft warmup for proposal length {self.proposal}.')
        return int(np.argmax(expected / (votes[leader, start:start + end] + query)))

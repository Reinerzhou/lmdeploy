# Copyright (c) OpenMMLab. All rights reserved.
from dataclasses import dataclass, fields, replace

import torch


@dataclass
class CandidateProposal:
    """Worker-owned compact q, with token/position identity for stale-row
    checks.

    Never sent back to the CPU scheduler. Every row operation must match the operation on draft IDs. Clones own storage
    rather than aliasing graph scratch.
    """
    candidate_ids: torch.Tensor
    candidate_probs: torch.Tensor
    selected_ids: torch.Tensor
    anchor_ids: torch.Tensor
    positions: torch.Tensor
    valid: torch.Tensor
    sequence_ids: torch.Tensor | None = None

    def clone(self):
        """Clone all present tensors so the proposal owns independent
        storage."""
        return type(self)(**{f.name: (getattr(self, f.name).clone() if getattr(self, f.name) is not None else None)
                            for f in fields(self)})

    def select(self, indices):
        """Index every present field identically; basic indexing may retain
        storage views."""
        if indices is Ellipsis:
            return self
        return type(self)(**{f.name: (getattr(self, f.name)[indices] if getattr(self, f.name) is not None else None)
                            for f in fields(self)})

    def merge(self, other):
        """Concatenate proposal rows, requiring matching sequence-identity
        presence."""
        if (self.sequence_ids is None) != (other.sequence_ids is None):
            raise RuntimeError('Cannot merge DFlash2 proposal rows with missing sequence identity.')
        width = max(self.selected_ids.size(1), other.selected_ids.size(1))
        left, right = self._pad(width), other._pad(width)
        return type(self)(**{f.name: (torch.cat([getattr(left, f.name), getattr(right, f.name)])
                                     if getattr(self, f.name) is not None else None) for f in fields(self)})

    def _pad(self, width):
        """Align q with a retained batch while keeping the suffix invalid."""
        missing = width - self.selected_ids.size(1)
        if not missing:
            return self
        pad = torch.nn.functional.pad
        return replace(self, candidate_ids=pad(self.candidate_ids, (0, 0, 0, missing)),
                       candidate_probs=pad(self.candidate_probs, (0, 0, 0, missing)),
                       selected_ids=pad(self.selected_ids, (0, missing), value=-1))

    def prefix(self, width):
        """Read the same conditional distributions as the verified draft
        IDs."""
        if not 0 <= width <= self.selected_ids.size(1):
            raise ValueError('DFlash2 verification exceeds its retained proposal.')
        return replace(self, candidate_ids=self.candidate_ids[:, :width],
                       candidate_probs=self.candidate_probs[:, :width], selected_ids=self.selected_ids[:, :width])

    def validate(self, draft_ids, input_ids, positions, sequence_ids=None):
        """Validate all rows and their token, anchor and position identities.

        Sequence identities must also match when supplied. Tensor checks use asynchronous assertions without
        synchronizing device results to the host.
        """
        if (self.sequence_ids is None) != (sequence_ids is None):
            raise RuntimeError('DFlash2 proposal is missing its sequence identity.')
        if sequence_ids is not None:
            torch._assert_async((self.sequence_ids == sequence_ids).all(),
                                'DFlash2 stale proposal sequence/generation.')
        torch._assert_async(self.valid.all(), 'DFlash2 invalid proposal row; regenerate before verification.')
        torch._assert_async((self.selected_ids == draft_ids).all(), 'DFlash2 stale proposal token IDs.')
        torch._assert_async((self.anchor_ids == input_ids[:, 0]).all(), 'DFlash2 stale proposal anchor.')
        torch._assert_async((self.positions == positions).all(), 'DFlash2 stale proposal position/generation.')

    def dense(self, vocab_size, out=None):
        """Scatter compact q into a zero-filled (batch, steps, vocab_size)
        tensor.

        If out is supplied, reuse a contiguous view of its storage. Shorter drafts cannot use a slice across steps,
        which leaves gaps between rows.
        """
        shape = (*self.candidate_ids.shape[:2], vocab_size)
        if out is None:
            out = torch.zeros(shape, dtype=torch.float32, device=self.candidate_probs.device)
        else:
            if out.shape[1:] == shape[1:]:
                out = out[:shape[0]]
            else:
                out = out.view(-1)[:shape[0] * shape[1] * shape[2]].view(shape)
            out.zero_()
        return out.scatter_(-1, self.candidate_ids, self.candidate_probs)

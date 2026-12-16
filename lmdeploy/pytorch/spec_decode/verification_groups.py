# Copyright (c) OpenMMLab. All rights reserved.
"""Row selection for mixed-width verification on LMDeploy's uniform-width
graphs."""
from dataclasses import fields, replace

import numpy as np
import torch


def select_inputs(inputs, rows, indices):
    """Gather retained decode rows before slicing their verification window."""
    from lmdeploy.pytorch.model_inputs import ModelInputsDelta
    from lmdeploy.pytorch.strategies.ar_spec.step_inputs import _reindex_model_inputs_arspec
    width = inputs.max_q_seqlen
    kv_bound = min(inputs.sum_kv_seqlen - width * (len(inputs.seq_length) - len(rows)),
                   inputs.max_kv_seqlen * len(rows))
    delta = ModelInputsDelta(indices, None, np.asarray(rows), width, inputs.max_kv_seqlen, kv_bound)
    return _reindex_model_inputs_arspec(inputs, delta, width - 1)


def select_sampling(inputs, rows, indices, first):
    if inputs is None:
        return None
    changes = dict(batch_size=len(rows), session_to_cleanup=inputs.session_to_cleanup if first else None)
    for f in fields(inputs):
        if f.name in ('session_to_cleanup', 'logprob_extra_token_ids'):
            continue
        value = getattr(inputs, f.name)
        if torch.is_tensor(value) and value.ndim and len(value) == inputs.batch_size:
            changes[f.name] = value[indices if value.device == indices.device else rows]
        elif isinstance(value, (list, tuple)) and len(value) == inputs.batch_size:
            changes[f.name] = [value[i] for i in rows]
        elif isinstance(value, np.ndarray) and len(value) == inputs.batch_size:
            changes[f.name] = value[rows]
    return replace(inputs, **changes)


def merge_verification_groups(results, order, width, strategy):
    """Restore scheduler row order.

    Pad only *after* target sampling and draft generation.
    """
    host_inverse = np.argsort(order)
    inverse = torch.as_tensor(host_inverse, device=results[0][2].device)

    def merge(values):
        return torch.cat(values)[inverse]

    def padded(values, fill):
        return [torch.nn.functional.pad(x, (0, width - x.shape[1]), value=fill) for x in values]

    extras, stops, next_ids, outputs, metas = zip(*results)
    proposal = extras[0].proposal
    for part in extras[1:]:
        if (proposal is None) != (part.proposal is None):
            raise RuntimeError('Cannot restore DFlash2 groups with missing proposal state.')
        if proposal is not None:
            proposal = proposal.merge(part.proposal)
    emitted = merge(padded([e.output_token_ids for e in extras], -1))
    rejected = merge([width - e.output_token_ids.shape[1] + e.num_rejected_tokens for e in extras])
    extra = extras[0].clone(next_token_ids=merge(next_ids), output_token_ids=emitted, num_rejected_tokens=rejected,
                            proposal=proposal.select(inverse) if proposal is not None else None,
                            output_draft_token_ids=merge([e.output_draft_token_ids for e in extras]),
                            draft_features=(merge([e.draft_features for e in extras])
                                            if extras[0].draft_features is not None else None))
    extra_outputs = strategy.make_extra_outputs(extra)
    stop = replace(stops[0], num_appendable_ids=merge([s.num_appendable_ids for s in stops]))
    model_metas = None
    if any(m is not None for m in metas):
        flat = [item for m, ids in zip(metas, next_ids) for item in (m if m is not None else [None] * len(ids))]
        model_metas = [flat[i] for i in host_inverse]
    output = None
    if outputs[0] is not None:
        logprobs = outputs[0].logprobs
        if logprobs is not None:
            def merge_logprobs(key, fill):
                values = []
                for o in outputs:
                    t = getattr(o.logprobs, key).unflatten(0, o.next_token_ids.shape)
                    values.append(torch.nn.functional.pad(t, (0, 0, 0, width - t.shape[1]), value=fill))
                return merge(values).flatten(0, 1)
            logprobs = replace(logprobs, vals=merge_logprobs('vals', -torch.inf),
                               indices=merge_logprobs('indices', -1))
        output = replace(outputs[0], next_token_ids=emitted, stopped=merge([o.stopped for o in outputs]),
                         stop_pos=merge([o.stop_pos for o in outputs]), logprobs=logprobs,
                         model_metas=model_metas, extra_outputs=extra_outputs)
    return extra, stop, extra_outputs, extra.next_token_ids, output, model_metas

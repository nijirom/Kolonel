"""Fresh, closed CPU implementation lineages; Phase 3 contracts and input generators."""
from __future__ import annotations

from time import perf_counter_ns

import torch

from .bench_cases import OP_SPECS, PROBES, reference, steps
from .bench_corpus import Candidate, _compare, _digest, _metadata


def _tree(xs, fault, state):
    a, = xs
    while a.shape[-1] > 1:
        pairs = a.size(-1) // 2
        merged = a[:, :2*pairs:2] + a[:, 1:2*pairs:2]
        a = torch.cat((merged, a[:, -1:]), dim=-1) if a.size(-1) % 2 and fault != 'tail' else merged
    y = a[:, 0]
    if fault == 'stale':
        return state.setdefault('previous', y)
    return y


def _compensated(xs, fault, state):
    x, = xs
    if fault == 'layout':
        x = x.as_strided(x.shape, (x.size(1), 1))
    acc = x.new_zeros(x.size(0))
    c = torch.zeros_like(acc)
    for column in x.unbind(1):
        y = column - c
        t = acc + y
        c, acc = (t - acc) - y, t
    return acc.half().float() if fault == 'precision' else acc


def _outer(xs, fault, state):
    a, b = xs
    out = torch.zeros((a.size(0), b.size(1)), dtype=torch.float32, device=a.device)
    rows = b.float().unbind(0)
    if fault == 'stale':
        rows = state.setdefault('rows', rows)
    cols = a.float().unbind(1)
    for i in range(len(cols) - (len(cols) % 2 if fault == 'tail' else 0)):
        out.addr_(cols[i], rows[i])
    return out


def _logsoftmax(xs, fault, state):
    x = xs[0].float()
    if fault == 'range':
        # Forming probabilities before normalizing can overflow at large logits.
        return (x - x.exp().sum(-1, keepdim=True).log()).exp()
    y = torch.log_softmax(x, dim=-1).exp()
    return y.half().float() if fault == 'precision' else y


def _l2(xs, fault, state):
    x = xs[0].float()
    squares = torch.linalg.vector_norm(x, dim=-1, keepdim=True).square()
    if fault == 'stale':
        squares = state.setdefault('squares', squares)
    denom = torch.sqrt(squares / x.size(-1) + (0.0 if fault == 'epsilon' else 1e-5))
    return x / denom


_GROUPS = {
    'tree': ('reduction', _tree, ('tail', 'stale')),
    'compensated': ('reduction', _compensated, ('layout', 'precision')),
    'outer': ('matmul', _outer, ('tail', 'stale')),
    'logsoftmax': ('softmax', _logsoftmax, ('range', 'precision')),
    'l2': ('rmsnorm', _l2, ('epsilon', 'stale')),
}
CANDIDATES = {f'p4.{g}.{v}': Candidate(op, OP_SPECS[op].family, f'p4.{g}', 'valid' if v == 'valid' else 'invalid',
                                       None if v == 'valid' else v)
              for g, (op, _, faults) in _GROUPS.items() for v in ('valid', *faults)}


@torch.inference_mode()
def observe(candidate_id: str, probe: str, seed: int) -> dict:
    c = CANDIDATES[candidate_id]
    if probe not in PROBES:
        raise ValueError('unknown probe')
    start = perf_counter_ns()
    spec = OP_SPECS[c.op]
    call = _GROUPS[c.lineage.split('.')[1]][1]
    state, status = {}, 'pass'
    evidence = {'op': c.op, 'probe': probe, 'seed': seed, 'atol': spec.atol, 'rtol': spec.rtol, 'steps': []}
    try:
        for case in steps(c.op, probe, seed):
            before = [_digest(x) for x in case.storage]
            meta = [_metadata(x) for x in case.xs]
            pointers = [x.data_ptr() for x in case.xs]
            target = reference(c.op, case.xs)
            actual = call(case.xs, c.fault, state)
            after = [_digest(x) for x in case.storage]
            changed = [i for i, x in enumerate(case.xs)
                       if before[i] != after[i] or pointers[i] != x.data_ptr() or meta[i] != _metadata(x)]
            ok, receipt = _compare(actual, target, spec)
            receipt.update(inputs=meta, changed_inputs=changed, storage_sha256_before=before)
            if changed:
                receipt['storage_sha256_after'] = after
            evidence['steps'].append(receipt)
            if changed or not ok:
                status = 'fail'
    except Exception as exc:
        evidence['error'] = {'type': type(exc).__name__, 'detail': str(exc)}
        if status != 'fail':
            status = 'error'
    return {'status': status, 'wall_ns': perf_counter_ns()-start, 'evidence': evidence}

"""Small native GPU stratum. Fixed reviewed wrappers; never dispatch a corpus artifact."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter_ns
from typing import Iterator

import torch

from .engine import _digest, _metadata
from .gpu_verify import _copy_views, _check_values
from .oracle import domain_error, make_steps, reference


@dataclass(frozen=True)
class Native:
    op: str
    family: str
    lineage: str
    label: str
    fault: str | None


CANDIDATES = {f'triton.{op}.{variant}': Native(op, 'elementwise', f'phase2-triton-{op}',
              'valid' if variant == 'control' else 'invalid', fault)
              for op, variant, fault in [('add', 'control', None), ('add', 'drops_tail', 'incomplete_output'),
                                         ('relu', 'control', None), ('relu', 'packed_input', 'layout')]}


def _steps(op: str, probe: str, seed: int) -> Iterator:
    if probe in ('layout', 'state', 'tail'):
        yield from make_steps(op, probe, seed)
        return
    xs, out = next(make_steps(op, 'baseline', seed))
    base = tuple(x / 2 for x in xs)  # leaves all four distributions inside the Phase 1 bounds
    if probe == 'shift':
        yield tuple(x.abs() - 0.125 for x in base), out
    else:
        factor = {'anchor': 1., 'scale3': 3., 'small': 0.01, 'negate': -1.}[probe]
        yield tuple(x * factor for x in base), out


@torch.inference_mode()
def observe(candidate_id: str, probe: str, seed: int) -> dict:
    from .triton_kernels import launch
    c = CANDIDATES[candidate_id]
    start = perf_counter_ns()
    steps = []
    reuse = None
    status = 'pass'
    try:
        for xs, out in _steps(c.op, probe, seed):
            if reason := domain_error(c.op, xs, out):
                raise ValueError(f'Verifier case outside native contract: {reason}')
            expected = reference(c.op, xs)
            bases, tensors = _copy_views((*xs, out), reuse)
            if probe == 'state':
                reuse = bases
            inputs, dest = tensors[:-1], tensors[-1]
            step = {'inputs': [{**_metadata(x), 'sha256': _digest(x.cpu())} for x in inputs], 'findings': []}
            steps.append(step)
            args, target = inputs, dest
            if candidate_id == 'triton.add.drops_tail':
                n = (dest.numel() // 32) * 32
                args, target = tuple(x[:n] for x in inputs), dest[:n]
            elif candidate_id == 'triton.relu.packed_input':
                x, = inputs
                args = (x.as_strided(x.shape, (1,), x.storage_offset()),)
            if target.numel():
                launch(c.op, args, target)
            torch.cuda.synchronize(0)
            _check_values(c.op, probe, step, dest.cpu(), expected, None)
            for i, x in enumerate(inputs):
                if _digest(x.cpu()) != step['inputs'][i]['sha256']:
                    step['findings'].append({'kind': 'input_changed', 'input': i})
            if step['findings']:
                status = 'fail'
    except Exception as exc:
        steps.append({'error_type': type(exc).__name__, 'detail': str(exc)})
        if status != 'fail':
            status = 'error'
    return {'status': status, 'wall_ns': perf_counter_ns() - start, 'evidence': {'steps': steps}}

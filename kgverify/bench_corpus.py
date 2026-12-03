"""Phase 3 registry and CPU verification wall-time measurements; no dynamic loading."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from time import perf_counter_ns
from typing import Any, Literal

import torch

from .bench_cases import OP_SPECS, PROBES, OpSpec, reference, steps
from .bench_ops import IMPLEMENTATIONS


@dataclass(frozen=True)
class Candidate:
    op: str
    family: str
    lineage: str
    label: Literal['valid', 'invalid']
    fault: str | None


# Ground truth is assigned by construction, never inferred from observations.
CANDIDATES: dict[str, Candidate] = {
    f'{op}.{variant}': Candidate(op, OP_SPECS[op].family, f'{op}.eager-v1',
                                 'valid' if variant == 'valid' else 'invalid',
                                 None if variant == 'valid' else variant)
    for op, (_, faults) in IMPLEMENTATIONS.items() for variant in ('valid', *faults)
}


def _digest(x: torch.Tensor) -> str:
    a = x.detach().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(a).hexdigest()


def _metadata(t: torch.Tensor) -> dict[str, Any]:
    return {'shape': list(t.shape), 'stride': list(t.stride()), 'offset': t.storage_offset(),
            'dtype': str(t.dtype), 'device': str(t.device)}


def _number(t: torch.Tensor) -> float | str:
    return t.item() if t.isfinite().item() else str(t.item())


def _compare(y: torch.Tensor, expected: torch.Tensor, spec: OpSpec) -> tuple[bool, dict]:
    evidence: dict[str, Any] = {'expected_shape': list(expected.shape)}
    if not isinstance(y, torch.Tensor):
        return False, {**evidence, 'violation': 'not_tensor'}
    evidence['output'] = _metadata(y)
    if y.shape != expected.shape or y.device.type != 'cpu' or y.dtype != torch.float32:
        return False, {**evidence, 'violation': 'output_contract'}
    actual = y.double()
    err = (actual - expected).abs()
    finite = actual.isfinite()
    mismatch = ~finite | (err > spec.atol + spec.rtol * expected.abs())
    count = int(mismatch.sum())
    evidence.update(mismatches=count, nonfinite=int((~finite).sum()),
                    max_abs_error=_number(err.max()), output_sha256=_digest(y))
    if count:
        index = int(mismatch.flatten().nonzero()[0, 0])
        evidence['first_mismatch'] = {'flat_index': index, 'expected': float(expected.flatten()[index]),
                                      'actual': _number(actual.flatten()[index])}
    return count == 0, evidence


@torch.inference_mode()
def observe(candidate_id: str, probe: str, seed: int) -> dict[str, Any]:
    """Run exactly one closed fixture/probe cell with fresh private candidate state.

    wall_ns includes case generation, reference, candidate, and evidence collection;
    it is not a device timer. Input checks cover both logical metadata and all bytes
    of the supplied backing buffers (including layout padding).
    """
    candidate = CANDIDATES[candidate_id]
    if probe not in PROBES:
        raise KeyError(probe)
    start = perf_counter_ns()
    op = candidate.op
    impl, _ = IMPLEMENTATIONS[op]
    variant = candidate_id.split('.', 1)[1]
    spec = OP_SPECS[op]
    evidence: dict[str, Any] = {'op': op, 'probe': probe, 'seed': seed, 'atol': spec.atol,
                                'rtol': spec.rtol, 'steps': []}
    state: dict[str, torch.Tensor] = {}
    status = 'pass'
    stage = 'case_generation'
    try:
        for case in steps(op, probe, seed):
            stage = 'reference'
            before = [_digest(t) for t in case.storage]
            meta = [_metadata(t) for t in case.xs]
            pointers = [t.data_ptr() for t in case.xs]
            expected = reference(op, case.xs)
            stage = 'candidate'
            y = impl(variant, case.xs, state)
            stage = 'verification'
            after = [_digest(t) for t in case.storage]
            changed = [i for i, x in enumerate(case.xs)
                       if before[i] != after[i] or pointers[i] != x.data_ptr() or meta[i] != _metadata(x)]
            correct, comparison = _compare(y, expected, spec)
            row = {**comparison, 'inputs': meta, 'storage_sha256_before': before,
                   'changed_inputs': changed}
            if changed:
                row['storage_sha256_after'] = after
            evidence['steps'].append(row)
            if not correct or changed:
                status = 'fail'
            stage = 'case_generation'
    except Exception as exc:
        # Keep execution/infrastructure errors distinct from witnessed mismatches.
        status = 'error'
        evidence['error'] = {'stage': stage, 'type': type(exc).__name__, 'message': str(exc)}
    return {'status': status, 'evidence': evidence, 'wall_ns': perf_counter_ns() - start}

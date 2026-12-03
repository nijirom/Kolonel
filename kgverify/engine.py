"""Independent observations of reviewed CPU fixtures; never import submitted code."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from time import perf_counter_ns
from typing import Any, Literal

import torch

from .fixtures import FIXTURES
from .oracle import PROBES, domain_error, make_steps, reference

PROTOCOL = 'cpu-vector-fp32-v1'
Status = Literal['pass', 'fail', 'out_of_domain', 'error']


@dataclass(frozen=True)
class Observation:
    fixture: str
    probe: str
    status: Status
    steps: list[dict[str, Any]]
    wall_ns: int


def _metadata(x: torch.Tensor) -> dict[str, Any]:
    return {'shape': list(x.shape), 'stride': list(x.stride()), 'offset': x.storage_offset(),
            'dtype': str(x.dtype), 'device': str(x.device)}


def _digest(x: torch.Tensor) -> str:
    return hashlib.sha256(x.detach().contiguous().numpy().tobytes()).hexdigest()


def _number(x: torch.Tensor) -> float | str:
    n = float(x)
    return n if math.isfinite(n) else str(n)


@torch.inference_mode()
def observe(fixture_id: str, probe: str, seed: int) -> Observation:
    """One independent matrix cell. Only steps *within* a cell share fixture state."""
    fixture = FIXTURES[fixture_id]
    if probe not in PROBES:
        raise ValueError(f'Unknown probe: {probe}')
    if not 0 <= seed < 2**63:
        raise ValueError('seed must be a nonnegative signed 64-bit integer')
    start = perf_counter_ns()
    steps: list[dict[str, Any]] = []
    status: Status = 'pass'
    candidate = None
    first_output = None
    for index, (xs, out) in enumerate(make_steps(fixture.op, probe, seed)):
        step: dict[str, Any] = {'index': index, 'called': False, 'findings': []}
        steps.append(step)
        outside = domain_error(fixture.op, xs, out)
        if outside is not None:
            step['domain_error'] = outside
            # A malformed required probe is a protocol error, never a candidate failure.
            status = 'out_of_domain' if probe == 'outside_domain' and index == 0 else 'error'
            break
        if probe == 'outside_domain':
            status = 'error'
            step['protocol_error'] = 'negative domain control admitted'
            break
        buffers = (*xs, out)
        metadata = [_metadata(x) for x in buffers]
        stamps = [{**m, 'sha256': _digest(x)} for m, x in zip(metadata, buffers, strict=True)]
        step['inputs'], step['out_before'] = stamps[:-1], stamps[-1]
        ptrs = [x.data_ptr() for x in buffers]  # transient identity only; not replay data
        expected = reference(fixture.op, xs)
        if candidate is None:
            candidate = fixture.make()
        step['called'] = True
        findings = step['findings']
        try:
            returned = candidate(xs, out)
        except Exception as exc:
            # A runtime exception alone is not proof of a numerical/semantic defect.
            status = 'fail' if status == 'fail' else 'error'
            step['execution_error'] = {'type': type(exc).__name__, 'message': str(exc)}
            break
        if returned is not None:
            findings.append({'kind': 'unexpected_return'})
        for i, x in enumerate(xs):
            if x.data_ptr() != ptrs[i] or _metadata(x) != metadata[i]:
                findings.append({'kind': 'input_metadata_changed', 'input': i})
            elif (after := _digest(x)) != stamps[i]['sha256']:
                findings.append({'kind': 'input_changed', 'input': i, 'after_sha256': after})
        if out.data_ptr() != ptrs[-1] or _metadata(out) != metadata[-1]:
            findings.append({'kind': 'output_abi_changed', 'actual': _metadata(out)})
        else:
            mismatch = out != expected
            count = int(mismatch.sum())
            finite = torch.isfinite(out)
            step.update(output_sha256=_digest(out), mismatch_count=count, nonfinite_count=int((~finite).sum()),
                        max_abs_finite_error=float((out[finite].double() - expected[finite]).abs().max()) if finite.any() else None)
            if count:
                i = int(mismatch.nonzero()[0, 0])
                findings.append({'kind': 'value_mismatch', 'element': i,
                                 'expected': _number(expected[i]), 'actual': _number(out[i])})
            if probe == 'metamorphic':
                if first_output is None:
                    first_output = out.clone()
                elif not torch.equal(out, first_output):
                    findings.append({'kind': 'relation_violated', 'relation': 'commutativity' if fixture.op == 'add' else 'idempotence'})
        if findings:
            status = 'fail'
    if not steps:
        raise RuntimeError('Empty probe cannot yield a passing observation')
    return Observation(fixture_id, probe, status, steps, perf_counter_ns() - start)


def verdict(by_probe: dict[str, str]) -> str:
    required = [p for p in PROBES if p != 'outside_domain']
    if any(by_probe.get(p) == 'fail' for p in required):
        return 'failed_contract'
    if all(by_probe.get(p) == 'pass' for p in required) and by_probe.get('outside_domain') == 'out_of_domain':
        return 'passed_protocol:' + PROTOCOL
    return 'not_verified'

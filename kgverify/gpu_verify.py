"""Verify first-party Triton kernels using the unmodified Phase 1 CPU oracle."""
from __future__ import annotations

from time import perf_counter_ns
from typing import Any

import torch

from .engine import Observation, Status, _digest, _metadata, _number
from .oracle import PROBES, domain_error, make_steps, reference


def _copy_views(host: tuple[torch.Tensor, ...], reuse: tuple[torch.Tensor, ...] | None
                ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    # Tensor.to(device) alone can pack non-dense views and discard their gaps.
    # Copy every physical element, then project the original logical metadata.
    flat = tuple(x.as_strided((x.untyped_storage().nbytes() // x.element_size(),), (1,), 0) for x in host)
    bases = reuse if reuse is not None else tuple(torch.empty_like(x, device='cuda:0') for x in flat)
    for dst, src in zip(bases, flat, strict=True):
        dst.copy_(src)
    views = tuple(b.as_strided(x.shape, x.stride(), x.storage_offset()) for b, x in zip(bases, host, strict=True))
    return bases, views


def _check_values(op: str, probe: str, step: dict[str, Any], actual: torch.Tensor,
                  expected: torch.Tensor, first: torch.Tensor | None) -> None:
    mismatch = actual != expected
    finite = torch.isfinite(actual)
    count = int(mismatch.sum())
    step.update(output_sha256=_digest(actual), mismatch_count=count, nonfinite_count=int((~finite).sum()),
                max_abs_finite_error=float((actual[finite].double() - expected[finite]).abs().max()) if finite.any() else None)
    if count:
        i = int(mismatch.nonzero()[0, 0])
        step['findings'].append({'kind': 'value_mismatch', 'element': i,
                                 'expected': _number(expected[i]), 'actual': _number(actual[i])})
    if probe == 'metamorphic' and first is not None and not torch.equal(first, actual):
        step['findings'].append({'kind': 'relation_violated', 'relation': 'commutativity' if op == 'add' else 'idempotence'})


@torch.inference_mode()
def verify(op: str, probe: str, seed: int) -> Observation:
    """Run one atomic GPU probe; wall_ns includes materialization through synchronized inspection."""
    if op not in ('add', 'relu') or probe not in PROBES:
        raise ValueError(f'unsupported operation/probe: {op}/{probe}')
    if not 0 <= seed < 2**63:
        raise ValueError('seed must be a nonnegative signed 64-bit integer')
    start = perf_counter_ns()
    status: Status = 'pass'
    steps: list[dict[str, Any]] = []
    first = state_bases = None
    for index, (xs, out) in enumerate(make_steps(op, probe, seed)):
        step: dict[str, Any] = {'index': index, 'called': False, 'findings': []}
        steps.append(step)
        outside = domain_error(op, xs, out)
        if outside is not None:
            step['domain_error'] = outside
            status = 'out_of_domain' if probe == 'outside_domain' and index == 0 else 'error'
            break
        if probe == 'outside_domain':
            step['protocol_error'] = 'negative domain control admitted'
            status = 'error'
            break

        expected = reference(op, xs)
        try:
            # No GPU runtime import, allocation or context touch on a negative control.
            from .triton_kernels import launch
            bases, tensors = _copy_views((*xs, out), state_bases)
            if probe == 'state':
                state_bases = bases  # refill the same allocations, including caller-owned out
            gpu_xs, gpu_out = tensors[:-1], tensors[-1]
            metadata = [_metadata(x) for x in tensors]
            stamps = [{**m, 'sha256': _digest(x.cpu())} for x, m in zip(tensors, metadata, strict=True)]
            step['inputs'], step['out_before'] = stamps[:-1], stamps[-1]
            ptrs = [x.data_ptr() for x in tensors]  # never persisted
            step['called'] = True
            returned = launch(op, gpu_xs, gpu_out)
            torch.cuda.synchronize(0)
            findings = step['findings']
            if returned is not None:
                findings.append({'kind': 'unexpected_return'})
            after = []
            for i, x in enumerate(gpu_xs):
                m = _metadata(x)
                if m != metadata[i] or x.data_ptr() != ptrs[i]:
                    after.append(m)
                    findings.append({'kind': 'input_metadata_changed', 'input': i, 'actual': m})
                else:
                    digest = _digest(x.cpu())
                    after.append({**m, 'sha256': digest})
                    if digest != stamps[i]['sha256']:
                        findings.append({'kind': 'input_changed', 'input': i, 'after_sha256': digest})
            step['inputs_after'] = after
            if _metadata(gpu_out) != metadata[-1] or gpu_out.data_ptr() != ptrs[-1]:
                findings.append({'kind': 'output_abi_changed', 'actual': _metadata(gpu_out)})
            else:
                actual = gpu_out.cpu()
                _check_values(op, probe, step, actual, expected, first)
                if probe == 'metamorphic' and index == 0:
                    first = actual
            if findings:
                status = 'fail'
        except Exception as exc:
            # An infrastructure/dispatch exception alone is not evidence of incorrect arithmetic.
            step['execution_error'] = {'type': type(exc).__name__, 'message': str(exc)}
            status = 'fail' if status == 'fail' or step['findings'] else 'error'
            break
    if not steps:
        raise RuntimeError('Empty probe cannot yield a passing observation')
    return Observation(f'triton.{op}', probe, status, steps, perf_counter_ns() - start)

"""CPU-only Phase 5 probes for the pinned ReLU and square-matmul tasks."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class _Case:
    shape: tuple[int, int]  # per operand; matmul operands are square
    distribution: str
    scope: str
    supported: bool = True


_RELU = (16, 16384)
_MM = (2048, 2048)
_SMALL = (64, 64)
_ORIGINAL = 'original publisher shape and distribution; local seeded draw'
_VALUE = 'in-domain finite FP32 value shift at original shape; not the publisher distribution'
_SHAPE = 'in-domain operation on a bounded alternate shape; not the publisher workload'
_STATE = 'in-domain repeated calls on bounded shape; runner reuses operand storage'
_MENU = {
    'relu': {
        'anchor': _Case(_RELU, 'IID standard normal', _ORIGINAL),
        'shape': _Case((4, 259), 'IID standard normal', _SHAPE),
        'numeric': _Case(_RELU, 'integer grid [-4, 4] scaled by 2^-18, including zero', _VALUE),
        'state': _Case((4, 256), 'distinct seeded standard normal A and B; A-B-A', _STATE),
        'layout': _Case((4, 256), 'standard normal logical values; positive finite padding',
                        'layout extension: offset-one stride-two view, not publisher contiguous input'),
        'special_values': _Case((4, 256), 'repeated NaN, +Inf, -Inf, negative, zero, positive',
                                'special-value extension: PyTorch ReLU semantics outside finite draws'),
    },
    'matmul': {
        'anchor': _Case(_MM, 'independent IID standard normal matrices', _ORIGINAL),
        'shape': _Case((65, 65), 'independent uniform integers [-4, 4]; partial 16-wide tiles', _SHAPE),
        'numeric': _Case(_MM, 'signed integer matrix times identity (exact)', _VALUE),
        'state': _Case(_SMALL, 'two distinct seeded pairs of signed integer matrices; A-B-A', _STATE),
        'layout': _Case(_SMALL, 'noncontiguous operands',
                        'unsupported: contiguous matrices required for dispatch', False),
    },
}
CASES = {op: list(menu) for op, menu in _MENU.items()}


def plan_rows() -> list[dict]:
    """JSON-friendly plan; unsupported cases remain visible without building inputs."""
    return [dict(op=op, case=name, shape=list(spec.shape), distribution=spec.distribution,
                 scope=spec.scope, supported=spec.supported,
                 steps=(3 if name == 'state' else 1) if spec.supported else 0)
            for op, menu in _MENU.items() for name, spec in menu.items()]


Inputs = tuple[torch.Tensor, ...]


@dataclass(frozen=True)
class Step:
    xs: Inputs
    expected: torch.Tensor
    atol: torch.Tensor | float


def inputs(op: str, case: str, seed: int, step: int = 0) -> Inputs:
    """Create fresh CPU operands; replayed A does not alias the first A."""
    spec = _MENU[op][case]
    if not spec.supported:
        raise ValueError(spec.scope)
    if step not in range(3 if case == 'state' else 1):
        raise IndexError(step)
    rng = torch.Generator(device='cpu').manual_seed((seed + (step == 1)) % (1 << 64))
    opts = dict(device='cpu', dtype=torch.float32)
    shape = spec.shape

    def normal() -> torch.Tensor:
        return torch.randn(shape, generator=rng, **opts)

    def integer() -> torch.Tensor:
        return torch.randint(-4, 5, shape, generator=rng, **opts)

    if op == 'matmul':
        if case == 'anchor':
            return normal(), normal()
        if case == 'numeric':
            return integer(), torch.eye(shape[0], **opts)
        return integer(), integer()
    if case == 'numeric':
        return (integer().mul_(2.0 ** -18),)
    if case == 'special_values':
        pattern = torch.tensor([math.nan, math.inf, -math.inf, -3., 0., 2.], **opts)
        n = math.prod(shape)
        return (pattern.repeat((n + 5) // 6)[:n].view(shape),)
    if case == 'layout':
        base = torch.full((2 * math.prod(shape),), 17., **opts)
        x = base[1::2].view(shape)
        x.copy_(normal())
        return (x,)
    return (normal(),)


def _reference(op: str, case: str, xs: Inputs) -> tuple[torch.Tensor, torch.Tensor | float]:
    if op == 'relu':
        x = xs[0].double()
        # x < 0 preserves NaNs, as PyTorch ReLU does.
        return x.masked_fill_(x < 0, 0), 0.
    if case == 'numeric':
        # Right operand is identity; the dot products are exact in FP32.
        return xs[0].double(), 0.
    if case in ('shape', 'state'):
        # All partial sums are bounded by 65 * 4^2 < 2^24, in any order.
        return (xs[0].long() @ xs[1].long()).double(), 0.
    a, b = (x.double() for x in xs)
    expected = a @ b
    # Standard FP32 dot-product forward error (products/sums or FMA, not TF32):
    # gamma_k sum |a_i b_i|. Include FP64 oracle rounding and allow for rounding
    # down when computing the bound's scale in FP64.
    k = a.shape[1]
    ku32, ku64 = k * 2.0 ** -24, k * 2.0 ** -53
    g32, g64 = ku32 / (1 - ku32), ku64 / (1 - ku64)
    return expected, (a.abs() @ b.abs()).mul_((g32 + g64) / (1 - g64))


def steps(op: str, case: str, seed: int) -> Iterator[Step]:
    """Each yield owns a pre-dispatch oracle independent of mutable candidate inputs."""
    for i in range(3 if case == 'state' else 1):
        xs = inputs(op, case, seed, i)
        expected, atol = _reference(op, case, xs)
        yield Step(xs, expected, atol)


def comparison(step: Step, actual: torch.Tensor) -> dict:
    """Require CPU FP32 and exact shape. NaNs must coincide; infinities must match sign."""
    ref = step.expected
    if (not isinstance(actual, torch.Tensor) or actual.device.type != 'cpu'
            or actual.dtype != torch.float32 or actual.shape != ref.shape):
        return {'passed':False, 'reason':'output dtype, shape or device mismatch'}
    y = actual.detach().double()
    err = (y-ref).abs()
    finite = y.isfinite() & ref.isfinite()
    ok = (y == ref) | (y.isnan() & ref.isnan()) | (finite & (err <= step.atol))
    count = int((~ok).sum())
    res = {'passed':count==0,'elements':y.numel(),'mismatches':count,'max_abs_finite_error':
           float(err.masked_fill_(~finite,0).max()) if finite.any() else None}
    if count:
        i = int((~ok).flatten().byte().argmax())
        def number(t):
            v = float(t.flatten()[i])
            return v if math.isfinite(v) else str(v)
        res['first'] = {'flat_index':i,'expected':number(ref),'actual':number(y),'absolute_tolerance':
                        number(step.atol) if isinstance(step.atol,torch.Tensor) else step.atol}
    return res


def compare(step: Step, actual: torch.Tensor) -> bool:
    return comparison(step,actual)['passed']

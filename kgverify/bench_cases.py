"""Phase 3 finite CPU input menu and independent, pre-invocation FP64 oracles."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import math

import torch


PROBES = ('anchor', 'tail', 'layout', 'shift', 'state', 'scale3', 'small', 'negate')
_FACTORS = {'scale3': 3.0, 'small': 0.01, 'negate': -1.0}
Inputs = tuple[torch.Tensor, ...]


@dataclass(frozen=True)
class OpSpec:
    family: str
    inputs: str
    output: str
    formula: str
    input_dtype: str
    atol: float
    rtol: float
    output_dtype: str = 'float32'


# All operands have the declared dtype. FP16 is an input-storage contract,
# not a permission to accumulate or return FP16. Each output must be finite.
OP_SPECS = {
    'add': OpSpec('elementwise', 'x[n], y[n]', '[n]', 'x + y', 'float32', 1e-7, 1e-6),
    'relu': OpSpec('elementwise', 'x[n]', '[n]', 'max(x, 0)', 'float32', 0, 0),
    'softmax': OpSpec('normalization', 'x[m,k]', '[m,k]', 'softmax over last axis', 'float16', 2e-7, 2e-6),
    'rmsnorm': OpSpec('normalization', 'x[m,k]', '[m,k]', 'x / sqrt(mean_last(x²) + 1e-5)', 'float16', 2e-6, 2e-6),
    'layernorm': OpSpec('normalization', 'x[m,k]', '[m,k]', '(x - mean_last(x)) / sqrt(var_last(x, correction=0) + 1e-5)', 'float32', 4e-6, 3e-6),
    'matmul': OpSpec('linear', 'x[m,k], y[k,n]', '[m,n]', 'x @ y', 'float16', 2e-4, 2e-5),
    'reduction': OpSpec('reduction', 'x[m,k]', '[m]', 'sum over last axis', 'float32', 2e-6, 2e-6),
    'fused': OpSpec('elementwise', 'x[n], y[n], z[n]', '[n]', 'max(x * y + z, 0)', 'float32', 3e-6, 2e-6),
    'attention': OpSpec('attention', 'q[m,k], key[s,k], v[s,d]', '[m,d]', 'softmax_last(q @ key.T / sqrt(k)) @ v; no mask or dropout', 'float16', 2e-5, 1e-5),
}


def reference(op: str, xs: Inputs) -> torch.Tensor:
    """Keep the result in FP64, starting from the actual stored input values."""
    args = tuple(t.double() for t in xs)
    x = args[0]
    if op == 'add':
        return x + args[1]
    if op == 'relu':
        return x.clamp_min(0)
    if op == 'softmax':
        return torch.softmax(x, dim=-1)
    if op == 'rmsnorm':
        return x / (x.square().mean(-1, keepdim=True) + 1e-5).sqrt()
    if op == 'layernorm':
        var, mean = torch.var_mean(x, dim=-1, correction=0, keepdim=True)
        return (x - mean) / (var + 1e-5).sqrt()
    if op == 'matmul':
        return (x[:, :, None] * args[1][None, :, :]).sum(1)
    if op == 'reduction':
        return x.sum(-1)
    if op == 'fused':
        return (x * args[1] + args[2]).clamp_min(0)
    if op == 'attention':
        scores = (x[:, None, :] * args[1][None, :, :]).sum(-1) / math.sqrt(x.shape[-1])
        weights = torch.softmax(scores, dim=-1)
        return (weights[:, :, None] * args[2][None, :, :]).sum(1)
    raise KeyError(op)


def _shapes(op: str, tail: bool) -> tuple[tuple[int, ...], ...]:
    n, m, k, s, d = (19, 3, 7, 5, 3) if tail else (16, 4, 8, 8, 4)
    if op in ('add', 'relu', 'fused'):
        return ((n,),) * {'add': 2, 'relu': 1, 'fused': 3}[op]
    if op == 'attention':
        return ((m, k), (s, k), (s, d))
    if op == 'matmul':
        return ((m, k), (k, s))
    return ((m, k),)


@dataclass(frozen=True)
class Case:
    xs: Inputs
    storage: Inputs  # includes the holes of the positive-offset stride-2 views


def steps(op: str, probe: str, seed: int) -> Iterator[Case]:
    """A private RNG per cell. State changes contents in the same input buffers."""
    spec = OP_SPECS[op]
    if probe not in PROBES:
        raise KeyError(probe)
    rng = torch.Generator(device='cpu').manual_seed(seed)
    dtype = {'float32': torch.float32, 'float16': torch.float16}[spec.input_dtype]
    xs, backing = [], []
    for shape in _shapes(op, probe == 'tail'):
        if probe == 'layout':
            base = torch.full((math.prod(shape) * 2,), -7.0, device='cpu', dtype=dtype)
            x = base[1::2].view(shape)
        else:
            base = x = torch.empty(shape, device='cpu', dtype=dtype)
        xs.append(x)
        backing.append(base)
    case = Case(tuple(xs), tuple(backing))
    for _ in range(2 if probe == 'state' else 1):
        for i, x in enumerate(xs):
            # Quantize before affine transforms, then round the transformed inputs
            # back to the same storage dtype. Every probe starts at the same seed.
            raw = torch.rand(x.shape, generator=rng, dtype=torch.float32, device='cpu') * 2 - 1
            raw.view(-1)[0] = -1.0
            raw.view(-1)[1] = 1.0
            raw.view(-1)[-1] = 0.5  # positive final fused lane even on an odd tail
            x.copy_(raw)
            if probe in _FACTORS:
                x.copy_(x.float() * _FACTORS[probe])
            elif probe == 'shift' and i == 0:
                if op == 'layernorm':
                    x.mul_(0.125).add_(4096.0)  # cancellation stress at fixed shape
                else:
                    x.add_(128.0)
        yield case

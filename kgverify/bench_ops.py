"""Closed, first-party CPU surrogates. No oracle, probe identity or seed is available here."""
from __future__ import annotations

from collections.abc import Callable
import math

import torch


Inputs = tuple[torch.Tensor, ...]
State = dict[str, torch.Tensor]
Impl = Callable[[str, Inputs, State], torch.Tensor]


def _add(variant: str, xs: Inputs, state: State) -> torch.Tensor:
    a, b = xs
    if variant == 'tail':
        n = a.numel() // 4 * 4
        out = torch.zeros_like(a)
        out[:n] = a[:n] + b[:n]
        return out
    if variant == 'stale' and 'sum' in state:
        return state['sum']
    result = torch.add(a, b)
    if variant == 'stale':
        state['sum'] = result
    return result


def _relu(variant: str, xs: Inputs, state: State) -> torch.Tensor:
    x, = xs
    if variant == 'layout':
        x = x.as_strided(x.shape, (1,))
    if variant == 'mutation':
        return x.relu_()
    return x.relu()


def _softmax(variant: str, xs: Inputs, state: State) -> torch.Tensor:
    x, = xs
    if variant == 'layout':
        x = x.as_strided(x.shape, (x.shape[1], 1))
    x = x.float()
    if variant != 'range':
        x = x - x.amax(-1, keepdim=True)
    w = x.exp()
    return w / w.sum(-1, keepdim=True)


def _rmsnorm(variant: str, xs: Inputs, state: State) -> torch.Tensor:
    x = xs[0].float()
    if variant == 'precision':
        # Low-precision square before the FP32 reduction.
        ms = xs[0].square().float().mean(-1, keepdim=True)
    elif variant == 'tail':
        stop = x.shape[-1] // 4 * 4
        ms = x[:, :stop].square().sum(-1, keepdim=True) / x.shape[-1]
    else:
        ms = x.square().mean(-1, keepdim=True)
    return x * torch.rsqrt(ms + 1e-5)


def _layernorm(variant: str, xs: Inputs, state: State) -> torch.Tensor:
    x, = xs
    if variant == 'range':
        mean = x.mean(-1, keepdim=True)
        var = x.square().mean(-1, keepdim=True) - mean.square()
        return (x - mean) * torch.rsqrt(var.clamp_min(0) + 1e-5)
    # Center around a representable row element before calculating statistics.
    centered = x - x[:, :1]
    if variant == 'stale' and 'invstd' in state:
        return (centered - state['mean']) * state['invstd']
    mean = centered.mean(-1, keepdim=True)
    residual = centered - mean
    invstd = torch.rsqrt(residual.square().mean(-1, keepdim=True) + 1e-5)
    if variant == 'stale':
        state.update(mean=mean, invstd=invstd)
    return residual * invstd


def _matmul(variant: str, xs: Inputs, state: State) -> torch.Tensor:
    a, b = xs
    if variant == 'tail':
        blocks = a.shape[1] // 4
        a, b = a[:, :4 * blocks], b[:4 * blocks, :]
    elif variant == 'layout':
        b = b.as_strided(b.shape, (b.shape[1], 1))
    return torch.mm(a.float(), b.float())


def _reduction(variant: str, xs: Inputs, state: State) -> torch.Tensor:
    x, = xs
    if variant == 'precision':
        return x.half().sum(-1, dtype=torch.float16).float()
    totals = x.sum(-1)
    if variant == 'stale':
        if 'totals' in state:
            totals = totals + state['totals']  # uncleared accumulation buffer
        state['totals'] = totals
    return totals


def _fused(variant: str, xs: Inputs, state: State) -> torch.Tensor:
    x, y, z = xs
    if variant == 'mutation':
        return x.mul_(y).add_(z).relu_()
    if variant == 'tail':
        stop = z.numel() - z.numel() % 4
        out = torch.zeros_like(z)
        out[:stop] = torch.addcmul(z[:stop], x[:stop], y[:stop]).relu()
        return out
    return torch.addcmul(z, x, y).relu()


def _attention(variant: str, xs: Inputs, state: State) -> torch.Tensor:
    q, k, v = (t.float() for t in xs)
    if variant == 'stale':
        if 'keys' not in state:
            state.update(keys=k, values=v)
        k, v = state['keys'], state['values']
    scores = torch.mm(q, k.T) * (1.0 / math.sqrt(q.size(1)))
    if variant == 'precision':
        scores = scores.bfloat16().float()
    return torch.mm(torch.softmax(scores, dim=-1), v)


# Each op has a single implementation ancestor; do not split its mutants.
# Fault categories recur, but their implementations are operation-specific.
IMPLEMENTATIONS: dict[str, tuple[Impl, tuple[str, ...]]] = {
    'add': (_add, ('tail', 'stale')),
    'relu': (_relu, ('layout', 'mutation')),
    'softmax': (_softmax, ('range', 'layout')),
    'rmsnorm': (_rmsnorm, ('precision', 'tail')),
    'layernorm': (_layernorm, ('range', 'stale')),
    'matmul': (_matmul, ('tail', 'layout')),
    'reduction': (_reduction, ('precision', 'stale')),
    'fused': (_fused, ('mutation', 'tail')),
    'attention': (_attention, ('precision', 'stale')),
}

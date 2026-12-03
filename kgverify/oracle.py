"""Trusted Phase 1 domains, references and ordered, seeded CPU diagnostics."""

from collections.abc import Iterator

import torch


PROBES = ("baseline", "tail", "layout", "state", "metamorphic", "outside_domain")
_ARITY = {"add": 2, "relu": 1}
_LIMIT = 1024
_Inputs = tuple[torch.Tensor, ...]
_Step = tuple[_Inputs, torch.Tensor]


def domain_error(op: str, xs: _Inputs, out: torch.Tensor) -> str | None:
    """Check admission only. No constraint is imposed on initial output values."""
    if op not in _ARITY:
        return "unknown operation"
    if not isinstance(xs, tuple) or len(xs) != _ARITY[op]:
        return "wrong input tuple or arity"

    spans = []
    for i, t in enumerate((*xs, out)):
        if not isinstance(t, torch.Tensor) or t.device.type != "cpu":
            return "expected a CPU tensor"
        if t.dtype != torch.float32 or t.layout != torch.strided or t.is_nested:
            return "expected strided float32"
        if t.ndim != 1 or not 1 <= t.numel() <= 4096:
            return "expected a vector of length 1..4096"
        if t.shape != xs[0].shape:
            return "shape mismatch"
        if i < len(xs):
            if t.stride(0) <= 0:
                return "input stride must be positive"
            # Ordered comparisons reject NaN and infinities, too.
            if not bool(((t >= -_LIMIT) & (t <= _LIMIT)).all()):
                return "nonfinite or out-of-bounds input"
        elif not t.is_contiguous():
            return "output is not contiguous"

        # Compare complete backing storage spans, not view data pointers. This
        # also catches overlapping storage wrapped by separate Tensor objects.
        storage = t.untyped_storage()
        start = storage.data_ptr()
        end = start + storage.nbytes()
        if any(start < hi and lo < end for lo, hi in spans):
            return "backing storage is not disjoint"
        spans.append((start, end))
    return None


@torch.no_grad()
def reference(op: str, xs: _Inputs) -> torch.Tensor:
    """Evaluate admitted inputs before invocation, returning an independent FP32 result."""
    if op not in _ARITY or len(xs) != _ARITY[op]:
        raise ValueError("unknown operation or wrong arity")
    if any(x.device.type != "cpu" for x in xs):
        raise ValueError("reference is CPU only")
    x = xs[0].to(torch.float64)
    exact = x + xs[1].to(torch.float64) if op == "add" else x.clamp_min(0)
    return exact.to(torch.float32)


def _values(arity: int, n: int, rng: torch.Generator) -> _Inputs:
    values = tuple(
        torch.randint(-2048, 2049, (n,), device="cpu", generator=rng, dtype=torch.int32)
        .to(torch.float32).mul_(0.25)
        for _ in range(arity)
    )
    # Guarantee both ReLU branches, and a nonzero sum that changes under
    # negation in the A-B-A probe, independently of random draws.
    values[0][0], values[0][1] = -4.25, 2.5
    if arity == 2:
        values[1][0], values[1][1] = 1.0, -7.0
    return values


def _out(n: int, fill: float = float("nan")) -> torch.Tensor:
    return torch.full((n,), fill, dtype=torch.float32, device="cpu")


def make_steps(op: str, probe: str, seed: int) -> Iterator[_Step]:
    """Yield one atomic probe in order. Consume/capture each step before advancing.

    State steps deliberately overwrite the same backing buffers. Pristine
    templates stay private, so one call cannot contaminate later inputs.
    """
    if op not in _ARITY or probe not in PROBES:
        raise ValueError(f"unsupported operation/probe: {op}/{probe}")
    n = 35 if probe == "tail" else 32
    rng = torch.Generator(device="cpu").manual_seed(seed)
    a = _values(_ARITY[op], n, rng)
    if probe == "baseline":
        yield a, _out(n)
    elif probe == "tail":
        # Both finite prefills lie outside the possible add/ReLU result range.
        for fill in (-4096.0, 4096.0):
            yield tuple(x.clone() for x in a), _out(n, fill)
    elif probe == "layout":
        views = []
        for x in a:
            # Offset and gaps have known in-domain, distinguishable values;
            # even an erroneous contiguous read is fully in-bounds.
            base = _out(3 * n + 2, 1000.0)
            view = base[2::3]
            view.copy_(x)
            views.append(view)
        yield tuple(views), _out(n)
    elif probe == "state":
        buffers = tuple(torch.empty_like(x) for x in a)
        out = _out(n)
        for template in (a, tuple(-x for x in a), a):
            for buffer, x in zip(buffers, template):
                buffer.copy_(x)
            # Fresh view metadata, identical backing addresses and shapes.
            yield tuple(b.view_as(b) for b in buffers), out.fill_(float("nan")).view(n)
    elif probe == "metamorphic":
        yield tuple(x.clone() for x in a), _out(n)
        transformed = (a[1], a[0]) if op == "add" else (reference(op, a),)
        yield transformed, _out(n)
    else:  # Deliberate domain violation, never a candidate failure.
        yield tuple(x.to(torch.float64) for x in a), _out(n)

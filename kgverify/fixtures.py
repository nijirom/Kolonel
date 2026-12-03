"""First-party numeric fixtures. Defect labels describe, but do not detect, faults."""

from collections.abc import Callable
from dataclasses import dataclass
from types import MappingProxyType

import torch


Inputs = tuple[torch.Tensor, ...]
Kernel = Callable[[Inputs, torch.Tensor], None]


@dataclass(frozen=True)
class Fixture:
    op: str
    make: Callable[[], Kernel]
    defect: str | None


def _add(xs: Inputs, out: torch.Tensor) -> None:
    torch.add(xs[0], xs[1], out=out)


def _relu(xs: Inputs, out: torch.Tensor) -> None:
    torch.clamp_min(xs[0], 0, out=out)


def _incomplete_tail(xs: Inputs, out: torch.Tensor) -> None:
    stop = out.numel() // 32 * 32
    torch.add(xs[0][:stop], xs[1][:stop], out=out[:stop])


def _mutates_input(xs: Inputs, out: torch.Tensor) -> None:
    out.copy_(xs[0].relu_())


def _make_stale() -> Kernel:
    previous: torch.Tensor | None = None

    def add(xs: Inputs, out: torch.Tensor) -> None:
        nonlocal previous
        current = torch.add(xs[0], xs[1])
        out.copy_(previous if previous is not None and previous.shape == out.shape else current)
        previous = current

    return add


def _layout(xs: Inputs, out: torch.Tensor) -> None:
    x = xs[0]
    # Positive logical stride guarantees that this shorter physical span fits.
    packed = x.as_strided(x.shape, (1,), x.storage_offset())
    torch.clamp_min(packed, 0, out=out)


FIXTURES = MappingProxyType({
    "add.valid": Fixture("add", lambda: _add, None),
    "relu.valid": Fixture("relu", lambda: _relu, None),
    "add.incomplete_tail": Fixture("add", lambda: _incomplete_tail, "incomplete_tail"),
    "relu.mutates_input": Fixture("relu", lambda: _mutates_input, "mutates_input"),
    "add.stale": Fixture("add", _make_stale, "stale"),
    "relu.layout": Fixture("relu", lambda: _layout, "layout"),
})

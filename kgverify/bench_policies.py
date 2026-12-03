"""Frozen Phase 3 replay baselines. Costs are observed verifier host-wall nanoseconds."""
from __future__ import annotations

from fractions import Fraction
from hashlib import sha256
from typing import TypedDict

from .bench_corpus import PROBES


POLICIES = ('standard', 'fixed', 'random', 'cheapest_first', 'static',
            'exhaustive', 'verified_four', 'exhaustive_early_exit')

_REQUIRED = frozenset(PROBES)

# A screen must finish its declared battery. A truncated prefix is not a screen.
_SCREENS = {
    'standard': ('anchor',),
    'fixed': ('anchor', 'tail', 'layout', 'shift', 'state'),
    'verified_four': ('anchor', 'scale3', 'small', 'negate'),
}


class FrozenModel(TypedDict):
    cost_ns: dict[str, int]
    admission_ns: dict[str, int]
    cheapest_order: list[str]
    static_order: list[str]


class Decision(TypedDict):
    decision: str
    tests: list[str]
    cost_ns: int


def _wall_ns(cell: dict) -> int:
    ns = cell['wall_ns']
    if type(ns) is not int or ns <= 0:
        raise ValueError('wall_ns must be a positive integer')
    return ns


def _status(cell: dict) -> str:
    status = cell['status']
    if status not in ('pass', 'fail', 'error'):
        raise ValueError(f'unknown cell status: {status!r}')
    return status


def fit(calibration: list[dict]) -> FrozenModel:
    """Fit once per split; return only JSON-native, candidate-independent data.

    Rank by upper median duration; admit using the nearest-rank 75th percentile.
    The static order greedily covers *remaining* invalid calibration rows per
    unit of calibrated cost. An execution error is never a detection. Ties go
    to the cheaper test first, then the first probe in protocol order.
    """
    if not calibration:
        raise ValueError('at least one calibration row is required')
    costs = {}
    admission = {}
    n = len(calibration)
    for probe in PROBES:
        times = sorted(_wall_ns(row['cells'][probe]) for row in calibration)
        costs[probe] = times[n // 2]
        admission[probe] = times[(3 * n - 1) // 4]
    costs = dict(sorted(costs.items(), key=lambda item: item[1]))
    cheapest = ['anchor', *(p for p in costs if p != 'anchor')]

    hits = {p: {i for i, row in enumerate(calibration)
                if row['label'] == 'invalid' and _status(row['cells'][p]) == 'fail'}
            for p in PROBES}
    covered = set(hits['anchor'])
    remaining = list(PROBES[1:])
    static = ['anchor']
    while remaining:
        best = max(remaining, key=lambda p: (Fraction(len(hits[p] - covered), costs[p]), -costs[p]))
        static.append(best)
        covered.update(hits[best])
        remaining.remove(best)
    return {'cost_ns': costs, 'admission_ns': admission, 'cheapest_order': cheapest, 'static_order': static}


def _order(policy: str, model: FrozenModel, candidate_id: str, seed: int) -> tuple[str, ...] | list[str]:
    if policy in _SCREENS:
        return _SCREENS[policy]
    if policy in ('exhaustive', 'exhaustive_early_exit'):
        return PROBES
    if policy == 'cheapest_first':
        return model['cheapest_order']
    if policy == 'static':
        return model['static_order']
    if policy == 'random':
        # Hash ordering is stable across processes; budget is intentionally not part of the key.
        prefix = f'{seed}:{candidate_id}:'.encode('utf-8')
        return ('anchor', *sorted(PROBES[1:], key=lambda p: sha256(prefix + p.encode('ascii')).digest()))
    raise ValueError(f'unknown policy: {policy!r}')


def decide(policy: str, model: FrozenModel, cells: dict[str, dict], candidate_id: str,
           seed: int, budget_ns: int | None) -> Decision:
    """Replay a prefix, not an oracle over the held-out cost/outcome matrix.

    Stop before the first unaffordable action; never peek at its receipt or skip
    ahead. Charge admitted actions in full even if they overshoot. An observed
    failure is decisive; exhaustive still purchases every remaining affordable
    probe. An error prevents acceptance but independent probes may still witness
    a failure. No evidence fields or outcomes select a subsequent probe.
    """
    if budget_ns is not None and (type(budget_ns) is not int or budget_ns < 0):
        raise ValueError('budget_ns must be a nonnegative integer or None')
    order = _order(policy, model, candidate_id, seed)
    tests = []
    cost = 0
    failed = errored = False
    for probe in order:
        if budget_ns is not None and model['admission_ns'][probe] > budget_ns - cost:
            break
        cell = cells[probe]
        tests.append(probe)
        cost += _wall_ns(cell)
        status = _status(cell)
        if status == 'fail':
            failed = True
            if policy != 'exhaustive':
                break
        elif status == 'error':
            errored = True

    if failed:
        decision = 'fail'
    elif errored or len(tests) != len(order):
        decision = 'not_verified'
    elif policy in _SCREENS:
        decision = 'screen_pass'
    else:
        decision = 'passed_protocol' if _REQUIRED.issubset(tests) else 'not_verified'
    return {'decision': decision, 'tests': tests, 'cost_ns': cost}

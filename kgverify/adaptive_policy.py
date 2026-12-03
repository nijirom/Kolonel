"""Cost-aware scheduling over a finite probe menu. The only live input is read(selected_probe)."""
from __future__ import annotations

import math
from collections.abc import Callable

from .bench_cases import PROBES

POLICIES = ('manual', 'pooled_static', 'context_static', 'status_only', 'adaptive', 'exhaustive')


def _bin(cell: dict) -> str | None:
    if cell['status'] != 'pass':
        return None
    ev = cell.get('evidence', {})
    errors = [s.get('max_abs_error', s.get('max_abs_finite_error')) for s in ev.get('steps', ())]
    if not errors or any(not isinstance(e, (float, int)) or not math.isfinite(e) or e < 0 for e in errors):
        return None
    err = max(errors)
    if err == 0:
        return 'exact'
    atol = ev.get('atol')
    if not atol:
        return 'nonexact'
    # Absolute residual relative to the absolute tolerance only. This is not a verdict.
    return 'small' if err < .125 * atol else 'within_atol' if err <= atol else 'above_atol'


def _validate(cell: dict) -> None:
    if cell['status'] not in ('pass', 'fail', 'error') or type(cell['wall_ns']) is not int or cell['wall_ns'] <= 0:
        raise ValueError('invalid probe receipt')


def fit(rows: list[dict]) -> dict:
    """One row per calibration implementation. No labels, IDs or unexecuted live information."""
    if not rows:
        raise ValueError('empty calibration')
    n = len(rows)
    cost, admission = {}, {}
    examples = []
    for r in rows:
        facts = {}
        for p in PROBES:
            cell = r['cells'][p]
            _validate(cell)
            facts[p] = [cell['status'], _bin(cell)]
        examples.append({'op': r['op'], 'family': r['family'], 'facts': facts})
    for p in PROBES:
        times = sorted(r['cells'][p]['wall_ns'] for r in rows)
        cost[p], admission[p] = times[n // 2], times[(3*n - 1) // 4]
    model = {'cost_ns': cost, 'admission_ns': admission, 'examples': examples}
    # Phase 3 static coverage rule: additional witnessed implementations per nanosecond.
    survivors = list(examples)
    order = ['anchor']
    while len(order) < len(PROBES):
        survivors = [r for r in survivors if r['facts'][order[-1]][0] != 'fail']
        order.append(max((p for p in PROBES if p not in order),
                         key=lambda p: (sum(r['facts'][p][0] == 'fail' for r in survivors)/cost[p], -cost[p])))
    model['static_order'] = order
    model['context_orders'] = {k: _context_order(model, k, v) for k,v in
                               {(r['op'],r['family']) for r in rows}}
    model['family_orders'] = {family: _context_order(model, '', family) for family in {r['family'] for r in rows}}
    model['fallback_order'] = _context_order(model, '', '')
    return model


def _scores(model: dict, op: str, family: str, history: dict, residual: bool, choices: list[str]) -> dict:
    """Back off in stages: pooled -> context -> observed statuses -> passing residuals."""
    all_rows = model['examples']
    peers = [r for r in all_rows if r['op'] == op] or [r for r in all_rows if r['family'] == family] or all_rows
    matching = [r for r in peers if all(r['facts'][p][0] == s for p, (s, _) in history.items())]
    bins = {p: b for p, (_, b) in history.items() if b is not None} if residual else {}
    close = [r for r in matching if all(r['facts'][p][1] == b for p, b in bins.items())] if bins else matching
    cohorts = [all_rows]
    for group in (peers, matching, close):
        # A subset of equal size contains the identical observations. Do not double count it.
        if group and len(group) < len(cohorts[-1]):
            cohorts.append(group)
    scores = {}
    for p in choices:
        prob = .5
        for rows in cohorts:
            # Two pseudo-observations worth of shrinkage toward the broader estimate.
            prob = (sum(r['facts'][p][0] == 'fail' for r in rows) + 2 * prob) / (len(rows) + 2)
        scores[p] = (prob/model['cost_ns'][p], prob, len(cohorts[-1]))
    return scores


def _context_order(model: dict, op: str, family: str) -> list[str]:
    # Fixed at admission, using only the hypothetical all-pass path.
    history = {'anchor': ('pass', None)}
    while remaining := [p for p in PROBES if p not in history]:
        scores = _scores(model, op, family, history, False, remaining)
        history[max(remaining, key=lambda p: scores[p][0])] = ('pass', None)
    return list(history)


def decide(policy: str, model: dict, op: str, family: str,
           read: Callable[[str], dict], budget_ns: int | None) -> dict:
    if policy not in POLICIES or (budget_ns is not None and (type(budget_ns) is not int or budget_ns < 0)):
        raise ValueError('unknown policy or invalid budget')
    fixed = (model['static_order'] if policy == 'pooled_static' else
             model['context_orders'].get(op, model['family_orders'].get(family, model['fallback_order']))
             if policy == 'context_static' else PROBES if policy in ('manual', 'exhaustive') else None)
    history, trace, cost = {}, [], 0
    while len(history) < len(PROBES):
        before = None if budget_ns is None else budget_ns - cost
        choices = [p for p in (fixed or PROBES) if p not in history and
                   (before is None or model['admission_ns'][p] <= before)]
        if not choices or (not history and 'anchor' not in choices):
            break
        if fixed is not None or not history:
            p = choices[0] if history else 'anchor'
            score = prob = support = None
        else:
            scores = _scores(model, op, family, history, policy == 'adaptive', choices)
            p = max(choices, key=lambda t: scores[t][0])
            score, prob, support = scores[p]
        cell = read(p)
        _validate(cell)
        cost += cell['wall_ns']
        status, b = cell['status'], _bin(cell)
        history[p] = (status, b)
        trace.append({'probe': p, 'status': status, 'evidence_bin': b, 'p_fail': prob,
                      'support': support, 'score_per_ns': score, 'cost_estimate_ns': model['cost_ns'][p],
                      'admission_ns': model['admission_ns'][p], 'wall_ns': cell['wall_ns'],
                      'remaining_before_ns': before, 'remaining_after_ns': None if before is None else budget_ns-cost})
        if status == 'fail' and policy != 'exhaustive':
            break
    statuses = [s for s, _ in history.values()]
    decision = ('fail' if 'fail' in statuses else 'passed_protocol'
                if len(history) == len(PROBES) and all(s == 'pass' for s in statuses) else 'not_verified')
    return {'decision': decision, 'cost_ns': cost, 'tests': list(history), 'trace': trace}

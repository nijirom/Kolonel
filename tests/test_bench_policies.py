from __future__ import annotations

import json

import pytest

from kgverify.bench_corpus import PROBES
from kgverify.bench_policies import POLICIES, decide, fit


def cells(fails=(), errors=(), ns=10):
    return {p: {'status': 'fail' if p in fails else 'error' if p in errors else 'pass',
                'wall_ns': ns, 'evidence': {}} for p in PROBES}


def row(name, label, observations):
    return {'candidate_id': name, 'op': 'add', 'family': 'pointwise', 'lineage': name,
            'label': label, 'fault': 'test' if label == 'invalid' else None, 'cells': observations}


@pytest.fixture
def model():
    return fit([row('known-good', 'valid', cells())])


def test_frozen_order_uses_residual_detection_per_cost_not_raw_hit_counts():
    # Anchor covers a, tail covers b/c, and layout is then redundant. Shift hits
    # only d but must outrank layout thereafter. An error is not a witness.
    calibration = [row('a', 'invalid', cells(('anchor', 'layout'))),
                   row('b', 'invalid', cells(('tail', 'layout'))),
                   row('c', 'invalid', cells(('tail', 'layout'))),
                   row('d', 'invalid', cells(('shift',), errors=('state',))),
                   row('e', 'valid', cells(('state',)))]
    for r in calibration:
        r['cells']['layout']['wall_ns'] = 12
        r['cells']['state']['wall_ns'] = 1
        r['cells']['shift']['wall_ns'] = 8
    m = fit(calibration)
    assert m['static_order'][:4] == ['anchor', 'tail', 'shift', 'state']
    assert m['cheapest_order'][:3] == ['anchor', 'state', 'shift']
    assert list(m['cost_ns'].values()) == sorted(m['cost_ns'].values())
    assert json.loads(json.dumps(m)) == m == fit(calibration[::-1])


def test_conservative_admission_not_observed_time_or_ranking_estimate():
    m = fit([row(str(i), 'valid', cells(ns=i)) for i in (1, 2, 3, 4, 5)])
    assert m['cost_ns']['anchor'] == 3 and m['admission_ns']['anchor'] == 4
    # Even a trivially cheap evaluation anchor is invisible until admitted.
    assert decide('standard', m, {}, 'eval', 1, 3) == {'decision': 'not_verified', 'tests': [], 'cost_ns': 0}
    assert decide('standard', m, cells(ns=1), 'eval', 1, 4) == {
        'decision': 'screen_pass', 'tests': ['anchor'], 'cost_ns': 1}


@pytest.mark.parametrize('policy', POLICIES)
def test_no_unpurchased_cell_is_even_required(policy, model):
    receipt = {'anchor': {'status': 'pass', 'wall_ns': 17, 'evidence': {}}}
    expected = {'decision': 'screen_pass' if policy == 'standard' else 'not_verified',
                'tests': ['anchor'], 'cost_ns': 17}
    # Remaining estimated budget cannot admit another probe. Unseen outcomes
    # and costs can be absent or arbitrarily different without changing replay.
    assert decide(policy, model, receipt, 'eval', 7, 20) == expected
    assert decide(policy, model, {**cells(fails=PROBES, ns=1), **receipt}, 'eval', 7, 20) == expected
    assert decide(policy, model, {}, 'eval', 7, 0) == {'decision': 'not_verified', 'tests': [], 'cost_ns': 0}


@pytest.mark.parametrize('policy', POLICIES)
def test_all_pass_requires_all_declared_probes(policy, model):
    result = decide(policy, model, cells(), 'eval', 42, None)
    screens = {'standard': ['anchor'], 'fixed': ['anchor', 'tail', 'layout', 'shift', 'state'],
               'verified_four': ['anchor', 'scale3', 'small', 'negate']}
    tests = result['tests']
    assert tests[0] == 'anchor'
    assert result['cost_ns'] == len(tests) * 10
    if policy in screens:
        assert tests == screens[policy]
        assert result['decision'] == 'screen_pass'
    else:
        assert sorted(tests) == sorted(PROBES)
        assert result['decision'] == 'passed_protocol'
    assert decide(policy, model, cells(), 'eval', 42, len(tests) * 10 - 1)['decision'] == 'not_verified'


def test_random_prefixes_paired_across_budgets(model):
    m = json.loads(json.dumps(model))
    def order(name, seed, budget=None):
        return decide('random', m, cells(), name, seed, budget)['tests']
    full = order('eval', 123)
    assert all(order('eval', 123, k * 10) == full[:k] for k in range(len(PROBES) + 1))
    assert len({tuple(order('eval', s)) for s in range(8)}) > 1
    assert len({tuple(order(str(i), 123)) for i in range(8)}) > 1


def test_exhaustive_buys_full_or_budgeted_prefix_after_witness(model):
    obs = cells(fails=('anchor',), errors=('tail',))
    n = len(PROBES)
    assert decide('exhaustive', model, obs, 'eval', 1, None) == {
        'decision': 'fail', 'tests': list(PROBES), 'cost_ns': 10 * n}
    assert decide('exhaustive', model, obs, 'eval', 1, 25) == {
        'decision': 'fail', 'tests': list(PROBES[:2]), 'cost_ns': 20}
    assert decide('exhaustive_early_exit', model, {'anchor': obs['anchor']}, 'eval', 1, None) == {
        'decision': 'fail', 'tests': ['anchor'], 'cost_ns': 10}


@pytest.mark.parametrize('policy', POLICIES)
def test_error_alone_is_neither_acceptance_nor_failure(policy, model):
    assert decide(policy, model, cells(errors=('anchor',)), 'eval', 5, None)['decision'] == 'not_verified'


def test_later_witness_counts_despite_previous_error(model):
    obs = cells(fails=('tail',), errors=('anchor',))
    assert decide('exhaustive_early_exit', model, obs, 'eval', 2, None) == {
        'decision': 'fail', 'tests': ['anchor', 'tail'], 'cost_ns': 20}


def test_soft_budget_charges_last_check_overshoot(model):
    obs = cells()
    obs['tail']['wall_ns'] = 70
    assert decide('exhaustive', model, obs, 'eval', 9, 20) == {
        'decision': 'not_verified', 'tests': ['anchor', 'tail'], 'cost_ns': 80}
    obs['tail']['status'] = 'fail'
    assert decide('exhaustive_early_exit', model, obs, 'eval', 9, 20) == {
        'decision': 'fail', 'tests': ['anchor', 'tail'], 'cost_ns': 80}


@pytest.mark.parametrize('policy', POLICIES)
def test_live_lookup_invoked_only_for_paid_probes_in_order(policy, model):
    calls = []

    class LiveCells(dict):
        def __missing__(self, probe):
            calls.append(probe)
            return {'status': 'fail' if len(calls) == 2 else 'pass', 'wall_ns': 10, 'evidence': {}}

    result = decide(policy, model, LiveCells(), 'live', 9, 35)
    assert calls == result['tests'] and result['cost_ns'] == len(calls) * 10
    if policy == 'standard':
        assert len(calls) == 1 and result['decision'] == 'screen_pass'
    else:
        assert len(calls) == (3 if policy == 'exhaustive' else 2) and result['decision'] == 'fail'


def test_missing_required_probe_cannot_pass_even_with_a_damaged_order(model):
    model['static_order'][-1] = 'anchor'
    assert decide('static', model, cells(), 'eval', 1, None)['decision'] == 'not_verified'


def test_no_policy_or_fit_fallback(model):
    with pytest.raises(ValueError, match='calibration'):
        fit([])
    with pytest.raises(ValueError, match='unknown policy'):
        decide('adaptive', model, {}, '', 0, None)
    with pytest.raises(ValueError, match='budget_ns'):
        decide('standard', model, {}, '', 0, -1)

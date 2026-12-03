import copy

import pytest

from kgverify.adaptive_policy import POLICIES, decide, fit
from kgverify.bench_cases import PROBES


def receipt(status='pass', err=0., cost=10):
    return {'status':status,'wall_ns':cost,'evidence':{'atol':1.,'steps':[{'max_abs_error':err}]}}


@pytest.fixture
def calibration():
    # Controlled probability table, not a hardware experiment.
    rows = []
    for i in range(8):
        precise = i < 4
        cells = {p:receipt() for p in PROBES}
        cells['anchor'] = receipt(err=0. if precise else .5)
        cells['tail' if precise else 'state'] = receipt('fail')
        rows.append({'op':'reduction','family':'reduction','lineage':str(i),'cells':cells})
    return rows


def test_within_op_passing_evidence_changes_selected_probe(calibration):
    model = fit(calibration)
    original = copy.deepcopy(model)
    def select(index, mode):
        return decide(mode,model,'reduction','reduction',calibration[index]['cells'].__getitem__,20)
    assert select(0,'adaptive')['tests'] == ['anchor','tail']
    assert select(7,'adaptive')['tests'] == ['anchor','state']
    assert select(7,'adaptive')['decision'] == 'fail'
    assert select(7,'adaptive')['trace'][1]['p_fail'] > select(7,'status_only')['trace'][1]['p_fail']
    for p in ('status_only','context_static','pooled_static','manual'):
        assert select(0,p)['tests'] == select(7,p)['tests']
    assert model == original


@pytest.mark.parametrize('policy',POLICIES)
def test_gates_and_only_paid_receipts(policy,calibration):
    m = fit(calibration)
    def forbidden(_):
        pytest.fail('must not dispatch without anchor reservation')
    assert decide(policy,m,'other','new',forbidden,9)['decision']=='not_verified'
    calls = []
    def read(probe):
        assert probe not in calls
        calls.append(probe)
        return receipt('error' if probe=='anchor' else 'pass', cost=25)
    answer = decide(policy,m,'other','new',read,20)
    assert answer['tests'] == calls == ['anchor']
    assert answer['cost_ns'] == 25 and answer['decision'] == 'not_verified'
    calls.clear()
    answer = decide(policy,m,'other','new',read,None)
    assert len(calls)==len(PROBES) and answer['decision']=='not_verified'
    assert answer['trace'][0]['evidence_bin'] is None


def test_unaffordable_top_choice_and_charging(calibration):
    for row in calibration:
        row['cells']['tail']['wall_ns'] = 100
    result = decide('manual',fit(calibration),'reduction','reduction',lambda p:receipt(),20)
    assert result['tests'] == ['anchor','layout']
    assert result['decision'] == 'not_verified'


def test_never_accept_with_missing_gate(calibration):
    m = fit(calibration)
    for p in POLICIES:
        full = decide(p,m,'new','reduction',lambda _:receipt(),None)
        assert set(full['tests']) == set(PROBES) and full['decision'] == 'passed_protocol'
        if p!='exhaustive':
            refused = decide(p,m,'new','reduction',lambda _:receipt('fail'),None)
            assert refused['tests']==['anchor'] and refused['decision']=='fail'

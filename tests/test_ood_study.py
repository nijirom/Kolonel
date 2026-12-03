import json
from contextlib import contextmanager

import pytest
import torch

from kgverify.ood_cuda import admission, device_views
from kgverify.ood_report import summarize
from kgverify import ood_cases, ood_study


def test_unsupported_layout_never_dispatched():
    def forbidden(*args):
        pytest.fail('must not dispatch an unsupported case')
    r = ood_study.run_case('matmul','layout',11,forbidden)
    assert r['status']=='unsupported' and not r['steps']
    x = torch.eye(4)
    assert admission('matmul',(x,x.T)) is not None
    assert admission('matmul',(x,x)) is None


def test_only_confirmed_observations_can_be_called_witnesses(monkeypatch):
    a = {'status':'mismatch','steps':[{'mismatches':1}],'domain':'extension'}
    b = {'status':'pass','steps':[{'mismatches':0}],'domain':'extension'}
    calls = iter((dict(a),dict(b)))
    monkeypatch.setattr(ood_study,'trial',lambda *args:next(calls))
    changed = ood_study.run_case('relu','numeric',11,None)
    assert changed['status']=='inconclusive' and not changed['confirmation']['matched']


def test_fixed_order_counts_only_measured_prefix_and_no_credit_for_missing_gate():
    meta = {'protocol':'test','seeds':[11],'cases':{'relu':['anchor','shape','layout','special_values']}}
    attempts = [{'key':['relu',c,11],'state':'completed','charged_ns':10,
                 'receipt':{'status':s,'domain':'extension'}} for c,s in
                [('anchor','pass'),('layout','reproduced_mismatch'),('special_values','pass')]]
    r = summarize({'manifest':meta,'attempts':attempts})
    a, f, e = r['policy_replay']
    assert not r['complete']
    assert a['decision']=='screen_pass' and a['case_wall_ns']==10
    assert f['decision']=='reproduced_mismatch' and f['not_run']==1 and f['observed_cases']==2
    assert e['case_wall_ns']==30 and e['first_witness']=='layout'


@pytest.mark.skipif(not torch.cuda.is_available(),reason='requires CUDA GPU')
def test_copy_preserves_holes_and_state_buffers():
    xs = ood_cases.inputs('relu','layout',77)
    bases, views = device_views(xs,None)
    assert torch.equal(views[0].cpu(),xs[0])
    assert views[0].stride()==xs[0].stride() and views[0].storage_offset()==1
    assert bases[0][::2].eq(17).all()
    _, again = device_views(ood_cases.inputs('relu','layout',88),bases)
    assert views[0].data_ptr()==again[0].data_ptr()


def test_resume_preserves_unknown_charge_and_never_redispatches_completed_cells(tmp_path,monkeypatch):
    monkeypatch.setattr(ood_study,'_environment',lambda:{'gpu':'controller-test'})
    calls = []
    @contextmanager
    def build(op):
        calls.append(op)
        yield {'build':op}, None
    def evaluate(op,case,seed,kernel):
        calls.append((op,case,seed))
        return {'status': 'unsupported' if (op,case)==('matmul','layout') else 'pass'}
    monkeypatch.setattr(ood_study,'compiled',build)
    monkeypatch.setattr(ood_study,'run_case',evaluate)
    assert ood_study.collect(tmp_path,90)['complete']
    ledger_path = tmp_path/'ledger.json'
    l = json.loads(ledger_path.read_text())
    l['attempts'][-1].update(state='running',observed_ns=None,charged_ns=90*10**9)
    del l['attempts'][-1]['receipt']
    ledger_path.write_text(json.dumps(l))
    calls.clear()
    assert not ood_study.collect(tmp_path,90)['complete'] and not calls
    assert ood_study.collect(tmp_path,180)['complete']
    assert calls==['matmul',('matmul','layout',9049)]
    calls.clear()
    before = ledger_path.read_bytes()
    assert ood_study.collect(tmp_path,180)['complete']
    assert before==ledger_path.read_bytes() and not calls
    monkeypatch.setattr(ood_study,'_environment',lambda:{'gpu':'different'})
    with pytest.raises(ValueError,match='environment changed'):
        ood_study.collect(tmp_path,180)

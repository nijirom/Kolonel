import pytest
import torch

from kgverify import adaptive_panel as panel
from kgverify.bench_cases import PROBES
from kgverify.bench_corpus import CANDIDATES as TRAINING


def test_fresh_lineages():
    assert {c.lineage for c in panel.CANDIDATES.values()}.isdisjoint(c.lineage for c in TRAINING.values())


@pytest.mark.parametrize('name',[k for k,c in panel.CANDIDATES.items() if c.label=='valid'])
def test_independent_controls_meet_same_contract(name):
    for p in PROBES:
        rec = panel.observe(name,p,17)
        assert rec['status']=='pass', rec


@pytest.mark.parametrize(('g','fault','probe'),[
    ('tree','tail','tail'), ('tree','stale','state'), ('compensated','layout','layout'),
    ('compensated','precision','anchor'), ('outer','tail','tail'), ('outer','stale','state'),
    ('logsoftmax','range','shift'), ('logsoftmax','precision','anchor'),
    ('l2','epsilon','small'), ('l2','stale','state')
])
def test_controlled_witness(g,fault,probe):
    rec = panel.observe(f'p4.{g}.{fault}',probe,17)
    assert rec['status']=='fail', rec
    step = rec['evidence']['steps'][-1]
    assert step['mismatches']>0 and step['changed_inputs']==[]


def test_odd_tree_sum_and_zero_rmsnorm():
    x = torch.tensor([[2.,-3.,5.]])
    assert panel._tree((x,),None,{}).item()==4.
    assert panel._tree((x,),'tail',{}).item()==-1.
    z = torch.zeros((1,2),dtype=torch.float16)
    assert panel._l2((z,),None,{}).tolist()==[[0.,0.]]
    assert panel._l2((z,),'epsilon',{}).isnan().all()

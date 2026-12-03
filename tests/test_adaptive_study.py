import json
import sqlite3
from dataclasses import dataclass

import pytest

from kgverify.adaptive_study import _collect, _freeze
from kgverify.bench_cases import PROBES


@dataclass(frozen=True)
class Meta:
    lineage: str = 'training'
    op: str = 'reduction'
    family: str = 'reduction'
    label: str = 'valid'
    fault: str | None = None


def test_resume_skips_committed_cells_and_split_enforced(tmp_path):
    with sqlite3.connect(':memory:') as db:
        db.execute('create table cell(cohort text,candidate text,probe text,receipt text)')
        calls = []
        def fake(k,p,s):
            calls.append(p)
            return {'status':'pass','wall_ns':20,'evidence':{}}
        train = _collect(db,'cal',{'private-fixture':Meta()},1,fake)
        again = _collect(db,'cal',{'private-fixture':Meta()},1,fake)
        assert train == again and len(calls)==len(PROBES)
    with pytest.raises(ValueError,match='leakage'):
        _freeze(tmp_path,train,[{'lineage':'training'}],{})
    frozen = _freeze(tmp_path,train,[{'lineage':'new'}],{'tag':'first'})
    assert frozen['limits_ns']['half']==80 and frozen['selected_fixed']=='manual'
    with pytest.raises(ValueError,match='changed'):
        _freeze(tmp_path,train,[{'lineage':'new'}],{'tag':'second'})
    assert json.loads((tmp_path/'frozen.json').read_text())==frozen

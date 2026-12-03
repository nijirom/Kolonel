from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

import pytest
import torch

from kgverify import engine
from kgverify.campaign import collect, replay
from kgverify.engine import PROTOCOL, observe, verdict
from kgverify.fixtures import FIXTURES, Fixture
from kgverify.oracle import PROBES


@pytest.mark.parametrize('seed', [0, 1307, 2**63 - 1])
def test_same_numerical_screen_different_followup_witnesses(seed: int) -> None:
    # Same operation and initial observation, different latent faults.
    for name in ('add.stale', 'add.incomplete_tail'):
        assert observe(name, 'baseline', seed).status == 'pass'
    tail = observe('add.incomplete_tail', 'tail', seed)
    assert tail.status == 'fail'
    assert all(s['mismatch_count'] > 0 for s in tail.steps)
    assert observe('add.stale', 'tail', seed).status == 'pass'
    state = observe('add.stale', 'state', seed)
    assert state.status == 'fail'
    a, b, again = state.steps
    assert a['inputs'] == again['inputs'] != b['inputs']
    assert a['output_sha256'] == b['output_sha256'] and b['mismatch_count'] > 0


def test_mutation_and_layout_are_independent_findings() -> None:
    mutation = observe('relu.mutates_input', 'baseline', 91).steps[0]
    assert mutation['mismatch_count'] == 0
    assert {w['kind'] for w in mutation['findings']} == {'input_changed'}
    assert observe('relu.layout', 'baseline', 91).status == 'pass'
    layout = observe('relu.layout', 'layout', 91).steps[0]
    assert layout['inputs'][0]['stride'][0] > 1 and layout['inputs'][0]['offset'] > 0
    assert layout['mismatch_count'] > 0


def test_outside_domain_never_constructs_or_runs_candidate(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable():
        pytest.fail('a rejected case reached dispatch')
    monkeypatch.setattr(engine, 'FIXTURES', {'control': Fixture('relu', unavailable, None)})
    obs = observe('control', 'outside_domain', 7)
    assert obs.status == 'out_of_domain' and not obs.steps[0]['called']
    assert verdict({'outside_domain': obs.status}) == 'not_verified'


def test_exception_is_not_numerical_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(xs: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        raise RuntimeError('CPU execution unavailable')
    monkeypatch.setattr(engine, 'FIXTURES', {'broken': Fixture('add', lambda: broken, None)})
    obs = observe('broken', 'baseline', 1)
    assert obs.status == 'error' and obs.steps[0]['execution_error']['type'] == 'RuntimeError'
    assert verdict({'baseline': obs.status}) == 'not_verified'


def test_complete_campaign_resume_and_replay(tmp_path: Path) -> None:
    db = tmp_path / 'small.sqlite3'
    n, results = collect(db, 123)
    assert n == len(FIXTURES) * len(PROBES)
    assert results == {key: ('failed_contract' if fx.defect else 'passed_protocol:' + PROTOCOL)
                       for key, fx in FIXTURES.items()}
    with db.with_name(db.name + '.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    assert all(int(r['cpu_wall_ns']) > 0 for r in rows)
    assert {(r['fixture'], r['probe']) for r in rows} == {(f, p) for f in FIXTURES for p in PROBES}
    assert all(r['calls'] == '0' and r['status'] == 'out_of_domain' for r in rows if r['probe'] == 'outside_domain')
    assert collect(db, 123) == (0, results)
    with pytest.raises(ValueError, match='identity changed'):
        collect(db, 124)
    assert replay(db, 'add.stale', 'state')['matched']
    # Alter evidence in a disposable copy of the ledger, not code or a fixture.
    with sqlite3.connect(db) as sql:
        steps = json.loads(sql.execute("SELECT steps FROM observation WHERE fixture='add.stale' AND probe='state'").fetchone()[0])
        steps[1]['mismatch_count'] = 0
        sql.execute("UPDATE observation SET steps=? WHERE fixture='add.stale' AND probe='state'", (json.dumps(steps),))
    assert not replay(db, 'add.stale', 'state')['matched']

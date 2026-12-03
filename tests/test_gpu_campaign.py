from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from kgverify.gpu_campaign import PROTOCOL, _gates, collect
from kgverify.oracle import PROBES


def test_measurement_requires_all_correctness_gates() -> None:
    records = {('add', p): {'receipt': {'status': 'pass'}} for p in PROBES if p != 'outside_domain'}
    assert _gates('add', records) == 'not_verified'
    records['add', 'outside_domain'] = {'receipt': {'status': 'out_of_domain'}}
    assert _gates('add', records) == 'passed_protocol:' + PROTOCOL
    records['add', 'state'] = {'state': 'error'}
    assert _gates('add', records) == 'not_verified'
    records['add', 'layout'] = {'receipt': {'status': 'fail'}}
    assert _gates('add', records) == 'failed_contract'


def test_lost_gpu_attempt_does_not_become_free_or_successful(tmp_path: Path) -> None:
    # Crash-recovery test, not an experiment. No backend methods exist to dispatch work.
    backend = SimpleNamespace(environment={'test': 'ledger only'})
    path = tmp_path / 'state.json'
    collect(path, backend, 1, 1e-12)  # rounds down to zero nanoseconds
    ledger = json.loads(path.read_text())
    ledger['attempts'] = [{'op': 'add', 'action': 'baseline', 'state': 'running', 'charged_ns': 1000,
                           'action_wall_ns': None, 'charge_basis': 'reservation'}]
    path.write_text(json.dumps(ledger))
    summary = collect(path, backend, 1, 1e-6)
    assert summary['new_actions'] == 0 and summary['charged_ns'] == 1000
    a, = json.loads(path.read_text())['attempts']
    assert (a['state'], a['action_wall_ns'], a['charge_basis']) == ('interrupted', None, 'estimated_lost_reservation')
    assert summary['operations']['add'] == {'correctness': 'not_verified', 'measurement': 'withheld'}
    with pytest.raises(ValueError, match='identity changed'):
        collect(path, backend, 2, 1e-6)

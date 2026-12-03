import hashlib
import json
import multiprocessing
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from kgverify.service_store import Store


def _job(store, owner='alice', request='r1', blob=b'wasm'):
    digest = store.authorize(owner, 'relu', blob)
    return store.submit(owner, 'relu', digest, request)


def test_offline_backend_allows_retry_but_not_new_work(tmp_path):
    s = Store(tmp_path / 'ledger')
    job = _job(s)
    digest = hashlib.sha256(b'wasm').hexdigest()
    assert s.submit('alice', 'relu', digest, 'r1', available=False) == job
    with pytest.raises(ValueError, match='^backend unavailable$'):
        s.submit('alice', 'relu', digest, 'new', available=False)
    other = s.authorize('alice', 'relu', b'other')
    with pytest.raises(ValueError, match='request ID unavailable'):
        s.submit('alice', 'relu', other, 'r1', available=False)
    assert s.dashboard()['retention']['jobs'] == 1
    assert s.submit('alice', 'relu', digest, 'new')['job_id'] != job['job_id']


def test_scoped_artifacts_requests_and_reports(tmp_path):
    s = Store(tmp_path / 'ledger')
    job = _job(s)
    digest = hashlib.sha256(b'wasm').hexdigest()
    for owner, contract, artifact in [('bob', 'relu', digest), ('alice', 'add', digest), ('alice', 'relu', '0' * 64)]:
        with pytest.raises(LookupError, match='^artifact not found$'):
            s.submit(owner, contract, artifact, 'r1')
    for contract, blob in [('relu', b'other'), ('add', b'wasm')]:
        other = s.authorize('alice', contract, blob)
        with pytest.raises(ValueError, match='request ID unavailable'):
            s.submit('alice', contract, other, 'r1')
    job_id = job['job_id']
    for caller, identifier in [('alice', 'missing'), ('bob', job_id)]:
        with pytest.raises(LookupError, match='^job not found$'):
            s.status(caller, identifier)
        with pytest.raises(LookupError, match='^job not found$'):
            s.report(caller, identifier, 'correctness')
    with pytest.raises(ValueError, match='not ready'):
        s.report('alice', job_id, 'correctness')
    with pytest.raises(ValueError, match='report kind'):
        s.report('alice', job_id, 'trace')
    with s.worker_lock():
        work = s.claim()
        assert work == {'job_id': job_id, 'contract': 'relu', 'digest': digest, 'blob': b'wasm', 'seed': work['seed']}
        assert isinstance(work['seed'], int)
        assert s.submit('alice', 'relu', digest, 'r1') == {'job_id': job_id, 'state': 'running'}
        s.finish(job_id, 'completed', {'decision': 'verified'}, {'available': False}, {'probe': 'secret'})
        assert s.claim() is None

    s = Store(tmp_path / 'ledger')
    assert _job(s) == s.status('alice', job_id) == {'job_id': job_id, 'state': 'completed'}
    assert s.report('alice', job_id, 'correctness') == {'decision': 'verified'}
    bob = _job(s, owner='bob')
    assert bob['job_id'] != job_id and bob == _job(s, owner='bob')
    assert bob['state'] == 'queued' and _job(s) == {'job_id': job_id, 'state': 'completed'}
    assert s.dashboard()['counts_by_decision'] == {'verified': 1}
    assert s.report('alice', job_id, 'performance') == {'available': False}
    with pytest.raises(LookupError, match='^job not found$'):
        s.report('bob', job_id, 'performance')
    replay = s.replay(job_id)
    assert replay['owner'] == 'alice' and replay['request_id'] == 'r1' and replay['contract'] == 'relu'
    assert replay['digest'] == digest and replay['seed'] == work['seed'] and 'blob' not in replay
    assert replay['trace'] == {'probe': 'secret'}
    assert [entry['state'] for entry in replay['events']] == ['queued', 'running', 'completed']


def test_retry_race_and_last_slot(tmp_path):
    s = Store(tmp_path / 'ledger', per_owner_limit=2, global_limit=2)
    artifact = s.authorize('alice', 'relu', b'input')

    def race(ids):
        start = threading.Barrier(len(ids))

        def submit(req):
            start.wait(timeout=10)
            try:
                return s.submit('alice', 'relu', artifact, req)['job_id']
            except ValueError as exc:
                assert 'lifetime jobs quota exhausted' in str(exc)
                return None

        with ThreadPoolExecutor(len(ids)) as pool:
            return list(pool.map(submit, ids))

    repeats = race(['same'] * 4)
    assert len(set(repeats)) == 1 and repeats[0] is not None
    ids = race(['a', 'b', 'c', 'd'])
    assert ids.count(None) == 3
    assert len(s.replay(repeats[0])['events']) == 1
    with s.worker_lock():
        for expected in [repeats[0], next(i for i in ids if i)]:
            assert s.claim()['job_id'] == expected
            s.finish(expected, 'error', {'error_code': 'invalid_output'}, {}, {})
        assert s.claim() is None
    assert s.submit('alice', 'relu', artifact, 'same')['state'] == 'error'
    with pytest.raises(ValueError, match='owner lifetime jobs'):
        s.submit('alice', 'relu', artifact, 'one-more')
    other = s.authorize('bob', 'relu', b'input')
    with pytest.raises(ValueError, match='global lifetime jobs'):
        s.submit('bob', 'relu', other, 'other')
    summary = s.dashboard()
    assert summary['counts_by_state']['error'] == 2 and sum(summary['counts_by_state'].values()) == 2
    assert summary['counts_by_error'] == {'invalid_output': 2}
    assert summary['duration_seconds']['count'] == 2 and summary['duration_seconds']['total'] >= 0
    assert summary['retention'] == dict(auto_delete=False, per_owner_limit=2, global_limit=2, jobs=2, artifacts=2)


def test_authorizations_cannot_bypass_lifetime_storage_limits(tmp_path):
    s = Store(tmp_path / 'ledger', per_owner_limit=1, global_limit=2)
    digest = s.authorize('alice', 'add', b'k')
    assert s.authorize('alice', 'add', b'k') == digest
    with pytest.raises(ValueError, match='owner lifetime artifacts'):
        s.authorize('alice', 'relu', b'k')
    s.authorize('bob', 'add', b'k')
    with pytest.raises(ValueError, match='global lifetime artifacts'):
        s.authorize('eve', 'add', b'k')
    assert s.submit('alice', 'add', digest, 'new')['state'] == 'queued'


@pytest.mark.parametrize('bad', ['', 'a' * 81, 'café', 'a/b', 'x\n', '\x00', None])
def test_ids(tmp_path, bad):
    s = Store(tmp_path / 'ledger')
    with pytest.raises(ValueError, match='owner'):
        s.authorize(bad, 'relu', b'k')
    with pytest.raises(ValueError, match='contract'):
        s.authorize('a', bad, b'k')
    with pytest.raises(ValueError, match='request ID'):
        s.submit('a', 'relu', '0' * 64, bad)


def test_binary_digest_and_evidence_limits(tmp_path):
    s = Store(tmp_path / 'ledger')
    for invalid in [b'\0' * 65537, 'x', bytearray(b'x')]:
        with pytest.raises(ValueError, match='artifact'):
            s.authorize('alice', 'relu', invalid)
    for digest in ['A' * 64, '0' * 65, 'g' * 64, None]:
        with pytest.raises(ValueError, match='digest'):
            s.submit('alice', 'relu', digest, 'a')
    owner = 'x' * 80
    job = _job(s, owner, blob=b'\0' * 65536)['job_id']
    with s.worker_lock():
        with pytest.raises(ValueError, match='not running'):
            s.finish(job, 'completed', {}, {}, {})
        s.claim()
        for args in [({'x': 'y' * 65536}, {}, {}), ({}, {'x': 'y' * 65536}, {}),
                     ({}, {}, {'x': 'y' * (1024 * 1024)}), ({}, {}, {'x': float('nan')})]:
            with pytest.raises(ValueError):
                s.finish(job, 'completed', *args)
        with pytest.raises(RuntimeError, match='running job'):
            s.claim()
        assert s.replay(job)['correctness'] is None
        s.finish(job, 'completed', {}, {}, {})
        with pytest.raises(ValueError, match='not running'):
            s.finish(job, 'error', {}, {}, {})


def test_event_failure_rolls_back_transitions(tmp_path):
    path = tmp_path / 'ledger'
    s = Store(path)
    digest = s.authorize('alice', 'relu', b'artifact')
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        reject = """CREATE TRIGGER reject_event BEFORE INSERT ON events
                    BEGIN SELECT RAISE(ABORT,'event write failed'); END"""
        db.execute(reject)
        with pytest.raises(sqlite3.IntegrityError, match='event write failed'):
            s.submit('alice', 'relu', digest, 'r')
        assert s.dashboard()['retention']['jobs'] == 0
        db.execute('DROP TRIGGER reject_event')
        job = s.submit('alice', 'relu', digest, 'r')['job_id']
        with s.worker_lock():
            db.execute(reject)
            with pytest.raises(sqlite3.IntegrityError):
                s.claim()
            assert s.replay(job)['started_ns'] is None
            db.execute('DROP TRIGGER reject_event')
            s.claim()
            db.execute(reject)
            with pytest.raises(sqlite3.IntegrityError):
                s.finish(job, 'completed', {'verdict': 'pass'}, {}, {'probe': 'private'})
            row = s.replay(job)
            assert row['state'] == 'running' and row['ended_ns'] is None and row['trace'] is None
            assert [e['state'] for e in row['events']] == ['queued', 'running']


def _worker_until_killed(path, claimed, release):
    store = Store(path)
    with store.worker_lock():
        job = store.claim()['job_id']
        store.checkpoint(job, {'probes': [1]})
        store.checkpoint(job, {'probes': [1, 2]})
        claimed.set()
        release.wait(30)


def test_process_death_releases_lock_not_evidence(tmp_path):
    path = tmp_path / 'ledger'
    s = Store(path)
    first = _job(s)['job_id']
    ctx = multiprocessing.get_context('spawn')
    claimed, release = ctx.Event(), ctx.Event()
    worker = ctx.Process(target=_worker_until_killed, args=(path, claimed, release))
    worker.start()
    try:
        assert claimed.wait(15)
        with pytest.raises(BlockingIOError), s.worker_lock():
            pytest.fail('competing worker admitted')
        for kind in ('correctness', 'performance'):
            with pytest.raises(ValueError, match='not ready'):
                s.report('alice', first, kind)
        assert s.status('alice', first) == {'state': 'running', 'job_id': first}
        assert s.replay(first)['trace'] == {'probes': [1, 2]}
        for mutate in [s.recover, s.claim, lambda: s.checkpoint(first, {}), lambda: s.finish(first, 'completed', {}, {}, {})]:
            with pytest.raises(RuntimeError, match='worker lock required'):
                mutate()
        second = _job(s, request='next')['job_id']
    finally:
        worker.terminate()
        worker.join(timeout=10)
        assert not worker.is_alive()
        worker.close()
    with s.worker_lock():
        assert s.recover() == 1 and s.recover() == 0
        assert s.status('alice', first)['state'] == 'interrupted'
        assert s.report('alice', first, 'correctness') == {'decision': 'not_verified', 'error_code': 'worker_interrupted'}
        assert s.report('alice', first, 'performance') == {'available': False, 'reason': 'worker_interrupted'}
        assert s.replay(first)['trace'] == {'probes': [1, 2]} and s.replay(first)['unknown_cost'] is True
        with pytest.raises(ValueError, match='not running'):
            s.checkpoint(first, {})
        assert s.claim()['job_id'] == second
    dashboard = s.dashboard()
    assert dashboard['duration_seconds']['count'] == 0
    assert dashboard['unknown_cost_attempts'] == 1
    assert dashboard['counts_by_error'] == {'worker_interrupted': 1}
    assert dashboard['counts_by_decision'] == {'not_verified': 1}
    assert first not in json.dumps(dashboard)


@pytest.mark.parametrize('terminal', ['completed', 'error', 'interrupted'])
def test_operator_replay_is_a_new_charged_attempt(tmp_path, terminal):
    s = Store(tmp_path / 'ledger', per_owner_limit=2, global_limit=2)
    original = _job(s)['job_id']
    with pytest.raises(LookupError, match='job not found'):
        s.resubmit_replay('missing')
    with pytest.raises(ValueError, match='terminal'):
        s.resubmit_replay(original)
    with s.worker_lock():
        work = s.claim()
        with pytest.raises(ValueError, match='terminal'):
            s.resubmit_replay(original)
        s.checkpoint(original, {'probe': 'first'})
        with pytest.raises(ValueError, match='retention limit'):
            s.checkpoint(original, {'bad': 'x' * 1048576})
        assert s.replay(original)['trace'] == {'probe': 'first'}
        s.finish(original, terminal, {'verdict': 'unknown'}, {}, {'probe': 'last'})
    before = s.replay(original)
    assert before['source_job_id'] is None
    attempt = s.resubmit_replay(original)
    child = attempt['job_id']
    assert child != original and attempt['state'] == 'queued'
    assert s.replay(original) == before
    after = s.replay(child)
    assert after['source_job_id'] == original and after['owner'] == 'alice' and after['request_id'] != before['request_id']
    with pytest.raises(ValueError, match='request ID unavailable'):
        s.submit('alice', 'relu', after['digest'], after['request_id'])
    assert after['trace'] is None and after['correctness'] is None and after['performance'] is None
    with pytest.raises(LookupError, match='job not found'):
        s.status('bob', child)
    with pytest.raises(ValueError, match='quota exhausted'):
        s.resubmit_replay(original)
    with s.worker_lock():
        assert s.claim() == {**work, 'job_id': child}
        s.finish(child, 'error', {}, {}, {})
    assert s.replay(original) == before

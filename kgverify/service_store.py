"""Local SQLite service ledger. Keep the database and its directory operator-private.

Jobs and artifact authorizations each have a separate lifetime row budget, with
the same configurable limits. No records expire. A full ledger still serves
retries, reads and all worker transitions. To reclaim space, stop all clients
and workers, archive the ledger and start a fresh one (a new idempotency domain).
Never replace or unlink the adjacent worker lock database while the service runs.
"""

import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import threading
import time
from contextlib import closing, contextmanager


_TOKEN = re.compile(r'[A-Za-z0-9_.:-]{1,80}')
_DIGEST = re.compile(r'[0-9a-f]{64}')
_STATES = ('queued', 'running', 'completed', 'error', 'interrupted')
_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS artifacts (
        owner TEXT NOT NULL, contract TEXT NOT NULL, digest TEXT NOT NULL, blob BLOB NOT NULL,
        PRIMARY KEY(owner,contract,digest)) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS jobs (
        job_id TEXT PRIMARY KEY NOT NULL, request_id TEXT NOT NULL,
        owner TEXT NOT NULL, contract TEXT NOT NULL, digest TEXT NOT NULL, seed INTEGER NOT NULL,
        state TEXT NOT NULL CHECK(state IN ('queued','running','completed','error','interrupted')),
        queued_ns INTEGER NOT NULL, started_ns INTEGER, ended_ns INTEGER,
        correctness TEXT, performance TEXT, trace TEXT, error_code TEXT, decision TEXT,
        UNIQUE(owner,request_id),
        FOREIGN KEY(owner,contract,digest) REFERENCES artifacts(owner,contract,digest))""",
    "CREATE INDEX IF NOT EXISTS jobs_fifo ON jobs(state,queued_ns)",
    "CREATE UNIQUE INDEX IF NOT EXISTS jobs_one_running ON jobs(state) WHERE state='running'",
    """CREATE TABLE IF NOT EXISTS events (
        sequence INTEGER PRIMARY KEY, job_id TEXT NOT NULL REFERENCES jobs(job_id),
        state TEXT NOT NULL, at_ns INTEGER NOT NULL)""",
    "CREATE INDEX IF NOT EXISTS events_job ON events(job_id,sequence)",
    """CREATE TABLE IF NOT EXISTS replays (
        job_id TEXT PRIMARY KEY REFERENCES jobs(job_id),
        source_job_id TEXT NOT NULL REFERENCES jobs(job_id)) WITHOUT ROWID""",
)


def _token(value, name):
    if not isinstance(value, str) or not _TOKEN.fullmatch(value):
        raise ValueError(f'invalid {name}')


def _document(value, limit):
    if not isinstance(value, dict):
        raise ValueError('evidence must be a JSON object')
    text = json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(',', ':'))
    if len(text) > limit:
        raise ValueError('evidence exceeds retention limit')
    return text


class Store:
    """One local ledger; construct with consistent operator limits on all submitters."""

    def __init__(self, path: Path, *, per_owner_limit=64, global_limit=1024):
        for limit in (per_owner_limit, global_limit):
            if type(limit) is not int or limit <= 0:
                raise ValueError('limits must be positive integers')
        self.path = Path(path).resolve()
        self.per_owner_limit = per_owner_limit
        self.global_limit = global_limit
        self._worker = threading.local()
        with self._transaction(write=True) as db:
            for statement in _SCHEMA:
                db.execute(statement)

    @contextmanager
    def _transaction(self, *, write=False):
        with closing(sqlite3.connect(self.path, isolation_level=None)) as db:
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA foreign_keys=ON')
            db.execute('PRAGMA synchronous=FULL')
            db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            yield db
            db.commit()
            # Closing without commit on any exception rolls back the transaction.

    def _reserve(self, db, table, owner):
        # table is an internal literal, never a request parameter. Caller holds the writer lock.
        if db.execute(f'SELECT count(*) FROM {table} WHERE owner=?', (owner,)).fetchone()[0] >= self.per_owner_limit:
            raise ValueError(f'owner lifetime {table} quota exhausted')
        if db.execute(f'SELECT count(*) FROM {table}').fetchone()[0] >= self.global_limit:
            raise ValueError(f'global lifetime {table} quota exhausted')

    def authorize(self, owner: str, contract: str, blob: bytes) -> str:
        _token(owner, 'owner')
        _token(contract, 'contract')
        if not isinstance(blob, bytes) or len(blob) > 65536:
            raise ValueError('artifact must be bytes of at most 64 KiB')
        digest = hashlib.sha256(blob).hexdigest()
        key = owner, contract, digest
        with self._transaction(write=True) as db:
            prior = db.execute('SELECT blob FROM artifacts WHERE owner=? AND contract=? AND digest=?', key).fetchone()
            if prior is None:
                self._reserve(db, 'artifacts', owner)
                db.execute('INSERT INTO artifacts VALUES (?,?,?,?)', (*key, blob))
            elif prior['blob'] != blob:
                raise ValueError('artifact digest collision')
        return digest

    def submit(self, owner, contract, digest, request_id, *, available=True) -> dict:
        _token(owner, 'owner')
        _token(contract, 'contract')
        _token(request_id, 'request ID')
        if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
            raise ValueError('invalid digest')
        key = owner, contract, digest
        with self._transaction(write=True) as db:
            if not db.execute('SELECT 1 FROM artifacts WHERE owner=? AND contract=? AND digest=?', key).fetchone():
                raise LookupError('artifact not found')
            prior = db.execute('''SELECT job_id,state,contract,digest,source_job_id FROM jobs
                                  LEFT JOIN replays USING(job_id) WHERE owner=? AND request_id=?''',
                               (owner, request_id)).fetchone()
            if prior:
                if prior['source_job_id'] is not None or (prior['contract'], prior['digest']) != (contract, digest):
                    raise ValueError('request ID unavailable for this submission')
                return {'job_id': prior['job_id'], 'state': prior['state']}
            if not available:
                raise ValueError('backend unavailable')
            return self._enqueue(db, *key, request_id, secrets.randbits(63))

    def _enqueue(self, db, owner, contract, digest, request_id, seed):
        self._reserve(db, 'jobs', owner)
        job_id = secrets.token_hex(16)
        now = time.time_ns()
        db.execute("""INSERT INTO jobs(job_id,request_id,owner,contract,digest,seed,state,queued_ns)
                      VALUES (?,?,?,?,?,?,'queued',?)""",
                   (job_id, request_id, owner, contract, digest, seed, now))
        self._event(db, job_id, 'queued', now)
        return {'job_id': job_id, 'state': 'queued'}

    def resubmit_replay(self, job_id) -> dict:
        """Operator only. Every invocation admits a new, linked attempt at normal cost."""
        _token(job_id, 'job ID')
        with self._transaction(write=True) as db:
            row = db.execute('SELECT owner,contract,digest,seed,state FROM jobs WHERE job_id=?', (job_id,)).fetchone()
            if row is None:
                raise LookupError('job not found')
            if row['state'] in ('queued', 'running'):
                raise ValueError('replay requires a terminal job')
            request_id = 'replay-' + secrets.token_hex(16)
            job = self._enqueue(db, row['owner'], row['contract'], row['digest'], request_id, row['seed'])
            db.execute('INSERT INTO replays VALUES (?,?)', (job['job_id'], job_id))
            return job

    @staticmethod
    def _event(db, job_id, state, now):
        db.execute('INSERT INTO events(job_id,state,at_ns) VALUES (?,?,?)', (job_id, state, now))

    def status(self, owner, job_id) -> dict:
        _token(owner, 'owner')
        _token(job_id, 'job ID')
        with self._transaction() as db:
            row = db.execute('SELECT job_id,state FROM jobs WHERE owner=? AND job_id=?', (owner, job_id)).fetchone()
            if row is None:
                raise LookupError('job not found')
            return dict(row)

    def report(self, owner, job_id, kind) -> dict:
        """Return just one trusted public summary. Active jobs have no partial reports."""
        _token(owner, 'owner')
        _token(job_id, 'job ID')
        if kind not in ('correctness', 'performance'):
            raise ValueError('unknown report kind')
        with self._transaction() as db:
            row = db.execute(f'SELECT {kind} FROM jobs WHERE owner=? AND job_id=?', (owner, job_id)).fetchone()
            if row is None:
                raise LookupError('job not found')
            if row[0] is None:
                raise ValueError('report not ready')
            return json.loads(row[0])

    @contextmanager
    def worker_lock(self):
        """Nonblocking, OS-released lock held across dispatch and publication.

        A separate local SQLite file uses the platform's SQLite file locking
        (also between connections in the same process) without blocking admission.
        """
        with closing(sqlite3.connect(str(self.path) + '.worker-lock', timeout=0, isolation_level=None)) as lock:
            try:
                lock.execute('BEGIN IMMEDIATE')
            except sqlite3.OperationalError as exc:
                if getattr(exc, 'sqlite_errorcode', None) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                    raise BlockingIOError('worker already active') from exc
                raise
            self._worker.pid = os.getpid()
            try:
                yield
            finally:
                del self._worker.pid

    def _require_worker(self):
        if getattr(self._worker, 'pid', None) != os.getpid():
            raise RuntimeError('worker lock required')

    def recover(self) -> int:
        self._require_worker()
        with self._transaction(write=True) as db:
            row = db.execute("SELECT job_id FROM jobs WHERE state='running'").fetchone()
            if row is None:
                return 0
            self._close(db, row['job_id'], 'interrupted', {}, {}, None)
            return 1

    def claim(self) -> dict | None:
        self._require_worker()
        with self._transaction(write=True) as db:
            if db.execute("SELECT 1 FROM jobs WHERE state='running'").fetchone():
                raise RuntimeError('finish or recover the running job first')
            row = db.execute("""SELECT job_id,contract,digest,seed,blob FROM jobs
                              JOIN artifacts USING(owner,contract,digest)
                              WHERE state='queued' ORDER BY jobs.rowid LIMIT 1""").fetchone()
            if row is None:
                return None
            now = time.time_ns()
            db.execute("UPDATE jobs SET state='running',started_ns=? WHERE job_id=?", (now, row['job_id']))
            self._event(db, row['job_id'], 'running', now)
            return dict(row)

    def checkpoint(self, job_id, trace: dict) -> None:
        """Persist the latest cumulative private probe trace, without publishing any report."""
        self._require_worker()
        _token(job_id, 'job ID')
        encoded = _document(trace, 1024 * 1024)
        with self._transaction(write=True) as db:
            if not db.execute("UPDATE jobs SET trace=? WHERE job_id=? AND state='running'", (encoded, job_id)).rowcount:
                raise ValueError('job is not running')

    def finish(self, job_id, state, correctness: dict, performance: dict, trace: dict) -> None:
        """Publish *already sanitized*, worker-authored public reports and a private trace atomically."""
        self._require_worker()
        _token(job_id, 'job ID')
        if state not in ('completed', 'error', 'interrupted'):
            raise ValueError('invalid terminal state')
        with self._transaction(write=True) as db:
            self._close(db, job_id, state, correctness, performance, _document(trace, 1024 * 1024))

    def _close(self, db, job_id, state, correctness, performance, encoded_trace):
        if state == 'interrupted':
            correctness = {'decision': 'not_verified', 'error_code': 'worker_interrupted'}
            performance = {'available': False, 'reason': 'worker_interrupted'}
        docs = (_document(correctness, 65536), _document(performance, 65536), encoded_trace)
        decision = correctness.get('decision')
        if decision is not None:
            _token(decision, 'decision')
        code = None
        if state != 'completed':
            code = correctness.get('error_code', state)
            _token(code, 'error code')
        now = time.time_ns()
        changed = db.execute("""UPDATE jobs SET state=?,ended_ns=?,correctness=?,performance=?,
                              trace=coalesce(?,trace,'{}'),error_code=?,decision=?
                              WHERE job_id=? AND state='running'""", (state, now, *docs, code, decision, job_id))
        if not changed.rowcount:
            raise ValueError('job is not running')
        self._event(db, job_id, state, now)

    def dashboard(self) -> dict:
        """Operator aggregate; durations are wall-clock seconds, not device time or billing."""
        with self._transaction() as db:
            counts = dict.fromkeys(_STATES, 0)
            counts.update(db.execute('SELECT state,count(*) FROM jobs GROUP BY state'))
            errors = dict(db.execute('SELECT error_code,count(*) FROM jobs WHERE error_code IS NOT NULL GROUP BY error_code'))
            decisions = dict(db.execute('SELECT decision,count(*) FROM jobs WHERE decision IS NOT NULL GROUP BY decision'))
            times = db.execute("""SELECT count(*),sum(elapsed),avg(elapsed),max(elapsed) FROM
                               (SELECT max(0,ended_ns-started_ns)/1000000000.0 AS elapsed FROM jobs
                                WHERE state IN ('completed','error'))""").fetchone()
            artifacts = db.execute('SELECT count(*) FROM artifacts').fetchone()[0]
            return {'counts_by_state': counts, 'counts_by_error': errors, 'counts_by_decision': decisions,
                    'unknown_cost_attempts': counts['interrupted'],
                    'duration_seconds': {'count': times[0], 'total': times[1] or 0, 'mean': times[2], 'max': times[3]},
                    'retention': {'auto_delete': False, 'per_owner_limit': self.per_owner_limit,
                                  'global_limit': self.global_limit, 'jobs': sum(counts.values()), 'artifacts': artifacts}}

    def replay(self, job_id) -> dict:
        """Operator only. Read one snapshot including ordered events, not executable bytes."""
        _token(job_id, 'job ID')
        with self._transaction() as db:
            row = db.execute('SELECT jobs.*,source_job_id FROM jobs LEFT JOIN replays USING(job_id) WHERE job_id=?',
                             (job_id,)).fetchone()
            if row is None:
                raise LookupError('job not found')
            result = dict(row)
            result['unknown_cost'] = result['state'] == 'interrupted'
            for k in ('correctness', 'performance', 'trace'):
                if result[k] is not None:
                    result[k] = json.loads(result[k])
            result['events'] = [dict(r) for r in db.execute(
                'SELECT sequence,state,at_ns FROM events WHERE job_id=? ORDER BY sequence', (job_id,))]
            return result

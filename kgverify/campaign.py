"""One SQLite file per trusted CPU campaign. JSON evidence is data, not executable code."""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .engine import PROTOCOL, observe, verdict
from .fixtures import FIXTURES
from .oracle import PROBES


def manifest(seed: int) -> dict[str, Any]:
    if not 0 <= seed < 2**63:
        raise ValueError('seed must be a nonnegative signed 64-bit integer')
    base = Path(__file__).parent
    hashes = {f: hashlib.sha256((base / f).read_bytes()).hexdigest()
              for f in ('oracle.py', 'fixtures.py', 'engine.py', 'campaign.py')}
    return {'protocol': PROTOCOL, 'seed': seed, 'probes': list(PROBES), 'source_sha256': hashes,
            'fixtures': {k: {'op': v.op, 'controlled_defect': v.defect,
                             'artifact_id': f"{hashes['fixtures.py']}:{k}"} for k, v in FIXTURES.items()},
            'environment': {'backend': 'cpu', 'os': platform.platform(), 'machine': platform.machine(),
                            'processor': platform.processor(), 'torch_cpu_capability': torch.backends.cpu.get_cpu_capability(),
                            'python': platform.python_version(), 'numpy': np.__version__, 'torch': str(torch.__version__),
                            'torch_build_sha256': hashlib.sha256(torch.__config__.show().encode()).hexdigest(),
                            'threads': torch.get_num_threads(), 'interop_threads': torch.get_num_interop_threads(),
                            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled()}}


def collect(path: Path, seed: int) -> tuple[int, dict[str, str]]:
    """Commit a complete cell at a time; never replace observations on resume."""
    config = manifest(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db:
        with db:
            db.execute('CREATE TABLE IF NOT EXISTS campaign (id INTEGER PRIMARY KEY CHECK(id=1), manifest TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS observation (fixture TEXT NOT NULL, probe TEXT NOT NULL, '
                       'status TEXT NOT NULL, steps TEXT NOT NULL, wall_ns INTEGER NOT NULL, PRIMARY KEY(fixture,probe))')
            db.execute('INSERT OR IGNORE INTO campaign VALUES (1,?)', (json.dumps(config, sort_keys=True),))
            if json.loads(db.execute('SELECT manifest FROM campaign WHERE id=1').fetchone()[0]) != config:
                raise ValueError('Campaign identity changed; preserve this file and choose a new database')
        completed = {(f, p): s for f, p, s in db.execute('SELECT fixture,probe,status FROM observation')}
        new = 0
        decisions = {}
        for fixture in FIXTURES:
            for probe in PROBES:
                if (fixture, probe) in completed:
                    continue
                obs = observe(fixture, probe, seed)
                with db:
                    db.execute('INSERT INTO observation VALUES (?,?,?,?,?)',
                               (fixture, probe, obs.status, json.dumps(obs.steps, allow_nan=False), obs.wall_ns))
                completed[fixture, probe] = obs.status
                new += 1
            decisions[fixture] = verdict({p: completed[fixture, p] for p in PROBES})
        # CSV is disposable; SQLite remains authoritative if export is interrupted.
        with path.with_name(path.name + '.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['fixture', 'operation', 'probe', 'status', 'calls', 'observed_findings', 'cpu_wall_ns'])
            for f, p, s, data, ns in db.execute('SELECT * FROM observation ORDER BY fixture,probe'):
                steps = json.loads(data)
                kinds = sorted({w['kind'] for step in steps for w in step['findings']})
                writer.writerow([f, FIXTURES[f].op, p, s, sum(step['called'] for step in steps), ';'.join(kinds), ns])
    return new, decisions


def replay(path: Path, fixture: str, probe: str) -> dict[str, Any]:
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        config = json.loads(db.execute('SELECT manifest FROM campaign WHERE id=1').fetchone()[0])
        if config != manifest(config['seed']):
            raise ValueError('Replay requires the recorded source, protocol and environment')
        row = db.execute('SELECT status,steps FROM observation WHERE fixture=? AND probe=?', (fixture, probe)).fetchone()
        if row is None:
            raise ValueError('No recorded observation for that fixture/probe')
    actual = observe(fixture, probe, config['seed'])
    return {'fixture': fixture, 'probe': probe, 'seed': config['seed'], 'status': actual.status,
            'matched': actual.status == row[0] and actual.steps == json.loads(row[1]), 'steps': actual.steps}

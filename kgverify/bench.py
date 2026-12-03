"""Phase 3 frozen corpus, calibration-only static baselines and held-out replay."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import sqlite3
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from . import bench_corpus
from .bench_policies import decide
from .bench_report import compare, tradeoff_plot
from .bench_splits import panels

SEEDS = (1307, 6509)  # calibration, held-out. Never count seeds as independent candidates.


def _dump(x: object) -> str:
    return json.dumps(x, sort_keys=True, allow_nan=False)


def _require_cell(cell: dict) -> dict:
    if cell['status'] not in ('pass', 'fail', 'error') or type(cell['wall_ns']) is not int or cell['wall_ns'] <= 0:
        raise ValueError('Invalid benchmark observation')
    return cell


def _inputs(backend: str, external_path: Path) -> tuple[dict, Callable]:
    root = Path(__file__).parent
    src = set(root.glob('bench*.py'))
    module = bench_corpus
    environment = {'device': 'cpu', 'cpu': platform.processor() or platform.machine(), 'os': platform.platform(),
                   'python': platform.python_version(), 'numpy': np.__version__, 'torch': str(torch.__version__),
                   'threads': torch.get_num_threads(), 'deterministic_algorithms': torch.are_deterministic_algorithms_enabled()}
    if backend == 'triton':
        from . import bench_native as module
        from .gpu_backend import TrustedTritonBackend
        environment = TrustedTritonBackend().environment
        src.update(root / f for f in ('gpu_backend.py', 'gpu_verify.py', 'triton_kernels.py', 'engine.py', 'oracle.py'))
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(src)}
    contracts = ({op: asdict(spec) for op, spec in bench_corpus.OP_SPECS.items()} if backend == 'cpu' else
                 {op: 'Phase 1 FP32 nonoverlapping vector contract; length 32 or 35; positive strides; bounded finite inputs; exact output, immutable inputs' for op in ('add', 'relu')})
    catalog = {}
    for key, c in module.CANDIDATES.items():
        catalog[key] = {name: getattr(c, name) for name in ('op', 'family', 'lineage', 'label', 'fault')}
        catalog[key].update(stratum=('reviewed_cpu_surrogate' if backend == 'cpu' else 'reviewed_triton_control'),
                            source=f'{module.__name__}:{key}', source_bundle_sha256=hashlib.sha256(_dump(hashes).encode()).hexdigest(),
                            origin='first-party project control; no third-party source imported',
                            label_basis='constructed contract witness or first-party valid control; not an empirical oracle verdict')
    ext = json.loads(external_path.read_text(encoding='utf8'))
    return {'protocol': 'phase3-bench-v1', 'backend': backend, 'environment': environment, 'seeds': SEEDS,
            'source_files_sha256': hashes, 'external_catalog_sha256': hashlib.sha256(external_path.read_bytes()).hexdigest(),
            'external_catalog': ext, 'contracts': contracts, 'candidates': catalog, 'panels': panels(catalog, backend),
            'probes': bench_corpus.PROBES, 'cost_unit': 'measured verifier host wall nanoseconds; not exclusive GPU occupancy',
            'cost_order': 'predetermined shuffled collection; live unlimited audit retained separately'}, module.observe


def _unpack(rows) -> dict:
    observations = {}
    for seed, candidate, probe, receipt in rows:
        observations.setdefault((seed, candidate), {})[probe] = json.loads(receipt)
    return observations


def _live_audit(folder: Path, manifest: dict, db: sqlite3.Connection, observe: Callable) -> None:
    panel = 'implementation' if manifest['backend'] == 'cpu' else 'add_to_relu'
    model = json.loads((folder / 'calibration.json').read_text(encoding='utf8'))[panel]['model']
    seed = SEEDS[1]
    for i, k in enumerate(manifest['panels'][panel]['test']):
        class LiveCells(dict):
            def __missing__(self, probe: str) -> dict:
                result = self[probe] = _require_cell(observe(k, probe, seed))
                return result
        # Alternate first policy to avoid always warming one with the other.
        for policy in (('exhaustive_early_exit', 'static') if i % 2 == 0 else ('static', 'exhaustive_early_exit')):
            if db.execute('SELECT 1 FROM live WHERE candidate=? AND policy=?', (k, policy)).fetchone():
                continue
            cells = LiveCells()
            report = decide(policy, model, cells, k, seed, None)
            if list(cells) != report['tests']:
                raise RuntimeError('Live policy accessed unchecked probes')
            with db:
                db.execute('INSERT INTO live VALUES (?,?,?)', (k, policy, _dump({'result': report, 'cells': cells})))
    with (folder / 'live_audit.jsonl').open('w', encoding='utf8') as out:
        for k, policy, data in db.execute('SELECT candidate,policy,receipt FROM live ORDER BY candidate,policy'):
            out.write(_dump({'panel': panel, 'candidate_id': k, 'policy': policy, **json.loads(data)}) + '\n')


def run(folder: Path, backend: str, external_path: Path) -> None:
    manifest, observe = _inputs(backend, external_path)
    folder.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(folder / 'matrix.sqlite3')) as db:
        with db:
            db.execute('CREATE TABLE IF NOT EXISTS campaign(id INTEGER PRIMARY KEY CHECK(id=1), config TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS cell(seed INTEGER,candidate TEXT,probe TEXT,receipt TEXT NOT NULL,PRIMARY KEY(seed,candidate,probe))')
            db.execute('CREATE TABLE IF NOT EXISTS live(candidate TEXT,policy TEXT,receipt TEXT NOT NULL,PRIMARY KEY(candidate,policy))')
            config = _dump(manifest)
            db.execute('INSERT OR IGNORE INTO campaign VALUES(1,?)', (config,))
            if db.execute('SELECT config FROM campaign').fetchone()[0] != config:
                raise ValueError('Corpus, source or environment changed. Preserve this campaign and use a fresh directory.')
        (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding='utf8')
        needed = sorted({(seed, k, p) for split in manifest['panels'].values() for role, seed in zip(('train','test'), SEEDS, strict=True)
                         for k in split[role] for p in manifest['probes']})
        random.Random(419).shuffle(needed)
        completed = set(db.execute('SELECT seed,candidate,probe FROM cell'))
        added = 0
        for seed, k, p in needed:
            if (seed, k, p) in completed:
                continue
            receipt = _require_cell(observe(k, p, seed))
            with db:
                db.execute('INSERT INTO cell VALUES (?,?,?,?)', (seed, k, p, _dump(receipt)))
            added += 1
        observations = _unpack(db.execute('SELECT seed,candidate,probe,receipt FROM cell'))
        summaries = compare(folder, manifest['candidates'], manifest['panels'], observations, SEEDS)
        tradeoff_plot(folder, summaries, next(iter(manifest['panels'])))
        _live_audit(folder, manifest, db, observe)
        print(json.dumps({'backend': backend, 'candidates': len(manifest['candidates']), 'new_cells': added,
                          'measured_cells': len(needed), 'comparison_rows': len(summaries), 'output': str(folder),
                          'live_episodes': db.execute('SELECT count(*) FROM live').fetchone()[0]}, indent=2))


def report_only(folder: Path) -> None:
    """Rebuild replay exports from the frozen matrix, without a CUDA device."""
    with closing(sqlite3.connect((folder / 'matrix.sqlite3').resolve().as_uri() + '?mode=ro', uri=True)) as db:
        manifest = json.loads(db.execute('SELECT config FROM campaign').fetchone()[0])
        root = Path(__file__).parent
        for name in ('bench_report.py', 'bench_policies.py', 'bench_cases.py'):
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != manifest['source_files_sha256'][name]:
                raise ValueError('Recorded reporting or menu source differs; use the matching revision')
        observations = _unpack(db.execute('SELECT seed,candidate,probe,receipt FROM cell'))
    rows = compare(folder, manifest['candidates'], manifest['panels'], observations, tuple(manifest['seeds']))
    tradeoff_plot(folder, rows, 'implementation' if manifest['backend'] == 'cpu' else 'add_to_relu')
    print(f'Regenerated {len(rows)} comparison rows from recorded observations; no kernels executed.')


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', choices=('cpu', 'triton'), default='cpu')
    p.add_argument('--out', type=Path)
    p.add_argument('--report-only', action='store_true', help='regenerate comparisons from an existing local matrix without a GPU')
    p.add_argument('--external-catalog', type=Path, default=Path('corpus/phase3/external.json'))
    args = p.parse_args()
    folder = args.out or Path('results/phase3') / args.backend
    if args.report_only:
        report_only(folder)
    else:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        run(folder, args.backend, args.external_catalog)


if __name__ == '__main__':
    main()

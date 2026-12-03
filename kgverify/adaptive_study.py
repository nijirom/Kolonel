"""Phase 4: fit before holdout collection, then compare policies on paired receipts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import random
import sqlite3
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

from . import adaptive_panel, bench_corpus
from .adaptive_policy import POLICIES, decide, fit
from .bench_cases import PROBES
from .bench_report import summarize

CAL_SEED, TEST_SEED = 1307, 18257
FIXED = ('manual', 'context_static', 'pooled_static')
PRIMARY = 'half'


def _json(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, allow_nan=False)


def _save(path: Path, obj: object) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def _limits(rows: list[dict]) -> dict:
    full = median(sum(c['wall_ns'] for c in r['cells'].values()) for r in rows)
    return {k: int(full * b) for k, b in [('quarter', .25), ('half', .5), ('typical', 1)]} | {'unlimited': None}


def select_fixed(rows: list[dict]) -> tuple[str, dict]:
    """Choose one comparator using only calibration: leave each entire lineage out."""
    counts = {p: [0, 0, 0] for p in FIXED}
    for group in sorted({r['lineage'] for r in rows}):
        train = [r for r in rows if r['lineage'] != group]
        if not train:
            return 'manual', {'reason': 'one calibration lineage; prespecified manual fallback'}
        m, limit = fit(train), _limits(train)[PRIMARY]
        for r in rows:
            if r['lineage'] != group:
                continue
            for p in FIXED:
                res = decide(p, m, r['op'], r['family'], r['cells'].__getitem__, limit)
                counts[p][0] += r['label'] == 'invalid' and res['decision'] == 'fail'
                counts[p][1] += r['label'] == 'valid' and res['decision'] == 'passed_protocol'
                counts[p][2] += res['cost_ns']
    return max(FIXED, key=lambda p: (*counts[p][:2], -counts[p][2])), counts


def _collect(db, cohort, catalog, seed, observe):
    rows = {k: {} for k in catalog}
    for k, p, data in db.execute('SELECT candidate,probe,receipt FROM cell WHERE cohort=?', (cohort,)):
        rows[k][p] = json.loads(data)
    order = [(k, p) for k in sorted(catalog) for p in PROBES]
    random.Random(seed).shuffle(order)
    for k, p in order:
        if p in rows[k]:
            continue
        receipt = observe(k, p, seed)
        with db:
            db.execute('INSERT INTO cell VALUES (?,?,?,?)', (cohort, k, p, _json(receipt)))
        rows[k][p] = receipt
    return [{'id': k, **asdict(catalog[k]), 'cells': cells} for k, cells in rows.items()]


def _archive(path: Path) -> tuple[dict, list, list]:
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)) as db:
        meta = json.loads(db.execute('SELECT config FROM campaign').fetchone()[0])
        if meta['backend'] != 'triton' or meta['probes'] != list(PROBES):
            raise ValueError('Expected Phase 3 native eight-probe corpus')
        data = {(s,k,p): json.loads(c) for s,k,p,c in db.execute('SELECT seed,candidate,probe,receipt FROM cell')}
    split = meta['panels']['add_to_relu']
    def subset(which, seed):
        return [{'id': k, **meta['candidates'][k], 'cells': {p: data[seed,k,p] for p in PROBES}} for k in split[which]]
    return meta, subset('train', meta['seeds'][0]), subset('test', meta['seeds'][1])


def _episode(policy, model, r, read, limit):
    return decide(policy, model, r['op'], r['family'], read, limit)


def _plot(folder: Path, summary: list[dict]) -> None:
    # One row per budget. X = mean replayed probe cost; Y = detected / known invalid.
    xmax = max(r['mean_action_wall_ns'] for r in summary)/1e6 or 1
    colors = ('#314868','#a44500','#467934','#845095','#007c83','#a63249')
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="820" height="360" viewBox="0 0 820 360">',
           '<title>Measured detection versus replayed probe cost</title><rect width="820" height="360" fill="white"/>',
           '<g font-family="sans-serif" fill="#222"><text x="20" y="24">Detection versus summed probe cost (four budget points per policy)</text>',
           '<path d="M75 55v245h510" fill="none" stroke="#333"/>',
           '<text x="22" y="60">100%</text><text x="38" y="304">0%</text>',
           f'<text x="80" y="329">0</text><text x="510" y="329">{xmax:.2f} ms</text>',
           '<text x="212" y="347">Mean probe wall time / candidate</text>']
    for i, (policy,color) in enumerate(zip(POLICIES,colors,strict=True)):
        data = [r for r in summary if r['policy']==policy]
        pts = [(75+510*r['mean_action_wall_ns']/1e6/xmax,300-245*r['detection_rate']) for r in data]
        points = ' '.join(f'{x:.2f},{y:.2f}' for x,y in pts)
        svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
        for r,(x,y) in zip(data,pts,strict=True):
            svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="{color}"><title>{policy}, {r["budget"]}: {r["detected"]}/{r["invalid"]}</title></circle>')
        svg.append(f'<text x="610" y="{62+31*i}" fill="{color}">{policy}</text>')
    (folder/'tradeoff.svg').write_text('\n'.join(svg+['</g></svg>']), encoding='utf8')


def _evaluate(folder, train, test, frozen, db=None):
    model, limits, winner = frozen['model'], frozen['limits_ns'], frozen['selected_fixed']
    rows, summary, comparisons = [], [], []
    for budget, limit in limits.items():
        episodes = {}
        for p in POLICIES:
            group = []
            for r in test:
                result = _episode(p, model, r, r['cells'].__getitem__, limit)
                rec = {**{k:r[k] for k in ('id','lineage','op','label','fault')}, 'policy': p,
                       'budget': budget, 'budget_ns': limit, **result}
                episodes[r['id'],p] = rec
                group.append(rec)
            rows.extend(group)
            summary.append({'budget':budget,'budget_ns':limit,'policy':p,**summarize(group)})
        for p in dict.fromkeys(('manual',winner,'context_static','status_only','exhaustive')):
            paired = [(episodes[r['id'],'adaptive'], episodes[r['id'],p]) for r in test]
            comparisons.append({'budget':budget,'comparator':p,
                'different_sequences':sum(a['tests']!=b['tests'] for a,b in paired),
                'different_next_actions':sum(any(x!=y for x,y in zip(a['tests'],b['tests'])) for a,b in paired),
                'adaptive_only_witness':sum(a['label']=='invalid' and a['decision']=='fail' and b['decision']!='fail' for a,b in paired),
                'comparator_only_witness':sum(a['label']=='invalid' and b['decision']=='fail' and a['decision']!='fail' for a,b in paired),
                'delta_valid_accept_count':sum(int(a['decision']=='passed_protocol')-int(b['decision']=='passed_protocol') for a,b in paired if a['label']=='valid'),
                'paired_cost_delta_ns':sum(a['cost_ns']-b['cost_ns'] for a,b in paired)})
    with (folder/'decisions.jsonl').open('w', encoding='utf8') as f:
        for row in rows:
            f.write(_json(row)+'\n')
    for name, items in [('comparison.csv',summary),('paired.csv',comparisons)]:
        with (folder/name).open('w', encoding='utf8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(items[0]))
            w.writeheader()
            for row in items:
                w.writerow({k:_json(v) if isinstance(v,dict) else v for k,v in row.items()})
    if db is not None:
        _live(folder, db, test, frozen)
    _plot(folder,summary)
    return {'calibration':len(train),'evaluation':len(test),'selected_fixed':winner,
            'replay_episodes':len(rows),'output':str(folder)}


def _live(folder, db, rows, frozen):
    # One runner/writer; interrupted episodes are not mixed with completed actions.
    jobs = [(r,p,b) for r in rows for p in dict.fromkeys(('adaptive','status_only','manual',frozen['selected_fixed']))
            for b in (PRIMARY,'unlimited')]
    random.Random(3167).shuffle(jobs)
    for r,p,b in jobs:
        key = (r['id'],p,b)
        if db.execute('SELECT 1 FROM live WHERE id=? AND policy=? AND budget=?',key).fetchone():
            continue
        receipts = {}
        def read(probe):
            if probe in receipts:
                raise RuntimeError('probe repeated in live episode')
            receipt = receipts[probe] = adaptive_panel.observe(r['id'], probe, TEST_SEED)
            return receipt
        start = perf_counter_ns()
        result = _episode(p,frozen['model'],r,read,frozen['limits_ns'][b])
        elapsed = perf_counter_ns()-start
        # Compare evidence for shared probes, not elapsed times or budget-dependent paths.
        drift = [probe for probe,c in receipts.items() if (c['status'],c['evidence']) !=
                 (r['cells'][probe]['status'],r['cells'][probe]['evidence'])]
        record = {'id':r['id'],'policy':p,'budget':b,'elapsed_ns':elapsed,'non_probe_ns':elapsed-result['cost_ns'],
                  'evidence_drift':drift,'receipts':receipts,**result}
        with db:
            db.execute('INSERT INTO live VALUES (?,?,?,?)',(*key,_json(record)))
    groups = {}
    with (folder/'live.jsonl').open('w',encoding='utf8') as f:
        for (line,) in db.execute('SELECT receipt FROM live ORDER BY id,policy,budget'):
            f.write(line+'\n')
            a = json.loads(line)
            groups.setdefault((a['budget'],a['policy']),[]).append(a)
    meta = {r['id']:r for r in rows}
    live = [{'budget':b,'policy':p,'episodes':len(episodes),
             'detected':sum(a['decision']=='fail' and meta[a['id']]['label']=='invalid' for a in episodes),
             'valid_accepted':sum(a['decision']=='passed_protocol' and meta[a['id']]['label']=='valid' for a in episodes),
             'deferred':sum(a['decision']=='not_verified' for a in episodes),
             'evidence_drift_cells':sum(len(a['evidence_drift']) for a in episodes),
             'probe_wall_ns':sum(a['cost_ns'] for a in episodes),
             'episode_wall_ns':sum(a['elapsed_ns'] for a in episodes)} for (b,p),episodes in sorted(groups.items())]
    _save(folder/'live_summary.json', live)


def _freeze(folder, train, test_meta, meta):
    if {r['lineage'] for r in train} & {r['lineage'] for r in test_meta}:
        raise ValueError('leakage: shared implementation lineage')
    winner, scores = select_fixed(train)
    frozen = {'manifest':meta,'model':fit(train),'limits_ns':_limits(train),'primary':PRIMARY,
              'selected_fixed':winner,'calibration_cv_counts':scores,
              'calibration_probe_wall_ns':sum(sum(c['wall_ns'] for c in r['cells'].values()) for r in train),
              'calibration_receipts_sha256':hashlib.sha256(_json(train).encode()).hexdigest()}
    path = folder / 'frozen.json'
    if path.exists() and json.loads(path.read_text(encoding='utf8')) != frozen:
        raise ValueError('Calibration/configuration changed; use a new output directory')
    _save(path, frozen)
    return frozen


def run(folder: Path, archive: Path | None = None) -> dict:
    root = Path(__file__).parent
    files = ('adaptive_study','adaptive_policy','adaptive_panel','bench_cases','bench_ops','bench_corpus','bench_report')
    config = {'protocol':'phase4-v1','sha256':{n:hashlib.sha256((root/(n+'.py')).read_bytes()).hexdigest() for n in files},
              'policies': list(POLICIES)}
    folder.mkdir(parents=True,exist_ok=True)
    if archive is not None:
        meta,train,test = _archive(archive)
        config.update(stratum='development_native_replay', phase3_manifest=meta)
        frozen = _freeze(folder,train,test,config)
        return _evaluate(folder,train,test,frozen)
    config.update(stratum='fresh_cpu',seeds=[CAL_SEED,TEST_SEED],environment={
        'torch':str(torch.__version__),'platform':platform.platform(),'cpu':platform.processor(),'python':platform.python_version(),
        'threads':torch.get_num_threads(),'deterministic':torch.are_deterministic_algorithms_enabled()},
        calibration={k:asdict(c) for k,c in bench_corpus.CANDIDATES.items()},
        evaluation={k:asdict(c) for k,c in adaptive_panel.CANDIDATES.items()})
    with closing(sqlite3.connect(folder/'observations.sqlite3')) as db:
        with db:
            db.execute('CREATE TABLE IF NOT EXISTS identity(id INTEGER PRIMARY KEY CHECK(id=1), config TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS cell(cohort TEXT,candidate TEXT,probe TEXT,receipt TEXT,PRIMARY KEY(cohort,candidate,probe))')
            db.execute('CREATE TABLE IF NOT EXISTS live(id TEXT,policy TEXT,budget TEXT,receipt TEXT,PRIMARY KEY(id,policy,budget))')
            db.execute('INSERT OR IGNORE INTO identity VALUES(1,?)',(_json(config),))
            if db.execute('SELECT config FROM identity').fetchone()[0] != _json(config):
                raise ValueError('Existing campaign does not match; use a new output directory')
        train = _collect(db,'cal',bench_corpus.CANDIDATES,CAL_SEED,bench_corpus.observe)
        frozen = _freeze(folder,train,config['evaluation'].values(),config)
        test = _collect(db,'eval',adaptive_panel.CANDIDATES,TEST_SEED,adaptive_panel.observe)
        return _evaluate(folder,train,test,frozen,db)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path)
    p.add_argument('--native-replay',type=Path,help='read-only Phase 3 GPU matrix (no GPU allocation)')
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder = args.out or Path('results/phase4') / ('native-replay' if args.native_replay else 'cpu')
    print(json.dumps(run(folder,args.native_replay),indent=2))


if __name__ == '__main__':
    main()

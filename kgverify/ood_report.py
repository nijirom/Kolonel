"""Aggregate only observed external-submission evidence; publisher scores are never labels."""
from __future__ import annotations

import csv
from pathlib import Path


def summarize(ledger: dict) -> dict:
    config = ledger['manifest']
    cells = {tuple(a['key']):a for a in ledger['attempts'] if a['state'] in ('completed','error') and a['key'][1]!='build'}
    rows = []
    for op, plan in config['cases'].items():
        for seed in config['seeds']:
            records = [cells.get((op,case,seed)) for case in plan]
            def status(a):
                return 'not_run' if a is None else a.get('receipt',{}).get('status','error')
            statuses = [status(a) for a in records]
            witness = next((i for i,s in enumerate(statuses) if s=='reproduced_mismatch'),None)
            for policy in ('anchor_only','fixed_early_exit','exhaustive'):
                limit = 1 if policy=='anchor_only' else witness+1 if policy=='fixed_early_exit' and witness is not None else len(plan)
                seen = statuses[:limit]
                label = ('reproduced_mismatch' if 'reproduced_mismatch' in seen else
                         'not_verified' if any(s not in ('pass','unsupported') for s in seen) or 'pass' not in seen else
                         'screen_pass' if policy=='anchor_only' else 'passed_applicable_cases')
                rows.append({'op':op,'seed':seed,'policy':policy,'decision':label,
                             'first_witness':None if witness is None or witness>=limit else plan[witness],
                             'observed_cases':sum(a is not None for a in records[:limit]),
                             'unsupported':seen.count('unsupported'),'not_run':seen.count('not_run'),
                             'case_wall_ns':sum(a['charged_ns'] for a in records[:limit] if a is not None)})
    counts = {}
    for a in cells.values():
        k = a.get('receipt',{}).get('status','error')
        counts[k] = counts.get(k,0)+1
    expected = len(config['seeds'])*sum(map(len,config['cases'].values()))
    return {'protocol':config['protocol'],'expected_case_seed_cells':expected,'recorded_cells':len(cells),
            'case_status_counts':counts,'complete':len(cells)==expected and
            all(k in ('pass','unsupported','reproduced_mismatch') for k in counts),
            'witnesses':[{'op':a['key'][0],'case':a['key'][1],'seed':a['key'][2],
                          'domain':a['receipt']['domain']} for a in cells.values()
                         if a.get('receipt',{}).get('status')=='reproduced_mismatch'],
            'policy_replay':rows,'charged_action_wall_ns':sum(a['charged_ns'] for a in ledger['attempts'])}


def export_csv(path: Path, summary: dict) -> None:
    rows = summary['policy_replay']
    temp = path.with_suffix('.csv.tmp')
    with temp.open('w',encoding='utf8',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)

"""Reconstruct paired policy comparisons from measured cells; no estimated cell is billed as an observation."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any

from .bench_policies import POLICIES, decide, fit


def _ratio(n: int, d: int) -> float | None:
    return n / d if d else None


def summarize(traces: list[dict]) -> dict:
    known_valid = [r for r in traces if r['label'] == 'valid']
    known_invalid = [r for r in traces if r['label'] == 'invalid']
    counts = Counter(r['decision'] for r in traces)
    detected = sum(r['decision'] == 'fail' for r in known_invalid)
    ns = sum(r['cost_ns'] for r in traces)
    faults = sorted({r['fault'] for r in known_invalid})
    return {'n': len(traces), 'valid': len(known_valid), 'invalid': len(known_invalid), 'detected': detected,
            'detection_rate': _ratio(detected, len(known_invalid)),
            'screen_pass': counts['screen_pass'], 'passed_protocol': counts['passed_protocol'],
            'not_verified': counts['not_verified'], 'failure_decisions': counts['fail'],
            'coverage_final_or_witness': _ratio(counts['passed_protocol'] + counts['fail'], len(traces)),
            'false_accept_rate_final': _ratio(sum(r['decision'] == 'passed_protocol' for r in known_invalid), len(known_invalid)),
            'invalid_screen_pass_rate': _ratio(sum(r['decision'] == 'screen_pass' for r in known_invalid), len(known_invalid)),
            'false_reject_rate': _ratio(sum(r['decision'] == 'fail' for r in known_valid), len(known_valid)),
            'valid_final_accept_rate': _ratio(sum(r['decision'] == 'passed_protocol' for r in known_valid), len(known_valid)),
            'total_action_wall_ns': ns, 'mean_action_wall_ns': ns / len(traces),
            'total_probes': sum(len(r['tests']) for r in traces),
            'cost_ns_per_detected': _ratio(ns, detected),
            'budget_overruns': sum(r['budget_ns'] is not None and r['cost_ns'] > r['budget_ns'] for r in traces),
            'by_fault': {f: {'detected': sum(r['fault'] == f and r['decision'] == 'fail' for r in known_invalid),
                             'invalid': sum(r['fault'] == f for r in known_invalid)} for f in faults}}


def compare(folder: Path, catalog: dict, panels: dict, observations: dict, seeds: tuple[int, int]) -> list[dict]:
    summaries, models = [], {}
    with (folder / 'decisions.jsonl').open('w', encoding='utf8') as log:
        for panel, split in panels.items():
            training = [{'candidate_id': k, **catalog[k], 'cells': observations[seeds[0], k]} for k in split['train']]
            model = fit(training)
            # Relative budgets are fixed fractions of the median *training* full run cost.
            typical = median(sum(cell['wall_ns'] for cell in row['cells'].values()) for row in training)
            limits = {'quarter': max(1, int(typical / 4)), 'half': max(1, int(typical / 2)), 'full_typical': max(1, int(typical)), 'unlimited': None}
            models[panel] = {'calibration_seed': seeds[0], 'model': model, 'budgets_ns': limits}
            for budget_name, budget in limits.items():
                for policy in POLICIES:
                    group = []
                    for k in split['test']:
                        result = decide(policy, model, observations[seeds[1], k], k, seeds[1], budget)
                        trace = {'panel': panel, 'budget': budget_name, 'budget_ns': budget, 'policy': policy,
                                 'candidate_id': k, 'label': catalog[k]['label'], 'fault': catalog[k]['fault'],
                                 'lineage': catalog[k]['lineage'], 'seed': seeds[1], **result}
                        log.write(json.dumps(trace, allow_nan=False) + '\n')
                        group.append(trace)
                    summaries.append({'panel': panel, 'budget': budget_name, 'policy': policy, **summarize(group)})
    (folder / 'calibration.json').write_text(json.dumps(models, indent=2, allow_nan=False), encoding='utf8')
    with (folder / 'comparison.csv').open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        for row in summaries:
            writer.writerow({**row, 'by_fault': json.dumps(row['by_fault'], sort_keys=True)})
    return summaries


def tradeoff_plot(folder: Path, rows: list[dict], panel: str) -> None:
    # Small multiples of actual replay points. X is verifier action-wall, not GPU event time.
    rows = [r for r in rows if r['panel'] == panel]
    xmax = max(r['mean_action_wall_ns'] for r in rows) / 1e6 or 1
    pieces = ['<svg xmlns="http://www.w3.org/2000/svg" width="850" height="610" viewBox="0 0 850 610">',
              '<title>Budgeted replay: held-out detection versus observed action cost</title>',
              '<rect width="850" height="610" fill="white"/>', '<g font-family="sans-serif" fill="#222">',
              f'<text x="20" y="25" font-size="18">{panel}: held-out detection vs. replayed verification cost</text>',
              '<text x="20" y="49" font-size="13">Points: quarter, half, full typical calibration cost, and unlimited. Overlapping points can coincide.</text>']
    for idx, policy in enumerate(POLICIES):
        x = 50 + (idx % 2) * 412
        y = 85 + (idx // 2) * 120
        pts = [r for r in rows if r['policy'] == policy]
        coords = [(x + r['mean_action_wall_ns'] / 1e6 / xmax * 315, y + 65 * (1 - r['detection_rate'])) for r in pts]
        pieces.extend([f'<text x="{x}" y="{y-8}">{policy}</text>', f'<path d="M{x} {y}v65h315" fill="none" stroke="#777"/>',
                       f'<polyline points="{" ".join(f"{a:.2f},{b:.2f}" for a,b in coords)}" fill="none" stroke="#246093"/>'])
        pieces.extend(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="3" fill="#246093"><title>{r["budget"]}: {r["detected"]}/{r["invalid"]}; {r["mean_action_wall_ns"]/1e6:.3f} ms/candidate</title></circle>' for (a,b),r in zip(coords,pts,strict=True))
    pieces.append(f'<text x="20" y="583" font-size="13">Shared axes: x = mean action wall per candidate, 0 to {xmax:.3f} ms; y = invalid detection, 0 to 100%.</text></g></svg>')
    (folder / 'tradeoff.svg').write_text('\n'.join(pieces), encoding='utf8')

"""Single-writer, resumable Phase 2 receipt for local storage or a mounted durable folder."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns
from typing import Any

from .gpu_backend import TrustedTritonBackend
from .oracle import PROBES

OPS = ('add', 'relu')
PROTOCOL = 'trusted-triton-vector-fp32-v1'


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _manifest(backend: TrustedTritonBackend, seed: int) -> dict[str, Any]:
    if not 0 <= seed < 2**63:
        raise ValueError('seed must be in [0, 2**63)')
    root = Path(__file__).parent
    sources = ('triton_kernels.py', 'gpu_verify.py', 'gpu_measure.py', 'gpu_backend.py', 'gpu_campaign.py',
               'gpu.py', '_cold_measure.py', 'engine.py', 'oracle.py')
    return {'protocol': PROTOCOL, 'seed': seed, 'environment': backend.environment,
            'operations': list(OPS), 'probes': list(PROBES),
            'sha256': {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in sources}}


def _save(path: Path, ledger: dict[str, Any]) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, mode='w', encoding='utf-8', delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(ledger, f, allow_nan=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _closed(ledger: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    return {(a['op'], a['action']): a for a in ledger['attempts'] if a['state'] in ('complete', 'error')}


def _gates(op: str, actions: dict[tuple[str, str], dict[str, Any]]) -> str:
    statuses = {p: a.get('receipt', {}).get('status', 'error') for p in PROBES if (a := actions.get((op, p)))}
    if 'fail' in statuses.values():
        return 'failed_contract'
    if len(statuses) == len(PROBES) and all(statuses[p] == ('out_of_domain' if p == 'outside_domain' else 'pass') for p in PROBES):
        return 'passed_protocol:' + PROTOCOL
    return 'not_verified'


def _run_action(path: Path, ledger: dict[str, Any], backend: TrustedTritonBackend, op: str, action: str, remaining_ns: int) -> dict[str, Any]:
    attempt = {'op': op, 'action': action, 'started_utc': _now(), 'state': 'running', 'charged_ns': remaining_ns,
               'action_wall_ns': None, 'charge_basis': 'reservation'}
    ledger['attempts'].append(attempt)
    _save(path, ledger)  # reserve before launching work; never silently refund a lost attempt
    start = perf_counter_ns()
    try:
        seed = ledger['manifest']['seed']
        receipt = backend.measure(op, seed) if action == 'measure' else asdict(backend.verify(op, action, seed))
        attempt.update(receipt=receipt, state='complete')
    except Exception as exc:
        attempt.update(state='error', error={'type': type(exc).__name__, 'detail': str(exc)})
    except BaseException:
        attempt['state'] = 'interrupted'
        raise
    finally:
        elapsed = perf_counter_ns() - start
        attempt.update(action_wall_ns=elapsed, charged_ns=elapsed, charge_basis='observed_host_wall', ended_utc=_now())
        _save(path, ledger)
    return attempt


def collect(path: Path, backend: TrustedTritonBackend, seed: int, budget_s: float) -> dict[str, Any]:
    if not math.isfinite(budget_s) or not 0 < budget_s <= 86400:
        raise ValueError('budget-s must be finite and in (0, 86400]')
    cap = int(budget_s * 1e9)
    identity = _manifest(backend, seed)
    if path.exists():
        ledger = json.loads(path.read_text(encoding='utf-8'))
        if ledger.get('manifest') != identity:
            raise ValueError('Campaign identity changed; retain the old ledger and choose a new path')
    else:
        ledger = {'manifest': identity, 'created_utc': _now(), 'budgets': [], 'attempts': []}
        path.parent.mkdir(parents=True, exist_ok=True)
    for a in ledger['attempts']:
        if a['state'] == 'running':
            a.update(state='interrupted', charge_basis='estimated_lost_reservation')
    if not ledger['budgets'] or ledger['budgets'][-1]['limit_ns'] != cap:
        ledger['budgets'].append({'utc': _now(), 'limit_ns': cap})
    _save(path, ledger)
    actions = _closed(ledger)
    charged = sum(a['charged_ns'] for a in ledger['attempts'])
    new = 0
    results = {}
    for op in OPS:
        for action in (*PROBES, 'measure'):
            if (op, action) in actions or charged >= cap:
                continue
            if action == 'measure' and not _gates(op, actions).startswith('passed_protocol:'):
                continue
            record = _run_action(path, ledger, backend, op, action, cap - charged)
            charged += record['charged_ns']
            actions[op, action] = record
            new += 1
        gates = _gates(op, actions)
        timing = actions.get((op, 'measure'))
        if timing is None:
            measured = 'withheld' if not gates.startswith('passed_protocol:') else 'not_measured'
        elif timing['state'] == 'error':
            measured = 'error'
        else:
            measured = 'complete' if timing['receipt']['speed_eligible'] else 'quarantined'
        results[op] = {'correctness': gates, 'measurement': measured}
    return {'ledger': str(path), 'new_actions': new, 'charged_ns': charged, 'soft_limit_ns': cap, 'operations': results}


def replay(path: Path, backend: TrustedTritonBackend, op: str, probe: str) -> dict[str, Any]:
    ledger = json.loads(path.read_text(encoding='utf-8'))
    seed = ledger['manifest']['seed']
    if ledger['manifest'] != _manifest(backend, seed):
        raise ValueError('Replay requires the same recorded source and environment')
    action = _closed(ledger).get((op, probe))
    if not action or action['state'] != 'complete' or probe not in PROBES:
        raise ValueError('No completed correctness observation for this cell')
    original = action['receipt']
    repeated = backend.verify(op, probe, seed)
    return {'op': op, 'probe': probe, 'seed': seed, 'status': repeated.status,
            'matched': repeated.status == original['status'] and repeated.steps == original['steps']}

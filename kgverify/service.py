"""Operator CLI for the isolated verification service. Only `serve` speaks MCP."""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import platform
import time

from .service_protocol import CONTRACTS, MAX_ARTIFACT, baseline
from .service_store import Store


@lru_cache(maxsize=1)
def _wasm():
    from .wasm_sandbox import capability
    return {**capability(), 'device': 'cpu', 'architecture': platform.machine(),
            'processor': platform.processor()}


def hardware(backend: str, config: dict) -> dict:
    if backend == 'wasm':
        return _wasm()
    if backend == 'cuda-vm':
        if not config:
            return {'available': False, 'reason': 'no_dedicated_gpu_vm_configured'}
        from .vm_sandbox import hardware as vm_hardware
        return vm_hardware(config)
    raise ValueError('unknown backend')


def work(store: Store, config: dict, once: bool):
    from .service_verify import evaluate
    import torch
    torch.set_num_threads(1)
    with store.worker_lock():
        recovered = store.recover()
        processed = 0
        while True:
            job = store.claim()
            if job:
                backend, _ = CONTRACTS[job['contract']]
                evaluate(job, store, config if backend == 'cuda-vm' else {}, hardware)
                processed += 1
            if once:
                return {'recovered': recovered, 'processed': processed}
            if job is None:
                time.sleep(0.2)


def dashboard(data: dict) -> str:
    counts = data['counts_by_state']
    rows = ['KernelGuard | verification jobs', ' '.join(f'{k}={v}' for k, v in counts.items())]
    duration = data['duration_seconds']
    rows.append(f"Observed worker wall: {duration['total']:.3f}s for {duration['count']} closed attempts"
                f" | unknown cost: {data['unknown_cost_attempts']}")
    for label, key in [('Decisions', 'counts_by_decision'), ('Errors', 'counts_by_error')]:
        if key in data:
            rows.append(label + ': ' + (', '.join(f'{k}={v}' for k, v in data[key].items()) or 'none'))
    r = data['retention']
    rows.append(f"Retention: {r['jobs']}/{r['global_limit']} job slots; {r['artifacts']} authorized artifacts")
    return '\n'.join(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', type=Path, required=True, help='operator-private local SQLite path')
    parser.add_argument('--vm-config', type=Path, help='operator-only dedicated GPU host configuration')
    cmds = parser.add_subparsers(dest='command', required=True)
    auth = cmds.add_parser('authorize', help='stage and grant exact artifact bytes to one principal')
    auth.add_argument('owner')
    auth.add_argument('contract', choices=CONTRACTS)
    source = auth.add_mutually_exclusive_group(required=True)
    source.add_argument('--file', type=Path)
    source.add_argument('--baseline', action='store_true', help='stage the built-in known-good control')
    serve = cmds.add_parser('serve', help='MCP stdio for one launcher-authenticated principal')
    serve.add_argument('--principal', required=True)
    worker = cmds.add_parser('worker', help='consume queued work; serializes device ownership')
    worker.add_argument('--once', action='store_true', help='recover, process at most one job, then exit')
    dash = cmds.add_parser('dashboard')
    dash.add_argument('--json', action='store_true')
    cmds.add_parser('inspect', help='private receipt, seed and state changes').add_argument('job_id')
    cmds.add_parser('replay', help='queue a linked attempt with the original seed').add_argument('job_id')
    args = parser.parse_args(argv)
    if os.name == 'posix':
        os.umask(0o077)
    args.db.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
    store = Store(args.db)
    config = json.loads(args.vm_config.read_text(encoding='utf-8')) if args.vm_config else {}
    if not isinstance(config, dict):
        parser.error('VM configuration must be an object')
    if args.command == 'serve':
        import anyio
        from .mcp_service import run
        anyio.run(run, store, args.principal, config)
        return 0
    if args.command == 'worker':
        result = work(store, config, args.once)
    elif args.command == 'authorize':
        if args.baseline:
            blob = baseline(args.contract)
        else:
            with args.file.open('rb') as f:
                blob = f.read(MAX_ARTIFACT + 1)
        result = {'contract': args.contract, 'artifact_sha256': store.authorize(args.owner, args.contract, blob)}
    elif args.command == 'dashboard':
        result = store.dashboard()
        if not args.json:
            print(dashboard(result))
            return 0
    elif args.command == 'inspect':
        result = store.replay(args.job_id)
    else:
        result = store.resubmit_replay(args.job_id)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

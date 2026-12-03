"""Trusted GPU experiments: python -m kgverify.gpu {info,run,replay}."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from .gpu_backend import TrustedTritonBackend, describe
from .gpu_campaign import collect, replay
from .oracle import PROBES


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('info', help='report detected capabilities; never launches a Triton kernel')
    run = sub.add_parser('run', help='collect correctness gates, then eligible paired timings')
    run.add_argument('--seed', type=int, default=1307)
    run.add_argument('--budget-s', type=float, default=90, help='cumulative soft action wall-time ceiling (not billed time)')
    replay_cmd = sub.add_parser('replay', help='replay a correctness cell; compares facts, not costs')
    replay_cmd.add_argument('operation', choices=('add', 'relu'))
    replay_cmd.add_argument('probe', choices=PROBES)
    for cmd in (run, replay_cmd):
        cmd.add_argument('--ledger', type=Path, default=Path('results/phase2/experiment.json'))
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.command == 'info':
        print(json.dumps(describe(), indent=2))
        return 0
    try:
        backend = TrustedTritonBackend()
        if args.command == 'replay':
            report = replay(args.ledger, backend, args.operation, args.probe)
            code = 0 if report['matched'] else 1
        else:
            report = collect(args.ledger, backend, args.seed, args.budget_s)
            code = 0 if all(x['measurement'] in ('complete', 'quarantined') for x in report['operations'].values()) else 1
    except (ValueError, RuntimeError, OSError) as exc:
        print(json.dumps({'status': 'error', 'error_type': type(exc).__name__, 'detail': str(exc)}), file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return code


if __name__ == '__main__':
    raise SystemExit(main())

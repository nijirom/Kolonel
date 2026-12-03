"""CLI for collecting or replaying first-party CPU observations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .campaign import collect, replay
from .fixtures import FIXTURES
from .oracle import PROBES


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest='command', required=True)
    matrix = cmds.add_parser('matrix', help='collect the complete fixture-by-probe matrix, resuming existing observations')
    matrix.add_argument('--seed', type=int, default=1307)
    single = cmds.add_parser('replay', help='regenerate one cell and compare every recorded observation except elapsed time')
    single.add_argument('fixture', choices=tuple(FIXTURES))
    single.add_argument('probe', choices=PROBES)
    for cmd in (matrix, single):
        cmd.add_argument('--db', type=Path, default=Path('results/phase1/cpu.sqlite3'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.command == 'replay':
        record = replay(args.db, args.fixture, args.probe)
        print(json.dumps(record, indent=2, allow_nan=False))
        return 0 if record['matched'] else 1
    count, decisions = collect(args.db, args.seed)
    print(json.dumps({'new_cells': count, 'database': str(args.db), 'verdicts': decisions}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

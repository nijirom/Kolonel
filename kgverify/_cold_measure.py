"""Private measurement child. Only fixed package kernels are executable."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('op', choices=('add', 'relu'))
    parser.add_argument('seed', type=int)
    parser.add_argument('receipt', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_device(0)
    from .gpu_measure import measure
    record = measure(args.op, args.seed)
    record['compile_cache_state'] = 'fresh process and empty private Triton disk cache; OS and driver caches uncontrolled'
    args.receipt.write_text(json.dumps(record, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()

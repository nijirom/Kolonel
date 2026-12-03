"""The same trusted CUDA backend is used from a local CLI or a Colab kernel."""
from __future__ import annotations

import os
import platform
import subprocess
from importlib import metadata
from typing import Any

import torch

from .engine import Observation


def describe() -> dict[str, Any]:
    distribution = 'triton-windows' if os.name == 'nt' else 'triton'
    try:
        triton_version = metadata.version(distribution)
    except metadata.PackageNotFoundError:
        triton_version = None
    gpu = None
    if torch.version.cuda and torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        try:
            driver = subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                                             text=True, stderr=subprocess.DEVNULL, timeout=5).splitlines()[0].strip()
        except (OSError, IndexError, subprocess.SubprocessError):
            driver = None
        gpu = {'name': p.name, 'sm': [p.major, p.minor], 'sm_count': p.multi_processor_count,
               'total_bytes': p.total_memory, 'driver_version': driver,
               'uuid': str(p.uuid) if getattr(p, 'uuid', None) else None}
    reasons = []
    if gpu is None:
        reasons.append('No visible NVIDIA CUDA device')
    elif gpu['sm'][0] < 8 or not gpu['driver_version']:
        reasons.append('Phase 2 requires SM 8.0+ and an identifiable NVIDIA driver')
    elif torch.cuda.device_count() != 1:
        reasons.append('Select one GPU with CUDA_VISIBLE_DEVICES before starting the process')
    if not triton_version:
        reasons.append(f'{distribution} is not installed')
    if os.environ.get('TRITON_INTERPRET', '0') != '0':
        reasons.append('Interpreter mode is not a GPU backend')
    return {'available': not reasons, 'reasons': reasons, 'trust': 'reviewed_builtin_only',
            'gpu': gpu, 'os': platform.platform(), 'cpu': platform.processor() or platform.machine(),
            'python': platform.python_version(), 'torch': str(torch.__version__), 'cuda_runtime': torch.version.cuda,
            'triton_distribution': distribution, 'triton_version': triton_version,
            'numpy': metadata.version('numpy'), 'cpu_threads': torch.get_num_threads(),
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
            'runtime_flags': {k: os.environ.get(k) for k in ('CUDA_LAUNCH_BLOCKING', 'CUDA_MODULE_LOADING',
                                                              'TRITON_ALWAYS_COMPILE', 'TRITON_DEBUG')}}


class TrustedTritonBackend:
    """Only built-in operations; missing CUDA is an error, never a CPU fallback."""

    def __init__(self) -> None:
        self.environment = describe()
        if not self.environment['available']:
            raise RuntimeError('; '.join(self.environment['reasons']))
        torch.cuda.set_device(0)

    def verify(self, op: str, probe: str, seed: int) -> Observation:
        from .gpu_verify import verify
        return verify(op, probe, seed)

    def measure(self, op: str, seed: int) -> dict[str, Any]:
        # A new process and empty private Triton cache prevent correctness probes
        # from warming this measurement's JIT specialization. Driver/OS caches may be warm.
        import json
        import sys
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / 'receipt.json'
            env = dict(os.environ, TRITON_CACHE_DIR=str(Path(tmp) / 'triton-cache'))
            result = subprocess.run([sys.executable, '-m', 'kgverify._cold_measure', op, str(seed), str(receipt)],
                                    env=env, capture_output=True, text=True, errors='replace', timeout=120)
            if result.returncode != 0:
                raise RuntimeError(f'Measurement process exited {result.returncode}: {(result.stderr or result.stdout)[-4000:]}')
            return json.loads(receipt.read_text(encoding='utf-8'))

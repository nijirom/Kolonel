"""Trusted controller: generate probes, dispatch only buffers, check facts and time IPC."""
from __future__ import annotations

import math
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path
from statistics import median

import numpy as np
import torch

from . import oracle
from .service_protocol import CONTRACTS, baseline, digest

WALL_LIMIT = {'wasm': 15, 'cuda-vm': 180}
METRIC = 'hot_synchronized_step_roundtrip_wall_ns'


def _bytes(x: torch.Tensor) -> bytes:
    flat = x.as_strided((x.untyped_storage().nbytes() // x.element_size(),), (1,), 0)
    return flat.numpy().tobytes()


def _args(xs, out):
    a = xs[0]
    b = xs[1] if len(xs) == 2 else None
    return (_bytes(a), _bytes(b) if b is not None else b'', _bytes(out), out.numel(),
            a.storage_offset(), a.stride(0), b.storage_offset() if b is not None else 0,
            b.stride(0) if b is not None else 1)


def _observed(call, args, expected):
    # No result flag, timer, dtype, shape, or allocation request from the candidate.
    before = time.perf_counter_ns()
    result = call(*args)
    elapsed = time.perf_counter_ns() - before
    if (type(result) is not tuple or len(result) != 3 or
            any(type(got) is not bytes or len(got) != len(want)
                for got, want in zip(result, args[:3], strict=True))):
        raise ValueError('invalid fixed-size backend receipt')
    a, b, out = result
    actual = np.frombuffer(out, dtype='<f4')
    mismatches = np.flatnonzero(actual != expected)
    findings = []
    if a != args[0] or b != args[1]:
        findings.append('input_mutation')
    record = {'backing_sha256_before': [digest(x) for x in args[:3]],
              'backing_sha256_after': [digest(x) for x in result],
              'view_n_offset_stride': list(args[3:]), 'roundtrip_ns': elapsed,
              'expected_sha256': digest(expected.tobytes()), 'mismatches': int(mismatches.size),
              'findings': findings}
    if mismatches.size:
        i = int(mismatches[0])
        x = float(actual[i])
        record['first_difference'] = {'index': i, 'expected': float(expected[i]),
                                      'actual': x if math.isfinite(x) else str(x)}
        findings.append('value_mismatch')
    return record


def _identity(backend, hardware):
    modules = ['service_verify.py', 'service_protocol.py', 'oracle.py',
               *(['wasm_sandbox.py', '_wasm_worker.py'] if backend == 'wasm' else ['vm_sandbox.py'])]
    root = Path(__file__).parent
    limits = {'job_wall_s': WALL_LIMIT[backend]}
    if backend == 'wasm':
        from . import _wasm_worker as wire
        limits.update(process_bytes=wire.PROCESS_BYTES, linear_memory_bytes=wire.LINEAR_BYTES,
                      fuel_per_call=wire.FUEL)
    return {'protocol_sources': {m: digest((root / m).read_bytes()) for m in modules},
            'python': sys.version.split()[0], 'torch': torch.__version__, 'numpy': np.__version__,
            'os': platform.platform(), 'machine': platform.machine(), 'processor': platform.processor(),
            'backend': backend, 'runtime': version('wasmtime') if backend == 'wasm' else 'disposable-vm',
            'hardware': hardware, 'limits': limits, 'measured_peak_device_bytes': None}


def evaluate(job, store, config, hardware):
    """Finalize exactly once outside backend context managers, *after* teardown."""
    contract, blob = job['contract'], job['blob']
    backend, op = CONTRACTS[contract]
    seed = job['seed']
    limit = WALL_LIMIT[backend]
    start = time.perf_counter_ns()
    deadline = time.monotonic() + limit
    trace = {'contract': contract, 'artifact_sha256': job['digest'], 'seed': seed, 'budget_s': limit,
             'probes': [], 'timing': {}}
    verdict = 'not_verified'
    correctness = {'decision': verdict, 'contract': contract}
    performance = {'available': False, 'reason': 'correctness_gates_not_passed'}
    state = 'error'
    stage = 'admission'
    try:
        if sys.byteorder != 'little' or digest(blob) != job['digest']:
            raise ValueError('artifact digest or ABI mismatch')
        if backend == 'wasm':
            from .wasm_sandbox import open_session
        else:
            from .vm_sandbox import open_session
        info = hardware(backend, config)
        if not info['available']:
            raise RuntimeError('backend unavailable')
        identity = _identity(backend, info)
        trace['environment'] = identity
        store.checkpoint(job['job_id'], trace)
        stage = 'candidate_session'
        with open_session(blob, deadline=deadline, config=config) as call:
            for probe in oracle.PROBES:
                stage = 'probe:' + probe
                entry = {'probe': probe, 'steps': []}
                trace['probes'].append(entry)
                for xs, out in oracle.make_steps(op, probe, seed):
                    outside = oracle.domain_error(op, xs, out)
                    if probe == 'outside_domain':
                        if outside is None:
                            raise ValueError('invalid negative domain control')
                        entry['steps'].append({'admission': 'out_of_domain', 'called': False})
                        continue
                    if outside is not None:
                        raise ValueError('oracle generated an out-of-domain input')
                    sample = _observed(call, _args(xs, out), oracle.reference(op, xs).numpy())
                    entry['steps'].append(sample)
                    if sample['findings']:
                        verdict = 'failed_contract'
                        break
                if not entry['steps']:
                    raise ValueError('empty probe')
                store.checkpoint(job['job_id'], trace)
                if verdict == 'failed_contract':
                    break
            if verdict != 'failed_contract':
                # All gates ran. Both timing sessions use identical inputs and warmup,
                # and return synchronized, checked buffers to the controller.
                stage = 'candidate_timing'
                xs, out = next(oracle.make_steps(op, 'baseline', seed ^ 1717))
                args, expected = _args(xs, out), oracle.reference(op, xs).numpy()
                records = trace['timing']['candidate'] = []
                for _ in range(6):
                    records.append(_observed(call, args, expected))
                    if records[-1]['findings']:
                        verdict = 'failed_contract'
                        break
        if verdict != 'failed_contract':
            # Candidate correctness evidence survives a later baseline/timing error.
            correctness['decision'] = 'passed_protocol:' + contract
            stage = 'baseline_timing'
            reference = baseline(contract)
            trace['baseline_sha256'] = digest(reference)
            store.checkpoint(job['job_id'], trace)
            # GPU VM sessions are sequential so a physical device is never shared.
            if hardware(backend, config) != info:
                raise RuntimeError('backend identity changed')
            with open_session(reference, deadline=deadline, config=config) as call:
                records = trace['timing']['baseline'] = []
                for _ in range(6):
                    records.append(_observed(call, args, expected))
                    if records[-1]['findings']:
                        raise RuntimeError('trusted baseline disagrees with oracle')
            if hardware(backend, config) != info:
                raise RuntimeError('backend identity changed')
            candidate_ns, baseline_ns = (median(r['roundtrip_ns'] for r in trace['timing'][k][1:])
                                         for k in ('candidate', 'baseline'))
            if min(candidate_ns, baseline_ns) <= 0:
                raise ValueError('invalid clock measurement')
            performance = {'available': True, 'metric': METRIC, 'contract': contract, 'backend': backend,
                           'dtype': 'float32', 'samples_per_implementation': 5, 'warmups': 1,
                           'candidate_median_ns': candidate_ns, 'baseline_median_ns': baseline_ns,
                           'baseline_sha256': trace['baseline_sha256'], 'kernel_speedup': None}
            verdict = 'passed_protocol:' + contract
        if time.monotonic() > deadline:
            raise TimeoutError('job budget exhausted')
        state = 'completed'
        correctness['decision'] = verdict
        if verdict == 'failed_contract':
            correctness['finding_kinds'] = sorted({f for record in
                [*(r for p in trace['probes'] for r in p['steps']), *trace['timing'].get('candidate', [])]
                for f in record.get('findings', ())})
    except Exception as exc:
        # Arbitrary compiler/worker diagnostics never enter a public report.
        trace['error'] = {'stage': stage, 'type': type(exc).__name__, 'detail': str(exc)[:512]}
        code = ('timeout' if isinstance(exc, TimeoutError) else
                'admission_error' if stage == 'admission' else
                'baseline_error' if stage == 'baseline_timing' else 'execution_error')
        correctness['error_code'] = code
        performance = {'available': False, 'reason': code}
    trace['action_wall_ns'] = time.perf_counter_ns() - start
    store.finish(job['job_id'], state, correctness, performance, trace)

"""Phase 2 measurement for already-admitted, reviewed kernels. No CPU timing fallback."""

from functools import partial
from math import isfinite
from os import environ
from statistics import median
from time import perf_counter_ns

import torch

from .oracle import domain_error, reference


LENGTH = 4095
REPETITIONS = 10  # even: each method leads exactly half the paired batches
BATCH_SIZE = 64
WARMUP_LAUNCHES = 8
_METHODS = ('triton', 'eager')
_EVENT = 'cuda_event_batch_ms'
_HOST = 'host_sync_batch_ns'


def _analysis(samples: list[dict], correctness: dict) -> dict:
    """Retain raw evidence at the caller; publish no ratio for a quarantined run."""
    flags = []
    summary = {name: {} for name in _METHODS}
    if len(samples) != REPETITIONS:
        flags.append('incomplete_pairs')
    for name in _METHODS:
        for key in (_EVENT, _HOST):
            values = [s[name][key] for s in samples]
            if not values or any(v is None or not isfinite(v) or v <= 0 for v in values):
                summary[name][key] = None
                if values:
                    flags.append(f'{name}:{key}:invalid_sample')
                continue
            center = median(values)
            mad = median(abs(v - center) for v in values)
            summary[name][key] = {'median': center, 'mad': mad, 'min': min(values), 'max': max(values)}
            if mad > 0.25 * center:
                flags.append(f'{name}:{key}:high_dispersion')
        # Events are enclosed by the synchronized host interval. Allow clock
        # uncertainty of 20 us or 10% of the host duration, whichever is larger.
        if any((event := s[name][_EVENT]) is not None and
               event * 1e6 > (host := s[name][_HOST]) + max(20_000, host * 0.1)
               for s in samples):
            flags.append(f'{name}:event_exceeds_host_interval')
    ratios = None
    if not flags and all(correctness[stage][name] is True
                         for stage in ('pre', 'post') for name in _METHODS):
        event, host = (median(s['eager'][k] / s['triton'][k] for s in samples) for k in (_EVENT, _HOST))
        # A substantial winner reversal is not a usable comparison. Small
        # differences, especially near parity, need not have the same sign.
        if min(event, host) < 1 / 1.1 and max(event, host) > 1.1:
            flags.append('host_event_winner_disagreement')
        else:
            ratios = {'cuda_event_eager_over_triton': event, 'host_sync_eager_over_triton': host}
    return {'summary': summary, 'timing_flags': flags, 'speed_eligible': ratios is not None, 'speedup': ratios}


@torch.inference_mode()
def measure(op: str, seed: int) -> dict:
    """Time host-issued batches, not isolated kernel latency or provider cost.

    The caller gates entry on full protocol admission. Exceptions indicate no
    measurement; a returned record can also be ineligible for speed credit.
    Peak stats are PyTorch allocator counters on cuda:0 (reset per hot batch).
    """
    start = perf_counter_ns()
    if op not in ('add', 'relu'):
        raise ValueError('only first-party add and relu may be measured')
    if not 0 <= seed < 2**63:
        raise ValueError('seed must be a nonnegative signed 64-bit integer')
    if (torch.version.cuda is None or not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or environ.get('TRITON_INTERPRET') == '1'):
        raise RuntimeError('measurement requires a single visible real CUDA device and native Triton')
    from .triton_kernels import launch

    rng = torch.Generator(device='cpu').manual_seed(seed)
    xs = tuple(torch.randint(-2048, 2049, (LENGTH,), generator=rng, device='cpu', dtype=torch.int32)
               .to(torch.float32).mul_(0.25) for _ in range(2 if op == 'add' else 1))
    poison = torch.full_like(xs[0], float('nan'))
    if reason := domain_error(op, xs, poison):
        raise ValueError(f'measurement case outside contract: {reason}')
    expected = reference(op, xs)
    samples = []
    correctness = {stage: dict.fromkeys(_METHODS) for stage in ('pre', 'post')}
    result = {
        'op': op, 'seed': seed, 'length': LENGTH, 'dtype': 'float32', 'device': 'cuda:0',
        'repetitions': REPETITIONS, 'batch_size': BATCH_SIZE, 'warmup_launches': WARMUP_LAUNCHES,
        'scope': 'host-issued batch throughput; not isolated launch latency or provider cost',
        'compile_cache_state': 'unknown; existing process and disk caches retained',
        'first_launch_sync_wall_ns': {}, 'warmup_sync_wall_ns': {},
        'correctness': correctness, 'samples': samples,
        'memory': {'unit': 'bytes', 'scope': 'PyTorch live CUDA allocation on device 0 only; reset peak per timed batch; baseline includes resident preallocated inputs and outputs for both methods; excludes driver/compiler and non-PyTorch allocations',
                   'methods': {}},
    }
    device = torch.device('cuda:0')
    with torch.cuda.device(device):
        # Separate resident copies prevent one path from corrupting the other.
        gpu_xs = {m: tuple(x.to(device) for x in xs) for m in _METHODS}
        outs = {m: poison.to(device) for m in _METHODS}
        eager = (partial(torch.add, *gpu_xs['eager'], out=outs['eager']) if op == 'add' else
                 partial(torch.clamp_min, gpu_xs['eager'][0], 0, out=outs['eager']))
        calls = {'triton': partial(launch, op, gpu_xs['triton'], outs['triton'], warmup=False), 'eager': eager}
        stream = torch.cuda.current_stream(device)
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        # Force lazy event creation outside the timed region.
        begin.record(stream)
        end.record(stream)
        torch.cuda.synchronize(device)
        result['setup_wall_ns'] = perf_counter_ns() - start

        stamp = perf_counter_ns()
        launch(op, gpu_xs['triton'], outs['triton'], warmup=True)
        result['compile_lookup_wall_ns'] = perf_counter_ns() - stamp
        torch.cuda.synchronize(device)

        def correct(name: str) -> bool:
            return torch.equal(outs[name].cpu(), expected) and all(
                torch.equal(got.cpu().view(torch.int32), source.view(torch.int32))
                for got, source in zip(gpu_xs[name], xs, strict=True))

        for name in _METHODS:
            stamp = perf_counter_ns()
            calls[name]()
            torch.cuda.synchronize(device)
            result['first_launch_sync_wall_ns'][name] = perf_counter_ns() - stamp
            correctness['pre'][name] = correct(name)

        if all(correctness['pre'].values()):
            for name in _METHODS:
                call = calls[name]
                stamp = perf_counter_ns()
                for _ in range(WARMUP_LAUNCHES):
                    call()
                torch.cuda.synchronize(device)
                result['warmup_sync_wall_ns'][name] = perf_counter_ns() - stamp

            for rep in range(REPETITIONS):
                order = _METHODS if rep % 2 == 0 else _METHODS[::-1]
                row = {'repetition': rep, 'order': list(order)}
                for name in order:
                    # Do not allow a prior correct result to mask a no-write
                    # batch. Clear, drain, and read allocator stats OUTSIDE timing.
                    outs[name].fill_(float('nan'))
                    torch.cuda.synchronize(device)
                    baseline = torch.cuda.memory_allocated(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    call = calls[name]
                    stamp = perf_counter_ns()
                    begin.record(stream)
                    for _ in range(BATCH_SIZE):
                        call()
                    end.record(stream)
                    torch.cuda.synchronize(device)
                    host_ns = perf_counter_ns() - stamp
                    event_ms = begin.elapsed_time(end)
                    peak = torch.cuda.max_memory_allocated(device)
                    row[name] = {_EVENT: event_ms if isfinite(event_ms) else None, _HOST: host_ns,
                                 'baseline_allocated_bytes': baseline, 'peak_allocated_bytes': peak,
                                 'peak_above_baseline_bytes': peak - baseline}
                samples.append(row)
            for name in _METHODS:
                correctness['post'][name] = correct(name)
                highest = max((s[name] for s in samples), key=lambda v: v['peak_above_baseline_bytes'])
                result['memory']['methods'][name] = {k: highest[k] for k in (
                    'baseline_allocated_bytes', 'peak_allocated_bytes', 'peak_above_baseline_bytes')}
    result.update(_analysis(samples, correctness))
    result['total_verifier_wall_ns'] = perf_counter_ns() - start
    return result

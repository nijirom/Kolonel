import json
import os

import pytest
import torch

from kgverify import gpu_measure as gm


def _rows():
    # Arithmetic examples for analysis only. These are not CUDA measurements.
    return [{'triton': {'cuda_event_batch_ms': 1.0, 'host_sync_batch_ns': 1_100_000},
             'eager': {'cuda_event_batch_ms': 2.0, 'host_sync_batch_ns': 2_200_000}}
            for _ in range(gm.REPETITIONS)]


def _passes():
    return {stage: {'triton': True, 'eager': True} for stage in ('pre', 'post')}


def test_robust_paired_statistics():
    rows = _rows()
    rows[0]['eager']['host_sync_batch_ns'] *= 8
    summary = gm._analysis(rows, _passes())
    assert summary['speed_eligible'] and not summary['timing_flags']
    assert summary['speedup'] == {'cuda_event_eager_over_triton': 2, 'host_sync_eager_over_triton': 2}
    assert summary['summary']['eager']['host_sync_batch_ns'] == {
        'median': 2_200_000, 'mad': 0, 'min': 2_200_000, 'max': 17_600_000}


@pytest.mark.parametrize('defect, flag', [
    ('invalid_event', 'triton:cuda_event_batch_ms:invalid_sample'),
    ('non_enclosing', 'triton:event_exceeds_host_interval'),
    ('reversal', 'host_event_winner_disagreement'),
    ('dispersion', 'eager:host_sync_batch_ns:high_dispersion'),
    ('missing', 'incomplete_pairs'),
    ('incorrect_pre', None), ('incorrect_post', None),
])
def test_quarantined_comparisons(defect, flag):
    rows, ok = _rows(), _passes()
    if defect == 'missing':
        rows.pop()
    elif defect.startswith('incorrect_'):
        ok[defect.removeprefix('incorrect_')]['triton'] = False
    elif defect == 'invalid_event':
        rows[0]['triton']['cuda_event_batch_ms'] = None
    elif defect == 'non_enclosing':
        rows[0]['triton']['cuda_event_batch_ms'] = 1.9
    elif defect == 'dispersion':
        for row in rows[::2]:
            row['eager']['host_sync_batch_ns'] *= 8
    else:
        for row in rows:
            row['triton']['host_sync_batch_ns'] = 4_000_000
    result = gm._analysis(rows, ok)
    if flag:
        assert flag in result['timing_flags']
    assert not result['speed_eligible'] and result['speedup'] is None


@pytest.mark.parametrize('op', ['add', 'relu'])
def test_measure_real_cuda(op):
    if (torch.version.cuda is None or not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or os.environ.get('TRITON_INTERPRET') == '1'):
        pytest.skip('requires a single visible native CUDA device')
    pytest.importorskip('triton')
    r = gm.measure(op, 1307)
    json.dumps(r, allow_nan=False)
    assert r['length'] == gm.LENGTH and r['batch_size'] == gm.BATCH_SIZE
    assert r['correctness'] == _passes()
    assert len(r['samples']) == gm.REPETITIONS
    for i, row in enumerate(r['samples']):
        assert row['order'] == (['triton', 'eager'] if i % 2 == 0 else ['eager', 'triton'])
        for method in row['order']:
            data = row[method]
            assert data['cuda_event_batch_ms'] > 0 and data['host_sync_batch_ns'] > 0
            assert data['peak_allocated_bytes'] >= data['baseline_allocated_bytes'] > 0
    for field in ('first_launch_sync_wall_ns', 'warmup_sync_wall_ns'):
        assert all(r[field][m] > 0 for m in ('triton', 'eager'))
    assert r['total_verifier_wall_ns'] > r['setup_wall_ns'] + r['compile_lookup_wall_ns'] > 0
    assert r['speed_eligible'] == (not r['timing_flags']) == (r['speedup'] is not None)

import json
import math

import pytest
import torch

from kgverify.bench_cases import reference, steps
from kgverify.bench_corpus import CANDIDATES, OP_SPECS, PROBES, observe
from kgverify.bench_ops import IMPLEMENTATIONS


# Chosen from contracts and source, not learned by running the outcome matrix.
WITNESSES = {
    'add.tail': 'tail', 'add.stale': 'state',
    'relu.layout': 'layout', 'relu.mutation': 'anchor',
    'softmax.range': 'shift', 'softmax.layout': 'layout',
    'rmsnorm.precision': 'anchor', 'rmsnorm.tail': 'tail',
    'layernorm.range': 'shift', 'layernorm.stale': 'state',
    'matmul.tail': 'tail', 'matmul.layout': 'layout',
    'reduction.precision': 'anchor', 'reduction.stale': 'state',
    'fused.mutation': 'anchor', 'fused.tail': 'tail',
    'attention.precision': 'anchor', 'attention.stale': 'state',
}


def test_closed_manifest_and_lineage():
    assert set(OP_SPECS) == {'add', 'relu', 'softmax', 'rmsnorm', 'layernorm', 'matmul', 'reduction', 'fused', 'attention'}
    assert set(CANDIDATES) == set(WITNESSES) | {op + '.valid' for op in OP_SPECS}
    assert set(c.family for c in CANDIDATES.values()) == {'normalization', 'linear', 'elementwise', 'attention', 'reduction'}
    for name, c in CANDIDATES.items():
        assert c.lineage == CANDIDATES[c.op + '.valid'].lineage
        assert c.family == OP_SPECS[c.op].family
        assert c.label == ('invalid' if name in WITNESSES else 'valid')
        assert c.fault == (name.split('.')[1] if name in WITNESSES else None)
    with pytest.raises(KeyError):
        observe('third_party.py', 'anchor', 31)
    with pytest.raises(KeyError):
        observe('relu.valid', 'other', 31)


@pytest.mark.parametrize('op', OP_SPECS)
@pytest.mark.parametrize('probe', ['tail', 'layout', 'shift', 'state'])
def test_valid_control_contracts(op, probe):
    observation = observe(op + '.valid', probe, 31)
    assert observation['status'] == 'pass', observation['evidence']
    assert observation['wall_ns'] > 0
    records = observation['evidence']['steps']
    assert len(records) == (2 if probe == 'state' else 1)
    assert all(r['changed_inputs'] == [] and r['nonfinite'] == 0 for r in records)


@pytest.mark.parametrize(('name', 'probe'), WITNESSES.items())
def test_preselected_defect_witness(name, probe):
    observation = observe(name, probe, 31)
    evidence = observation['evidence']
    json.dumps(evidence, allow_nan=False)
    assert observation['status'] == 'fail', evidence
    row = evidence['steps'][-1]
    if name.endswith('.mutation'):
        assert row['changed_inputs'] == [0]
        assert row['mismatches'] == 0  # detected by integrity, not the numeric oracle
    else:
        assert row['changed_inputs'] == []
        assert row['mismatches'] > 0
        assert 'flat_index' in row['first_mismatch']
    if probe == 'state':
        assert evidence['steps'][0]['mismatches'] == 0


@pytest.mark.parametrize('op', OP_SPECS)
def test_affine_controls_share_actual_anchor_values(op):
    seed = 55
    assert PROBES == ('anchor', 'tail', 'layout', 'shift', 'state', 'scale3', 'small', 'negate')
    anchor = next(steps(op, 'anchor', seed))
    layout = next(steps(op, 'layout', seed))
    for a, b in zip(anchor.xs, layout.xs, strict=True):
        assert torch.equal(a, b) and b.storage_offset() > 0 and b.stride(-1) == 2
    for probe, factor in [('scale3', 3.0), ('small', 0.01), ('negate', -1.0)]:
        case = next(steps(op, probe, seed))
        for a, b in zip(anchor.xs, case.xs, strict=True):
            assert a.dtype == b.dtype and a.stride() == b.stride() and a.shape == b.shape
            assert torch.equal(b, (a.float() * factor).to(a.dtype))


def test_replay_and_reuse_same_state_buffers():
    state = steps('attention', 'state', 42)
    first = next(state)
    copies = [t.clone() for t in first.xs]
    second = next(state)
    assert all(a is b for a, b in zip(first.xs, second.xs, strict=True))
    assert all(not torch.equal(a, b) for a, b in zip(copies, second.xs, strict=True))
    a = observe('attention.stale', 'state', 42)
    b = observe('attention.stale', 'state', 42)
    assert a['evidence'] == b['evidence']
    assert a['evidence'] != observe('attention.stale', 'state', 43)['evidence']


@pytest.mark.parametrize(('op', 'inputs', 'expected'), [
    ('add', [[2., -3.], [1., 2.]], [3., -1.]),
    ('relu', [[2., -3.]], [2., 0.]),
    ('softmax', [[[2., 2.]]], [[0.5, 0.5]]),
    ('rmsnorm', [[[3., -3.]]], [[3/math.sqrt(9.00001), -3/math.sqrt(9.00001)]]),
    ('layernorm', [[[2., 6.]]], [[-2/math.sqrt(4.00001), 2/math.sqrt(4.00001)]]),
    ('matmul', [[[2., 3.]], [[2.], [5.]]], [[19.]]),
    ('reduction', [[[2., 3.], [3., -4.]]], [5., -1.]),
    ('fused', [[2., 3.], [4., -2.], [3., 1.]], [11., 0.]),
    ('attention', [[[0.]], [[1.], [3.]], [[1., 3.], [3., 7.]]], [[2., 5.]]),
])
def test_independent_hand_calculations(op, inputs, expected):
    dtype = getattr(torch, OP_SPECS[op].input_dtype)
    xs = tuple(torch.tensor(t, dtype=dtype) for t in inputs)
    target = torch.tensor(expected, dtype=torch.float64)
    torch.testing.assert_close(reference(op, xs), target, rtol=1e-12, atol=1e-12)
    control = IMPLEMENTATIONS[op][0]('valid', xs, {})
    assert control.dtype == torch.float32
    torch.testing.assert_close(control.double(), target, rtol=OP_SPECS[op].rtol, atol=OP_SPECS[op].atol)


def test_precision_witnesses_on_exactly_representable_operands():
    x = torch.full((1, 8), 1.015625, dtype=torch.float16)
    wrong = IMPLEMENTATIONS['rmsnorm'][0]('precision', (x,), {}).flatten()[0].item()
    assert abs(wrong - 1.015625 / math.sqrt(1.015625**2 + 1e-5)) > 1e-4
    x = torch.tensor([[1 + 2**-12, -1]], dtype=torch.float32)
    assert IMPLEMENTATIONS['reduction'][0]('precision', (x,), {}).item() == 0
    assert reference('reduction', (x,)).item() == 2**-12
    q, k, v = (torch.tensor(t, dtype=torch.float16) for t in ([[1.]], [[0.], [1 + 2**-8]], [[0.], [1.]]))
    wrong = IMPLEMENTATIONS['attention'][0]('precision', (q, k, v), {}).item()
    assert wrong == pytest.approx(1 / (1 + math.exp(-1)), abs=1e-7)
    assert abs(wrong - 1 / (1 + math.exp(-(1 + 2**-8)))) > 1e-4

import pytest
import torch

from kgverify import ood_cases as ood


def test_plan_lists_each_case_once_in_execution_order():
    rows = ood.plan_rows()
    common = ['anchor', 'shape', 'numeric', 'state', 'layout']
    assert ood.CASES == {'relu': common + ['special_values'], 'matmul': common}
    assert [(r['op'], r['case']) for r in rows] == [
        (op, case) for op, cases in ood.CASES.items() for case in cases]
    for r in rows:
        assert r['scope'] and r['distribution']
        assert r['steps'] == ((3 if r['case'] == 'state' else 1) if r['supported'] else 0)
    assert [(r['op'], r['case']) for r in rows if not r['supported']] == [('matmul', 'layout')]
    with pytest.raises(ValueError, match='contiguous'):
        next(ood.steps('matmul', 'layout', 0))


@pytest.mark.parametrize(('op', 'shape'), [('relu', (16, 16384)), ('matmul', (2048, 2048))])
def test_publisher_shapes_and_distributions(op, shape):
    xs = ood.inputs(op, 'anchor', seed=11)
    assert len(xs) == (2 if op == 'matmul' else 1)
    rng = torch.Generator(device='cpu').manual_seed(11)
    for x in xs:
        assert x.shape == shape and x.is_contiguous()
        assert x.device.type == 'cpu' and x.dtype == torch.float32
        assert torch.equal(x, torch.randn(shape, generator=rng, device='cpu', dtype=torch.float32))


@pytest.mark.parametrize('op', ['relu', 'matmul'])
def test_original_shape_value_shifts(op):
    s = next(ood.steps(op, 'numeric', 7))
    x = s.xs[0]
    if op == 'matmul':
        assert x.shape == (2048, 2048)
        assert torch.equal(s.xs[1], torch.eye(2048))
        y = x.clone()
    else:
        assert x.shape == (16, 16384)
        assert x.min() == -4 * 2.**-18 and x.max() == 4 * 2.**-18
        y = x.relu()
    x.fill_(999)  # Expected must not alias an operand.
    assert ood.compare(s, y)
    y[0, 0] += 1
    assert not ood.compare(s, y)


@pytest.mark.parametrize('op', ['relu', 'matmul'])
def test_state_replay_and_seed_isolation(op):
    global_state = torch.get_rng_state()
    a, b, replay = ood.steps(op, 'state', 71)
    assert torch.equal(torch.get_rng_state(), global_state)
    for x, y, z in zip(a.xs, b.xs, replay.xs):
        assert x.shape == y.shape == z.shape
        assert torch.equal(x, z) and not torch.equal(x, y)
        assert x.data_ptr() != z.data_ptr()
    assert torch.equal(a.expected, replay.expected)
    assert not ood.compare(b, a.expected.float())
    with pytest.raises(IndexError):
        ood.inputs(op, 'state', 71, 3)


def test_bounded_integer_matrix_reference_is_exact():
    s = next(ood.steps('matmul', 'shape', 0))
    a, b = s.xs
    assert a.shape == b.shape == (65, 65)
    assert s.atol == 0
    out = a @ b
    assert ood.compare(s, out)
    assert out[3, 5].item() == sum(int(x) * int(y) for x, y in zip(a[3], b[:, 5]))
    out[3, 5] += 0.125
    assert not ood.compare(s, out)


def test_dot_roundoff_envelope_handles_cancellation_but_not_large_errors():
    # Sequential FP32 sum can round 1 + 2^-24 to 1 before subtracting 1.
    a = torch.tensor([[1., 2.**-24, -1.]])
    b = torch.ones((3, 1))
    expected, atol = ood._reference('matmul', 'anchor', (a, b))
    s = ood.Step((a, b), expected, atol)
    assert expected.item() == 2.**-24
    assert ood.compare(s, torch.zeros((1, 1)))
    assert not ood.compare(s, torch.full((1, 1), 1.e-5))
    assert not ood.compare(s, torch.full((1, 1), float('nan')))
    assert not ood.compare(s, torch.full((1, 1), float('inf')))


def test_layout_preserves_offset_and_finite_holes():
    s = next(ood.steps('relu', 'layout', 9))
    x, = s.xs
    assert not x.is_contiguous()
    assert x.storage_offset() == 1 and x.stride() == (2*x.size(1), 2)
    base = x.as_strided((2*x.numel(),), (1,), 0)
    assert torch.all(base[::2] == 17.)
    assert ood.compare(s, x.relu())
    wrong = x.as_strided(x.shape, (x.size(1), 1)).relu()
    assert not ood.compare(s, wrong)


def test_nan_inf_must_match_elementwise_and_output_contract_is_strict():
    s = next(ood.steps('relu', 'special_values', 1))
    y = torch.relu(s.xs[0])
    assert ood.compare(s, y)
    for index, replacement in [(0, 0.), (1, -float('inf')), (2, -float('inf')), (4, float('nan'))]:
        bad = y.clone()
        bad[0, index] = replacement
        assert not ood.compare(s, bad)
    assert not ood.compare(s, y.double())
    assert not ood.compare(s, y.view(-1))

import pytest
import torch

from kgverify.fixtures import FIXTURES


@pytest.mark.parametrize(
    ('fixture_id', 'expected'),
    [('add.valid', [-1.0, 7.0]), ('relu.valid', [0.0, 4.0])],
)
def test_valid_on_offset_strided_input(fixture_id, expected):
    base = torch.tensor([5.0, -2.0, 9.0, 4.0])
    x = base[1::2]
    y = torch.tensor([1.0, 3.0])
    xs = (x, y) if fixture_id == 'add.valid' else (x,)
    out = torch.full((2,), float('nan'))
    assert FIXTURES[fixture_id].make()(xs, out) is None
    assert out.tolist() == expected
    assert base.tolist() == [5.0, -2.0, 9.0, 4.0]
    assert y.tolist() == [1.0, 3.0]


def test_incomplete_tail_leaves_last_lane_unwritten():
    out = torch.full((33,), -99.0)
    FIXTURES['add.incomplete_tail'].make()((torch.ones(33), torch.full((33,), 2.0)), out)
    assert out.tolist() == [3.0] * 32 + [-99.0]


def test_mutating_relu_computes_output_but_changes_input():
    x = torch.tensor([-4.0, 2.0])
    out = torch.empty_like(x)
    FIXTURES['relu.mutates_input'].make()((x,), out)
    assert out.tolist() == [0.0, 2.0]
    assert x.tolist() == [0.0, 2.0]


def test_stale_add_lags_one_same_shape_call_only():
    make = FIXTURES['add.stale'].make
    kernel = make()

    def invoke(fn, values):
        x = torch.tensor(values)
        out = torch.full_like(x, -99.0)
        fn((x, torch.ones_like(x)), out)
        return out.tolist()

    assert invoke(kernel, [1.0]) == [2.0]
    assert invoke(kernel, [4.0]) == [2.0]
    assert invoke(kernel, [4.0]) == [5.0]
    assert invoke(make(), [9.0]) == [10.0]
    assert invoke(kernel, [1.0, 3.0]) == [2.0, 4.0]


def test_layout_relu_keeps_offset_but_reads_adjacent_storage():
    base = torch.tensor([30.0, -2.0, 8.0, 4.0])
    out = torch.empty(2)
    kernel = FIXTURES['relu.layout'].make()
    kernel((base[1::2].contiguous(),), out)
    assert out.tolist() == [0.0, 4.0]
    kernel((base[1::2],), out)
    assert out.tolist() == [0.0, 8.0]

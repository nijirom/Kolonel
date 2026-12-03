import pytest
import torch

from kgverify.oracle import PROBES, domain_error, make_steps, reference


def fresh(n):
    return torch.zeros(n, dtype=torch.float32, device="cpu")


@pytest.mark.parametrize("n", [1, 4096])
def test_domain_boundaries_are_inclusive_and_prefill_is_unrestricted(n):
    # Unused storage (including nonfinite gaps) is not a logical input.
    base = torch.full((2 * n + 1,), float("nan"), dtype=torch.float32, device="cpu")
    x = base[1::2].fill_(-1024)
    y = fresh(n).fill_(1024)
    out = fresh(n + 1)[1:].fill_(float("inf"))
    assert domain_error("add", (x, y), out) is None


@pytest.mark.parametrize("n", [0, 4097])
def test_domain_length_rejections(n):
    assert domain_error("relu", (fresh(n),), fresh(n)) is not None


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), 1024.01, -1024.01])
def test_domain_value_rejections(bad):
    assert domain_error("relu", (fresh(1).fill_(bad),), fresh(1)) is not None


def test_domain_rejects_wrong_abi():
    x = fresh(3)
    assert domain_error("abs", (x,), fresh(3))
    assert domain_error("add", (x,), fresh(3))
    assert domain_error("relu", [x], fresh(3))
    assert domain_error("relu", (x.double(),), fresh(3))
    assert domain_error("relu", (x,), fresh(3).double())
    assert domain_error("relu", (x.to("meta"),), fresh(3))
    assert domain_error("relu", (x,), x.to("meta"))
    assert domain_error("relu", (x.to_sparse(),), fresh(3))
    assert domain_error("relu", (x[0],), fresh(1))
    assert domain_error("relu", (x.view(1, 3),), fresh(3))
    assert domain_error("relu", (x,), fresh(2))
    assert domain_error("add", (x, fresh(1)), fresh(3))
    assert domain_error("relu", (x[:1].expand(3),), fresh(3))
    assert domain_error("relu", (x,), fresh(6)[::2])


def test_disjoint_views_of_one_storage_are_still_rejected():
    base = fresh(8)
    lo, hi = base[:4], base[4:]
    assert domain_error("add", (lo, hi), fresh(4))
    assert domain_error("add", (fresh(4), lo), hi)
    assert domain_error("relu", (lo,), hi)


def test_overlapping_independent_storage_wrappers_are_rejected():
    buf = bytearray(16)
    a = torch.frombuffer(buf, dtype=torch.float32, count=2)
    b = torch.frombuffer(buf, dtype=torch.float32, count=2, offset=4)
    assert a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr()
    assert domain_error("add", (a, b), fresh(2))


def test_reference_rounding_ties_and_snapshot_independence():
    # Halfway from 1 to its next FP32 neighbor: nearest-even rounds down.
    # Halfway from that odd neighbor to the next even neighbor: rounds up.
    x = torch.tensor([1, 1 + 2**-23, -4, -0.0], dtype=torch.float32, device="cpu")
    y = torch.tensor([2**-24, 2**-24, 4, 0], dtype=torch.float32, device="cpu")
    summed = reference("add", (x, y))
    relu = reference("relu", (x,))
    x.fill_(18)
    assert summed.dtype == relu.dtype == torch.float32
    assert summed.device.type == relu.device.type == "cpu"
    assert summed.tolist() == [1, 1 + 2**-22, 0, 0]
    assert relu.tolist() == [1, 1 + 2**-23, 0, 0]


_COUNTS = {"baseline": 1, "tail": 2, "layout": 1, "state": 3, "metamorphic": 2, "outside_domain": 1}


@pytest.mark.parametrize("op", ["add", "relu"])
def test_probe_order_domain_counts_and_replay_without_global_rng(op):
    assert PROBES == tuple(_COUNTS)
    before = torch.random.get_rng_state()
    for probe, count in _COUNTS.items():
        def capture(seed):
            rows = []
            for xs, out in make_steps(op, probe, seed):
                assert (domain_error(op, xs, out) is None) == (probe != "outside_domain")
                rows.append([(x.stride(), x.storage_offset(), x.dtype, x.view(torch.int32).tolist()
                              if x.dtype == torch.float32 and x.is_contiguous() else x.tolist())
                             for x in (*xs, out)])
            return rows

        replay = capture(53)
        assert len(replay) == count and replay == capture(53)
        assert replay != capture(54)
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("op", ["add", "relu"])
def test_baseline_tail_and_layout_construction(op):
    xs, _ = next(make_steps(op, "baseline", 0))
    assert all(x.is_contiguous() and x.numel() == 32 for x in xs)
    assert xs[0].min() < 0 < xs[0].max()

    steps = make_steps(op, "tail", 0)
    xs, out = next(steps)
    values = [x.clone() for x in xs]
    assert out.numel() % 32 and (out.abs() > 2048).all()
    first = out[0].item()
    xs[0].zero_()
    out.zero_()
    xs, out = next(steps)
    assert all(torch.equal(x, v) for x, v in zip(xs, values))
    assert (out.abs() > 2048).all() and (out != first).all()

    xs, _ = next(make_steps(op, "layout", 0))
    for x in xs:
        assert x.stride(0) > 1 and x.storage_offset() > 0
        misread = x.as_strided(x.shape, (1,))
        assert not torch.equal(x.clamp_min(0), misread.clamp_min(0))


@pytest.mark.parametrize("op", ["add", "relu"])
def test_state_reuses_addresses_with_distinct_b_and_restores_a(op):
    addresses, expected, inputs = [], [], []
    for xs, out in make_steps(op, "state", 123):
        addresses.append(tuple(x.data_ptr() for x in (*xs, out)))
        expected.append(reference(op, xs))
        inputs.append([x.clone() for x in xs])
        assert out.isnan().all()
        for x in xs:
            x.zero_()
        xs[0].unsqueeze_(0)  # metadata changes cannot corrupt the next step
        out.fill_(73)
    assert addresses[0] == addresses[1] == addresses[2]
    assert not torch.equal(expected[0], expected[1])
    assert torch.equal(expected[0], expected[2])
    assert all(torch.equal(a, repeated) for a, repeated in zip(inputs[0], inputs[2]))


@pytest.mark.parametrize("op", ["add", "relu"])
def test_metamorphic_pair_uses_pristine_inputs(op):
    steps = make_steps(op, "metamorphic", -17)
    xs, _ = next(steps)
    expected = reference(op, xs)
    transformed = [x.clone() for x in reversed(xs)] if op == "add" else [expected]
    for x in xs:
        x.zero_()
    ys, _ = next(steps)
    assert all(torch.equal(y, t) for y, t in zip(ys, transformed))
    assert torch.equal(reference(op, ys), expected)


@pytest.mark.parametrize(("op", "probe"), [("abs", "baseline"), ("relu", "missing")])
def test_unknown_requests_are_not_silently_generated(op, probe):
    with pytest.raises(ValueError):
        next(make_steps(op, probe, 0))

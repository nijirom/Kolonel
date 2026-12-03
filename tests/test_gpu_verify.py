from __future__ import annotations

from importlib.util import find_spec

import pytest
import torch

from kgverify import gpu_verify
from kgverify.engine import _digest
from kgverify.oracle import make_steps, reference


@pytest.fixture
def kernels():
    if torch.version.cuda is None or not torch.cuda.is_available() or find_spec('triton') is None:
        pytest.skip('requires CUDA PyTorch, an NVIDIA GPU and Triton')
    if torch.cuda.get_device_capability(0)[0] < 8:
        pytest.skip('Triton 3.3 NVIDIA backend requires compute capability >= 8.0')
    from kgverify import triton_kernels
    return triton_kernels


@pytest.mark.parametrize('op', ('add', 'relu'))
def test_negative_control_does_not_allocate(op, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail('negative control reached device setup')
    monkeypatch.setattr(gpu_verify, '_copy_views', unexpected)
    result = gpu_verify.verify(op, 'outside_domain', 123)
    assert result.fixture == f'triton.{op}' and result.status == 'out_of_domain'
    assert len(result.steps) == 1 and result.steps[0]['called'] is False
    assert result.steps[0]['domain_error'] == 'expected strided float32'


@pytest.mark.parametrize('op', ('add', 'relu'))
@pytest.mark.parametrize('probe', ('baseline', 'tail', 'layout', 'state', 'metamorphic'))
def test_gpu_witnesses(op, probe, kernels, monkeypatch):
    addresses = []
    launch = kernels.launch

    def observed(operation, xs, out):
        addresses.append(tuple(x.data_ptr() for x in (*xs, out)))
        if probe == 'layout':
            for x in xs:
                assert x.stride() == (3,) and x.storage_offset() == 2
                backing = x.as_strided((3 * x.numel() + 2,), (1,), 0).cpu()
                assert (backing[0::3] == 1000.).all() and (backing[1::3] == 1000.).all()
        return launch(operation, xs, out)

    monkeypatch.setattr(kernels, 'launch', observed)
    result = gpu_verify.verify(op, probe, 1307)
    assert result.status == 'pass', result.steps
    assert result.fixture == 'triton.' + op and result.wall_ns > 0
    for (xs, out), step in zip(make_steps(op, probe, 1307), result.steps, strict=True):
        assert step['called'] and step['findings'] == []
        assert step['inputs'] == step['inputs_after']
        assert [s['sha256'] for s in step['inputs']] == [_digest(x) for x in xs]
        assert all(s['device'] == 'cuda:0' for s in step['inputs'])
        assert step['out_before']['sha256'] == _digest(out)
        assert step['mismatch_count'] == step['nonfinite_count'] == 0
        # Numerical zero signs are equivalent under the output contract.
        assert step['max_abs_finite_error'] == 0.
    if probe == 'state':
        assert len(addresses) == 3 and addresses[0] == addresses[1] == addresses[2]
        a, b, again = result.steps
        assert a['inputs'] == again['inputs'] != b['inputs']
        assert a['output_sha256'] == again['output_sha256'] != b['output_sha256']


@pytest.mark.parametrize('op', ('add', 'relu'))
def test_compile_only_and_masked_store(op, kernels):
    # Give each operand a different offset/stride; guard the output on both sides.
    base = torch.arange(-64., 192., device='cuda:0', dtype=torch.float32)
    xs = (base[3:73:2],)
    if op == 'add':
        xs += (base.neg()[1:106:3],)
    full = torch.full((80,), -999., device='cuda:0', dtype=torch.float32)
    out = full[1:36]
    kernels.launch(op, xs, out, warmup=True)
    assert (full.cpu() == -999.).all()
    expected = reference(op, tuple(x.cpu() for x in xs))
    kernels.launch(op, xs, out)
    actual = full.cpu()
    assert torch.equal(actual[1:36], expected)
    assert actual[0] == -999. and (actual[36:] == -999.).all()


def test_gpu_detects_corruption_against_pristine_oracle(kernels, monkeypatch):
    launch = kernels.launch
    calls = 0

    def corrupt(op, xs, out):
        nonlocal calls
        launch(op, xs, out)
        calls += 1
        if calls == 2:
            # Preserve output agreement with a *post*-call reference at this
            # element. Only an independent pre-call oracle sees the mismatch.
            xs[0][0].add_(1.)
            out[0].add_(1.)

    monkeypatch.setattr(kernels, 'launch', corrupt)
    result = gpu_verify.verify('add', 'metamorphic', 1)
    assert result.status == 'fail'
    first, second = result.steps
    assert first['findings'] == [] and second['mismatch_count'] == 1
    assert {f['kind'] for f in second['findings']} == {'input_changed', 'value_mismatch', 'relation_violated'}
    assert second['inputs_after'][0]['sha256'] != second['inputs'][0]['sha256']


def test_gpu_reports_abi_changes(kernels, monkeypatch):
    launch = kernels.launch

    def bad_abi(op, xs, out):
        launch(op, xs, out)
        xs[0].unsqueeze_(0)
        return out.unsqueeze_(0)

    monkeypatch.setattr(kernels, 'launch', bad_abi)
    result = gpu_verify.verify('relu', 'baseline', 1)
    assert result.status == 'fail'
    assert {f['kind'] for f in result.steps[0]['findings']} == {
        'input_metadata_changed', 'output_abi_changed', 'unexpected_return'}
    assert 'mismatch_count' not in result.steps[0]

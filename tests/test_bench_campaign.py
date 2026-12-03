from __future__ import annotations

from dataclasses import asdict
from importlib.util import find_spec

import pytest
import torch

from kgverify import bench_corpus, bench_native
from kgverify.bench_report import summarize
from kgverify.bench_splits import panels


def test_holdouts_exclude_siblings_and_unseen_categories() -> None:
    cs = {k: asdict(c) for k, c in bench_corpus.CANDIDATES.items()}
    splits = panels(cs, 'cpu')
    for split in splits.values():
        assert {cs[k]['lineage'] for k in split['train']}.isdisjoint(cs[k]['lineage'] for k in split['test'])
        assert {cs[k]['label'] for k in split['test']} == {'valid', 'invalid'}
    fault = splits['unseen_fault']
    assert not any(cs[k]['fault'] == 'stale' for k in fault['train'])
    assert all(cs[k]['label'] == 'valid' or cs[k]['fault'] == 'stale' for k in fault['test'])
    family = splits['unseen_family']
    assert not {cs[k]['family'] for k in family['train']} & {cs[k]['family'] for k in family['test']}


def test_screens_and_abstentions_do_not_count_as_correct_acceptance() -> None:
    rows = [{'decision': d, 'label': l, 'fault': f, 'cost_ns': ns, 'tests': ['anchor'], 'budget_ns': 9}
            for d, l, f, ns in [('screen_pass', 'invalid', 'tail', 10), ('not_verified', 'valid', None, 4),
                                ('fail', 'invalid', 'stale', 3), ('passed_protocol', 'valid', None, 2)]]
    stats = summarize(rows)
    assert stats['detection_rate'] == stats['invalid_screen_pass_rate'] == stats['valid_final_accept_rate'] == 0.5
    assert stats['false_accept_rate_final'] == stats['false_reject_rate'] == 0
    assert stats['by_fault']['tail'] == {'detected': 0, 'invalid': 1}
    assert stats['budget_overruns'] == 1 and stats['cost_ns_per_detected'] == 19
    assert summarize(rows[:1])['cost_ns_per_detected'] is None


@pytest.mark.parametrize(('candidate', 'probe'), [('triton.add.drops_tail', 'tail'), ('triton.relu.packed_input', 'layout')])
def test_native_defect_is_scoped_to_contract_witness(candidate: str, probe: str) -> None:
    if not torch.cuda.is_available() or torch.version.cuda is None or find_spec('triton') is None or torch.cuda.get_device_capability(0)[0] < 8:
        pytest.skip('native CUDA/Triton required')
    assert bench_native.observe(candidate, 'anchor', 13)['status'] == 'pass'
    obs = bench_native.observe(candidate, probe, 13)
    assert obs['status'] == 'fail'
    assert obs['evidence']['steps'][0]['findings'][0]['kind'] == 'value_mismatch'

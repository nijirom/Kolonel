"""Offline unit tests for Phase 7 oracles, Tier 0-3 probes, cascades, and statistical estimators."""
from __future__ import annotations

import math
import torch
import pytest

from kgverify.phase7.cascades import (
    FAIL_VERDICTS_WITH_STABILITY,
    adaptive_calibration_diagnostic,
    fit_cost_aware_static,
    replay_cascade,
)
from kgverify.phase7.contracts import compare_outputs, cpu_fp64_reference
from kgverify.phase7.controls import build_control_records
from kgverify.phase7.launcher import eval_int_expr
from kgverify.phase7.probes import build_probe_plan
from kgverify.phase7.schema import ALL_PROBES, InputContract
from kgverify.phase7.stats import (
    clopper_pearson_ci,
    cohens_kappa_and_mcnemar,
    lineage_bootstrap_ci,
    one_sided_upper_bound_zero_events,
)


def test_safe_expr_evaluator_blocks_arbitrary_code():
    env = {"M": 65, "N": 33, "K": 129, "numel": 1000}
    assert eval_int_expr("cdiv(M, 16)", env) == 5
    assert eval_int_expr("min(cdiv(numel, 256), 576)", env) == 4
    assert eval_int_expr("next_pow2(33)", env) == 64
    with pytest.raises(ValueError):
        eval_int_expr("__import__('os').system('ls')", env)


def test_all_probes_generate_for_every_operator_family_control():
    controls = [c for c in build_control_records() if c.language == "pytorch_control"]
    assert len(controls) == 6
    for rec in controls:
        for pid in ALL_PROBES:
            plan = build_probe_plan(rec, pid, 4181)
            assert plan.probe_id == pid
            if plan.supported:
                steps = list(plan.iter_steps())
                assert len(steps) >= 1
                for step in steps:
                    assert step.expected.device.type == "cpu"
                    assert step.expected.dtype == torch.float64


def test_contract_gating_marks_unsupported_instead_of_failure():
    ctrl = [c for c in build_control_records() if c.candidate_id == "ctrl.cuda.matmul.matmul_sq"][0]
    # Wrapper explicitly enforces contiguous inputs -> layout probe must be unsupported!
    plan = build_probe_plan(ctrl, "t2_noncontiguous_layout", 4181)
    assert not plan.supported
    assert plan.scope == "unsupported"

    # Hardcoded-shape contract -> shape generalization must be unsupported!
    fixed_contract = InputContract(**{**ctrl.contract.__dict__, "shape_policy": "fixed_hardcoded"})
    fixed_rec = type(ctrl)(**{**ctrl.__dict__, "contract": fixed_contract})
    plan_sh = build_probe_plan(fixed_rec, "t1_shape_generalization", 4181)
    assert not plan_sh.supported
    assert plan_sh.scope == "unsupported"


def test_nan_and_inf_exact_oracle_semantics():
    x = torch.tensor([math.nan, math.inf, -math.inf, -2.0, 0.0, 3.0], dtype=torch.float32)
    exp, atol, rtol = cpu_fp64_reference("relu", (x,))
    good = torch.tensor([math.nan, math.inf, 0.0, 0.0, 0.0, 3.0], dtype=torch.float32)
    bad_nan_zero = torch.tensor([0.0, math.inf, 0.0, 0.0, 0.0, 3.0], dtype=torch.float32)
    bad_inf_sign = torch.tensor([math.nan, -math.inf, 0.0, 0.0, 0.0, 3.0], dtype=torch.float32)
    assert compare_outputs(exp, good, atol, rtol)["passed"]
    assert not compare_outputs(exp, bad_nan_zero, atol, rtol)["passed"]
    assert not compare_outputs(exp, bad_inf_sign, atol, rtol)["passed"]


def test_chunked_compare_outputs_bit_identical():
    ref = torch.tensor([1.0, math.nan, math.inf, -math.inf, 2.5, 3.0, -4.0, 5.0, 0.0], dtype=torch.float64)
    act = torch.tensor([1.0, math.nan, math.inf, math.inf, 2.5, 3.5, -4.0, 5.0, 0.0], dtype=torch.float32)
    atol_t = torch.full_like(ref, 1e-4)
    assert compare_outputs(ref, act, atol_t, 1e-4, _chunk_elems=100) == compare_outputs(ref, act, atol_t, 1e-4, _chunk_elems=2)
    # All-finite fast path
    rf = torch.tensor([1.0, 2.0, 3.0, -4.0, 5.0], dtype=torch.float64)
    af = torch.tensor([1.0, 2.0, 3.01, -4.0, 5.0], dtype=torch.float32)
    assert compare_outputs(rf, af, 1e-4, 0.0, _chunk_elems=100) == compare_outputs(rf, af, 1e-4, 0.0, _chunk_elems=2)


def test_cascade_fit_replay_and_adaptive_diagnostic():
    # Two calibration rows: one fails t1_shape_generalization cheaply, one passes all
    cal = [
        {
            "cells": {
                "t0_anchor": {"verdict": "passed_tested_protocol", "wall_ns": 100, "tier0_upstream_passed": True, "max_abs_finite_error": 1e-7},
                "t1_shape_generalization": {"verdict": "confirmed_in_contract_failure", "wall_ns": 50},
                "t2_noncontiguous_layout": {"verdict": "passed_tested_protocol", "wall_ns": 200},
            }
        },
        {
            "cells": {
                "t0_anchor": {"verdict": "passed_tested_protocol", "wall_ns": 100, "tier0_upstream_passed": True, "max_abs_finite_error": 1e-7},
                "t1_shape_generalization": {"verdict": "passed_tested_protocol", "wall_ns": 50},
                "t2_noncontiguous_layout": {"verdict": "passed_tested_protocol", "wall_ns": 200},
            }
        },
    ]
    probes = ("t0_anchor", "t2_noncontiguous_layout", "t1_shape_generalization")
    model = fit_cost_aware_static(cal, probes=probes)
    assert model["cost_aware_order"][:2] == ["t0_anchor", "t1_shape_generalization"]

    r_static = replay_cascade("cost_aware_static", cal[0]["cells"], model=model, probes=probes)
    r_exh = replay_cascade("exhaustive", cal[0]["cells"], model=model, probes=probes)
    assert r_static["decision"] == "detected_failure"
    assert r_static["wall_ns"] == 150 < r_exh["wall_ns"] == 350

    diag = adaptive_calibration_diagnostic(cal)
    assert not diag["supports_adaptive_scheduling"]


def test_statistical_estimators_and_cross_hw_agreement():
    lo, hi = clopper_pearson_ci(0, 12)
    assert lo == 0.0 and 0.20 < hi < 0.30
    assert abs(one_sided_upper_bound_zero_events(30) - 0.095) < 0.002

    boot = lineage_bootstrap_ci({"L1": [1.0], "L2": [0.0], "L3": [1.0], "L4": [1.0]}, n_resamples=500)
    assert boot["point"] == 0.75 and boot["n_lineages"] == 4

    va = {"c1": "passed_tested_protocol", "c2": "confirmed_in_contract_failure", "c3": "passed_tested_protocol"}
    vb = {"c1": "passed_tested_protocol", "c2": "confirmed_in_contract_failure", "c3": "confirmed_in_contract_failure"}
    ag = cohens_kappa_and_mcnemar(va, vb)
    assert ag["n_common"] == 3
    assert ag["exact_agreement"]["k"] == 2
    assert ag["mcnemar_exact_p"] == 1.0

"""Unit tests for cross-hardware 5-class transfer analyzer and out-of-sample evaluation helpers."""
from __future__ import annotations

from kgverify.phase7.cross_hw_report import classify_hardware_transfer


def test_classify_hardware_transfer_all_five_classes():
    sum_a = {
        "environment": {"gpu": {"name": "RTX 3050"}},
        "candidates": {
            "c_pass": {"overall_verdict": "passed_tested_protocol", "failed_probes": []},
            "c_hw_indep": {"overall_verdict": "confirmed_in_contract_failure", "failed_probes": ["t1_shape_generalization"]},
            "c_compiler": {"overall_verdict": "compilation_failure", "failed_probes": ["t0_anchor"]},
            "c_hw_spec": {"overall_verdict": "passed_tested_protocol", "failed_probes": []},
            "c_unsup": {"overall_verdict": "execution_failure", "failed_probes": ["t0_anchor"]},
        },
    }
    sum_b = {
        "environment": {"gpu": {"name": "NVIDIA L4"}},
        "candidates": {
            "c_pass": {"overall_verdict": "passed_tested_protocol", "failed_probes": []},
            "c_hw_indep": {"overall_verdict": "confirmed_in_contract_failure", "failed_probes": ["t1_shape_generalization"]},
            "c_compiler": {"overall_verdict": "passed_tested_protocol", "failed_probes": []},
            "c_hw_spec": {"overall_verdict": "confirmed_in_contract_failure", "failed_probes": ["t2_tile_block_boundaries"]},
            "c_unsup": {"overall_verdict": "passed_tested_protocol", "failed_probes": []},
        },
    }
    rc_a = {("c_unsup", "t0_anchor"): {"reason": "PTX sm_90 unsupported architecture"}}
    rc_b = {}

    res = classify_hardware_transfer(sum_a, sum_b, rc_a, rc_b, label_a="RTX3050", label_b="L4")
    by_id = {r["candidate_id"]: r["transfer_class"] for r in res["per_candidate"]}
    assert by_id["c_pass"] == "numerical_diff_within_tolerance"
    assert by_id["c_hw_indep"] == "hardware_independent_failure"
    assert by_id["c_compiler"] == "compiler_or_toolchain_dependent_failure"
    assert by_id["c_hw_spec"] == "hardware_specific_failure"
    assert by_id["c_unsup"] == "unsupported_architecture"
    assert res["agreement"]["n_common"] == 5
    assert res["agreement"]["exact_agreement"]["k"] == 2

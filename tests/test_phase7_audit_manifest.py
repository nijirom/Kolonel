"""Unit tests for static LaunchSpec auditor and frozen 130-lineage full corpus manifest."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from kgverify.phase7.audit_launch import audit_candidate_static
from kgverify.phase7.pilot_manifest import load_manifest
from kgverify.phase7.schema import CandidateRecord, InputContract, OPERATOR_FAMILIES, sha256_text


def _dummy_rec(lang: str = "cuda_nvrtc", fam: str = "matmul", ref_op: str = "matmul_sq", shapes=None) -> CandidateRecord:
    shapes = shapes or [[64, 64], [64, 64]]
    return CandidateRecord(
        candidate_id="test.cand",
        lineage_id="test.lin",
        split="pool",
        source_id="sakana",
        source_repo="test",
        dataset_revision="rev",
        license="CC-BY-4.0",
        row_locator={},
        task_id="L1_T1",
        level_id=1,
        op_name="1_Square_matrix_multiplication_",
        reference_op=ref_op,
        operator_family=fam,
        language=lang,
        model_or_agent="test",
        raw_source_sha256="0" * 64,
        device_unit_sha256="0" * 64,
        normalized_code_sha256="0" * 64,
        reference_sha256="0" * 64,
        upstream_claims={},
        benchmark_shapes=shapes,
        benchmark_kwargs={},
        contract=InputContract(),
        launch_spec=None,
        eligibility_status="eligible_unreviewed",
    )


def test_static_auditor_rejects_host_transpose_and_multi_kernel():
    rec = _dummy_rec()
    bad_transpose = """
    __global__ void mm(const float* A, const float* B, float* C, int N) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < N*N) C[i] = A[i] + B[i];
    }
    torch::Tensor fwd(torch::Tensor A, torch::Tensor B) {
        auto Bt = B.transpose(0, 1).contiguous();
        auto C = torch::empty_like(A);
        mm<<<1, 256>>>(A.data_ptr<float>(), Bt.data_ptr<float>(), C.data_ptr<float>(), A.size(0));
        return C;
    }
    """
    out = audit_candidate_static(rec, bad_transpose)
    assert not out.admitted
    assert out.exclusion_reason == "host_pre_transforms_input_tensor"

    bad_multi = """
    __global__ void k1(const float* A, const float* B, float* C, int N) {}
    __global__ void k2(const float* A, const float* B, float* C, int N) {}
    torch::Tensor fwd(torch::Tensor A, torch::Tensor B) {
        auto C = torch::empty_like(A);
        k1<<<1, 256>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), A.size(0));
        k2<<<1, 256>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), A.size(0));
        return C;
    }
    """
    out2 = audit_candidate_static(rec, bad_multi)
    assert not out2.admitted
    assert "multi_kernel" in (out2.exclusion_reason or "")


def test_static_auditor_parses_sizeof_and_contiguity_cleanly():
    rec = _dummy_rec(fam="elementwise", ref_op="relu", shapes=[[16, 256]])
    good = """
    __global__ void relu_k(const float* x, float* y, int n) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) y[i] = x[i] > 0.0f ? x[i] : 0.0f;
    }
    torch::Tensor fwd(torch::Tensor x) {
        x = x.contiguous();
        auto y = torch::empty_like(x);
        const int block = 256;
        int n = x.numel();
        int grid = (n + block - 1) / block;
        relu_k<<<grid, block, block * sizeof(float)>>>(x.data_ptr<float>(), y.data_ptr<float>(), n);
        return y;
    }
    """
    out = audit_candidate_static(rec, good)
    assert out.admitted and out.launch_spec is not None
    assert out.launch_spec.shared_mem_rule == "1024"
    assert out.contract_overrides["contiguity_policy"] == "contiguous_enforced_by_wrapper"


def test_frozen_full_manifest_disjointness_and_no_source_leak():
    repo = Path(__file__).resolve().parent.parent
    mf = repo / "corpus" / "phase7" / "full_manifest.jsonl"
    sf = repo / "corpus" / "phase7" / "full_manifest_summary.json"
    if not mf.is_file():
        pytest.skip("full_manifest.jsonl not generated")

    raw_text = mf.read_text(encoding="utf-8")
    assert "__global__" not in raw_text and "@triton.jit" not in raw_text, "Source leaked into full_manifest.jsonl!"

    summary = json.loads(sf.read_text(encoding="utf-8"))
    assert sha256_text(raw_text) == summary["manifest_sha256"]

    cal = load_manifest(mf, split="calibration", eligible_only=True)
    ev = load_manifest(mf, split="evaluation", eligible_only=True)
    excl = load_manifest(mf, split="excluded", eligible_only=False)

    assert len(cal) == 30
    assert len(ev) == 100
    assert len(excl) > 0  # Non-silent exclusion accounting!
    assert {r.lineage_id for r in cal}.isdisjoint({r.lineage_id for r in ev})
    assert len({r.lineage_id for r in ev}) == 100
    for fam in OPERATOR_FAMILIES:
        assert sum(1 for r in ev if r.operator_family == fam) >= 15
    for r in cal + ev:
        assert r.launch_spec is not None
        assert r.review_signoff is not None

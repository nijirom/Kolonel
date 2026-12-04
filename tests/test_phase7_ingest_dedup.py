"""Offline unit tests for Phase 7 static extraction, AST safety, and 3-stage deduplication."""
from __future__ import annotations

import pytest

from kgverify.phase7.dedup import (
    DedupItem,
    deduplicate_and_cluster,
    kernel_name_stem,
    normalize_device_code,
)
from kgverify.phase7.extract import (
    detect_language_and_extract,
    extract_cuda_device_unit,
    extract_triton_device_unit,
)
from kgverify.phase7.schema import CandidateRecord, InputContract, LaunchSpec, sampling_key


_SAMPLE_CUDA = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#define BLOCK_SIZE 256

__global__ void relu_kernel(const float* __restrict__ x, float* __restrict__ y, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        y[idx] = x[idx] > 0.0f ? x[idx] : 0.0f;
    }
}

torch::Tensor forward(torch::Tensor x) {
    auto out = torch::empty_like(x);
    int n = x.numel();
    relu_kernel<<<(n + 255) / 256, 256>>>(x.data_ptr<float>(), out.data_ptr<float>(), n);
    return out;
}
"""

_SAMPLE_CUDA_RENAMED = r"""
#include <torch/extension.h>
#define BLOCK_SIZE 256
// Renamed variables + comments should produce identical normalized hash!
__global__ void my_relu(const float* __restrict__ inp, float* __restrict__ outp, int sz) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < sz) {
        outp[i] = inp[i] > 0.0f ? inp[i] : 0.0f;
    }
}
"""

_SAMPLE_TRITON = """
import torch
import triton
import triton.language as tl

BLOCK_SIZE = 256

@triton.jit
def relu_triton(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(y_ptr + offs, tl.maximum(x, 0.0), mask=mask)

class ModelNew(torch.nn.Module):
    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        relu_triton[(1,)](x, out, x.numel(), BLOCK_SIZE=BLOCK_SIZE)
        return out
"""

_MALICIOUS_TRITON = """
import triton
import triton.language as tl

@triton.jit
def sneaky(x_ptr, y_ptr, n):
    __import__("os").system("echo pwned")
    pid = tl.program_id(0)
    tl.store(y_ptr + pid, 0.0)
"""


def test_cuda_extraction_strips_host_and_infers_contract():
    res = extract_cuda_device_unit(_SAMPLE_CUDA)
    assert res.eligible
    assert res.language == "cuda_nvrtc"
    assert len(res.kernels) == 1
    assert res.kernels[0].name == "relu_kernel"
    assert len(res.kernels[0].params) == 3
    assert "torch/extension.h" not in res.device_unit
    assert "torch::Tensor" not in res.device_unit
    assert res.contract.contiguity_policy == "contiguous_assumed_unchecked"


def test_cuda_extraction_top_level_constexpr_only():
    src = """
    constexpr float GELU_COEF = 0.7978845608f; // sqrt(2/pi)
    __global__ void k(float* y, int n) {
        constexpr int BLOCK_SIZE = 256;
        int i = blockIdx.x * BLOCK_SIZE + threadIdx.x;
        if (i < n) y[i] = GELU_COEF;
    }
    void host_helper() {
        constexpr int BLOCK_SIZE = 256;
    }
    """
    res = extract_cuda_device_unit(src)
    assert res.eligible
    assert "GELU_COEF" in res.device_unit
    # Inner BLOCK_SIZE must NOT be hoisted to top level (would collide or duplicate)
    top_part = res.device_unit.split("__global__")[0]
    assert "BLOCK_SIZE" not in top_part

    from kgverify.phase7.ingest import TASK_CATALOG
    t47 = TASK_CATALOG[(1, "47_Sum_reduction_over_a_dimension")]
    assert t47.benchmark_kwargs.get("keepdim") is True


def test_cuda_rejects_library_fallback_and_curand():
    fallback = """
    #include <torch/extension.h>
    torch::Tensor forward(torch::Tensor a, torch::Tensor b) { return torch::mm(a, b); }
    """
    r1 = extract_cuda_device_unit(fallback)
    assert not r1.eligible
    assert r1.exclusion_status == "excluded_library_fallback"

    curand = """
    #include <curand_kernel.h>
    __global__ void k(float* x) { x[0] = 0.0f; }
    """
    r2 = extract_cuda_device_unit(curand)
    assert not r2.eligible
    assert r2.exclusion_status == "excluded_unsupported_header_or_api"


def test_triton_extraction_and_ast_safety_rejection():
    ok = extract_triton_device_unit(_SAMPLE_TRITON)
    assert ok.eligible
    assert ok.language == "triton_jit"
    assert len(ok.kernels) == 1
    assert ok.kernels[0].name == "relu_triton"
    assert "ModelNew" not in ok.device_unit
    assert ok.contract.contiguity_policy == "contiguous_enforced_by_wrapper"

    bad = extract_triton_device_unit(_MALICIOUS_TRITON)
    assert not bad.eligible
    assert bad.exclusion_status == "excluded_unsupported_header_or_api"
    assert "triton_ast_violation:" in (bad.exclusion_reason or "")
    bad2 = extract_triton_device_unit(
        "import triton\nimport triton.language as tl\n@triton.jit\ndef f(x): eval('1')\n"
    )
    assert not bad2.eligible
    assert "forbidden_name:eval" in (bad2.exclusion_reason or "")


def test_python_load_inline_auto_detection():
    py_wrapped = f'''
import torch
from torch.utils.cpp_extension import load_inline
src = r"""{_SAMPLE_CUDA}"""
mod = load_inline(name="m", cpp_sources="", cuda_sources=src)
class ModelNew(torch.nn.Module):
    def forward(self, x):
        return mod.forward(x.contiguous())
'''
    res = detect_language_and_extract(py_wrapped)
    assert res.eligible
    assert res.language == "cuda_nvrtc"
    assert res.kernels[0].name == "relu_kernel"
    assert res.contract.contiguity_policy == "contiguous_enforced_by_wrapper"


def test_three_stage_dedup_and_lineage_clustering():
    e1 = extract_cuda_device_unit(_SAMPLE_CUDA)
    e2 = extract_cuda_device_unit(_SAMPLE_CUDA_RENAMED)
    n1, t1 = normalize_device_code(e1.device_unit, "cuda_nvrtc")
    n2, t2 = normalize_device_code(e2.device_unit, "cuda_nvrtc")
    assert n1 == n2  # alpha-renaming + comment stripping yields exact structural match

    # Slightly modified evolutionary sibling (high Jaccard overlap)
    e3 = extract_cuda_device_unit(_SAMPLE_CUDA.replace("256", "512").replace("0.0f", "0.000f"))
    n3, t3 = normalize_device_code(e3.device_unit, "cuda_nvrtc")

    # Distinct implementation (loop stride)
    distinct = extract_cuda_device_unit(
        """
        __global__ void relu_gridstride(const float* x, float* y, int n) {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
                float v = x[i];
                y[i] = fmaxf(v, 0.0f);
            }
        }
        """
    )
    n4, t4 = normalize_device_code(distinct.device_unit, "cuda_nvrtc")

    items = [
        DedupItem("a", "sakana", "L1_T19", "relu_opt_base", "cuda_nvrtc", "r1", e1.device_unit_sha256, n1, t1),
        DedupItem("b", "sakana", "L1_T19", "relu_opt_edit_1", "cuda_nvrtc", "r2", e2.device_unit_sha256, n2, t2),
        DedupItem("c", "sakana", "L1_T19", "relu_opt_base_base", "cuda_nvrtc", "r3", e3.device_unit_sha256, n3, t3),
        DedupItem("d", "sakana", "L1_T19", "gridstride_relu", "cuda_nvrtc", "r4", distinct.device_unit_sha256, n4, t4),
    ]
    out = deduplicate_and_cluster(items)
    assert out["a"].lineage_id == out["b"].lineage_id == out["c"].lineage_id
    assert out["d"].lineage_id != out["a"].lineage_id
    roles = {out[k].role for k in ("a", "b", "c")}
    assert "canonical" in roles
    assert out["d"].role == "canonical"


def test_kernel_name_stem_and_sampling_key_determinism():
    assert kernel_name_stem("aligned_ldg_base_base") == "aligned_ldg"
    assert kernel_name_stem("opt_matmul_edit_12") == "opt_matmul"
    assert sampling_key("sakana", "T1", "lin1") == sampling_key("sakana", "T1", "lin1")
    assert sampling_key("sakana", "T1", "lin1") != sampling_key("sakana", "T1", "lin2")


def test_candidate_record_roundtrip_and_hash():
    rec = CandidateRecord(
        candidate_id="test.1", lineage_id="lin.1", split="pilot", source_id="sakana",
        source_repo="SakanaAI/AI-CUDA-Engineer-Archive", dataset_revision="rev1",
        license="CC-BY-4.0", row_locator={"split": "level_1", "row_idx": 0},
        task_id="L1_T19_19_ReLU", level_id=1, op_name="19_ReLU", reference_op="relu",
        operator_family="elementwise", language="cuda_nvrtc", model_or_agent="sakana",
        raw_source_sha256="a" * 64, device_unit_sha256="b" * 64,
        normalized_code_sha256="c" * 64, reference_sha256="d" * 64,
        upstream_claims={"correct": True}, benchmark_shapes=[[16, 16384]],
        benchmark_kwargs={}, contract=InputContract(),
        launch_spec=LaunchSpec(template="cuda_1d_unary", entry_name="&relu_kernel"),
        eligibility_status="eligible_reviewed",
    )
    rt = CandidateRecord.from_dict(rec.to_dict())
    assert rt == rec
    assert rt.entry_sha256() == rec.entry_sha256()

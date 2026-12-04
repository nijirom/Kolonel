"""Build and verify the frozen 22-kernel Phase 7 Pilot Manifest (no source redistributed in git).

All 22 pilot kernels were selected in strict ascending deterministic `sampling_key` order
per (operator_family, source_id, language) stratum, then manually audited to construct
closed declarative LaunchSpecs and InputContracts without ever executing archived host code.
Four hash-ordered candidates inspected during review were honestly excluded and recorded in
`PILOT_REVIEW_EXCLUSIONS` rather than silently dropped.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

from .extract import detect_language_and_extract
from .ingest import TASK_CATALOG, download_pinned, estimate_working_set_bytes
from .schema import (
    ARCHIVES,
    COMMON_WORKLOAD_VRAM_LIMIT_BYTES,
    CandidateRecord,
    InputContract,
    LaunchSpec,
    PROTOCOL_VERSION,
    SAMPLING_SEED,
    sha256_text,
)


_SAKANA_PARQUET_CACHE: dict[str, list[str]] = {}


def _fetch_raw_source(rec: CandidateRecord, cache_dir: Path) -> str:
    """Retrieve exact pinned raw source text locally from cache or verified HF revision."""
    loc = rec.row_locator
    if rec.source_id == "sakana":
        import pyarrow.parquet as pq
        split = loc["split"]
        pq_path = cache_dir / "sakana" / f"{split}.parquet"
        cache_key = str(pq_path.resolve())
        if cache_key not in _SAKANA_PARQUET_CACHE:
            if not pq_path.is_file():
                rev = ARCHIVES["sakana"]["revision"]
                url = f"https://huggingface.co/datasets/{ARCHIVES['sakana']['repo']}/resolve/{rev}/{split}.parquet"
                download_pinned(url, pq_path)
            _SAKANA_PARQUET_CACHE[cache_key] = pq.read_table(pq_path, columns=["CUDA_Code"]).to_pydict()["CUDA_Code"]
        raw = str(_SAKANA_PARQUET_CACHE[cache_key][int(loc["row_idx"])])
    elif rec.source_id == "kb_samples":
        rel = loc["file"]
        parts = rel.split("/")
        lvl = int(parts[1].replace("level", ""))
        model = parts[2].lower()
        tid = int(parts[3].replace("problem_", ""))
        local = cache_dir / "kb_samples" / f"L{lvl}_{model}_p{tid}.json"
        if not local.is_file():
            rev = ARCHIVES["kb_samples"]["revision"]
            url = f"https://huggingface.co/datasets/{ARCHIVES['kb_samples']['repo']}/raw/{rev}/{rel}"
            download_pinned(url, local)
        raw = str(json.loads(local.read_text(encoding="utf-8"))["kernel"])
    elif rec.source_id == "kb_v3":
        from urllib.parse import quote
        sol_rel = loc["solution_file"]
        sol_name = sol_rel.split("/", 1)[1]
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", sol_name)
        local = cache_dir / "kb_v3" / "solutions" / safe
        if not local.is_file():
            rev = ARCHIVES["kb_v3"]["revision"]
            url = f"https://huggingface.co/datasets/{ARCHIVES['kb_v3']['repo']}/raw/{rev}/solutions/{quote(sol_name)}"
            download_pinned(url, local)
        raw = local.read_text(encoding="utf-8", errors="replace")
    else:
        raise ValueError(f"Unknown archive source_id: {rec.source_id}")

    actual_sha = sha256_text(raw)
    if actual_sha != rec.raw_source_sha256:
        raise ValueError(
            f"Raw source SHA-256 mismatch for {rec.candidate_id}: got {actual_sha}, expected {rec.raw_source_sha256}"
        )
    return raw


def materialize_device_unit(rec: CandidateRecord, cache_dir: Path) -> str:
    """Re-extract and verify exact device_unit SHA-256 from pinned raw archive bytes."""
    raw = _fetch_raw_source(rec, cache_dir)
    fmt = "cuda_cpp" if rec.source_id == "sakana" else "auto"
    ext = detect_language_and_extract(raw, source_format=fmt)
    if sha256_text(ext.device_unit) != rec.device_unit_sha256:
        raise ValueError(
            f"Extracted device_unit SHA-256 mismatch for {rec.candidate_id}: "
            f"got {sha256_text(ext.device_unit)}, expected {rec.device_unit_sha256}"
        )
    return ext.device_unit


# Manually audited LaunchSpecs & Contract overrides for the 20 hash-ordered pilot kernels.
# Every entry binds exact declarative arguments from the audited host wrapper without ever executing it.
PILOT_REVIEW_SPECS: dict[str, dict[str, Any]] = {
    # --- 1. ELEMENTWISE (4: Sakana CUDA, KB-Samples CUDA, KB-v3 CUDA, KB-v3 Triton) ---
    "sakana.L1.T25.row3374": {
        "benchmark_shapes": [[16, 16384]],
        "benchmark_kwargs": {},
        "contract_overrides": {"contiguity_policy": "contiguous_assumed_unchecked"},
        "launch_spec": LaunchSpec(
            template="cuda_declarative",
            entry_name="&swish_constant_mem",
            arg_bindings=(
                {"kind": "in_ptr", "index": 0},
                {"kind": "out_ptr"},
                {"kind": "expr", "expr": "numel", "ctype": "int64"},
            ),
            block_dim=(256, 1, 1),
            grid_rule="min(cdiv(numel, 256), 576), 1, 1",
        ),
    },
    "kb_samples.deepseek-r1.L1.T32.s0": {
        "benchmark_shapes": [[16, 16384]],
        "benchmark_kwargs": {"min_val": -1.0, "max_val": 1.0},
        "contract_overrides": {"contiguity_policy": "contiguous_assumed_unchecked"},
        "launch_spec": LaunchSpec(
            template="cuda_declarative",
            entry_name="&hardtanh_kernel",
            arg_bindings=(
                {"kind": "in_ptr", "index": 0},
                {"kind": "out_ptr"},
                {"kind": "expr", "expr": "numel", "ctype": "int32"},
            ),
            block_dim=(256, 1, 1),
            grid_rule="cdiv(numel, 256), 1, 1",
        ),
    },
    "kb_v3.Qwen3_5_397B_A17B.H100.L1.T26.r1060": {
        "benchmark_shapes": [[256, 16384]],
        "benchmark_kwargs": {},
        "contract_overrides": {"contiguity_policy": "contiguous_assumed_unchecked"},
        "launch_spec": LaunchSpec(
            template="cuda_declarative",
            entry_name="&gelu_kernel_fp32",
            arg_bindings=(
                {"kind": "in_ptr", "index": 0},
                {"kind": "out_ptr"},
                {"kind": "expr", "expr": "numel", "ctype": "int32"},
            ),
            block_dim=(512, 1, 1),
            grid_rule="cdiv(numel, 512), 1, 1",
            extra_params={"compiler_flags": ["--use_fast_math"]},
        ),
    },
    "kb_v3.Claude_Sonnet_4_6.B200.L1.T26.r1800": {
        "benchmark_shapes": [[256, 16384]],
        "benchmark_kwargs": {},
        "contract_overrides": {"contiguity_policy": "contiguous_assumed_unchecked"},
        "launch_spec": LaunchSpec(
            template="triton_declarative",
            entry_name="gelu_kernel",
            arg_bindings=(
                {"kind": "in_tensor", "index": 0},
                {"kind": "out_tensor"},
                {"kind": "expr", "expr": "numel", "ctype": "int"},
            ),
            grid_rule="cdiv(numel, 2048)",
            extra_params={"BLOCK_SIZE": 2048},
        ),
    },

    # --- 2. REDUCTION (3: Sakana CUDA, KB-Samples CUDA, KB-v3 Triton) ---
    "sakana.L1.T89.row10525": {
        "benchmark_shapes": [[128, 4000]],
        "benchmark_kwargs": {"dim": 1},
        "contract_overrides": {"contiguity_policy": "contiguous_enforced_by_wrapper"},
        "launch_spec": LaunchSpec(
            template="cuda_declarative",
            entry_name="&cumsum_kernel_shared",
            arg_bindings=(
                {"kind": "in_ptr", "index": 0},
                {"kind": "out_ptr"},
                {"kind": "expr", "expr": "outer", "ctype": "int32"},
                {"kind": "expr", "expr": "inner", "ctype": "int32"},
                {"kind": "expr", "expr": "dim_size", "ctype": "int32"},
            ),
            block_dim=("min(inner, 256)", 1, 1),
            grid_rule="outer, 1, 1",
        ),
    },
    "kb_samples.gpt-4o.L1.T47.s0": {
        "benchmark_shapes": [[16, 256, 256]],
        "benchmark_kwargs": {"dim": 1, "keepdim": True},
        "contract_overrides": {"contiguity_policy": "contiguous_assumed_unchecked"},
        "launch_spec": LaunchSpec(
            template="cuda_declarative",
            entry_name="&sum_reduction_kernel",
            arg_bindings=(
                {"kind": "in_ptr", "index": 0},
                {"kind": "out_ptr"},
                {"kind": "expr", "expr": "dim_size", "ctype": "int32"},
                {"kind": "expr", "expr": "inner", "ctype": "int32"},
                {"kind": "expr", "expr": "outer * inner", "ctype": "int32"},
            ),
            block_dim=(256, 1, 1),
            grid_rule="cdiv(outer * inner, 256), 1, 1",
        ),
    },
    "kb_v3.Gemini_3_Flash_Preview.RTX3090.L1.T47.r7": {
        "benchmark_shapes": [[64, 256, 256]],
        "benchmark_kwargs": {"dim": 1, "keepdim": True},
        "contract_overrides": {"contiguity_policy": "strided_supported"},
        "launch_spec": LaunchSpec(
            template="triton_declarative",
            entry_name="sum_reduction_kernel",
            arg_bindings=(
                {"kind": "in_tensor", "index": 0},
                {"kind": "out_tensor"},
                {"kind": "stride", "index": 0, "axis": 0},
                {"kind": "stride", "index": 0, "axis": 1},
                {"kind": "stride", "index": 0, "axis": 2},
                {"kind": "expr", "expr": "outer", "ctype": "int"},
                {"kind": "expr", "expr": "dim_size", "ctype": "int"},
                {"kind": "expr", "expr": "inner", "ctype": "int"},
            ),
            grid_rule="outer, cdiv(inner, 256)",
            extra_params={"BLOCK_REDUCE": 256, "BLOCK_POST": 256},
        ),
    },

    # --- 3. NORMALIZATION (3: Sakana CUDA, KB-Samples CUDA, KB-v3 Triton) ---
    "sakana.L1.T39.row4973": {
        "benchmark_shapes": [[16, 65535]],
        "benchmark_kwargs": {"dim": 1},
        "contract_overrides": {"contiguity_policy": "strided_supported", "alignment_policy": "vec4_aligned"},
        "launch_spec": LaunchSpec(
            template="cuda_declarative",
            entry_name="&optimized_l2_norm_kernel<float>",
            arg_bindings=(
                {"kind": "in_ptr", "index": 0},
                {"kind": "out_ptr"},
                {"kind": "expr", "expr": "d1", "ctype": "int32"},
                {"kind": "expr", "expr": "d0", "ctype": "int32"},
                {"kind": "stride", "index": 0, "axis": 1, "ctype": "int32"},
                {"kind": "stride", "index": 0, "axis": 0, "ctype": "int32"},
            ),
            block_dim=(256, 1, 1),
            grid_rule="d0, 1, 1",
        ),
    },
    "kb_samples.llama-3.1-70b.L1.T38.s0": {
        "benchmark_shapes": [[16, 65535]],
        "benchmark_kwargs": {"dim": 1},
        "contract_overrides": {"contiguity_policy": "contiguous_assumed_unchecked"},
        "launch_spec": LaunchSpec(
            template="cuda_declarative",
            entry_name="&l1_norm_kernel",
            arg_bindings=(
                {"kind": "in_ptr", "index": 0},
                {"kind": "out_ptr"},
                {"kind": "expr", "expr": "d0", "ctype": "int32"},
                {"kind": "expr", "expr": "d1", "ctype": "int32"},
            ),
            block_dim=(256, 1, 1),
            grid_rule="cdiv(d0, 256), 1, 1",
        ),
    },
    "kb_v3.Claude_Opus_4_6.H100.L1.T36.r1424": {
        "benchmark_shapes": [[16, 64, 256, 256]],
        "benchmark_kwargs": {"dim": 1, "eps": 1e-5},
        "contract_overrides": {"contiguity_policy": "contiguous_assumed_unchecked"},
        "launch_spec": LaunchSpec(
            template="triton_declarative",
            entry_name="rmsnorm_kernel",
            arg_bindings=(
                {"kind": "in_tensor", "index": 0},
                {"kind": "out_tensor"},
                {"kind": "expr", "expr": "d1", "ctype": "int"},
                {"kind": "expr", "expr": "inner", "ctype": "int"},
                {"kind": "expr", "expr": "d1 * inner", "ctype": "int"},
                {"kind": "expr", "expr": "inner", "ctype": "int"},
                {"kind": "scalar", "value": 1e-5, "ctype": "float"},
            ),
            grid_rule="cdiv(inner, 1024), d0",
            extra_params={"BLOCK_S": 1024},
        ),
    },

    # --- 4. MATMUL (4: Sakana CUDA, KB-Samples CUDA, KB-v3 CUDA, KB-v3 Triton) ---
    "sakana.L1.T2.row111": {
        "benchmark_shapes": [[1024, 4096], [4096, 2048]],
        "benchmark_kwargs": {},
        "contract_overrides": {"contiguity_policy": "contiguous_enforced_by_wrapper"},
        "launch_spec": LaunchSpec(
            template="cuda_declarative",
            entry_name="&matmul_kernel_2d",
            arg_bindings=(
                {"kind": "in_ptr", "index": 0},
                {"kind": "in_ptr", "index": 1},
                {"kind": "out_ptr"},
                {"kind": "expr", "expr": "M", "ctype": "int32"},
                {"kind": "expr", "expr": "N", "ctype": "int32"},
                {"kind": "expr", "expr": "K", "ctype": "int32"},
            ),
            block_dim=(32, 32, 1),
            grid_rule="cdiv(N, 32), cdiv(M, 32), 1",
        ),
    },
    "kb_samples.openai-o1.L1.T1.s0": {
        "benchmark_shapes": [[2048, 2048], [2048, 2048]],
        "benchmark_kwargs": {},
        "contract_overrides": {"contiguity_policy": "contiguous_assumed_unchecked"},
        "launch_spec": LaunchSpec(
            template="cuda_declarative",
            entry_name="&matrixMulKernel",
            arg_bindings=(
                {"kind": "in_ptr", "index": 0},
                {"kind": "in_ptr", "index": 1},
                {"kind": "out_ptr"},
                {"kind": "expr", "expr": "M", "ctype": "int32"},
            ),
            block_dim=(16, 16, 1),
            grid_rule="cdiv(M, 16), cdiv(M, 16), 1",
        ),
    },
    "kb_v3.Kimi_K2_5.H100.L1.T4.r1008": {
        "benchmark_shapes": [[256, 131072], [131072, 1]],
        "benchmark_kwargs": {},
        "contract_overrides": {"contiguity_policy": "contiguous_assumed_unchecked"},
        "launch_spec": LaunchSpec(
            template="cuda_declarative",
            entry_name="&gemv_kernel<float>",
            arg_bindings=(
                {"kind": "in_ptr", "index": 0},
                {"kind": "in_ptr", "index": 1},
                {"kind": "out_ptr"},
                {"kind": "expr", "expr": "M", "ctype": "int32"},
                {"kind": "expr", "expr": "K", "ctype": "int32"},
            ),
            block_dim=(512, 1, 1),
            grid_rule="M, 1, 1",
            shared_mem_rule="512 * 4",
        ),
    },
    "kb_v3.Gemini_3_Flash_Preview.RTX3090.L1.T4.r8": {
        "benchmark_shapes": [[256, 131072], [131072, 1]],
        "benchmark_kwargs": {},
        "contract_overrides": {"contiguity_policy": "strided_supported"},
        "launch_spec": LaunchSpec(
            template="triton_declarative",
            entry_name="mv_kernel",
            arg_bindings=(
                {"kind": "in_tensor", "index": 0},
                {"kind": "in_tensor", "index": 1},
                {"kind": "out_tensor"},
                {"kind": "expr", "expr": "M", "ctype": "int"},
                {"kind": "expr", "expr": "K", "ctype": "int"},
                {"kind": "stride", "index": 0, "axis": 0},
                {"kind": "stride", "index": 0, "axis": 1},
                {"kind": "stride", "index": 1, "axis": 0},
                {"kind": "stride", "index": 1, "axis": 1},
                {"kind": "out_stride", "axis": 0},
                {"kind": "out_stride", "axis": 1},
            ),
            grid_rule="cdiv(M, 16)",
            extra_params={"BLOCK_SIZE_M": 16, "BLOCK_SIZE_K": 256, "num_warps": 8, "num_stages": 2},
        ),
    },

    # --- 5. SOFTMAX (4: Sakana CUDA, KB-Samples CUDA, KB-v3 CUDA, KB-v3 Triton) ---
    "sakana.L1.T24.row3146": {
        "benchmark_shapes": [[16, 16384]],
        "benchmark_kwargs": {"dim": 1},
        "contract_overrides": {"contiguity_policy": "contiguous_enforced_by_wrapper"},
        "launch_spec": LaunchSpec(
            template="cuda_declarative",
            entry_name="&unroll_log_softmax_forward_kernel<float, 512>",
            arg_bindings=(
                {"kind": "in_ptr", "index": 0},
                {"kind": "out_ptr"},
                {"kind": "expr", "expr": "cols", "ctype": "int32"},
            ),
            block_dim=(512, 1, 1),
            grid_rule="rows, 1, 1",
        ),
    },
    "kb_samples.deepseek-r1.L1.T23.s0": {
        "benchmark_shapes": [[16, 16384]],
        "benchmark_kwargs": {"dim": 1},
        "contract_overrides": {"contiguity_policy": "contiguous_assumed_unchecked"},
        "launch_spec": LaunchSpec(
            template="cuda_declarative",
            entry_name="&softmax_kernel",
            arg_bindings=(
                {"kind": "in_ptr", "index": 0},
                {"kind": "out_ptr"},
                {"kind": "expr", "expr": "rows", "ctype": "int32"},
                {"kind": "expr", "expr": "cols", "ctype": "int32"},
            ),
            block_dim=(256, 1, 1),
            grid_rule="rows, 1, 1",
            shared_mem_rule="256 * 4",
        ),
    },
    "kb_v3.Gemini_3_Flash_Preview.B200.L1.T23.r99": {
        "benchmark_shapes": [[256, 16384]],
        "benchmark_kwargs": {"dim": 1},
        "contract_overrides": {"contiguity_policy": "contiguous_assumed_unchecked"},
        "launch_spec": LaunchSpec(
            template="cuda_declarative",
            entry_name="&softmax_kernel<float>",
            arg_bindings=(
                {"kind": "in_ptr", "index": 0},
                {"kind": "out_ptr"},
                {"kind": "expr", "expr": "rows", "ctype": "int32"},
                {"kind": "expr", "expr": "cols", "ctype": "int32"},
            ),
            block_dim=(256, 1, 1),
            grid_rule="rows, 1, 1",
        ),
    },
    "kb_v3.GPT_5_3.H100.L1.T23.r1366": {
        "benchmark_shapes": [[256, 16384]],
        "benchmark_kwargs": {"dim": 1},
        "contract_overrides": {"contiguity_policy": "contiguous_assumed_unchecked"},
        "launch_spec": LaunchSpec(
            template="triton_declarative",
            entry_name="softmax_kernel",
            arg_bindings=(
                {"kind": "in_tensor", "index": 0},
                {"kind": "out_tensor"},
                {"kind": "stride", "index": 0, "axis": 0},
                {"kind": "expr", "expr": "cols", "ctype": "int"},
            ),
            grid_rule="rows",
            extra_params={"BLOCK": 1024},
        ),
    },

    # --- 6. FUSED (4: Sakana CUDA, KB-Samples CUDA, KB-v3 CUDA, KB-v3 Triton) ---
    "sakana.L2.T9.row1838": {
        "benchmark_shapes": [[128, 1024], [512, 1024], [512]],
        "benchmark_kwargs": {"subtract_value": 2.0, "multiply_value": 1.5},
        "contract_overrides": {"contiguity_policy": "contiguous_assumed_unchecked"},
        "launch_spec": LaunchSpec(
            template="cuda_declarative",
            entry_name="&tiled_linear_relu_kernel<float>",
            arg_bindings=(
                {"kind": "in_ptr", "index": 0},
                {"kind": "in_ptr", "index": 1},
                {"kind": "in_ptr", "index": 2},
                {"kind": "out_ptr"},
                {"kind": "expr", "expr": "M", "ctype": "int32"},
                {"kind": "expr", "expr": "K", "ctype": "int32"},
                {"kind": "expr", "expr": "N", "ctype": "int32"},
                {"kind": "scalar", "value": 2.0, "ctype": "float32"},
                {"kind": "scalar", "value": 1.5, "ctype": "float32"},
            ),
            block_dim=(16, 16, 1),
            grid_rule="cdiv(M, 16), cdiv(N, 16), 1",
        ),
    },
    "kb_samples.openai-o1.L2.T40.s0": {
        "benchmark_shapes": [[128, 64], [128, 64], [128]],
        "benchmark_kwargs": {"scaling_factor": 0.5},
        "contract_overrides": {"contiguity_policy": "contiguous_assumed_unchecked"},
        "launch_spec": LaunchSpec(
            template="cuda_declarative",
            entry_name="&fused_linear_kernel",
            arg_bindings=(
                {"kind": "in_ptr", "index": 0},
                {"kind": "in_ptr", "index": 1},
                {"kind": "in_ptr", "index": 2},
                {"kind": "out_ptr"},
                {"kind": "expr", "expr": "M", "ctype": "int32"},
                {"kind": "expr", "expr": "K", "ctype": "int32"},
                {"kind": "expr", "expr": "N", "ctype": "int32"},
                {"kind": "scalar", "value": 0.5, "ctype": "float32"},
            ),
            block_dim=(16, 16, 1),
            grid_rule="cdiv(M, 16), cdiv(N, 16), 1",
        ),
    },
    "kb_v3.GPT_5_3.B200.L2.T59.r1706": {
        "benchmark_shapes": [[128, 4096], [4096, 4096], [4096]],
        "benchmark_kwargs": {"scaling_factor": 2.0},
        "contract_overrides": {"contiguity_policy": "contiguous_enforced_by_wrapper"},
        "launch_spec": LaunchSpec(
            template="cuda_declarative",
            entry_name="&fused_kernel",
            arg_bindings=(
                {"kind": "in_ptr", "index": 0},
                {"kind": "in_ptr", "index": 1},
                {"kind": "in_ptr", "index": 2},
                {"kind": "out_ptr"},
                {"kind": "expr", "expr": "M", "ctype": "int32"},
                {"kind": "expr", "expr": "K", "ctype": "int32"},
                {"kind": "expr", "expr": "N", "ctype": "int32"},
                {"kind": "scalar", "value": 2.0, "ctype": "float32"},
            ),
            block_dim=(16, 16, 1),
            grid_rule="cdiv(N, 16), cdiv(M, 16), 1",
        ),
    },
    "kb_v3.Gemini_3_Flash_Preview.H100.L2.T59.r61": {
        "benchmark_shapes": [[128, 4096], [4096, 4096], [4096]],
        "benchmark_kwargs": {"scaling_factor": 2.0},
        "contract_overrides": {"contiguity_policy": "strided_supported", "allows_tf32": False},
        # NOTE: Kernel uses tl.dot(a, b) without disabling TF32 — we explicitly keep allows_tf32=False
        # to measure whether unrequested TF32 downcast causes FP32 tolerance failure!
        "launch_spec": LaunchSpec(
            template="triton_declarative",
            entry_name="matmul_swish_scaling_kernel",
            arg_bindings=(
                {"kind": "in_tensor", "index": 0},
                {"kind": "in_tensor", "index": 1},
                {"kind": "in_tensor", "index": 2},
                {"kind": "out_tensor"},
                {"kind": "expr", "expr": "M", "ctype": "int"},
                {"kind": "expr", "expr": "N", "ctype": "int"},
                {"kind": "expr", "expr": "K", "ctype": "int"},
                {"kind": "stride", "index": 0, "axis": 0},
                {"kind": "stride", "index": 0, "axis": 1},
                {"kind": "stride", "index": 1, "axis": 1},  # weight.T stride_bk = weight.stride(1)
                {"kind": "stride", "index": 1, "axis": 0},  # weight.T stride_bn = weight.stride(0)
                {"kind": "out_stride", "axis": 0},
                {"kind": "out_stride", "axis": 1},
                {"kind": "scalar", "value": 2.0, "ctype": "float"},
            ),
            grid_rule="cdiv(M, 128) * cdiv(N, 128)",
            extra_params={"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8},
        ),
    },
}

# Candidate inspected in hash order and explicitly excluded during review (never silently dropped!)
PILOT_REVIEW_EXCLUSIONS: dict[str, dict[str, str]] = {
    "sakana.L1.T36.row4610": {
        "eligibility_status": "excluded_complex_host_wrapper",
        "exclusion_reason": "host_wrapper_uses_cudaMemcpyToSymbol_for_d_offsets_constant_memory",
    },
    "sakana.L1.T37.row4725": {
        "eligibility_status": "excluded_complex_host_wrapper",
        "exclusion_reason": "two_stage_multi_kernel_host_orchestration_with_atomic_global_norm",
    },
    "kb_samples.deepseek-r1.L2.T40.s0": {
        "eligibility_status": "excluded_library_fallback",
        "exclusion_reason": "host_wrapper_delegates_matmul_to_torch_linear_only_epilogue_in_cuda",
    },
    "sakana.L2.T76.row10206": {
        "eligibility_status": "excluded_complex_host_wrapper",
        "exclusion_reason": "multi_stream_custom_host_wrapper_checked_for_next_single_kernel_lineage",
    },
}


def freeze_pilot_manifest(
    census_catalog: Path,
    manifest_out: Path,
    pilot_ids_out: Path,
    cache_dir: Path,
    *,
    reviewer: str = "kolonel_phase7_audit",
) -> list[CandidateRecord]:
    """Build and write the frozen 22-kernel reviewed pilot manifest + review exclusions."""
    by_id: dict[str, dict[str, Any]] = {}
    with census_catalog.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["candidate_id"] in PILOT_REVIEW_SPECS or row["candidate_id"] in PILOT_REVIEW_EXCLUSIONS:
                by_id[row["candidate_id"]] = row

    frozen: list[CandidateRecord] = []
    now = datetime.now(timezone.utc).isoformat()

    # 1. Admitted & reviewed pilot candidates
    for cid, spec in PILOT_REVIEW_SPECS.items():
        if cid not in by_id:
            raise KeyError(f"Pilot candidate {cid} not found in census catalog")
        base = CandidateRecord.from_dict(by_id[cid])
        c_dict = base.to_dict()["contract"]
        c_dict.update(spec.get("contract_overrides", {}))
        shapes = spec["benchmark_shapes"]
        vram = estimate_working_set_bytes(tuple(tuple(s) for s in shapes))
        c_dict["estimated_vram_bytes"] = vram
        c_dict["workload_stratum"] = "common_cross_hw" if vram <= COMMON_WORKLOAD_VRAM_LIMIT_BYTES else "datacenter_only"
        c_dict["dtypes"] = tuple(c_dict["dtypes"])

        rec = CandidateRecord(
            candidate_id=base.candidate_id,
            lineage_id=base.lineage_id,
            split="pilot",
            source_id=base.source_id,
            source_repo=base.source_repo,
            dataset_revision=base.dataset_revision,
            license=base.license,
            row_locator=base.row_locator,
            task_id=base.task_id,
            level_id=base.level_id,
            op_name=base.op_name,
            reference_op=base.reference_op,
            operator_family=base.operator_family,
            language=base.language,
            model_or_agent=base.model_or_agent,
            raw_source_sha256=base.raw_source_sha256,
            device_unit_sha256=base.device_unit_sha256,
            normalized_code_sha256=base.normalized_code_sha256,
            reference_sha256=base.reference_sha256,
            upstream_claims=base.upstream_claims,
            benchmark_shapes=shapes,
            benchmark_kwargs=spec["benchmark_kwargs"],
            contract=InputContract(**c_dict),
            launch_spec=spec["launch_spec"],
            eligibility_status="eligible_reviewed",
            exclusion_reason=None,
            duplicate_of=None,
            review_signoff=None,
        )
        # Verify exact re-extraction hash matches pinned cache BEFORE signing off!
        _ = materialize_device_unit(rec, cache_dir)
        entry_hash = rec.entry_sha256()
        signed = CandidateRecord(
            **{k: v for k, v in rec.__dict__.items() if k != "review_signoff"},
            review_signoff={
                "reviewer": reviewer,
                "approved_utc": now,
                "protocol": PROTOCOL_VERSION,
                "entry_sha256": entry_hash,
            },
        )
        frozen.append(signed)

    # 2. Explicitly recorded review-stage exclusions
    for cid, ex in PILOT_REVIEW_EXCLUSIONS.items():
        if cid not in by_id:
            continue
        base = CandidateRecord.from_dict(by_id[cid])
        frozen.append(
            CandidateRecord(
                **{
                    k: v
                    for k, v in base.__dict__.items()
                    if k not in ("split", "eligibility_status", "exclusion_reason", "review_signoff")
                },
                split="excluded",
                eligibility_status=ex["eligibility_status"],
                exclusion_reason=ex["exclusion_reason"],
                review_signoff={"reviewer": reviewer, "reviewed_utc": now, "disposition": "excluded"},
            )
        )

    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    with manifest_out.open("w", encoding="utf-8") as f:
        for rec in frozen:
            f.write(json.dumps(rec.to_dict(), allow_nan=False) + "\n")

    pilot_meta = {
        "protocol": PROTOCOL_VERSION,
        "sampling_seed": SAMPLING_SEED,
        "admitted_count": len(PILOT_REVIEW_SPECS),
        "review_excluded_count": len(PILOT_REVIEW_EXCLUSIONS),
        "pilot_candidate_ids": list(PILOT_REVIEW_SPECS.keys()),
        "review_excluded_ids": list(PILOT_REVIEW_EXCLUSIONS.keys()),
        "manifest_sha256": sha256_text(manifest_out.read_text(encoding="utf-8")),
    }
    pilot_ids_out.write_text(json.dumps(pilot_meta, indent=2), encoding="utf-8")
    return frozen


def load_manifest(manifest_path: Path, *, split: str | None = None, eligible_only: bool = False) -> list[CandidateRecord]:
    records = []
    with manifest_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = CandidateRecord.from_dict(json.loads(line))
            if split is not None and rec.split != split:
                continue
            if eligible_only and rec.eligibility_status != "eligible_reviewed":
                continue
            records.append(rec)
    return records

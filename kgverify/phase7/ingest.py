"""Offline corpus ingestion, archive pinning, and census generation (CPU only).

Downloads pinned public archives into a local private cache (never redistributed in git),
runs static extraction and 3-stage deduplication, and emits an outcome-blind eligibility
census plus candidate manifest entries.
"""
from __future__ import annotations

import ast
import csv
from collections import Counter
from dataclasses import dataclass
import io
import json
from pathlib import Path
import re
from typing import Any
from urllib.parse import quote
from urllib.request import Request, urlopen

from .dedup import DedupItem, deduplicate_and_cluster, normalize_device_code
from .extract import detect_language_and_extract
from .schema import (
    ARCHIVES,
    COMMON_WORKLOAD_VRAM_LIMIT_BYTES,
    CandidateRecord,
    InputContract,
    SAMPLING_SEED,
    sampling_key,
    sha256_bytes,
    sha256_text,
)


@dataclass(frozen=True)
class TaskSpec:
    level_id: int
    task_id: int
    op_name: str
    operator_family: str
    reference_op: str
    benchmark_shapes: tuple[tuple[int, ...], ...]
    benchmark_kwargs: dict[str, Any]


# Canonical task mapping spanning all 6 Phase 7 operator families.
# Benchmark shapes match pinned KernelBench v0.1 / Sakana AI reference modules.
TASK_CATALOG: dict[tuple[int, str], TaskSpec] = {}


def _reg(
    level: int,
    task_id: int,
    op_name: str,
    family: str,
    ref_op: str,
    shapes: tuple[tuple[int, ...], ...],
    **kwargs: Any,
) -> None:
    TASK_CATALOG[(level, op_name)] = TaskSpec(
        level, task_id, op_name, family, ref_op, shapes, kwargs
    )


# 1. Elementwise / activations (Level 1)
_reg(1, 5, "5_Matrix_scalar_multiplication", "elementwise", "matrix_scalar_mul", ((16384, 4096),), scalar=3.14)
_reg(1, 19, "19_ReLU", "elementwise", "relu", ((16, 16384),))
_reg(1, 20, "20_LeakyReLU", "elementwise", "leaky_relu", ((16, 16384),), negative_slope=0.01)
_reg(1, 21, "21_Sigmoid", "elementwise", "sigmoid", ((16, 16384),))
_reg(1, 22, "22_Tanh", "elementwise", "tanh", ((16, 16384),))
_reg(1, 25, "25_Swish", "elementwise", "swish", ((16, 16384),))
_reg(1, 26, "26_GELU_", "elementwise", "gelu", ((16, 16384),))
_reg(1, 27, "27_SELU_", "elementwise", "selu", ((16, 16384),))
_reg(1, 28, "28_HardSigmoid", "elementwise", "hardsigmoid", ((16, 16384),))
_reg(1, 29, "29_Softplus", "elementwise", "softplus", ((16, 16384),))
_reg(1, 30, "30_Softsign", "elementwise", "softsign", ((16, 16384),))
_reg(1, 31, "31_ELU", "elementwise", "elu", ((16, 16384),), alpha=1.0)
_reg(1, 32, "32_HardTanh", "elementwise", "hardtanh", ((16, 16384),), min_val=-1.0, max_val=1.0)
_reg(1, 88, "88_MinGPTNewGelu", "elementwise", "mingpt_new_gelu", ((2000, 2000),))

# 2. Reductions (Level 1)
_reg(1, 47, "47_Sum_reduction_over_a_dimension", "reduction", "sum_dim", ((16, 256, 256),), dim=1, keepdim=True)
_reg(1, 48, "48_Mean_reduction_over_a_dimension", "reduction", "mean_dim", ((16, 256, 256),), dim=1)
_reg(1, 49, "49_Max_reduction_over_a_dimension", "reduction", "max_dim", ((16, 256, 256),), dim=1)
_reg(1, 53, "53_Min_reduction_over_a_dimension", "reduction", "min_dim", ((16, 256, 256),), dim=1)
_reg(1, 89, "89_cumsum", "reduction", "cumsum", ((128, 4000),), dim=1)

# 3. Normalization (Level 1)
_reg(1, 36, "36_RMSNorm_", "normalization", "rmsnorm", ((16, 64, 256, 256),), eps=1e-5, dim=1)
_reg(1, 37, "37_FrobeniusNorm_", "normalization", "frobenius_norm", ((16, 64, 256, 256),))
_reg(1, 38, "38_L1Norm_", "normalization", "l1_norm", ((16, 16384),), dim=1)
_reg(1, 39, "39_L2Norm_", "normalization", "l2_norm", ((16, 16384),), dim=1)
_reg(1, 40, "40_LayerNorm", "normalization", "layernorm", ((16, 64, 256, 256),), normalized_shape=[64, 256, 256], eps=1e-5)

# 4. Matrix multiplication (Level 1)
_reg(1, 1, "1_Square_matrix_multiplication_", "matmul", "matmul_sq", ((2048, 2048), (2048, 2048)))
_reg(1, 2, "2_Standard_matrix_multiplication_", "matmul", "matmul_rect", ((1024, 4096), (4096, 2048)))
_reg(1, 3, "3_Batched_matrix_multiplication", "matmul", "bmm", ((128, 128, 256), (128, 256, 512)))
_reg(1, 4, "4_Matrix_vector_multiplication_", "matmul", "gemv", ((256, 131072), (131072, 1)))
_reg(1, 6, "6_Matmul_with_large_K_dimension_", "matmul", "matmul_rect", ((256, 131072), (131072, 256)))
_reg(1, 7, "7_Matmul_with_small_K_dimension_", "matmul", "matmul_rect", ((16384, 32), (32, 16384)))
_reg(1, 8, "8_Matmul_with_irregular_shapes_", "matmul", "matmul_rect", ((8205, 2949), (2949, 5921)))
_reg(1, 9, "9_Tall_skinny_matrix_multiplication_", "matmul", "matmul_rect", ((16384, 16), (16, 16384)))
_reg(1, 16, "16_Matmul_with_transposed_A", "matmul", "matmul_ta", ((4096, 1024), (4096, 2048)))
_reg(1, 17, "17_Matmul_with_transposed_B", "matmul", "matmul_tb", ((1024, 4096), (2048, 4096)))
_reg(1, 18, "18_Matmul_with_transposed_both", "matmul", "matmul_tab", ((4096, 1024), (2048, 4096)))

# 5. Softmax (Level 1)
_reg(1, 23, "23_Softmax", "softmax", "softmax", ((16, 16384),), dim=1)
_reg(1, 24, "24_LogSoftmax", "softmax", "log_softmax", ((16, 16384),), dim=1)

# 6. Fused operations (Level 2 — clean deterministic GEMM/Linear + epilogue chains)
_reg(2, 9, "9_Matmul_Subtract_Multiply_ReLU", "fused", "linear_sub_mul_relu", ((128, 1024), (512, 1024), (512,)), subtract_value=2.0, multiply_value=1.5)
_reg(2, 40, "40_Matmul_Scaling_ResidualAdd", "fused", "linear_scale_resadd", ((128, 64), (128, 64), (128,)), scaling_factor=0.5)
_reg(2, 53, "53_Gemm_Scaling_Hardtanh_GELU", "fused", "linear_scale_hardtanh_gelu", ((128, 1024), (512, 1024), (512,)), scaling_factor=0.5, hardtanh_min=-2.0, hardtanh_max=2.0)
_reg(2, 56, "56_Matmul_Sigmoid_Sum", "fused", "linear_sigmoid_sum", ((128, 10), (20, 10), (20,)))
_reg(2, 59, "59_Matmul_Swish_Scaling", "fused", "linear_swish_scale", ((128, 1024), (512, 1024), (512,)), scaling_factor=2.0)
_reg(2, 63, "63_Gemm_ReLU_Divide", "fused", "linear_relu_div", ((128, 1024), (512, 1024), (512,)), divisor=2.0)
_reg(2, 68, "68_Matmul_Min_Subtract", "fused", "linear_min_sub", ((128, 10), (5, 10), (5,)), constant=1.0)
_reg(2, 70, "70_Gemm_Sigmoid_Scaling_ResidualAdd", "fused", "linear_sigmoid_scale_resadd", ((128, 1024), (512, 1024), (512,)), scaling_factor=2.0)
_reg(2, 76, "76_Gemm_Add_ReLU", "fused", "linear_add_relu", ((128, 1024), (512, 1024), (512,)))
_reg(2, 80, "80_Gemm_Max_Subtract_GELU", "fused", "linear_max_sub_gelu", ((128, 512), (1024, 512), (1024,)), max_dim=1)
_reg(2, 86, "86_Matmul_Divide_GELU", "fused", "linear_div_gelu", ((128, 512), (1024, 512), (1024,)), divisor=10.0)
_reg(2, 99, "99_Matmul_GELU_Softmax", "fused", "linear_gelu_softmax", ((128, 100), (10, 100), (10,)))


# Helper lookup by normalized problem stem (e.g. "23_Softmax.py" -> TaskSpec)
_BY_NAME: dict[str, TaskSpec] = {spec.op_name: spec for spec in TASK_CATALOG.values()}
_BY_LEVEL_ID: dict[tuple[int, int], TaskSpec] = {(s.level_id, s.task_id): s for s in TASK_CATALOG.values()}


def lookup_task(level_id: int, op_name: str, task_id: int | None = None) -> TaskSpec | None:
    stem = op_name[:-3] if op_name.endswith(".py") else op_name
    if (level_id, stem) in TASK_CATALOG:
        return TASK_CATALOG[(level_id, stem)]
    if stem in _BY_NAME:
        return _BY_NAME[stem]
    if task_id is not None and (level_id, task_id) in _BY_LEVEL_ID:
        return _BY_LEVEL_ID[(level_id, task_id)]
    return None


def estimate_working_set_bytes(shapes: tuple[tuple[int, ...], ...], dtype_bytes: int = 4, ref_op: str = "") -> int:
    """Estimate GPU working set (inputs + output + PyTorch control + headroom)."""
    import math
    in_elems = sum(math.prod(s) for s in shapes)
    out_elems = in_elems
    if len(shapes) >= 2 and len(shapes[0]) >= 2 and len(shapes[1]) >= 2:
        if ref_op == "bmm" and len(shapes[0]) == 3:
            out_elems = shapes[0][0] * shapes[0][1] * shapes[1][2]
        elif ref_op.startswith("linear_"):
            out_elems = shapes[0][0] * shapes[1][0]
        elif ref_op in ("matmul_sq", "matmul_rect", "gemv"):
            out_elems = shapes[0][0] * shapes[1][1]
        elif ref_op == "matmul_ta":
            out_elems = shapes[0][1] * shapes[1][1]
        elif ref_op == "matmul_tb":
            out_elems = shapes[0][0] * shapes[1][0]
        elif ref_op == "matmul_tab":
            out_elems = shapes[0][1] * shapes[1][0]
    # 2x inputs + 3x outputs (candidate out, control out, workspace/prefill headroom)
    return int((2 * in_elems + 3 * out_elems) * dtype_bytes)


def _http_get(url: str, timeout: int = 60) -> bytes:
    req = Request(url, headers={"User-Agent": "kolonel-phase7/1.0"})
    with urlopen(req, timeout=timeout) as resp:
        return resp.read()


def download_pinned(url: str, dest: Path, expected_sha256: str | None = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if expected_sha256 is None or sha256_bytes(dest.read_bytes()) == expected_sha256:
            return dest
    data = _http_get(url, timeout=120)
    digest = sha256_bytes(data)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {url}: got {digest}, expected {expected_sha256}")
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest


def _extract_benchmark_shapes_from_module(py_module_code: str, fallback: tuple[tuple[int, ...], ...]) -> list[list[int]]:
    """Best-effort static parse of top-level shape constants in PyTorch_Code_Module; never exec."""
    if not py_module_code:
        return [list(s) for s in fallback]
    # Keep deterministic catalog shapes as canonical unless overridden during explicit review
    return [list(s) for s in fallback]


def ingest_sakana_archive(cache_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Ingest pinned SakanaAI/AI-CUDA-Engineer-Archive Level 1 & Level 2 parquet files."""
    import pyarrow.parquet as pq

    info = ARCHIVES["sakana"]
    rev = info["revision"]
    base = f"https://huggingface.co/datasets/{info['repo']}/resolve/{rev}"
    census: Counter[str] = Counter()
    raw_entries: list[dict[str, Any]] = []

    for level_id, split in ((1, "level_1"), (2, "level_2")):
        pq_path = download_pinned(f"{base}/{split}.parquet", cache_dir / "sakana" / f"{split}.parquet")
        table = pq.read_table(
            pq_path,
            columns=[
                "Op_Name", "Level_ID", "Task_ID", "Kernel_Name",
                "CUDA_Runtime", "PyTorch_Native_Runtime", "PyTorch_Compile_Runtime",
                "CUDA_Speedup_Native", "CUDA_Speedup_Compile",
                "CUDA_Code", "PyTorch_Code_Module", "PyTorch_Code_Functional",
                "Correct", "Max_Diff", "Error",
            ],
        )
        cols = table.to_pydict()
        n_rows = len(cols["Op_Name"])
        census[f"sakana_{split}_total_rows"] += n_rows

        for idx in range(n_rows):
            op_name = str(cols["Op_Name"][idx] or "")
            task_id = int(cols["Task_ID"][idx])
            spec = lookup_task(level_id, op_name, task_id)
            if spec is None:
                census["sakana_outside_6_families"] += 1
                continue
            census[f"sakana_in_scope_total"] += 1
            correct = bool(cols["Correct"][idx])
            if not correct:
                census["sakana_upstream_incorrect"] += 1
                continue
            census["sakana_upstream_correct"] += 1

            raw_code = str(cols["CUDA_Code"][idx] or "")
            mod_code = str(cols["PyTorch_Code_Module"][idx] or "")
            fn_code = str(cols["PyTorch_Code_Functional"][idx] or "")
            ext = detect_language_and_extract(raw_code, source_format="cuda_cpp")
            norm_sha, tokens = normalize_device_code(ext.device_unit, ext.language) if ext.device_unit else (sha256_text(""), ())

            vram = estimate_working_set_bytes(spec.benchmark_shapes, ref_op=spec.reference_op)
            stratum = "common_cross_hw" if vram <= COMMON_WORKLOAD_VRAM_LIMIT_BYTES else "datacenter_only"
            contract = InputContract(
                dtypes=ext.contract.dtypes,
                output_dtype=ext.contract.output_dtype,
                shape_policy=ext.contract.shape_policy,
                shape_divisor=ext.contract.shape_divisor,
                contiguity_policy=ext.contract.contiguity_policy,
                alignment_policy=ext.contract.alignment_policy,
                special_value_policy=ext.contract.special_value_policy,
                atomic_zero_init_required=ext.contract.atomic_zero_init_required,
                allows_tf32=ext.contract.allows_tf32,
                estimated_vram_bytes=vram,
                workload_stratum=stratum,
            )

            cand_id = f"sakana.L{level_id}.T{task_id}.row{idx}"
            elig = "eligible_unreviewed" if ext.eligible else (ext.exclusion_status or "excluded_complex_host_wrapper")
            census[f"sakana_pre_dedup:{elig}"] += 1

            raw_entries.append({
                "candidate_id": cand_id,
                "source_id": "sakana",
                "source_repo": info["repo"],
                "dataset_revision": rev,
                "license": info["license"],
                "row_locator": {"split": split, "row_idx": idx, "kernel_name": str(cols["Kernel_Name"][idx] or "")},
                "task_id": f"L{level_id}_T{task_id}_{spec.op_name}",
                "level_id": level_id,
                "op_name": spec.op_name,
                "reference_op": spec.reference_op,
                "operator_family": spec.operator_family,
                "language": ext.language,
                "model_or_agent": info["agent_attribution"],
                "raw_source_sha256": sha256_text(raw_code),
                "device_unit_sha256": ext.device_unit_sha256,
                "normalized_code_sha256": norm_sha,
                "reference_sha256": sha256_text(mod_code + "\n---\n" + fn_code),
                "upstream_claims": {
                    "correct": True,
                    "compiled": True,
                    "max_diff": cols["Max_Diff"][idx],
                    "cuda_runtime_ms": cols["CUDA_Runtime"][idx],
                    "pytorch_native_ms": cols["PyTorch_Native_Runtime"][idx],
                    "pytorch_compile_ms": cols["PyTorch_Compile_Runtime"][idx],
                    "speedup_native": cols["CUDA_Speedup_Native"][idx],
                    "speedup_compile": cols["CUDA_Speedup_Compile"][idx],
                },
                "benchmark_shapes": _extract_benchmark_shapes_from_module(mod_code, spec.benchmark_shapes),
                "benchmark_kwargs": dict(spec.benchmark_kwargs),
                "contract": contract,
                "eligibility_status": elig,
                "exclusion_reason": ext.exclusion_reason,
                "static_features": ext.static_features,
                "kernels": [{"name": k.name, "template_params": list(k.template_params), "params": list(k.params)} for k in ext.kernels],
                "_tokens": tokens,
                "_kernel_name": str(cols["Kernel_Name"][idx] or ""),
                "_device_unit": ext.device_unit,
                "_raw_source": raw_code,
            })

    return raw_entries, dict(census)


def ingest_kb_v3_archive(cache_dir: Path, *, max_solutions: int | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Ingest pinned Infatoshi/kernelbench-v3-runs (2026 multi-model CUDA + Triton)."""
    info = ARCHIVES["kb_v3"]
    rev = info["revision"]
    base = f"https://huggingface.co/datasets/{info['repo']}/raw/{rev}"
    csv_path = download_pinned(f"{base}/results.csv", cache_dir / "kb_v3" / "results.csv")
    rows = list(csv.DictReader(io.StringIO(csv_path.read_text(encoding="utf-8"))))

    census: Counter[str] = Counter()
    census["kb_v3_total_rows"] = len(rows)
    raw_entries: list[dict[str, Any]] = []

    # Sort deterministically before optional cap
    eligible_rows = []
    for idx, r in enumerate(rows):
        lvl = int(r["level"])
        prob = r["problem"]
        spec = lookup_task(lvl, prob)
        if spec is None:
            census["kb_v3_outside_6_families"] += 1
            continue
        census["kb_v3_in_scope_total"] += 1
        if r.get("correct") != "True":
            census["kb_v3_upstream_incorrect"] += 1
            continue
        census["kb_v3_upstream_correct"] += 1
        eligible_rows.append((idx, r, spec))

    eligible_rows.sort(
        key=lambda item: sampling_key("kb_v3", item[2].op_name, f"{item[1]['model']}:{item[1]['gpu']}:{item[0]}")
    )
    if max_solutions is not None:
        eligible_rows = eligible_rows[:max_solutions]

    sol_dir = cache_dir / "kb_v3" / "solutions"
    for idx, r, spec in eligible_rows:
        sol_name = f"{r['model']}_{r['gpu']}_{r['problem']}.txt"
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", sol_name)
        url = f"{base}/solutions/{quote(sol_name)}"
        try:
            sol_path = download_pinned(url, sol_dir / safe_name)
            raw_code = sol_path.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            census["kb_v3_solution_fetch_missing"] += 1
            continue

        ext = detect_language_and_extract(raw_code, source_format="auto")
        norm_sha, tokens = normalize_device_code(ext.device_unit, ext.language) if ext.device_unit else (sha256_text(""), ())
        vram = estimate_working_set_bytes(spec.benchmark_shapes, ref_op=spec.reference_op)
        stratum = "common_cross_hw" if vram <= COMMON_WORKLOAD_VRAM_LIMIT_BYTES else "datacenter_only"
        contract = InputContract(
            dtypes=(r.get("precision_used") or "float32",),
            output_dtype=r.get("precision_used") or "float32",
            shape_policy=ext.contract.shape_policy,
            contiguity_policy=ext.contract.contiguity_policy,
            alignment_policy=ext.contract.alignment_policy,
            special_value_policy=ext.contract.special_value_policy,
            atomic_zero_init_required=ext.contract.atomic_zero_init_required,
            allows_tf32=ext.contract.allows_tf32,
            estimated_vram_bytes=vram,
            workload_stratum=stratum,
        )
        elig = "eligible_unreviewed" if ext.eligible else (ext.exclusion_status or "excluded_complex_host_wrapper")
        census[f"kb_v3_pre_dedup:{ext.language}:{elig}"] += 1

        model_slug = re.sub(r"[^A-Za-z0-9]+", "_", r["model"]).strip("_")
        cand_id = f"kb_v3.{model_slug}.{r['gpu']}.L{spec.level_id}.T{spec.task_id}.r{idx}"
        raw_entries.append({
            "candidate_id": cand_id,
            "source_id": "kb_v3",
            "source_repo": info["repo"],
            "dataset_revision": rev,
            "license": info["license"],
            "row_locator": {"csv_row": idx, "solution_file": f"solutions/{sol_name}", "source_gpu": r["gpu"]},
            "task_id": f"L{spec.level_id}_T{spec.task_id}_{spec.op_name}",
            "level_id": spec.level_id,
            "op_name": spec.op_name,
            "reference_op": spec.reference_op,
            "operator_family": spec.operator_family,
            "language": ext.language,
            "model_or_agent": r["model"],
            "raw_source_sha256": sha256_text(raw_code),
            "device_unit_sha256": ext.device_unit_sha256,
            "normalized_code_sha256": norm_sha,
            "reference_sha256": sha256_text(f"kernelbench-v3:{r.get('baseline_link', '')}"),
            "upstream_claims": {
                "correct": True,
                "compiled": r.get("compiled") == "True",
                "speedup": float(r["speedup"]) if r.get("speedup") else None,
                "ref_ms": float(r["ref_ms"]) if r.get("ref_ms") else None,
                "sol_ms": float(r["sol_ms"]) if r.get("sol_ms") else None,
                "reported_hardware": r["gpu"],
                "baseline_type": r.get("baseline_type"),
                "precision_used": r.get("precision_used"),
                "turns": int(r["turns"]) if r.get("turns") else None,
            },
            "benchmark_shapes": [list(s) for s in spec.benchmark_shapes],
            "benchmark_kwargs": dict(spec.benchmark_kwargs),
            "contract": contract,
            "eligibility_status": elig,
            "exclusion_reason": ext.exclusion_reason,
            "static_features": ext.static_features,
            "kernels": [{"name": k.name, "template_params": list(k.template_params), "params": list(k.params)} for k in ext.kernels],
            "_tokens": tokens,
            "_kernel_name": f"{r['model']}_{spec.op_name}",
            "_device_unit": ext.device_unit,
            "_raw_source": raw_code,
        })

    return raw_entries, dict(census)


_KB_SAMPLES_MODELS = (
    "claude-3.5-sonnet",
    "gpt-4o",
    "openai-o1",
    "deepseek-r1",
    "deepseek-v3",
    "llama-3.1-405b",
    "llama-3.1-70b",
)


def ingest_kb_samples_archive(
    cache_dir: Path,
    *,
    models: tuple[str, ...] = _KB_SAMPLES_MODELS,
    max_per_model_level: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Ingest pinned ScalingIntelligence/kernelbench-samples baseline_eval samples."""
    info = ARCHIVES["kb_samples"]
    rev = info["revision"]
    base = f"https://huggingface.co/datasets/{info['repo']}/raw/{rev}"
    census: Counter[str] = Counter()
    raw_entries: list[dict[str, Any]] = []

    for model in models:
        for level_id in (1, 2):
            specs = sorted(
                (s for s in TASK_CATALOG.values() if s.level_id == level_id),
                key=lambda s: sampling_key("kb_samples", s.op_name, model),
            )
            if max_per_model_level is not None:
                specs = specs[:max_per_model_level]
            for spec in specs:
                # Note deepseek-v3 capitalization differs on level2 in upstream repo
                model_dir = "deepseek-V3" if (model == "deepseek-v3" and level_id == 2) else model
                rel = f"baseline_eval/level{level_id}/{model_dir}/problem_{spec.task_id}/sample_0/kernel.json"
                local = cache_dir / "kb_samples" / f"L{level_id}_{model}_p{spec.task_id}.json"
                try:
                    p = download_pinned(f"{base}/{rel}", local)
                    data = json.loads(p.read_text(encoding="utf-8"))
                except Exception:
                    census["kb_samples_fetch_missing"] += 1
                    continue
                census["kb_samples_in_scope_total"] += 1
                if not data.get("correct"):
                    census["kb_samples_upstream_incorrect"] += 1
                    continue
                census["kb_samples_upstream_correct"] += 1
                raw_code = str(data.get("kernel") or "")
                ext = detect_language_and_extract(raw_code, source_format="auto")
                norm_sha, tokens = normalize_device_code(ext.device_unit, ext.language) if ext.device_unit else (sha256_text(""), ())
                vram = estimate_working_set_bytes(spec.benchmark_shapes, ref_op=spec.reference_op)
                stratum = "common_cross_hw" if vram <= COMMON_WORKLOAD_VRAM_LIMIT_BYTES else "datacenter_only"
                contract = InputContract(
                    dtypes=ext.contract.dtypes,
                    output_dtype=ext.contract.output_dtype,
                    shape_policy=ext.contract.shape_policy,
                    contiguity_policy=ext.contract.contiguity_policy,
                    alignment_policy=ext.contract.alignment_policy,
                    special_value_policy=ext.contract.special_value_policy,
                    atomic_zero_init_required=ext.contract.atomic_zero_init_required,
                    allows_tf32=ext.contract.allows_tf32,
                    estimated_vram_bytes=vram,
                    workload_stratum=stratum,
                )
                elig = "eligible_unreviewed" if ext.eligible else (ext.exclusion_status or "excluded_complex_host_wrapper")
                census[f"kb_samples_pre_dedup:{ext.language}:{elig}"] += 1

                ev0 = (data.get("eval_result") or {}).get("eval_0") or {}
                cand_id = f"kb_samples.{model}.L{level_id}.T{spec.task_id}.s0"
                raw_entries.append({
                    "candidate_id": cand_id,
                    "source_id": "kb_samples",
                    "source_repo": info["repo"],
                    "dataset_revision": rev,
                    "license": info["license"],
                    "row_locator": {"file": rel},
                    "task_id": f"L{level_id}_T{spec.task_id}_{spec.op_name}",
                    "level_id": level_id,
                    "op_name": spec.op_name,
                    "reference_op": spec.reference_op,
                    "operator_family": spec.operator_family,
                    "language": ext.language,
                    "model_or_agent": str(data.get("model_name") or model),
                    "raw_source_sha256": sha256_text(raw_code),
                    "device_unit_sha256": ext.device_unit_sha256,
                    "normalized_code_sha256": norm_sha,
                    "reference_sha256": sha256_text(f"ScalingIntelligence/KernelBench:L{level_id}:{spec.op_name}"),
                    "upstream_claims": {
                        "correct": True,
                        "compiled": bool(ev0.get("compiled", True)),
                        "avg_runtime_ms": ev0.get("avg_runtime"),
                        "correctness_trials": ev0.get("correctness_trials"),
                        "reported_hardware": data.get("hardware"),
                    },
                    "benchmark_shapes": [list(s) for s in spec.benchmark_shapes],
                    "benchmark_kwargs": dict(spec.benchmark_kwargs),
                    "contract": contract,
                    "eligibility_status": elig,
                    "exclusion_reason": ext.exclusion_reason,
                    "static_features": ext.static_features,
                    "kernels": [{"name": k.name, "template_params": list(k.template_params), "params": list(k.params)} for k in ext.kernels],
                    "_tokens": tokens,
                    "_kernel_name": f"{model}_{spec.op_name}",
                    "_device_unit": ext.device_unit,
                    "_raw_source": raw_code,
                })
    return raw_entries, dict(census)


def apply_dedup_and_build_records(
    raw_entries: list[dict[str, Any]],
    *,
    seed: int = SAMPLING_SEED,
) -> tuple[list[CandidateRecord], dict[str, Any]]:
    """Run 3-stage dedup on eligible entries and construct canonical CandidateRecords."""
    dedup_items = [
        DedupItem(
            item_id=e["candidate_id"],
            source_id=e["source_id"],
            task_id=e["task_id"],
            kernel_name=e["_kernel_name"],
            language=e["language"],
            raw_source_sha256=e["raw_source_sha256"],
            device_unit_sha256=e["device_unit_sha256"],
            normalized_code_sha256=e["normalized_code_sha256"],
            tokens=e["_tokens"],
        )
        for e in raw_entries
        if e["eligibility_status"] == "eligible_unreviewed"
    ]
    assignments = deduplicate_and_cluster(dedup_items, seed=seed)

    records: list[CandidateRecord] = []
    summary: Counter[str] = Counter()
    by_family_canonical: Counter[str] = Counter()
    by_source_lang_canonical: Counter[str] = Counter()

    for e in raw_entries:
        cid = e["candidate_id"]
        elig = e["eligibility_status"]
        excl = e["exclusion_reason"]
        dup_of = None
        lineage_id = f"{e['source_id']}.{e['task_id']}.excl_{e['raw_source_sha256'][:12]}"

        if cid in assignments:
            a = assignments[cid]
            lineage_id = a.lineage_id
            if a.role == "exact_duplicate" or a.role == "structural_duplicate":
                elig = "excluded_exact_duplicate"
                excl = a.role
                dup_of = a.canonical_id
            elif a.role == "lineage_sibling":
                elig = "excluded_lineage_sibling"
                excl = f"jaccard={a.max_jaccard_to_canonical}"
                dup_of = a.canonical_id
            else:
                by_family_canonical[e["operator_family"]] += 1
                by_source_lang_canonical[f"{e['source_id']}:{e['language']}"] += 1

        summary[elig] += 1
        records.append(
            CandidateRecord(
                candidate_id=cid,
                lineage_id=lineage_id,
                split="excluded" if elig != "eligible_unreviewed" else "pool",
                source_id=e["source_id"],
                source_repo=e["source_repo"],
                dataset_revision=e["dataset_revision"],
                license=e["license"],
                row_locator=e["row_locator"],
                task_id=e["task_id"],
                level_id=e["level_id"],
                op_name=e["op_name"],
                reference_op=e["reference_op"],
                operator_family=e["operator_family"],
                language=e["language"],
                model_or_agent=e["model_or_agent"],
                raw_source_sha256=e["raw_source_sha256"],
                device_unit_sha256=e["device_unit_sha256"],
                normalized_code_sha256=e["normalized_code_sha256"],
                reference_sha256=e["reference_sha256"],
                upstream_claims=e["upstream_claims"],
                benchmark_shapes=e["benchmark_shapes"],
                benchmark_kwargs=e["benchmark_kwargs"],
                contract=e["contract"],
                launch_spec=None,
                eligibility_status=elig,
                exclusion_reason=excl,
                duplicate_of=dup_of,
            )
        )

    return records, {
        "total_processed": len(records),
        "by_eligibility": dict(summary),
        "canonical_by_family": dict(by_family_canonical),
        "canonical_by_source_language": dict(by_source_lang_canonical),
    }

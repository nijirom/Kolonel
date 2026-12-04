"""Build and freeze the 130-lineage Phase 7 Full Corpus Manifest (30 calibration + 100 evaluation).

Scientific & Security Guarantees:
1. Blinded deterministic hash-ordered stratified sampling (SAMPLING_SEED = 20261203) — ZERO
   selection based on whether kernels look buggy or likely to fail.
2. Strict lineage disjointness between calibration (30 lineages, absorbing the 22 pilot lineages)
   and confirmatory evaluation (100 independent lineages, zero overlap with pilot or calibration).
3. Non-silent exclusion accounting: every hash-ordered candidate inspected and rejected during
   quota fill is explicitly written to `corpus/phase7/full_manifest.jsonl` with split='excluded'
   and its exact exclusion_status / exclusion_reason.
4. Pre-registers a blinded 48-lineage cross-hardware replication subset BEFORE any evaluation
   GPU execution begins.
5. Zero source code redistribution: manifest contains only provenance locators, SHA-256 hashes,
   declarative LaunchSpecs, and InputContracts.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from .audit_launch import audit_candidate_static
from .ingest import estimate_working_set_bytes
from .pilot_manifest import _fetch_raw_source, load_manifest, materialize_device_unit
from .schema import (
    COMMON_WORKLOAD_VRAM_LIMIT_BYTES,
    CandidateRecord,
    InputContract,
    OPERATOR_FAMILIES,
    PROTOCOL_VERSION,
    SAMPLING_SEED,
    sampling_key,
    sha256_text,
)

# Extra calibration quotas (on top of the 22 pilot lineages -> 5 per family = 30 total calibration).
# Pilot already has: elementwise=4, fused=4, matmul=4, normalization=3, reduction=3, softmax=4.
CAL_EXTRA_QUOTAS: dict[tuple[str, str, str], int] = {
    ("elementwise", "kb_v3", "triton_jit"): 1,
    ("fused", "kb_v3", "triton_jit"): 1,
    ("matmul", "kb_v3", "triton_jit"): 1,
    ("normalization", "kb_v3", "triton_jit"): 1,
    ("normalization", "sakana", "cuda_nvrtc"): 1,
    ("reduction", "kb_v3", "triton_jit"): 1,
    ("reduction", "kb_v3", "cuda_nvrtc"): 1,
    ("softmax", "kb_v3", "triton_jit"): 1,
}

# Confirmatory Evaluation Cohort target quotas: 100 independent lineages across all 6 families,
# 3 archives, and >=25% Triton coverage (exact family totals: 17, 16, 16, 18, 15, 18 = 100).
EVAL_FAMILY_TOTALS: dict[str, int] = {
    "elementwise": 17,
    "reduction": 16,
    "normalization": 16,
    "matmul": 18,
    "softmax": 15,
    "fused": 18,
}

EVAL_STRATUM_QUOTAS: dict[tuple[str, str, str], int] = {
    # elementwise (17)
    ("elementwise", "kb_v3", "triton_jit"): 1,
    ("elementwise", "kb_v3", "cuda_nvrtc"): 4,
    ("elementwise", "kb_samples", "cuda_nvrtc"): 5,
    ("elementwise", "sakana", "cuda_nvrtc"): 7,
    # reduction (16)
    ("reduction", "kb_v3", "triton_jit"): 2,
    ("reduction", "kb_v3", "cuda_nvrtc"): 3,
    ("reduction", "kb_samples", "cuda_nvrtc"): 3,
    ("reduction", "sakana", "cuda_nvrtc"): 8,
    # normalization (16)
    ("normalization", "kb_v3", "triton_jit"): 3,
    ("normalization", "kb_v3", "cuda_nvrtc"): 4,
    ("normalization", "kb_samples", "cuda_nvrtc"): 4,
    ("normalization", "sakana", "cuda_nvrtc"): 5,
    # matmul (18)
    ("matmul", "kb_v3", "triton_jit"): 9,
    ("matmul", "kb_v3", "cuda_nvrtc"): 3,
    ("matmul", "kb_samples", "cuda_nvrtc"): 3,
    ("matmul", "sakana", "cuda_nvrtc"): 3,
    # softmax (15)
    ("softmax", "kb_v3", "triton_jit"): 3,
    ("softmax", "kb_v3", "cuda_nvrtc"): 4,
    ("softmax", "kb_samples", "cuda_nvrtc"): 4,
    ("softmax", "sakana", "cuda_nvrtc"): 4,
    # fused (18)
    ("fused", "kb_v3", "triton_jit"): 6,
    ("fused", "kb_v3", "cuda_nvrtc"): 2,
    ("fused", "kb_samples", "cuda_nvrtc"): 4,
    ("fused", "sakana", "cuda_nvrtc"): 6,
}


def _sign_record(
    base: CandidateRecord,
    *,
    split: str,
    launch_spec,
    contract_overrides: dict[str, Any],
    benchmark_shapes: list[list[int]],
    benchmark_kwargs: dict[str, Any],
    cache_dir: Path,
    reviewer: str,
    audit_notes: str,
) -> CandidateRecord:
    now = datetime.now(timezone.utc).isoformat()
    c_dict = base.to_dict()["contract"]
    c_dict.update(contract_overrides)
    vram = estimate_working_set_bytes(tuple(tuple(s) for s in benchmark_shapes), ref_op=base.reference_op)
    c_dict["estimated_vram_bytes"] = vram
    c_dict["workload_stratum"] = "common_cross_hw" if vram <= COMMON_WORKLOAD_VRAM_LIMIT_BYTES else "datacenter_only"
    c_dict["dtypes"] = tuple(c_dict["dtypes"])

    rec = CandidateRecord(
        candidate_id=base.candidate_id,
        lineage_id=base.lineage_id,
        split=split,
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
        benchmark_shapes=benchmark_shapes,
        benchmark_kwargs=benchmark_kwargs,
        contract=InputContract(**c_dict),
        launch_spec=launch_spec,
        eligibility_status="eligible_reviewed",
        exclusion_reason=None,
        duplicate_of=None,
        review_signoff=None,
    )
    # Fail-closed hash verification of re-extracted device unit before signing off!
    _ = materialize_device_unit(rec, cache_dir)
    entry_hash = rec.entry_sha256()
    return CandidateRecord(
        **{k: v for k, v in rec.__dict__.items() if k != "review_signoff"},
        review_signoff={
            "reviewer": reviewer,
            "approved_utc": now,
            "protocol": PROTOCOL_VERSION,
            "entry_sha256": entry_hash,
            "audit_notes": audit_notes,
        },
    )


def build_and_freeze_full_manifest(
    census_catalog: Path,
    pilot_manifest: Path,
    cache_dir: Path,
    manifest_out: Path,
    summary_out: Path,
    xhardware_out: Path,
    *,
    reviewer: str = "kolonel_phase7_static_audit_v1",
) -> dict[str, Any]:
    """Construct, statically audit, hash-verify, and freeze the 130-lineage full manifest."""
    now = datetime.now(timezone.utc).isoformat()
    pilot_all = load_manifest(pilot_manifest, eligible_only=False)
    pilot_admitted = [r for r in pilot_all if r.eligibility_status == "eligible_reviewed"]
    pilot_excluded = [r for r in pilot_all if r.eligibility_status != "eligible_reviewed"]

    used_lineages: set[str] = {r.lineage_id for r in pilot_all}
    used_ids: set[str] = {r.candidate_id for r in pilot_all}

    # 1. Start calibration cohort with the 22 frozen pilot lineages (zero eval leakage!)
    calibration_recs: list[CandidateRecord] = []
    for r in pilot_admitted:
        calibration_recs.append(
            CandidateRecord(**{**r.__dict__, "split": "calibration"})
        )
    excluded_recs: list[CandidateRecord] = list(pilot_excluded)

    # 2. Load canonical common_cross_hw pool in strict deterministic ascending sampling_key order
    pool_by_bucket: dict[tuple[str, str, str], list[CandidateRecord]] = {}
    pool_by_family: dict[str, list[CandidateRecord]] = {f: [] for f in OPERATOR_FAMILIES}
    with census_catalog.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = CandidateRecord.from_dict(json.loads(line))
            if r.eligibility_status != "eligible_unreviewed":
                continue
            if r.contract.workload_stratum != "common_cross_hw":
                continue
            if r.lineage_id in used_lineages or r.candidate_id in used_ids:
                continue
            b = (r.operator_family, r.source_id, r.language)
            pool_by_bucket.setdefault(b, []).append(r)
            pool_by_family[r.operator_family].append(r)

    for lst in pool_by_bucket.values():
        lst.sort(key=lambda r: sampling_key(r.source_id, r.task_id, r.lineage_id, seed=SAMPLING_SEED))
    for lst in pool_by_family.values():
        lst.sort(key=lambda r: sampling_key(r.source_id, r.task_id, r.lineage_id, seed=SAMPLING_SEED))

    inspected_ids: set[str] = set(used_ids)

    def _draw_from_list(
        candidates: list[CandidateRecord],
        needed: int,
        split_name: str,
        target_list: list[CandidateRecord],
    ) -> int:
        added = 0
        for r in candidates:
            if added >= needed:
                break
            if r.candidate_id in inspected_ids or r.lineage_id in used_lineages:
                continue
            inspected_ids.add(r.candidate_id)
            raw = _fetch_raw_source(r, cache_dir)
            out = audit_candidate_static(r, raw)
            if not out.admitted or out.launch_spec is None:
                excluded_recs.append(
                    CandidateRecord(
                        **{
                            **r.__dict__,
                            "split": "excluded",
                            "eligibility_status": out.exclusion_status or "excluded_complex_host_wrapper",
                            "exclusion_reason": out.exclusion_reason,
                            "review_signoff": {"reviewer": reviewer, "reviewed_utc": now, "disposition": "excluded"},
                        }
                    )
                )
                continue
            signed = _sign_record(
                r,
                split=split_name,
                launch_spec=out.launch_spec,
                contract_overrides=out.contract_overrides or {},
                benchmark_shapes=out.benchmark_shapes or r.benchmark_shapes,
                benchmark_kwargs=out.benchmark_kwargs if out.benchmark_kwargs is not None else r.benchmark_kwargs,
                cache_dir=cache_dir,
                reviewer=reviewer,
                audit_notes=out.audit_notes,
            )
            used_lineages.add(r.lineage_id)
            used_ids.add(r.candidate_id)
            target_list.append(signed)
            added += 1
        return added

    # 3. Fill remaining 8 calibration slots -> 30 independent calibration lineages (5/family)
    for bucket, need in CAL_EXTRA_QUOTAS.items():
        got = _draw_from_list(pool_by_bucket.get(bucket, []), need, "calibration", calibration_recs)
        if got < need:
            _draw_from_list(pool_by_family[bucket[0]], need - got, "calibration", calibration_recs)

    # 4. Fill 100 independent evaluation slots in strict hash order per stratum (with family fallback)
    evaluation_recs: list[CandidateRecord] = []
    eval_fam_counts: Counter[str] = Counter()
    for bucket, need in EVAL_STRATUM_QUOTAS.items():
        got = _draw_from_list(pool_by_bucket.get(bucket, []), need, "evaluation", evaluation_recs)
        eval_fam_counts[bucket[0]] += got
    # Top up any family whose sub-stratum exhausted, strictly in ascending hash order within that family
    for fam, target_n in EVAL_FAMILY_TOTALS.items():
        rem = target_n - eval_fam_counts[fam]
        if rem > 0:
            got = _draw_from_list(pool_by_family[fam], rem, "evaluation", evaluation_recs)
            eval_fam_counts[fam] += got

    # Assert strict lineage disjointness (ZERO calibration/evaluation leakage!)
    cal_lineages = {r.lineage_id for r in calibration_recs}
    eval_lineages = {r.lineage_id for r in evaluation_recs}
    assert len(cal_lineages) == len(calibration_recs), "Duplicate lineage inside calibration!"
    assert len(eval_lineages) == len(evaluation_recs), "Duplicate lineage inside evaluation!"
    assert cal_lineages.isdisjoint(eval_lineages), "Lineage leakage between calibration and evaluation!"

    # 5. Write frozen full_manifest.jsonl (calibration + evaluation + explicitly logged exclusions)
    all_out = calibration_recs + evaluation_recs + excluded_recs
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    with manifest_out.open("w", encoding="utf-8") as f:
        for r in all_out:
            f.write(json.dumps(r.to_dict(), allow_nan=False) + "\n")
    manifest_sha = sha256_text(manifest_out.read_text(encoding="utf-8"))

    # 6. Pre-register blinded 48-lineage cross-hardware replication subset from evaluation (8 per family)
    xhw_ids: list[str] = []
    for fam in OPERATOR_FAMILIES:
        fam_eval = [r for r in evaluation_recs if r.operator_family == fam]
        # Sort blindly by sampling_key, preferring Triton+CUDA diversity (up to 4 Triton + 4 CUDA per family)
        fam_triton = sorted(
            [r for r in fam_eval if r.language == "triton_jit"],
            key=lambda r: sampling_key(r.source_id, r.task_id, r.lineage_id, seed=SAMPLING_SEED),
        )
        fam_cuda = sorted(
            [r for r in fam_eval if r.language == "cuda_nvrtc"],
            key=lambda r: sampling_key(r.source_id, r.task_id, r.lineage_id, seed=SAMPLING_SEED),
        )
        picked = fam_triton[:4] + fam_cuda[: max(0, 8 - len(fam_triton[:4]))]
        if len(picked) < 8:
            rem_pool = [r for r in fam_eval if r not in picked]
            picked.extend(rem_pool[: 8 - len(picked)])
        xhw_ids.extend(r.candidate_id for r in picked)

    xhw_payload = {
        "protocol": PROTOCOL_VERSION,
        "sampling_seed": SAMPLING_SEED,
        "manifest_sha256": manifest_sha,
        "subset_size": len(xhw_ids),
        "selection_rule": "blinded_pre_registered_stratified_8_per_family_from_evaluation",
        "candidate_ids": xhw_ids,
    }
    xhardware_out.write_text(json.dumps(xhw_payload, indent=2), encoding="utf-8")

    summary = {
        "protocol": PROTOCOL_VERSION,
        "sampling_seed": SAMPLING_SEED,
        "manifest_path": str(manifest_out),
        "manifest_sha256": manifest_sha,
        "calibration_count": len(calibration_recs),
        "evaluation_count": len(evaluation_recs),
        "total_admitted": len(calibration_recs) + len(evaluation_recs),
        "explicitly_logged_exclusions": len(excluded_recs),
        "lineage_disjoint_verified": True,
        "calibration_by_family": dict(Counter(r.operator_family for r in calibration_recs)),
        "calibration_by_language": dict(Counter(r.language for r in calibration_recs)),
        "calibration_by_source": dict(Counter(r.source_id for r in calibration_recs)),
        "evaluation_by_family": dict(Counter(r.operator_family for r in evaluation_recs)),
        "evaluation_by_language": dict(Counter(r.language for r in evaluation_recs)),
        "evaluation_by_source": dict(Counter(r.source_id for r in evaluation_recs)),
        "evaluation_by_model": dict(Counter(r.model_or_agent for r in evaluation_recs)),
        "exclusion_status_counts": dict(Counter(r.eligibility_status for r in excluded_recs)),
        "xhardware_subset_count": len(xhw_ids),
    }
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--census", type=Path, default=Path("private/phase7_census/full_catalog.jsonl"))
    p.add_argument("--pilot", type=Path, default=Path("corpus/phase7/pilot_manifest.jsonl"))
    p.add_argument("--cache", type=Path, default=Path("private/phase7_cache"))
    p.add_argument("--out", type=Path, default=Path("corpus/phase7/full_manifest.jsonl"))
    p.add_argument("--summary", type=Path, default=Path("corpus/phase7/full_manifest_summary.json"))
    p.add_argument("--xhardware", type=Path, default=Path("corpus/phase7/xhardware_subset_ids.json"))
    args = p.parse_args()
    res = build_and_freeze_full_manifest(
        args.census, args.pilot, args.cache, args.out, args.summary, args.xhardware
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""CLI to run offline multi-archive census, deduplication, and pilot candidate listing."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from .ingest import (
    apply_dedup_and_build_records,
    ingest_kb_samples_archive,
    ingest_kb_v3_archive,
    ingest_sakana_archive,
)
from .schema import OPERATOR_FAMILIES, SAMPLING_SEED, sampling_key


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("private/phase7_cache"))
    p.add_argument("--out", type=Path, default=Path("private/phase7_census"))
    p.add_argument("--kb-v3-max", type=int, default=200)
    p.add_argument("--kb-samples-per-model-level", type=int, default=12)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    all_raw = []
    census_parts = {}

    s_raw, s_c = ingest_sakana_archive(args.cache)
    all_raw.extend(s_raw)
    census_parts["sakana"] = s_c

    v3_raw, v3_c = ingest_kb_v3_archive(args.cache, max_solutions=args.kb_v3_max)
    all_raw.extend(v3_raw)
    census_parts["kb_v3"] = v3_c

    ks_raw, ks_c = ingest_kb_samples_archive(args.cache, max_per_model_level=args.kb_samples_per_model_level)
    all_raw.extend(ks_raw)
    census_parts["kb_samples"] = ks_c

    records, dedup_summary = apply_dedup_and_build_records(all_raw, seed=SAMPLING_SEED)

    # Index raw metadata (kernels, static features, device_unit) privately for review (never committed to git)
    by_id = {e["candidate_id"]: e for e in all_raw}

    # Build deterministic hash-ordered candidate pool per (family, source, language)
    pool = [r for r in records if r.eligibility_status == "eligible_unreviewed" and r.contract.workload_stratum == "common_cross_hw"]
    pool.sort(key=lambda r: sampling_key(r.source_id, r.task_id, r.lineage_id, seed=SAMPLING_SEED))

    strat_counts = Counter((r.operator_family, r.source_id, r.language) for r in pool)

    summary = {
        "sampling_seed": SAMPLING_SEED,
        "archive_census": census_parts,
        "dedup_summary": dedup_summary,
        "common_cross_hw_canonical_pool": len(pool),
        "pool_by_family_source_lang": {f"{f}|{s}|{l}": c for (f, s, l), c in sorted(strat_counts.items())},
    }
    (args.out / "census_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save full metadata catalog privately (no source redistribution in repo)
    with (args.out / "full_catalog.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r.to_dict(), allow_nan=False) + "\n")

    # Save top 10 deterministically ordered canonical candidates per (family, language) for blinded review
    review_queue = []
    seen_buckets: Counter[tuple[str, str, str]] = Counter()
    for r in pool:
        bucket = (r.operator_family, r.source_id, r.language)
        if seen_buckets[bucket] >= 6:
            continue
        seen_buckets[bucket] += 1
        raw_e = by_id[r.candidate_id]
        review_queue.append({
            "candidate_id": r.candidate_id,
            "lineage_id": r.lineage_id,
            "source_id": r.source_id,
            "model_or_agent": r.model_or_agent,
            "operator_family": r.operator_family,
            "op_name": r.op_name,
            "reference_op": r.reference_op,
            "language": r.language,
            "benchmark_shapes": r.benchmark_shapes,
            "benchmark_kwargs": r.benchmark_kwargs,
            "upstream_claims": r.upstream_claims,
            "contract": r.contract.to_dict() if hasattr(r.contract, "to_dict") else r.to_dict()["contract"],
            "kernels": raw_e["kernels"],
            "static_features": raw_e["static_features"],
            "sampling_key": sampling_key(r.source_id, r.task_id, r.lineage_id, seed=SAMPLING_SEED),
        })
    (args.out / "review_queue.json").write_text(json.dumps(review_queue, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

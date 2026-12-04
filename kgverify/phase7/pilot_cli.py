"""CLI to execute the frozen Phase 7 Pilot (or arbitrary manifest batch), minimize failures, and analyze results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .minimize import emit_regression_witness, minimize_counterexample
from .pilot_manifest import load_manifest, materialize_device_unit
from .runner import Phase7Runner, export_checkpoint_bundle
from .schema import EVAL_SEEDS, PILOT_SEEDS
from .stats import analyze_run_directory


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("corpus/phase7/pilot_manifest.jsonl"))
    p.add_argument("--cache", type=Path, default=Path("private/phase7_cache"))
    p.add_argument("--out", type=Path, default=Path("results/phase7/pilot_local_rtx3050"))
    p.add_argument("--regressions-dir", type=Path, default=Path("results/phase7/regressions"))
    p.add_argument("--controls-summary", type=Path, default=Path("results/phase7/controls_local/summary.json"))
    p.add_argument("--split", type=str, default="", help="optional split filter: pilot, calibration, evaluation")
    p.add_argument("--seed-set", type=str, default="pilot", choices=("pilot", "eval"))
    p.add_argument("--max-tier", type=int, default=3)
    p.add_argument("--budget-s", type=float, default=1800.0)
    p.add_argument("--batch-index", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=0, help="0 means all eligible candidates")
    p.add_argument("--candidate-ids", type=str, default="", help="comma-separated subset filter")
    p.add_argument("--no-timing", action="store_true")
    p.add_argument("--include-compile-baseline", action="store_true")
    p.add_argument("--minimize-failures", action="store_true")
    p.add_argument("--export-bundle", type=Path, default=None)
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()

    all_records = load_manifest(args.manifest, split=(args.split.strip() or None), eligible_only=True)
    seeds = EVAL_SEEDS if args.seed_set == "eval" else PILOT_SEEDS
    if args.candidate_ids.strip():
        wanted = {c.strip() for c in args.candidate_ids.split(",") if c.strip()}
        records = [r for r in all_records if r.candidate_id in wanted]
    else:
        records = all_records

    if args.batch_size > 0:
        start = args.batch_index * args.batch_size
        records = records[start : start + args.batch_size]

    if not args.report_only:
        units = {r.candidate_id: materialize_device_unit(r, args.cache) for r in records}
        runner = Phase7Runner(args.out, budget_s=args.budget_s)
        run_summary = runner.run_candidates(
            records,
            units,
            seeds=seeds,
            max_tier=args.max_tier,
            run_timing=not args.no_timing,
            include_compile_baseline=args.include_compile_baseline,
        )
        print(f"Completed run: executed={run_summary['executed_candidates_this_call']}, "
              f"skipped={run_summary['skipped_completed_this_call']}, "
              f"charged_s={run_summary['total_charged_wall_s']}")

        if args.minimize_failures:
            receipts = [
                json.loads(line)
                for line in (args.out / "probe_receipts.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            rec_map = {r.candidate_id: r for r in records}
            seen_pair = set()
            for r in receipts:
                cid, pid, seed = r["candidate_id"], r["probe_id"], int(r["seed"])
                if r["verdict"] not in (
                    "confirmed_in_contract_failure",
                    "extended_contract_failure",
                    "numerical_instability",
                ):
                    continue
                if (cid, pid) in seen_pair or cid not in rec_map:
                    continue
                seen_pair.add((cid, pid))
                rec = rec_map[cid]
                mini = minimize_counterexample(rec, units[cid], pid, seed, runner.compile_cache_dir)
                emit_regression_witness(args.regressions_dir, rec, pid, seed, r["receipt"], mini)

        if args.export_bundle is not None:
            digest = export_checkpoint_bundle(args.out, args.export_bundle)
            print(f"Exported checkpoint bundle: {args.export_bundle} (sha256={digest})")

    ctrl_sum = json.loads(args.controls_summary.read_text(encoding="utf-8")) if args.controls_summary.is_file() else None
    stats_out = analyze_run_directory(
        [r.to_dict() for r in all_records],
        args.out / "probe_receipts.jsonl",
        args.out / "timing_receipts.jsonl",
        controls_summary=ctrl_sum,
    )
    (args.out / "pilot_stats.json").write_text(json.dumps(stats_out, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(stats_out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

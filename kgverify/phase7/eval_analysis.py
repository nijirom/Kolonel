"""Out-of-sample Phase 7 evaluation analysis: calibration->evaluation cascade replay, bootstrap CIs, cross-HW transfer."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

from scipy import stats as sp_stats

from .cascades import (
    FAIL_VERDICTS_ALL_SEMANTIC,
    FAIL_VERDICTS_IN_CONTRACT,
    FAIL_VERDICTS_WITH_STABILITY,
    adaptive_calibration_diagnostic,
    fit_cost_aware_static,
    replay_cascade,
)
from .pilot_manifest import load_manifest
from .schema import ALL_PROBES, PROBE_TIER
from .stats import (
    analyze_run_directory,
    cohens_kappa_and_mcnemar,
    lineage_bootstrap_ci,
    proportion_report,
)


def _collapse_cand_rows(manifest_records: list[dict[str, Any]], probe_receipts_path: Path) -> list[dict[str, Any]]:
    rec_by_id = {r["candidate_id"]: r for r in manifest_records if r["eligibility_status"] == "eligible_reviewed"}
    rows = [
        json.loads(line)
        for line in probe_receipts_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_cp: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["candidate_id"] in rec_by_id:
            by_cp[r["candidate_id"]][r["probe_id"]].append(r)

    out = []
    for cid, meta in sorted(rec_by_id.items()):
        pmap = by_cp.get(cid, {})
        if not pmap:
            continue
        cells = {}
        for p, obs in pmap.items():
            verdicts = [o["verdict"] for o in obs]
            for vc in (
                "compilation_failure", "execution_failure", "confirmed_in_contract_failure",
                "numerical_instability", "extended_contract_failure", "inconclusive",
                "passed_tested_protocol", "unsupported_input",
            ):
                if vc in verdicts:
                    chosen = vc
                    break
            else:
                chosen = verdicts[0]
            t0_up = all(o["receipt"].get("tier0_upstream_passed") is True for o in obs) if p == "t0_anchor" else None
            mean_w = int(sum(o["wall_ns"] for o in obs) / len(obs))
            errs = [
                s["oracle_calibrated"].get("max_abs_finite_error")
                for o in obs
                for s in o["receipt"].get("steps", [])
                if s.get("oracle_calibrated", {}).get("max_abs_finite_error") is not None
            ]
            cells[p] = {
                "verdict": chosen,
                "wall_ns": mean_w,
                "tier0_upstream_passed": t0_up,
                "max_abs_finite_error": max(errs) if errs else None,
            }
        out.append({
            "candidate_id": cid,
            "lineage_id": meta["lineage_id"],
            "operator_family": meta["operator_family"],
            "language": meta["language"],
            "source_id": meta["source_id"],
            "model_or_agent": meta["model_or_agent"],
            "cells": cells,
        })
    return out


def _fisher_on_adaptive_bins(diag: dict[str, Any]) -> float | None:
    bins = diag.get("bins", {})
    ge = bins.get("ge_1e-4")
    if not ge:
        return None
    a = int(ge["downstream_failures"])
    b = int(ge["n"]) - a
    c = sum(int(v["downstream_failures"]) for k, v in bins.items() if k != "ge_1e-4")
    d = sum(int(v["n"]) for k, v in bins.items() if k != "ge_1e-4") - c
    if (a + b) == 0 or (c + d) == 0:
        return None
    return round(float(sp_stats.fisher_exact([[a, b], [c, d]]).pvalue), 4)


def run_out_of_sample_analysis(
    manifest_path: Path,
    cal_dir: Path,
    eval_dir: Path,
    *,
    controls_summary_path: Path | None = None,
    extra_device_eval_dirs: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Produce complete confirmatory statistical report with strict calibration -> evaluation separation."""
    cal_recs = [r.to_dict() for r in load_manifest(manifest_path, split="calibration", eligible_only=True)]
    eval_recs = [r.to_dict() for r in load_manifest(manifest_path, split="evaluation", eligible_only=True)]

    # Verify zero lineage overlap
    cal_lins = {r["lineage_id"] for r in cal_recs}
    eval_lins = {r["lineage_id"] for r in eval_recs}
    assert cal_lins.isdisjoint(eval_lins), "Lineage overlap between calibration and evaluation!"

    ctrl_sum = (
        json.loads(controls_summary_path.read_text(encoding="utf-8"))
        if (controls_summary_path and controls_summary_path.is_file())
        else None
    )

    cal_stats = analyze_run_directory(
        cal_recs, cal_dir / "probe_receipts.jsonl", cal_dir / "timing_receipts.jsonl", controls_summary=ctrl_sum
    )
    eval_stats = analyze_run_directory(
        eval_recs, eval_dir / "probe_receipts.jsonl", eval_dir / "timing_receipts.jsonl", controls_summary=ctrl_sum
    )

    cal_rows = _collapse_cand_rows(cal_recs, cal_dir / "probe_receipts.jsonl")
    eval_rows = _collapse_cand_rows(eval_recs, eval_dir / "probe_receipts.jsonl")

    # 1. Phase 4 Adaptive Calibration Diagnostic STRICTLY on Calibration Cohort (n=30)
    adapt_cal_strict = adaptive_calibration_diagnostic(cal_rows, stop_verdicts=FAIL_VERDICTS_WITH_STABILITY)
    adapt_cal_strict["fisher_p_ge_1e4_vs_rest"] = _fisher_on_adaptive_bins(adapt_cal_strict)
    adapt_cal_all = adaptive_calibration_diagnostic(cal_rows, stop_verdicts=FAIL_VERDICTS_ALL_SEMANTIC)
    adapt_cal_all["fisher_p_ge_1e4_vs_rest"] = _fisher_on_adaptive_bins(adapt_cal_all)

    # 2. Out-of-Sample Cascade Replay: Fit cost_aware_static on Calibration ONLY -> Replay on Evaluation
    oos_cascades: dict[str, Any] = {}
    for label, stop_v in (
        ("strict_plus_stability", FAIL_VERDICTS_WITH_STABILITY),
        ("all_semantic", FAIL_VERDICTS_ALL_SEMANTIC),
    ):
        fitted = fit_cost_aware_static(cal_rows, stop_verdicts=stop_v)
        block: dict[str, Any] = {"fitted_on_calibration_n": len(cal_rows), "cost_aware_order": fitted["cost_aware_order"]}
        for pol in ("tier0_original", "fixed_early_exit", "cost_aware_static", "exhaustive"):
            eps = [
                replay_cascade(
                    pol,
                    r["cells"],
                    model=fitted if pol == "cost_aware_static" else None,
                    stop_verdicts=stop_v,
                )
                for r in eval_rows
            ]
            tot_ns = sum(e["wall_ns"] for e in eps)
            det_n = sum(e["decision"] == "detected_failure" for e in eps)
            wall_by_lin = {r["lineage_id"]: [e["wall_ns"] / 1e6] for r, e in zip(eval_rows, eps)}
            block[pol] = {
                "detected_failures": det_n,
                "total_probes": sum(e["probes_executed"] for e in eps),
                "total_wall_s": round(tot_ns / 1e9, 4),
                "mean_wall_ms": round((tot_ns / len(eps)) / 1e6, 3) if eps else None,
                "mean_wall_ms_bootstrap_95": lineage_bootstrap_ci(wall_by_lin),
                "wall_s_per_detected_failure": round((tot_ns / 1e9) / det_n, 4) if det_n > 0 else None,
            }
        oos_cascades[label] = block

    # 3. Lineage-clustered bootstrap 95% CIs on confirmatory evaluation conditional failure rates
    eval_t0_pass = [
        r for r in eval_rows
        if not any(c["verdict"] == "compilation_failure" for c in r["cells"].values())
        and r["cells"].get("t0_anchor", {}).get("tier0_upstream_passed") is True
    ]
    boot_strict = lineage_bootstrap_ci({
        r["lineage_id"]: [
            1.0 if any(c["verdict"] in FAIL_VERDICTS_IN_CONTRACT for p, c in r["cells"].items() if PROBE_TIER[p] > 0) else 0.0
        ]
        for r in eval_t0_pass
    })
    boot_strict_stab = lineage_bootstrap_ci({
        r["lineage_id"]: [
            1.0 if any(c["verdict"] in FAIL_VERDICTS_WITH_STABILITY for p, c in r["cells"].items() if PROBE_TIER[p] > 0) else 0.0
        ]
        for r in eval_t0_pass
    })
    boot_all_sem = lineage_bootstrap_ci({
        r["lineage_id"]: [
            1.0 if any(c["verdict"] in FAIL_VERDICTS_ALL_SEMANTIC for p, c in r["cells"].items() if PROBE_TIER[p] > 0) else 0.0
        ]
        for r in eval_t0_pass
    })

    # 4. Cross-hardware transfer agreement (if additional device evaluation dirs are present)
    cross_hw: dict[str, Any] = {}
    if extra_device_eval_dirs:
        primary_sum = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
        primary_verdicts = {k: v["overall_verdict"] for k, v in primary_sum.get("candidates", {}).items()}
        for dev_name, ddir in sorted(extra_device_eval_dirs.items()):
            s_path = ddir / "summary.json"
            if not s_path.is_file():
                continue
            d_sum = json.loads(s_path.read_text(encoding="utf-8"))
            d_verdicts = {k: v["overall_verdict"] for k, v in d_sum.get("candidates", {}).items()}
            cross_hw[dev_name] = cohens_kappa_and_mcnemar(primary_verdicts, d_verdicts)

    return {
        "calibration_summary": cal_stats,
        "evaluation_summary": eval_stats,
        "evaluation_lineage_bootstrap_95": {
            "cond_in_contract_only": boot_strict,
            "cond_in_contract_plus_stability": boot_strict_stab,
            "cond_all_semantic": boot_all_sem,
        },
        "calibration_adaptive_diagnostic": {
            "strict_plus_stability": adapt_cal_strict,
            "all_semantic": adapt_cal_all,
        },
        "out_of_sample_cascade_replay": oos_cascades,
        "cross_hardware_agreement": cross_hw,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("corpus/phase7/full_manifest.jsonl"))
    p.add_argument("--cal-dir", type=Path, default=Path("results/phase7/cal_local_rtx3050"))
    p.add_argument("--eval-dir", type=Path, default=Path("results/phase7/eval_local_rtx3050"))
    p.add_argument("--controls-summary", type=Path, default=Path("results/phase7/controls_local/summary.json"))
    p.add_argument("--out", type=Path, default=Path("results/phase7/eval_local_rtx3050/confirmatory_report.json"))
    args = p.parse_args()

    res = run_out_of_sample_analysis(
        args.manifest, args.cal_dir, args.eval_dir, controls_summary_path=args.controls_summary
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Wrote confirmatory out-of-sample report to {args.out}")
    print("Eval verdict counts:", res["evaluation_summary"]["verdict_counts"])
    print("Eval conditional failure rates:", json.dumps(res["evaluation_summary"]["conditional_failure_among_tier0_passes"], indent=2))
    print("Out-of-sample cascades (all_semantic):", json.dumps(
        {k: v for k, v in res["out_of_sample_cascade_replay"]["all_semantic"].items() if isinstance(v, dict)}, indent=2
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

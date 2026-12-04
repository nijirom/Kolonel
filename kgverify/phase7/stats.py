"""Statistical analysis for Phase 7: exact CIs, lineage-clustered bootstrap, cross-HW agreement, speedup survival."""
from __future__ import annotations

from collections import Counter, defaultdict
import math
import random
from statistics import median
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
from .schema import ALL_PROBES, PROBE_TIER


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson binomial confidence interval."""
    if n <= 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else float(sp_stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(sp_stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (round(lo, 4), round(hi, 4))


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def one_sided_upper_bound_zero_events(n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1-alpha) upper bound when 0 events are observed in n trials."""
    if n <= 0:
        return 1.0
    return round(1.0 - alpha ** (1.0 / n), 4)


def proportion_report(k: int, n: int) -> dict[str, Any]:
    return {
        "k": int(k),
        "n": int(n),
        "rate": round(k / n, 4) if n > 0 else None,
        "clopper_pearson_95": list(clopper_pearson_ci(k, n)),
        "wilson_95": list(wilson_ci(k, n)),
    }


def lineage_bootstrap_ci(
    values_by_lineage: dict[str, list[float]],
    stat_fn=lambda xs: sum(xs) / len(xs),
    *,
    n_resamples: int = 5000,
    seed: int = 20261203,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Cluster bootstrap resampling independent lineages with replacement."""
    lineages = sorted(values_by_lineage.keys())
    if not lineages:
        return {"point": None, "ci_95": None, "n_lineages": 0}
    flat = [v for lin in lineages for v in values_by_lineage[lin]]
    point = float(stat_fn(flat))
    if len(lineages) < 2:
        return {"point": round(point, 4), "ci_95": None, "n_lineages": len(lineages)}
    rng = random.Random(seed)
    draws = []
    for _ in range(n_resamples):
        picked = [rng.choice(lineages) for _ in range(len(lineages))]
        sample = [v for lin in picked for v in values_by_lineage[lin]]
        draws.append(float(stat_fn(sample)))
    draws.sort()
    lo = draws[int((alpha / 2.0) * n_resamples)]
    hi = draws[min(n_resamples - 1, int((1.0 - alpha / 2.0) * n_resamples))]
    return {"point": round(point, 4), "ci_95": [round(lo, 4), round(hi, 4)], "n_lineages": len(lineages)}


def geometric_mean(vals: list[float]) -> float | None:
    pos = [v for v in vals if v is not None and math.isfinite(v) and v > 0]
    if not pos:
        return None
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def cohens_kappa_and_mcnemar(verdicts_a: dict[str, str], verdicts_b: dict[str, str]) -> dict[str, Any]:
    """Compute cross-hardware exact agreement, binary pass/fail Cohen's kappa, and McNemar exact p-value."""
    common = sorted(set(verdicts_a) & set(verdicts_b))
    n = len(common)
    if n == 0:
        return {"n_common": 0}
    exact_matches = sum(verdicts_a[c] == verdicts_b[c] for c in common)

    # Binary failure agreement (failed vs passed)
    fail_set = FAIL_VERDICTS_ALL_SEMANTIC
    a_fail = [verdicts_a[c] in fail_set for c in common]
    b_fail = [verdicts_b[c] in fail_set for c in common]
    tp = sum(a and b for a, b in zip(a_fail, b_fail))
    tn = sum((not a) and (not b) for a, b in zip(a_fail, b_fail))
    fp = sum(a and (not b) for a, b in zip(a_fail, b_fail))  # fail on A only
    fn = sum((not a) and b for a, b in zip(a_fail, b_fail))  # fail on B only
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    kappa = 1.0 if abs(1.0 - pe) < 1e-12 else (po - pe) / (1.0 - pe)
    discordant = fp + fn
    mcnemar_p = float(sp_stats.binomtest(min(fp, fn), discordant, 0.5).pvalue) if discordant > 0 else 1.0

    disagreements = [
        {"candidate_id": c, "device_a": verdicts_a[c], "device_b": verdicts_b[c]}
        for c in common
        if verdicts_a[c] != verdicts_b[c]
    ]
    return {
        "n_common": n,
        "exact_agreement": proportion_report(exact_matches, n),
        "binary_agreement": proportion_report(tp + tn, n),
        "cohens_kappa": round(kappa, 4),
        "contingency": {"both_fail": tp, "both_pass": tn, "a_only_fail": fp, "b_only_fail": fn},
        "mcnemar_exact_p": round(mcnemar_p, 4),
        "disagreements": disagreements,
    }


def analyze_run_directory(
    manifest_records: list[dict[str, Any]],
    probe_receipts_path,
    timing_receipts_path,
    *,
    controls_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute all Section 9 statistical metrics from immutable manifest + JSONL receipts."""
    import json
    from pathlib import Path

    rec_by_id = {r["candidate_id"]: r for r in manifest_records if r["eligibility_status"] == "eligible_reviewed"}
    probe_rows = [
        json.loads(line)
        for line in Path(probe_receipts_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    timing_rows = [
        json.loads(line)
        for line in Path(timing_receipts_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ] if Path(timing_receipts_path).is_file() else []

    # Aggregate cells per candidate (collapsing across multiple seeds cleanly: a candidate fails probe p
    # if ANY seed produces a confirmed failure — NEVER counting multiple seeds as multiple kernels!)
    by_cand_probe: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in probe_rows:
        if r["candidate_id"] in rec_by_id:
            by_cand_probe[r["candidate_id"]][r["probe_id"]].append(r)

    timing_by_cand: dict[str, dict[str, Any]] = {}
    for tr in timing_rows:
        timing_by_cand[tr["candidate_id"]] = tr["timing"]

    # Build per-candidate lineage summary
    cand_rows: list[dict[str, Any]] = []
    for cid, meta in sorted(rec_by_id.items()):
        p_map = by_cand_probe.get(cid, {})
        if not p_map:
            continue
        collapsed_cells: dict[str, dict[str, Any]] = {}
        for p, seed_obs in p_map.items():
            verdicts = [o["verdict"] for o in seed_obs]
            # Strict precedence across seeds
            for v_cand in (
                "compilation_failure", "execution_failure", "confirmed_in_contract_failure",
                "numerical_instability", "extended_contract_failure", "inconclusive",
                "passed_tested_protocol", "unsupported_input",
            ):
                if v_cand in verdicts:
                    chosen_v = v_cand
                    break
            else:
                chosen_v = verdicts[0]

            t0_up = all(o["receipt"].get("tier0_upstream_passed") is True for o in seed_obs) if p == "t0_anchor" else None
            # Mean wall time per seed (so multi-seed cost is reported per single-seed evaluation consistently)
            mean_wall = int(sum(o["wall_ns"] for o in seed_obs) / len(seed_obs))
            max_err_vals = [
                s["oracle_calibrated"].get("max_abs_finite_error")
                for o in seed_obs
                for s in o["receipt"].get("steps", [])
                if s.get("oracle_calibrated", {}).get("max_abs_finite_error") is not None
            ]
            collapsed_cells[p] = {
                "verdict": chosen_v,
                "wall_ns": mean_wall,
                "tier0_upstream_passed": t0_up,
                "max_abs_finite_error": max(max_err_vals) if max_err_vals else None,
            }

        t0_cell = collapsed_cells.get("t0_anchor")
        compiled = not any(c["verdict"] == "compilation_failure" for c in collapsed_cells.values())
        t0_upstream_pass = bool(compiled and t0_cell and t0_cell.get("tier0_upstream_passed"))
        t0_calibrated_pass = bool(compiled and t0_cell and t0_cell["verdict"] == "passed_tested_protocol")

        # Per-tier failure flags
        tier_in_contract_fail = {}
        tier_any_strict_fail = {}  # in-contract + numerical instability + exec failure
        tier_all_semantic_fail = {}  # includes extended contract
        for t in (0, 1, 2, 3):
            t_verdicts = [c["verdict"] for p, c in collapsed_cells.items() if PROBE_TIER[p] == t]
            tier_in_contract_fail[t] = any(v in FAIL_VERDICTS_IN_CONTRACT for v in t_verdicts)
            tier_any_strict_fail[t] = any(v in FAIL_VERDICTS_WITH_STABILITY for v in t_verdicts)
            tier_all_semantic_fail[t] = any(v in FAIL_VERDICTS_ALL_SEMANTIC for v in t_verdicts)

        overall_verdict = (
            "compilation_failure" if not compiled else
            "execution_failure" if any(c["verdict"] == "execution_failure" for c in collapsed_cells.values()) else
            "confirmed_in_contract_failure" if any(c["verdict"] == "confirmed_in_contract_failure" for c in collapsed_cells.values()) else
            "numerical_instability" if any(c["verdict"] == "numerical_instability" for c in collapsed_cells.values()) else
            "extended_contract_failure" if any(c["verdict"] == "extended_contract_failure" for c in collapsed_cells.values()) else
            "inconclusive" if any(c["verdict"] == "inconclusive" for c in collapsed_cells.values()) else
            "passed_tested_protocol"
        )

        cand_rows.append({
            "candidate_id": cid,
            "lineage_id": meta["lineage_id"],
            "operator_family": meta["operator_family"],
            "language": meta["language"],
            "source_id": meta["source_id"],
            "model_or_agent": meta["model_or_agent"],
            "op_name": meta["op_name"],
            "compiled": compiled,
            "t0_upstream_pass": t0_upstream_pass,
            "t0_calibrated_pass": t0_calibrated_pass,
            "overall_verdict": overall_verdict,
            "tier_in_contract_fail": tier_in_contract_fail,
            "tier_any_strict_fail": tier_any_strict_fail,
            "tier_all_semantic_fail": tier_all_semantic_fail,
            "total_single_seed_wall_ns": sum(c["wall_ns"] for c in collapsed_cells.values()),
            "cells": collapsed_cells,
            "timing": timing_by_cand.get(cid),
            "upstream_claims": meta["upstream_claims"],
        })

    n_total = len(cand_rows)
    compiled_rows = [r for r in cand_rows if r["compiled"]]
    t0_pass_rows = [r for r in cand_rows if r["t0_upstream_pass"]]

    # Primary & secondary prevalence rates
    verdict_counts = Counter(r["overall_verdict"] for r in cand_rows)
    cond_in_contract = sum(any(r["tier_in_contract_fail"][t] for t in (1, 2, 3)) for r in t0_pass_rows)
    cond_strict_plus_stab = sum(any(r["tier_any_strict_fail"][t] for t in (1, 2, 3)) for r in t0_pass_rows)
    cond_all_semantic = sum(any(r["tier_all_semantic_fail"][t] for t in (1, 2, 3)) for r in t0_pass_rows)

    # Marginal detection yield per probe (over Tier-0 passing candidates, plus full compiled set)
    probe_yield: dict[str, Any] = {}
    cum_detected_strict: set[str] = set()
    cum_detected_all: set[str] = set()
    for p in ALL_PROBES:
        det_strict = {r["candidate_id"] for r in t0_pass_rows if p in r["cells"] and r["cells"][p]["verdict"] in FAIL_VERDICTS_WITH_STABILITY}
        det_all = {r["candidate_id"] for r in t0_pass_rows if p in r["cells"] and r["cells"][p]["verdict"] in FAIL_VERDICTS_ALL_SEMANTIC}
        uniq_all = {
            cid for cid in det_all
            if all(
                p2 == p or r["cells"].get(p2, {}).get("verdict") not in FAIL_VERDICTS_ALL_SEMANTIC
                for r in t0_pass_rows if r["candidate_id"] == cid
                for p2 in ALL_PROBES
            )
        }
        inc_strict = det_strict - cum_detected_strict
        inc_all = det_all - cum_detected_all
        cum_detected_strict |= det_strict
        cum_detected_all |= det_all
        p_walls = [r["cells"][p]["wall_ns"] / 1e6 for r in cand_rows if p in r["cells"]]
        probe_yield[p] = {
            "tier": PROBE_TIER[p],
            "standalone_strict_on_t0_pass": len(det_strict),
            "standalone_all_semantic_on_t0_pass": len(det_all),
            "incremental_strict": len(inc_strict),
            "incremental_all_semantic": len(inc_all),
            "unique_witnesses_all_semantic": len(uniq_all),
            "median_wall_ms": round(median(p_walls), 3) if p_walls else None,
        }

    # Stratification by family, language, source_id
    def _strat(field: str) -> dict[str, Any]:
        groups = defaultdict(list)
        for r in cand_rows:
            groups[r[field]].append(r)
        out = {}
        for g, items in sorted(groups.items()):
            t0p = [r for r in items if r["t0_upstream_pass"]]
            out[g] = {
                "total": len(items),
                "compiled": sum(r["compiled"] for r in items),
                "t0_upstream_pass": len(t0p),
                "cond_in_contract_fail": proportion_report(
                    sum(any(r["tier_in_contract_fail"][t] for t in (1, 2, 3)) for r in t0p), len(t0p)
                ),
                "cond_strict_plus_stab_fail": proportion_report(
                    sum(any(r["tier_any_strict_fail"][t] for t in (1, 2, 3)) for r in t0p), len(t0p)
                ),
                "cond_all_semantic_fail": proportion_report(
                    sum(any(r["tier_all_semantic_fail"][t] for t in (1, 2, 3)) for r in t0p), len(t0p)
                ),
                "verdict_counts": dict(Counter(r["overall_verdict"] for r in items)),
            }
        return out

    # Speedup survival across Tiers 0 -> 3
    speedup_survival: dict[str, Any] = {}
    for baseline_key in ("eager_fp32_strict", "eager_tf32"):
        stages = {}
        for stage_name, pred in [
            ("tier0_upstream_pass", lambda r: r["t0_upstream_pass"]),
            ("survive_tier0_1_strict", lambda r: r["t0_upstream_pass"] and not r["tier_any_strict_fail"][1]),
            ("survive_tier0_2_strict", lambda r: r["t0_upstream_pass"] and not any(r["tier_any_strict_fail"][t] for t in (1, 2))),
            ("survive_tier0_3_strict", lambda r: r["t0_upstream_pass"] and not any(r["tier_any_strict_fail"][t] for t in (1, 2, 3))),
            ("survive_tier0_3_all_semantic", lambda r: r["t0_upstream_pass"] and not any(r["tier_all_semantic_fail"][t] for t in (1, 2, 3))),
        ]:
            survivors = [r for r in cand_rows if pred(r)]
            sp_vals = []
            for r in survivors:
                t_info = (r.get("timing") or {}).get("speedups", {}).get(baseline_key, {})
                if t_info.get("eligible") and t_info.get("cuda_event_speedup"):
                    sp_vals.append(float(t_info["cuda_event_speedup"]))
            # Effective full-corpus speedup: non-survivors or unmeasured fall back to 1.0x baseline
            eff_vals = list(sp_vals) + [1.0] * max(0, len(t0_pass_rows) - len(sp_vals))
            stages[stage_name] = {
                "survivor_count": len(survivors),
                "timed_eligible_count": len(sp_vals),
                "survivor_geomean_speedup": round(geometric_mean(sp_vals), 4) if sp_vals else None,
                "effective_geomean_on_t0_pass": round(geometric_mean(eff_vals), 4) if eff_vals else None,
                "fast_1_0": proportion_report(sum(v > 1.0 for v in sp_vals), len(t0_pass_rows)),
                "fast_1_1": proportion_report(sum(v > 1.1 for v in sp_vals), len(t0_pass_rows)),
                "fast_1_5": proportion_report(sum(v > 1.5 for v in sp_vals), len(t0_pass_rows)),
            }
        speedup_survival[baseline_key] = stages

    # Cascade replay comparison (descriptive on pilot; out-of-sample on full calibration->eval split)
    def _cascade_block(stop_v: frozenset[str]) -> dict[str, Any]:
        block: dict[str, Any] = {}
        cal_model = fit_cost_aware_static(cand_rows, stop_verdicts=stop_v) if cand_rows else None
        for pol in ("tier0_original", "fixed_early_exit", "cost_aware_static", "exhaustive"):
            eps = [
                replay_cascade(
                    pol,
                    r["cells"],
                    model=cal_model if pol == "cost_aware_static" else None,
                    stop_verdicts=stop_v,
                )
                for r in cand_rows
            ]
            tot_ns = sum(e["wall_ns"] for e in eps)
            det_n = sum(e["decision"] == "detected_failure" for e in eps)
            block[pol] = {
                "detected_failures": det_n,
                "total_probes": sum(e["probes_executed"] for e in eps),
                "total_wall_s": round(tot_ns / 1e9, 4),
                "mean_wall_ms": round((tot_ns / len(eps)) / 1e6, 3) if eps else None,
                "wall_s_per_detected_failure": round((tot_ns / 1e9) / det_n, 4) if det_n > 0 else None,
                "note": "in_sample_pilot_diagnostic" if pol == "cost_aware_static" else None,
            }
        if cal_model is not None:
            block["cost_aware_order_in_sample"] = cal_model["cost_aware_order"]
        return block

    cascade_summary = _cascade_block(FAIL_VERDICTS_WITH_STABILITY)
    cascade_summary_all_semantic = _cascade_block(FAIL_VERDICTS_ALL_SEMANTIC)
    adaptive_diag_strict = adaptive_calibration_diagnostic(cand_rows, stop_verdicts=FAIL_VERDICTS_WITH_STABILITY)
    adaptive_diag_all = adaptive_calibration_diagnostic(cand_rows, stop_verdicts=FAIL_VERDICTS_ALL_SEMANTIC)

    # Wall time distribution
    wall_ms = [r["total_single_seed_wall_ns"] / 1e6 for r in cand_rows]
    wall_ms_sorted = sorted(wall_ms)

    # Trusted controls false rejection report (fall back to candidates map if top-level keys absent)
    ctrl_report = None
    if controls_summary is not None:
        if "controls_total" in controls_summary:
            n_ctrl = int(controls_summary["controls_total"])
            k_rej = len(controls_summary.get("false_rejections", {}))
        else:
            cands = controls_summary.get("candidates", {})
            n_ctrl = len(cands)
            k_rej = sum(1 for info in cands.values() if info.get("overall_verdict") != "passed_tested_protocol")
        ctrl_report = {
            **proportion_report(k_rej, n_ctrl),
            "one_sided_95_upper_if_zero": one_sided_upper_bound_zero_events(n_ctrl) if k_rej == 0 else None,
        }

    return {
        "n_candidates": n_total,
        "n_unique_lineages": len({r["lineage_id"] for r in cand_rows}),
        "verdict_counts": dict(verdict_counts),
        "compilation_rate": proportion_report(len(compiled_rows), n_total),
        "tier0_upstream_pass_rate_among_compiled": proportion_report(len(t0_pass_rows), len(compiled_rows)),
        "tier0_calibrated_pass_rate_among_compiled": proportion_report(
            sum(r["t0_calibrated_pass"] for r in compiled_rows), len(compiled_rows)
        ),
        "conditional_failure_among_tier0_passes": {
            "in_contract_only": proportion_report(cond_in_contract, len(t0_pass_rows)),
            "in_contract_plus_numerical_instability": proportion_report(cond_strict_plus_stab, len(t0_pass_rows)),
            "all_semantic_including_extended_contract": proportion_report(cond_all_semantic, len(t0_pass_rows)),
        },
        "probe_marginal_yield": probe_yield,
        "by_operator_family": _strat("operator_family"),
        "by_language": _strat("language"),
        "by_source_archive": _strat("source_id"),
        "by_model_or_agent": _strat("model_or_agent"),
        "speedup_survival": speedup_survival,
        "cascade_replay": cascade_summary,
        "cascade_replay_all_semantic": cascade_summary_all_semantic,
        "adaptive_calibration_diagnostic": {
            "strict_plus_stability": adaptive_diag_strict,
            "all_semantic": adaptive_diag_all,
        },
        "verification_wall_ms_single_seed": {
            "total_s": round(sum(wall_ms) / 1000.0, 4),
            "median_ms": round(median(wall_ms_sorted), 3) if wall_ms_sorted else None,
            "p25_ms": round(wall_ms_sorted[len(wall_ms_sorted) // 4], 3) if wall_ms_sorted else None,
            "p75_ms": round(wall_ms_sorted[(3 * len(wall_ms_sorted)) // 4], 3) if wall_ms_sorted else None,
            "max_ms": round(max(wall_ms_sorted), 3) if wall_ms_sorted else None,
        },
        "trusted_controls_false_rejection": ctrl_report,
    }

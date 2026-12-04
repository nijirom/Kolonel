"""Phase 7 verification cascade replay & Phase 4-informed adaptive diagnostic.

Compares five verification strategies on paired measured GPU receipts:
  1. tier0_original:       Tier 0 benchmark replication only (screen_pass only, never final accept)
  2. fixed_early_exit:     Frozen Tier 0->1->2->3 order, stop at first confirmed failure
  3. exhaustive:           All applicable probes across Tiers 0-3 (information ceiling)
  4. cost_aware_static:    Calibration-fitted greedy marginal-yield-per-second order + early exit
  5. adaptive_diagnostic:  Phase 4 calibration-only check testing whether passing nonterminal
                           error ratio predicts downstream failures beyond (family, history)
"""
from __future__ import annotations

from collections import defaultdict
from statistics import median
from typing import Any

from .schema import ALL_PROBES, PROBE_TIER


FAIL_VERDICTS_IN_CONTRACT = frozenset({"confirmed_in_contract_failure", "execution_failure", "compilation_failure"})
FAIL_VERDICTS_WITH_STABILITY = FAIL_VERDICTS_IN_CONTRACT | frozenset({"numerical_instability"})
FAIL_VERDICTS_ALL_SEMANTIC = FAIL_VERDICTS_WITH_STABILITY | frozenset({"extended_contract_failure"})


def fit_cost_aware_static(
    calibration_rows: list[dict[str, Any]],
    *,
    stop_verdicts: frozenset[str] = FAIL_VERDICTS_WITH_STABILITY,
    probes: tuple[str, ...] = ALL_PROBES,
) -> dict[str, Any]:
    """Fit probe cost medians/p75 and greedy marginal-yield-per-second order on calibration only."""
    if not calibration_rows:
        raise ValueError("calibration_rows must be non-empty")
    cost_med: dict[str, int] = {}
    cost_p75: dict[str, int] = {}
    for p in probes:
        ts = sorted(
            max(1, int(r["cells"][p]["wall_ns"]))
            for r in calibration_rows
            if p in r["cells"] and r["cells"][p]["wall_ns"] > 0
        )
        if not ts:
            cost_med[p] = 1_000_000
            cost_p75[p] = 1_000_000
        else:
            cost_med[p] = ts[len(ts) // 2]
            cost_p75[p] = ts[(3 * len(ts) - 1) // 4]

    hits = {
        p: {
            i
            for i, r in enumerate(calibration_rows)
            if p in r["cells"] and r["cells"][p]["verdict"] in stop_verdicts
        }
        for p in probes
    }
    covered = set(hits.get("t0_anchor", set()))
    remaining = [p for p in probes if p != "t0_anchor"]
    order = ["t0_anchor"] if "t0_anchor" in probes else []
    while remaining:
        best = max(
            remaining,
            key=lambda p: (len(hits[p] - covered) / cost_med[p], -cost_med[p], -probes.index(p)),
        )
        order.append(best)
        covered.update(hits[best])
        remaining.remove(best)

    return {
        "cost_median_ns": cost_med,
        "admission_p75_ns": cost_p75,
        "cost_aware_order": order,
    }


def replay_cascade(
    policy: str,
    cells: dict[str, dict[str, Any]],
    *,
    model: dict[str, Any] | None = None,
    probes: tuple[str, ...] = ALL_PROBES,
    stop_verdicts: frozenset[str] = FAIL_VERDICTS_WITH_STABILITY,
    budget_ns: int | None = None,
) -> dict[str, Any]:
    """Replay one verification policy on measured cells for a single candidate."""
    if policy == "tier0_original":
        order = ("t0_anchor",)
    elif policy in ("fixed_early_exit", "exhaustive"):
        order = probes
    elif policy == "cost_aware_static":
        if model is None:
            raise ValueError("cost_aware_static requires a fitted calibration model")
        order = tuple(model["cost_aware_order"])
    else:
        raise ValueError(f"Unknown cascade policy: {policy}")

    executed: list[str] = []
    wall_ns = 0
    first_witness: str | None = None
    first_verdict: str | None = None
    all_witnesses: list[str] = []

    for p in order:
        if p not in cells:
            continue
        if budget_ns is not None and model is not None:
            if model["admission_p75_ns"].get(p, 0) > budget_ns - wall_ns:
                break
        c = cells[p]
        executed.append(p)
        wall_ns += int(c["wall_ns"])
        v = c["verdict"]
        if v in stop_verdicts:
            all_witnesses.append(p)
            if first_witness is None:
                first_witness = p
                first_verdict = v
            if policy != "exhaustive":
                break

    if first_witness is not None:
        decision = "detected_failure"
    elif policy == "tier0_original":
        t0 = cells.get("t0_anchor")
        decision = "screen_pass" if (t0 and t0.get("tier0_upstream_passed")) else "detected_failure"
    elif len(executed) == sum(1 for p in order if p in cells):
        decision = "passed_tested_protocol"
    else:
        decision = "deferred_budget"

    return {
        "policy": policy,
        "decision": decision,
        "first_witness": first_witness,
        "first_verdict": first_verdict,
        "witness_count": len(all_witnesses),
        "probes_executed": len(executed),
        "wall_ns": wall_ns,
        "sequence": executed,
    }


def adaptive_calibration_diagnostic(
    calibration_rows: list[dict[str, Any]],
    *,
    stop_verdicts: frozenset[str] = FAIL_VERDICTS_WITH_STABILITY,
) -> dict[str, Any]:
    """Phase 4 prerequisite check: do passing Tier-0 numerical error bins predict downstream failure?

    If anchor-passing candidates collapse into a single residual bin or show no separation
    in downstream failure rate across bins, adaptive residual scheduling is NOT justified.
    """
    bins: dict[str, list[int]] = defaultdict(list)
    for row in calibration_rows:
        t0 = row["cells"].get("t0_anchor")
        if not t0 or not t0.get("tier0_upstream_passed"):
            continue
        # Bin Tier-0 passing max_abs_finite_error
        err = t0.get("max_abs_finite_error")
        if err is None:
            b = "missing"
        elif err == 0.0:
            b = "exact_zero"
        elif err < 1e-6:
            b = "lt_1e-6"
        elif err < 1e-4:
            b = "1e-6_to_1e-4"
        else:
            b = "ge_1e-4"
        downstream_fail = int(
            any(
                c["verdict"] in stop_verdicts
                for p, c in row["cells"].items()
                if PROBE_TIER.get(p, 0) > 0
            )
        )
        bins[b].append(downstream_fail)

    bin_summary = {
        b: {"n": len(vals), "downstream_failures": sum(vals), "rate": sum(vals) / len(vals)}
        for b, vals in sorted(bins.items())
    }
    non_empty_bins = [v for v in bin_summary.values() if v["n"] >= 3]
    rates = [v["rate"] for v in non_empty_bins]
    spread = (max(rates) - min(rates)) if len(rates) >= 2 else 0.0
    return {
        "anchor_passing_n": sum(len(v) for v in bins.values()),
        "bins": bin_summary,
        "populated_bins_ge_3": len(non_empty_bins),
        "rate_spread_across_bins": round(spread, 4),
        "supports_adaptive_scheduling": bool(len(non_empty_bins) >= 2 and spread >= 0.25),
    }

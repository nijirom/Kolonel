"""Generate publication-quality Phase 7 SVG & PNG figures from immutable JSON receipts (CPU only)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_pilot_figures(stats_path: Path, out_dir: Path, *, title_suffix: str = "") -> list[Path]:
    """Render four research-quality figures from pilot_stats.json or confirmatory_report.json."""
    raw: dict[str, Any] = json.loads(stats_path.read_text(encoding="utf-8"))
    if "evaluation_summary" in raw:
        st = dict(raw["evaluation_summary"])
        oos = raw.get("out_of_sample_cascade_replay", {})
        if "strict_plus_stability" in oos:
            st["cascade_replay"] = oos["strict_plus_stability"]
        if "all_semantic" in oos:
            st["cascade_replay_all_semantic"] = oos["all_semantic"]
    else:
        st = raw
    out_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    suffix = f" ({title_suffix})" if title_suffix else ""

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # --- Fig 1: Probe marginal detection yield (Tier-0 passes) ---
    pm = st["probe_marginal_yield"]
    probes = list(pm.keys())
    strict_vals = [pm[p]["standalone_strict_on_t0_pass"] for p in probes]
    all_vals = [pm[p]["standalone_all_semantic_on_t0_pass"] for p in probes]
    uniq_vals = [pm[p]["unique_witnesses_all_semantic"] for p in probes]

    fig, ax = plt.subplots(figsize=(11, 4.4))
    x = np.arange(len(probes))
    ax.bar(x, all_vals, width=0.72, color="#8fb5d5", label="All semantic (incl. extended contract)")
    ax.bar(x, strict_vals, width=0.72, color="#1f4e79", label="In-contract + numerical stability")
    ax.scatter(x, uniq_vals, color="#c0392b", zorder=5, s=28, label="Unique-only witness count")
    ax.set_xticks(x)
    ax.set_xticklabels(probes, rotation=42, ha="right", fontsize=8)
    ax.set_ylabel("Failing Tier-0-passing kernels")
    ax.set_title(f"Defect-Detection Yield by Verification Probe{suffix}")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ("svg", "png"):
        p = out_dir / f"fig1_probe_yield.{ext}"
        fig.savefig(p, dpi=200)
        created.append(p)
    plt.close(fig)

    # --- Fig 2: Conditional failure rate by operator family with exact 95% Clopper-Pearson CIs ---
    fams = sorted(st["by_operator_family"].keys())
    strict_rates, strict_lo, strict_hi = [], [], []
    all_rates, all_lo, all_hi = [], [], []
    labels = []
    for f in fams:
        d = st["by_operator_family"][f]
        sc = d["cond_strict_plus_stab_fail"]
        al = d["cond_all_semantic_fail"]
        n = sc["n"]
        labels.append(f"{f}\n(n={n})")
        sr = sc["rate"] or 0.0
        ar = al["rate"] or 0.0
        strict_rates.append(sr * 100.0)
        strict_lo.append(max(0.0, (sr - sc["clopper_pearson_95"][0]) * 100.0))
        strict_hi.append(max(0.0, (sc["clopper_pearson_95"][1] - sr) * 100.0))
        all_rates.append(ar * 100.0)
        all_lo.append(max(0.0, (ar - al["clopper_pearson_95"][0]) * 100.0))
        all_hi.append(max(0.0, (al["clopper_pearson_95"][1] - ar) * 100.0))

    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    x = np.arange(len(fams))
    w = 0.36
    ax.bar(x - w / 2, strict_rates, width=w, yerr=[strict_lo, strict_hi], capsize=3,
           color="#1f4e79", label="In-contract + stability", error_kw={"lw": 1.0})
    ax.bar(x + w / 2, all_rates, width=w, yerr=[all_lo, all_hi], capsize=3,
           color="#8fb5d5", label="All semantic (incl. extended)", error_kw={"lw": 1.0})
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Conditional failure rate among Tier-0 passes (%)")
    ax.set_title(f"Failure Rate by Operator Family (95% Clopper-Pearson CIs){suffix}")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ("svg", "png"):
        p = out_dir / f"fig2_family_failures.{ext}"
        fig.savefig(p, dpi=200)
        created.append(p)
    plt.close(fig)

    # --- Fig 3: Speedup survival across verification tiers ---
    surv = st.get("speedup_survival", {}).get("eager_fp32_strict", {})
    if surv:
        stage_names = list(surv.keys())
        short_names = [s.replace("survive_", "").replace("_", "\n") for s in stage_names]
        s_geo = [surv[s]["survivor_geomean_speedup"] or 0.0 for s in stage_names]
        e_geo = [surv[s]["effective_geomean_on_t0_pass"] or 0.0 for s in stage_names]
        counts = [surv[s]["survivor_count"] for s in stage_names]

        fig, ax = plt.subplots(figsize=(8.8, 4.2))
        x = np.arange(len(stage_names))
        ax.plot(x, s_geo, marker="o", lw=2, color="#1f4e79", label="Survivor-only geometric mean speedup")
        ax.plot(x, e_geo, marker="s", lw=2, ls="--", color="#b03a2e", label="Effective geomean (failed -> 1.0x baseline)")
        ax.axhline(1.0, color="#666666", ls=":", lw=1, label="1.0x PyTorch eager FP32 strict")
        for xi, yi, cnt in zip(x, s_geo, counts):
            ax.annotate(f"n={cnt}", (xi, yi), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color="#1f4e79")
        top_y = max(1.12, max([1.0, *s_geo, *e_geo]) * 1.15)
        ax.set_ylim(0.05, top_y)
        ax.set_xticks(x)
        ax.set_xticklabels(short_names, fontsize=8)
        ax.set_ylabel("Speedup vs PyTorch eager FP32 strict (x)")
        ax.set_title(f"Speedup Survival Across Verification Tiers{suffix}")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        for ext in ("svg", "png"):
            p = out_dir / f"fig3_speedup_survival.{ext}"
            fig.savefig(p, dpi=200)
            created.append(p)
        plt.close(fig)

    # --- Fig 4: Cascade efficiency (strict+stability & all-semantic side-by-side) ---
    casc_strict = st.get("cascade_replay", {})
    casc_all = st.get("cascade_replay_all_semantic", {})
    panels = [("In-Contract + Stability", casc_strict)]
    if casc_all:
        panels.append(("All Semantic (incl. Extended)", casc_all))
    if casc_strict:
        fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 4.2))
        if len(panels) == 1:
            axes = [axes]
        colors = {
            "tier0_original": "#7f8c8d",
            "fixed_early_exit": "#2e86c1",
            "cost_aware_static": "#27ae60",
            "exhaustive": "#1f4e79",
        }
        offsets = {
            "tier0_original": (8, 6, "left"),
            "cost_aware_static": (0, -24, "center"),
            "fixed_early_exit": (0, 10, "center"),
            "exhaustive": (8, -22, "left"),
        }
        for ax, (ptitle, casc) in zip(axes, panels):
            xs_p, ys_p = [], []
            for pol, d in casc.items():
                if not isinstance(d, dict) or "total_wall_s" not in d:
                    continue
                xs_p.append(d["total_wall_s"])
                ys_p.append(d["detected_failures"])
                ax.scatter(d["total_wall_s"], d["detected_failures"], s=95, color=colors.get(pol, "#333"), zorder=4)
                dx, dy, ha = offsets.get(pol, (6, 4, "left"))
                ax.annotate(
                    f"{pol}\n({d['total_wall_s']:.1f}s, {d['detected_failures']} det, {d['total_probes']}p)",
                    (d["total_wall_s"], d["detected_failures"]),
                    textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=7.8,
                )
            if xs_p and ys_p:
                xpad = max(8.0, (max(xs_p) - min(xs_p)) * 0.45)
                ypad = max(0.35, (max(ys_p) - min(ys_p)) * 0.28)
                ax.set_xlim(min(xs_p) - xpad * 0.45, max(xs_p) + xpad * 1.15)
                ax.set_ylim(min(ys_p) - ypad, max(ys_p) + ypad)
            ax.set_xlabel("Total single-seed verification wall time (s)")
            ax.set_ylabel("Distinct failing kernels detected")
            ax.set_title(f"{ptitle}{suffix}", fontsize=9.5)
            ax.grid(alpha=0.25)
        fig.tight_layout()
        for ext in ("svg", "png"):
            p = out_dir / f"fig4_cascade_tradeoff.{ext}"
            fig.savefig(p, dpi=200)
            created.append(p)
        plt.close(fig)

    return created


def generate_cross_hw_figure(
    rtx_dir: Path,
    l4_dir: Path,
    t4_dir: Path,
    xhw_ids_path: Path,
    out_dir: Path,
) -> list[Path]:
    """Render Figure 5: 3-architecture cross-hardware transfer & pure-silicon TF32 divergence."""
    out_dir.mkdir(parents=True, exist_ok=True)
    xhw = set(json.loads(xhw_ids_path.read_text(encoding="utf-8"))["candidate_ids"])

    def _load_t0_errs(d: Path) -> dict[str, tuple[float, float]]:
        out: dict[str, tuple[float, float]] = {}
        for ln in (d / "probe_receipts.jsonl").read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            cid = r["candidate_id"]
            if cid not in xhw or r["probe_id"] != "t0_anchor" or cid in out:
                continue
            steps = r["receipt"].get("steps", [])
            if steps:
                e = steps[0].get("oracle_calibrated", {}).get("max_abs_finite_error")
                c = steps[0].get("pytorch_control", {}).get("max_abs_finite_error")
                if e is not None and c is not None:
                    out[cid] = (float(e), float(c))
        return out

    errs_3050 = _load_t0_errs(rtx_dir)
    errs_l4 = _load_t0_errs(l4_dir)
    errs_t4 = _load_t0_errs(t4_dir)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Left panel: Verdict counts across the 3 architectures on identical 48 lineages
    devs = ["Tesla T4\n(SM 7.5, Turing)", "RTX 3050\n(SM 8.6, Ampere)", "NVIDIA L4\n(SM 8.9, Ada)"]
    s_t4 = json.loads((t4_dir / "summary.json").read_text(encoding="utf-8"))["candidates"]
    s_3050 = {k: v for k, v in json.loads((rtx_dir / "summary.json").read_text(encoding="utf-8"))["candidates"].items() if k in xhw}
    s_l4 = json.loads((l4_dir / "summary.json").read_text(encoding="utf-8"))["candidates"]
    all_s = [s_t4, s_3050, s_l4]

    cats = [
        ("passed_tested_protocol", "Passed full protocol", "#27ae60"),
        ("extended_contract_failure", "Extended contract only", "#8fb5d5"),
        ("confirmed_in_contract_failure", "Confirmed in-contract fail", "#1f4e79"),
        ("execution_failure", "Execution trap / deadlock", "#c0392b"),
        ("compilation_failure", "NVRTC compile failure", "#7f8c8d"),
    ]
    x = np.arange(len(devs))
    bottom = np.zeros(len(devs))
    for key, label, col in cats:
        vals = np.array([sum(1 for v in s.values() if v["overall_verdict"] == key) for s in all_s])
        ax1.bar(x, vals, bottom=bottom, width=0.56, color=col, label=label)
        for xi, bi, vi in zip(x, bottom, vals):
            if vi >= 4:
                ax1.text(xi, bi + vi / 2, str(int(vi)), ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        bottom += vals
    ax1.set_xticks(x)
    ax1.set_xticklabels(devs, fontsize=8.5)
    ax1.set_ylim(0, 63)
    ax1.set_ylabel("Lineages (pre-registered n=48 subset)")
    ax1.set_title("Verdict Distribution Across 3 GPU Architectures")
    ax1.legend(frameon=False, fontsize=7.5, loc="upper center", ncol=2)

    # Right panel: Log-scale max_abs_finite_error of the 4 Triton tl.dot kernels across SM 7.5 / SM 8.6 / SM 8.9
    tl_cids = [
        ("kb_v3.Claude_Opus_4_6.B200.L1.T1.r1742", "Opus 4.6\nL1.T1 (sq matmul)"),
        ("kb_v3.Qwen3_5_397B_A17B.H100.L1.T3.r1062", "Qwen3.5\nL1.T3 (bmm)"),
        ("kb_v3.Gemini_3_Flash_Preview.RTX3090.L2.T86.r26", "Gemini 3 Flash\nL2.T86 r26"),
        ("kb_v3.Gemini_3_Flash_Preview.B200.L2.T86.r123", "Gemini 3 Flash\nL2.T86 r123*"),
    ]
    x2 = np.arange(len(tl_cids))
    w = 0.21
    v_ctrl = [errs_t4[c][1] for c, _ in tl_cids]
    v_t4 = [errs_t4[c][0] for c, _ in tl_cids]
    v_3050 = [errs_3050[c][0] for c, _ in tl_cids]
    v_l4 = [errs_l4[c][0] for c, _ in tl_cids]

    ax2.bar(x2 - 1.5 * w, v_ctrl, width=w, color="#95a5a6", label="PyTorch FP32 control")
    ax2.bar(x2 - 0.5 * w, v_t4, width=w, color="#27ae60", label="T4 SM 7.5 (FP32 fallback)")
    ax2.bar(x2 + 0.5 * w, v_3050, width=w, color="#2e86c1", label="RTX 3050 SM 8.6 (TF32)")
    ax2.bar(x2 + 1.5 * w, v_l4, width=w, color="#1f4e79", label="L4 SM 8.9 (TF32)")
    ax2.set_yscale("log")
    ax2.set_ylim(1e-6, 1.5)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in tl_cids], fontsize=8)
    ax2.set_ylabel("Anchor max |actual - FP64 ref| (log scale)")
    ax2.set_title("Pure-Silicon TF32 Error Jump: SM 7.5 vs. SM 8.6 / SM 8.9")
    ax2.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax2.grid(axis="y", alpha=0.25)

    for xi, e_t4, e_l4 in zip(x2, v_t4, v_l4):
        ratio = e_l4 / max(e_t4, 1e-12)
        ax2.annotate(f"{ratio:.0f}x", (xi + 1.0 * w, e_l4), textcoords="offset points", xytext=(0, 4),
                     ha="center", fontsize=8, fontweight="bold", color="#c0392b")

    fig.tight_layout()
    created: list[Path] = []
    for ext in ("svg", "png"):
        p = out_dir / f"fig5_cross_hardware.{ext}"
        fig.savefig(p, dpi=200)
        created.append(p)
    plt.close(fig)
    return created


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stats_json", type=Path)
    p.add_argument("--out", type=Path, default=Path("results/phase7/report"))
    p.add_argument("--title", type=str, default="Pilot RTX 3050")
    args = p.parse_args()
    paths = generate_pilot_figures(args.stats_json, args.out, title_suffix=args.title)
    print("Generated figures:", [str(x) for x in paths])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

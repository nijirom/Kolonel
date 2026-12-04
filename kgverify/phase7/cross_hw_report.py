"""Cross-hardware transfer analyzer: merge local + Colab GPU ledgers into 5-class transfer tables."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

from .pilot_manifest import load_manifest
from .runner import restore_checkpoint_bundle
from .stats import cohens_kappa_and_mcnemar


def classify_hardware_transfer(
    summary_a: dict[str, Any],
    summary_b: dict[str, Any],
    receipts_a: dict[tuple[str, str], dict[str, Any]],
    receipts_b: dict[tuple[str, str], dict[str, Any]],
    *,
    label_a: str,
    label_b: str,
) -> dict[str, Any]:
    """Compare two hardware runs on identical candidates and assign 5-class transfer taxonomy."""
    cands_a = summary_a.get("candidates", {})
    cands_b = summary_b.get("candidates", {})
    common = sorted(set(cands_a) & set(cands_b))

    va = {c: cands_a[c]["overall_verdict"] for c in common}
    vb = {c: cands_b[c]["overall_verdict"] for c in common}
    agreement = cohens_kappa_and_mcnemar(va, vb)

    rows: list[dict[str, Any]] = []
    class_counts: Counter[str] = Counter()

    for cid in common:
        ver_a, ver_b = va[cid], vb[cid]
        fail_a = set(cands_a[cid].get("failed_probes", []))
        fail_b = set(cands_b[cid].get("failed_probes", []))

        if ver_a == "passed_tested_protocol" and ver_b == "passed_tested_protocol":
            t_class = "numerical_diff_within_tolerance"
            note = "Passed full tested protocol on both architectures."
        elif ver_a == ver_b and ver_a in ("compilation_failure",):
            t_class = "compiler_or_toolchain_dependent_failure"
            note = "Failed compilation on both toolchains."
        elif "compilation_failure" in (ver_a, ver_b) and ver_a != ver_b:
            t_class = "compiler_or_toolchain_dependent_failure"
            note = f"Compiled on one toolchain ({label_a}={ver_a}, {label_b}={ver_b})."
        elif ver_a == ver_b:
            t_class = "hardware_independent_failure"
            note = f"Identical verdict ({ver_a}); shared failing probes={sorted(fail_a & fail_b)}."
        else:
            # Check if one failed due to unsupported SM/arch error
            reasons = " ".join(
                str(r.get("reason", ""))
                for r in (receipts_a.get((cid, "t0_anchor"), {}), receipts_b.get((cid, "t0_anchor"), {}))
            ).lower()
            if "sm_" in reasons or "unsupported architecture" in reasons or "ptx" in reasons:
                t_class = "unsupported_architecture"
            elif "nvrtc" in reasons or "triton" in reasons or "compile" in reasons:
                t_class = "compiler_or_toolchain_dependent_failure"
            else:
                t_class = "hardware_specific_failure"
            note = f"Discrepant verdicts: {label_a}={ver_a} (failed={sorted(fail_a)}) vs {label_b}={ver_b} (failed={sorted(fail_b)})."

        class_counts[t_class] += 1
        rows.append({
            "candidate_id": cid,
            label_a: ver_a,
            label_b: ver_b,
            "transfer_class": t_class,
            "note": note,
        })

    return {
        "device_a": {"label": label_a, "environment": summary_a.get("environment")},
        "device_b": {"label": label_b, "environment": summary_b.get("environment")},
        "agreement": agreement,
        "transfer_class_counts": dict(class_counts),
        "per_candidate": rows,
    }


def _load_first_seed_receipts(run_dir: Path) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    p = run_dir / "probe_receipts.jsonl"
    if not p.is_file():
        return out
    for ln in p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        key = (r["candidate_id"], r["probe_id"])
        if key not in out:
            out[key] = r.get("receipt", {})
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir-a", type=Path, required=True)
    p.add_argument("--label-a", type=str, default="RTX_3050_SM86")
    p.add_argument("--dir-b", type=Path, required=True, help="Directory or .tar.gz checkpoint bundle")
    p.add_argument("--label-b", type=str, default="Colab_GPU")
    p.add_argument("--expected-sha256", type=str, default=None)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    dir_b = args.dir_b
    if dir_b.is_file() and dir_b.name.endswith(".tar.gz"):
        unpacked = args.out.parent / f"restored_{args.label_b}"
        restore_checkpoint_bundle(dir_b, unpacked, expected_sha256=args.expected_sha256)
        dir_b = unpacked

    sum_a = json.loads((args.dir_a / "summary.json").read_text(encoding="utf-8"))
    sum_b = json.loads((dir_b / "summary.json").read_text(encoding="utf-8"))
    res = classify_hardware_transfer(
        sum_a, sum_b,
        _load_first_seed_receipts(args.dir_a),
        _load_first_seed_receipts(dir_b),
        label_a=args.label_a,
        label_b=args.label_b,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"agreement": res["agreement"], "transfer_class_counts": res["transfer_class_counts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

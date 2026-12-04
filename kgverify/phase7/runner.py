"""Resumable SQLite-backed Phase 7 campaign runner with crash recovery and batching.

Executes each reviewed candidate in an isolated child worker subprocess with a hard
wall-clock timeout, persists atomic per-cell checkpoints, tracks environment identity,
and exports immutable JSONL receipts and checksummed tar.gz checkpoint bundles.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
from time import perf_counter_ns
from typing import Any

import torch

from .controls import CONTROL_SOURCES, build_control_records
from .schema import (
    ALL_PROBES,
    CandidateRecord,
    EVAL_SEEDS,
    PILOT_SEEDS,
    PROBE_TIER,
    PROTOCOL_VERSION,
    canonical_json,
    sha256_bytes,
    sha256_text,
)


_SENSITIVE_ENV_PREFIXES = (
    "HF_TOKEN", "HUGGING_FACE", "OPENAI_", "ANTHROPIC_", "GOOGLE_API",
    "GEMINI_", "AWS_", "GCP_", "AZURE_", "GITHUB_TOKEN", "GH_TOKEN",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _query_nvidia_smi() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=driver_version,name,memory.total,memory.used,utilization.gpu,temperature.gpu,clocks.gr",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip().splitlines()
        if not out:
            return {}
        parts = [p.strip() for p in out[0].split(",")]
        return {
            "driver_version": parts[0] if len(parts) > 0 else None,
            "gpu_name": parts[1] if len(parts) > 1 else None,
            "memory_total_mib": int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else None,
            "memory_used_mib": int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else None,
            "utilization_gpu_pct": int(parts[4]) if len(parts) > 4 and parts[4].isdigit() else None,
            "temperature_c": int(parts[5]) if len(parts) > 5 and parts[5].isdigit() else None,
            "clock_gr_mhz": int(parts[6]) if len(parts) > 6 and parts[6].isdigit() else None,
        }
    except Exception:
        return {}


def capture_environment() -> dict[str, Any]:
    """Capture full immutable hardware + toolchain fingerprint. Fails closed without 1 CUDA GPU."""
    if not torch.version.cuda or not torch.cuda.is_available():
        raise RuntimeError("Phase 7 runner requires a visible NVIDIA CUDA GPU; no CPU fallback")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select exactly one GPU via CUDA_VISIBLE_DEVICES before running")
    p = torch.cuda.get_device_properties(0)
    smi = _query_nvidia_smi()

    triton_dist = "triton-windows" if os.name == "nt" else "triton"
    try:
        triton_ver = metadata.version(triton_dist)
    except metadata.PackageNotFoundError:
        triton_ver = None

    nvrtc_ver = None
    driver_api = None
    cuda_bindings_ver = None
    try:
        cuda_bindings_ver = metadata.version("cuda-bindings")
        from cuda.bindings import driver as cu, nvrtc as nv
        nvrtc_ver = list(nv.nvrtcVersion()[1:])
        driver_api = int(cu.cuDriverGetVersion()[1])
    except Exception:
        pass

    nvcc_ver = None
    try:
        nvcc_out = subprocess.check_output(["nvcc", "--version"], text=True, stderr=subprocess.DEVNULL, timeout=5)
        for line in nvcc_out.splitlines():
            if "release" in line:
                nvcc_ver = line.strip()
                break
    except Exception:
        pass

    return {
        "gpu": {
            "name": p.name,
            "sm": [p.major, p.minor],
            "sm_count": p.multi_processor_count,
            "total_bytes": p.total_memory,
            "driver_version": smi.get("driver_version"),
        },
        "os": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
        "cuda_bindings": cuda_bindings_ver,
        "driver_api": driver_api,
        "nvrtc_version": nvrtc_ver,
        "nvcc_version": nvcc_ver,
        "triton_distribution": triton_dist,
        "triton_version": triton_ver,
        "numpy": metadata.version("numpy"),
    }


def _sanitized_worker_env(triton_cache_dir: Path) -> dict[str, str]:
    """Strip common API/cloud credentials before launching a candidate worker subprocess."""
    import shutil

    env = {
        k: v
        for k, v in os.environ.items()
        if not any(k.upper().startswith(pref) for pref in _SENSITIVE_ENV_PREFIXES)
    }
    env["TRITON_CACHE_DIR"] = str(triton_cache_dir)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    if os.name == "nt" and not env.get("CC"):
        gcc = shutil.which("gcc")
        if gcc:
            env["CC"] = gcc
    return env


def _code_fingerprints() -> dict[str, str]:
    root = Path(__file__).parent
    files = ("schema.py", "contracts.py", "probes.py", "controls.py", "launcher.py", "measure.py", "_worker.py", "runner.py")
    return {f: sha256_bytes((root / f).read_bytes()) for f in files if (root / f).is_file()}


_DB_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS campaign (
        id INTEGER PRIMARY KEY CHECK(id=1),
        manifest TEXT NOT NULL,
        created_utc TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS budgets (
        seq INTEGER PRIMARY KEY AUTOINCREMENT,
        utc TEXT NOT NULL,
        limit_ns INTEGER NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS candidate_attempts (
        attempt_id INTEGER PRIMARY KEY AUTOINCREMENT,
        candidate_id TEXT NOT NULL,
        state TEXT NOT NULL CHECK(state IN ('running','completed','error','timeout','lost')),
        started_utc TEXT NOT NULL,
        ended_utc TEXT,
        charged_ns INTEGER NOT NULL,
        observed_ns INTEGER,
        charge_basis TEXT NOT NULL,
        compile_status TEXT,
        build_meta TEXT,
        telemetry TEXT,
        detail TEXT
    )""",
    """CREATE TABLE IF NOT EXISTS probe_cells (
        candidate_id TEXT NOT NULL,
        probe_id TEXT NOT NULL,
        seed INTEGER NOT NULL,
        verdict TEXT NOT NULL,
        wall_ns INTEGER NOT NULL,
        receipt TEXT NOT NULL,
        recorded_utc TEXT NOT NULL,
        PRIMARY KEY (candidate_id, probe_id, seed)
    )""",
    """CREATE TABLE IF NOT EXISTS timing_cells (
        candidate_id TEXT NOT NULL,
        seed INTEGER NOT NULL,
        receipt TEXT NOT NULL,
        recorded_utc TEXT NOT NULL,
        PRIMARY KEY (candidate_id, seed)
    )""",
)


class Phase7Runner:
    """Crash-consistent, resumable runner for Phase 7 controls and reviewed archive manifests."""

    def __init__(self, out_dir: Path, *, budget_s: float = 1800.0, compile_cache_dir: Path | None = None) -> None:
        if not math.isfinite(budget_s) or not 0 < budget_s <= 86400 * 7:
            raise ValueError("budget_s must be finite and positive")
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.out_dir / "phase7_ledger.sqlite3"
        self.budget_ns = int(budget_s * 1e9)
        self.compile_cache_dir = Path(compile_cache_dir) if compile_cache_dir else (self.out_dir / "compile_cache")
        self.compile_cache_dir.mkdir(parents=True, exist_ok=True)
        self.env = capture_environment()
        self.manifest = {
            "protocol": PROTOCOL_VERSION,
            "environment": self.env,
            "code_sha256": _code_fingerprints(),
        }
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.db_path, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA synchronous=FULL")
        return db

    def _init_db(self) -> None:
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            for stmt in _DB_SCHEMA:
                db.execute(stmt)
            row = db.execute("SELECT manifest FROM campaign WHERE id=1").fetchone()
            encoded = canonical_json(self.manifest)
            if row is None:
                db.execute("INSERT INTO campaign VALUES (1, ?, ?)", (encoded, _utc_now()))
            else:
                existing = json.loads(row["manifest"])
                # Compare environment GPU + protocol; record drift loudly instead of silently pooling!
                if existing["protocol"] != self.manifest["protocol"] or existing["environment"]["gpu"] != self.manifest["environment"]["gpu"]:
                    db.rollback()
                    raise ValueError(
                        "Hardware GPU or protocol changed; preserve this ledger and select a fresh output directory."
                    )
            # Recover any unclosed running attempts as 'lost' (retaining conservative reservation charge)
            db.execute(
                "UPDATE candidate_attempts SET state='lost', charge_basis='estimated_lost_reservation', ended_utc=? WHERE state='running'",
                (_utc_now(),),
            )
            last_b = db.execute("SELECT limit_ns FROM budgets ORDER BY seq DESC LIMIT 1").fetchone()
            if last_b is None or int(last_b["limit_ns"]) != self.budget_ns:
                db.execute("INSERT INTO budgets(utc, limit_ns) VALUES (?, ?)", (_utc_now(), self.budget_ns))
            db.commit()

    def charged_ns(self) -> int:
        with closing(self._connect()) as db:
            val = db.execute("SELECT COALESCE(SUM(charged_ns), 0) FROM candidate_attempts").fetchone()[0]
            return int(val)

    def completed_cells(self) -> set[tuple[str, str, int]]:
        with closing(self._connect()) as db:
            return {
                (r["candidate_id"], r["probe_id"], int(r["seed"]))
                for r in db.execute("SELECT candidate_id, probe_id, seed FROM probe_cells")
            }

    def completed_timings(self) -> set[tuple[str, int]]:
        with closing(self._connect()) as db:
            return {
                (r["candidate_id"], int(r["seed"]))
                for r in db.execute("SELECT candidate_id, seed FROM timing_cells")
            }

    def run_candidates(
        self,
        records: list[CandidateRecord],
        device_units: dict[str, str],
        *,
        seeds: tuple[int, ...] = PILOT_SEEDS,
        max_tier: int = 3,
        run_timing: bool = True,
        include_compile_baseline: bool = False,
        per_candidate_timeout_s: float = 180.0,
    ) -> dict[str, Any]:
        """Run all pending (candidate, probe, seed) cells in isolated subprocesses."""
        target_probes = [p for p in ALL_PROBES if PROBE_TIER[p] <= max_tier]
        done_probes = self.completed_cells()
        done_timings = self.completed_timings()

        # Group by task_id for predictable locality
        ordered = sorted(records, key=lambda r: (r.split != "control", r.task_id, r.candidate_id))
        executed = 0
        skipped = 0
        stopped_budget = False

        def _is_large_workload(r: CandidateRecord) -> bool:
            if r.contract.estimated_vram_bytes >= 256 * 1024 * 1024:
                return True
            bs = r.benchmark_shapes
            if r.operator_family in ("matmul", "fused") and len(bs) >= 2 and len(bs[0]) >= 2:
                out_e = bs[0][0] * bs[1][0] if r.operator_family == "fused" else bs[0][0] * bs[1][-1]
                if out_e >= 32_000_000:
                    return True
            return False

        for rec in ordered:
            # For large working-set kernels (input or output >= 128-256 MiB), dispatch one seed per subprocess
            # with a 300s per-seed timeout window so large CPU FP64 oracles never trigger false timeouts.
            large_w = _is_large_workload(rec)
            eff_timeout_s = max(per_candidate_timeout_s, 300.0) if large_w else per_candidate_timeout_s
            seed_groups: list[tuple[tuple[int, ...], bool]] = []
            if large_w and len(seeds) > 1:
                for idx_s, s in enumerate(seeds):
                    seed_groups.append(((s,), run_timing and idx_s == 0))
            else:
                seed_groups.append((tuple(seeds), run_timing))

            any_pending_for_rec = False
            for seed_chunk, chunk_wants_timing in seed_groups:
                pending_probes = [
                    {"probe_id": p, "seed": s}
                    for s in seed_chunk
                    for p in target_probes
                    if (rec.candidate_id, p, s) not in done_probes
                ]
                need_timing = chunk_wants_timing and (rec.candidate_id, seeds[0]) not in done_timings
                if not pending_probes and not need_timing:
                    continue
                any_pending_for_rec = True

                spent = self.charged_ns()
                remaining_ns = self.budget_ns - spent
                if remaining_ns <= 0:
                    stopped_budget = True
                    break

                # Reserve attempt durably before spawning worker subprocess
                reserve_ns = min(remaining_ns, int(eff_timeout_s * 1e9))
                with closing(self._connect()) as db:
                    db.execute("BEGIN IMMEDIATE")
                    cur = db.execute(
                        """INSERT INTO candidate_attempts
                           (candidate_id, state, started_utc, charged_ns, observed_ns, charge_basis)
                           VALUES (?, 'running', ?, ?, NULL, 'reservation')""",
                        (rec.candidate_id, _utc_now(), reserve_ns),
                    )
                    attempt_id = int(cur.lastrowid)
                    db.commit()

                unit_src = device_units.get(rec.candidate_id, "")
                t0 = perf_counter_ns()
                smi_before = _query_nvidia_smi()
                state = "error"
                compile_status = None
                build_meta = None
                detail = None

                with tempfile.TemporaryDirectory(prefix="kolonel_p7_") as tmp:
                    tmp_path = Path(tmp)
                    unit_path = tmp_path / "device_unit.txt"
                    unit_path.write_text(unit_src, encoding="utf-8")
                    job_path = tmp_path / "job.json"
                    res_path = tmp_path / "result.json"

                    triton_env_key = sha256_text(
                        canonical_json({
                            "sm": self.env["gpu"]["sm"],
                            "triton": self.env["triton_version"],
                            "torch": self.env["torch"],
                        })
                    )[:8]
                    # Keep Triton cache path short to stay well under Windows 260-char MAX_PATH.
                    triton_cache = (Path(tempfile.gettempdir()) / f"kg7t_{triton_env_key}") if os.name == "nt" else (self.compile_cache_dir / "t" / triton_env_key)
                    triton_cache.mkdir(parents=True, exist_ok=True)

                    job_payload = {
                        "candidate": rec.to_dict(),
                        "device_unit_path": str(unit_path),
                        "compile_cache_dir": str(self.compile_cache_dir),
                        "probes": pending_probes,
                        "run_timing": need_timing,
                        "timing_seed": seeds[0],
                        "include_compile_baseline": include_compile_baseline,
                    }
                    job_path.write_text(json.dumps(job_payload, allow_nan=False), encoding="utf-8")

                    timeout_s = min(eff_timeout_s, max(10.0, remaining_ns / 1e9))
                    try:
                        proc = subprocess.run(
                            [sys.executable, "-m", "kgverify.phase7._worker", str(job_path), str(res_path)],
                            env=_sanitized_worker_env(triton_cache),
                            capture_output=True,
                            text=True,
                            errors="replace",
                            timeout=timeout_s,
                        )
                        if proc.returncode != 0 or not res_path.is_file():
                            state = "error"
                            detail = f"worker exit={proc.returncode}: {(proc.stderr or proc.stdout)[-1000:]}"
                            elapsed_once = perf_counter_ns() - t0
                            charged_seeds: set[int] = set()
                            with closing(self._connect()) as db:
                                db.execute("BEGIN IMMEDIATE")
                                now = _utc_now()
                                for pr in pending_probes:
                                    s_val = int(pr["seed"])
                                    cell_wall = elapsed_once if s_val not in charged_seeds else 0
                                    charged_seeds.add(s_val)
                                    db.execute(
                                        "INSERT OR IGNORE INTO probe_cells VALUES (?,?,?,?,?,?,?)",
                                        (
                                            rec.candidate_id, pr["probe_id"], s_val, "execution_failure",
                                            cell_wall,
                                            json.dumps({"verdict": "execution_failure", "reason": detail, "steps": []}),
                                            now,
                                        ),
                                    )
                                db.commit()
                        else:
                            result = json.loads(res_path.read_text(encoding="utf-8"))
                            compile_status = result.get("compile_status")
                            build_meta = result.get("build_meta")
                            state = "completed"
                            now = _utc_now()
                            with closing(self._connect()) as db:
                                db.execute("BEGIN IMMEDIATE")
                                if compile_status in ("compilation_failure", "execution_failure", "preflight_rejected"):
                                    detail = result.get("compile_error")
                                    v_fail = "compilation_failure" if compile_status == "compilation_failure" else "execution_failure"
                                    elapsed_once = perf_counter_ns() - t0
                                    charged_seeds_c: set[int] = set()
                                    for pr in pending_probes:
                                        s_val = int(pr["seed"])
                                        cell_wall = elapsed_once if s_val not in charged_seeds_c else 0
                                        charged_seeds_c.add(s_val)
                                        db.execute(
                                            "INSERT OR REPLACE INTO probe_cells VALUES (?,?,?,?,?,?,?)",
                                            (
                                                rec.candidate_id, pr["probe_id"], s_val, v_fail,
                                                cell_wall,
                                                json.dumps({"verdict": v_fail, "reason": detail, "steps": []}),
                                                now,
                                            ),
                                        )
                                else:
                                    for pr in result.get("probe_results", []):
                                        rcpt = pr["receipt"]
                                        db.execute(
                                            "INSERT OR REPLACE INTO probe_cells VALUES (?,?,?,?,?,?,?)",
                                            (
                                                rec.candidate_id, pr["probe_id"], int(pr["seed"]), rcpt["verdict"],
                                                int(pr["wall_ns"]), json.dumps(rcpt, allow_nan=False), now,
                                            ),
                                        )
                                        done_probes.add((rec.candidate_id, pr["probe_id"], int(pr["seed"])))
                                    if result.get("timing") is not None:
                                        db.execute(
                                            "INSERT OR REPLACE INTO timing_cells VALUES (?,?,?,?)",
                                            (rec.candidate_id, seeds[0], json.dumps(result["timing"], allow_nan=False), now),
                                        )
                                        done_timings.add((rec.candidate_id, seeds[0]))
                                db.commit()
                    except subprocess.TimeoutExpired:
                        state = "timeout"
                        detail = f"worker_timeout_after_{timeout_s:.1f}s"
                        elapsed_once = perf_counter_ns() - t0
                        charged_seeds_t: set[int] = set()
                        with closing(self._connect()) as db:
                            db.execute("BEGIN IMMEDIATE")
                            now = _utc_now()
                            for pr in pending_probes:
                                s_val = int(pr["seed"])
                                cell_wall = elapsed_once if s_val not in charged_seeds_t else 0
                                charged_seeds_t.add(s_val)
                                db.execute(
                                    "INSERT OR IGNORE INTO probe_cells VALUES (?,?,?,?,?,?,?)",
                                    (
                                        rec.candidate_id, pr["probe_id"], s_val, "execution_failure",
                                        cell_wall,
                                        json.dumps({"verdict": "execution_failure", "reason": detail, "steps": []}),
                                        now,
                                    ),
                                )
                            db.commit()

                elapsed_ns = perf_counter_ns() - t0
                smi_after = _query_nvidia_smi()
                with closing(self._connect()) as db:
                    db.execute("BEGIN IMMEDIATE")
                    db.execute(
                        """UPDATE candidate_attempts
                           SET state=?, ended_utc=?, charged_ns=?, observed_ns=?, charge_basis='observed_host_wall',
                               compile_status=?, build_meta=?, telemetry=?, detail=?
                           WHERE attempt_id=?""",
                        (
                            state, _utc_now(), elapsed_ns, elapsed_ns, compile_status,
                            json.dumps(build_meta, allow_nan=False) if build_meta is not None else None,
                            json.dumps({"before": smi_before, "after": smi_after}, allow_nan=False),
                            detail, attempt_id,
                        ),
                    )
                    db.commit()
                # If compilation failed on seed 0, record compilation_failure for remaining seeds without spawning again
                if compile_status == "compilation_failure":
                    with closing(self._connect()) as db:
                        db.execute("BEGIN IMMEDIATE")
                        now = _utc_now()
                        for rem_s in seeds:
                            for p in target_probes:
                                if (rec.candidate_id, p, rem_s) not in done_probes:
                                    db.execute(
                                        "INSERT OR IGNORE INTO probe_cells VALUES (?,?,?,?,?,?,?)",
                                        (
                                            rec.candidate_id, p, rem_s, "compilation_failure",
                                            elapsed_ns if p == target_probes[0] else 0,
                                            json.dumps({"verdict": "compilation_failure", "reason": detail, "steps": []}),
                                            now,
                                        ),
                                    )
                                    done_probes.add((rec.candidate_id, p, rem_s))
                        db.commit()
                    break

            if stopped_budget:
                break
            if any_pending_for_rec:
                executed += 1
            else:
                skipped += 1

        return self.export_receipts(executed=executed, skipped=skipped, stopped_budget=stopped_budget)

    def export_receipts(self, *, executed: int = 0, skipped: int = 0, stopped_budget: bool = False) -> dict[str, Any]:
        """Export machine-readable JSONL receipts and summary from SQLite (never mutates DB)."""
        with closing(self._connect()) as db:
            attempts = [dict(r) for r in db.execute("SELECT * FROM candidate_attempts ORDER BY attempt_id")]
            probes = [dict(r) for r in db.execute("SELECT * FROM probe_cells ORDER BY candidate_id, seed, probe_id")]
            timings = [dict(r) for r in db.execute("SELECT * FROM timing_cells ORDER BY candidate_id, seed")]

        with (self.out_dir / "probe_receipts.jsonl").open("w", encoding="utf-8") as f:
            for r in probes:
                f.write(
                    json.dumps(
                        {
                            "candidate_id": r["candidate_id"],
                            "probe_id": r["probe_id"],
                            "seed": r["seed"],
                            "verdict": r["verdict"],
                            "wall_ns": r["wall_ns"],
                            "recorded_utc": r["recorded_utc"],
                            "receipt": json.loads(r["receipt"]),
                        },
                        allow_nan=False,
                    )
                    + "\n"
                )
        with (self.out_dir / "timing_receipts.jsonl").open("w", encoding="utf-8") as f:
            for r in timings:
                f.write(
                    json.dumps(
                        {
                            "candidate_id": r["candidate_id"],
                            "seed": r["seed"],
                            "recorded_utc": r["recorded_utc"],
                            "timing": json.loads(r["receipt"]),
                        },
                        allow_nan=False,
                    )
                    + "\n"
                )

        # Roll up candidate-level verdicts
        by_cand: dict[str, list[dict[str, Any]]] = {}
        for r in probes:
            by_cand.setdefault(r["candidate_id"], []).append(r)

        cand_summary: dict[str, dict[str, Any]] = {}
        for cid, cells in by_cand.items():
            verdicts = [c["verdict"] for c in cells]
            t0_cells = [c for c in cells if c["probe_id"] == "t0_anchor"]
            t0_upstream_pass = bool(t0_cells) and all(
                json.loads(c["receipt"]).get("tier0_upstream_passed") is True for c in t0_cells
            )
            # Precedence order for candidate-level roll-up
            if "compilation_failure" in verdicts:
                overall = "compilation_failure"
            elif "execution_failure" in verdicts:
                overall = "execution_failure"
            elif "confirmed_in_contract_failure" in verdicts:
                overall = "confirmed_in_contract_failure"
            elif "numerical_instability" in verdicts:
                overall = "numerical_instability"
            elif "extended_contract_failure" in verdicts:
                overall = "extended_contract_failure"
            elif "inconclusive" in verdicts:
                overall = "inconclusive"
            elif any(v == "passed_tested_protocol" for v in verdicts):
                overall = "passed_tested_protocol"
            else:
                overall = "unsupported_input"

            failed_probes = sorted({
                c["probe_id"] for c in cells
                if c["verdict"] not in ("passed_tested_protocol", "unsupported_input")
            })
            cand_summary[cid] = {
                "overall_verdict": overall,
                "tier0_upstream_pass": t0_upstream_pass,
                "cells_recorded": len(cells),
                "failed_probes": failed_probes,
                "probe_wall_ms": round(sum(c["wall_ns"] for c in cells) / 1e6, 3),
            }

        summary = {
            "protocol": PROTOCOL_VERSION,
            "environment": self.env,
            "executed_candidates_this_call": executed,
            "skipped_completed_this_call": skipped,
            "stopped_on_budget": stopped_budget,
            "total_charged_wall_s": round(sum(a["charged_ns"] for a in attempts) / 1e9, 4),
            "attempts_total": len(attempts),
            "probe_cells_total": len(probes),
            "timing_cells_total": len(timings),
            "candidates": cand_summary,
        }
        tmp = self.out_dir / "summary.json.tmp"
        tmp.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        tmp.replace(self.out_dir / "summary.json")
        return summary


def export_checkpoint_bundle(out_dir: Path, bundle_path: Path) -> str:
    """Create a checksummed tar.gz archive of the SQLite ledger and JSONL exports (for Colab transfer)."""
    out_dir = Path(out_dir)
    bundle_path = Path(bundle_path)
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_path, "w:gz") as tar:
        for fname in ("phase7_ledger.sqlite3", "probe_receipts.jsonl", "timing_receipts.jsonl", "summary.json"):
            fp = out_dir / fname
            if fp.is_file():
                tar.add(fp, arcname=fname)
    digest = sha256_bytes(bundle_path.read_bytes())
    bundle_path.with_suffix(bundle_path.suffix + ".sha256").write_text(f"{digest}  {bundle_path.name}\n", encoding="utf-8")
    return digest


def restore_checkpoint_bundle(bundle_path: Path, out_dir: Path, expected_sha256: str | None = None) -> None:
    """Verify SHA-256 and safely restore checkpoint bundle into out_dir (rejecting path traversal)."""
    bundle_path = Path(bundle_path)
    actual = sha256_bytes(bundle_path.read_bytes())
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError(f"Checkpoint bundle SHA-256 mismatch: got {actual}, expected {expected_sha256}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_path, "r:gz") as tar:
        for member in tar.getmembers():
            parts = member.name.split("/")
            allowed_nested = len(parts) == 2 and parts[0] == "regressions" and parts[1].endswith(".json") and not parts[1].startswith(".")
            allowed_flat = len(parts) == 1 and not parts[0].startswith(".")
            if (
                not member.isfile()
                or "\\" in member.name
                or ".." in parts
                or not (allowed_flat or allowed_nested)
            ):
                raise ValueError(f"Unsafe archive member in checkpoint bundle: {member.name!r}")
        tar.extractall(out_dir, filter="data")


def run_controls_preflight(out_dir: Path, *, budget_s: float = 300.0, run_timing: bool = False) -> dict[str, Any]:
    """Run all 12 trusted controls across Tiers 0-3 and fail-closed if ANY control is falsely rejected."""
    controls = build_control_records()
    units = {c.candidate_id: CONTROL_SOURCES.get(c.candidate_id, "") for c in controls}
    runner = Phase7Runner(out_dir, budget_s=budget_s)
    summary = runner.run_candidates(controls, units, seeds=(PILOT_SEEDS[0],), max_tier=3, run_timing=run_timing)
    failures = {
        cid: info
        for cid, info in summary["candidates"].items()
        if info["overall_verdict"] != "passed_tested_protocol"
    }
    summary["controls_passed"] = len(summary["candidates"]) - len(failures)
    summary["controls_total"] = len(controls)
    summary["false_rejections"] = failures
    tmp = Path(out_dir) / "summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(Path(out_dir) / "summary.json")
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info", help="Print GPU & toolchain environment fingerprint")
    ctrl = sub.add_parser("controls", help="Validate environment on all 12 trusted controls")
    ctrl.add_argument("--out", type=Path, default=Path("results/phase7/controls_local"))
    ctrl.add_argument("--budget-s", type=float, default=300.0)
    ctrl.add_argument("--timing", action="store_true")
    args = p.parse_args()
    if args.cmd == "info":
        print(json.dumps(capture_environment(), indent=2))
        return 0
    res = run_controls_preflight(args.out, budget_s=args.budget_s, run_timing=args.timing)
    print(json.dumps(res, indent=2))
    return 0 if not res["false_rejections"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

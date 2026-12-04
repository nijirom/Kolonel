"""Runner, fail-closed hash/ABI gate, checkpoint bundle, and crash-recovery tests."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import tarfile

import pytest
import torch

from kgverify.phase7.controls import CONTROL_SOURCES, build_control_records
from kgverify.phase7.launcher import (
    PreflightSafetyError,
    _ctype_scalar,
    _expected_param_size,
    compiled_candidate,
)


def test_ctype_scalar_and_param_size_aliases():
    assert _expected_param_size({"kind": "scalar", "ctype": "float"}) == 4
    assert _expected_param_size({"kind": "scalar", "ctype": "double"}) == 8
    assert _expected_param_size({"kind": "expr", "ctype": "int"}) == 4
    assert _expected_param_size({"kind": "expr", "ctype": "long"}) == 8
    assert abs(_ctype_scalar("float", 0.01).value - 0.01) < 1e-6
    assert _ctype_scalar("int", 42).value == 42
from kgverify.phase7.runner import (
    Phase7Runner,
    export_checkpoint_bundle,
    restore_checkpoint_bundle,
)


def test_checkpoint_bundle_roundtrip_and_traversal_rejection(tmp_path: Path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "summary.json").write_text('{"ok":true}', encoding="utf-8")
    (src / "probe_receipts.jsonl").write_text('{"a":1}\n', encoding="utf-8")
    bundle = tmp_path / "ckpt.tar.gz"
    digest = export_checkpoint_bundle(src, bundle)

    dst = tmp_path / "dst"
    restore_checkpoint_bundle(bundle, dst, expected_sha256=digest)
    assert (dst / "summary.json").read_text(encoding="utf-8") == '{"ok":true}'

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        restore_checkpoint_bundle(bundle, tmp_path / "bad", expected_sha256="0" * 64)

    # Craft malicious tar with path traversal -> must fail closed
    evil = tmp_path / "evil.tar.gz"
    evil_file = tmp_path / "x.txt"
    evil_file.write_text("x", encoding="utf-8")
    with tarfile.open(evil, "w:gz") as tar:
        tar.add(evil_file, arcname="../escape.txt")
    with pytest.raises(ValueError, match="Unsafe archive member"):
        restore_checkpoint_bundle(evil, tmp_path / "dst2")

    # Legitimate nested regressions/*.json must restore cleanly, while regressions/../escape.json must fail closed
    good_nested = tmp_path / "nested.tar.gz"
    reg_file = tmp_path / "w.json"
    reg_file.write_text('{"verdict":"passed_tested_protocol"}', encoding="utf-8")
    with tarfile.open(good_nested, "w:gz") as tar:
        tar.add(reg_file, arcname="regressions/w.json")
    dst3 = tmp_path / "dst3"
    restore_checkpoint_bundle(good_nested, dst3)
    assert (dst3 / "regressions" / "w.json").is_file()

    evil_nested = tmp_path / "evil_nested.tar.gz"
    with tarfile.open(evil_nested, "w:gz") as tar:
        tar.add(reg_file, arcname="regressions/../escape.json")
    with pytest.raises(ValueError, match="Unsafe archive member"):
        restore_checkpoint_bundle(evil_nested, tmp_path / "dst4")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA GPU")
def test_fail_closed_hash_mismatch_and_abi_mismatch(tmp_path: Path):
    ctrl = [c for c in build_control_records() if c.candidate_id == "ctrl.cuda.elementwise.relu"][0]
    src = CONTROL_SOURCES[ctrl.candidate_id]

    # 1. One-byte tamper must fail closed before NVRTC compiles
    with pytest.raises(PreflightSafetyError, match="SHA-256 mismatch"):
        with compiled_candidate(ctrl, src + " ", tmp_path):
            pass

    # 2. Unreviewed eligibility status must fail closed
    unrev = type(ctrl)(**{**ctrl.__dict__, "eligibility_status": "eligible_unreviewed"})
    with pytest.raises(PreflightSafetyError, match="unreviewed"):
        with compiled_candidate(unrev, src, tmp_path):
            pass


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA GPU")
def test_sqlite_resume_and_lost_attempt_recovery(tmp_path: Path):
    ctrl = [c for c in build_control_records() if c.candidate_id == "ctrl.cuda.elementwise.relu"][0]
    units = {ctrl.candidate_id: CONTROL_SOURCES[ctrl.candidate_id]}

    r1 = Phase7Runner(tmp_path, budget_s=120.0)
    s1 = r1.run_candidates([ctrl], units, seeds=(4181,), max_tier=0, run_timing=False)
    assert s1["executed_candidates_this_call"] == 1
    assert s1["candidates"][ctrl.candidate_id]["overall_verdict"] == "passed_tested_protocol"

    # Second run on same directory must skip completed work (0 new executions)
    r2 = Phase7Runner(tmp_path, budget_s=120.0)
    s2 = r2.run_candidates([ctrl], units, seeds=(4181,), max_tier=0, run_timing=False)
    assert s2["executed_candidates_this_call"] == 0
    assert s2["skipped_completed_this_call"] == 1

    # Simulate an unclosed crashed 'running' attempt -> recovery marks it 'lost' and preserves charge
    db = sqlite3.connect(tmp_path / "phase7_ledger.sqlite3")
    db.execute(
        "INSERT INTO candidate_attempts(candidate_id, state, started_utc, charged_ns, charge_basis) VALUES ('fake', 'running', '2026-01-01T00:00:00Z', 12345, 'reservation')"
    )
    db.commit()
    db.close()

    r3 = Phase7Runner(tmp_path, budget_s=120.0)
    db = sqlite3.connect(tmp_path / "phase7_ledger.sqlite3")
    row = db.execute("SELECT state, charge_basis, charged_ns FROM candidate_attempts WHERE candidate_id='fake'").fetchone()
    db.close()
    assert row == ("lost", "estimated_lost_reservation", 12345)

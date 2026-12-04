"""Validate and optionally replay Phase 7 auto-generated counterexample regression witnesses."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from kgverify.phase7.schema import MECHANISMS, VERDICTS


REG_DIR = Path(__file__).resolve().parent.parent / "results" / "phase7" / "regressions"


def _witness_files() -> list[Path]:
    if not REG_DIR.is_dir():
        return []
    return sorted(REG_DIR.glob("*.json"))


def test_regression_witness_schema_and_no_source_redistribution():
    files = _witness_files()
    if not files:
        pytest.skip("no Phase 7 regression witnesses generated yet")
    required = {
        "candidate_id", "lineage_id", "source_repo", "dataset_revision",
        "raw_source_sha256", "device_unit_sha256", "operator_family",
        "op_name", "reference_op", "language", "probe_id", "seed", "verdict",
    }
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert "__global__" not in text and "@triton.jit" not in text, f"source leaked into {path.name}"
        data = json.loads(text)
        assert required.issubset(data.keys()), f"missing keys in {path.name}"
        assert data["verdict"] in VERDICTS
        if data.get("mechanism") is not None:
            assert data["mechanism"] in MECHANISMS, f"invalid mechanism in {path.name}"
        assert len(data["raw_source_sha256"]) == 64
        assert len(data["device_unit_sha256"]) == 64

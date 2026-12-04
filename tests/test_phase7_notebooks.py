"""Validate Phase 7 Jupyter notebooks for valid schema, syntax, and Colab no-Drive guardrails."""
from __future__ import annotations

import ast
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def _load_nb(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def test_colab_notebook_valid_syntax_and_no_drive_guard():
    nb = _load_nb("notebooks/phase7_colab.ipynb")
    assert nb["nbformat"] == 4
    code_sources = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_sources) >= 6
    for src in code_sources:
        ast.parse(src)
    full = "\n".join(code_sources)
    assert "drive.mount" not in full
    assert "ismount('/content/drive')" in full
    assert "run_controls_preflight" in full
    assert "restore_checkpoint_bundle" in full
    assert "RUN = False" in full


def test_analysis_notebook_valid_syntax():
    nb = _load_nb("notebooks/phase7_analysis.ipynb")
    assert nb["nbformat"] == 4
    code_sources = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_sources) >= 3
    for src in code_sources:
        ast.parse(src)

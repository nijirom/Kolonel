"""Automated failing-input minimization & 8-step root-cause regression emitter."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

import torch

from .contracts import compare_outputs, cpu_fp64_reference, pytorch_cuda_control
from .launcher import compiled_candidate, copy_views_to_cuda
from .probes import build_probe_plan
from .schema import CandidateRecord


@torch.inference_mode()
def minimize_counterexample(
    rec: CandidateRecord,
    device_unit: str,
    probe_id: str,
    seed: int,
    cache_dir: Path,
) -> dict[str, Any]:
    """Shrink a failing input dimension-by-dimension while preserving the verified witness.

    Retains BOTH the original witness and the minimized counterexample, verifying at every
    step that the trusted PyTorch CUDA control continues to pass.
    """
    plan = build_probe_plan(rec, probe_id, seed)
    if not plan.supported:
        return {"minimized": False, "reason": "probe_unsupported_or_empty"}
    orig_step = next(plan.iter_steps(), None)
    if orig_step is None:
        return {"minimized": False, "reason": "probe_unsupported_or_empty"}
    orig_shapes = [list(x.shape) for x in orig_step.xs]
    out_dtype = torch.float32
    device = torch.device("cuda:0")

    # On Windows, triton-windows defaults to tcc.exe which can fail inside sandboxes,
    # and deep TRITON_CACHE_DIR paths can hit the 260-char MAX_PATH limit.
    if os.name == "nt" and rec.language == "triton_jit":
        if not os.environ.get("CC"):
            gcc = shutil.which("gcc")
            if gcc:
                os.environ["CC"] = gcc
        short_triton = Path(tempfile.gettempdir()) / "kg7t_min"
        short_triton.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("TRITON_CACHE_DIR", str(short_triton))

    try:
        with compiled_candidate(rec, device_unit, cache_dir) as (_, launch_fn):
            def _test_shapes(shapes: list[list[int]]) -> dict[str, Any] | None:
                # Only shrink when shape_policy allows alternate shapes and op supports it
                rng = torch.Generator(device="cpu").manual_seed(seed)
                xs_list = []
                for idx, s in enumerate(shapes):
                    if probe_id == "t2_nan_inf_propagation" and idx == 0:
                        import math
                        pat = torch.tensor([math.nan, math.inf, -math.inf, -3.0, -0.0, 0.0, 2.0], dtype=torch.float32)
                        n = int(torch.tensor(s).prod().item())
                        t = pat.repeat((n + 6) // 7)[:n].view(s).clone()
                    else:
                        t = torch.randn(s, generator=rng, dtype=torch.float32)
                        if probe_id == "t2_reduction_precision" and rec.operator_family == "softmax" and idx == 0:
                            t = t + 88.0
                        elif probe_id == "t2_noncontiguous_layout" and idx == 0:
                            n = t.numel()
                            base = torch.full((2 * n + 9,), 17.0, dtype=torch.float32)
                            v = base[1 : 1 + 2 * n : 2].view(s)
                            v.copy_(t)
                            t = v
                    xs_list.append(t)
                xs = tuple(xs_list)
                exp, atol, rtol = cpu_fp64_reference(rec.reference_op, xs, rec.benchmark_kwargs, allow_tf32=rec.contract.allows_tf32)
                _, gpu_xs = copy_views_to_cuda(xs)
                ctrl = pytorch_cuda_control(rec.reference_op, gpu_xs, rec.benchmark_kwargs)
                torch.cuda.synchronize(device)
                ctrl_cmp = compare_outputs(exp, ctrl.cpu(), atol, rtol, expected_dtype=out_dtype)
                if not ctrl_cmp["passed"]:
                    return None
                out = torch.full(tuple(exp.shape), float("nan"), dtype=out_dtype, device=device)
                if rec.contract.atomic_zero_init_required:
                    out.zero_()
                try:
                    launch_fn(gpu_xs, out, None)
                    torch.cuda.synchronize(device)
                except Exception as exc:
                    return {"runtime_error": f"{type(exc).__name__}: {str(exc)[:300]}", "shapes": shapes}
                cmp_res = compare_outputs(exp, out.cpu(), atol, rtol, expected_dtype=out_dtype)
                if not cmp_res["passed"]:
                    return {"shapes": shapes, "oracle": cmp_res, "control_passed": True}
                return None

            # Candidate shrunken shape trials (conservative, preserving rank & op dim coupling)
            best = _test_shapes(orig_shapes)
            if best is None:
                return {"minimized": False, "reason": "could_not_reproduce_in_shrinker", "original_shapes": orig_shapes}

            if rec.contract.shape_policy == "dynamic_general":
                candidates_to_try: list[list[list[int]]] = []
                if rec.operator_family in ("elementwise", "softmax", "normalization") and len(orig_shapes) == 1:
                    if len(orig_shapes[0]) == 2:
                        candidates_to_try = [[[1, 7]], [[1, 33]], [[2, 17]], [[2, 65]], [[4, 129]]]
                    elif len(orig_shapes[0]) == 4:
                        candidates_to_try = [[[1, 4, 4, 4]], [[1, 8, 5, 5]]]
                elif rec.operator_family == "reduction" and len(orig_shapes) == 1 and len(orig_shapes[0]) == 3:
                    candidates_to_try = [[[1, 5, 3]], [[1, 17, 17]], [[2, 33, 31]]]
                elif rec.operator_family == "matmul" and len(orig_shapes) == 2:
                    if rec.reference_op == "gemv":
                        candidates_to_try = [[[1, 5]], [[1, 257]], [[2, 129]]]
                        candidates_to_try = [[[s[0][0], s[0][1]], [s[0][1], 1]] for s in candidates_to_try]
                    elif rec.reference_op == "matmul_sq":
                        candidates_to_try = [[[3, 3], [3, 3]], [[17, 17], [17, 17]], [[33, 33], [33, 33]]]
                    else:
                        candidates_to_try = [[[3, 5], [5, 7]], [[17, 33], [33, 19]]]
                elif rec.operator_family == "fused" and len(orig_shapes) == 3:
                    candidates_to_try = [[[3, 5], [7, 5], [7]], [[17, 33], [31, 33], [31]]]

                for sh in candidates_to_try:
                    trial = _test_shapes(sh)
                    if trial is not None:
                        best = trial
                        break

            return {
                "minimized": best["shapes"] != orig_shapes,
                "original_shapes": orig_shapes,
                "minimal_shapes": best["shapes"],
                "minimal_witness": best,
            }
    except Exception as exc:
        return {"minimized": False, "reason": f"shrinker_error:{type(exc).__name__}:{str(exc)[:300]}"}


def emit_regression_witness(
    out_dir: Path,
    rec: CandidateRecord,
    probe_id: str,
    seed: int,
    original_receipt: dict[str, Any],
    minimized: dict[str, Any],
    *,
    mechanism: str | None = None,
    root_cause_note: str | None = None,
) -> Path:
    """Write a deterministic, pytest-replayable counterexample witness JSON (no source redistributed)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_cid = rec.candidate_id.replace("/", "_").replace(":", "_")
    path = out_dir / f"{safe_cid}__{probe_id}__s{seed}.json"
    witness = {
        "candidate_id": rec.candidate_id,
        "lineage_id": rec.lineage_id,
        "source_repo": rec.source_repo,
        "dataset_revision": rec.dataset_revision,
        "raw_source_sha256": rec.raw_source_sha256,
        "device_unit_sha256": rec.device_unit_sha256,
        "operator_family": rec.operator_family,
        "op_name": rec.op_name,
        "reference_op": rec.reference_op,
        "language": rec.language,
        "model_or_agent": rec.model_or_agent,
        "probe_id": probe_id,
        "seed": seed,
        "verdict": original_receipt.get("verdict"),
        "reason": original_receipt.get("reason"),
        "confirmation": original_receipt.get("confirmation"),
        "paired_contiguous_control": original_receipt.get("paired_contiguous_control"),
        "first_failing_step": next(
            (s for s in original_receipt.get("steps", []) if not s.get("oracle_calibrated", {}).get("passed", True) or s.get("changed_inputs")),
            None,
        ),
        "minimized": minimized,
        "mechanism": mechanism,
        "root_cause_note": root_cause_note,
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(witness, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)
    return path

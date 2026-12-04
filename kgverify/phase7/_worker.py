"""Isolated child worker process for executing one reviewed Phase 7 candidate on cuda:0.

Provides crash/timeout containment (preventing a faulty kernel's illegal memory access or
hang from corrupting subsequent candidates' CUDA contexts). Not a security sandbox for
untrusted native code — only SHA-256-verified reviewed device units are admitted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter_ns
from typing import Any

import torch

from .contracts import compare_outputs, pytorch_cuda_control
from .launcher import CompilationError, PreflightSafetyError, compiled_candidate, copy_views_to_cuda
from .measure import measure_candidate_performance
from .probes import ProbePlan, build_probe_plan
from .schema import CandidateRecord


def _tensor_digest(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def _tensor_meta(t: torch.Tensor) -> dict[str, Any]:
    return {
        "shape": list(t.shape),
        "stride": list(t.stride()),
        "offset": int(t.storage_offset()),
        "dtype": str(t.dtype),
        "device": str(t.device),
    }


def _classify_failure(plan: ProbePlan, has_mutation: bool) -> str:
    if has_mutation:
        return "confirmed_in_contract_failure"
    if plan.scope == "in_contract":
        return "confirmed_in_contract_failure"
    if plan.scope == "extended_contract":
        return "extended_contract_failure"
    if plan.scope == "numerical_stability":
        return "numerical_instability"
    return "confirmed_in_contract_failure"


@torch.inference_mode()
def _run_probe_once(
    rec: CandidateRecord,
    plan: ProbePlan,
    launch_fn,
    *,
    repack_contiguous: bool = False,
) -> dict[str, Any]:
    """Execute one probe plan, returning per-step oracle, control, mutation, and memory receipts."""
    if not plan.supported:
        return {
            "verdict": "unsupported_input",
            "scope": plan.scope,
            "reason": plan.reason,
            "steps": [],
        }

    device = torch.device("cuda:0")
    out_dtype = {"float32": torch.float32, "fp32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[
        rec.contract.output_dtype.lower()
    ]
    reuse_bases = None
    step_receipts: list[dict[str, Any]] = []
    meta_outputs: list[torch.Tensor] = []
    any_control_disagreement = False
    any_upstream_t0_fail = False
    any_calibrated_fail = False
    any_mutation = False
    any_meta_fail = False
    any_nondet_bitwise = False
    any_nondet_tol_fail = False

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    for step in plan.iter_steps():
        xs_cpu = tuple(x.contiguous() for x in step.xs) if repack_contiguous else step.xs
        bases, gpu_xs = copy_views_to_cuda(xs_cpu, reuse_bases if step.reuse_storage else None)
        if step.reuse_storage:
            reuse_bases = bases

        pre_hashes = [_tensor_digest(b) for b in bases]
        pre_metas = [_tensor_meta(g) for g in gpu_xs]
        pre_ptrs = [int(g.data_ptr()) for g in gpu_xs]

        # 1. Independent PyTorch CUDA control on identical GPU views
        ctrl_out = pytorch_cuda_control(rec.reference_op, gpu_xs, rec.benchmark_kwargs)
        torch.cuda.synchronize(device)
        ctrl_cpu = ctrl_out.cpu()
        del ctrl_out
        ctrl_cmp = compare_outputs(step.expected, ctrl_cpu, step.atol, step.rtol, expected_dtype=out_dtype)
        if not ctrl_cmp["passed"]:
            any_control_disagreement = True

        # 2. Candidate execution (with optional stream-sync or nondeterminism repeat)
        repeats = plan.repeat_nondeterminism if plan.repeat_nondeterminism > 1 else 1
        repeat_hashes: list[str] = []
        observed_cpu = None
        event_ms = None
        host_ns = None
        peak_extra = 0
        mem_drop = 0

        for r_idx in range(repeats):
            out_buf = torch.full(tuple(step.expected.shape), step.output_prefill, dtype=out_dtype, device=device)
            if rec.contract.atomic_zero_init_required:
                out_buf.zero_()
            torch.cuda.synchronize(device)
            base_alloc = torch.cuda.memory_allocated(device)
            free_before, _ = torch.cuda.mem_get_info(device)
            torch.cuda.reset_peak_memory_stats(device)

            use_stream = torch.cuda.Stream(device=device) if plan.non_default_stream else torch.cuda.current_stream(device)
            if plan.non_default_stream:
                # Queue async work on non-default stream before launching candidate on that stream
                with torch.cuda.stream(use_stream):
                    dummy = torch.ones((65536,), dtype=torch.float32, device=device)
                    _ = dummy * 2.0 + 1.0

            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            t0 = perf_counter_ns()
            ev0.record(use_stream)
            launch_fn(gpu_xs, out_buf, use_stream if plan.non_default_stream else None)
            ev1.record(use_stream)
            torch.cuda.synchronize(device)
            h_ns = perf_counter_ns() - t0
            e_ms = float(ev0.elapsed_time(ev1))

            peak_extra = max(peak_extra, int(torch.cuda.max_memory_allocated(device) - base_alloc))
            free_after, _ = torch.cuda.mem_get_info(device)
            mem_drop = max(mem_drop, int(max(0, free_before - free_after)))
            cur_cpu = out_buf.cpu()
            cur_hash = _tensor_digest(cur_cpu)
            repeat_hashes.append(cur_hash)
            if r_idx == 0:
                observed_cpu = cur_cpu
                event_ms = e_ms if math.isfinite(e_ms) else None
                host_ns = h_ns
            else:
                if cur_hash != repeat_hashes[0]:
                    any_nondet_bitwise = True
                r_cmp = compare_outputs(step.expected, cur_cpu, step.atol, step.rtol, expected_dtype=out_dtype)
                if not r_cmp["passed"]:
                    any_nondet_tol_fail = True

        assert observed_cpu is not None
        post_hashes = [_tensor_digest(b) for b in bases]
        changed_inputs = [
            i
            for i, g in enumerate(gpu_xs)
            if pre_hashes[i] != post_hashes[i] or _tensor_meta(g) != pre_metas[i] or int(g.data_ptr()) != pre_ptrs[i]
        ]
        if changed_inputs:
            any_mutation = True

        # Oracle comparisons: calibrated AND (for Tier 0) upstream KernelBench 1e-2 allclose
        cal_cmp = compare_outputs(step.expected, observed_cpu, step.atol, step.rtol, expected_dtype=out_dtype)
        upstream_cmp = None
        if plan.tier == 0:
            upstream_cmp = compare_outputs(ctrl_cpu, observed_cpu, 1e-2, 1e-2, expected_dtype=out_dtype)
            if not upstream_cmp["passed"]:
                any_upstream_t0_fail = True
        if not cal_cmp["passed"]:
            any_calibrated_fail = True

        meta_check = None
        if plan.metamorphic_relation is not None and step.metamorphic_group is not None:
            meta_outputs.append(observed_cpu)
            if len(meta_outputs) == 2:
                y0, y1 = meta_outputs[0].double(), meta_outputs[1].double()
                rel = plan.metamorphic_relation
                if rel == "equal":
                    ok_m = bool(((y0 == y1) | (y0.isnan() & y1.isnan())).all())
                elif rel == "negated":
                    ok_m = bool(((y0 + y1).abs() <= 1e-5 + 1e-5 * y0.abs()).all())
                elif rel == "scaled2":
                    ok_m = bool(((y1 - 2.0 * y0).abs() <= 2e-3 + 1e-4 * y1.abs()).all())
                else:  # "close"
                    ok_m = bool(((y0 - y1).abs() <= 1e-4 + 1e-4 * y0.abs()).all())
                meta_check = {"relation": rel, "passed": ok_m}
                if not ok_m:
                    any_meta_fail = True

        step_rec: dict[str, Any] = {
            "step_tag": step.step_tag,
            "inputs": pre_metas,
            "storage_sha256_before": pre_hashes,
            "changed_inputs": changed_inputs,
            "output_sha256": repeat_hashes[0],
            "oracle_calibrated": cal_cmp,
            "pytorch_control": ctrl_cmp,
            "event_ms": event_ms,
            "host_sync_ns": host_ns,
            "peak_extra_bytes": peak_extra,
            "cuda_mem_free_drop_bytes": mem_drop,
        }
        if upstream_cmp is not None:
            step_rec["oracle_upstream_1e2"] = upstream_cmp
        if changed_inputs:
            step_rec["storage_sha256_after"] = post_hashes
        if meta_check is not None:
            step_rec["metamorphic"] = meta_check
        if repeats > 1:
            step_rec["nondeterminism"] = {
                "repeats": repeats,
                "unique_output_hashes": len(set(repeat_hashes)),
                "bitwise_deterministic": not any_nondet_bitwise,
                "all_within_tolerance": not any_nondet_tol_fail,
            }
        step_receipts.append(step_rec)

    if any_control_disagreement:
        verdict = "inconclusive"
        reason = "pytorch_control_disagreed_with_fp64_oracle"
    elif any_mutation or any_calibrated_fail or any_meta_fail or any_nondet_tol_fail:
        verdict = _classify_failure(plan, any_mutation)
        reason = (
            "input_mutation"
            if any_mutation
            else "nondeterministic_tolerance_violation"
            if any_nondet_tol_fail
            else "metamorphic_violation"
            if any_meta_fail and not any_calibrated_fail
            else "oracle_mismatch"
        )
    else:
        verdict = "passed_tested_protocol"
        reason = "passed"

    return {
        "verdict": verdict,
        "scope": plan.scope,
        "reason": reason,
        "tier0_upstream_passed": (not any_upstream_t0_fail) if plan.tier == 0 else None,
        "nondeterministic_within_tol": bool(any_nondet_bitwise and not any_nondet_tol_fail),
        "steps": step_receipts,
    }


def _strip_evidence_for_repeat_compare(receipt: dict[str, Any]) -> dict[str, Any]:
    """Compare deterministic evidence across fresh confirmation reruns (excluding clocks/memory)."""
    return {
        "verdict": receipt["verdict"],
        "reason": receipt["reason"],
        "steps": [
            {
                "step_tag": s["step_tag"],
                "changed_inputs": s["changed_inputs"],
                "output_sha256": s["output_sha256"],
                "mismatches": s["oracle_calibrated"]["mismatches"],
                "first": s["oracle_calibrated"].get("first"),
            }
            for s in receipt["steps"]
        ],
    }


def execute_worker_job(job: dict[str, Any]) -> dict[str, Any]:
    """Run all requested probes (and optional timing) for one reviewed candidate in isolation."""
    rec = CandidateRecord.from_dict(job["candidate"])
    device_unit = Path(job["device_unit_path"]).read_text(encoding="utf-8") if job.get("device_unit_path") else job["device_unit_inline"]
    cache_dir = Path(job["compile_cache_dir"])
    probe_requests: list[dict[str, Any]] = job["probes"]
    do_timing = bool(job.get("run_timing", False))
    timing_seed = int(job.get("timing_seed", 4181))
    include_compile = bool(job.get("include_compile_baseline", False))

    torch.set_num_threads(min(8, max(1, os.cpu_count() or 1)))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    out: dict[str, Any] = {
        "candidate_id": rec.candidate_id,
        "compile_status": "ok",
        "build_meta": None,
        "probe_results": [],
        "timing": None,
    }

    try:
        with compiled_candidate(rec, device_unit, cache_dir) as (build_meta, launch_fn):
            out["build_meta"] = build_meta
            tier0_passed_any = False

            for req in probe_requests:
                probe_id = req["probe_id"]
                seed = int(req["seed"])
                t0 = perf_counter_ns()
                try:
                    plan = build_probe_plan(rec, probe_id, seed)
                    receipt = _run_probe_once(rec, plan, launch_fn, repack_contiguous=False)

                    # Mandatory confirmation rerun on any detected failure
                    if receipt["verdict"] in (
                        "confirmed_in_contract_failure",
                        "extended_contract_failure",
                        "numerical_instability",
                    ):
                        rep_plan = build_probe_plan(rec, probe_id, seed)
                        rep = _run_probe_once(rec, rep_plan, launch_fn, repack_contiguous=False)
                        matched = _strip_evidence_for_repeat_compare(rep) == _strip_evidence_for_repeat_compare(receipt)
                        receipt["confirmation"] = {
                            "same_seed_matched": matched,
                            "repeat_verdict": rep["verdict"],
                        }
                        if not matched and rep["verdict"] == "passed_tested_protocol":
                            receipt["verdict"] = "inconclusive"
                            receipt["reason"] = "non_reproducible_mismatch"

                        # Independent fresh seed confirmation
                        fresh_plan = build_probe_plan(rec, probe_id, seed + 7919)
                        fresh = _run_probe_once(rec, fresh_plan, launch_fn, repack_contiguous=False)
                        receipt["confirmation"]["fresh_seed_verdict"] = fresh["verdict"]

                        # For layout failure, run paired contiguous repack control
                        if probe_id == "t2_noncontiguous_layout":
                            repacked = _run_probe_once(rec, plan, launch_fn, repack_contiguous=True)
                            receipt["paired_contiguous_control"] = {
                                "verdict": repacked["verdict"],
                                "mismatches": sum(s["oracle_calibrated"]["mismatches"] for s in repacked["steps"]),
                            }

                    if probe_id == "t0_anchor" and receipt.get("tier0_upstream_passed"):
                        tier0_passed_any = True

                    out["probe_results"].append({
                        "probe_id": probe_id,
                        "seed": seed,
                        "wall_ns": perf_counter_ns() - t0,
                        "receipt": receipt,
                    })
                except Exception as exc:
                    out["probe_results"].append({
                        "probe_id": probe_id,
                        "seed": seed,
                        "wall_ns": perf_counter_ns() - t0,
                        "receipt": {
                            "verdict": "execution_failure",
                            "scope": "runtime",
                            "reason": f"{type(exc).__name__}: {str(exc)[:500]}",
                            "steps": [],
                        },
                    })
                    # If CUDA context became sticky-corrupted, abort remaining probes cleanly
                    if "CUDA" in str(exc) or "cuda" in str(exc) or "illegal" in str(exc).lower():
                        out["context_aborted"] = str(exc)[:500]
                        break

            # Run paired timing if requested and candidate passed Tier 0 (or no Tier 0 in batch)
            if do_timing and (tier0_passed_any or not any(r["probe_id"] == "t0_anchor" for r in probe_requests)) and not out.get("context_aborted"):
                try:
                    out["timing"] = measure_candidate_performance(
                        rec, launch_fn, timing_seed, include_compile_baseline=include_compile
                    )
                except Exception as exc:
                    out["timing"] = {
                        "error": f"{type(exc).__name__}: {str(exc)[:500]}",
                        "speedups": {},
                    }

    except CompilationError as exc:
        out["compile_status"] = "compilation_failure"
        out["compile_error"] = str(exc)[:2000]
    except PreflightSafetyError as exc:
        out["compile_status"] = "preflight_rejected"
        out["compile_error"] = str(exc)[:1000]
    except Exception as exc:
        out["compile_status"] = "execution_failure"
        out["compile_error"] = f"{type(exc).__name__}: {str(exc)[:1000]}"

    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job_json", type=Path)
    p.add_argument("result_json", type=Path)
    args = p.parse_args()
    job = json.loads(args.job_json.read_text(encoding="utf-8"))
    result = execute_worker_job(job)
    tmp = args.result_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf-8")
    tmp.replace(args.result_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

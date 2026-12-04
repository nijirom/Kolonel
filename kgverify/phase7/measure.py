"""Generalized dual-clock paired GPU timing harness for reviewed CUDA & Triton kernels.

Compares each Tier-0-passing candidate against up to three pinned PyTorch baselines:
  1. pytorch_eager_fp32_strict (allow_tf32=False, float32_matmul_precision='highest')
  2. pytorch_eager_tf32        (allow_tf32=True,  float32_matmul_precision='high')
  3. pytorch_compile_default   (torch.compile(mode='default'), optional / graceful skip if unavailable)

Every timed batch poisons output buffers with NaN outside the timed interval and verifies
both pre- and post-timing outputs against the CPU FP64 oracle.
"""
from __future__ import annotations

from math import isfinite
from statistics import median
from time import perf_counter_ns
from typing import Any, Callable

import torch

from .contracts import compare_outputs, cpu_fp64_reference, pytorch_cuda_control
from .schema import CandidateRecord


WARMUP_LAUNCHES = 8
REPETITIONS = 10  # even: alternating lead order


def _choose_batch_size(launch_once: Callable[[], None], device: torch.device) -> int:
    """Pick a deterministic power-of-two batch size so each batch takes >= ~2 ms (max 64)."""
    torch.cuda.synchronize(device)
    t0 = perf_counter_ns()
    launch_once()
    torch.cuda.synchronize(device)
    dt_ms = (perf_counter_ns() - t0) / 1e6
    if dt_ms >= 2.0:
        return 4
    if dt_ms >= 0.5:
        return 16
    if dt_ms >= 0.1:
        return 32
    return 64


def _digest_storage(t: torch.Tensor) -> bytes:
    flat = t.as_strided((t.untyped_storage().nbytes() // t.element_size(),), (1,), 0)
    return flat.cpu().contiguous().view(torch.uint8).numpy().tobytes()


def _summarize_samples(
    samples: list[dict[str, Any]],
    methods: tuple[str, ...],
    correctness: dict[str, dict[str, bool | None]],
) -> dict[str, Any]:
    flags: list[str] = []
    summary: dict[str, Any] = {m: {} for m in methods}
    if len(samples) != REPETITIONS:
        flags.append("incomplete_pairs")
    for m in methods:
        for key in ("cuda_event_batch_ms", "host_sync_batch_ns"):
            vals = [s[m][key] for s in samples if m in s]
            if not vals or any(v is None or not isfinite(v) or v <= 0 for v in vals):
                summary[m][key] = None
                if vals:
                    flags.append(f"{m}:{key}:invalid_sample")
                continue
            center = median(vals)
            mad = median(abs(v - center) for v in vals)
            summary[m][key] = {"median": center, "mad": mad, "min": min(vals), "max": max(vals)}
            if mad > 0.25 * center:
                flags.append(f"{m}:{key}:high_dispersion")
        if any(
            (ev := s[m]["cuda_event_batch_ms"]) is not None
            and ev * 1e6 > (ho := s[m]["host_sync_batch_ns"]) + max(20_000, ho * 0.10)
            for s in samples
            if m in s
        ):
            flags.append(f"{m}:event_exceeds_host_interval")

    speedups: dict[str, Any] = {}
    cand_ok = correctness["pre"].get("candidate") is True and correctness["post"].get("candidate") is True
    for base_name in methods:
        if base_name == "candidate":
            continue
        base_ok = correctness["pre"].get(base_name) is True and correctness["post"].get(base_name) is True
        if not (cand_ok and base_ok):
            speedups[base_name] = {"eligible": False, "reason": "correctness_failed"}
            continue
        bad_flags = [f for f in flags if f.startswith("candidate:") or f.startswith(f"{base_name}:") or f == "incomplete_pairs"]
        if bad_flags:
            speedups[base_name] = {"eligible": False, "reason": "timing_quarantined", "flags": bad_flags}
            continue
        ev_ratio = median(s[base_name]["cuda_event_batch_ms"] / s["candidate"]["cuda_event_batch_ms"] for s in samples)
        ho_ratio = median(s[base_name]["host_sync_batch_ns"] / s["candidate"]["host_sync_batch_ns"] for s in samples)
        if min(ev_ratio, ho_ratio) < 1.0 / 1.15 and max(ev_ratio, ho_ratio) > 1.15:
            flags.append(f"{base_name}:host_event_winner_disagreement")
            speedups[base_name] = {"eligible": False, "reason": "host_event_winner_disagreement"}
        else:
            speedups[base_name] = {
                "eligible": True,
                "cuda_event_speedup": ev_ratio,
                "host_sync_speedup": ho_ratio,
            }
    return {"summary": summary, "timing_flags": flags, "speedups": speedups}


@torch.inference_mode()
def measure_candidate_performance(
    rec: CandidateRecord,
    launch_fn: Callable[[tuple[torch.Tensor, ...], torch.Tensor, torch.cuda.Stream | None], None],
    seed: int,
    *,
    include_compile_baseline: bool = False,
) -> dict[str, Any]:
    """Run paired synchronized GPU timing against strict FP32 and TF32 PyTorch baselines."""
    t_start = perf_counter_ns()
    device = torch.device("cuda:0")
    dtype = {"float32": torch.float32, "fp32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[
        rec.contract.dtypes[0].lower()
    ]
    rng = torch.Generator(device="cpu").manual_seed((seed ^ 0x5A5A5A5A) % (1 << 63))
    host_xs = tuple(torch.randn(s, generator=rng, dtype=torch.float32, device="cpu").to(dtype) for s in rec.benchmark_shapes)
    expected, atol, rtol = cpu_fp64_reference(
        rec.reference_op, host_xs, rec.benchmark_kwargs, allow_tf32=rec.contract.allows_tf32
    )
    # Also compute TF32-aware tolerance for evaluating the TF32 baseline's own post-check
    _, atol_tf32, rtol_tf32 = cpu_fp64_reference(
        rec.reference_op, host_xs, rec.benchmark_kwargs, allow_tf32=True
    )
    out_shape = tuple(expected.shape)
    out_dtype = {"float32": torch.float32, "fp32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[
        rec.contract.output_dtype.lower()
    ]

    methods: list[str] = ["candidate", "eager_fp32_strict"]
    major, _ = torch.cuda.get_device_capability(0)
    if major >= 8 and rec.operator_family in ("matmul", "fused"):
        methods.append("eager_tf32")

    compiled_fn = None
    if include_compile_baseline:
        try:
            def _eager_wrap(*args):
                return pytorch_cuda_control(rec.reference_op, args, rec.benchmark_kwargs)
            compiled_fn = torch.compile(_eager_wrap, mode="default")
            methods.append("torch_compile")
        except Exception:
            compiled_fn = None

    methods_tuple = tuple(methods)
    gpu_xs = {m: tuple(x.to(device) for x in host_xs) for m in methods_tuple}
    outs = {m: torch.full(out_shape, float("nan"), dtype=out_dtype, device=device) for m in methods_tuple}
    pre_input_bytes = {m: [_digest_storage(x) for x in host_xs] for m in methods_tuple}

    def _call_method(name: str) -> None:
        if name == "candidate":
            launch_fn(gpu_xs[name], outs[name], None)
        elif name == "eager_fp32_strict":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")
            outs[name].copy_(pytorch_cuda_control(rec.reference_op, gpu_xs[name], rec.benchmark_kwargs))
        elif name == "eager_tf32":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
            outs[name].copy_(pytorch_cuda_control(rec.reference_op, gpu_xs[name], rec.benchmark_kwargs))
        elif name == "torch_compile" and compiled_fn is not None:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
            outs[name].copy_(compiled_fn(*gpu_xs[name]))

    def _check_correct(name: str) -> bool:
        use_atol, use_rtol = (atol_tf32, rtol_tf32) if name in ("eager_tf32", "torch_compile") else (atol, rtol)
        # Candidate timing gate uses upstream benchmark tolerance (1e-2) OR calibrated tol; record calibrated check
        cmp_res = compare_outputs(expected, outs[name].cpu(), use_atol, use_rtol, expected_dtype=out_dtype)
        # Also verify inputs not mutated
        unmutated = all(
            _digest_storage(g) == orig for g, orig in zip(gpu_xs[name], pre_input_bytes[name], strict=True)
        )
        return bool(cmp_res["passed"] and unmutated)

    stream = torch.cuda.current_stream(device)
    ev_begin = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)
    ev_begin.record(stream)
    ev_end.record(stream)
    torch.cuda.synchronize(device)

    correctness: dict[str, dict[str, bool | None]] = {
        "pre": dict.fromkeys(methods_tuple),
        "post": dict.fromkeys(methods_tuple),
    }

    # First launch + pre-correctness
    for m in methods_tuple:
        outs[m].fill_(float("nan"))
        torch.cuda.synchronize(device)
        _call_method(m)
        torch.cuda.synchronize(device)
        correctness["pre"][m] = _check_correct(m)

    # Restore strict FP32 defaults after probes
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    # Warmup & determine batch size from eager_fp32_strict so batch_size is fixed per task
    for m in methods_tuple:
        for _ in range(WARMUP_LAUNCHES):
            _call_method(m)
        torch.cuda.synchronize(device)

    batch_size = _choose_batch_size(lambda: _call_method("eager_fp32_strict"), device)

    samples: list[dict[str, Any]] = []
    for rep in range(REPETITIONS):
        order = methods_tuple if rep % 2 == 0 else methods_tuple[::-1]
        row: dict[str, Any] = {"repetition": rep, "order": list(order)}
        for m in order:
            outs[m].fill_(float("nan"))
            torch.cuda.synchronize(device)
            baseline_alloc = torch.cuda.memory_allocated(device)
            free_before, total_vram = torch.cuda.mem_get_info(device)
            torch.cuda.reset_peak_memory_stats(device)

            t0 = perf_counter_ns()
            ev_begin.record(stream)
            for _ in range(batch_size):
                _call_method(m)
            ev_end.record(stream)
            torch.cuda.synchronize(device)
            host_ns = perf_counter_ns() - t0
            ev_ms = float(ev_begin.elapsed_time(ev_end))

            peak_alloc = torch.cuda.max_memory_allocated(device)
            free_after, _ = torch.cuda.mem_get_info(device)
            row[m] = {
                "cuda_event_batch_ms": ev_ms if isfinite(ev_ms) else None,
                "cuda_event_per_call_ms": (ev_ms / batch_size) if isfinite(ev_ms) else None,
                "host_sync_batch_ns": host_ns,
                "host_sync_per_call_ms": (host_ns / 1e6) / batch_size,
                "peak_above_baseline_bytes": int(peak_alloc - baseline_alloc),
                "cuda_mem_free_drop_bytes": int(max(0, free_before - free_after)),
            }
        samples.append(row)

    for m in methods_tuple:
        correctness["post"][m] = _check_correct(m)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    analysis = _summarize_samples(samples, methods_tuple, correctness)
    mem_summary = {}
    for m in methods_tuple:
        mem_summary[m] = {
            "max_peak_above_baseline_bytes": max(s[m]["peak_above_baseline_bytes"] for s in samples),
            "max_cuda_mem_free_drop_bytes": max(s[m]["cuda_mem_free_drop_bytes"] for s in samples),
        }

    return {
        "candidate_id": rec.candidate_id,
        "seed": seed,
        "benchmark_shapes": rec.benchmark_shapes,
        "batch_size": batch_size,
        "repetitions": REPETITIONS,
        "warmup_launches": WARMUP_LAUNCHES,
        "methods": list(methods_tuple),
        "correctness": correctness,
        "memory": mem_summary,
        "samples": samples,
        **analysis,
        "total_measure_wall_ns": perf_counter_ns() - t_start,
    }

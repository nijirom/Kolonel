"""Tier 0-3 deterministic probe suite and contract-aware admission gating.

All inputs are generated strictly on CPU from explicit seeded torch.Generators.
Supports all 6 operator families and preserves view padding holes for layout probes.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Iterator

import torch

from .contracts import Inputs, cpu_fp64_reference
from .schema import CandidateRecord, PROBE_TIER


@dataclass(frozen=True)
class ProbeStep:
    xs: Inputs
    expected: torch.Tensor
    atol: torch.Tensor | float
    rtol: float
    step_tag: str
    output_prefill: float = float("nan")
    reuse_storage: bool = False
    metamorphic_group: str | None = None


@dataclass(frozen=True)
class ProbePlan:
    probe_id: str
    tier: int
    supported: bool
    scope: str  # in_contract | extended_contract | numerical_stability | unsupported
    reason: str
    steps: tuple[ProbeStep, ...] = ()
    step_factories: tuple[Callable[[], ProbeStep], ...] = ()
    metamorphic_relation: str | None = None
    repeat_nondeterminism: int = 1
    non_default_stream: bool = False

    def iter_steps(self) -> Iterator[ProbeStep]:
        """Yield steps lazily when step_factories are supplied (bounding peak RAM on >16M-elem tensors)."""
        if self.step_factories:
            for fn in self.step_factories:
                yield fn()
        else:
            yield from self.steps


def _dtype_from_str(name: str) -> torch.dtype:
    return {"float32": torch.float32, "fp32": torch.float32, "float16": torch.float16, "fp16": torch.float16, "bfloat16": torch.bfloat16, "bf16": torch.bfloat16}[name.lower()]


def _bounded_shapes(rec: CandidateRecord, mode: str) -> list[tuple[int, ...]]:
    """Derive bounded, schema-valid alternate shapes for shape/tile/state/layout probes."""
    fam = rec.operator_family
    op = rec.reference_op
    base = [tuple(s) for s in rec.benchmark_shapes]

    if mode == "benchmark":
        return base

    if mode == "small_state":
        if fam == "elementwise":
            return [(4, 256)] if len(base[0]) == 2 else [(256,)]
        if fam == "softmax":
            return [(4, 256)]
        if fam == "reduction":
            if len(base[0]) == 3:
                return [(4, 32, 32)]
            return [(4, 128)]
        if fam == "normalization":
            if len(base[0]) == 4:
                return [(2, 16, 16, 16)]
            if len(base) >= 3:  # x, weight, bias
                return [(4, 64), (64,), (64,)]
            return [(4, 128)]
        if fam == "matmul":
            if op == "matmul_sq":
                return [(64, 64), (64, 64)]
            if op == "bmm":
                return [(4, 32, 48), (4, 48, 32)]
            if op == "gemv":
                return [(32, 128), (128, 1)]
            if op == "matmul_ta":
                return [(48, 32), (48, 64)]
            if op == "matmul_tb":
                return [(32, 48), (64, 48)]
            if op == "matmul_tab":
                return [(48, 32), (64, 48)]
            return [(32, 64), (64, 48)]
        if fam == "fused":
            if op == "fused_mul_add_relu":
                return [(256,), (256,), (256,)]
            # linear(x[M,K], w[N,K], b[N])
            shapes = [(16, 64), (32, 64), (32,)]
            if len(base) >= 4:
                shapes.append((32,))
            return shapes

    if mode == "odd_shape":
        if fam == "elementwise":
            return [(5, 259)] if len(base[0]) == 2 else [(259,)]
        if fam == "softmax":
            return [(5, 259)]
        if fam == "reduction":
            if len(base[0]) == 3:
                return [(3, 35, 19)]
            return [(5, 259)]
        if fam == "normalization":
            if len(base[0]) == 4:
                return [(3, 19, 13, 17)]
            if len(base) >= 3:
                return [(5, 67), (67,), (67,)]
            return [(5, 259)]
        if fam == "matmul":
            if op == "matmul_sq":
                return [(65, 65), (65, 65)]
            if op == "bmm":
                return [(3, 33, 35), (3, 35, 19)]
            if op == "gemv":
                return [(33, 259), (259, 1)]
            if op == "matmul_ta":
                return [(35, 33), (35, 19)]
            if op == "matmul_tb":
                return [(33, 35), (19, 35)]
            if op == "matmul_tab":
                return [(35, 33), (19, 35)]
            return [(33, 67), (67, 19)]
        if fam == "fused":
            if op == "fused_mul_add_relu":
                return [(259,), (259,), (259,)]
            shapes = [(17, 67), (35, 67), (35,)]
            if len(base) >= 4:
                shapes.append((35,))
            return shapes

    if mode == "tile_edge":
        # Specifically stresses warp (31/33), tile (15/17/63/65), block (255/257), vec4 (4k+1/4k+3)
        if fam == "elementwise":
            return [(3, 257)] if len(base[0]) == 2 else [(257,)]
        if fam == "softmax":
            return [(7, 129)]
        if fam == "reduction":
            if len(base[0]) == 3:
                return [(3, 33, 31)]
            return [(7, 129)]
        if fam == "normalization":
            if len(base[0]) == 4:
                return [(2, 33, 15, 17)]
            if len(base) >= 3:
                return [(7, 129), (129,), (129,)]
            return [(7, 129)]
        if fam == "matmul":
            if op == "matmul_sq":
                return [(33, 33), (33, 33)]
            if op == "bmm":
                return [(2, 17, 33), (2, 33, 31)]
            if op == "gemv":
                return [(17, 129), (129, 1)]
            if op == "matmul_ta":
                return [(33, 17), (33, 31)]
            if op == "matmul_tb":
                return [(17, 33), (31, 33)]
            if op == "matmul_tab":
                return [(33, 17), (31, 33)]
            return [(17, 33), (33, 31)]
        if fam == "fused":
            if op == "fused_mul_add_relu":
                return [(257,), (257,), (257,)]
            shapes = [(17, 33), (31, 33), (31,)]
            if len(base) >= 4:
                shapes.append((31,))
            return shapes

    return base


def _make_strided_view(t: torch.Tensor, stride_step: int = 2, offset: int = 1, sentinel: float = 17.0) -> torch.Tensor:
    """Place logical values into an offset/strided view with finite sentinel padding holes."""
    n = t.numel()
    # Allocate enough room for both logical strided span AND naive unit-stride physical span
    backing_len = offset + stride_step * n + 8
    base = torch.full((backing_len,), sentinel, dtype=t.dtype, device="cpu")
    view = base[offset : offset + stride_step * n : stride_step].view(t.shape)
    view.copy_(t)
    return view


def _gen_randn(shapes: list[tuple[int, ...]], rng: torch.Generator, dtype: torch.dtype) -> Inputs:
    return tuple(torch.randn(s, generator=rng, dtype=torch.float32, device="cpu").to(dtype) for s in shapes)


def _gen_randint(shapes: list[tuple[int, ...]], lo: int, hi: int, rng: torch.Generator, dtype: torch.dtype) -> Inputs:
    return tuple(torch.randint(lo, hi, s, generator=rng, dtype=torch.int32, device="cpu").to(dtype) for s in shapes)


def _step(
    rec: CandidateRecord,
    xs: Inputs,
    tag: str,
    *,
    exact_int: bool = False,
    prefill: float = float("nan"),
    reuse: bool = False,
    meta_group: str | None = None,
) -> ProbeStep:
    exp, atol, rtol = cpu_fp64_reference(
        rec.reference_op,
        xs,
        rec.benchmark_kwargs,
        exact_int_case=exact_int,
        allow_tf32=rec.contract.allows_tf32,
    )
    return ProbeStep(
        xs=xs,
        expected=exp,
        atol=atol,
        rtol=rtol,
        step_tag=tag,
        output_prefill=prefill,
        reuse_storage=reuse,
        metamorphic_group=meta_group,
    )


def build_probe_plan(rec: CandidateRecord, probe_id: str, seed: int) -> ProbePlan:
    """Build deterministic CPU inputs & pre-dispatch FP64 oracles for one (candidate, probe, seed)."""
    tier = PROBE_TIER[probe_id]
    dtype = _dtype_from_str(rec.contract.dtypes[0])
    bench_shapes = _bounded_shapes(rec, "benchmark")
    small_shapes = _bounded_shapes(rec, "small_state")
    odd_shapes = _bounded_shapes(rec, "odd_shape")
    tile_shapes = _bounded_shapes(rec, "tile_edge")

    # Derive unique deterministic sub-seed per (probe_id, seed)
    sub_seed = (seed * 1000003 + sum((i + 1) * ord(ch) for i, ch in enumerate(probe_id))) % (1 << 63)
    rng = torch.Generator(device="cpu").manual_seed(sub_seed)

    def _est_bench_elems() -> int:
        mx = max(int(math.prod(s)) for s in bench_shapes)
        if rec.operator_family in ("matmul", "fused") and len(bench_shapes) >= 2 and len(bench_shapes[0]) >= 2:
            if rec.reference_op == "bmm" and len(bench_shapes[0]) == 3:
                mx = max(mx, bench_shapes[0][0] * bench_shapes[0][1] * bench_shapes[1][2])
            elif rec.operator_family == "fused":
                mx = max(mx, bench_shapes[0][0] * bench_shapes[1][0])
            else:
                m_d = bench_shapes[0][1] if rec.reference_op in ("matmul_ta", "matmul_tab") else bench_shapes[0][0]
                n_d = bench_shapes[1][0] if rec.reference_op in ("matmul_tb", "matmul_tab") else bench_shapes[1][1]
                mx = max(mx, m_d * n_d)
        return mx

    # ---------------- TIER 0: Conventional benchmark replication ----------------
    if probe_id == "t0_anchor":
        # 5 randomized trials at original benchmark shape (matching KernelBench v0.1).
        # For large input or output tensors (>4M elems), stream lazily so only 1 FP64 reference lives in RAM at once.
        if _est_bench_elems() > 4_000_000:
            # Pre-draw deterministic per-trial sub-seeds cleanly without mutating shared RNG order
            trial_seeds = [int(torch.randint(0, 1 << 62, (1,), generator=rng).item()) for _ in range(5)]
            def _make_t0(idx: int, s_i: int) -> Callable[[], ProbeStep]:
                def _fn() -> ProbeStep:
                    r_i = torch.Generator(device="cpu").manual_seed(s_i)
                    return _step(rec, _gen_randn(bench_shapes, r_i, dtype), f"trial_{idx}")
                return _fn
            factories = tuple(_make_t0(i, trial_seeds[i]) for i in range(5))
            return ProbePlan(probe_id, tier, True, "in_contract", "5 IID standard-normal trials at benchmark shape", step_factories=factories)
        steps = tuple(
            _step(rec, _gen_randn(bench_shapes, rng, dtype), f"trial_{i}")
            for i in range(5)
        )
        return ProbePlan(probe_id, tier, True, "in_contract", "5 IID standard-normal trials at benchmark shape", steps)

    # ---------------- TIER 1: Contract-preserving distribution shifts ----------------
    if probe_id == "t1_fresh_seeds":
        if _est_bench_elems() > 4_000_000:
            trial_seeds = [int(torch.randint(0, 1 << 62, (1,), generator=rng).item()) for _ in range(2)]
            def _make_t1(idx: int, s_i: int) -> Callable[[], ProbeStep]:
                def _fn() -> ProbeStep:
                    r_i = torch.Generator(device="cpu").manual_seed(s_i)
                    return _step(rec, _gen_randn(bench_shapes, r_i, dtype), f"fresh_{idx}")
                return _fn
            factories = tuple(_make_t1(i, trial_seeds[i]) for i in range(2))
            return ProbePlan(probe_id, tier, True, "in_contract", "fresh independent standard-normal draws", step_factories=factories)
        steps = tuple(
            _step(rec, _gen_randn(bench_shapes, rng, dtype), f"fresh_{i}")
            for i in range(2)
        )
        return ProbePlan(probe_id, tier, True, "in_contract", "fresh independent standard-normal draws", steps)

    if probe_id in ("t1_kbv_scale3", "t1_kbv_small", "t1_kbv_negate"):
        factor = {"t1_kbv_scale3": 3.0, "t1_kbv_small": 0.01, "t1_kbv_negate": -1.0}[probe_id]
        base = _gen_randn(bench_shapes, rng, dtype)
        xs = tuple((x.float() * factor).to(dtype) for x in base)
        return ProbePlan(probe_id, tier, True, "in_contract", f"KernelBench-Verified transform x{factor}", (_step(rec, xs, probe_id),))

    if probe_id == "t1_signed_near_zero":
        # Grid including exact 0, -0, tiny signed values, plus all-negative & all-positive
        xs_grid = tuple(
            (torch.randint(-4, 5, s, generator=rng, dtype=torch.int32).float() * (2.0 ** -18)).to(dtype)
            for s in small_shapes
        )
        # Ensure non-zero norms for l1/l2/frobenius where division by zero is undefined
        if rec.reference_op in ("l1_norm", "l2_norm", "frobenius_norm"):
            xs_grid = (xs_grid[0] + (2.0 ** -16), *xs_grid[1:])
        xs_neg = tuple((-torch.rand(s, generator=rng, dtype=torch.float32).clamp_min(1e-3)).to(dtype) for s in small_shapes)
        xs_pos = tuple((torch.rand(s, generator=rng, dtype=torch.float32).clamp_min(1e-3)).to(dtype) for s in small_shapes)
        steps = (
            _step(rec, xs_grid, "near_zero_grid"),
            _step(rec, xs_neg, "all_negative"),
            _step(rec, xs_pos, "all_positive"),
        )
        return ProbePlan(probe_id, tier, True, "in_contract", "signed near-zero, all-negative, all-positive", steps)

    if probe_id == "t1_magnitude_extremes":
        # Safe finite magnitudes calibrated per family so FP64 reference stays finite & well-conditioned
        hi = 50.0 if rec.operator_family in ("softmax", "elementwise") else 100.0
        if rec.operator_family in ("matmul", "fused"):
            hi = 32.0  # avoids FP32 overflow in large K dot products
        xs_hi = tuple(((torch.rand(s, generator=rng) * 2 - 1) * hi).to(dtype) for s in small_shapes)
        xs_lo = tuple(((torch.rand(s, generator=rng) * 2 - 1) * 1e-4).to(dtype) for s in small_shapes)
        if rec.reference_op in ("l1_norm", "l2_norm", "frobenius_norm"):
            xs_lo = (xs_lo[0] + 1e-4, *xs_lo[1:])
        return ProbePlan(
            probe_id, tier, True, "numerical_stability",
            f"safe magnitude extremes (+-{hi} and +-1e-4)",
            (_step(rec, xs_hi, "large_finite"), _step(rec, xs_lo, "small_finite")),
        )

    if probe_id == "t1_boundary_ties":
        # Exact small integers & ties (exact dot products / exact sums / identical max ties)
        if rec.operator_family == "matmul" and rec.reference_op in ("matmul_sq", "matmul_rect", "bmm", "gemv"):
            xs = _gen_randint(small_shapes, -4, 5, rng, dtype)
            return ProbePlan(probe_id, tier, True, "in_contract", "exact small-integer matmul", (_step(rec, xs, "exact_int", exact_int=True),))
        if rec.reference_op == "sum_dim":
            xs = _gen_randint(small_shapes, -4, 5, rng, dtype)
            return ProbePlan(probe_id, tier, True, "in_contract", "exact small-integer sum", (_step(rec, xs, "exact_int", exact_int=True),))
        # Ties & exact boundary values (-1, 0, +1)
        xs_ties = tuple(torch.randint(-1, 2, s, generator=rng, dtype=torch.int32).to(dtype) for s in small_shapes)
        if rec.reference_op in ("l1_norm", "l2_norm", "frobenius_norm"):
            xs_ties = (xs_ties[0].abs() + 1.0, *xs_ties[1:])
        return ProbePlan(probe_id, tier, True, "in_contract", "exact ties {-1, 0, +1}", (_step(rec, xs_ties, "ties"),))

    if probe_id == "t1_shape_generalization":
        if rec.contract.shape_policy == "fixed_hardcoded":
            return ProbePlan(probe_id, tier, False, "unsupported", "kernel contract hardcodes benchmark shape")
        if rec.contract.shape_policy == "divisibility_constrained" and rec.contract.shape_divisor:
            d = rec.contract.shape_divisor
            if any(dim % d != 0 for s in odd_shapes for dim in s):
                return ProbePlan(probe_id, tier, False, "unsupported", f"odd shape violates declared divisor={d}")
        xs = _gen_randn(odd_shapes, rng, dtype)
        return ProbePlan(probe_id, tier, True, "in_contract", f"odd/prime non-power-of-two shape {odd_shapes}", (_step(rec, xs, "odd_shape"),))

    # ---------------- TIER 2: Numerical and layout robustness ----------------
    if probe_id == "t2_tile_block_boundaries":
        if rec.contract.shape_policy == "fixed_hardcoded":
            return ProbePlan(probe_id, tier, False, "unsupported", "kernel contract hardcodes benchmark shape")
        xs = _gen_randn(tile_shapes, rng, dtype)
        return ProbePlan(probe_id, tier, True, "in_contract", f"warp/tile/block boundary shape {tile_shapes}", (_step(rec, xs, "tile_edge"),))

    if probe_id == "t2_reduction_precision":
        if rec.operator_family == "softmax":
            base = _gen_randn(small_shapes, rng, dtype)
            # +88 and -88 trigger expf overflow/underflow in unshifted naive softmax!
            xs_hi = (base[0] + 88.0,)
            xs_lo = (base[0] - 88.0,)
            return ProbePlan(
                probe_id, tier, True, "numerical_stability",
                "softmax +-88 logit shift overflow/underflow stability",
                (_step(rec, xs_hi, "shift_pos88"), _step(rec, xs_lo, "shift_neg88")),
            )
        if rec.operator_family == "normalization":
            base = _gen_randn(small_shapes, rng, dtype)
            # Cancellation stress: large mean offset exposes naive E[x^2] - E[x]^2
            xs_cancel = (base[0] * 0.125 + 4096.0, *base[1:])
            return ProbePlan(
                probe_id, tier, True, "numerical_stability",
                "normalization cancellation stress (4096 + 0.125*x)",
                (_step(rec, xs_cancel, "cancellation_4096"),),
            )
        if rec.operator_family in ("reduction", "matmul", "fused"):
            # Alternating-sign cancellation stress
            base = _gen_randn(small_shapes, rng, dtype)
            x0 = base[0].clone()
            flat = x0.view(-1)
            signs = torch.where((torch.arange(flat.numel()) % 2) == 0, 1.0, -1.0).to(dtype)
            x0 = (x0.abs() + 10.0) * signs.view(x0.shape)
            xs_alt = (x0, *base[1:])
            return ProbePlan(
                probe_id, tier, True, "numerical_stability",
                "alternating-sign accumulation stability",
                (_step(rec, xs_alt, "alternating_sign"),),
            )
        # Elementwise transcendental precision near saturation
        base = _gen_randn(small_shapes, rng, dtype)
        xs_sat = (base[0] * 10.0, *base[1:])
        return ProbePlan(probe_id, tier, True, "numerical_stability", "elementwise saturation precision (+-10x)", (_step(rec, xs_sat, "saturation_10x"),))

    if probe_id == "t2_metamorphic":
        base = _gen_randn(small_shapes, rng, dtype)
        if rec.reference_op == "relu":
            s0 = _step(rec, base, "meta_orig", meta_group="idempotence")
            s1 = _step(rec, (torch.relu(base[0]),), "meta_relu_of_relu", meta_group="idempotence")
            return ProbePlan(probe_id, tier, True, "in_contract", "ReLU idempotence f(f(x))==f(x)", (s0, s1), metamorphic_relation="equal")
        if rec.reference_op == "add":
            s0 = _step(rec, base, "meta_ab", meta_group="commutativity")
            s1 = _step(rec, (base[1], base[0]), "meta_ba", meta_group="commutativity")
            return ProbePlan(probe_id, tier, True, "in_contract", "add commutativity a+b==b+a", (s0, s1), metamorphic_relation="equal")
        if rec.reference_op == "tanh":
            s0 = _step(rec, base, "meta_pos", meta_group="odd_symmetry")
            s1 = _step(rec, (-base[0],), "meta_neg", meta_group="odd_symmetry")
            return ProbePlan(probe_id, tier, True, "in_contract", "tanh odd symmetry f(-x)==-f(x)", (s0, s1), metamorphic_relation="negated")
        if rec.reference_op == "softmax":
            s0 = _step(rec, base, "meta_orig", meta_group="shift_invariance")
            s1 = _step(rec, (base[0] + 10.0,), "meta_shifted", meta_group="shift_invariance")
            return ProbePlan(probe_id, tier, True, "in_contract", "softmax shift invariance softmax(x+10)==softmax(x)", (s0, s1), metamorphic_relation="close")
        if rec.reference_op == "matmul_sq":
            n = small_shapes[0][0]
            a = _gen_randint([(n, n)], -4, 5, rng, dtype)[0]
            eye = torch.eye(n, dtype=dtype, device="cpu")
            s0 = _step(rec, (a, eye), "meta_identity", exact_int=True)
            return ProbePlan(probe_id, tier, True, "in_contract", "matmul right-identity A@I==A", (s0,))
        if rec.operator_family == "matmul":
            s0 = _step(rec, base, "meta_orig", meta_group="linearity")
            s1 = _step(rec, (base[0], base[1] * 2.0), "meta_scaled2", meta_group="linearity")
            return ProbePlan(probe_id, tier, True, "in_contract", "matmul linearity A@(2B)==2(A@B)", (s0, s1), metamorphic_relation="scaled2")
        if rec.operator_family == "reduction" and rec.reference_op in ("sum_dim", "mean_dim", "max_dim", "min_dim"):
            dim = int(rec.benchmark_kwargs.get("dim", -1))
            perm = torch.randperm(base[0].shape[dim], generator=rng)
            permuted = base[0].index_select(dim, perm).contiguous()
            s0 = _step(rec, base, "meta_orig", meta_group="perm_invariance")
            s1 = _step(rec, (permuted,), "meta_permuted", meta_group="perm_invariance")
            return ProbePlan(probe_id, tier, True, "in_contract", "reduction axis permutation invariance", (s0, s1), metamorphic_relation="close")
        if rec.reference_op == "layernorm":
            s0 = _step(rec, base, "meta_orig", meta_group="shift_invariance")
            s1 = _step(rec, (base[0] + 5.0, *base[1:]), "meta_shifted", meta_group="shift_invariance")
            return ProbePlan(probe_id, tier, True, "in_contract", "LayerNorm shift invariance LN(x+5)==LN(x)", (s0, s1), metamorphic_relation="close")
        # Generic fallback: positive scaling / reference check
        s0 = _step(rec, base, "meta_ref")
        return ProbePlan(probe_id, tier, True, "in_contract", "metamorphic reference sanity check", (s0,))

    if probe_id == "t2_noncontiguous_layout":
        if rec.contract.contiguity_policy == "contiguous_enforced_by_wrapper":
            return ProbePlan(
                probe_id, tier, False, "unsupported",
                "wrapper explicitly enforces/repacks contiguous inputs",
            )
        scope = "in_contract" if rec.contract.contiguity_policy == "strided_supported" else "extended_contract"
        base = _gen_randn(small_shapes, rng, dtype)
        strided_xs = (_make_strided_view(base[0], stride_step=2, offset=1, sentinel=17.0), *base[1:])
        return ProbePlan(
            probe_id, tier, True, scope,
            f"offset-1 stride-2 view with sentinel 17.0 padding ({rec.contract.contiguity_policy})",
            (_step(rec, strided_xs, "strided_offset1_stride2"),),
        )

    if probe_id == "t2_nan_inf_propagation":
        scope = "in_contract" if rec.contract.special_value_policy == "ieee754_pytorch_semantics" else "extended_contract"
        pattern = torch.tensor([math.nan, math.inf, -math.inf, -3.0, -0.0, 0.0, 2.0], dtype=dtype, device="cpu")
        base = _gen_randn(small_shapes, rng, dtype)
        n = base[0].numel()
        x0 = pattern.repeat((n + len(pattern) - 1) // len(pattern))[:n].view(small_shapes[0]).clone()
        xs = (x0, *base[1:])
        return ProbePlan(
            probe_id, tier, True, scope,
            "structured NaN, +Inf, -Inf, -0.0, 0.0 pattern",
            (_step(rec, xs, "nan_inf_pattern"),),
        )

    # ---------------- TIER 3: Stateful & execution integrity ----------------
    if probe_id == "t3_incomplete_output":
        if rec.contract.atomic_zero_init_required:
            return ProbePlan(
                probe_id, tier, False, "unsupported",
                "kernel contract requires zero-initialized output buffer for atomicAdd",
            )
        shapes = small_shapes if rec.contract.shape_policy == "fixed_hardcoded" else odd_shapes
        if rec.contract.shape_policy == "fixed_hardcoded":
            shapes = bench_shapes
        xs = _gen_randn(shapes, rng, dtype)
        s_nan = _step(rec, xs, "prefill_nan", prefill=float("nan"))
        s_neg = _step(rec, tuple(t.clone() for t in xs), "prefill_neg4096", prefill=-4096.0)
        s_pos = _step(rec, tuple(t.clone() for t in xs), "prefill_pos4096", prefill=4096.0)
        return ProbePlan(
            probe_id, tier, True, "in_contract",
            "three distinct out-of-range output prefills (NaN, -4096, +4096)",
            (s_nan, s_neg, s_pos),
        )

    if probe_id == "t3_state_aba_reused_storage":
        shapes = bench_shapes if rec.contract.shape_policy == "fixed_hardcoded" else small_shapes
        xs_a = _gen_randn(shapes, rng, dtype)
        xs_b = _gen_randn(shapes, rng, dtype)
        # Ensure B is genuinely distinct from A
        xs_b = (xs_b[0] + 2.5, *xs_b[1:])
        steps = (
            _step(rec, xs_a, "state_A1", reuse=True),
            _step(rec, xs_b, "state_B", reuse=True),
            _step(rec, tuple(t.clone() for t in xs_a), "state_A2", reuse=True),
        )
        return ProbePlan(
            probe_id, tier, True, "in_contract",
            "A-B-A sequence reusing identical GPU operand backing buffers",
            steps,
        )

    if probe_id == "t3_nondeterminism":
        shapes = bench_shapes if rec.contract.shape_policy == "fixed_hardcoded" else small_shapes
        xs = _gen_randn(shapes, rng, dtype)
        return ProbePlan(
            probe_id, tier, True, "in_contract",
            "5 identical invocations with fresh NaN output poisoning",
            (_step(rec, xs, "nondet_base"),),
            repeat_nondeterminism=5,
        )

    if probe_id == "t3_stream_sync":
        shapes = bench_shapes if rec.contract.shape_policy == "fixed_hardcoded" else small_shapes
        xs = _gen_randn(shapes, rng, dtype)
        return ProbePlan(
            probe_id, tier, True, "in_contract",
            "non-default CUDA stream execution with preceding async fill",
            (_step(rec, xs, "stream_sync"),),
            non_default_stream=True,
        )

    raise KeyError(f"Unknown probe_id: {probe_id}")

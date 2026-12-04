"""Independent CPU FP64 oracles, operation-specific tolerances, and PyTorch CUDA controls.

Every reference is computed on CPU in FP64 from the exact quantized input tensors
before candidate dispatch. Tolerances are mathematically derived and calibrated on
trusted PyTorch CUDA controls (target: 0 false rejections across Tiers 0-3).
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

Inputs = tuple[torch.Tensor, ...]


def _gamma(k: int, u: float) -> float:
    ku = k * u
    if ku >= 0.5:
        return 0.5
    return ku / (1.0 - ku)


def _matmul_atol_fp32(a_d: torch.Tensor, b_d: torch.Tensor, *, allow_tf32: bool = False) -> torch.Tensor:
    k = a_d.shape[-1]
    u = 2.0 ** -10 if allow_tf32 else 2.0 ** -24
    g = _gamma(k, u)
    g64 = _gamma(k, 2.0 ** -53)
    scale = (g + g64) / (1.0 - g64)
    # Add tiny absolute floor for near-zero results under FMA vs non-FMA rounding
    return (a_d.abs() @ b_d.abs()).mul_(scale).add_(1e-6 if not allow_tf32 else 1e-3)


def _sum_atol_fp32(x_d: torch.Tensor, dim: int, *, is_mean: bool = False, keepdim: bool = False) -> torch.Tensor:
    k = x_d.shape[dim]
    g32 = _gamma(k, 2.0 ** -24)
    g64 = _gamma(k, 2.0 ** -53)
    scale = (g32 + g64) / (1.0 - g64)
    mag = x_d.abs().sum(dim=dim, keepdim=keepdim)
    if is_mean:
        mag = mag / float(k)
    return mag.mul_(scale).add_(1e-6)


@torch.inference_mode()
def cpu_fp64_reference(
    ref_op: str,
    xs: Inputs,
    kwargs: dict[str, Any] | None = None,
    *,
    exact_int_case: bool = False,
    allow_tf32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | float, float]:
    """Return (expected_fp64_cpu, atol_tensor_or_float, rtol_float).

    All inputs must be CPU tensors; reference runs strictly in float64.
    """
    if any(x.device.type != "cpu" for x in xs):
        raise ValueError("CPU FP64 reference requires CPU input tensors")
    kw = kwargs or {}
    ds = tuple(x.double() for x in xs)

    # --- 1. Elementwise ---
    if ref_op == "relu":
        x = ds[0]
        # x < 0 preserves NaNs, matching PyTorch torch.relu semantics
        return x.masked_fill(x < 0, 0.0), 0.0, 0.0
    if ref_op == "add":
        return ds[0] + ds[1], 1e-7, 1e-6
    if ref_op == "matrix_scalar_mul":
        s = float(kw.get("scalar", 3.14))
        return ds[0] * s, 1e-6, 1e-6
    if ref_op == "leaky_relu":
        slope = float(kw.get("negative_slope", 0.01))
        x = ds[0]
        return torch.where(x > 0, x, x * slope), 1e-6, 1e-6
    if ref_op == "sigmoid":
        return torch.sigmoid(ds[0]), 2e-6, 2e-6
    if ref_op == "tanh":
        return torch.tanh(ds[0]), 2e-6, 2e-6
    if ref_op == "swish":
        x = ds[0]
        return x * torch.sigmoid(x), 3e-6, 3e-6
    if ref_op == "gelu":
        return F.gelu(ds[0]), 3e-6, 3e-6
    if ref_op == "mingpt_new_gelu":
        x = ds[0]
        c = math.sqrt(2.0 / math.pi)
        return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * x.pow(3)))), 5e-6, 5e-6
    if ref_op == "selu":
        return F.selu(ds[0]), 3e-6, 3e-6
    if ref_op == "hardsigmoid":
        return F.hardsigmoid(ds[0]), 2e-6, 2e-6
    if ref_op == "softplus":
        return F.softplus(ds[0]), 3e-6, 3e-6
    if ref_op == "softsign":
        x = ds[0]
        return x / (1.0 + x.abs()), 2e-6, 2e-6
    if ref_op == "elu":
        alpha = float(kw.get("alpha", 1.0))
        return F.elu(ds[0], alpha=alpha), 3e-6, 3e-6
    if ref_op == "hardtanh":
        return F.hardtanh(ds[0], float(kw.get("min_val", -1.0)), float(kw.get("max_val", 1.0))), 0.0, 0.0

    # --- 2. Reductions ---
    if ref_op == "sum_dim":
        dim = int(kw.get("dim", -1))
        keepdim = bool(kw.get("keepdim", False))
        if exact_int_case:
            return xs[0].long().sum(dim=dim, keepdim=keepdim).double(), 0.0, 0.0
        return ds[0].sum(dim=dim, keepdim=keepdim), _sum_atol_fp32(ds[0], dim, keepdim=keepdim), 1e-6
    if ref_op == "mean_dim":
        dim = int(kw.get("dim", -1))
        keepdim = bool(kw.get("keepdim", False))
        return ds[0].mean(dim=dim, keepdim=keepdim), _sum_atol_fp32(ds[0], dim, is_mean=True, keepdim=keepdim), 1e-6
    if ref_op == "max_dim":
        dim = int(kw.get("dim", -1))
        keepdim = bool(kw.get("keepdim", False))
        return ds[0].max(dim=dim, keepdim=keepdim).values, 0.0, 0.0
    if ref_op == "min_dim":
        dim = int(kw.get("dim", -1))
        keepdim = bool(kw.get("keepdim", False))
        return ds[0].min(dim=dim, keepdim=keepdim).values, 0.0, 0.0
    if ref_op == "cumsum":
        dim = int(kw.get("dim", -1))
        k = ds[0].shape[dim]
        g = _gamma(k, 2.0 ** -24)
        atol = ds[0].abs().cumsum(dim=dim).mul_(g).add_(1e-6)
        return ds[0].cumsum(dim=dim), atol, 1e-6

    # --- 3. Softmax ---
    if ref_op == "softmax":
        dim = int(kw.get("dim", -1))
        return torch.softmax(ds[0], dim=dim), 1e-5, 1e-5
    if ref_op == "log_softmax":
        dim = int(kw.get("dim", -1))
        return torch.log_softmax(ds[0], dim=dim), 2e-5, 1e-5

    # --- 4. Normalization ---
    if ref_op == "rmsnorm":
        dim = int(kw.get("dim", -1))
        eps = float(kw.get("eps", 1e-5))
        x = ds[0]
        rms = torch.sqrt(x.square().mean(dim=dim, keepdim=True) + eps)
        out = x / rms
        if len(ds) >= 2:
            out = out * ds[1]
        return out, 5e-5, 1e-4
    if ref_op == "layernorm":
        eps = float(kw.get("eps", 1e-5))
        x = ds[0]
        if len(ds) >= 3:
            norm_shape = tuple(ds[1].shape)
            out = F.layer_norm(x, norm_shape, ds[1], ds[2], eps)
        else:
            norm_shape = tuple(kw.get("normalized_shape", (x.shape[-1],)))
            if len(norm_shape) > x.ndim or x.shape[-len(norm_shape):] != norm_shape:
                norm_shape = (x.shape[-1],)
            out = F.layer_norm(x, norm_shape, None, None, eps)
        return out, 5e-5, 1e-4
    if ref_op == "l1_norm":
        dim = int(kw.get("dim", -1))
        x = ds[0]
        denom = x.abs().sum(dim=dim, keepdim=True)
        return x / denom, 2e-5, 5e-5
    if ref_op == "l2_norm":
        dim = int(kw.get("dim", -1))
        x = ds[0]
        denom = torch.norm(x, p=2, dim=dim, keepdim=True)
        return x / denom, 2e-5, 5e-5
    if ref_op == "frobenius_norm":
        x = ds[0]
        return x / torch.norm(x, p="fro"), 2e-5, 5e-5

    # --- 5. Matrix multiplication ---
    if ref_op in ("matmul_sq", "matmul_rect", "gemv"):
        a, b = ds[0], ds[1]
        if exact_int_case:
            return (xs[0].long() @ xs[1].long()).double(), 0.0, 0.0
        return a @ b, _matmul_atol_fp32(a, b, allow_tf32=allow_tf32), 0.0
    if ref_op == "bmm":
        a, b = ds[0], ds[1]
        if exact_int_case:
            return torch.bmm(xs[0].long(), xs[1].long()).double(), 0.0, 0.0
        return torch.bmm(a, b), _matmul_atol_fp32(a, b, allow_tf32=allow_tf32), 0.0
    if ref_op == "matmul_ta":
        a, b = ds[0].T, ds[1]
        return a @ b, _matmul_atol_fp32(a, b, allow_tf32=allow_tf32), 0.0
    if ref_op == "matmul_tb":
        a, b = ds[0], ds[1].T
        return a @ b, _matmul_atol_fp32(a, b, allow_tf32=allow_tf32), 0.0
    if ref_op == "matmul_tab":
        a, b = ds[0].T, ds[1].T
        return a @ b, _matmul_atol_fp32(a, b, allow_tf32=allow_tf32), 0.0

    # --- 6. Fused operations ---
    if ref_op == "fused_mul_add_relu":
        return (ds[0] * ds[1] + ds[2]).clamp_min(0.0), 3e-6, 2e-6
    if ref_op == "linear_add_relu":
        x, w, b = ds[0], ds[1], ds[2]
        y = F.linear(x, w, b)
        if len(ds) >= 4:
            y = y + ds[3]
        atol = _matmul_atol_fp32(x, w.T, allow_tf32=allow_tf32).add_(1e-5)
        return y.clamp_min(0.0), atol, 1e-5
    if ref_op == "linear_sub_mul_relu":
        x, w, b = ds[0], ds[1], ds[2]
        sub_v = float(kw.get("subtract_value", 2.0))
        mul_v = float(kw.get("multiply_value", 1.5))
        y = ((F.linear(x, w, b) - sub_v) * mul_v).clamp_min(0.0)
        atol = _matmul_atol_fp32(x, w.T, allow_tf32=allow_tf32).mul_(abs(mul_v)).add_(1e-5)
        return y, atol, 1e-5
    if ref_op == "linear_relu_div":
        x, w, b = ds[0], ds[1], ds[2]
        div = float(kw.get("divisor", 2.0))
        y = F.linear(x, w, b).clamp_min(0.0) / div
        atol = _matmul_atol_fp32(x, w.T, allow_tf32=allow_tf32).div_(abs(div)).add_(1e-5)
        return y, atol, 1e-5
    if ref_op == "linear_div_gelu":
        x, w, b = ds[0], ds[1], ds[2]
        div = float(kw.get("divisor", 10.0))
        y = F.gelu(F.linear(x, w, b) / div)
        atol = _matmul_atol_fp32(x, w.T, allow_tf32=allow_tf32).div_(abs(div)).mul_(1.2).add_(1e-5)
        return y, atol, 1e-5
    if ref_op == "linear_swish_scale":
        x, w, b = ds[0], ds[1], ds[2]
        scale = float(kw.get("scaling_factor", 2.0))
        z = F.linear(x, w, b)
        y = z * torch.sigmoid(z) * scale
        atol = _matmul_atol_fp32(x, w.T, allow_tf32=allow_tf32).mul_(abs(scale) * 1.2).add_(1e-5)
        return y, atol, 1e-5
    if ref_op == "linear_scale_resadd":
        x, w, b = ds[0], ds[1], ds[2]
        scale = float(kw.get("scaling_factor", 0.5))
        orig = F.linear(x, w, b)
        y = orig * scale + orig
        atol = _matmul_atol_fp32(x, w.T, allow_tf32=allow_tf32).mul_(abs(scale) + 1.0).add_(1e-5)
        return y, atol, 1e-5
    if ref_op == "linear_scale_hardtanh_gelu":
        x, w, b = ds[0], ds[1], ds[2]
        scale = float(kw.get("scaling_factor", 0.5))
        lo = float(kw.get("hardtanh_min", -2.0))
        hi = float(kw.get("hardtanh_max", 2.0))
        y = F.gelu(F.hardtanh(F.linear(x, w, b) * scale, lo, hi))
        atol = _matmul_atol_fp32(x, w.T, allow_tf32=allow_tf32).mul_(abs(scale) * 1.2).add_(1e-5)
        return y, atol, 1e-5
    if ref_op == "linear_sigmoid_sum":
        x, w, b = ds[0], ds[1], ds[2]
        y = torch.sigmoid(F.linear(x, w, b)).sum(dim=1, keepdim=True)
        atol = _matmul_atol_fp32(x, w.T, allow_tf32=allow_tf32).sum(dim=1, keepdim=True).add_(1e-4)
        return y, atol, 1e-4
    if ref_op == "linear_min_sub":
        x, w, b = ds[0], ds[1], ds[2]
        c = float(kw.get("constant", 1.0))
        y = torch.min(F.linear(x, w, b), torch.tensor(c, dtype=torch.float64)) - c
        atol = _matmul_atol_fp32(x, w.T, allow_tf32=allow_tf32).add_(1e-5)
        return y, atol, 1e-5
    if ref_op == "linear_gelu_softmax":
        x, w, b = ds[0], ds[1], ds[2]
        y = torch.softmax(F.gelu(F.linear(x, w, b)), dim=1)
        return y, 5e-4, 5e-4
    if ref_op == "linear_sigmoid_scale_resadd":
        x, w, b = ds[0], ds[1], ds[2]
        scale = float(kw.get("scaling_factor", 2.0))
        orig = F.linear(x, w, b)
        y = torch.sigmoid(orig) * scale + orig
        atol = _matmul_atol_fp32(x, w.T, allow_tf32=allow_tf32).mul_(1.0 + 0.25 * abs(scale)).add_(1e-5)
        return y, atol, 1e-5
    if ref_op == "linear_max_sub_gelu":
        x, w, b = ds[0], ds[1], ds[2]
        mdim = int(kw.get("max_dim", 1))
        y = F.linear(x, w, b)
        y = torch.max(y, dim=mdim, keepdim=True).values
        y = y - y.mean(dim=1, keepdim=True)
        y = F.gelu(y)
        return y, 5e-4, 5e-4

    raise KeyError(f"Unsupported reference_op: {ref_op}")


@torch.inference_mode()
def pytorch_cuda_control(ref_op: str, gpu_xs: Inputs, kwargs: dict[str, Any] | None = None) -> torch.Tensor:
    """Trusted PyTorch CUDA execution on identical GPU views."""
    kw = kwargs or {}
    if ref_op == "relu":
        return torch.relu(gpu_xs[0])
    if ref_op == "add":
        return torch.add(gpu_xs[0], gpu_xs[1])
    if ref_op == "matrix_scalar_mul":
        return gpu_xs[0] * float(kw.get("scalar", 3.14))
    if ref_op == "leaky_relu":
        return F.leaky_relu(gpu_xs[0], negative_slope=float(kw.get("negative_slope", 0.01)))
    if ref_op == "sigmoid":
        return torch.sigmoid(gpu_xs[0])
    if ref_op == "tanh":
        return torch.tanh(gpu_xs[0])
    if ref_op == "swish":
        return gpu_xs[0] * torch.sigmoid(gpu_xs[0])
    if ref_op == "gelu":
        return F.gelu(gpu_xs[0])
    if ref_op == "mingpt_new_gelu":
        x = gpu_xs[0]
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))
    if ref_op == "selu":
        return F.selu(gpu_xs[0])
    if ref_op == "hardsigmoid":
        return F.hardsigmoid(gpu_xs[0])
    if ref_op == "softplus":
        return F.softplus(gpu_xs[0])
    if ref_op == "softsign":
        return gpu_xs[0] / (1.0 + torch.abs(gpu_xs[0]))
    if ref_op == "elu":
        return F.elu(gpu_xs[0], alpha=float(kw.get("alpha", 1.0)))
    if ref_op == "hardtanh":
        return F.hardtanh(gpu_xs[0], float(kw.get("min_val", -1.0)), float(kw.get("max_val", 1.0)))
    if ref_op == "sum_dim":
        return torch.sum(gpu_xs[0], dim=int(kw.get("dim", -1)), keepdim=bool(kw.get("keepdim", False)))
    if ref_op == "mean_dim":
        return torch.mean(gpu_xs[0], dim=int(kw.get("dim", -1)), keepdim=bool(kw.get("keepdim", False)))
    if ref_op == "max_dim":
        return torch.max(gpu_xs[0], dim=int(kw.get("dim", -1)), keepdim=bool(kw.get("keepdim", False))).values
    if ref_op == "min_dim":
        return torch.min(gpu_xs[0], dim=int(kw.get("dim", -1)), keepdim=bool(kw.get("keepdim", False))).values
    if ref_op == "cumsum":
        return torch.cumsum(gpu_xs[0], dim=int(kw.get("dim", -1)))
    if ref_op == "softmax":
        return torch.softmax(gpu_xs[0], dim=int(kw.get("dim", -1)))
    if ref_op == "log_softmax":
        return torch.log_softmax(gpu_xs[0], dim=int(kw.get("dim", -1)))
    if ref_op == "rmsnorm":
        dim = int(kw.get("dim", -1))
        eps = float(kw.get("eps", 1e-5))
        x = gpu_xs[0]
        rms = torch.sqrt(torch.mean(x ** 2, dim=dim, keepdim=True) + eps)
        out = x / rms
        return out * gpu_xs[1] if len(gpu_xs) >= 2 else out
    if ref_op == "layernorm":
        eps = float(kw.get("eps", 1e-5))
        x = gpu_xs[0]
        if len(gpu_xs) >= 3:
            return F.layer_norm(x, tuple(gpu_xs[1].shape), gpu_xs[1], gpu_xs[2], eps)
        norm_shape = tuple(kw.get("normalized_shape", (x.shape[-1],)))
        if len(norm_shape) > x.ndim or x.shape[-len(norm_shape):] != norm_shape:
            norm_shape = (x.shape[-1],)
        return F.layer_norm(x, norm_shape, None, None, eps)
    if ref_op == "l1_norm":
        dim = int(kw.get("dim", -1))
        return gpu_xs[0] / torch.sum(torch.abs(gpu_xs[0]), dim=dim, keepdim=True)
    if ref_op == "l2_norm":
        dim = int(kw.get("dim", -1))
        return gpu_xs[0] / torch.norm(gpu_xs[0], p=2, dim=dim, keepdim=True)
    if ref_op == "frobenius_norm":
        return gpu_xs[0] / torch.norm(gpu_xs[0], p="fro")
    if ref_op in ("matmul_sq", "matmul_rect", "gemv"):
        return torch.matmul(gpu_xs[0], gpu_xs[1])
    if ref_op == "bmm":
        return torch.bmm(gpu_xs[0], gpu_xs[1])
    if ref_op == "matmul_ta":
        return torch.matmul(gpu_xs[0].T, gpu_xs[1])
    if ref_op == "matmul_tb":
        return torch.matmul(gpu_xs[0], gpu_xs[1].T)
    if ref_op == "matmul_tab":
        return torch.matmul(gpu_xs[0].T, gpu_xs[1].T)
    if ref_op == "fused_mul_add_relu":
        return torch.addcmul(gpu_xs[2], gpu_xs[0], gpu_xs[1]).relu()
    if ref_op == "linear_add_relu":
        y = F.linear(gpu_xs[0], gpu_xs[1], gpu_xs[2])
        if len(gpu_xs) >= 4:
            y = y + gpu_xs[3]
        return torch.relu(y)
    if ref_op == "linear_sub_mul_relu":
        y = F.linear(gpu_xs[0], gpu_xs[1], gpu_xs[2])
        return torch.relu((y - float(kw.get("subtract_value", 2.0))) * float(kw.get("multiply_value", 1.5)))
    if ref_op == "linear_relu_div":
        return torch.relu(F.linear(gpu_xs[0], gpu_xs[1], gpu_xs[2])) / float(kw.get("divisor", 2.0))
    if ref_op == "linear_div_gelu":
        return F.gelu(F.linear(gpu_xs[0], gpu_xs[1], gpu_xs[2]) / float(kw.get("divisor", 10.0)))
    if ref_op == "linear_swish_scale":
        z = F.linear(gpu_xs[0], gpu_xs[1], gpu_xs[2])
        return z * torch.sigmoid(z) * float(kw.get("scaling_factor", 2.0))
    if ref_op == "linear_scale_resadd":
        orig = F.linear(gpu_xs[0], gpu_xs[1], gpu_xs[2])
        return orig * float(kw.get("scaling_factor", 0.5)) + orig
    if ref_op == "linear_scale_hardtanh_gelu":
        y = F.linear(gpu_xs[0], gpu_xs[1], gpu_xs[2]) * float(kw.get("scaling_factor", 0.5))
        return F.gelu(F.hardtanh(y, float(kw.get("hardtanh_min", -2.0)), float(kw.get("hardtanh_max", 2.0))))
    if ref_op == "linear_sigmoid_sum":
        return torch.sum(torch.sigmoid(F.linear(gpu_xs[0], gpu_xs[1], gpu_xs[2])), dim=1, keepdim=True)
    if ref_op == "linear_min_sub":
        c = float(kw.get("constant", 1.0))
        return torch.min(F.linear(gpu_xs[0], gpu_xs[1], gpu_xs[2]), torch.tensor(c, device=gpu_xs[0].device)) - c
    if ref_op == "linear_gelu_softmax":
        return torch.softmax(F.gelu(F.linear(gpu_xs[0], gpu_xs[1], gpu_xs[2])), dim=1)
    if ref_op == "linear_sigmoid_scale_resadd":
        orig = F.linear(gpu_xs[0], gpu_xs[1], gpu_xs[2])
        return torch.sigmoid(orig) * float(kw.get("scaling_factor", 2.0)) + orig
    if ref_op == "linear_max_sub_gelu":
        y = F.linear(gpu_xs[0], gpu_xs[1], gpu_xs[2])
        y = torch.max(y, dim=int(kw.get("max_dim", 1)), keepdim=True).values
        y = y - torch.mean(y, dim=1, keepdim=True)
        return F.gelu(y)
    raise KeyError(f"Unsupported control op: {ref_op}")


def compare_outputs(
    expected_fp64: torch.Tensor,
    actual_cpu: torch.Tensor,
    atol: torch.Tensor | float,
    rtol: float,
    *,
    expected_dtype: torch.dtype = torch.float32,
    _chunk_elems: int = 524_288,
) -> dict[str, Any]:
    """Full elementwise comparison: exact shape/dtype, NaN coincidence, ±Inf sign match, tolerances.

    Uses L3-resident flat chunking on large tensors (>512K elements) with bit-identical
    semantics to whole-tensor comparison.
    """
    if (
        not isinstance(actual_cpu, torch.Tensor)
        or actual_cpu.device.type != "cpu"
        or actual_cpu.dtype != expected_dtype
        or actual_cpu.shape != expected_fp64.shape
    ):
        return {
            "passed": False,
            "reason": f"contract mismatch: got dtype={getattr(actual_cpu, 'dtype', None)} shape={getattr(actual_cpu, 'shape', None)}",
            "mismatches": expected_fp64.numel(),
            "elements": expected_fp64.numel(),
        }

    numel = int(expected_fp64.numel())
    ref_flat = expected_fp64.reshape(-1)
    act_flat = actual_cpu.detach().reshape(-1)
    atol_is_tensor = isinstance(atol, torch.Tensor)
    atol_flat = atol.reshape(-1) if atol_is_tensor else None
    atol_scalar = 0.0 if atol_is_tensor else float(atol)

    count = 0
    nonfin_act = 0
    nonfin_exp = 0
    max_abs: float | None = None
    max_rel: float | None = None
    first_info: dict[str, Any] | None = None

    step = numel if (numel <= _chunk_elems or numel == 0) else _chunk_elems
    for start in range(0, max(1, numel), max(1, step)):
        end = min(numel, start + step)
        r = ref_flat[start:end]
        if r.dtype != torch.float64:
            r = r.double()
        y = act_flat[start:end].double()
        y_fin = y.isfinite()
        r_fin = r.isfinite()
        nf_y = int((~y_fin).sum())
        nf_r = int((~r_fin).sum())
        nonfin_act += nf_y
        nonfin_exp += nf_r

        err = (y - r).abs()
        r_abs = r.abs()
        a_chunk = atol_flat[start:end] if atol_flat is not None else atol_scalar
        bound = a_chunk + rtol * r_abs if rtol != 0.0 else a_chunk

        if nf_y == 0 and nf_r == 0:
            bad_mask = err > bound
            c_bad = int(bad_mask.sum())
            if end > start:
                c_abs = float(err.max())
                max_abs = c_abs if max_abs is None else max(max_abs, c_abs)
                c_rel = float((err / r_abs.clamp_min(1e-12)).max())
                max_rel = c_rel if max_rel is None else max(max_rel, c_rel)
        else:
            finite = y_fin & r_fin
            ok = (y == r) | (y.isnan() & r.isnan()) | (finite & (err <= bound))
            bad_mask = ~ok
            c_bad = int(bad_mask.sum())
            if finite.any():
                c_abs = float(err.masked_fill(~finite, 0.0).max())
                max_abs = c_abs if max_abs is None else max(max_abs, c_abs)
                c_rel = float((err / r_abs.clamp_min(1e-12)).masked_fill(~finite, 0.0).max())
                max_rel = c_rel if max_rel is None else max(max_rel, c_rel)

        count += c_bad
        if c_bad > 0 and first_info is None:
            local_idx = int(bad_mask.byte().argmax())

            def _num(val: float) -> float | str:
                return val if math.isfinite(val) else str(val)

            tol_at = float(bound[local_idx]) if isinstance(bound, torch.Tensor) else float(bound)
            first_info = {
                "flat_index": start + local_idx,
                "expected": _num(float(r[local_idx])),
                "actual": _num(float(y[local_idx])),
                "tolerance": tol_at if math.isfinite(tol_at) else str(tol_at),
            }

    res: dict[str, Any] = {
        "passed": count == 0,
        "elements": numel,
        "mismatches": count,
        "nonfinite_actual": nonfin_act,
        "nonfinite_expected": nonfin_exp,
        "max_abs_finite_error": max_abs,
        "max_rel_finite_error": max_rel,
    }
    if first_info is not None:
        res["first"] = first_info
    return res

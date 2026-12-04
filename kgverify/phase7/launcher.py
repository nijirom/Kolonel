"""Fail-closed declarative CUDA NVRTC and Triton AST kernel compiler & launcher.

Key invariants:
1. Never executes archived host Python or C++ wrapper code.
2. Verifies exact SHA-256 of device_unit before compilation/loading.
3. Validates CUDA kernel ABI via cuFuncGetParamInfo before launch.
4. Caches compiled CUBINs & Triton artifacts using environment-sensitive keys.
5. Preflights physical memory spans before any non-contiguous view dispatch.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter_ns
from typing import Any, Callable

import torch

from .contracts import pytorch_cuda_control
from .extract import _audit_triton_ast_node
from .schema import CandidateRecord, LaunchSpec, sha256_bytes, sha256_text


class CompilationError(RuntimeError):
    """Raised when NVRTC or Triton compilation fails on a reviewed device unit."""


class PreflightSafetyError(ValueError):
    """Raised when physical span or ABI validation fails before launch."""


# --- Safe Declarative Arithmetic Expression Evaluator (NO eval()) ---

_SAFE_FUNCS: dict[str, Callable[..., int]] = {
    "min": min,
    "max": max,
    "cdiv": lambda a, b: (int(a) + int(b) - 1) // int(b),
    "next_pow2": lambda x: 1 if int(x) <= 1 else 1 << (int(x) - 1).bit_length(),
}


def eval_int_expr(expr: str | int, env: dict[str, int]) -> int:
    """Safely evaluate a pure integer arithmetic AST expression."""
    if isinstance(expr, int):
        return int(expr)
    node = ast.parse(str(expr).strip(), mode="eval").body

    def _eval(n: ast.AST) -> int:
        if isinstance(n, ast.Constant) and isinstance(n.value, int) and not isinstance(n.value, bool):
            return int(n.value)
        if isinstance(n, ast.Name):
            if n.id not in env:
                raise ValueError(f"Unknown launch expression symbol: {n.id}")
            return int(env[n.id])
        if isinstance(n, ast.UnaryOp):
            v = _eval(n.operand)
            if isinstance(n.op, ast.UAdd):
                return +v
            if isinstance(n.op, ast.USub):
                return -v
        if isinstance(n, ast.BinOp):
            l, r = _eval(n.left), _eval(n.right)
            if isinstance(n.op, ast.Add):
                return l + r
            if isinstance(n.op, ast.Sub):
                return l - r
            if isinstance(n.op, ast.Mult):
                return l * r
            if isinstance(n.op, ast.FloorDiv):
                return l // r
            if isinstance(n.op, ast.Mod):
                return l % r
            if isinstance(n.op, ast.LShift):
                return l << r
            if isinstance(n.op, ast.RShift):
                return l >> r
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _SAFE_FUNCS:
            args = [_eval(a) for a in n.args]
            return int(_SAFE_FUNCS[n.func.id](*args))
        raise ValueError(f"Unsupported AST construct in launch expr: {expr!r}")

    return _eval(node)


def build_dim_env(rec: CandidateRecord, xs: tuple[torch.Tensor, ...], out: torch.Tensor) -> dict[str, int]:
    """Compute canonical dimension variables from actual input/output tensors."""
    x0 = xs[0]
    env: dict[str, int] = {
        "numel": int(x0.numel()),
        "out_numel": int(out.numel()),
        "ndim": int(x0.ndim),
        "cols": int(x0.shape[-1]) if x0.ndim >= 1 else 1,
        "rows": int(x0.numel() // x0.shape[-1]) if x0.ndim >= 1 and x0.shape[-1] > 0 else 1,
        "out_cols": int(out.shape[-1]) if out.ndim >= 1 else 1,
        "out_rows": int(out.numel() // out.shape[-1]) if out.ndim >= 1 and out.shape[-1] > 0 else 1,
    }
    for i, s in enumerate(x0.shape):
        env[f"d{i}"] = int(s)
    for t_idx, t in enumerate(xs):
        env[f"numel_{t_idx}"] = int(t.numel())
        for ax, s in enumerate(t.shape):
            env[f"x{t_idx}_d{ax}"] = int(s)
        for ax, st in enumerate(t.stride()):
            env[f"x{t_idx}_s{ax}"] = int(st)
    for ax, st in enumerate(out.stride()):
        env[f"out_s{ax}"] = int(st)

    # Reduction / normalization axis variables
    dim = int(rec.benchmark_kwargs.get("dim", -1))
    if x0.ndim > 0:
        d_norm = dim % x0.ndim
        env["dim_size"] = int(x0.shape[d_norm])
        env["outer"] = int(math.prod(x0.shape[:d_norm])) if d_norm > 0 else 1
        env["inner"] = int(math.prod(x0.shape[d_norm + 1:])) if d_norm + 1 < x0.ndim else 1
        env["batch"] = int(x0.shape[0])

    # Matmul / fused linear canonical M, N, K
    if rec.operator_family == "matmul" and len(xs) >= 2:
        a, b = xs[0], xs[1]
        op = rec.reference_op
        if op == "bmm":
            env.update(B=int(a.shape[0]), M=int(a.shape[1]), K=int(a.shape[2]), N=int(b.shape[2]))
        elif op == "matmul_ta":
            env.update(M=int(a.shape[1]), K=int(a.shape[0]), N=int(b.shape[1]))
        elif op == "matmul_tb":
            env.update(M=int(a.shape[0]), K=int(a.shape[1]), N=int(b.shape[0]))
        elif op == "matmul_tab":
            env.update(M=int(a.shape[1]), K=int(a.shape[0]), N=int(b.shape[0]))
        else:
            env.update(M=int(a.shape[0]), K=int(a.shape[1]), N=int(b.shape[1]))
    elif rec.operator_family == "fused" and len(xs) >= 2 and xs[0].ndim == 2 and xs[1].ndim == 2:
        # F.linear(x[M,K], weight[N,K], bias[N])
        env.update(M=int(xs[0].shape[0]), K=int(xs[0].shape[1]), N=int(xs[1].shape[0]))
    return env


def physical_span_preflight(rec: CandidateRecord, xs: tuple[torch.Tensor, ...]) -> None:
    """Ensure both logical strided span and (for stride-blind kernels) contiguous span fit allocated memory."""
    for t in xs:
        total_elems = t.untyped_storage().nbytes() // t.element_size()
        off = t.storage_offset()
        if off < 0:
            raise PreflightSafetyError("negative storage offset")
        if t.numel() > 0:
            # Logical strided span
            max_idx = off + sum((s - 1) * st for s, st in zip(t.shape, t.stride()) if st > 0)
            min_idx = off + sum((s - 1) * st for s, st in zip(t.shape, t.stride()) if st < 0)
            if min_idx < 0 or max_idx >= total_elems:
                raise PreflightSafetyError(f"logical strided span [{min_idx}, {max_idx}] out of backing [0, {total_elems})")
            # If kernel ignores stride, verify naive contiguous physical read stays safely in-bounds!
            if rec.contract.contiguity_policy != "strided_supported":
                if off + t.numel() > total_elems:
                    raise PreflightSafetyError(
                        f"unit-stride physical span {off + t.numel()} exceeds backing {total_elems}"
                    )


def copy_views_to_cuda(
    host_xs: tuple[torch.Tensor, ...],
    reuse_bases: tuple[torch.Tensor, ...] | None = None,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Copy full backing storages (preserving offsets & sentinel holes) to cuda:0."""
    flat = tuple(
        x.as_strided((x.untyped_storage().nbytes() // x.element_size(),), (1,), 0)
        for x in host_xs
    )
    if reuse_bases is None:
        bases = tuple(torch.empty_like(f, device="cuda:0") for f in flat)
    else:
        bases = reuse_bases
    for dst, src in zip(bases, flat, strict=True):
        if dst.shape != src.shape or dst.dtype != src.dtype:
            raise ValueError("state sequence changed backing storage shape/dtype")
        dst.copy_(src)
    views = tuple(
        b.as_strided(x.shape, x.stride(), x.storage_offset())
        for b, x in zip(bases, host_xs, strict=True)
    )
    return bases, views


# --- CUDA Toolkit Include Detection ---

def _find_cuda_include_dirs() -> list[str]:
    dirs: list[str] = []
    for env_key in ("CUDA_PATH", "CUDA_HOME"):
        val = os.environ.get(env_key)
        if val:
            inc = Path(val) / "include"
            if inc.is_dir():
                dirs.append(str(inc))
    for cand in (
        Path("/usr/local/cuda/include"),
        *sorted(Path("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA").glob("v*/include"), reverse=True),
    ):
        if cand.is_dir() and str(cand) not in dirs:
            dirs.append(str(cand))
    return dirs


def _checked_cu(fn, *args):
    status, *values = fn(*args)
    if int(status) != 0:
        raise RuntimeError(f"{fn.__name__}: {status!s} ({int(status)})")
    return values[0] if len(values) == 1 else values


def _nvrtc_compile_cached(
    device_unit: str,
    entry_name: str,
    cache_dir: Path,
    extra_flags: tuple[str, ...] = (),
) -> tuple[bytes, bytes, dict[str, Any]]:
    """Compile CUDA device unit via NVRTC with environment-keyed disk caching."""
    from cuda.bindings import nvrtc as nv

    major, minor = torch.cuda.get_device_capability(0)
    nvrtc_ver = list(_checked_cu(nv.nvrtcVersion))
    inc_dirs = _find_cuda_include_dirs()
    options_str = [
        f"--gpu-architecture=sm_{major}{minor}",
        "--std=c++17",
        *(f"-I{d}" for d in inc_dirs),
        *extra_flags,
    ]
    key_payload = json.dumps(
        {
            "unit_sha256": sha256_text(device_unit),
            "entry": entry_name,
            "sm": [major, minor],
            "nvrtc_ver": nvrtc_ver,
            "options": options_str,
        },
        sort_keys=True,
    )
    cache_key = sha256_text(key_payload)
    cubin_path = cache_dir / "nvrtc" / f"{cache_key}.cubin"
    meta_path = cache_dir / "nvrtc" / f"{cache_key}.json"

    t0 = perf_counter_ns()
    if cubin_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cubin = cubin_path.read_bytes()
        if sha256_bytes(cubin) == meta["cubin_sha256"]:
            return cubin, meta["lowered_name"].encode("ascii"), {
                **meta,
                "cache_hit": True,
                "compile_wall_ns": perf_counter_ns() - t0,
            }

    options = [o.encode("utf-8") for o in options_str]
    expr = entry_name.encode("utf-8")
    prog = _checked_cu(nv.nvrtcCreateProgram, device_unit.encode("utf-8"), b"reviewed_device.cu", 0, [], [])
    try:
        _checked_cu(nv.nvrtcAddNameExpression, prog, expr)
        status = nv.nvrtcCompileProgram(prog, len(options), options)[0]
        if int(status) != 0:
            log_size = _checked_cu(nv.nvrtcGetProgramLogSize, prog)
            log_buf = bytearray(log_size)
            _checked_cu(nv.nvrtcGetProgramLog, prog, log_buf)
            log_text = bytes(log_buf).decode("utf-8", errors="replace").strip()
            raise CompilationError(f"NVRTC failed ({status!s}): {log_text[:2000]}")
        lowered = bytes(_checked_cu(nv.nvrtcGetLoweredName, prog, expr))
        cubin_size = _checked_cu(nv.nvrtcGetCUBINSize, prog)
        cubin_buf = bytearray(cubin_size)
        _checked_cu(nv.nvrtcGetCUBIN, prog, cubin_buf)
        cubin = bytes(cubin_buf)
    finally:
        _checked_cu(nv.nvrtcDestroyProgram, prog)

    elapsed = perf_counter_ns() - t0
    cubin_sha = sha256_bytes(cubin)
    meta = {
        "cache_key": cache_key,
        "cubin_sha256": cubin_sha,
        "lowered_name": lowered.decode("ascii"),
        "nvrtc_version": nvrtc_ver,
        "sm": [major, minor],
        "compiler_options": options_str,
        "cache_hit": False,
        "compile_wall_ns": elapsed,
    }
    cubin_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_c = cubin_path.with_suffix(".cubin.tmp")
    tmp_c.write_bytes(cubin)
    tmp_c.replace(cubin_path)
    tmp_m = meta_path.with_suffix(".json.tmp")
    tmp_m.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    tmp_m.replace(meta_path)
    return cubin, lowered, meta


def _ctype_scalar(ctype: str, value: int | float) -> Any:
    if ctype in ("int32", "int"):
        return ctypes.c_int32(int(value))
    if ctype in ("uint32", "unsigned int"):
        return ctypes.c_uint32(int(value))
    if ctype in ("int64", "long", "long long"):
        return ctypes.c_int64(int(value))
    if ctype in ("uint64", "unsigned long", "unsigned long long"):
        return ctypes.c_uint64(int(value))
    if ctype in ("float32", "float"):
        return ctypes.c_float(float(value))
    if ctype in ("float64", "double"):
        return ctypes.c_double(float(value))
    raise ValueError(f"Unsupported scalar ctype: {ctype}")


def _expected_param_size(binding: dict[str, Any]) -> int:
    kind = binding["kind"]
    if kind in ("in_ptr", "out_ptr", "workspace_ptr", "null_ptr"):
        return 8
    ctype = binding.get("ctype", "int32")
    return {
        "int32": 4,
        "int": 4,
        "uint32": 4,
        "unsigned int": 4,
        "float32": 4,
        "float": 4,
        "int64": 8,
        "long": 8,
        "long long": 8,
        "uint64": 8,
        "unsigned long": 8,
        "unsigned long long": 8,
        "float64": 8,
        "double": 8,
    }[ctype]


def _validate_cuda_abi(cu, func, bindings: tuple[dict[str, Any], ...]) -> list[dict[str, int]]:
    """Verify compiled CUBIN parameter count and byte sizes match LaunchSpec before launch."""
    abi_info = []
    for i, b in enumerate(bindings):
        want_size = _expected_param_size(b)
        st, off, sz = cu.cuFuncGetParamInfo(func, i)
        if int(st) != 0:
            raise PreflightSafetyError(f"cuFuncGetParamInfo failed at param {i}: {st!s}")
        if int(sz) != want_size:
            raise PreflightSafetyError(f"ABI size mismatch at param {i}: CUBIN expects {sz}B, spec supplies {want_size}B")
        abi_info.append({"index": i, "offset": int(off), "size": int(sz)})
    # Ensure kernel does NOT expect additional unprovided parameters!
    st_extra, _, _ = cu.cuFuncGetParamInfo(func, len(bindings))
    if int(st_extra) == 0:
        raise PreflightSafetyError(f"ABI count mismatch: CUBIN expects more than {len(bindings)} parameters")
    return abi_info


def _split_top_level_commas(rule: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in rule:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return [p for p in parts if p]


def _parse_grid_tuple(rule: str, env: dict[str, int]) -> tuple[int, int, int]:
    parts = _split_top_level_commas(rule)
    vals = [max(1, eval_int_expr(p, env)) for p in parts]
    while len(vals) < 3:
        vals.append(1)
    return vals[0], vals[1], vals[2]


def _parse_block_tuple(block_dim: tuple[int | str, ...], env: dict[str, int]) -> tuple[int, int, int]:
    vals = [max(1, eval_int_expr(b, env)) for b in block_dim]
    while len(vals) < 3:
        vals.append(1)
    return vals[0], vals[1], vals[2]


# --- Safe Triton Restricted Loader ---

_SAFE_TRITON_BUILTINS = {
    "range": range,
    "min": min,
    "max": max,
    "abs": abs,
    "int": int,
    "float": float,
    "bool": bool,
    "len": len,
    "tuple": tuple,
    "list": list,
    "dict": dict,
    "str": str,
    "isinstance": isinstance,
    "ValueError": ValueError,
    "True": True,
    "False": False,
    "None": None,
}


def _load_audited_triton_kernel(device_unit: str, entry_name: str, cache_dir: Path):
    """Parse, re-audit, strip import nodes, write to a real cache file (for inspect.getsource),
    and load ONLY @triton.jit functions in restricted globals without __import__."""
    import triton
    import triton.language as tl

    tree = ast.parse(device_unit)
    violation = _audit_triton_ast_node(tree)
    if violation is not None:
        raise PreflightSafetyError(f"Triton AST safety check rejected device unit: {violation}")

    # Strip import statements (pre-injected into namespace) so __import__ is never needed or exposed!
    clean_body = [n for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))]
    clean_tree = ast.Module(body=clean_body, type_ignores=[])
    ast.fix_missing_locations(clean_tree)
    clean_source = ast.unparse(clean_tree) + "\n"

    # Triton's @triton.jit calls inspect.getsource(), which requires a readable filename on disk
    src_dir = cache_dir / "triton_src"
    src_dir.mkdir(parents=True, exist_ok=True)
    src_file = src_dir / f"{sha256_text(clean_source)[:24]}_{entry_name}.py"
    if not src_file.is_file():
        tmp = src_file.with_suffix(".py.tmp")
        tmp.write_text(clean_source, encoding="utf-8")
        tmp.replace(src_file)

    ns: dict[str, Any] = {
        "__builtins__": _SAFE_TRITON_BUILTINS,
        "triton": triton,
        "tl": tl,
        "math": math,
    }
    try:
        code_obj = compile(clean_source, filename=str(src_file), mode="exec")
        exec(code_obj, ns, ns)  # noqa: S102 — strictly AST-audited, import-free @triton.jit definitions only
    except Exception as exc:
        raise CompilationError(f"Failed loading audited Triton AST: {type(exc).__name__}: {exc}") from exc

    if entry_name not in ns:
        raise CompilationError(f"Triton entry point {entry_name!r} not found in audited device unit")
    return ns[entry_name]


@contextmanager
def compiled_candidate(
    rec: CandidateRecord,
    device_unit: str,
    cache_dir: Path,
):
    """Verify hash, compile/load candidate, and yield (build_meta, launch_fn).

    launch_fn(gpu_xs, out_tensor, stream=None) launches the kernel into caller-supplied
    out_tensor (pre-poisoned by caller!) on the given CUDA stream without synchronizing,
    allowing callers to test non-default streams and batch timings cleanly.
    """
    if rec.eligibility_status != "eligible_reviewed":
        raise PreflightSafetyError(f"Refusing to run unreviewed candidate: {rec.eligibility_status}")
    if rec.launch_spec is None:
        raise PreflightSafetyError("Candidate missing reviewed LaunchSpec")

    # Fail-closed SHA-256 verification before any compilation
    actual_sha = sha256_text(device_unit)
    if actual_sha != rec.device_unit_sha256:
        raise PreflightSafetyError(
            f"device_unit SHA-256 mismatch for {rec.candidate_id}: got {actual_sha}, expected {rec.device_unit_sha256}"
        )

    torch.cuda.set_device(0)
    torch.cuda.init()
    torch.empty(1, device="cuda:0")  # ensure primary CUDA context is active

    spec = rec.launch_spec

    # 1. PyTorch CUDA Control
    if rec.language == "pytorch_control":
        build_meta = {"backend": "pytorch_control", "cache_hit": True, "compile_wall_ns": 0}

        def launch_pt(gpu_xs: tuple[torch.Tensor, ...], out: torch.Tensor, stream: torch.cuda.Stream | None = None) -> None:
            ctx = torch.cuda.stream(stream) if stream is not None else _null_ctx()
            with ctx:
                res = pytorch_cuda_control(rec.reference_op, gpu_xs, rec.benchmark_kwargs)
                out.copy_(res)

        yield build_meta, launch_pt
        return

    # 2. CUDA NVRTC Declarative Runner
    if rec.language == "cuda_nvrtc":
        from cuda.bindings import driver as cu

        extra_flags = tuple(spec.extra_params.get("compiler_flags", ()))
        cubin, lowered, build_meta = _nvrtc_compile_cached(device_unit, spec.entry_name, cache_dir, extra_flags)
        module = _checked_cu(cu.cuModuleLoadData, cubin)
        try:
            func = _checked_cu(cu.cuModuleGetFunction, module, lowered)
            if spec.template != "cuda_1d_streams":
                build_meta["abi_params"] = _validate_cuda_abi(cu, func, spec.arg_bindings)
            else:
                build_meta["abi_params"] = _validate_cuda_abi(cu, func, spec.arg_bindings)

            def launch_cuda(gpu_xs: tuple[torch.Tensor, ...], out: torch.Tensor, stream: torch.cuda.Stream | None = None) -> None:
                physical_span_preflight(rec, gpu_xs)
                env = build_dim_env(rec, gpu_xs, out)
                active_stream = stream if stream is not None else torch.cuda.current_stream(0)

                if spec.template == "cuda_1d_streams":
                    # Chunked multi-stream pattern (matching Phase 5 ReLU streams)
                    n = gpu_xs[0].numel()
                    n_streams = max(1, int(spec.num_streams))
                    chunk = (n + n_streams - 1) // n_streams
                    elem_bytes = gpu_xs[0].element_size()
                    torch.cuda.synchronize(0)
                    streams = [torch.cuda.Stream(device=0) for _ in range(n_streams)]
                    bx, by, bz = _parse_block_tuple(spec.block_dim, env)
                    for si, st in enumerate(streams):
                        offset = si * chunk
                        size = min(chunk, n - offset)
                        if size <= 0:
                            break
                        c_env = {**env, "chunk_size": size, "chunk_offset": offset}
                        vals = []
                        for b in spec.arg_bindings:
                            k = b["kind"]
                            if k == "in_ptr":
                                vals.append(ctypes.c_void_p(gpu_xs[b["index"]].data_ptr() + elem_bytes * offset))
                            elif k == "out_ptr":
                                vals.append(ctypes.c_void_p(out.data_ptr() + elem_bytes * offset))
                            elif k == "expr":
                                vals.append(_ctype_scalar(b.get("ctype", "int32"), eval_int_expr(b["expr"], c_env)))
                            elif k == "scalar":
                                vals.append(_ctype_scalar(b.get("ctype", "float32"), b["value"]))
                            else:
                                raise ValueError(f"Unsupported chunk binding: {k}")
                        ptrs = (ctypes.c_void_p * len(vals))(*(ctypes.addressof(v) for v in vals))
                        gx, gy, gz = _parse_grid_tuple(spec.grid_rule, c_env)
                        smem = eval_int_expr(spec.shared_mem_rule, c_env)
                        _checked_cu(
                            cu.cuLaunchKernel, func, gx, gy, gz, bx, by, bz, smem,
                            cu.CUstream(st.cuda_stream), ctypes.addressof(ptrs), 0,
                        )
                    for st in streams:
                        st.synchronize()
                    return

                workspaces = []
                vals = []
                for b in spec.arg_bindings:
                    k = b["kind"]
                    if k == "in_ptr":
                        vals.append(ctypes.c_void_p(gpu_xs[b["index"]].data_ptr()))
                    elif k == "out_ptr":
                        vals.append(ctypes.c_void_p(out.data_ptr()))
                    elif k == "null_ptr":
                        vals.append(ctypes.c_void_p(0))
                    elif k == "workspace_ptr":
                        w_bytes = max(4, eval_int_expr(b["bytes_expr"], env))
                        ws = torch.zeros((w_bytes,), dtype=torch.uint8, device="cuda:0")
                        workspaces.append(ws)
                        vals.append(ctypes.c_void_p(ws.data_ptr()))
                    elif k == "expr":
                        vals.append(_ctype_scalar(b.get("ctype", "int32"), eval_int_expr(b["expr"], env)))
                    elif k == "stride_last":
                        t = gpu_xs[b["index"]]
                        vals.append(_ctype_scalar(b.get("ctype", "int64"), t.stride(-1) if t.ndim > 0 else 1))
                    elif k == "stride":
                        t = gpu_xs[b["index"]]
                        vals.append(_ctype_scalar(b.get("ctype", "int32"), t.stride(b["axis"])))
                    elif k == "scalar":
                        vals.append(_ctype_scalar(b.get("ctype", "float32"), b["value"]))
                    else:
                        raise ValueError(f"Unsupported arg binding kind: {k}")

                ptrs = (ctypes.c_void_p * len(vals))(*(ctypes.addressof(v) for v in vals))
                gx, gy, gz = _parse_grid_tuple(spec.grid_rule, env)
                bx, by, bz = _parse_block_tuple(spec.block_dim, env)
                smem = eval_int_expr(spec.shared_mem_rule, env)
                _checked_cu(
                    cu.cuLaunchKernel, func, gx, gy, gz, bx, by, bz, smem,
                    cu.CUstream(active_stream.cuda_stream), ctypes.addressof(ptrs), 0,
                )

            yield build_meta, launch_cuda
        finally:
            # Best-effort module unload: do not raise sticky CUDA errors (e.g. 700/716 from a
            # later probe) out of __exit__ and overwrite already-collected Tier-0/1 receipts!
            try:
                cu.cuModuleUnload(module)
            except Exception:
                pass
        return

    # 3. Triton JIT AST-Audited Declarative Runner
    if rec.language == "triton_jit":
        t0 = perf_counter_ns()
        kernel_fn = _load_audited_triton_kernel(device_unit, spec.entry_name, cache_dir)
        build_meta = {
            "backend": "triton_jit",
            "entry_name": spec.entry_name,
            "load_wall_ns": perf_counter_ns() - t0,
        }

        def launch_triton(gpu_xs: tuple[torch.Tensor, ...], out: torch.Tensor, stream: torch.cuda.Stream | None = None) -> None:
            physical_span_preflight(rec, gpu_xs)
            env = build_dim_env(rec, gpu_xs, out)
            call_args = []
            kw: dict[str, Any] = {}
            for b in spec.arg_bindings:
                k = b["kind"]
                if k == "in_tensor":
                    val: Any = gpu_xs[b["index"]]
                elif k == "out_tensor":
                    val = out
                elif k == "expr":
                    val = eval_int_expr(b["expr"], env)
                elif k == "stride_last":
                    t = gpu_xs[b["index"]]
                    val = int(t.stride(-1) if t.ndim > 0 else 1)
                elif k == "stride":
                    t = gpu_xs[b["index"]]
                    val = int(t.stride(b["axis"]))
                elif k == "out_stride":
                    val = int(out.stride(b["axis"]))
                elif k == "scalar":
                    val = float(b["value"]) if b.get("ctype") == "float" else int(b["value"])
                else:
                    raise ValueError(f"Unsupported Triton arg binding kind: {k}")
                if b.get("param"):
                    kw[b["param"]] = val
                else:
                    call_args.append(val)

            # If kernel_fn is wrapped by @triton.autotune, Triton itself supplies autotuned meta-params;
            # passing them again in kw triggers ValueError("Conflicting meta-parameters").
            autotuned_keys: set[str] = set()
            is_autotuned = hasattr(kernel_fn, "configs") and bool(getattr(kernel_fn, "configs", None))
            if is_autotuned:
                autotuned_keys.update({"num_warps", "num_stages"})
                for cfg in getattr(kernel_fn, "configs", ()):
                    if hasattr(cfg, "kwargs") and isinstance(cfg.kwargs, dict):
                        autotuned_keys.update(cfg.kwargs.keys())

            # Grid may be a callable taking Triton's META dict (required for @triton.autotune!)
            parts = _split_top_level_commas(spec.grid_rule)
            if is_autotuned or any("META" in p or any(k in p for k in spec.extra_params) for p in parts) or spec.extra_params.get("_autotuned"):
                def grid_fn(meta: dict[str, Any]) -> tuple[int, ...]:
                    m_env = {**env, **{k: int(v) for k, v in meta.items() if isinstance(v, int)}}
                    return tuple(max(1, eval_int_expr(p, m_env)) for p in parts)
                grid: Any = grid_fn
            else:
                grid = tuple(max(1, eval_int_expr(p, env)) for p in parts)

            for k, v in spec.extra_params.items():
                if k.startswith("_") or k in autotuned_keys:
                    continue
                if isinstance(v, str) and v.startswith("expr:"):
                    kw[k] = eval_int_expr(v[5:], env)
                else:
                    kw[k] = v

            ctx = torch.cuda.stream(stream) if stream is not None else _null_ctx()
            with ctx:
                kernel_fn[grid](*call_args, **kw)

        yield build_meta, launch_triton
        return

    raise ValueError(f"Unsupported language: {rec.language}")


@contextmanager
def _null_ctx():
    yield

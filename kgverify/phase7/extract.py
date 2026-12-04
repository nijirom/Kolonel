"""Static, zero-execution extraction of CUDA device units and Triton @triton.jit ASTs.

Security invariant: archived Python or C++ source is strictly parsed as inert text/AST.
No archived file is ever imported, eval'd, exec'd, or compiled via host C++ extensions.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import re
from typing import Any

from .schema import InputContract, sha256_text


_FORBIDDEN_TRITON_NAMES = frozenset({
    "__import__", "eval", "exec", "compile", "open", "input", "breakpoint",
    "getattr", "setattr", "delattr", "globals", "locals", "vars", "dir",
    "os", "sys", "subprocess", "ctypes", "socket", "shutil", "pathlib",
    "urllib", "requests", "http", "pickle", "marshal", "importlib", "builtins",
})
_FORBIDDEN_TRITON_ATTRS = frozenset({
    "__globals__", "__builtins__", "__subclasses__", "__class__", "__bases__",
    "__mro__", "__code__", "__closure__", "__dict__", "__import__", "system",
    "popen", "spawn",
})
_ALLOWED_TRITON_IMPORTS = frozenset({"triton", "triton.language", "math"})

_LIBRARY_FALLBACK_PATTERNS = (
    r"\bat::(matmul|mm|bmm|addmm|softmax|log_softmax|layer_norm|relu|gelu|conv2d|sum|mean)\b",
    r"\btorch::(matmul|mm|bmm|addmm|softmax|log_softmax|layer_norm|relu|gelu|conv2d|sum|mean)\b",
    r"\bcublas[A-Za-z0-9_]*\s*\(",
    r"\bcudnn[A-Za-z0-9_]*\s*\(",
)

_UNSUPPORTED_CUDA_HEADERS = (
    "curand_kernel.h",
    "curand.h",
    "cublas_v2.h",
    "cublasLt.h",
    "cudnn.h",
    "cutlass/",
    "cute/",
    "cooperative_groups",
)

_HOST_ONLY_INCLUDE_PREFIXES = (
    "torch/",
    "ATen/",
    "c10/",
    "pybind11/",
    "vector",
    "iostream",
    "cstdio",
    "stdio.h",
    "string",
    "sstream",
    "stdexcept",
    "memory",
    "tuple",
    "utility",
    "cmath",
    "math.h",
    "algorithm",
    "limits",
    "cfloat",
    "float.h",
    "cstdint",
    "stdint.h",
    "cuda.h",
    "cuda_runtime.h",
    "cuda_runtime_api.h",
)

_NVRTC_SHIM_PREAMBLE = """typedef long long int64_t;
typedef unsigned long long uint64_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef signed char int8_t;
typedef unsigned char uint8_t;
#ifndef FLT_MAX
#define FLT_MAX 3.402823466e+38f
#endif
#ifndef INFINITY
#define INFINITY (__int_as_float(0x7f800000))
#endif
#ifndef NAN
#define NAN (__int_as_float(0x7fc00000))
#endif
"""


@dataclass(frozen=True)
class KernelSignature:
    name: str
    template_params: tuple[str, ...]
    params: tuple[tuple[str, str], ...]  # (type_str, param_name)


@dataclass(frozen=True)
class ExtractionResult:
    language: str  # cuda_nvrtc | triton_jit
    eligible: bool
    exclusion_status: str | None
    exclusion_reason: str | None
    device_unit: str
    device_unit_sha256: str
    kernels: tuple[KernelSignature, ...]
    contract: InputContract
    static_features: dict[str, Any]


def _extract_python_cuda_string(py_source: str) -> tuple[str | None, str | None]:
    """Statically extract CUDA source string literal from a KernelBench Python wrapper."""
    try:
        tree = ast.parse(py_source)
    except SyntaxError:
        return None, "python_syntax_error"

    # Collect top-level string assignments (e.g., cuda_source = r'''...''')
    str_vars: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                str_vars[node.targets[0].id] = node.value.value

    # Look for load_inline(..., cuda_sources=...)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            fn_name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
            if fn_name == "load_inline":
                for kw in node.keywords:
                    if kw.arg == "cuda_sources":
                        val = kw.value
                        if isinstance(val, ast.Constant) and isinstance(val.value, str):
                            return val.value, None
                        if isinstance(val, ast.Name) and val.id in str_vars:
                            return str_vars[val.id], None
                        if isinstance(val, ast.List) and len(val.elts) == 1:
                            elt = val.elts[0]
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                return elt.value, None
                            if isinstance(elt, ast.Name) and elt.id in str_vars:
                                return str_vars[elt.id], None
    # Fallback: largest string containing __global__
    candidates = [s for s in str_vars.values() if "__global__" in s]
    if candidates:
        return max(candidates, key=len), None
    return None, "no_cuda_sources_literal_found"


def _strip_cpp_comments(code: str) -> str:
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    code = re.sub(r"//[^\n]*", "", code)
    return code


def _find_balanced_block(src: str, open_pos: int) -> int:
    """Return index immediately after matching '}' starting at open_pos ('{')."""
    depth = 0
    i = open_pos
    n = len(src)
    in_str: str | None = None
    while i < n:
        ch = src[i]
        if in_str is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == in_str:
                in_str = None
        else:
            if ch in ('"', "'"):
                in_str = ch
            elif ch == "/" and i + 1 < n and src[i + 1] == "/":
                nl = src.find("\n", i)
                i = n if nl == -1 else nl
                continue
            elif ch == "/" and i + 1 < n and src[i + 1] == "*":
                end = src.find("*/", i + 2)
                i = n if end == -1 else end + 2
                continue
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return i + 1
        i += 1
    return -1


def _split_params(param_str: str) -> tuple[tuple[str, str], ...]:
    cleaned = _strip_cpp_comments(param_str).strip()
    if not cleaned or cleaned == "void":
        return ()
    parts: list[str] = []
    cur: list[str] = []
    angle = paren = 0
    for ch in cleaned:
        if ch == "<":
            angle += 1
        elif ch == ">":
            angle = max(0, angle - 1)
        elif ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        if ch == "," and angle == 0 and paren == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())

    parsed: list[tuple[str, str]] = []
    for p in parts:
        # Remove default value (= ...)
        p_no_def = p.split("=", 1)[0].strip()
        # Extract final identifier as param name
        m = re.match(r"^(.*?)([A-Za-z_][A-Za-z0-9_]*)\s*(\[[^\]]*\])?$", p_no_def, flags=re.S)
        if m:
            t_str = re.sub(r"\s+", " ", m.group(1).strip())
            name = m.group(2)
            if m.group(3):
                t_str = f"{t_str}{m.group(3)}"
            parsed.append((t_str, name))
        else:
            parsed.append((re.sub(r"\s+", " ", p_no_def), ""))
    return tuple(parsed)


def _extract_cuda_blocks(src: str) -> tuple[list[str], list[KernelSignature]]:
    """Extract #define / constant / struct / __device__ / __global__ blocks statically."""
    kept_blocks: list[str] = []
    kernels: list[KernelSignature] = []

    # 1. Preserve simple numeric/identifier #define macros, allowed CUDA device includes,
    #    and strictly top-level (brace depth 0) constexpr / __constant__ declarations.
    brace_depth = 0
    in_block_comment = False
    seen_top_decls: set[str] = set()
    for line in src.splitlines():
        stripped = line.strip()
        line_start_depth = brace_depth
        # Update brace depth cleanly (ignoring comments and string literals)
        i = 0
        n_line = len(line)
        in_str: str | None = None
        while i < n_line:
            ch = line[i]
            if in_block_comment:
                if ch == "*" and i + 1 < n_line and line[i + 1] == "/":
                    in_block_comment = False
                    i += 2
                    continue
                i += 1
                continue
            if in_str is not None:
                if ch == "\\" and i + 1 < n_line:
                    i += 2
                    continue
                if ch == in_str:
                    in_str = None
                i += 1
                continue
            if ch == "/" and i + 1 < n_line and line[i + 1] == "/":
                break
            if ch == "/" and i + 1 < n_line and line[i + 1] == "*":
                in_block_comment = True
                i += 2
                continue
            if ch in ('"', "'"):
                in_str = ch
            elif ch == "{":
                brace_depth += 1
            elif ch == "}":
                brace_depth = max(0, brace_depth - 1)
            i += 1

        if stripped.startswith("#include"):
            inc_m = re.match(r'#include\s*[<"]([^>"]+)[>"]', stripped)
            if inc_m:
                hdr = inc_m.group(1)
                if not any(hdr == p or hdr.startswith(p) for p in _HOST_ONLY_INCLUDE_PREFIXES):
                    kept_blocks.append(line)
        elif stripped.startswith("#define"):
            # Skip PyTorch CHECK_* macros that reference TORCH_CHECK / AT_ASSERT
            if "TORCH_CHECK" not in stripped and "CHECK_" not in stripped and "AT_" not in stripped:
                kept_blocks.append(line)
        elif line_start_depth == 0 and re.match(
            r"^(?:static\s+)?(?:__device__\s+)?(?:constexpr|__constant__)\s+[^;]+;\s*(?://.*|/\*.*\*/\s*)?$",
            stripped,
        ):
            if stripped not in seen_top_decls:
                seen_top_decls.add(stripped)
                kept_blocks.append(line)

    # 2. Extract __device__ and __global__ functions (including optional template<...> prefix)
    pattern = re.compile(
        r"(?P<tpl>template\s*<[^>]+>\s*)?"
        r"(?P<qual>(?:(?:__global__|__device__|__forceinline__|__host__|inline|static|extern\s+\"C\"|__launch_bounds__\s*\([^)]*\))\s+)+)"
        r"(?P<ret>[A-Za-z_][A-Za-z0-9_:<>*&\s]*?)\s+"
        r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*"
        r"\((?P<params>[^)]*)\)\s*\{",
        flags=re.S,
    )

    covered_spans: list[tuple[int, int]] = []
    for m in pattern.finditer(src):
        if any(lo <= m.start() < hi for lo, hi in covered_spans):
            continue
        qual = m.group("qual")
        if "__global__" not in qual and "__device__" not in qual:
            continue
        # Exclude __host__ __device__ blocks that call torch/at/std::vector
        open_brace = m.end() - 1
        end_pos = _find_balanced_block(src, open_brace)
        if end_pos == -1:
            continue
        block = src[m.start():end_pos]
        if "torch::" in block or "at::" in block or "c10::" in block:
            continue
        covered_spans.append((m.start(), end_pos))
        kept_blocks.append(block)
        if "__global__" in qual:
            tpl_raw = (m.group("tpl") or "").strip()
            tpl_params: tuple[str, ...] = ()
            if tpl_raw:
                inner = tpl_raw[tpl_raw.find("<") + 1 : tpl_raw.rfind(">")]
                tpl_params = tuple(p.strip() for p in inner.split(",") if p.strip())
            kernels.append(
                KernelSignature(
                    name=m.group("name"),
                    template_params=tpl_params,
                    params=_split_params(m.group("params")),
                )
            )

    return kept_blocks, kernels


def extract_cuda_device_unit(raw_source: str, *, is_python_wrapper: bool = False) -> ExtractionResult:
    """Statically inspect and extract NVRTC-compatible CUDA device code."""
    cuda_src = raw_source
    host_wrapper_text = raw_source
    if is_python_wrapper:
        extracted, err = _extract_python_cuda_string(raw_source)
        if extracted is None:
            return ExtractionResult(
                language="cuda_nvrtc",
                eligible=False,
                exclusion_status="excluded_complex_host_wrapper",
                exclusion_reason=err or "failed_to_extract_cuda_string",
                device_unit="",
                device_unit_sha256=sha256_text(""),
                kernels=(),
                contract=InputContract(),
                static_features={"is_python_wrapper": True},
            )
        cuda_src = extracted

    cleaned_full = _strip_cpp_comments(cuda_src)
    has_global = "__global__" in cleaned_full

    # Check unsupported headers before extraction
    for hdr in _UNSUPPORTED_CUDA_HEADERS:
        if f"<{hdr}" in cuda_src or f'"{hdr}' in cuda_src:
            return ExtractionResult(
                language="cuda_nvrtc",
                eligible=False,
                exclusion_status="excluded_unsupported_header_or_api",
                exclusion_reason=f"uses_header:{hdr}",
                device_unit="",
                device_unit_sha256=sha256_text(""),
                kernels=(),
                contract=InputContract(),
                static_features={"unsupported_header": hdr, "has_global": has_global},
            )

    # Check pure library fallback (no __global__ kernel, calls cublas/cudnn/torch::/at::)
    if not has_global:
        is_fallback = any(re.search(pat, cleaned_full) for pat in _LIBRARY_FALLBACK_PATTERNS) or (
            is_python_wrapper and ("torch." in raw_source or "F." in raw_source)
        )
        return ExtractionResult(
            language="cuda_nvrtc",
            eligible=False,
            exclusion_status="excluded_library_fallback" if is_fallback else "excluded_complex_host_wrapper",
            exclusion_reason="no_custom_cuda_global_kernel",
            device_unit="",
            device_unit_sha256=sha256_text(""),
            kernels=(),
            contract=InputContract(),
            static_features={"has_global": False, "is_library_fallback": is_fallback},
        )

    blocks, kernels = _extract_cuda_blocks(cuda_src)
    if not kernels:
        return ExtractionResult(
            language="cuda_nvrtc",
            eligible=False,
            exclusion_status="excluded_complex_host_wrapper",
            exclusion_reason="could_not_parse_global_kernel_signature",
            device_unit="",
            device_unit_sha256=sha256_text(""),
            kernels=(),
            contract=InputContract(),
            static_features={"has_global": True},
        )

    device_body = "\n\n".join(blocks) + "\n"
    device_unit = _NVRTC_SHIM_PREAMBLE + "\n" + device_body

    # Reject host-only STL tokens inside extracted device body
    for bad_token in ("std::vector", "std::cout", "printf(", "AT_DISPATCH_", "TORCH_CHECK", "c10::"):
        if bad_token in device_body:
            return ExtractionResult(
                language="cuda_nvrtc",
                eligible=False,
                exclusion_status="excluded_unsupported_header_or_api",
                exclusion_reason=f"device_body_contains:{bad_token}",
                device_unit=device_unit,
                device_unit_sha256=sha256_text(device_unit),
                kernels=tuple(kernels),
                contract=InputContract(),
                static_features={"bad_device_token": bad_token},
            )

    # Check if host wrapper delegates significant math to cuBLAS/cuDNN alongside a tiny kernel
    uses_cublas = bool(re.search(r"\bcublas[A-Za-z0-9_]*\s*\(", cleaned_full))
    uses_cudnn = bool(re.search(r"\bcudnn[A-Za-z0-9_]*\s*\(", cleaned_full))
    if uses_cublas or uses_cudnn:
        return ExtractionResult(
            language="cuda_nvrtc",
            eligible=False,
            exclusion_status="excluded_library_fallback",
            exclusion_reason="wrapper_calls_cublas_or_cudnn",
            device_unit=device_unit,
            device_unit_sha256=sha256_text(device_unit),
            kernels=tuple(kernels),
            contract=InputContract(),
            static_features={"uses_cublas": uses_cublas, "uses_cudnn": uses_cudnn},
        )

    # Infer wrapper input contract statically
    enforces_contig = bool(
        re.search(r"\.contiguous\s*\(\s*\)|is_contiguous\s*\(\s*\)|CHECK_CONTIGUOUS", host_wrapper_text)
    )
    passes_stride = any(
        "stride" in pname.lower()
        for k in kernels
        for _, pname in k.params
    )
    contiguity_policy = (
        "strided_supported"
        if passes_stride
        else "contiguous_enforced_by_wrapper"
        if enforces_contig
        else "contiguous_assumed_unchecked"
    )
    uses_float4 = "float4" in device_body
    uses_atomic = "atomicAdd" in device_body or "atomicMax" in device_body
    uses_zeros_init = bool(re.search(r"torch::zeros|zeros_like|cudaMemset\s*\([^,]+,\s*0\b", host_wrapper_text))
    uses_wmma = "wmma" in device_body or "mma.sync" in device_body
    uses_fp16_bf16 = any(tok in device_body for tok in ("__half", "half2", "__nv_bfloat16", "cuda_fp16.h", "cuda_bf16.h"))
    uses_fastmath = any(tok in device_body for tok in ("__expf", "__logf", "__fdividef", "__powf", "rsqrtf"))

    contract = InputContract(
        dtypes=("float32",),
        output_dtype="float32",
        shape_policy="dynamic_general",
        contiguity_policy=contiguity_policy,
        alignment_policy="vec4_aligned" if uses_float4 else "none",
        special_value_policy="finite_only_declared",
        atomic_zero_init_required=bool(uses_atomic and uses_zeros_init),
        allows_tf32=bool(uses_wmma),
    )

    features = {
        "num_global_kernels": len(kernels),
        "kernel_names": [k.name for k in kernels],
        "has_shared": "__shared__" in device_body,
        "has_shfl": "__shfl" in device_body,
        "has_atomic": uses_atomic,
        "has_float4": uses_float4,
        "has_wmma": uses_wmma,
        "has_fp16_bf16": uses_fp16_bf16,
        "has_fastmath": uses_fastmath,
        "has_streams_in_wrapper": "cudaStream" in host_wrapper_text or "Stream" in host_wrapper_text,
        "has_std_calls": bool(re.search(r"\bstd::", device_body)),
    }

    return ExtractionResult(
        language="cuda_nvrtc",
        eligible=True,
        exclusion_status=None,
        exclusion_reason=None,
        device_unit=device_unit,
        device_unit_sha256=sha256_text(device_unit),
        kernels=tuple(kernels),
        contract=contract,
        static_features=features,
    )


def _is_triton_decorator(dec: ast.expr) -> bool:
    target = dec.func if isinstance(dec, ast.Call) else dec
    if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
        return target.value.id == "triton" and target.attr in ("jit", "autotune", "heuristics")
    if isinstance(target, ast.Name):
        return target.id in ("jit", "autotune")
    return False


def _is_safe_literal_expr(node: ast.expr) -> bool:
    """Allow pure literals, arithmetic on literals, lists/dicts, and triton.Config(...)."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return all(_is_safe_literal_expr(e) for e in node.elts)
    if isinstance(node, ast.Dict):
        return all(
            (k is None or _is_safe_literal_expr(k)) and _is_safe_literal_expr(v)
            for k, v in zip(node.keys, node.values)
        )
    if isinstance(node, ast.UnaryOp):
        return _is_safe_literal_expr(node.operand)
    if isinstance(node, ast.BinOp):
        return _is_safe_literal_expr(node.left) and _is_safe_literal_expr(node.right)
    if isinstance(node, ast.Call):
        fn = node.func
        if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id == "triton" and fn.attr == "Config":
            return all(_is_safe_literal_expr(a) for a in node.args) and all(
                _is_safe_literal_expr(kw.value) for kw in node.keywords
            )
    return False


def _audit_triton_ast_node(node: ast.AST) -> str | None:
    """Reject forbidden names, attributes, imports, or host I/O inside a @triton.jit AST."""
    for sub in ast.walk(node):
        if isinstance(sub, (ast.Import, ast.ImportFrom)):
            if isinstance(sub, ast.Import):
                for alias in sub.names:
                    if alias.name not in _ALLOWED_TRITON_IMPORTS:
                        return f"forbidden_import:{alias.name}"
            else:
                if (sub.module or "") not in _ALLOWED_TRITON_IMPORTS:
                    return f"forbidden_import_from:{sub.module}"
        elif isinstance(sub, ast.Name):
            if sub.id in _FORBIDDEN_TRITON_NAMES:
                return f"forbidden_name:{sub.id}"
        elif isinstance(sub, ast.Attribute):
            if sub.attr in _FORBIDDEN_TRITON_ATTRS:
                return f"forbidden_attr:{sub.attr}"
    return None


def extract_triton_device_unit(raw_source: str) -> ExtractionResult:
    """Statically extract and safety-audit pure @triton.jit kernel definitions via Python AST."""
    try:
        tree = ast.parse(raw_source)
    except SyntaxError as exc:
        return ExtractionResult(
            language="triton_jit",
            eligible=False,
            exclusion_status="excluded_complex_host_wrapper",
            exclusion_reason=f"python_syntax_error:{exc.msg}",
            device_unit="",
            device_unit_sha256=sha256_text(""),
            kernels=(),
            contract=InputContract(),
            static_features={},
        )

    lines = raw_source.splitlines(keepends=True)
    kept_segments: list[str] = ["import triton\nimport triton.language as tl\n"]
    kernels: list[KernelSignature] = []
    has_autotune = False
    hardcoded_dims: list[str] = []

    for node in tree.body:
        # Preserve safe top-level scalar/config constants (e.g. BLOCK_SIZE = 128)
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            var_name = node.targets[0].id
            if _is_safe_literal_expr(node.value):
                seg = ast.get_source_segment(raw_source, node)
                if seg:
                    kept_segments.append(seg + "\n")
                if var_name in ("M", "N", "K", "B", "BATCH", "DIM", "SEQ_LEN"):
                    hardcoded_dims.append(var_name)
        elif isinstance(node, ast.FunctionDef):
            if any(_is_triton_decorator(d) for d in node.decorator_list):
                violation = _audit_triton_ast_node(node)
                if violation is not None:
                    return ExtractionResult(
                        language="triton_jit",
                        eligible=False,
                        exclusion_status="excluded_unsupported_header_or_api",
                        exclusion_reason=f"triton_ast_violation:{violation}",
                        device_unit="",
                        device_unit_sha256=sha256_text(""),
                        kernels=(),
                        contract=InputContract(),
                        static_features={"ast_violation": violation},
                    )
                if any(
                    isinstance(d, ast.Call)
                    and isinstance(d.func, ast.Attribute)
                    and d.func.attr == "autotune"
                    for d in node.decorator_list
                ):
                    has_autotune = True
                    # Also audit autotune decorator arguments for pure literals / triton.Config
                    for d in node.decorator_list:
                        if isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr == "autotune":
                            for kw in d.keywords:
                                if kw.arg == "configs" and not _is_safe_literal_expr(kw.value):
                                    # Allow reference to a previously extracted safe literal list name
                                    if not isinstance(kw.value, ast.Name):
                                        return ExtractionResult(
                                            language="triton_jit",
                                            eligible=False,
                                            exclusion_status="excluded_complex_host_wrapper",
                                            exclusion_reason="dynamic_autotune_configs_not_literal",
                                            device_unit="",
                                            device_unit_sha256=sha256_text(""),
                                            kernels=(),
                                            contract=InputContract(),
                                            static_features={"has_autotune": True},
                                        )
                start_line = min(
                    [node.lineno] + [d.lineno for d in node.decorator_list]
                )
                end_line = node.end_lineno or node.lineno
                kept_segments.append("".join(lines[start_line - 1 : end_line]).rstrip() + "\n")
                params = []
                for arg in node.args.args:
                    ann = ast.unparse(arg.annotation) if arg.annotation is not None else "any"
                    params.append((ann, arg.arg))
                kernels.append(KernelSignature(name=node.name, template_params=(), params=tuple(params)))

    if not kernels:
        return ExtractionResult(
            language="triton_jit",
            eligible=False,
            exclusion_status="excluded_library_fallback",
            exclusion_reason="no_triton_jit_kernel_found",
            device_unit="",
            device_unit_sha256=sha256_text(""),
            kernels=(),
            contract=InputContract(),
            static_features={"num_triton_kernels": 0},
        )

    device_unit = "\n".join(kept_segments)
    # Re-parse extracted unit to ensure syntactic soundness and full audit
    try:
        parsed_unit = ast.parse(device_unit)
    except SyntaxError as exc:
        return ExtractionResult(
            language="triton_jit",
            eligible=False,
            exclusion_status="excluded_complex_host_wrapper",
            exclusion_reason=f"extracted_triton_syntax_error:{exc.msg}",
            device_unit="",
            device_unit_sha256=sha256_text(""),
            kernels=(),
            contract=InputContract(),
            static_features={},
        )
    if (v := _audit_triton_ast_node(parsed_unit)) is not None:
        return ExtractionResult(
            language="triton_jit",
            eligible=False,
            exclusion_status="excluded_unsupported_header_or_api",
            exclusion_reason=f"extracted_triton_violation:{v}",
            device_unit="",
            device_unit_sha256=sha256_text(""),
            kernels=(),
            contract=InputContract(),
            static_features={},
        )

    passes_stride = any("stride" in pname.lower() for k in kernels for _, pname in k.params)
    enforces_contig = ".contiguous()" in raw_source or "is_contiguous()" in raw_source
    contiguity_policy = (
        "strided_supported"
        if passes_stride
        else "contiguous_enforced_by_wrapper"
        if enforces_contig
        else "contiguous_assumed_unchecked"
    )
    uses_atomic = "tl.atomic_add" in device_unit or "tl.atomic_max" in device_unit
    uses_zeros = "torch.zeros" in raw_source
    allows_tf32 = "allow_tf32=True" in device_unit or ("tl.dot(" in device_unit and "allow_tf32=False" not in device_unit and 'input_precision="ieee"' not in device_unit and "input_precision='ieee'" not in device_unit)

    contract = InputContract(
        dtypes=("float32",),
        output_dtype="float32",
        shape_policy="dynamic_general",
        contiguity_policy=contiguity_policy,
        alignment_policy="none",
        special_value_policy="finite_only_declared",
        atomic_zero_init_required=bool(uses_atomic and uses_zeros),
        allows_tf32=bool(allows_tf32),
    )

    features = {
        "num_triton_kernels": len(kernels),
        "kernel_names": [k.name for k in kernels],
        "has_autotune": has_autotune,
        "has_atomic": uses_atomic,
        "has_tl_dot": "tl.dot(" in device_unit,
        "hardcoded_module_dims": hardcoded_dims,
        "passes_stride": passes_stride,
    }
    return ExtractionResult(
        language="triton_jit",
        eligible=True,
        exclusion_status=None,
        exclusion_reason=None,
        device_unit=device_unit,
        device_unit_sha256=sha256_text(device_unit),
        kernels=tuple(kernels),
        contract=contract,
        static_features=features,
    )


def detect_language_and_extract(raw_source: str, *, source_format: str = "auto") -> ExtractionResult:
    """Auto-detect CUDA C++ vs Python-wrapped CUDA vs Triton and extract statically."""
    if source_format == "cuda_cpp":
        return extract_cuda_device_unit(raw_source, is_python_wrapper=False)
    if source_format == "triton":
        return extract_triton_device_unit(raw_source)
    has_triton = "@triton.jit" in raw_source or "import triton" in raw_source
    has_load_inline = "load_inline" in raw_source
    if has_triton and not has_load_inline:
        return extract_triton_device_unit(raw_source)
    if has_load_inline or ("import torch" in raw_source and "class ModelNew" in raw_source):
        return extract_cuda_device_unit(raw_source, is_python_wrapper=True)
    return extract_cuda_device_unit(raw_source, is_python_wrapper=False)

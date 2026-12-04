"""Strict, zero-execution static LaunchSpec & InputContract auditor for Phase 7 scaling.

Security & Fidelity Invariants:
1. Pure static text/AST parsing — NEVER imports, evals, execs, or compiles host wrapper code.
2. Fail-closed: rejects multi-kernel launches, host loops around launches, host pre-transposes
   (.transpose/.t/.permute), library fallbacks, cudaMemcpyToSymbol, temporary scratch buffers,
   or any argument/grid/block expression that cannot be unambiguously translated into Kolonel's
   closed declarative LaunchSpec grammar.
3. Exact parameter-count, pointer-vs-scalar, and C-type verification against the extracted
   __global__ or @triton.jit formal signature, plus dry-run evaluation via eval_int_expr() on
   both benchmark and odd/prime shapes before admitting any candidate.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import math
import re
from typing import Any

from .extract import KernelSignature, _extract_python_cuda_string, _find_balanced_block, _strip_cpp_comments, detect_language_and_extract
from .launcher import build_dim_env, eval_int_expr
from .schema import (
    COMMON_WORKLOAD_VRAM_LIMIT_BYTES,
    CandidateRecord,
    InputContract,
    LaunchSpec,
    sha256_text,
)


@dataclass(frozen=True)
class AuditOutcome:
    admitted: bool
    exclusion_status: str | None
    exclusion_reason: str | None
    launch_spec: LaunchSpec | None = None
    contract_overrides: dict[str, Any] | None = None
    benchmark_shapes: list[list[int]] | None = None
    benchmark_kwargs: dict[str, Any] | None = None
    audit_notes: str = ""


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    p = b = br = ang = 0
    in_str: str | None = None
    i = 0
    while i < len(text):
        ch = text[i]
        if in_str:
            cur.append(ch)
            if ch == "\\" and i + 1 < len(text):
                i += 1
                cur.append(text[i])
            elif ch == in_str:
                in_str = None
        else:
            if ch in ('"', "'"):
                in_str = ch
                cur.append(ch)
            elif ch == "(":
                p += 1
                cur.append(ch)
            elif ch == ")":
                p = max(0, p - 1)
                cur.append(ch)
            elif ch == "[":
                b += 1
                cur.append(ch)
            elif ch == "]":
                b = max(0, b - 1)
                cur.append(ch)
            elif ch == "{":
                br += 1
                cur.append(ch)
            elif ch == "}":
                br = max(0, br - 1)
                cur.append(ch)
            elif ch == sep and p == 0 and b == 0 and br == 0:
                parts.append("".join(cur).strip())
                cur = []
            else:
                cur.append(ch)
        i += 1
    if cur:
        parts.append("".join(cur).strip())
    return [x for x in parts if x]


def _c_scalar_type(type_str: str) -> str:
    t = re.sub(r"\b(const|volatile|__restrict__|restrict)\b", "", type_str).strip()
    t = re.sub(r"\s+", " ", t)
    if "*" in t:
        return "ptr"
    if t in ("double",):
        return "double"
    if t in ("float", "scalar_t", "T"):
        return "float"
    if any(k in t for k in ("uint64", "size_t", "unsigned long long", "unsigned long")):
        return "uint64"
    if any(k in t for k in ("int64", "long long", "long", "ssize_t")):
        return "int64"
    if any(k in t for k in ("uint32", "unsigned int", "unsigned")):
        return "uint32"
    if any(k in t for k in ("int32", "int", "short", "int16")):
        return "int32"
    if t == "bool":
        return "int32"
    return "unknown"


def _strip_cpp_casts(expr: str) -> str:
    expr = expr.strip()
    expr = re.sub(r"static_cast\s*<[^>]+>\s*\(([^()]+)\)", r"(\1)", expr)
    expr = re.sub(r"\(\s*(?:unsigned\s+)?(?:long\s+long|int64_t|uint64_t|int32_t|uint32_t|size_t|int|float|double)\s*\)\s*", "", expr)
    return expr.strip()


def _normalize_c_int_expr(expr: str, sym_map: dict[str, str], consts: dict[str, int]) -> str | None:
    """Translate a C++ integer expression into Kolonel's safe eval_int_expr syntax."""
    s = expr.strip()
    # Replace sizeof(...) BEFORE stripping C-style casts like (float) so sizeof(float) isn't mangled!
    s = re.sub(r"\bsizeof\s*\(\s*(?:float|scalar_t|T|int|int32_t)\s*\)", "4", s)
    s = re.sub(r"\bsizeof\s*\(\s*(?:double|int64_t)\s*\)", "8", s)
    s = re.sub(r"\bsizeof\s*\(\s*(?:half|__half|__nv_bfloat16)\s*\)", "2", s)
    s = _strip_cpp_casts(s)
    # Remove C integer literal suffixes like 256u, 1ULL, 1024LL
    s = re.sub(r"\b(\d+)(?:ULL|LLU|UL|LU|LL|U|L)\b", r"\1", s, flags=re.I)
    # Replace std::min / std::max / min / max
    s = re.sub(r"\bstd::(min|max)\b", r"\1", s)
    # Replace C++ integer division '/' with Python floor division '//'
    s = re.sub(r"(?<!/)/(?!/)", "//", s)
    # Substitute known constants and symbol mappings (longest identifier first, word-bounded)
    combined: dict[str, str] = {k: str(v) for k, v in consts.items()}
    combined.update(sym_map)
    for _ in range(5):
        changed = False
        for k in sorted(combined.keys(), key=len, reverse=True):
            repl = combined[k]
            # Handle dotted attributes like threads.x or block.y
            pat = re.escape(k) if "." in k else (r"\b" + re.escape(k) + r"\b")
            new_s = re.sub(pat, f"({repl})", s)
            if new_s != s:
                s = new_s
                changed = True
        if not changed:
            break
    # Verify AST contains only allowed safe ops/names
    try:
        node = ast.parse(s, mode="eval").body
    except SyntaxError:
        return None

    allowed_names = {
        "numel", "out_numel", "ndim", "cols", "rows", "out_cols", "out_rows",
        "d0", "d1", "d2", "d3", "numel_0", "numel_1", "numel_2", "numel_3",
        "x0_d0", "x0_d1", "x0_d2", "x0_d3", "x1_d0", "x1_d1", "x1_d2", "x1_d3",
        "x2_d0", "x2_d1", "x0_s0", "x0_s1", "x0_s2", "x0_s3", "x1_s0", "x1_s1", "x1_s2",
        "out_s0", "out_s1", "out_s2", "out_s3",
        "dim_size", "outer", "inner", "batch", "B", "M", "N", "K",
        "min", "max", "cdiv", "next_pow2",
    }
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and n.id not in allowed_names:
            return None
        if isinstance(n, ast.Attribute):
            return None
        if isinstance(n, ast.Call):
            if not (isinstance(n.func, ast.Name) and n.func.id in ("min", "max", "cdiv", "next_pow2")):
                return None
    # Simplify pure constant expressions
    try:
        val = eval_int_expr(s, {})
        return str(val)
    except Exception:
        return s


def _extract_cpp_host_body(cuda_src: str) -> tuple[str | None, str | None, re.Match[str] | None]:
    """Return (host_func_params_str, host_func_body_str, chosen_launch_match) or (None, reason, None)."""
    clean = _strip_cpp_comments(cuda_src)
    launch_pat = re.compile(
        r"(?P<kname>[A-Za-z_][A-Za-z0-9_]*)\s*(?P<tpl><[^<>]*>)?\s*<<<(?P<cfg>.*?)>>>\s*\(",
        flags=re.S,
    )
    launches = list(launch_pat.finditer(clean))
    if len(launches) == 0:
        return None, "no_cuda_launch_found", None

    # Find enclosing host function returning torch::Tensor / at::Tensor / void
    fn_pat = re.compile(
        r"(?:torch::Tensor|at::Tensor|std::vector<torch::Tensor>|void)\s+"
        r"([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*\{",
        flags=re.S,
    )
    enclosing_fns: list[tuple[str, str, int, int, list[re.Match[str]]]] = []
    for m in fn_pat.finditer(clean):
        open_b = m.end() - 1
        end_b = _find_balanced_block(clean, open_b)
        if end_b != -1:
            body_start = open_b + 1
            body_end = end_b - 1
            inner_l = [lm for lm in launches if body_start <= lm.start() < body_end]
            if inner_l:
                enclosing_fns.append((m.group(2), clean[body_start:body_end], body_start, body_end, inner_l))

    if len(enclosing_fns) != 1:
        return None, f"enclosing_host_functions:{len(enclosing_fns)}", None

    params_str, body, body_start, _, inner_l = enclosing_fns[0]
    body_launches = list(launch_pat.finditer(body))
    if len(body_launches) == 1:
        return params_str, body, body_launches[0]

    # Multiple launches inside 1 host function: ONLY admit if this is a clean mutually-exclusive
    # dtype dispatch (e.g. if (dtype == kFloat) kernel_fp32<<<...>>> else if (kHalf) ...)
    # where exactly one branch targets FP32/float! Reject sequential multi-kernel pipelines.
    fp32_candidates: list[re.Match[str]] = []
    for lm in body_launches:
        ctx_before = body[max(0, lm.start() - 220) : lm.start()]
        kname = lm.group("kname").lower()
        tpl = (lm.group("tpl") or "").lower()
        is_dtype_branch = bool(
            re.search(r"\b(?:if|else\s+if)\s*\([^)]*(?:kFloat32|kFloat|ScalarType::Float|float32)\b", ctx_before)
            or "fp32" in kname
            or "f32" in kname
            or tpl == "<float>"
        )
        # Ensure the other launches are actually inside else-if / switch dtype branches
        if is_dtype_branch:
            fp32_candidates.append(lm)
    has_dtype_switch = bool(re.search(r"\b(kHalf|kBFloat16|ScalarType::Half|ScalarType::BFloat16)\b", body))
    if has_dtype_switch and len(fp32_candidates) == 1:
        return params_str, body, fp32_candidates[0]

    return None, f"multi_kernel_host_orchestration:{len(body_launches)}_launches", None


def _extract_balanced_call_args(text: str, open_paren_idx: int) -> tuple[str, int] | tuple[None, int]:
    depth = 0
    in_str: str | None = None
    i = open_paren_idx
    while i < len(text):
        ch = text[i]
        if in_str:
            if ch == "\\" and i + 1 < len(text):
                i += 2
                continue
            if ch == in_str:
                in_str = None
        else:
            if ch in ('"', "'"):
                in_str = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return text[open_paren_idx + 1 : i], i + 1
        i += 1
    return None, -1


def _tensor_dim_expr(tensor_idx: int, axis_expr: str, rec: CandidateRecord) -> str | None:
    axis_expr = axis_expr.strip()
    ndim = len(rec.benchmark_shapes[tensor_idx]) if tensor_idx < len(rec.benchmark_shapes) else 0
    if ndim == 0:
        return None
    if axis_expr in ("dim", "axis"):
        d = int(rec.benchmark_kwargs.get("dim", -1)) % ndim
        return f"x{tensor_idx}_d{d}" if tensor_idx > 0 else f"d{d}"
    try:
        ax = int(axis_expr)
    except ValueError:
        return None
    ax_norm = ax % ndim
    return f"d{ax_norm}" if tensor_idx == 0 else f"x{tensor_idx}_d{ax_norm}"


def _audit_cuda_candidate(rec: CandidateRecord, raw_source: str) -> AuditOutcome:
    is_py = rec.source_id != "sakana" and ("load_inline" in raw_source or "def forward" in raw_source)
    if is_py:
        cuda_src, err = _extract_python_cuda_string(raw_source)
        if cuda_src is None:
            return AuditOutcome(False, "excluded_complex_host_wrapper", err or "no_cuda_sources")
    else:
        cuda_src = raw_source

    clean_all = _strip_cpp_comments(cuda_src)
    ext = detect_language_and_extract(raw_source, source_format="cuda_cpp" if rec.source_id == "sakana" else "auto")
    if not ext.eligible or not ext.kernels:
        return AuditOutcome(False, ext.exclusion_status or "excluded_complex_host_wrapper", ext.exclusion_reason or "no_kernels")

    # Hard fail-closed host checks
    if re.search(r"\bcudaMemcpyToSymbol\b|\bcudaMalloc\b|\bcudaMemset\b|\bcudaStreamCreate\b|\bcudaGraph", clean_all):
        return AuditOutcome(False, "excluded_complex_host_wrapper", "host_cuda_runtime_api_outside_template")
    if re.search(r"\b(cublas|cudnn|cutlass|at::matmul|torch::matmul|torch::mm|torch::bmm|torch::linear|torch::softmax|torch::layer_norm|torch::relu|torch::gelu)\b", clean_all):
        return AuditOutcome(False, "excluded_library_fallback", "host_delegates_to_torch_or_vendor_library")

    # In Python wrappers, inspect ONLY the ModelNew (or Model) forward() method via AST (zero exec)
    py_forward_src = ""
    if is_py:
        try:
            py_tree = ast.parse(raw_source)
            target_cls = None
            for node in py_tree.body:
                if isinstance(node, ast.ClassDef) and node.name == "ModelNew":
                    target_cls = node
            if target_cls is None:
                for node in py_tree.body:
                    if isinstance(node, ast.ClassDef) and node.name == "Model":
                        target_cls = node
            if target_cls is not None:
                for item in target_cls.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "forward":
                        py_forward_src = ast.unparse(item)
                        break
        except SyntaxError:
            py_forward_src = ""
        if py_forward_src and re.search(
            r"\b(F\.linear|F\.softmax|F\.gelu|F\.layer_norm|torch\.matmul|torch\.mm|torch\.bmm|self\.(?:linear|matmul|fc)\s*\()",
            py_forward_src,
        ):
            return AuditOutcome(False, "excluded_library_fallback", "python_model_delegates_to_pytorch_op")

    host_params_str, host_body, launch_m = _extract_cpp_host_body(cuda_src)
    if host_params_str is None or launch_m is None:
        return AuditOutcome(False, "excluded_complex_host_wrapper", str(host_body))
    assert host_body is not None

    # Reject host pre-transforms (transpose / permute / t() / flip / pad) before launch
    if re.search(r"\.(transpose|permute|t|flip|pad)\s*\(", host_body):
        return AuditOutcome(False, "excluded_complex_host_wrapper", "host_pre_transforms_input_tensor")

    prefix_before_launch = host_body[: launch_m.start()]
    if re.search(r"\b(for|while)\s*\([^)]*\)\s*\{[^}]*$", prefix_before_launch, flags=re.S):
        return AuditOutcome(False, "excluded_complex_host_wrapper", "kernel_launch_inside_host_loop")

    # Reject >1 temporary tensor allocation in host wrapper
    allocs = re.findall(r"\b(?:torch|at)::(?:empty|empty_like|zeros|zeros_like|full|ones)\s*\(", host_body)
    if len(allocs) > 1:
        return AuditOutcome(False, "excluded_complex_host_wrapper", f"multiple_host_tensor_allocations:{len(allocs)}")

    # Parse constants from whole CUDA file (#define, constexpr, const int)
    consts: dict[str, int] = {}
    for m in re.finditer(r"^\s*#define\s+([A-Za-z_][A-Za-z0-9_]*)\s+\(?(\d+)\)?\s*$", clean_all, flags=re.M):
        consts[m.group(1)] = int(m.group(2))
    for m in re.finditer(r"\b(?:static\s+)?(?:constexpr|const)\s+(?:unsigned\s+)?(?:int|int32_t|int64_t|size_t)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(\d+)\s*;", clean_all):
        consts[m.group(1)] = int(m.group(2))

    # Parse host function parameters -> map tensor variable names to input indices (0, 1, 2, ...)
    host_params = [p.strip() for p in _split_top_level(host_params_str) if p.strip()]
    ordered_tensor_params: list[str] = []
    scalar_host_params: dict[str, str] = {}
    for hp in host_params:
        hp_no_def = hp.split("=", 1)[0].strip()
        m_p = re.match(r"^(.*?)([A-Za-z_][A-Za-z0-9_]*)$", hp_no_def, flags=re.S)
        if not m_p:
            continue
        ptype, pname = m_p.group(1).strip(), m_p.group(2).strip()
        if "Tensor" in ptype:
            ordered_tensor_params.append(pname)
        elif any(k in ptype for k in ("float", "double", "int", "int64", "bool")):
            scalar_host_params[pname] = ptype

    tensor_vars: dict[str, int] = {}
    ptr_vars: dict[str, int | str] = {}
    out_vars: set[str] = set()
    zero_init_alloc = False
    caller_contig_body = host_body
    if len(ordered_tensor_params) == len(rec.benchmark_shapes):
        for i, pname in enumerate(ordered_tensor_params):
            tensor_vars[pname] = i
    elif len(ordered_tensor_params) == len(rec.benchmark_shapes) + 1 and len(allocs) == 0:
        # Output tensor passed in as the final argument (e.g. void matmul(A, B, C))
        for i, pname in enumerate(ordered_tensor_params[:-1]):
            tensor_vars[pname] = i
        out_vars.add(ordered_tensor_params[-1])
    elif len(ordered_tensor_params) == 0:
        # Check clean 1-hop C helper pattern: void foo_cuda(const float* x, float* y, int d0, int d1)
        # called from torch::Tensor forward(torch::Tensor x)
        raw_ptrs: list[tuple[bool, str]] = []
        raw_ints: list[str] = []
        for hp in host_params:
            hp_no_def = hp.split("=", 1)[0].strip()
            m_p = re.match(r"^(.*?)([A-Za-z_][A-Za-z0-9_]*)$", hp_no_def, flags=re.S)
            if not m_p:
                continue
            pt, pn = m_p.group(1).strip(), m_p.group(2).strip()
            if "*" in pt:
                raw_ptrs.append(("const" in pt, pn))
            elif any(k in pt for k in ("int", "size_t", "long")):
                raw_ints.append(pn)
        if len(raw_ptrs) == len(rec.benchmark_shapes) + 1:
            # Find enclosing caller torch::Tensor forward(...) to verify args & contiguity!
            m_fn_name = re.search(
                r"(?:void)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(" + re.escape(host_params_str) + r"\)",
                clean_all,
                flags=re.S,
            )
            if m_fn_name:
                h_name = m_fn_name.group(1)
                # Find torch::Tensor caller calling h_name(...)
                caller_m = re.search(
                    r"(?:torch::Tensor|at::Tensor)\s+[A-Za-z_][A-Za-z0-9_]*\s*\(([^)]*)\)\s*\{",
                    clean_all,
                    flags=re.S,
                )
                found_caller = None
                for cm in re.finditer(
                    r"(?:torch::Tensor|at::Tensor)\s+[A-Za-z_][A-Za-z0-9_]*\s*\(([^)]*)\)\s*\{",
                    clean_all,
                    flags=re.S,
                ):
                    cb_end = _find_balanced_block(clean_all, cm.end() - 1)
                    if cb_end != -1:
                        cb = clean_all[cm.end() : cb_end - 1]
                        if re.search(rf"\b{re.escape(h_name)}\s*\(", cb):
                            found_caller = (cm.group(1), cb)
                            break
                if found_caller is not None:
                    c_params_str, c_body = found_caller
                    if re.search(r"\.(transpose|permute|t|flip|pad)\s*\(", c_body):
                        return AuditOutcome(False, "excluded_complex_host_wrapper", "caller_pre_transforms_tensor")
                    caller_contig_body = c_body + "\n" + host_body
                    # Bind caller tensor args
                    c_t_idx = 0
                    for cp in _split_top_level(c_params_str):
                        cp_nd = cp.split("=", 1)[0].strip()
                        mp_c = re.match(r"^(.*?)([A-Za-z_][A-Za-z0-9_]*)$", cp_nd, flags=re.S)
                        if mp_c and "Tensor" in mp_c.group(1):
                            tensor_vars[mp_c.group(2).strip()] = c_t_idx
                            c_t_idx += 1
                    if c_t_idx == len(rec.benchmark_shapes):
                        # Map input ptrs & output ptr (last non-const or last ptr)
                        for idx_p, (is_c, pn) in enumerate(raw_ptrs):
                            if idx_p < len(rec.benchmark_shapes):
                                ptr_vars[pn] = idx_p
                            else:
                                ptr_vars[pn] = "out"
                        # Prepend caller statements before helper call into host_body so dim locals resolve!
                        hc_m = re.search(rf"\b{re.escape(h_name)}\s*\(", c_body)
                        if hc_m:
                            hc_args_str, _ = _extract_balanced_call_args(c_body, hc_m.end() - 1)
                            if hc_args_str:
                                hc_args = _split_top_level(hc_args_str)
                                if len(hc_args) == len(host_params):
                                    # Inject assignments from caller args to helper formal int params
                                    param_binds = []
                                    for hp, ca in zip(host_params, hc_args):
                                        mp_h = re.match(r"^(.*?)([A-Za-z_][A-Za-z0-9_]*)$", hp.split("=", 1)[0].strip(), flags=re.S)
                                        if mp_h and "*" not in mp_h.group(1) and "Tensor" not in mp_h.group(1):
                                            param_binds.append(f"int {mp_h.group(2).strip()} = {ca};")
                                    host_body = c_body[: hc_m.start()] + "\n" + "\n".join(param_binds) + "\n" + host_body
                                    launch_m = re.search(
                                        r"(?P<kname>[A-Za-z_][A-Za-z0-9_]*)\s*(?P<tpl><[^<>]*>)?\s*<<<(?P<cfg>.*?)>>>\s*\(",
                                        host_body,
                                        flags=re.S,
                                    )
                                    assert launch_m is not None
        if not ptr_vars:
            return AuditOutcome(
                False,
                "excluded_complex_host_wrapper",
                f"host_tensor_arity_mismatch:wrapper=0,expected={len(rec.benchmark_shapes)}",
            )
    else:
        return AuditOutcome(
            False,
            "excluded_complex_host_wrapper",
            f"host_tensor_arity_mismatch:wrapper={len(ordered_tensor_params)},expected={len(rec.benchmark_shapes)}",
        )

    # Detect output tensor variable name & allocation kind (zeros vs empty)
    for m in re.finditer(
        r"\b(?:auto|torch::Tensor|at::Tensor)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:torch|at)::(empty|empty_like|zeros|zeros_like)\s*\(",
        host_body,
    ):
        out_vars.add(m.group(1))
        if m.group(2).startswith("zeros"):
            zero_init_alloc = True

    # Track raw pointer locals too: const float* d_A = A.data_ptr<float>();
    for m_pl in re.finditer(
        r"\b(?:const\s+)?(?:float|double|scalar_t|T|void)\s*\*\s*(?:__restrict__\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\.(?:data_ptr|data)\s*(?:<[^>]*>)?\s*\(\s*\)",
        host_body,
    ):
        pname, tsrc = m_pl.group(1), m_pl.group(2)
        if tsrc in out_vars:
            ptr_vars[pname] = "out"
        elif tsrc in tensor_vars:
            ptr_vars[pname] = tensor_vars[tsrc]

    # Track trivial aliases & contiguity checks (including CHECK_INPUT when it invokes CHECK_CONTIGUOUS)
    check_input_enforces_contig = bool(
        re.search(r"#define\s+CHECK_INPUT\b[^\n]*CHECK_CONTIGUOUS", clean_all)
        or re.search(r"#define\s+CHECK_INPUT\b[^\n]*is_contiguous", clean_all)
    )
    contiguous_checked: set[int] = set()
    for tname, tid in list(tensor_vars.items()):
        if re.search(rf"\b{re.escape(tname)}\s*=\s*{re.escape(tname)}\.contiguous\s*\(", caller_contig_body):
            contiguous_checked.add(tid)
        if re.search(rf"TORCH_CHECK\s*\([^;]*\b{re.escape(tname)}\.is_contiguous\s*\(", caller_contig_body):
            contiguous_checked.add(tid)
        if re.search(rf"CHECK_CONTIGUOUS\s*\(\s*{re.escape(tname)}\s*\)", caller_contig_body):
            contiguous_checked.add(tid)
        if check_input_enforces_contig and re.search(rf"CHECK_INPUT\s*\(\s*{re.escape(tname)}\s*\)", caller_contig_body):
            contiguous_checked.add(tid)
        for m_al in re.finditer(
            rf"\b(?:auto|torch::Tensor|at::Tensor|const\s+auto&?)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*{re.escape(tname)}\.(?:contiguous|cuda)\s*\(",
            caller_contig_body,
        ):
            tensor_vars[m_al.group(1)] = tid
            if ".contiguous" in m_al.group(0):
                contiguous_checked.add(tid)
    # Also check Python forward() .contiguous() calls cleanly
    if py_forward_src and ".contiguous()" in py_forward_src:
        if re.search(r"\b(?:x|input|A|a)\.contiguous\s*\(", py_forward_src):
            contiguous_checked.add(0)
        if re.search(r"\b(?:B|b|w|weight|self\.weight|self\.linear\.weight|self\.matmul\.weight)\.contiguous\s*\(", py_forward_src):
            contiguous_checked.add(1)
        if re.search(r"\b(?:b|bias|self\.bias|self\.linear\.bias|self\.matmul\.bias)\.contiguous\s*\(", py_forward_src):
            contiguous_checked.add(2)
        if rec.operator_family == "fused" and 0 in contiguous_checked and re.search(r"self\.(linear|matmul|fc)\.(weight|bias)", py_forward_src):
            contiguous_checked.update(range(len(rec.benchmark_shapes)))

    # Detect variables mutated via compound assignments (e.g., outer_size *= x.size(i) inside loops)
    # so we NEVER silently freeze a loop-accumulated variable at its initial literal (like 1)!
    prefix_code = host_body[: launch_m.start()]
    mutated_vars: set[str] = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:\*=|\+=|-=|/=|<<=|>>=)", prefix_code))

    # Parse local integer/dim3 declarations inside host_body (split on ; { } so AT_DISPATCH lambdas parse cleanly!)
    sym_map: dict[str, str] = {}
    dim3_map: dict[str, tuple[str, str, str]] = {}

    # Recognize standard reduction outer/inner loop accumulators safely
    for m_out in re.finditer(r"for\s*\([^;]*;\s*\w+\s*<\s*dim\s*;[^)]*\)\s*\{?\s*([A-Za-z_][A-Za-z0-9_]*)\s*\*=\s*\w+\.size\s*\(", prefix_code):
        sym_map[m_out.group(1)] = "outer"
    for m_in in re.finditer(r"for\s*\([^;]*=\s*dim\s*\+\s*1\s*;[^)]*\)\s*\{?\s*([A-Za-z_][A-Za-z0-9_]*)\s*\*=\s*\w+\.size\s*\(", prefix_code):
        sym_map[m_in.group(1)] = "inner"

    for sp in scalar_host_params:
        if sp in rec.benchmark_kwargs and isinstance(rec.benchmark_kwargs[sp], int):
            consts[sp] = int(rec.benchmark_kwargs[sp])

    for stmt in re.split(r"[;{}]\s*", prefix_code):
        stmt = stmt.strip()
        if not stmt:
            continue
        # dim3 name(x, y, z) or dim3 name = dim3(...)
        m_d3 = re.search(r"(?:const\s+)?dim3\s+([A-Za-z_][A-Za-z0-9_]*)\s*\((.*)\)$", stmt, flags=re.S)
        if not m_d3:
            m_d3 = re.search(r"(?:const\s+)?(?:auto|dim3)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*dim3\s*\((.*)\)$", stmt, flags=re.S)
        if m_d3:
            dname = m_d3.group(1)
            dargs = _split_top_level(m_d3.group(2))
            if 1 <= len(dargs) <= 3:
                d_norm = []
                ok_d = True
                for da in dargs:
                    ex = _normalize_c_int_expr(da, sym_map, consts)
                    if ex is None:
                        ok_d = False
                        break
                    d_norm.append(ex)
                if ok_d:
                    while len(d_norm) < 3:
                        d_norm.append("1")
                    dim3_map[dname] = (d_norm[0], d_norm[1], d_norm[2])
                    sym_map[f"{dname}.x"] = d_norm[0]
                    sym_map[f"{dname}.y"] = d_norm[1]
                    sym_map[f"{dname}.z"] = d_norm[2]
            continue

        # Integer local assignment (even inside AT_DISPATCH lambda bodies!)
        m_v = re.search(
            r"\b(?:const\s+|constexpr\s+)?(?:unsigned\s+)?(?:int|int32_t|int64_t|uint32_t|uint64_t|size_t|long\s+long|long|auto)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$",
            stmt,
            flags=re.S,
        )
        if not m_v:
            continue
        vname, rhs = m_v.group(1), m_v.group(2).strip()
        if vname in tensor_vars or vname in out_vars:
            continue
        if vname in mutated_vars:
            # Never overwrite recognized outer/inner or freeze an unrecognized mutated var at its init!
            continue
        # Translate tensor.size(ax), tensor.numel(), tensor.stride(ax)
        rhs_tr = rhs
        for tn, tid in tensor_vars.items():
            rhs_tr = re.sub(
                rf"\b{re.escape(tn)}\.numel\s*\(\s*\)",
                "numel" if tid == 0 else f"numel_{tid}",
                rhs_tr,
            )
            rhs_tr = re.sub(
                rf"\b{re.escape(tn)}\.size\s*\(\s*([^)]+)\s*\)",
                lambda m_, tid_=tid: _tensor_dim_expr(tid_, m_.group(1), rec) or m_.group(0),
                rhs_tr,
            )
            rhs_tr = re.sub(
                rf"\b{re.escape(tn)}\.stride\s*\(\s*(-?\d+)\s*\)",
                lambda m_, tid_=tid: f"x{tid_}_s{int(m_.group(1)) % len(rec.benchmark_shapes[tid_])}",
                rhs_tr,
            )
        for ov in out_vars:
            rhs_tr = re.sub(rf"\b{re.escape(ov)}\.numel\s*\(\s*\)", "out_numel", rhs_tr)
            rhs_tr = re.sub(rf"\b{re.escape(ov)}\.size\s*\(\s*(-?\d+)\s*\)", lambda m_: f"out_d{m_.group(1)}", rhs_tr)
        # Also handle simple outer/inner reduction patterns like x.size(0) * x.size(2)
        ex = _normalize_c_int_expr(rhs_tr, sym_map, consts)
        if ex is not None:
            sym_map[vname] = ex

    # Match kernel signature
    kname = launch_m.group("kname")
    k_sig: KernelSignature | None = next((k for k in ext.kernels if k.name == kname), None)
    if k_sig is None:
        return AuditOutcome(False, "excluded_complex_host_wrapper", f"launched_kernel_not_extracted:{kname}")

    # Entry name with optional template instantiation
    tpl_raw = (launch_m.group("tpl") or "").strip()
    if k_sig.template_params:
        # Only support simple 1-type template <scalar_t> or <float> (or numeric block-size template!)
        if tpl_raw:
            tpl_inner = tpl_raw[1:-1].strip()
            tpl_args = _split_top_level(tpl_inner)
            resolved_tpl = []
            for ta in tpl_args:
                if ta in ("scalar_t", "float", "T"):
                    resolved_tpl.append("float")
                elif ta in consts:
                    resolved_tpl.append(str(consts[ta]))
                elif ta.isdigit():
                    resolved_tpl.append(ta)
                else:
                    return AuditOutcome(False, "excluded_complex_host_wrapper", f"unsupported_template_arg:{ta}")
            entry_name = f"&{kname}<{', '.join(resolved_tpl)}>"
        else:
            entry_name = f"&{kname}<float>"
    else:
        entry_name = f"&{kname}"

    # Parse <<<grid, block[, smem[, stream]]>>>
    cfg_parts = _split_top_level(launch_m.group("cfg"))
    if len(cfg_parts) < 2 or len(cfg_parts) > 4:
        return AuditOutcome(False, "excluded_complex_host_wrapper", f"unexpected_launch_cfg_parts:{len(cfg_parts)}")

    def _resolve_dim3(raw_expr: str) -> tuple[str, str, str] | None:
        raw_expr = raw_expr.strip()
        if raw_expr in dim3_map:
            return dim3_map[raw_expr]
        m_d = re.match(r"^dim3\s*\((.*)\)$", raw_expr, flags=re.S)
        if m_d:
            ps = _split_top_level(m_d.group(1))
            if not (1 <= len(ps) <= 3):
                return None
            out_p = []
            for p_ in ps:
                ex = _normalize_c_int_expr(p_, sym_map, consts)
                if ex is None:
                    return None
                out_p.append(ex)
            while len(out_p) < 3:
                out_p.append("1")
            return (out_p[0], out_p[1], out_p[2])
        ex = _normalize_c_int_expr(raw_expr, sym_map, consts)
        if ex is None:
            return None
        return (ex, "1", "1")

    block_exprs = _resolve_dim3(cfg_parts[1])
    if block_exprs is None:
        return AuditOutcome(False, "excluded_complex_host_wrapper", f"unresolvable_block_dim:{cfg_parts[1][:80]}")
    # Allow constant positive int OR safe declarative expr (launcher.py supports both!)
    block_dim_list: list[int | str] = []
    for b in block_exprs:
        try:
            bv = eval_int_expr(b, {})
            if bv <= 0 or bv > 1024:
                return AuditOutcome(False, "excluded_complex_host_wrapper", f"invalid_block_dim:{b}={bv}")
            block_dim_list.append(bv)
        except Exception:
            block_dim_list.append(b)
    block_dim = (block_dim_list[0], block_dim_list[1], block_dim_list[2])
    if all(isinstance(b, int) for b in block_dim) and int(block_dim[0]) * int(block_dim[1]) * int(block_dim[2]) > 1024:
        return AuditOutcome(False, "excluded_complex_host_wrapper", f"invalid_block_dim_prod:{block_dim}")

    grid_exprs = _resolve_dim3(cfg_parts[0])
    if grid_exprs is None:
        return AuditOutcome(False, "excluded_complex_host_wrapper", f"unresolvable_grid_dim:{cfg_parts[0][:80]}")
    grid_rule = f"{grid_exprs[0]}, {grid_exprs[1]}, {grid_exprs[2]}"

    smem_rule = "0"
    if len(cfg_parts) >= 3:
        sm_ex = _normalize_c_int_expr(cfg_parts[2], sym_map, consts)
        if sm_ex is None:
            return AuditOutcome(False, "excluded_complex_host_wrapper", f"unresolvable_shared_mem:{cfg_parts[2][:80]}")
        smem_rule = sm_ex

    # Parse call arguments (...)
    call_args_str, _ = _extract_balanced_call_args(host_body, launch_m.end() - 1)
    if call_args_str is None:
        return AuditOutcome(False, "excluded_complex_host_wrapper", "unbalanced_launch_args")
    call_args = _split_top_level(call_args_str)
    if len(call_args) != len(k_sig.params):
        return AuditOutcome(
            False,
            "excluded_complex_host_wrapper",
            f"arg_count_mismatch:call={len(call_args)},sig={len(k_sig.params)}",
        )

    # Bind each argument 1-to-1 against formal kernel signature
    bindings: list[dict[str, Any]] = []
    used_stride_arg = False
    for raw_arg, (p_type, p_name) in zip(call_args, k_sig.params):
        ctype = _c_scalar_type(p_type)
        a = _strip_cpp_casts(raw_arg)
        if ctype == "ptr":
            if a in ptr_vars:
                pv = ptr_vars[a]
                bindings.append({"kind": "out_ptr"} if pv == "out" else {"kind": "in_ptr", "index": int(pv)})
                continue
            m_ptr = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\.(?:data_ptr|data)\s*(?:<[^>]*>)?\s*\(\s*\)$", a)
            if not m_ptr:
                return AuditOutcome(False, "excluded_complex_host_wrapper", f"unresolvable_ptr_arg:{a[:60]}")
            v = m_ptr.group(1)
            if v in out_vars:
                bindings.append({"kind": "out_ptr"})
            elif v in tensor_vars:
                bindings.append({"kind": "in_ptr", "index": tensor_vars[v]})
            else:
                return AuditOutcome(False, "excluded_complex_host_wrapper", f"unknown_ptr_tensor:{v}")
        elif ctype in ("int32", "int64", "uint32", "uint64"):
            # Translate inline tensor.size()/numel()/stride() too
            a_tr = a
            for tn, tid in tensor_vars.items():
                a_tr = re.sub(rf"\b{re.escape(tn)}\.numel\s*\(\s*\)", "numel" if tid == 0 else f"numel_{tid}", a_tr)
                a_tr = re.sub(
                    rf"\b{re.escape(tn)}\.size\s*\(\s*([^)]+)\s*\)",
                    lambda m_, tid_=tid: _tensor_dim_expr(tid_, m_.group(1), rec) or m_.group(0),
                    a_tr,
                )
                a_tr = re.sub(
                    rf"\b{re.escape(tn)}\.stride\s*\(\s*(-?\d+)\s*\)",
                    lambda m_, tid_=tid: f"x{tid_}_s{int(m_.group(1)) % len(rec.benchmark_shapes[tid_])}",
                    a_tr,
                )
            ex = _normalize_c_int_expr(a_tr, sym_map, consts)
            if ex is None:
                return AuditOutcome(False, "excluded_complex_host_wrapper", f"unresolvable_int_arg:{a[:60]} for {p_name}")
            if re.search(r"\bx\d+_s\d+\b|\bout_s\d+\b", ex):
                used_stride_arg = True
            bindings.append({"kind": "expr", "expr": ex, "ctype": ctype})
        elif ctype in ("float", "double"):
            # Match literal float or benchmark_kwargs scalar
            try:
                fval = float(a.rstrip("fF"))
                bindings.append({"kind": "scalar", "value": fval, "ctype": ctype})
            except ValueError:
                # Look up in benchmark_kwargs by param name or host arg name
                matched_val = None
                for key in (a, p_name):
                    if key in rec.benchmark_kwargs and isinstance(rec.benchmark_kwargs[key], (int, float)):
                        matched_val = float(rec.benchmark_kwargs[key])
                        break
                if matched_val is None and len(rec.benchmark_kwargs) == 1:
                    only_v = next(iter(rec.benchmark_kwargs.values()))
                    if isinstance(only_v, (int, float)) and not isinstance(only_v, bool):
                        # Only bind unique float kwarg if key is not 'dim'
                        only_k = next(iter(rec.benchmark_kwargs.keys()))
                        if only_k != "dim":
                            matched_val = float(only_v)
                if matched_val is None:
                    return AuditOutcome(False, "excluded_complex_host_wrapper", f"unresolvable_float_arg:{a} for {p_name}")
                bindings.append({"kind": "scalar", "value": matched_val, "ctype": ctype})
        else:
            return AuditOutcome(False, "excluded_complex_host_wrapper", f"unsupported_param_ctype:{p_type}")

    # Require output pointer AND all primary input pointers (catches epilogue-only fallbacks on matmul/fused!)
    bound_in_indices = {b["index"] for b in bindings if b["kind"] == "in_ptr"}
    req_in_count = min(2, len(rec.benchmark_shapes))
    if not any(b["kind"] == "out_ptr" for b in bindings) or any(i not in bound_in_indices for i in range(req_in_count)):
        return AuditOutcome(False, "excluded_library_fallback", "missing_primary_input_or_output_ptr_binding")

    # Contiguity policy from exact wrapper audit
    if len(contiguous_checked) >= len(rec.benchmark_shapes):
        contig = "contiguous_enforced_by_wrapper"
    elif used_stride_arg:
        contig = "strided_supported"
    else:
        contig = "contiguous_assumed_unchecked"

    atomic_zero = bool(zero_init_alloc and ("atomicAdd" in ext.device_unit or "atomicMax" in ext.device_unit))

    spec = LaunchSpec(
        template="cuda_declarative",
        entry_name=entry_name,
        arg_bindings=tuple(bindings),
        block_dim=block_dim,
        grid_rule=grid_rule,
        shared_mem_rule=smem_rule,
    )

    # Dry-run eval_int_expr on benchmark_shapes to guarantee zero missing symbols!
    dry_err = _dry_run_launch_spec(rec, spec, rec.benchmark_shapes)
    if dry_err:
        return AuditOutcome(False, "excluded_complex_host_wrapper", f"dry_run_failed:{dry_err}")

    return AuditOutcome(
        admitted=True,
        exclusion_status=None,
        exclusion_reason=None,
        launch_spec=spec,
        contract_overrides={
            "contiguity_policy": contig,
            "atomic_zero_init_required": atomic_zero,
            "allows_tf32": False,
        },
        benchmark_shapes=rec.benchmark_shapes,
        benchmark_kwargs=rec.benchmark_kwargs,
        audit_notes=f"static_cuda_audit:entry={entry_name},block={block_dim},contig={contig},atomic_zero={atomic_zero}",
    )


def _eval_py_const_ast(node: ast.AST, env: dict[str, Any]) -> Any:
    """Safely evaluate a constant Python AST literal/arithmetic expression (no exec)."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.UnaryOp):
        v = _eval_py_const_ast(node.operand, env)
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.UAdd):
            return +v
    if isinstance(node, ast.BinOp):
        l = _eval_py_const_ast(node.left, env)
        r = _eval_py_const_ast(node.right, env)
        if isinstance(node.op, ast.Add):
            return l + r
        if isinstance(node.op, ast.Sub):
            return l - r
        if isinstance(node.op, ast.Mult):
            return l * r
        if isinstance(node.op, ast.FloorDiv):
            return l // r
        if isinstance(node.op, ast.Div):
            return l / r
    if isinstance(node, ast.Dict):
        return {_eval_py_const_ast(k, env): _eval_py_const_ast(v, env) for k, v in zip(node.keys, node.values) if k is not None}
    if isinstance(node, (ast.Tuple, ast.List)):
        return [_eval_py_const_ast(e, env) for e in node.elts]
    raise ValueError("non-constant AST")


def _extract_triton_autotune_default(fn_node: ast.FunctionDef, top_consts: dict[str, Any]) -> dict[str, int] | None:
    """If @triton.autotune(...) decorates fn_node, statically pick the first valid Config dict."""
    for dec in fn_node.decorator_list:
        if isinstance(dec, ast.Call):
            fn = dec.func
            dname = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if dname == "autotune":
                cfg_list_node = None
                for kw in dec.keywords:
                    if kw.arg == "configs":
                        cfg_list_node = kw.value
                if cfg_list_node is None and dec.args:
                    cfg_list_node = dec.args[0]
                if isinstance(cfg_list_node, (ast.List, ast.Tuple)) and cfg_list_node.elts:
                    first_cfg = cfg_list_node.elts[0]
                    if isinstance(first_cfg, ast.Call) and first_cfg.args:
                        try:
                            cfg_dict = _eval_py_const_ast(first_cfg.args[0], top_consts)
                            if isinstance(cfg_dict, dict):
                                out: dict[str, int] = {str(k): int(v) for k, v in cfg_dict.items() if isinstance(v, int)}
                                for kw in first_cfg.keywords:
                                    if kw.arg in ("num_warps", "num_stages"):
                                        v = _eval_py_const_ast(kw.value, top_consts)
                                        if isinstance(v, int):
                                            out[kw.arg] = int(v)
                                return out
                        except Exception:
                            return None
    return None


def _audit_triton_candidate(rec: CandidateRecord, raw_source: str) -> AuditOutcome:
    ext = detect_language_and_extract(raw_source, source_format="triton")
    if not ext.eligible or not ext.kernels:
        return AuditOutcome(False, ext.exclusion_status or "excluded_complex_host_wrapper", ext.exclusion_reason or "no_triton_kernel")

    try:
        tree = ast.parse(raw_source)
    except SyntaxError:
        return AuditOutcome(False, "excluded_complex_host_wrapper", "python_syntax_error")

    # Collect top-level scalar constants
    top_consts: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                v = _eval_py_const_ast(node.value, top_consts)
                if isinstance(v, (int, float)):
                    top_consts[node.targets[0].id] = v
            except Exception:
                pass

    # Find @triton.jit function ASTs
    jit_funcs: dict[str, ast.FunctionDef] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            for d in node.decorator_list:
                s = ast.unparse(d)
                if "triton.jit" in s or s == "jit":
                    jit_funcs[node.name] = node
                    break

    # Find ALL kernel launch sites `kname[grid](*args, **kwargs)` across module
    launch_calls: list[tuple[str, ast.AST, ast.Call, ast.FunctionDef | None]] = []
    # Also find enclosing function of each launch
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name not in jit_funcs:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Subscript):
                    if isinstance(sub.func.value, ast.Name) and sub.func.value.id in jit_funcs:
                        launch_calls.append((sub.func.value.id, sub.func.slice, sub, node))

    if len(launch_calls) == 0:
        return AuditOutcome(False, "excluded_complex_host_wrapper", "no_triton_launch_site_found")
    if len(launch_calls) > 1:
        return AuditOutcome(False, "excluded_complex_host_wrapper", f"multi_kernel_triton_orchestration:{len(launch_calls)}")

    kname, grid_ast, call_node, host_fn = launch_calls[0]
    assert host_fn is not None
    jit_fn = jit_funcs[kname]

    # Check BOTH host_fn AND the Model/ModelNew class forward() for PyTorch library fallback delegation!
    host_src = ast.unparse(host_fn)
    model_fwd_src = ""
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in ("ModelNew", "Model"):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "forward":
                    model_fwd_src = ast.unparse(item)
    combined_py_host = host_src + "\n" + model_fwd_src
    if re.search(r"\b(F\.linear|F\.softmax|F\.gelu|torch\.matmul|torch\.mm|torch\.bmm|self\.(?:linear|matmul|fc)\s*\()", combined_py_host):
        return AuditOutcome(False, "excluded_library_fallback", "triton_wrapper_delegates_to_pytorch_op")
    if re.search(r"\.(transpose|permute|t|flip)\s*\(", host_src):
        # Allow self.linear.weight.t() ONLY if not passed directly as reshaped? Better fail closed!
        return AuditOutcome(False, "excluded_complex_host_wrapper", "triton_host_pre_transforms_tensor")

    # Reject launch inside a loop in host_fn
    for sub in ast.walk(host_fn):
        if isinstance(sub, (ast.For, ast.While)):
            for inner in ast.walk(sub):
                if inner is call_node:
                    return AuditOutcome(False, "excluded_complex_host_wrapper", "triton_launch_inside_host_loop")

    # Map tensor expressions in host_fn to input indices or output
    # Identify input args of host_fn (skip 'self')
    host_arg_objs = [a for a in host_fn.args.args if a.arg != "self"]
    host_arg_names = [a.arg for a in host_arg_objs]
    _scalar_name_hints = {"scale", "scaling_factor", "eps", "divisor", "alpha", "constant", "subtract_value", "multiply_value", "dim", "axis", "negative_slope"}
    def _is_scalar_param(arg_obj: ast.arg) -> bool:
        if arg_obj.arg.lower() in _scalar_name_hints:
            return True
        if arg_obj.annotation is not None:
            ann = ast.unparse(arg_obj.annotation)
            if ann in ("float", "int", "bool"):
                return True
        return False

    tensor_expr_map: dict[str, int | str] = {}
    if rec.operator_family == "fused" and len(rec.benchmark_shapes) >= 3:
        if host_arg_objs and not _is_scalar_param(host_arg_objs[0]):
            tensor_expr_map[host_arg_objs[0].arg] = 0
        tensor_expr_map["self.linear.weight"] = 1
        tensor_expr_map["self.weight"] = 1
        tensor_expr_map["self.fc.weight"] = 1
        tensor_expr_map["self.matmul.weight"] = 1
        tensor_expr_map["self.linear.bias"] = 2
        tensor_expr_map["self.bias"] = 2
        tensor_expr_map["self.fc.bias"] = 2
        tensor_expr_map["self.matmul.bias"] = 2
        if len(host_arg_objs) >= 2 and not _is_scalar_param(host_arg_objs[1]):
            tensor_expr_map[host_arg_objs[1].arg] = 1
        if len(host_arg_objs) >= 3 and not _is_scalar_param(host_arg_objs[2]):
            tensor_expr_map[host_arg_objs[2].arg] = 2
    else:
        t_pos = 0
        for aobj in host_arg_objs:
            if _is_scalar_param(aobj):
                continue
            if t_pos < len(rec.benchmark_shapes):
                tensor_expr_map[aobj.arg] = t_pos
                t_pos += 1

    # Scan host_fn assignments for output tensor, contiguous checks, and integer/grid vars
    py_sym_map: dict[str, str] = {}
    py_consts: dict[str, int] = {k: int(v) for k, v in top_consts.items() if isinstance(v, int)}
    grid_lambdas: dict[str, ast.AST] = {}
    contiguous_checked: set[int] = set()
    zero_init_alloc = False
    n_allocs = 0

    def _tr_py_int(n: ast.AST, meta_vals: dict[str, int]) -> str | None:
        if isinstance(n, ast.Constant) and isinstance(n.value, int) and not isinstance(n.value, bool):
            return str(int(n.value))
        if isinstance(n, ast.Name):
            if n.id in meta_vals:
                return str(meta_vals[n.id])
            if n.id in py_sym_map:
                return py_sym_map[n.id]
            if n.id in py_consts:
                return str(py_consts[n.id])
            return None
        if isinstance(n, ast.Subscript):
            # META['BLOCK_SIZE'] or x.shape[0]
            if isinstance(n.value, ast.Name) and n.value.id in ("META", "meta"):
                if isinstance(n.slice, ast.Constant) and str(n.slice.value) in meta_vals:
                    return str(meta_vals[str(n.slice.value)])
            if isinstance(n.value, ast.Attribute) and n.value.attr == "shape":
                base_u = ast.unparse(n.value.value)
                if base_u in tensor_expr_map and isinstance(tensor_expr_map[base_u], int):
                    tid = int(tensor_expr_map[base_u])
                    if isinstance(n.slice, ast.Constant) and isinstance(n.slice.value, int):
                        return _tensor_dim_expr(tid, str(n.slice.value), rec)
            return None
        if isinstance(n, ast.Call):
            fn_u = ast.unparse(n.func)
            if fn_u in ("triton.cdiv", "cdiv") and len(n.args) == 2:
                a0 = _tr_py_int(n.args[0], meta_vals)
                a1 = _tr_py_int(n.args[1], meta_vals)
                return f"cdiv({a0}, {a1})" if (a0 and a1) else None
            if fn_u in ("min", "max") and len(n.args) == 2:
                a0 = _tr_py_int(n.args[0], meta_vals)
                a1 = _tr_py_int(n.args[1], meta_vals)
                return f"{fn_u}({a0}, {a1})" if (a0 and a1) else None
            if fn_u in ("triton.next_power_of_2", "next_power_of_2") and len(n.args) == 1:
                a0 = _tr_py_int(n.args[0], meta_vals)
                return f"next_pow2({a0})" if a0 else None
            if isinstance(n.func, ast.Attribute):
                base_u = ast.unparse(n.func.value)
                attr = n.func.attr
                if base_u in tensor_expr_map:
                    tval = tensor_expr_map[base_u]
                    if attr == "numel" and not n.args:
                        return "out_numel" if tval == "out" else ("numel" if tval == 0 else f"numel_{tval}")
                    if attr == "size" and len(n.args) == 1 and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, int):
                        if isinstance(tval, int):
                            return _tensor_dim_expr(tval, str(n.args[0].value), rec)
                    if attr == "stride" and len(n.args) == 1 and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, int):
                        ax = int(n.args[0].value)
                        if tval == "out":
                            return f"out_s{ax}"
                        if isinstance(tval, int):
                            ax_n = ax % len(rec.benchmark_shapes[tval])
                            return f"x{tval}_s{ax_n}"
            return None
        if isinstance(n, ast.UnaryOp):
            v = _tr_py_int(n.operand, meta_vals)
            if v is None:
                return None
            if isinstance(n.op, ast.USub):
                return f"(-({v}))"
            if isinstance(n.op, ast.UAdd):
                return v
        if isinstance(n, ast.BinOp):
            l = _tr_py_int(n.left, meta_vals)
            r = _tr_py_int(n.right, meta_vals)
            if l is None or r is None:
                return None
            op_map = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.FloorDiv: "//", ast.Mod: "%"}
            for k_op, sym in op_map.items():
                if isinstance(n.op, k_op):
                    return f"(({l}) {sym} ({r}))"
        return None

    for stmt in host_fn.body:
        if isinstance(stmt, ast.FunctionDef) and len(stmt.body) == 1 and isinstance(stmt.body[0], ast.Return) and stmt.body[0].value is not None:
            grid_lambdas[stmt.name] = stmt.body[0].value
            continue
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            tgt = stmt.targets[0]
            val = stmt.value
            val_u = ast.unparse(val)
            # Check output allocation
            if isinstance(tgt, ast.Name) and re.match(r"^torch\.(empty|empty_like|zeros|zeros_like)\s*\(", val_u):
                n_allocs += 1
                tensor_expr_map[tgt.id] = "out"
                if val_u.startswith(("torch.zeros",)):
                    zero_init_alloc = True
                continue
            # Check tensor alias / contiguous
            if isinstance(tgt, ast.Name):
                if val_u in tensor_expr_map:
                    tensor_expr_map[tgt.id] = tensor_expr_map[val_u]
                    continue
                m_c = re.match(r"^([A-Za-z0-9_.]+)\.contiguous\s*\(\s*\)$", val_u)
                if m_c and m_c.group(1) in tensor_expr_map and isinstance(tensor_expr_map[m_c.group(1)], int):
                    tid = int(tensor_expr_map[m_c.group(1)])
                    tensor_expr_map[tgt.id] = tid
                    contiguous_checked.add(tid)
                    continue
                if isinstance(val, (ast.Lambda, ast.Tuple)):
                    grid_lambdas[tgt.id] = val
                    continue
                # Try integer expression
                ex = _tr_py_int(val, {})
                if ex is not None:
                    py_sym_map[tgt.id] = ex
                    try:
                        py_consts[tgt.id] = eval_int_expr(ex, {})
                    except Exception:
                        pass
            # Tuple unpack: M, K = x.shape
            elif isinstance(tgt, ast.Tuple) and isinstance(val, ast.Attribute) and val.attr == "shape":
                base_u = ast.unparse(val.value)
                if base_u in tensor_expr_map and isinstance(tensor_expr_map[base_u], int):
                    tid = int(tensor_expr_map[base_u])
                    for ax, elt in enumerate(tgt.elts):
                        if isinstance(elt, ast.Name):
                            d_ex = _tensor_dim_expr(tid, str(ax), rec)
                            if d_ex:
                                py_sym_map[elt.id] = d_ex
            elif isinstance(tgt, ast.Tuple) and isinstance(val, ast.Call) and isinstance(val.func, ast.Attribute) and val.func.attr == "stride":
                base_u = ast.unparse(val.func.value)
                if base_u in tensor_expr_map:
                    tval = tensor_expr_map[base_u]
                    for ax, elt in enumerate(tgt.elts):
                        if isinstance(elt, ast.Name):
                            py_sym_map[elt.id] = f"out_s{ax}" if tval == "out" else f"x{tval}_s{ax}"

    if n_allocs > 1:
        return AuditOutcome(False, "excluded_complex_host_wrapper", f"multiple_triton_allocations:{n_allocs}")

    # Collect extra_params (constexprs + num_warps/num_stages) from @triton.autotune and call keywords
    extra_params: dict[str, int | str] = {}
    meta_expr_map: dict[str, str] = {}
    auto_cfg = _extract_triton_autotune_default(jit_fn, top_consts)
    if auto_cfg:
        extra_params.update(auto_cfg)
        meta_expr_map.update({k: str(v) for k, v in auto_cfg.items()})

    # Identify constexpr parameter names from jit_fn signature
    jit_args = jit_fn.args.args
    constexpr_names: set[str] = set()
    default_names: set[str] = set()
    n_defaults = len(jit_fn.args.defaults)
    for idx_a, a in enumerate(jit_args):
        if a.annotation is not None and "constexpr" in ast.unparse(a.annotation):
            constexpr_names.add(a.arg)
        if idx_a >= len(jit_args) - n_defaults:
            default_names.add(a.arg)

    # Parse keyword arguments passed at call_node
    kw_arg_nodes: dict[str, ast.AST] = {}
    for kw in call_node.keywords:
        if kw.arg is None:
            return AuditOutcome(False, "excluded_complex_host_wrapper", "triton_kwargs_unpack_unsupported")
        if kw.arg in ("num_warps", "num_stages") or kw.arg in constexpr_names:
            ex = _tr_py_int(kw.value, meta_expr_map)
            if ex is None:
                return AuditOutcome(False, "excluded_complex_host_wrapper", f"dynamic_triton_constexpr:{kw.arg}")
            try:
                iv = eval_int_expr(ex, {})
                extra_params[kw.arg] = iv
                meta_expr_map[kw.arg] = str(iv)
            except Exception:
                # launcher.py supports dynamic expr:<eval_int_expr> constexprs (e.g. next_pow2(cols))!
                extra_params[kw.arg] = f"expr:{ex}"
                meta_expr_map[kw.arg] = ex
        else:
            kw_arg_nodes[kw.arg] = kw.value

    # Translate grid (for @triton.autotune kernels, preserve META key names in grid_rule so grid_fn(meta) resolves them!)
    g_node = grid_ast
    if isinstance(g_node, ast.Name) and g_node.id in grid_lambdas:
        g_node = grid_lambdas[g_node.id]
    if isinstance(g_node, ast.Lambda):
        g_node = g_node.body
    grid_elts = list(g_node.elts) if isinstance(g_node, (ast.Tuple, ast.List)) else [g_node]
    if not (1 <= len(grid_elts) <= 3):
        return AuditOutcome(False, "excluded_complex_host_wrapper", f"unexpected_triton_grid_rank:{len(grid_elts)}")
    grid_meta_map = dict(meta_expr_map)
    if auto_cfg:
        for ak in auto_cfg:
            if ak not in ("num_warps", "num_stages"):
                grid_meta_map[ak] = ak
    grid_strs: list[str] = []
    for ge in grid_elts:
        gx = _tr_py_int(ge, grid_meta_map)
        if gx is None:
            return AuditOutcome(False, "excluded_complex_host_wrapper", f"unresolvable_triton_grid:{ast.unparse(ge)[:80]}")
        grid_strs.append(gx)
    grid_rule = ", ".join(grid_strs)

    # Bind runtime positional/keyword args in exact jit_fn parameter order (skipping constexprs in extra_params)
    pos_nodes = list(call_node.args)
    bindings: list[dict[str, Any]] = []
    used_stride_binding = False
    for idx_a, a in enumerate(jit_args):
        pname = a.arg
        if pname in constexpr_names:
            if pname not in extra_params and pname not in default_names:
                if idx_a < len(pos_nodes):
                    ex = _tr_py_int(pos_nodes[idx_a], meta_expr_map)
                    if ex is None:
                        return AuditOutcome(False, "excluded_complex_host_wrapper", f"unresolvable_pos_constexpr:{pname}")
                    try:
                        extra_params[pname] = eval_int_expr(ex, {})
                    except Exception:
                        extra_params[pname] = f"expr:{ex}"
                else:
                    return AuditOutcome(False, "excluded_complex_host_wrapper", f"missing_triton_constexpr:{pname}")
            continue

        arg_node = pos_nodes[idx_a] if idx_a < len(pos_nodes) else kw_arg_nodes.get(pname)
        if arg_node is None:
            if pname in default_names:
                continue
            return AuditOutcome(False, "excluded_complex_host_wrapper", f"missing_triton_arg:{pname}")

        arg_u = ast.unparse(arg_node)
        # Tensor argument?
        if arg_u in tensor_expr_map:
            tval = tensor_expr_map[arg_u]
            bindings.append({"kind": "out_tensor", "param": pname} if tval == "out" else {"kind": "in_tensor", "index": int(tval), "param": pname})
            continue
        m_c = re.match(r"^([A-Za-z0-9_.]+)\.contiguous\s*\(\s*\)$", arg_u)
        if m_c and m_c.group(1) in tensor_expr_map and isinstance(tensor_expr_map[m_c.group(1)], int):
            tid = int(tensor_expr_map[m_c.group(1)])
            contiguous_checked.add(tid)
            bindings.append({"kind": "in_tensor", "index": tid, "param": pname})
            continue
        # Stride argument?
        if isinstance(arg_node, ast.Call) and isinstance(arg_node.func, ast.Attribute) and arg_node.func.attr == "stride":
            base_u = ast.unparse(arg_node.func.value)
            if base_u in tensor_expr_map and len(arg_node.args) == 1 and isinstance(arg_node.args[0], ast.Constant) and isinstance(arg_node.args[0].value, int):
                tval = tensor_expr_map[base_u]
                ax = int(arg_node.args[0].value)
                used_stride_binding = True
                if tval == "out":
                    bindings.append({"kind": "out_stride", "axis": ax, "param": pname})
                else:
                    bindings.append({"kind": "stride", "index": int(tval), "axis": ax % len(rec.benchmark_shapes[int(tval)]), "param": pname})
                continue
        # Float scalar or benchmark kwarg?
        if isinstance(arg_node, ast.Constant) and isinstance(arg_node.value, float):
            bindings.append({"kind": "scalar", "value": float(arg_node.value), "ctype": "float", "param": pname})
            continue
        if arg_u.startswith("self."):
            attr_name = arg_u.split(".", 1)[1]
            if attr_name in rec.benchmark_kwargs and isinstance(rec.benchmark_kwargs[attr_name], (int, float)):
                bindings.append({"kind": "scalar", "value": float(rec.benchmark_kwargs[attr_name]), "ctype": "float", "param": pname})
                continue
        # Integer expression?
        ex = _tr_py_int(arg_node, meta_expr_map)
        if ex is not None:
            if re.search(r"\bx\d+_s\d+\b|\bout_s\d+\b", ex):
                used_stride_binding = True
            bindings.append({"kind": "expr", "expr": ex, "ctype": "int", "param": pname})
            continue
        # Fallback float kwarg by name
        if pname in rec.benchmark_kwargs and isinstance(rec.benchmark_kwargs[pname], (int, float)):
            bindings.append({"kind": "scalar", "value": float(rec.benchmark_kwargs[pname]), "ctype": "float", "param": pname})
            continue
        return AuditOutcome(False, "excluded_complex_host_wrapper", f"unresolvable_triton_arg:{arg_u[:60]} for {pname}")

    bound_in_t = {b["index"] for b in bindings if b["kind"] == "in_tensor"}
    req_in_t = min(2, len(rec.benchmark_shapes))
    if not any(b["kind"] == "out_tensor" for b in bindings) or any(i not in bound_in_t for i in range(req_in_t)):
        return AuditOutcome(False, "excluded_library_fallback", "missing_triton_primary_in_or_out_tensor")

    # Contiguity check: for Triton, strided_supported ONLY if every non-1D input tensor's inner stride is passed!
    if len(contiguous_checked) >= len(rec.benchmark_shapes):
        contig = "contiguous_enforced_by_wrapper"
    else:
        # Check if inner axis stride of input 0 is explicitly bound
        inner_ax = len(rec.benchmark_shapes[0]) - 1
        has_x0_inner = any(
            (b.get("kind") == "stride" and b.get("index") == 0 and b.get("axis") == inner_ax)
            or (b.get("kind") == "expr" and f"x0_s{inner_ax}" in str(b.get("expr", "")))
            for b in bindings
        )
        contig = "strided_supported" if (used_stride_binding and has_x0_inner) else "contiguous_assumed_unchecked"

    atomic_zero = bool(zero_init_alloc and "atomic_add" in ext.device_unit)

    spec = LaunchSpec(
        template="triton_declarative",
        entry_name=kname,
        arg_bindings=tuple(bindings),
        grid_rule=grid_rule,
        extra_params=extra_params,
    )
    dry_err = _dry_run_launch_spec(rec, spec, rec.benchmark_shapes)
    if dry_err:
        return AuditOutcome(False, "excluded_complex_host_wrapper", f"dry_run_failed:{dry_err}")

    return AuditOutcome(
        admitted=True,
        exclusion_status=None,
        exclusion_reason=None,
        launch_spec=spec,
        contract_overrides={
            "contiguity_policy": contig,
            "atomic_zero_init_required": atomic_zero,
            "allows_tf32": False,
        },
        benchmark_shapes=rec.benchmark_shapes,
        benchmark_kwargs=rec.benchmark_kwargs,
        audit_notes=f"static_triton_audit:entry={kname},grid={grid_rule},extra={extra_params},contig={contig}",
    )


def _dry_run_launch_spec(rec: CandidateRecord, spec: LaunchSpec, shapes: list[list[int]]) -> str | None:
    """Validate that grid_rule, shared_mem_rule, and every expr binding evaluate cleanly on benchmark & odd shapes."""
    import torch
    from .contracts import cpu_fp64_reference
    from .probes import _bounded_shapes

    try:
        shape_sets = [tuple(tuple(s) for s in shapes)]
        if rec.contract.shape_policy != "fixed_hardcoded":
            shape_sets.append(tuple(_bounded_shapes(rec, "odd_shape")))

        for cur_shapes in shape_sets:
            xs = tuple(torch.empty(s, dtype=torch.float32, device="meta") for s in cur_shapes)
            small_s = tuple(tuple(min(d, 4) for d in s) for s in cur_shapes)
            small_xs = tuple(torch.zeros(s, dtype=torch.float32) for s in small_s)
            small_out, _, _ = cpu_fp64_reference(rec.reference_op, small_xs, rec.benchmark_kwargs)
            out_meta = torch.empty(tuple(small_out.shape), dtype=torch.float32, device="meta")
            env = build_dim_env(rec, xs, out_meta)
            # Include autotuned extra_params integer defaults in dry-run env
            for k, v in spec.extra_params.items():
                if isinstance(v, int):
                    env[k] = v
            for part in _split_top_level(spec.grid_rule):
                val = eval_int_expr(part, env)
                if val <= 0:
                    return f"non_positive_grid:{part}={val}"
            if spec.template == "cuda_declarative":
                bprod = 1
                for bp in spec.block_dim:
                    bv = eval_int_expr(bp, env)
                    if bv <= 0 or bv > 1024:
                        return f"invalid_block_dim_eval:{bp}={bv}"
                    bprod *= bv
                if bprod > 1024:
                    return f"block_dim_product_gt_1024:{bprod}"
            sm = eval_int_expr(spec.shared_mem_rule, env)
            if sm < 0 or sm > 228 * 1024:
                return f"invalid_smem:{sm}"
            for b in spec.arg_bindings:
                if b["kind"] == "expr":
                    _ = eval_int_expr(b["expr"], env)
            for k, v in spec.extra_params.items():
                if isinstance(v, str) and v.startswith("expr:"):
                    ev = eval_int_expr(v[5:], env)
                    if ev <= 0:
                        return f"non_positive_extra_param:{k}={ev}"
        return None
    except Exception as exc:
        return f"{type(exc).__name__}:{str(exc)[:160]}"


def audit_candidate_static(rec: CandidateRecord, raw_source: str) -> AuditOutcome:
    """Dispatch static zero-execution LaunchSpec & InputContract audit by language."""
    if rec.language == "cuda_nvrtc":
        return _audit_cuda_candidate(rec, raw_source)
    if rec.language == "triton_jit":
        return _audit_triton_candidate(rec, raw_source)
    return AuditOutcome(False, "excluded_unsupported_header_or_api", f"unsupported_language:{rec.language}")

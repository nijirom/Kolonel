"""Three-stage deduplication and evolutionary lineage clustering (100% local CPU).

Stage A: Exact byte SHA-256 deduplication (raw & extracted device unit).
Stage B: Structural normalization (comments/whitespace stripped, local identifiers alpha-renamed).
Stage C: 5-gram token Jaccard near-duplicate clustering into independent lineages.
"""
from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass
import re
from typing import Iterable

from .schema import SAMPLING_SEED, sampling_key, sha256_text


_CUDA_KEYWORDS = frozenset({
    "__global__", "__device__", "__host__", "__shared__", "__constant__", "__forceinline__",
    "__restrict__", "__launch_bounds__", "extern", "template", "typename", "const", "volatile",
    "static", "inline", "constexpr", "struct", "class", "namespace", "using", "typedef",
    "void", "bool", "char", "short", "int", "long", "unsigned", "signed", "float", "double",
    "int8_t", "uint8_t", "int16_t", "uint16_t", "int32_t", "uint32_t", "int64_t", "uint64_t",
    "size_t", "float2", "float4", "half", "half2", "__half", "__nv_bfloat16",
    "if", "else", "for", "while", "do", "switch", "case", "default", "break", "continue", "return",
    "true", "false", "nullptr", "sizeof", "reinterpret_cast", "static_cast",
    "threadIdx", "blockIdx", "blockDim", "gridDim", "warpSize",
    "__syncthreads", "__syncwarp", "__shfl_down_sync", "__shfl_xor_sync", "__shfl_sync",
    "__ballot_sync", "__ldg", "atomicAdd", "atomicMax", "atomicMin", "atomicCAS",
    "fmaxf", "fminf", "expf", "logf", "sqrtf", "rsqrtf", "tanhf", "erff", "fabsf", "powf",
    "__expf", "__logf", "__fdividef", "isnan", "isinf", "isfinite", "INFINITY", "NAN", "FLT_MAX",
})

_CUDA_FIELD_NAMES = frozenset({"x", "y", "z", "w"})

_CUDA_TOKEN_RE = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*|\d+\.\d+[fF]?|\d+[uUlL]*|<<=|>>=|<=|>=|==|!=|&&|\|\||->|::|[.+\-*/%&|^~!<>=?:,;(){}\[\]]"
)


def tokenize_cuda_normalized(device_unit: str) -> list[str]:
    """Strip comments & shim typedefs, alpha-rename user identifiers."""
    code = re.sub(r"/\*.*?\*/", "", device_unit, flags=re.S)
    code = re.sub(r"//[^\n]*", "", code)
    # Remove standard NVRTC shim preamble lines if present
    lines = [
        ln for ln in code.splitlines()
        if not ln.strip().startswith("typedef ") and not ln.strip().startswith("#ifndef ")
        and not ln.strip().startswith("#endif")
    ]
    cleaned = "\n".join(lines)
    raw_tokens = _CUDA_TOKEN_RE.findall(cleaned)
    mapping: dict[str, str] = {}
    out: list[str] = []
    prev = ""
    for tok in raw_tokens:
        if tok[0].isalpha() or tok[0] == "_":
            if tok in _CUDA_KEYWORDS or (prev == "." and tok in _CUDA_FIELD_NAMES):
                out.append(tok)
            else:
                if tok not in mapping:
                    mapping[tok] = f"v{len(mapping)}"
                out.append(mapping[tok])
        else:
            out.append(tok)
        prev = tok
    return out


class _TritonAlphaRenamer(ast.NodeTransformer):
    _PRESERVE = frozenset({"triton", "tl", "math", "range", "min", "max", "abs", "int", "float", "True", "False", "None"})

    def __init__(self) -> None:
        self.mapping: dict[str, str] = {}

    def _rename(self, name: str) -> str:
        if name in self._PRESERVE:
            return name
        if name not in self.mapping:
            self.mapping[name] = f"v{len(self.mapping)}"
        return self.mapping[name]

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        # Strip docstring
        if (
            node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            node.body = node.body[1:]
        node.name = self._rename(node.name)
        for arg in node.args.args:
            arg.arg = self._rename(arg.arg)
        return self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        node.id = self._rename(node.id)
        return node


def tokenize_triton_normalized(device_unit: str) -> list[str]:
    """AST-normalize Triton device unit and tokenize."""
    try:
        tree = ast.parse(device_unit)
        norm = _TritonAlphaRenamer().visit(tree)
        ast.fix_missing_locations(norm)
        rendered = ast.unparse(norm)
    except SyntaxError:
        rendered = re.sub(r"#[^\n]*", "", device_unit)
    return _CUDA_TOKEN_RE.findall(rendered)


def normalize_device_code(device_unit: str, language: str) -> tuple[str, tuple[str, ...]]:
    """Return (normalized_code_sha256, normalized_tokens)."""
    tokens = (
        tokenize_triton_normalized(device_unit)
        if language == "triton_jit"
        else tokenize_cuda_normalized(device_unit)
    )
    return sha256_text(" ".join(tokens)), tuple(tokens)


def shingles(tokens: tuple[str, ...], k: int = 5) -> frozenset[tuple[str, ...]]:
    if len(tokens) < k:
        return frozenset({tokens}) if tokens else frozenset()
    return frozenset(tokens[i : i + k] for i in range(len(tokens) - k + 1))


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def kernel_name_stem(name: str) -> str:
    """Strip Sakana evolutionary suffixes (_base, _edit_1, _opt, _v2, etc.)."""
    s = name.lower().strip()
    s = re.sub(r"(_base|_edit_\d+|_opt\d*|_v\d+|_iter\d+|_gen\d+)+$", "", s)
    return s


@dataclass(frozen=True)
class DedupItem:
    item_id: str
    source_id: str
    task_id: str
    kernel_name: str
    language: str
    raw_source_sha256: str
    device_unit_sha256: str
    normalized_code_sha256: str
    tokens: tuple[str, ...]


@dataclass(frozen=True)
class DedupAssignment:
    item_id: str
    lineage_id: str
    role: str  # canonical | exact_duplicate | structural_duplicate | lineage_sibling
    canonical_id: str
    max_jaccard_to_canonical: float


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def deduplicate_and_cluster(
    items: Iterable[DedupItem],
    *,
    jaccard_threshold: float = 0.70,
    stem_jaccard_threshold: float = 0.50,
    seed: int = SAMPLING_SEED,
) -> dict[str, DedupAssignment]:
    """Run 3-stage deduplication & lineage clustering deterministically.

    Items within the same (source_id, task_id) are clustered into lineages; exact/structural
    clones across the entire corpus are also linked so cross-archive clones never double-count.
    """
    all_items = list(items)
    if not all_items:
        return {}

    uf = _UnionFind(len(all_items))
    shingle_sets = [shingles(it.tokens, 5) for it in all_items]

    # Stage A & B: Exact byte or normalized structural matches (global across corpus)
    by_raw: dict[str, int] = {}
    by_dev: dict[str, int] = {}
    by_norm: dict[str, int] = {}
    for idx, it in enumerate(all_items):
        for table, key in (
            (by_raw, it.raw_source_sha256),
            (by_dev, it.device_unit_sha256),
            (by_norm, it.normalized_code_sha256),
        ):
            if key in table:
                uf.union(table[key], idx)
            else:
                table[key] = idx

    # Stage C: Near-duplicate & evolutionary lineage clustering within (source_id, task_id)
    by_group: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, it in enumerate(all_items):
        by_group[(it.source_id, it.task_id)].append(idx)

    for group_indices in by_group.values():
        if len(group_indices) < 2:
            continue
        # Only compare unique structural representatives within the group for O(M^2) speed
        reps_by_root: dict[int, int] = {}
        for idx in group_indices:
            r = uf.find(idx)
            reps_by_root.setdefault(r, idx)
        reps = list(reps_by_root.values())
        stems = {idx: kernel_name_stem(all_items[idx].kernel_name) for idx in reps}
        for i in range(len(reps)):
            a = reps[i]
            sa = shingle_sets[a]
            for j in range(i + 1, len(reps)):
                b = reps[j]
                if uf.find(a) == uf.find(b):
                    continue
                sim = jaccard(sa, shingle_sets[b])
                same_stem = bool(stems[a] and stems[a] == stems[b])
                if sim >= jaccard_threshold or (same_stem and sim >= stem_jaccard_threshold):
                    uf.union(a, b)

    # Group final components and elect one deterministic canonical representative per lineage
    components: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(all_items)):
        components[uf.find(idx)].append(idx)

    assignments: dict[str, DedupAssignment] = {}
    for comp in components.values():
        # Deterministic lineage ID derived from sorted normalized hashes of members
        lineage_hash = sha256_text(
            "|".join(sorted({all_items[i].normalized_code_sha256 for i in comp}))
        )[:16]
        # Elect canonical representative blindly via deterministic hash key
        canon_idx = min(
            comp,
            key=lambda i: (
                sampling_key(
                    all_items[i].source_id,
                    all_items[i].task_id,
                    all_items[i].device_unit_sha256,
                    seed=seed,
                ),
                all_items[i].item_id,
            ),
        )
        canon = all_items[canon_idx]
        lineage_id = f"{canon.source_id}.{canon.task_id}.lin_{lineage_hash}"
        canon_shingles = shingle_sets[canon_idx]

        for idx in comp:
            it = all_items[idx]
            if idx == canon_idx:
                role = "canonical"
                sim = 1.0
            elif it.raw_source_sha256 == canon.raw_source_sha256 or it.device_unit_sha256 == canon.device_unit_sha256:
                role = "exact_duplicate"
                sim = 1.0
            elif it.normalized_code_sha256 == canon.normalized_code_sha256:
                role = "structural_duplicate"
                sim = 1.0
            else:
                role = "lineage_sibling"
                sim = jaccard(shingle_sets[idx], canon_shingles)
            assignments[it.item_id] = DedupAssignment(
                item_id=it.item_id,
                lineage_id=lineage_id,
                role=role,
                canonical_id=canon.item_id,
                max_jaccard_to_canonical=round(sim, 4),
            )
    return assignments

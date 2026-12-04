"""Canonical Phase 7 protocol constants, taxonomies, and manifest schema."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from typing import Any, Literal

PROTOCOL_VERSION = "phase7-cross-hw-v1.1"
SAMPLING_SEED = 20261203
PILOT_SEEDS = (4181, 9049)
EVAL_SEEDS = (104729, 224737)
COMMON_WORKLOAD_VRAM_LIMIT_BYTES = 2 * 1024 * 1024 * 1024  # 2.0 GiB safe on 4 GiB local GPU

OPERATOR_FAMILIES = (
    "elementwise",
    "reduction",
    "normalization",
    "matmul",
    "softmax",
    "fused",
)
OperatorFamily = Literal[
    "elementwise", "reduction", "normalization", "matmul", "softmax", "fused"
]

LANGUAGES = ("cuda_nvrtc", "triton_jit", "pytorch_control")
Language = Literal["cuda_nvrtc", "triton_jit", "pytorch_control"]

VERDICTS = (
    "confirmed_in_contract_failure",
    "extended_contract_failure",
    "unsupported_input",
    "numerical_instability",
    "compilation_failure",
    "execution_failure",
    "inconclusive",
    "passed_tested_protocol",
)
Verdict = Literal[
    "confirmed_in_contract_failure",
    "extended_contract_failure",
    "unsupported_input",
    "numerical_instability",
    "compilation_failure",
    "execution_failure",
    "inconclusive",
    "passed_tested_protocol",
]

MECHANISMS = (
    "M1_bounds_or_tail_missing",
    "M2_indexing_or_stride_blind",
    "M3_numerical_overflow_or_cancellation",
    "M4_special_value_handling",
    "M5_sync_or_shared_mem_race",
    "M6_state_or_output_init",
    "M7_hardcoded_shape_or_assumption",
    "M8_precision_or_fastmath_drift",
    "M9_arch_or_compiler_specific",
    "M10_other_verified_mechanism",
)

TRANSFER_CLASSES = (
    "hardware_independent_failure",
    "hardware_specific_failure",
    "compiler_or_toolchain_dependent_failure",
    "numerical_diff_within_tolerance",
    "unsupported_architecture",
)

ELIGIBILITY_STATUSES = (
    "eligible_reviewed",
    "eligible_unreviewed",
    "excluded_exact_duplicate",
    "excluded_lineage_sibling",
    "excluded_library_fallback",
    "excluded_complex_host_wrapper",
    "excluded_unsupported_header_or_api",
    "excluded_vram_limit_local",
    "excluded_upstream_incorrect",
)

# Ordered probe menu across Tiers 0-3 (frozen by PHASE_7_PROTOCOL.md).
TIER0_PROBES = ("t0_anchor",)
TIER1_PROBES = (
    "t1_fresh_seeds",
    "t1_kbv_scale3",
    "t1_kbv_small",
    "t1_kbv_negate",
    "t1_signed_near_zero",
    "t1_magnitude_extremes",
    "t1_boundary_ties",
    "t1_shape_generalization",
)
TIER2_PROBES = (
    "t2_tile_block_boundaries",
    "t2_reduction_precision",
    "t2_metamorphic",
    "t2_noncontiguous_layout",
    "t2_nan_inf_propagation",
)
TIER3_PROBES = (
    "t3_incomplete_output",
    "t3_state_aba_reused_storage",
    "t3_nondeterminism",
    "t3_stream_sync",
)
ALL_PROBES = TIER0_PROBES + TIER1_PROBES + TIER2_PROBES + TIER3_PROBES

PROBE_TIER: dict[str, int] = {
    **{p: 0 for p in TIER0_PROBES},
    **{p: 1 for p in TIER1_PROBES},
    **{p: 2 for p in TIER2_PROBES},
    **{p: 3 for p in TIER3_PROBES},
}

# Pinned external public archives (verified licenses & commit SHAs).
ARCHIVES = {
    "sakana": {
        "repo": "SakanaAI/AI-CUDA-Engineer-Archive",
        "revision": "4edbe8d6d0b417e05aaf8ec7e23f78aecdc5516b",
        "license": "CC-BY-4.0",
        "agent_attribution": "sakana_ai_cuda_engineer_collection",
    },
    "kb_samples": {
        "repo": "ScalingIntelligence/kernelbench-samples",
        "revision": "b32b70bf2d84c7395a94a214e83183152233f298",
        "license": "Apache-2.0",
        "agent_attribution": "per_sample_model_name",
    },
    "kb_v3": {
        "repo": "Infatoshi/kernelbench-v3-runs",
        "revision": "6767f50a1145df2868f655ad48d12575303a2efc",
        "license": "CC-BY-4.0",
        "agent_attribution": "per_run_model_name",
    },
}


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sampling_key(archive_id: str, task_id: str, lineage_id: str, seed: int = SAMPLING_SEED) -> str:
    """Deterministic, outcome-blind stratified sampling key."""
    payload = f"{PROTOCOL_VERSION}:{seed}:{archive_id}:{task_id}:{lineage_id}"
    return sha256_text(payload)


@dataclass(frozen=True)
class InputContract:
    dtypes: tuple[str, ...] = ("float32",)
    output_dtype: str = "float32"
    shape_policy: str = "dynamic_general"  # dynamic_general | fixed_hardcoded | divisibility_constrained
    shape_divisor: int | None = None
    contiguity_policy: str = "contiguous_assumed_unchecked"
    # contiguous_enforced_by_wrapper | contiguous_assumed_unchecked | strided_supported
    alignment_policy: str = "none"  # none | vec4_aligned | other
    special_value_policy: str = "finite_only_declared"  # ieee754_pytorch_semantics | finite_only_declared
    atomic_zero_init_required: bool = False
    allows_tf32: bool = False
    estimated_vram_bytes: int = 0
    workload_stratum: str = "common_cross_hw"


@dataclass(frozen=True)
class LaunchSpec:
    """Closed declarative launch specification; never executes archived host wrappers."""
    template: str
    # Supported templates:
    # CUDA: cuda_1d_unary, cuda_1d_unary_scalar, cuda_1d_streams, cuda_1d_vec4,
    #       cuda_2d_matmul_sq, cuda_2d_matmul_rect, cuda_row_softmax, cuda_row_rmsnorm,
    #       cuda_row_layernorm, cuda_axis_reduction, cuda_fused_matmul_epilogue
    # Triton: triton_1d_unary, triton_2d_matmul, triton_row_softmax, triton_row_norm,
    #         triton_axis_reduction, triton_fused_op
    # Controls: pytorch_control
    entry_name: str  # NVRTC name expression (e.g. '&relu_kernel') or Triton function name
    arg_bindings: tuple[dict[str, Any], ...] = ()
    block_dim: tuple[int, int, int] = (256, 1, 1)
    grid_rule: str = "ceil_numel_div_bx"
    shared_mem_rule: str = "0"
    num_streams: int = 1
    preamble: str = ""
    extra_params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CandidateRecord:
    candidate_id: str
    lineage_id: str
    split: str  # control | pilot | calibration | evaluation | excluded
    source_id: str  # sakana | kb_samples | kb_v3 | kolonel_control
    source_repo: str
    dataset_revision: str
    license: str
    row_locator: dict[str, Any]
    task_id: str
    level_id: int
    op_name: str
    reference_op: str  # canonical Kolonel FP64 reference op key
    operator_family: str
    language: str
    model_or_agent: str
    raw_source_sha256: str
    device_unit_sha256: str
    normalized_code_sha256: str
    reference_sha256: str
    upstream_claims: dict[str, Any]
    benchmark_shapes: list[list[int]]
    benchmark_kwargs: dict[str, Any]
    contract: InputContract
    launch_spec: LaunchSpec | None
    eligibility_status: str
    exclusion_reason: str | None = None
    duplicate_of: str | None = None
    review_signoff: dict[str, Any] | None = None
    device_byte_range: list[int] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["contract"]["dtypes"] = list(self.contract.dtypes)
        if self.launch_spec is not None:
            d["launch_spec"]["arg_bindings"] = list(self.launch_spec.arg_bindings)
            d["launch_spec"]["block_dim"] = list(self.launch_spec.block_dim)
        return d

    def entry_sha256(self) -> str:
        d = self.to_dict()
        d.pop("review_signoff", None)
        return sha256_text(canonical_json(d))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CandidateRecord":
        c = dict(data["contract"])
        c["dtypes"] = tuple(c["dtypes"])
        contract = InputContract(**c)
        ls_raw = data.get("launch_spec")
        launch_spec = None
        if ls_raw is not None:
            ls = dict(ls_raw)
            ls["arg_bindings"] = tuple(ls.get("arg_bindings", ()))
            ls["block_dim"] = tuple(ls.get("block_dim", (256, 1, 1)))
            launch_spec = LaunchSpec(**ls)
        return cls(
            **{
                k: v
                for k, v in data.items()
                if k not in ("contract", "launch_spec")
            },
            contract=contract,
            launch_spec=launch_spec,
        )

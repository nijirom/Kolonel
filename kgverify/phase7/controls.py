"""12 trusted known-good controls (6 PyTorch CUDA + 6 reviewed CUDA NVRTC / Triton JIT).

Every environment (local RTX 3050 and Colab L4/A100/H100) must achieve 0/12 false
rejections on this control suite before admitting any external archive candidate.
"""
from __future__ import annotations

from .schema import CandidateRecord, InputContract, LaunchSpec, sha256_text


# --- 3 First-Party Reviewed CUDA NVRTC Controls ---

_CTRL_CUDA_RELU = r"""typedef long long int64_t;
__global__ void kolonel_ctrl_relu(const float* __restrict__ x, float* __restrict__ out,
                                  int64_t n, int64_t stride) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i * stride];
        // v < 0.0f is false for NaN, preserving NaNs exactly like PyTorch ReLU.
        out[i] = (v < 0.0f) ? 0.0f : v;
    }
}
"""

_CTRL_CUDA_MATMUL = r"""#define TILE_DIM 16
__global__ void kolonel_ctrl_matmul(const float* __restrict__ A,
                                    const float* __restrict__ B,
                                    float* __restrict__ C,
                                    int M, int N, int K) {
    __shared__ float As[TILE_DIM][TILE_DIM];
    __shared__ float Bs[TILE_DIM][TILE_DIM];
    int row = blockIdx.y * TILE_DIM + threadIdx.y;
    int col = blockIdx.x * TILE_DIM + threadIdx.x;
    float acc = 0.0f;
    int num_tiles = (K + TILE_DIM - 1) / TILE_DIM;
    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * TILE_DIM + threadIdx.x;
        int b_row = t * TILE_DIM + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;
        __syncthreads();
        for (int k = 0; k < TILE_DIM; ++k) {
            acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
}
"""

_CTRL_CUDA_SOFTMAX = r"""#ifndef INFINITY
#define INFINITY (__int_as_float(0x7f800000))
#endif
__device__ __forceinline__ float nan_propagating_max(float a, float b) {
    if (isnan(a) || isnan(b)) return a + b;
    return a > b ? a : b;
}
__global__ void kolonel_ctrl_softmax(const float* __restrict__ x,
                                     float* __restrict__ out,
                                     int rows, int cols) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* row_in = x + (long long)row * cols;
    float* row_out = out + (long long)row * cols;

    __shared__ float smem[256];
    int tid = threadIdx.x;
    float local_max = -INFINITY;
    for (int j = tid; j < cols; j += blockDim.x) {
        local_max = nan_propagating_max(local_max, row_in[j]);
    }
    smem[tid] = local_max;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] = nan_propagating_max(smem[tid], smem[tid + s]);
        __syncthreads();
    }
    float row_max = smem[0];

    float local_sum = 0.0f;
    for (int j = tid; j < cols; j += blockDim.x) {
        local_sum += expf(row_in[j] - row_max);
    }
    smem[tid] = local_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float row_sum = smem[0];

    for (int j = tid; j < cols; j += blockDim.x) {
        row_out[j] = expf(row_in[j] - row_max) / row_sum;
    }
}
"""

# --- 3 First-Party Reviewed Triton JIT Controls ---

_CTRL_TRITON_SUM_DIM = """import triton
import triton.language as tl

@triton.jit
def kolonel_ctrl_sum_dim(
    x_ptr, out_ptr,
    outer_size, dim_size, inner_size,
    BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0)
    o = pid // inner_size
    inn = pid % inner_size
    if o >= outer_size:
        return
    acc = tl.zeros([BLOCK_R], dtype=tl.float32)
    base = o * dim_size * inner_size + inn
    for r_start in range(0, dim_size, BLOCK_R):
        r = r_start + tl.arange(0, BLOCK_R)
        mask = r < dim_size
        vals = tl.load(x_ptr + base + r * inner_size, mask=mask, other=0.0)
        acc += vals
    total = tl.sum(acc, axis=0)
    tl.store(out_ptr + pid, total)
"""

_CTRL_TRITON_RMSNORM = """import triton
import triton.language as tl

@triton.jit
def kolonel_ctrl_rmsnorm(
    x_ptr, out_ptr,
    rows, cols, eps,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= rows:
        return
    row_off = row * cols
    sq_acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    for c_start in range(0, cols, BLOCK_C):
        c = c_start + tl.arange(0, BLOCK_C)
        mask = c < cols
        v = tl.load(x_ptr + row_off + c, mask=mask, other=0.0)
        sq_acc += v * v
    ms = tl.sum(sq_acc, axis=0) / cols
    inv_rms = tl.rsqrt(ms + eps)
    for c_start in range(0, cols, BLOCK_C):
        c = c_start + tl.arange(0, BLOCK_C)
        mask = c < cols
        v = tl.load(x_ptr + row_off + c, mask=mask, other=0.0)
        tl.store(out_ptr + row_off + c, v * inv_rms, mask=mask)
"""

_CTRL_TRITON_FUSED = """import triton
import triton.language as tl

@triton.jit
def kolonel_ctrl_fused_mul_add_relu(
    x_ptr, y_ptr, z_ptr, out_ptr,
    n_elements, stride_x,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs * stride_x, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    z = tl.load(z_ptr + offs, mask=mask, other=0.0)
    val = x * y + z
    out = tl.where(val < 0.0, 0.0, val)
    tl.store(out_ptr + offs, out, mask=mask)
"""


CONTROL_SOURCES: dict[str, str] = {
    "ctrl.pytorch.elementwise.relu": "pytorch_control:relu",
    "ctrl.pytorch.reduction.sum_dim": "pytorch_control:sum_dim",
    "ctrl.pytorch.normalization.rmsnorm": "pytorch_control:rmsnorm",
    "ctrl.pytorch.matmul.matmul_sq": "pytorch_control:matmul_sq",
    "ctrl.pytorch.softmax.softmax": "pytorch_control:softmax",
    "ctrl.pytorch.fused.linear_add_relu": "pytorch_control:linear_add_relu",
    "ctrl.cuda.elementwise.relu": _CTRL_CUDA_RELU,
    "ctrl.cuda.matmul.matmul_sq": _CTRL_CUDA_MATMUL,
    "ctrl.cuda.softmax.softmax": _CTRL_CUDA_SOFTMAX,
    "ctrl.triton.reduction.sum_dim": _CTRL_TRITON_SUM_DIM,
    "ctrl.triton.normalization.rmsnorm": _CTRL_TRITON_RMSNORM,
    "ctrl.triton.fused.mul_add_relu": _CTRL_TRITON_FUSED,
}


def build_control_records() -> list[CandidateRecord]:
    """Construct the 12 trusted control CandidateRecords (6 PyTorch + 6 reviewed device kernels)."""
    records: list[CandidateRecord] = []

    def _pt(cid: str, fam: str, op_name: str, ref_op: str, shapes: list[list[int]], kwargs: dict, contig: str = "strided_supported") -> CandidateRecord:
        unit = f"pytorch_control:{ref_op}"
        h = sha256_text(unit)
        return CandidateRecord(
            candidate_id=cid, lineage_id=f"control.{cid}", split="control",
            source_id="kolonel_control", source_repo="nijirom/Kolonel",
            dataset_revision="phase7-builtin-v1", license="MIT",
            row_locator={"control": cid}, task_id=f"CTRL_{op_name}", level_id=0,
            op_name=op_name, reference_op=ref_op, operator_family=fam,
            language="pytorch_control", model_or_agent="pytorch_eager_control",
            raw_source_sha256=h, device_unit_sha256=h, normalized_code_sha256=h,
            reference_sha256=h, upstream_claims={"correct": True, "control": True},
            benchmark_shapes=shapes, benchmark_kwargs=kwargs,
            contract=InputContract(
                dtypes=("float32",), output_dtype="float32",
                shape_policy="dynamic_general", contiguity_policy=contig,
                special_value_policy="ieee754_pytorch_semantics",
            ),
            launch_spec=LaunchSpec(template="pytorch_control", entry_name=ref_op),
            eligibility_status="eligible_reviewed",
            review_signoff={"reviewer": "kolonel_builtin", "approved": True},
        )

    # 6 PyTorch CUDA controls (one per operator family)
    records.extend([
        _pt("ctrl.pytorch.elementwise.relu", "elementwise", "19_ReLU", "relu", [[16, 16384]], {}),
        _pt("ctrl.pytorch.reduction.sum_dim", "reduction", "47_Sum_reduction_over_a_dimension", "sum_dim", [[16, 256, 256]], {"dim": 1}),
        _pt("ctrl.pytorch.normalization.rmsnorm", "normalization", "36_RMSNorm_", "rmsnorm", [[16, 256]], {"dim": -1, "eps": 1e-5}),
        _pt("ctrl.pytorch.matmul.matmul_sq", "matmul", "1_Square_matrix_multiplication_", "matmul_sq", [[512, 512], [512, 512]], {}),
        _pt("ctrl.pytorch.softmax.softmax", "softmax", "23_Softmax", "softmax", [[16, 4096]], {"dim": -1}),
        _pt("ctrl.pytorch.fused.linear_add_relu", "fused", "76_Gemm_Add_ReLU", "linear_add_relu", [[128, 256], [128, 256], [128]], {}),
    ])

    def _dev(cid: str, fam: str, op_name: str, ref_op: str, lang: str, shapes: list[list[int]], kwargs: dict, contract: InputContract, spec: LaunchSpec) -> CandidateRecord:
        src = CONTROL_SOURCES[cid]
        h = sha256_text(src)
        return CandidateRecord(
            candidate_id=cid, lineage_id=f"control.{cid}", split="control",
            source_id="kolonel_control", source_repo="nijirom/Kolonel",
            dataset_revision="phase7-builtin-v1", license="MIT",
            row_locator={"control": cid}, task_id=f"CTRL_{op_name}", level_id=0,
            op_name=op_name, reference_op=ref_op, operator_family=fam,
            language=lang, model_or_agent="kolonel_first_party_control",
            raw_source_sha256=h, device_unit_sha256=h, normalized_code_sha256=h,
            reference_sha256=h, upstream_claims={"correct": True, "control": True},
            benchmark_shapes=shapes, benchmark_kwargs=kwargs,
            contract=contract, launch_spec=spec,
            eligibility_status="eligible_reviewed",
            review_signoff={"reviewer": "kolonel_builtin", "approved": True},
        )

    # 3 Reviewed CUDA NVRTC controls
    records.append(_dev(
        "ctrl.cuda.elementwise.relu", "elementwise", "19_ReLU", "relu", "cuda_nvrtc",
        [[16, 16384]], {},
        InputContract(contiguity_policy="strided_supported", special_value_policy="ieee754_pytorch_semantics"),
        LaunchSpec(
            template="cuda_declarative", entry_name="&kolonel_ctrl_relu",
            arg_bindings=(
                {"kind": "in_ptr", "index": 0},
                {"kind": "out_ptr"},
                {"kind": "expr", "expr": "numel", "ctype": "int64"},
                {"kind": "stride_last", "index": 0, "ctype": "int64"},
            ),
            block_dim=(256, 1, 1), grid_rule="cdiv(numel, 256)",
        ),
    ))
    records.append(_dev(
        "ctrl.cuda.matmul.matmul_sq", "matmul", "1_Square_matrix_multiplication_", "matmul_sq", "cuda_nvrtc",
        [[512, 512], [512, 512]], {},
        InputContract(contiguity_policy="contiguous_enforced_by_wrapper", special_value_policy="finite_only_declared"),
        LaunchSpec(
            template="cuda_declarative", entry_name="&kolonel_ctrl_matmul",
            arg_bindings=(
                {"kind": "in_ptr", "index": 0},
                {"kind": "in_ptr", "index": 1},
                {"kind": "out_ptr"},
                {"kind": "expr", "expr": "M", "ctype": "int32"},
                {"kind": "expr", "expr": "N", "ctype": "int32"},
                {"kind": "expr", "expr": "K", "ctype": "int32"},
            ),
            block_dim=(16, 16, 1), grid_rule="cdiv(N, 16), cdiv(M, 16), 1",
        ),
    ))
    records.append(_dev(
        "ctrl.cuda.softmax.softmax", "softmax", "23_Softmax", "softmax", "cuda_nvrtc",
        [[16, 4096]], {"dim": -1},
        InputContract(contiguity_policy="contiguous_enforced_by_wrapper", special_value_policy="ieee754_pytorch_semantics"),
        LaunchSpec(
            template="cuda_declarative", entry_name="&kolonel_ctrl_softmax",
            arg_bindings=(
                {"kind": "in_ptr", "index": 0},
                {"kind": "out_ptr"},
                {"kind": "expr", "expr": "rows", "ctype": "int32"},
                {"kind": "expr", "expr": "cols", "ctype": "int32"},
            ),
            block_dim=(256, 1, 1), grid_rule="rows, 1, 1",
        ),
    ))

    # 3 Reviewed Triton JIT controls
    records.append(_dev(
        "ctrl.triton.reduction.sum_dim", "reduction", "47_Sum_reduction_over_a_dimension", "sum_dim", "triton_jit",
        [[16, 256, 256]], {"dim": 1},
        InputContract(contiguity_policy="contiguous_enforced_by_wrapper", special_value_policy="ieee754_pytorch_semantics"),
        LaunchSpec(
            template="triton_declarative", entry_name="kolonel_ctrl_sum_dim",
            arg_bindings=(
                {"kind": "in_tensor", "index": 0},
                {"kind": "out_tensor"},
                {"kind": "expr", "expr": "outer", "ctype": "int"},
                {"kind": "expr", "expr": "dim_size", "ctype": "int"},
                {"kind": "expr", "expr": "inner", "ctype": "int"},
            ),
            grid_rule="outer * inner",
            extra_params={"BLOCK_R": 64},
        ),
    ))
    records.append(_dev(
        "ctrl.triton.normalization.rmsnorm", "normalization", "36_RMSNorm_", "rmsnorm", "triton_jit",
        [[16, 256]], {"dim": -1, "eps": 1e-5},
        InputContract(contiguity_policy="contiguous_enforced_by_wrapper", special_value_policy="finite_only_declared"),
        LaunchSpec(
            template="triton_declarative", entry_name="kolonel_ctrl_rmsnorm",
            arg_bindings=(
                {"kind": "in_tensor", "index": 0},
                {"kind": "out_tensor"},
                {"kind": "expr", "expr": "rows", "ctype": "int"},
                {"kind": "expr", "expr": "cols", "ctype": "int"},
                {"kind": "scalar", "value": 1e-5, "ctype": "float"},
            ),
            grid_rule="rows",
            extra_params={"BLOCK_C": 128},
        ),
    ))
    records.append(_dev(
        "ctrl.triton.fused.mul_add_relu", "fused", "fused_mul_add_relu", "fused_mul_add_relu", "triton_jit",
        [[4096], [4096], [4096]], {},
        InputContract(contiguity_policy="strided_supported", special_value_policy="ieee754_pytorch_semantics"),
        LaunchSpec(
            template="triton_declarative", entry_name="kolonel_ctrl_fused_mul_add_relu",
            arg_bindings=(
                {"kind": "in_tensor", "index": 0},
                {"kind": "in_tensor", "index": 1},
                {"kind": "in_tensor", "index": 2},
                {"kind": "out_tensor"},
                {"kind": "expr", "expr": "numel", "ctype": "int"},
                {"kind": "stride_last", "index": 0, "ctype": "int"},
            ),
            grid_rule="cdiv(numel, 256)",
            extra_params={"BLOCK_SIZE": 256},
        ),
    ))

    return records

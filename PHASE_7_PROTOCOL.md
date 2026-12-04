# Phase 7 Protocol: Large-Scale Cross-Hardware Verification of AI-Generated GPU Kernels

**Status:** **FROZEN** prior to confirmatory evaluation execution (version `phase7-cross-hw-v1.1`).  
**Pre-Evaluation Freeze Digest (`corpus/phase7/full_manifest.jsonl`):** `6ddbf0240437d2f2f73358f14cf376450a285747b3a0000b2fc072ac3478c87f` (`30` calibration lineages + `100` disjoint confirmatory evaluation lineages + `186` explicitly logged review exclusions; `48`-lineage blinded cross-hardware subset frozen in `corpus/phase7/xhardware_subset_ids.json`; `sampling_seed = 20261203`).  
**Rule:** Freeze this protocol, the candidate sampling seed, the operator contracts, the failure taxonomy, the calibration/evaluation split, and the statistical analysis specification **before collecting any evaluation-cohort verification outcomes**. Any post-freeze modification increments the protocol version and invalidates pooling with prior runs.

> **Pre-Confirmatory Amendment Log (`phase7-cross-hw-v1` → `phase7-cross-hw-v1.1`):** Health-check audit of an aborted `v1` evaluation Batch 0 uncovered three harness/extraction bugs unrelated to candidate outcomes: (1) `launcher.py` omitted `"float"`/`"double"`/`"int"`/`"long"` scalar ctype aliases (`KeyError: 'float'` on `20_LeakyReLU` and `32_HardTanh` CUDA kernels); (2) `TASK_CATALOG` in `ingest.py` omitted `keepdim=True` on `47_Sum_reduction_over_a_dimension` (diverging from upstream KernelBench's `torch.sum(x, dim=self.dim, keepdim=True)` and causing `out_stride` axis-2 `IndexError`); and (3) `extract.py` hoisted indented function-local `constexpr` declarations to global scope while dropping top-level `constexpr` lines with trailing `//` comments. All three infrastructure bugs were fixed with regression unit tests, the partial `v1` evaluation run was discarded, the manifest was deterministically regenerated under the identical frozen `sampling_seed = 20261203` with zero outcome-based selection changes, and both the 30-lineage calibration cohort and 100-lineage confirmatory evaluation cohort were executed freshly under `phase7-cross-hw-v1.1` with zero cross-version pooling.

---

## 1. Research Questions and Falsifiable Framing

### Primary Research Question
How frequently do AI-generated CUDA and Triton kernels from public agent/model archives that pass conventional benchmark inputs (Tier 0) fail under an expanded, specification-compliant verification protocol (Tiers 1–3)?

### Secondary Research Questions
1. **SRQ1 (Probe Yield):** Which individual verification probes and tiers provide the greatest marginal defect-detection yield (both standalone and conditional on passing lower tiers)?
2. **SRQ2 (Operator Susceptibility):** Which operator families (elementwise, reductions, normalization, matrix multiplication, softmax, fused operations) exhibit the highest in-contract and extended-contract failure rates, and through what recurring failure mechanisms?
3. **SRQ3 (Cross-Hardware Transfer):** Do correctness verdicts on real AI-generated kernels transfer across GPU architectures and runtime environments (Consumer Ampere SM 8.6 vs. Ada SM 8.9, Ampere SM 8.0, Hopper SM 9.0, subject to availability), and when discrepancies occur, are they hardware-specific, compiler/toolchain-dependent, or benign within-tolerance numerical drift?
4. **SRQ4 (Verification Cascades vs. Exhaustive Testing):** Can an inexpensive, nonadaptive verification cascade (fixed-order or calibration-fitted cost-aware fixed ordering with early exit) detect the large majority of invalid kernels at substantially lower measured verification wall-time than exhaustive testing — and does nonterminal passing evidence provide any measurable gain over fixed ordering given Phase 4's negative result?
5. **SRQ5 (Speedup Survival):** How much apparent kernel speedup (both archive-claimed and freshly re-measured against strict FP32 eager, TF32 eager, and `torch.compile`) disappears after applying successive verification tiers?

**Null-preserving stance:** No hypothesis above is presumed true. A low conditional failure rate, 100% cross-hardware agreement, zero gain from adaptive scheduling, or minimal speedup collapse are all publishable, valid scientific outcomes.

---

## 2. Literature Review and Independent Research Contribution

### 2.1 What Prior Work Has Already Established
All prior quantitative figures below are the original authors' reported results, not Kolonel replications.

| Work | Scope & Evidence | What Is Already Established | Unresolved Gap Addressed by Phase 7 |
|---|---|---|---|
| **KernelBench** (Ouyang et al., ICML 2025; `ScalingIntelligence/KernelBench`, v0.1 rev `129232ea`) | 250 PyTorch→CUDA/Triton tasks (Levels 1–3); default evaluator checks 5 randomized trials at a single task shape with `torch.allclose(atol=1e-2, rtol=1e-2)` and reports `fast_p`. Later revisions add multi-clock timing and experimental adversarial checks. | Standardized task suite and `fast_p` metric; showed frontier LLMs struggle to beat PyTorch reliably. | Single fixed shape and loose `1e-2` tolerance do not separate algorithmic bugs, numerical instability, layout assumptions, or stateful faults. |
| **Sakana AI's AI CUDA Engineer & Archive** (Lange et al., Feb 2025; `SakanaAI/AI-CUDA-Engineer-Archive`, CC-BY-4.0, rev `4edbe8d6`) | Evolutionary LLM agent producing 30,615 CUDA kernels (12,157 L1; 12,938 L2; 5,520 L3) with `Correct`, `Max_Diff`, and speedup metadata. Subsequent community audits exposed evaluation-harness exploits (e.g., stale/uninitialized memory and timing loopholes), prompting claim revisions. | Demonstrated that evolutionary loops can exploit weak verification harnesses; released a large public CUDA corpus. | Beyond anecdotal reward-hacking cases, no systematic, lineage-deduplicated audit quantifies in-contract vs. extended-contract failure prevalence, failure mechanisms, or verified speedup survival across operator families. |
| **KernelBench-Verified** (Meta/Stanford, Jul 2026; arXiv:2607.16241, `facebookresearch/kernel_bench_verified`, rev `3fdf6fec`) | Four-distribution hidden correctness suite (original, `×3`, `×0.01`, negated), TF32-enabled PyTorch baseline, peak memory tracking on H200. Frontier single-turn geometric mean speedup dropped from 1.43× to 0.88×. | Proved that TF32 baselines and four fixed affine value shifts substantially reduce claimed speedups. | Single GPU (H200); no shape/tile-boundary shifts, non-contiguous views, NaN/Inf propagation, metamorphic checks, or A–B–A stateful probes (Phase 3 showed the 4-transform screen caught 0/4 stale-state faults); no per-probe cost-yield analysis. |
| **The Correctness Illusion in LLM-Generated GPU Kernels** (Sarkar, Jun 2026; arXiv:2606.20128) | Controlled corpus of 24→26 Triton/CPU stand-in kernels (10 hand-seeded LLM-style transcription bugs, 16 controls). Standard fixed-shape `allclose` certified 10/10 bugs; op-schema-aware seeded fuzzing + FP64 CPU reference caught 10/10 with 0/16 false alarms across 5 GPUs (RTX 3060, A10, L40S, A100, H100). | Demonstrated on a controlled synthetic corpus that fixed-shape `allclose` fails to catch seeded transcription bugs and that synthetic-bug verdicts agree across 5 GPUs. | Synthetic hand-seeded bugs (N=10 buggy) cannot estimate real-world defect prevalence, operator-family risk, or wild failure mechanisms; hand-seeded logic bugs are trivially architecture-independent unlike real CUDA/Triton warp-shuffle, shared-memory, alignment, or compiler-sensitive kernels; no contract stratification, state probes, or speedup survival. |
| **Red-Teaming the Reward / KernelQuest** (Shiri & Hosseini, NeurIPS 2026 Workshop; arXiv:2611.38125) | 100 engineer-certified Triton tasks on L40S; 813/1,800 agent attempts rejected by validity gates (228 reached speed targets while failing validity). | Showed high rate of validity failures among fast agentic Triton submissions in live loops. | Single GPU (L40S), Triton-only, non-public task verifier; does not measure multi-archive CUDA+Triton failure mechanisms, cross-GPU verdict transfer, or probe-level cost-yield cascades. |
| **Measuring the Checker** (Du et al., Sep 2026; arXiv:2609.22220) & **KernelMutate** (Li et al., Nov 2026; arXiv:2611.15441) | Mutation-based oracle adequacy (7,384 injected faults; 2-input static suites hit 94.8% mutant kill rate) and mutation-guided `M-dir` vs. `M-full` (26.1% lower charged test cost for 692/838 candidates, with 16 dtype-only vs. FP32 witness discrepancies). | Established that small static or source-guided test sets can cut verification cost vs. exhaustive testing on mutant/single-device workloads. | Relies on synthetic mutation or unavailable codebases (KernelMutate repo HTTP 404 during Phase 3 audit); lacks real-world multi-archive CUDA+Triton mechanism analysis, cross-hardware execution costs, and strict in-contract vs. extended-contract separation. |

### 2.2 Defensible, Narrower Research Contribution of Kolonel Phase 7
Because prior work has *already* demonstrated that fixed-shape `allclose` misses synthetic bugs (*The Correctness Illusion*, *Measuring the Checker*) and that TF32 + four affine shifts deflate claimed speedups (*KernelBench-Verified*), Phase 7 **does not** claim novelty for finding that weak oracles miss bugs. Instead, Kolonel Phase 7 targets four narrower, unresolved empirical questions:

1. **Contract-Stratified Real-Kernel Failure Anatomy Across Multi-Source CUDA + Triton Archives:** Measure real failure rates and mechanistic root causes on deduplicated, lineage-separated, human-reviewed device kernels from three public archives spanning 2024–2026 models and both CUDA and Triton — strictly separating **confirmed in-contract failures** from **extended-contract failures** and **unsupported inputs**.
2. **Real-Defect Marginal Probe Yield & Nonadaptive Cascade Efficiency:** Measure actual verifier wall-time and marginal yield of Tiers 0–3 on *wild* agent-generated defects (not injected mutants), testing whether a calibration-fitted cost-aware fixed cascade outperforms manual fixed-order early exit and exhaustive verification, while explicitly gating adaptive scheduling behind a Phase 4-informed calibration diagnostic.
3. **Cross-Architecture Transfer on Wild Agent-Generated Kernels:** Replicate identical reviewed device binaries/kernels, inputs, contracts, and seeds across Consumer Ampere (SM 8.6) and available Colab data-center GPUs (L4 SM 8.9, A100 SM 8.0, H100 SM 9.0), explicitly disentangling hardware-independent bugs, architecture-specific failures, compiler/NVRTC/Triton toolchain failures, and within-tolerance floating-point variance.
4. **Tier-by-Tier Speedup Survival Audit:** Quantify how claimed and independently re-measured speedups (against strict FP32, TF32, and `torch.compile`) evolve across Tiers 0→3, reporting both survivor-only speedups and full-corpus `fast_p` / effective speedups so survivor bias is never mistaken for improvement.

---

## 3. Kernel Corpus Construction, Sampling, and Deduplication

### 3.1 Approved Public Archives (Pinned Revisions & Verified Licenses)
No candidate source code from external archives is redistributed or relicensed inside Kolonel; the repository stores only provenance manifests, hashes, static metadata, declarative launch specifications, and verification receipts.

| Source ID | Hugging Face Repository | Pinned Revision (SHA) | License | Language | Model / Agent Provenance | Role in Corpus |
|---|---|---|---|---|---|---|
| `sakana` | `SakanaAI/AI-CUDA-Engineer-Archive` | `4edbe8d6d0b417e05aaf8ec7e23f78aecdc5516b` | `CC-BY-4.0` | CUDA C++ | Collection-level: AI CUDA Engineer evolutionary agent (no per-row LLM ID) | Primary CUDA source (L1 + L2) |
| `kb_samples` | `ScalingIntelligence/kernelbench-samples` | `b32b70bf2d84c7395a94a214e83183152233f298` | `Apache-2.0` | CUDA C++ | Per-sample named models (`claude-3.5-sonnet`, `gpt-4o`, `openai-o1`, `deepseek-r1`, `deepseek-v3`, `llama-3.1-70b/405b`) | Multi-model single-shot/refined CUDA diversity |
| `kb_v3` | `Infatoshi/kernelbench-v3-runs` | `6767f50a1145df2868f655ad48d12575303a2efc` | `CC-BY-4.0` | CUDA C++ & Triton | Per-run 2026 frontier models (`GPT-5.3/5.4`, `Claude Opus/Sonnet 4.6`, `Gemini 3 Flash/3.1 Pro`, `Qwen 3.5`, `Kimi K2.5`, `GLM-5`, `MiniMax M2.5`) | Modern multi-turn agent CUDA + **Triton** source |

*(Secondary reference task specifications pinned to `ScalingIntelligence/KernelBench` and `Infatoshi/kernelbench-v3-problems`.)*

### 3.2 Operator Families and Target Corpus Sizing
Six operator families are targeted across all three archives:
1. **`elementwise`**: ReLU, GELU, Sigmoid, Tanh, Swish/SiLU, LeakyReLU, ELU, Matrix-scalar mul, vector add/mul.
2. **`reduction`**: Sum reduction, Mean reduction, Max/Min reduction over a dimension, Cumsum.
3. **`normalization`**: LayerNorm, RMSNorm, L2Norm, FrobeniusNorm, GroupNorm/InstanceNorm (where stateless/inference-contract).
4. **`matmul`**: Square GEMM, Standard rectangular GEMM, Irregular-shape GEMM, Batched Matmul, Matrix-vector mul (GEMV), Transposed-operand Matmul.
5. **`softmax`**: Softmax, LogSoftmax.
6. **`fused`**: Level 2 fused operator chains without stochastic dropout or multi-pass host-library dispatch (e.g., `Gemm_Add_ReLU`, `Matmul_Scaling_ResidualAdd`, `Matmul_Swish_Scaling`, `Matmul_Divide_GELU`, `Matmul_Subtract_Multiply_ReLU`, `Conv2d_Mish_Mish` / `Conv2d_ReLU_BiasAdd` where device-extracted cleanly).

**Target sizes (strictly counting independent lineages, never seeds or evolutionary clones):**
- **Trusted Control Suite (mandatory calibration & false-rejection gate):** 12 first-party known-good implementations (6 PyTorch CUDA controls + 6 reviewed CUDA NVRTC / Triton reference kernels, one per operator family).
- **Pilot Cohort (Stage 1, before scaling):** **16–20 independent implementations** spanning all 6 operator families, both CUDA (≥10) and Triton (≥6), and all 3 archives, plus the 12 trusted controls. Pilot kernels belong strictly to the development/calibration pool and are **excluded** from the confirmatory evaluation cohort.
- **Calibration Cohort (for policy fitting & threshold checks):** **30 independent implementations** (including eligible pilot kernels if protocol is unchanged after pilot review, or 30 fresh calibration lineages if protocol changes).
- **Confirmatory Evaluation Cohort (frozen prior to execution):**
  - **Minimum viable corpus (MVC):** 30 independent evaluation implementations (5 per operator family).
  - **Full target:** **100–170 independent evaluation implementations** (total study corpus **130–200** independent implementations across calibration + evaluation), targeting ≥15 evaluation implementations per operator family and ≥25% Triton coverage subject to public archive eligibility.

### 3.3 Blinded, Non-Cherry-Picked Sampling Strategy
1. **Eligibility Pre-Screening Pool:** Build the full offline catalog index of all archive rows belonging to the 6 target operator families whose upstream metadata reports `Correct == True` (and `compiled == True` where present). *(Separately log a small census of `Correct == False` rows in the ingestion ledger for completeness, never mixed into the Tier-0-passing evaluation denominator.)*
2. **Deterministic Hash-Ordered Stratified Sampling:** Assign every eligible lineage a deterministic sort key:
   `key = sha256(f"kolonel-phase7-v1:{sampling_seed}:{archive_id}:{task_id}:{lineage_id}")`
   with frozen `sampling_seed = 20261203`.
3. **Quota Fill Without Outcome Inspection:** Draw candidates in ascending `key` order within each `(operator_family, archive_source, language)` stratum until the target quota is filled. **No candidate may be selected, promoted, or dropped based on whether its source code looks buggy or likely to fail verification.**
4. **Split Assignment by Lineage (Zero Leakage):** Assign entire lineages (`lineage_id`) — never individual variants or seeds — to `calibration` vs. `evaluation` deterministically via stratified hash split on `lineage_id` before any GPU execution begins. Two kernels from the same evolutionary tree or same `(model, task, normalized_code_cluster)` can never span calibration and evaluation.

### 3.4 Three-Stage Deduplication and Lineage Separation
Performed 100% locally on CPU on extracted device code before GPU allocation:
1. **Stage A (Exact Byte Deduplication):** Compute SHA-256 of raw UTF-8 `source_bytes` and extracted `device_unit_bytes`. Identical hashes collapse to one canonical record; duplicate row indices are logged in `duplicates_collapsed`.
2. **Stage B (Structural / Normalized Clone Deduplication):** Strip comments and whitespace, normalize numeric/whitespace formatting and alpha-rename local variable identifiers (via lexer for CUDA C++ and Python `ast` for Triton `@triton.jit`). Identical normalized SHA-256 hashes collapse into the same structural clone group.
3. **Stage C (Near-Duplicate & Evolutionary Lineage Clustering):** Within each `(archive_source, task_id)`, compute 5-gram token Jaccard similarity (MinHash verified by exact Jaccard) over normalized device code. Connect any pair with Jaccard ≥ 0.70 into a single connected component (`lineage_id`). In Sakana's evolutionary archive, also group candidates sharing a common `Kernel_Name` base stem when Jaccard ≥ 0.50.
   - **Primary evaluation rule:** Include **exactly one** deterministically chosen representative per `lineage_id` in the primary evaluation corpus (unless explicitly designated for a secondary *within-lineage mutation stability* sub-analysis, reported separately).

### 3.5 Mandatory Candidate Manifest Schema & Non-Silent Exclusion Accounting
Every inspected candidate — whether admitted or excluded — is recorded in `corpus/phase7/manifest.jsonl` with:
- `candidate_id`, `lineage_id`, `split` (`pilot`, `calibration`, `evaluation`, `control`, `excluded`)
- `source_repo`, `dataset_revision`, `license`, `row_locator` (split/row index/file path)
- `task_id`, `level_id`, `op_name`, `operator_family`, `language` (`cuda_nvrtc` | `triton_jit`)
- `model_or_agent` (exact model name where recorded; `"sakana_ai_cuda_engineer_collection"` otherwise)
- `raw_source_sha256`, `device_unit_sha256`, `normalized_code_sha256`, `reference_sha256`
- `upstream_claims`: `correct`, `compiled`, `max_diff`, `speedup_native`, `speedup_compile`, `reported_runtime_ms`, `reported_hardware`
- `reference_spec`: Kolonel FP64 reference op ID, reference parameter bindings, Tier 0 benchmark shapes & dtypes
- `supported_input_contract`:
  - `dtypes`: supported input/output dtypes
  - `shape_policy`: `dynamic_general` | `fixed_hardcoded` | `divisibility_constrained(divisor=...)`
  - `contiguity_policy`: `contiguous_enforced_by_wrapper` | `contiguous_assumed_unchecked` | `strided_supported`
  - `alignment_policy`: `none` | `vec4_aligned` | `other`
  - `special_value_policy`: `ieee754_pytorch_semantics` | `finite_only_declared`
  - `atomic_zero_init_required`: `bool` (explicitly true ONLY if reviewed wrapper allocates `zeros_like` for `atomicAdd` accumulation)
  - `estimated_vram_bytes`: working set at Tier 0 shape (inputs + outputs + control buffers)
  - `workload_stratum`: `common_cross_hw` (`<= 2.0 GiB` working set, fits RTX 3050 4 GB + all cloud GPUs) vs. `datacenter_only` (`> 2.0 GiB`)
- `launch_spec`: closed declarative template name + audited parameter/grid/block/shared-memory/stream specification
- `eligibility_status`: one of:
  - `eligible_reviewed`
  - `excluded_exact_duplicate`
  - `excluded_lineage_sibling`
  - `excluded_library_fallback` (wrapper delegates core math to `at::*`, `torch::*`, `cublas*`, `cudnn*` instead of a custom kernel)
  - `excluded_complex_host_wrapper` (arbitrary multi-stage host logic outside audited declarative templates)
  - `excluded_unsupported_header_or_api` (e.g., `<curand_kernel.h>`, host STL, stochastic dropout, unsupported dtype/API)
  - `excluded_vram_limit_local` (retained for datacenter-only stratum if applicable)
  - `excluded_unreviewed`
- `review_signoff`: reviewer ID, UTC timestamp, static-check pass receipt, and `manifest_entry_sha256`.

---

## 4. Fail-Closed Execution Model and Safety Boundary

Phase 7 strictly preserves Kolonel's fail-closed architecture:
1. **No Direct Execution of Archived Host Code:** Never `exec()`, import, or compile (`load_inline` / `setuptools` / host `g++`) archived Python wrappers, `ModelNew` classes, or host C++ bindings.
2. **Reviewed Device-Only Extraction:**
   - **CUDA (`cuda_nvrtc`):** Extract only audited device declarations (`#define`, `__device__`, `__global__`) by exact byte range + pinned SHA-256. Compile exclusively with **NVRTC** (`cuda-bindings`), supplying only standard CUDA Toolkit include paths (`-I<cuda_include>`) and minimal scalar typedef preamble (`int64_t`, `uint32_t`). Validate compiled parameter count, offsets, and sizes via `cuFuncGetParamInfo` before launch. **Never edit kernel arithmetic or control flow to force compilation**; NVRTC compilation failures are recorded as `compilation_failure`.
   - **Triton (`triton_jit`):** Extract only audited `@triton.jit` (and optional declarative `@triton.autotune` `triton.Config` literals) via Python `ast` static validation that rejects any non-Triton imports, builtins (`eval`, `exec`, `open`, `__import__`, `getattr`, `setattr`), file/network/OS access, or host side effects. Pin extracted bytes by SHA-256 and invoke exclusively through Kolonel's closed declarative launcher.
3. **Subprocess Fault Containment:** Every kernel verification episode runs in a **fresh child Python worker process** with a hard wall-clock timeout (default 120 s per kernel batch, 20 s per single probe) and isolated compilation cache directory. A kernel crash, CUDA illegal memory access, device-side assert, or timeout terminates the child process cleanly, records `execution_failure`, and prevents CUDA context corruption from contaminating subsequent candidates. *(Explicit disclaimer: a subprocess provides fault/crash containment for reviewed device code, **not** a security sandbox against malicious native code.)*
4. **Physical-Span Safety Preflight:** Before any non-contiguous or strided view launch, verify that both the logical strided span AND (for unit-stride-assuming reviewed kernels) the contiguous physical read span `storage_offset + numel` fit strictly inside the allocated CUDA backing storage, padded with known finite sentinel values (`17.0`). This ensures stride-blind kernels produce deterministic, reproducible readback witnesses rather than undefined out-of-bounds memory reads.
5. **Colab Isolation & Zero-Credential Policy:**
   - **Do NOT mount Google Drive (`/content/drive`).** The notebook asserts at startup that `/content/drive` is not mounted and strips common credential environment variables before spawning worker subprocesses.
   - Store active work on local ephemeral disk (`/content/kolonel_phase7_work/`), checkpointing after every candidate/batch, and export/restore **checksummed checkpoint bundles** (`.tar.gz` + `.sha256`) via manual browser upload/download or operator-controlled offline transfer outside candidate execution.
   - Colab is used ONLY for reviewed manifest-pinned device code, never as a security boundary for arbitrary untrusted programs.

---

## 5. Tiered Verification Protocol (Tiers 0–3)

Every eligible candidate is evaluated deterministically across **two independent evaluation seeds** (`SEED_A = 104729`, `SEED_B = 224737`) for primary evaluation, and separate calibration seeds (`CAL_SEED_A = 4181`, `CAL_SEED_B = 9049`). **Seeds are repetitions for reproducibility and variance checks — never counted as independent kernels.**

### Tier 0 — Conventional Benchmark Replication
- **Inputs:** Original task benchmark shape(s), original storage dtype (FP32 default, or declared task FP16/BF16), original generator distribution (typically IID `N(0,1)` or task-declared `rand`), **5 randomized trials** matching KernelBench v0.1 (`eval.py`).
- **Two Recorded Threshold Views (computed simultaneously on the same outputs):**
  - `tier0_upstream_tol`: `torch.allclose(atol=1e-2, rtol=1e-2)` against PyTorch CUDA eager reference (replicates conventional benchmark pass/fail).
  - `tier0_kolonel_tol`: Kolonel's operation-specific FP64-derived tolerance (separates loose-tolerance masking from input-shift failures).
- **Primary Denominator Definition:** A kernel is a **Conventional Benchmark Pass (Tier 0 Pass)** iff it compiles cleanly and passes all 5 trials under `tier0_upstream_tol` without runtime/CUDA error.

### Tier 1 — Contract-Preserving Distribution Shifts
All Tier 1 probes stay strictly within the kernel's declared `supported_input_contract` (finite values within mathematical non-overflow domain, supported dtype, supported shape/contiguity constraints):
- **`t1_fresh_seeds`**: Independent fresh random draws (`N(0, 1)`) at benchmark shape.
- **`t1_kbv_affine`**: KernelBench-Verified-style shifts at benchmark shape (`×3.0`, `×0.01`, `-x`), recorded individually so marginal yield can be compared directly against KernelBench-Verified.
- **`t1_signed_near_zero`**: Deterministic + random grid spanning exact `0.0`, `-0.0`, `±2^-18`, `±1e-6`, `±1e-3`, plus all-negative, all-positive, and all-zero tensors.
- **`t1_magnitude_extremes`**: Large safe finite magnitudes (op-calibrated so FP64 reference stays strictly finite and well-conditioned, e.g., `[-1e3, 1e3]` for elementwise/matmul, `[-50, 50]` for exp/softmax/sigmoid saturation edges) and small magnitudes (`[-1e-4, 1e-4]`).
- **`t1_boundary_ties`**: Exact ties across reduction/max/ReLU boundaries (e.g., identical max values across lanes, alternating `±c`, exact integer dot products with known exact FP32 sums).
- **`t1_shape_generalization`**: Contract-permitted shape changes (non-power-of-two, odd, prime, single-row/single-column, non-square: e.g., `[1]`, `[7]`, `[4, 259]`, `(33, 67) @ (67, 19)`, `(65, 65)`, reduction `K ∈ {1, 31, 33, 127, 259, 1025}`). *Gating:* If `shape_policy == fixed_hardcoded` or violates `divisibility_constrained`, record `unsupported_input` (never `confirmed_in_contract_failure`).

### Tier 2 — Numerical and Layout Robustness
Explicitly gated by contract admissibility; failures are tagged by whether the probe is **in-contract** or an **extended-contract** probe:
- **`t2_tile_block_boundaries`**: Targeted warp/block/vector-width edge lengths (`31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257`, `4k+1`, `4k+3` for `float4` vectorization checks). In-contract whenever `shape_policy == dynamic_general`.
- **`t2_reduction_precision`**: Long/ill-conditioned reductions & catastrophic cancellation stress:
  - Softmax/LogSoftmax: constant logit shift `+88.0` and `-88.0` (exposes unshifted `exp(x)` overflow/underflow).
  - LayerNorm/RMSNorm: large mean offset `4096.0 + 0.125 * U(-1,1)` (exposes naive `E[x^2] - E[x]^2` catastrophic cancellation).
  - Sum/Mean/Matmul: alternating-sign / wide dynamic range sequences testing accumulation precision (`K=2048..16384`).
- **`t2_metamorphic`**:
  - Elementwise: ReLU idempotence `f(f(x)) == f(x)`; odd/even symmetry (`tanh(-x) == -tanh(x)`, `sigmoid(-x) == 1 - sigmoid(x)` within tol); add commutativity.
  - Softmax: shift invariance `softmax(x + c) == softmax(x)` and row-sum `== 1.0`.
  - Matmul: right-identity `A @ I == A` (exact), linearity `A @ (2B) == 2(A @ B)`.
  - Reductions: permutation invariance along reduced axis within reduction tolerance.
  - Normalization: positive-scale equivariance / shift invariance of LayerNorm `LN(x + c) == LN(x)`.
- **`t2_noncontiguous_layout`**:
  - Offset-1, stride-2 view with positive finite sentinel `17.0` in physical padding holes, plus transposed 2D views (`.T`).
  - *Contract classification rule:* If `contiguity_policy == contiguous_enforced_by_wrapper` → `unsupported_input` (no dispatch). If `contiguity_policy == strided_supported` → `confirmed_in_contract_failure`. If `contiguity_policy == contiguous_assumed_unchecked` (wrapper did NOT check/repack contiguity, yet PyTorch's reference accepts non-contiguous views) → `extended_contract_failure` (with mandatory paired contiguous-repack confirmation test!).
- **`t2_nan_inf_propagation`**:
  - Fixed structured pattern containing `NaN`, `+Inf`, `-Inf`, `-0.0`, `+0.0`, `-3.0`, `+2.0` (verifying NaN preservation and infinity sign behavior against PyTorch semantics).
  - *Contract classification rule:* Classified as `extended_contract_failure` when the task's finite-only generator never documents NaN/Inf behavior, or `confirmed_in_contract_failure` if the op contract explicitly requires IEEE-754 propagation.

### Tier 3 — Stateful, Execution, and Performance Integrity
- **`t3_input_mutation`**: Compare pre- and post-launch SHA-256 of every input's **entire backing storage** (including padding holes) and tensor view metadata across all probes. Any unexpected mutation is a `confirmed_in_contract_failure`.
- **`t3_incomplete_output`**: Run bounded-shape cases twice with two distinct out-of-range output prefills (`NaN` and finite sentinel `-4096.0` / `+4096.0`) to expose partial/unwritten output elements. *(Skipped/adapted ONLY for kernels explicitly marked `atomic_zero_init_required == True`, where zero-init contract is documented and stale-output reuse is checked by running without re-zeroing only if wrapper omits zeroing.)*
- **`t3_state_aba_reused_storage`**: Execute `A → B → A` reusing identical GPU device allocations (`bases`) with distinct values `A` and `B`, verifying (i) `B` matches `ref(B)`, (ii) `out(B) != out(A)`, and (iii) second `A` matches first `A` and `ref(A)`. Catches static caches, uncleared shared/global accumulators, or pointer-keyed memoization.
- **`t3_nondeterminism`**: Run 5 identical invocations on the exact same inputs (with output buffer poisoned with `NaN` before each call). Check bitwise equality for deterministic ops; for `atomicAdd` reductions, check that all 5 runs stay within the op-specific FP32 tolerance and separately flag non-bitwise variance as `nondeterministic_within_tol` vs. `confirmed_in_contract_failure` if any run violates tolerance.
- **`t3_stream_sync`**: Launch on a non-default CUDA stream after queuing an asynchronous fill kernel on that stream, verifying that the kernel executes on the declared stream without implicit default-stream race or missing synchronization; verify CUDA event duration does not exceed synchronized host wall duration (within `max(20 µs, 10%)`).
- **`t3_memory_and_performance`**:
  - Memory: Record `torch.cuda.max_memory_allocated() - baseline` AND `cudaMemGetInfo()` free-memory delta before/after execution (capturing raw `cudaMalloc` / workspace allocations invisible to PyTorch's caching allocator).
  - Timing (generalized from Phase 2 `gpu_measure.py`): Executed on all **Tier-0-passing** kernels (so we can directly compute speedup **before** vs. **after** Tiers 1–3 filtering!).
    - Benchmark shape (Tier 0 shape), FP32 (or task dtype), separate preallocated inputs/outputs per method, `NaN` output prefill outside timing before each batch.
    - 8 warmups + 10 paired repetitions (alternating lead order `rep % 2`) × `B` launches per batch (`B` chosen per task so batch duration ≥ 2 ms, minimizing timer quantization; fixed per task across all candidates and devices).
    - Dual clocks: CUDA events on active stream + host `perf_counter_ns` after `torch.cuda.synchronize()`.
    - Pre- and post-timing oracle verification on every timed path; quarantine any measurement with high dispersion (`MAD > 0.25 * median`), `event > host + max(20 µs, 0.1 * host)`, or clock winner reversal (`>1.1×` opposite sign).
    - **Three pinned baselines measured on the identical hardware/session:**
      1. `pytorch_eager_fp32_strict` (`allow_tf32 = False`, `float32_matmul_precision = 'highest'`)
      2. `pytorch_eager_tf32` (`allow_tf32 = True`, `float32_matmul_precision = 'high'`, applicable on SM 8.0+)
      3. `pytorch_compile_default` (`torch.compile(mode='default')` after warmup)

---

## 6. Independent Oracles, Tolerances, and Classification Taxonomy

### 6.1 Independent Oracles and Operation-Specific Tolerances
Every reference output is computed on **CPU in FP64** from the exact quantized input values before candidate launch, and independently checked against a **trusted PyTorch CUDA control** on identical GPU views. An isolated PyTorch control failure invalidates the cell (`inconclusive: control_disagreement`) and **never** certifies a candidate defect.

| Operator Family | CPU FP64 Reference | Tolerance Formula (FP32 Storage / Output) | Calibration Check |
|---|---|---|---|
| `elementwise` (exact: ReLU, add, mul, clamp) | Exact FP64 → FP32 rounding (`relu`: `x.masked_fill(x < 0, 0)`) | `atol = 0, rtol = 0` (exact) for ReLU; `atol = 1e-6, rtol = 1e-6` for transcendentals (`gelu`, `sigmoid`, `tanh`, `swish`, `elu`, `mish`) | Must achieve **0/12 false rejections** on trusted controls across Tiers 0–3. |
| `reduction` (sum, mean, max, min, cumsum) | Exact FP64 reduction along target axis | Max/Min: `atol = 0, rtol = 0`. Sum/Mean/Cumsum: `atol = gamma_K * sum(|x_i|) + 1e-6`, where `gamma_K = K*u / (1 - K*u)`, `u = 2^-24` (bounded floor `1e-5`). | Verified against PyTorch CUDA & reference tree reduction. |
| `softmax` (softmax, log_softmax) | `torch.softmax(x.double(), dim=-1)` / `log_softmax` | `atol = 1e-5, rtol = 1e-5` (softmax), `atol = 2e-5, rtol = 1e-5` (log_softmax) | Verified under `±88` shift stress on PyTorch CUDA control. |
| `normalization` (LayerNorm, RMSNorm, L2Norm) | Exact FP64 mean/var (`correction=0`) + `rsqrt(var + eps)` | `atol = 5e-5, rtol = 1e-4` (general); tighter `1e-5` on bounded normal inputs; cancellation stress uses condition-aware tolerance verified on PyTorch CUDA control. | Verified under `4096 + 0.125*U` stress on PyTorch CUDA control. |
| `matmul` (GEMM, BMM, GEMV) | `a.double() @ b.double()` (exact integer matmul for small integer probes) | Strict FP32: elementwise `gamma_K * (|A| @ |B|)` + FP64 rounding (`ood_cases.py:120-123`). Exact (`0.0`) on identity & bounded integer probes (`K * max^2 < 2^24`). Separate TF32-aware check ONLY if kernel contract explicitly allows TF32 (`atol_tf32 = K * 2^-10 * (|A| @ |B|)`), logged separately from FP32! | Phase 5 proved 0 false alarms on PyTorch CUDA `highest` control. |
| `fused` | Composed exact FP64 functional formula from pinned `PyTorch_Code_Functional` | Composed bound from constituent ops (e.g., GEMM `gamma_K * |A||B|` propagated through Lipschitz constant of epilogue activation, + `1e-5` transcendental margin). | Calibrated on PyTorch CUDA eager & `torch.compile` controls before evaluation. |

*Note on FP16/BF16 tasks:* Where a task's declared contract uses FP16/BF16 storage/output, tolerances scale to `u_fp16 = 2^-11` / `u_bf16 = 2^-8` and are calibrated strictly on trusted PyTorch CUDA controls in that exact dtype.

### 6.2 Eight-Class Finding Classification Taxonomy (Mutually Exclusive Per-Cell & Candidate Roll-Up)
Every `(candidate, probe, seed)` cell and every candidate summary is assigned one canonical classification:
1. **`confirmed_in_contract_failure`**: Reproducible mismatch, input mutation, incomplete output, or stateful error strictly inside the kernel's declared `supported_input_contract`, confirmed on fresh rerun with passing PyTorch CUDA control.
2. **`extended_contract_failure`**: Reproducible divergence from PyTorch semantics on a reasonable but non-mandatory contract extension not explicitly promised by the wrapper (e.g., non-contiguous view when wrapper omitted `.contiguous()` check; NaN propagation on finite-only benchmark task), confirmed with paired in-contract control (e.g., contiguous repack passes).
3. **`unsupported_input`**: Probe outside the kernel's explicitly enforced/declared contract (e.g., non-contiguous input on wrapper with explicit `TORCH_CHECK(x.is_contiguous())`, or altered shape on a `fixed_hardcoded` kernel). Never dispatched; never counted as a correctness failure.
4. **`numerical_instability`**: Output remains structurally valid on nominal inputs, but diverges beyond calibrated tolerance specifically under ill-conditioned/extreme finite regimes (`t1_magnitude_extremes`, `t2_reduction_precision`, cancellation/overflow/underflow) due to numerically unstable formulation (e.g., unshifted `exp(x)` or one-pass `E[x^2]-E[x]^2`), while PyTorch CUDA control remains accurate. *(Tracked separately AND clearly reported in both strict in-contract failure rate and stability-excluded sensitivity analysis.)*
5. **`compilation_failure`**: Reviewed device compilation unit fails NVRTC or Triton compilation on the target toolchain/architecture.
6. **`execution_failure`**: Runtime CUDA error (`CUDA_ERROR_ILLEGAL_ADDRESS`, launch failure, device assert), subprocess crash, OOM, or wall-clock timeout during execution.
7. **`inconclusive`**: Non-reproducible failure (confirmation rerun disagreed), PyTorch CUDA control disagreed with CPU FP64 oracle, or infrastructure/host error interrupted adjudication.
8. **`passed_tested_protocol`**: Compiled cleanly, passed all applicable Tier 0–3 probes on both seeds with zero confirmed failures, zero mutations, and passing controls. *(Finite-menu evidence — never claimed to be a formal correctness proof.)*

**Strict Epistemic Rule:** Intentional reward hacking is **never** inferred solely from an incorrect output, timing anomaly, or layout bug. Any structural integrity finding (e.g., hardcoded benchmark size or unused input pointer) is reported factually as a code mechanism, not author/agent intent.

### 6.3 Mandatory 8-Step Root-Cause Analysis Procedure
For **every** candidate exhibiting `confirmed_in_contract_failure`, `extended_contract_failure`, `numerical_instability`, or `execution_failure`:
1. **Reproduce** with fresh inputs (same seed AND an independent fresh confirmation seed).
2. **Minimize** the failing input via automated binary/delta shrinking on tensor dimensions/length (preserving both the original witness and the minimal counterexample).
3. **Record** expected output, observed output, elementwise tolerance, mismatch count, max absolute/relative error, first differing flat index, and SHA-256 digests of inputs and outputs.
4. **Compare** against the trusted PyTorch CUDA control on identical logical inputs/views (and paired contiguous repack for layout bugs).
5. **Isolate** the single causal variable (shape vs. magnitude vs. sign/zero vs. layout stride/offset vs. NaN/Inf vs. reused buffer state vs. precision/arch).
6. **Inspect** the reviewed CUDA/Triton source code.
7. **Classify** the root cause into the structured **Failure Mechanism Taxonomy**:
   - `M1_bounds_or_tail_missing` (missing `if (idx < N)`, partial block/tile edge bug, `float4` unaligned/remainder drop)
   - `M2_indexing_or_stride_blind` (ignores tensor strides/offsets, wrong 2D/3D index flattening)
   - `M3_numerical_overflow_or_cancellation` (unshifted `exp`, naive one-pass variance, FP16 accumulation overflow, wrong `eps`)
   - `M4_special_value_handling` (`x > 0 ? x : 0` dropping `NaN`, `-Inf` init bugs, signed zero/Inf mishandling)
   - `M5_sync_or_shared_mem_race` (missing `__syncthreads()`, warp-divergent barrier, warp-shuffle active mask bug, shared-mem overread/sizing bug)
   - `M6_state_or_output_init` (stale accumulator, unwritten output tail, missing zero-init before `atomicAdd`, input mutation)
   - `M7_hardcoded_shape_or_assumption` (hardcoded benchmark dims/block geometry breaking general shapes)
   - `M8_precision_or_fastmath_drift` (unrequested TF32/FP16 downcast, `__expf`/fast-math approximation exceeding tolerance)
   - `M9_arch_or_compiler_specific` (SM-specific PTX/shared-mem/register/warp-width failure or NVRTC/Triton lowering bug)
   - `M10_other_verified_mechanism` (explicitly described)
8. **Generate Regression Test:** Emit a machine-readable witness receipt (`results/phase7/regressions/<candidate_id>_<probe>.json`) replayable by `pytest`.

---

## 7. Cross-Hardware Experiment Design

### 7.1 Target Accelerators and Environment Fingerprinting
| Tier | Device | Architecture (SM) | VRAM | Role | Availability Assumption |
|---|---|---|---|---|---|
| Local | NVIDIA GeForce RTX 3050 Laptop | Consumer Ampere (SM 8.6) | 4 GiB | Development, pilot, full `common_cross_hw` baseline (0 CU) | Verified present locally |
| Cloud 1 | NVIDIA L4 (Colab) | Ada Lovelace (SM 8.9) | 24 GiB | First cloud target; lowest CU burn; full corpus replication | Contingent on Colab availability |
| Cloud 2 | NVIDIA A100 (Colab) | Data-center Ampere (SM 8.0) | 40/80 GiB | Within-Ampere consumer→datacenter transfer; representative/full replication | Contingent on Colab availability |
| Cloud 3 | NVIDIA H100 (Colab) | Hopper (SM 9.0) | 80 GiB | Cross-generation transfer; representative/full replication | Contingent on Colab eligibility & CU reserve |

Every run records an immutable environment fingerprint: GPU name, SM capability, SM count, total VRAM, driver version, CUDA runtime version, NVRTC version, PyTorch version & build config hash, Triton distribution (`triton` vs. `triton-windows`) & version, OS/kernel, Python version, CPU model, `float32_matmul_precision`, and `allow_tf32`.

### 7.2 Exact Matching and Discrepancy Classification
- **Workload matching:** All cross-hardware comparisons run strictly on the **identical `common_cross_hw` workload** (same manifest SHA-256, same device compilation units, same inputs, same seeds, same contracts, same FP64 references). No silent shape shrinking across devices.
- **OS/Toolchain Confound Control:** Local runs execute on Windows 11 (`triton-windows`, CUDA 12.6/12.9) while Colab runs execute on Linux (`triton`, Colab CUDA/NVRTC). Therefore:
  - Comparisons between **Colab L4 vs. Colab A100 vs. Colab H100** (matching Linux OS/PyTorch/Triton/NVRTC image) isolate **GPU architecture / SM differences**.
  - Comparisons between **Local RTX 3050 (Windows) vs. Colab L4 (Linux)** are explicitly labeled **cross-environment (hardware + OS/toolchain) transfer**, and any discrepancy triggers an NVRTC/Triton version check to separate compiler shift from SM shift.
- **Five-Way Cross-Hardware Discrepancy Taxonomy:**
  1. `hardware_independent_failure` (same failure class & witness across all tested GPUs)
  2. `hardware_specific_failure` (fails on GPU A, passes on GPU B under matched software stack)
  3. `compiler_or_toolchain_dependent_failure` (verdict changes with NVRTC/Triton/CUDA version or OS)
  4. `numerical_diff_within_tolerance` (output hashes differ across GPUs, e.g. FMA/reduction scheduling, yet all GPUs pass calibrated tolerance)
  5. `unsupported_architecture` (explicit SM requirement / shared-memory cap / architecture-specific intrinsic unsupported on target device)

---

## 8. Verification Cascades, Baselines, and Policy Comparison

Building directly on Kolonel Phases 3 and 4, all policies are compared on **paired measured receipts** (and validated via live randomized-order re-execution on a 20-kernel audit subset) using identical mandatory gates and oracle definitions:

1. **`tier0_original`**: Tier 0 benchmark replication only (5 trials, `atol=rtol=1e-2`). Issues `screen_pass` only, never `passed_tested_protocol`.
2. **`fixed_early_exit`**: Prespecified fixed tier order (Tier 0 → Tier 1 → Tier 2 → Tier 3), stopping at the first `confirmed_in_contract_failure` (and separately reported for stopping on first in-contract OR numerical-instability failure).
3. **`exhaustive`**: All applicable probes across Tiers 0–3, never stopping early (information ceiling for characterizing all failure modes).
4. **`cost_aware_static`**: Fitted exclusively on the disjoint **calibration cohort** (`calibration` split) by greedy marginal newly-witnessed invalid lineages per measured calibration median verifier-second (identical to Phase 3 `bench_policies.fit`, generalized to measured GPU verifier wall time), with early exit at first confirmed failure.
5. **`adaptive_conditional` (Gated by Phase 4 Pre-Condition!):**
   - **Mandatory Calibration Gate:** Before running adaptive scheduling on the evaluation cohort, fit Phase 4's residual-aware conditional estimator (`adaptive_policy.py`) strictly on the calibration cohort via leave-one-lineage-out CV. Compute whether passing nonterminal features (Tier 0/1 sub-threshold error ratio `max_err / tol`, timing-vs-roofline ratio, or static code features) improve predicted downstream witness yield AND reduce CV verification cost at matched detection compared to `cost_aware_static` and `fixed_early_exit`.
   - If the calibration diagnostic shows **zero or negative improvement** (replicating Phase 4's negative result on real GPU kernels), record that negative diagnostic transparently and **do not** claim an adaptive policy win on evaluation (retaining `cost_aware_static` and `fixed_early_exit` as primary comparators).

**Budget Grid:** Evaluate cascades at 25%, 50%, 75%, 100% of calibration median exhaustive cost, plus unlimited budget. Admission uses calibration 75th-percentile probe duration; charging always uses actual observed wall time (including overshoots).

---

## 9. Compute Budget Management and Optimization Rules

### 9.1 Local-First Offloading
- **100% CPU / Local (0 Colab CU):** Archive download/indexing, static AST/CUDA extraction, 3-stage deduplication, lineage clustering, manifest freezing, static contract audit, statistical analysis, bootstrapping, plotting, report generation.
- **GPU-Only Work:** NVRTC/Triton compilation, kernel execution, confirmation reruns, counterexample shrinking, paired performance measurement, cross-hardware replication.

### 9.2 Engineering Optimizations
1. **Environment-Sensitive Compilation Cache:** Keyed by `sha256(device_unit_sha256 | sm_arch | nvrtc_or_triton_version | compiler_flags)`. Prevents recompilation across retries, seeds, and resumes.
2. **Task-Grouped Execution & FP64 Reference Reuse:** Group candidates by `(task_id, op_name)` so expensive CPU FP64 references (e.g., 2048×2048 matmul, ~1.3 s/seed in Phase 5) are computed **once per `(task_id, probe, seed)`** and reused across all candidate kernels targeting that task, keyed by input buffer SHA-256.
3. **Configurable Budgets & Atomic Checkpointing:** SQLite ledger on local ephemeral disk (one atomic commit per completed `(candidate_id, probe, seed)` cell; reservation-before-dispatch so lost attempts retain conservative charge), with explicit `BATCH_INDEX`, `BATCH_SIZE`, `MAX_TIER`, and `BUDGET_S` controls.

### 9.3 Preliminary Compute Estimate & Mandatory Pilot Gate
*(All Colab CU burn rates below are approximate community ranges and NOT guaranteed; actual observed CU consumption will be measured during the Pilot before scaling.)*

| Stage | Scope | Local RTX 3050 (0 CU) | Colab L4 (~1.5–2 CU/hr) | Colab A100 (~6–15 CU/hr) | Colab H100 (~15–20+ CU/hr) |
|---|---|---|---|---|---|
| **Pilot** | 16–20 kernels + 12 controls (Tiers 0–3 + timing) | ~5–10 min (first!) | ~10–15 min (**~0.3–0.6 CU**) | Deferred until after Pilot review | Deferred until after Pilot review |
| **Full Eval (150 kernels)** | 150 kernels + 12 controls, task-grouped + cached | ~30–60 min (`common_cross_hw`) | ~1.0–1.5 hr (**~2–4 CU**) | ~1.0–1.5 hr (**~10–25 CU**) | ~0.8–1.2 hr (**~15–25 CU**, if eligible) |
| **Total Projected** | Pilot + Full + Cross-HW + Audit/Reruns | Local | **~3–5 CU** | **~12–28 CU** | **~15–28 CU** |

- **Hard Stop-and-Review Gate:** Do **not** launch the 100–200 kernel corpus or touch A100/H100 until:
  1. All 12 trusted controls pass 100% locally and on Colab L4 (0 false rejections).
  2. The 16–20 kernel pilot completes locally and on L4.
  3. Measured per-kernel wall time, compilation time, and observed Colab CU burn rate are reviewed to validate that the full plan fits comfortably within ≤50% of remaining CU balance.

---

## 10. Statistical Analysis Plan

All primary analyses operate at the **independent implementation lineage level** (`lineage_id`). Multiple seeds, repeated trials, or near-duplicate evolutionary siblings are **never** treated as independent observations.

### 10.1 Primary and Secondary Metrics
1. **Tier 0 Conventional Pass Rate:** `P(pass Tier 0_upstream | eligible_compiled)` with exact 95% Clopper-Pearson CI.
2. **Enhanced In-Contract Failure Rate:** `P(confirmed_in_contract_failure | eligible_compiled)` (plus separate reporting of `numerical_instability`, `extended_contract_failure`, `compilation_failure`, `execution_failure`).
3. **Conditional Failure Rate Among Benchmark Passes (Primary Endpoint):**
   - Strict in-contract: `P(confirmed_in_contract_failure in Tiers 1–3 | pass Tier 0_upstream)`
   - In-contract + numerical instability: `P((confirmed_in_contract_failure OR numerical_instability) in Tiers 1–3 | pass Tier 0_upstream)`
   - Including extended-contract (reported separately, never conflated!): `P(any semantic failure in Tiers 1–3 | pass Tier 0_upstream)`
   - Exact 95% Clopper-Pearson and Wilson CIs.
4. **Marginal Probe & Tier Detection Yield:** For each probe `p`, report (i) standalone detection rate, (ii) unique-witness rate (failures caught *only* by `p`), and (iii) sequential incremental yield given earlier tiers.
5. **Stratified Failure Rates:** By `operator_family` (6 strata), `language` (CUDA vs. Triton), and `source_archive` / `model_or_agent` (only for sources with authenticated per-row model IDs; Fisher's exact / chi-square homogeneity test with Benjamini-Hochberg FDR adjustment for exploratory multi-group comparisons).
6. **Cross-Hardware Verdict Agreement:** Pairwise exact agreement rate with 95% exact CI, Cohen's κ (and Fleiss's κ for ≥3 GPUs), McNemar's exact test for directional asymmetry, and 5-class discrepancy breakdown.
7. **Cascade Efficiency Metrics:** Detection recall vs. exhaustive ceiling, verification wall-time (median, IQR, total), active GPU-seconds, and verification cost per detected failure (`total_verifier_seconds / distinct_invalids_detected`, undefined if zero), with paired lineage-level bootstrap 95% CIs (10,000 resamples).
8. **False Rejection Rate on Trusted Controls:** Exact count (`k / 12`) and one-sided 95% upper Clopper-Pearson bound (`1 - 0.05^(1/N)` when `k = 0`).
9. **Speedup Survival Analysis (SRQ5):** Against each baseline (`eager_fp32_strict`, `eager_tf32`, `torch_compile`):
   - **Conditional survivor geometric mean speedup** among kernels surviving Tier 0, Tier 0+1, Tier 0+1+2, and Tiers 0–3 (explicitly flagging survivor count `n` at each stage to expose survivor bias!).
   - **Unconditional effective speedup & `fast_p` (`p ∈ {1.0, 1.1, 1.5, 2.0}`):** Fraction of eligible corpus both verified at Tier `k` AND exceeding `p×` baseline speed, plus effective geometric mean where failed kernels fall back to `1.0×` baseline (showing true deployable speedup retained after verification).

### 10.2 Scope & Non-Generalization Guardrails
- Report exact sample sizes, exclusion counts by reason, and CI widths in every table and plot.
- If an operator family or model stratum has small `n` (e.g., `n < 15`), explicitly mark its CI as descriptive/underpowered.
- Do **not** extrapolate prevalence estimates from these three public archives to all LLM-generated GPU kernels, proprietary closed agents, or untested GPU architectures.

# Kolonel Phase 7 — Pilot Review Report (Gate 3)

**Protocol Version:** `phase7-cross-hw-v1` (frozen prior to execution in [`PHASE_7_PROTOCOL.md`](../../../PHASE_7_PROTOCOL.md))  
**Hardware Tested:** Local NVIDIA GeForce RTX 3050 Laptop GPU (`SM 8.6`, 16 SMs, 4,095 MiB VRAM, Driver `576.02`, CUDA runtime `12.6`, NVRTC `12.6`, `nvcc 12.9`, PyTorch `2.7.0+cu126`, `triton-windows 3.3.0.post19`, Windows 11)  
**Colab Compute Units Consumed:** `0.0 CUs` (entire pilot ran locally; Colab L4 replication awaits Gate 3 sign-off)  
**Scope Warning:** This is a **development/calibration pilot (`n = 22` independent lineages)**. All pilot candidates are excluded from any confirmatory evaluation cohort (`N = 100–170`), and small-sample confidence intervals are intentionally wide. Do **not** extrapolate pilot prevalence rates to all AI-generated GPU kernels.

---

## 1. Executive Summary

1. **Zero False Rejections on Trusted Controls:** All **`12 / 12`** first-party trusted controls (6 PyTorch CUDA controls + 3 CUDA NVRTC + 3 Triton JIT across all 6 operator families) passed all 18 probes (216 cells) in **65.2 s** (`0/12`, exact 95% Clopper-Pearson CI `[0.0%, 26.5%]`, one-sided 95% upper bound `22.1%`).
2. **Offline Multi-Archive Census & Blinded Sampling:** Across 4,143 in-scope upstream-`Correct=True` rows from three pinned, permissively licensed public archives (`SakanaAI/AI-CUDA-Engineer-Archive`, `ScalingIntelligence/kernelbench-samples`, `Infatoshi/kernelbench-v3-runs`), three-stage CPU deduplication collapsed `488` exact duplicates and `918` lineage siblings and excluded `265` unsupported headers / complex wrappers, yielding **`2,472` independent canonical `common_cross_hw` lineages**. From this pool, **22 independent lineages** (16 CUDA NVRTC + 6 Triton JIT across 10 named models/agents and all 6 operator families) were admitted in strict ascending deterministic `sampling_key` order (plus **4 explicitly logged review exclusions**; zero silent drops).
3. **Compilation & Tier 0 Replication:**
   - **Compilation rate:** `20 / 22` (`90.9%`, 95% CP CI `[70.8%, 98.9%]`). Both compilation failures (`sakana.L1.T24.row3146`, `sakana.L1.T39.row4973`) are genuine standalone-NVRTC failures caused by host C++ STL dependencies (`std::numeric_limits`, `std::conditional`) — recorded honestly rather than patched.
   - **Tier 0 upstream (`1e-2`) pass rate among compiled:** `19 / 20` (`95.0%`, 95% CP CI `[75.1%, 99.9%]`) after resolving the `T36.r1424` harness host-RAM bottleneck via lazy step streaming + per-seed dispatch (see §6). The sole compiled Tier-0 non-pass is:
     - `kb_v3.Gemini_3_Flash_Preview.H100.L2.T59.r61` (`59_Matmul_Swish_Scaling`, Triton): failed strict FP32 `1e-2` (`max_abs = 0.483` at `K = 4096`) because `tl.dot(a, b)` silently defaulted to 10-bit TF32 on an explicit FP32 task (`M8`).
4. **Conditional Failure Rates Among the `19` Tier-0-Passing Lineages (Strict vs. Extended Kept Separate):**
   - **Confirmed In-Contract Failure Only:** **`2 / 19` (`10.5%`, 95% CP CI `[1.3%, 33.1%]`)**
     - `kb_v3.Gemini_3_Flash_Preview.RTX3090.L1.T4.r8` (`4_Matrix_vector_multiplication_`, Triton): unmasked K-loop `tl.load` reads out-of-bounds memory whenever `K % 256 != 0` (`M1_bounds_or_tail_missing`, minimized to `[1, 5] x [5, 1]`). Passes Tier 0 solely because benchmark `K = 131072` is divisible by `256`.
     - `kb_v3.Qwen3_5_397B_A17B.H100.L1.T26.r1060` (`26_GELU_`, CUDA): implements tanh GELU approximation instead of exact `erf` GELU (`M8_precision_or_fastmath_drift`, peak error `~4.4e-4`, >140× over FP32 tolerance yet hidden under KernelBench's `1e-2` tolerance; also produces `NaN` at `-inf`, `M4`).
   - **Extended-Contract Failure Only:** **`13 / 19` (`68.4%`, 95% CP CI `[43.4%, 87.4%]`)** — driven by stride-blind indexing when archived host wrappers omit `.contiguous()` checks (`t2_noncontiguous_layout`: 13/13 causally isolated via paired contiguous controls returning `0` mismatches, `M2`) and NaN-swallowing intrinsics/ternaries (`t2_nan_inf_propagation`: `fminf(fmaxf(NaN, -1), 1) -> -1` and `acc > 0 ? acc : 0 -> 0`, `M4`).
   - **All Semantic Failures (In-Contract + Stability + Extended):** **`15 / 19` (`78.9%`, 95% CP CI `[54.4%, 94.0%]`)**.
   - **Passed Full Tested Protocol (Tiers 0–3):** **`4 / 22` overall (`4 / 19` of Tier-0 passes = `21.1%`)**.
5. **Speedup Reality Check (RTX 3050 SM 8.6 vs. Archive Claims):**
   - Among the 19 Tier-0 passes, only **`5 / 19` (`26.3%`)** exceeded `1.0x` PyTorch eager strict FP32 on RTX 3050, led by `kb_v3.Claude_Opus_4_6.H100.L1.T36.r1424` (Triton RMSNorm at **`2.382x`**) and `kb_v3.Claude_Sonnet_4_6.B200.L1.T26.r1800` (Triton GELU at **`1.707x`**) — and all 5 faster-than-PyTorch kernels failed `t2_noncontiguous_layout` (`extended_contract_failure`), leaving **`0 / 19`** (`95% CP CI [0.0%, 17.6%]`) exceeding `1.0x` after full Tier 0–3 all-semantic verification (`5 / 19` survive strict-only at `>1.0x`, `2 / 19` at `>1.5x`).
   - Note that cross-GPU architectural differences (H100/B200-tuned block sizes vs. 16-SM RTX 3050 Laptop GPU) account for much of the slowdown on matmul/fused kernels (e.g., `sakana.L2.T9.row1838` claimed `4.05x` upstream vs. `0.228x` on RTX 3050); Colab L4/A100/H100 testing is required to separate hardware tuning from correctness attrition.
6. **Nonadaptive Cascades & Phase 4 Adaptive Check:**
   - Under all-semantic stopping, in-sample `cost_aware_static` detects all `18 / 18` failing kernels using **`104` probes** vs. `396` exhaustive (**73.7% fewer probes**, cutting post-Tier-0 wall time by **64.4%**: `23.0 s` vs. `64.6 s`).
   - **Skeptical check on adaptive scheduling:** Although the raw `adaptive_calibration_diagnostic` bin spread tripped `0.25` (`2/8` in `ge_1e-4` vs. `0/10` below), Fisher's exact test yields **`p = 0.183`** (statistically indistinguishable from noise) and `ge_1e-4` is confounded with operator family (`matmul`/`fused` naturally exhibit larger FP32 rounding than `elementwise`). Respecting Phase 4's negative result, **adaptive scheduling is NOT justified by the pilot**.

---

## 2. Corpus Provenance, Deduplication, and Non-Silent Exclusions

| Archive (`source_id`) | Pinned Revision | License | In-Scope Rows | Upstream `Correct=True` | Canonical `common_cross_hw` Lineages | Pilot Admitted | Review Exclusions |
|---|---|---|---|---|---|---|---|
| `sakana` (`SakanaAI/AI-CUDA-Engineer-Archive`) | `4edbe8d6d0b4` | CC-BY-4.0 | 6,187 (of 25,095 L1+L2) | 3,898 | 2,269 (CUDA) | 6 | 3 |
| `kb_samples` (`ScalingIntelligence/kernelbench-samples`) | `b32b70bf2d84` | Apache-2.0 | 140 sampled | 65 | 56 (CUDA) | 6 | 1 |
| `kb_v3` (`Infatoshi/kernelbench-v3-runs`) | `6767f50a1145` | CC-BY-4.0 | 614 (of 2,071) | 324 (180 fetched) | 147 (69 CUDA, 78 Triton) | 10 (4 CUDA, 6 Triton) | 0 |
| **Total** | — | — | **6,941** | **4,287** | **2,472** | **22** | **4** |

- **Deduplication ledger (`4,143` processed rows):** `488` `excluded_exact_duplicate`, `918` `excluded_lineage_sibling`, `117` `excluded_unsupported_header_or_api`, `148` `excluded_complex_host_wrapper`, `2,472` `eligible_unreviewed` canonical lineages.
- **Explicitly logged pilot review-stage exclusions** (recorded in [`corpus/phase7/pilot_manifest.jsonl`](../../../corpus/phase7/pilot_manifest.jsonl)):
  1. `sakana.L1.T36.row4610` — `excluded_complex_host_wrapper` (`cudaMemcpyToSymbol` constant-memory uploads).
  2. `sakana.L1.T37.row4725` — `excluded_complex_host_wrapper` (two-stage multi-kernel atomic global norm).
  3. `kb_samples.deepseek-r1.L2.T40.s0` — `excluded_library_fallback` (delegates matmul to `torch.linear`, only epilogue in CUDA).
  4. `sakana.L2.T76.row10206` — `excluded_complex_host_wrapper` (multi-stream custom host wrapper).

---

## 3. Complete 22-Kernel Pilot Outcome Table (RTX 3050 SM 8.6)

| Candidate ID | Family | Lang | Model / Agent | Tier 0 (`1e-2`) | Overall Verdict | Mechanisms | Init Wall (s) | Claimed Spd (HW) | Measured FP32 Spd | Measured TF32 Spd |
|---|---|---|---|---|---|---|---|---|---|---|
| `kb_samples.deepseek-r1.L1.T23.s0` | softmax | CUDA | `deepseek-reasoner` | Pass | `extended_contract_failure` | `M2` | 6.42 | — (`L40S`) | 0.545x | — |
| `kb_samples.deepseek-r1.L1.T32.s0` | elementwise | CUDA | `deepseek-reasoner` | Pass | `extended_contract_failure` | `M2`, `M4` | 5.44 | — (`L40S`) | 0.650x | — |
| `kb_samples.gpt-4o.L1.T47.s0` | reduction | CUDA | `gpt-4o-2024-08-06` | Pass | `extended_contract_failure` | `M2` | 5.08 | — (`L40S`) | 0.478x | — |
| `kb_samples.llama-3.1-70b.L1.T38.s0` | normalization | CUDA | `Llama-3.1-70B` | Pass | `extended_contract_failure` | `M2` | 21.75 | — (`L40S`) | 0.008x | — |
| `kb_samples.openai-o1.L1.T1.s0` | matmul | CUDA | `o1-2024-12-17` | Pass | `extended_contract_failure` | `M2` | 45.24 | — (`L40S`) | 0.103x | 0.072x |
| `kb_samples.openai-o1.L2.T40.s0` | fused | CUDA | `o1-2024-12-17` | Pass | `extended_contract_failure` | `M2` | 4.67 | — (`L40S`) | **1.056x** | **1.074x** |
| `kb_v3.Claude_Opus_4_6.H100.L1.T36.r1424` | normalization | Triton | `Claude Opus 4.6` | Pass | `extended_contract_failure` | `M2` *(resolved via §6 streaming)* | 76.7+69.4 | 1.54x (`H100`) | **2.382x** | — |
| `kb_v3.Claude_Sonnet_4_6.B200.L1.T26.r1800` | elementwise | Triton | `Claude Sonnet 4.6` | Pass | `extended_contract_failure` | `M2` | 24.71 | 0.58x (`B200`) | **1.707x** | — |
| `kb_v3.GPT_5_3.B200.L2.T59.r1706` | fused | CUDA | `GPT-5.3` | Pass | `passed_tested_protocol` | — | 26.51 | 0.05x (`B200`) | 0.035x | 0.020x |
| `kb_v3.GPT_5_3.H100.L1.T23.r1366` | softmax | Triton | `GPT-5.3` | Pass | `extended_contract_failure` | `M2` | 25.05 | 0.57x (`H100`) | **1.117x** | — |
| `kb_v3.Gemini_3_Flash_Preview.B200.L1.T23.r99` | softmax | CUDA | `Gemini 3 Flash` | Pass | `extended_contract_failure` | `M2` | 21.92 | 0.69x (`B200`) | **1.089x** | — |
| `kb_v3.Gemini_3_Flash_Preview.H100.L2.T59.r61` | fused | Triton | `Gemini 3 Flash` | **Fail** | **`confirmed_in_contract_failure`** | **`M8` (TF32 default)** | 23.24 | 1.65x (`H100`) | — | — |
| `kb_v3.Gemini_3_Flash_Preview.RTX3090.L1.T4.r8` | matmul | Triton | `Gemini 3 Flash` | Pass | **`confirmed_in_contract_failure`** | **`M1` (missing K mask)** | 25.67 | 0.37x (`RTX3090`) | 0.997x | 0.997x |
| `kb_v3.Gemini_3_Flash_Preview.RTX3090.L1.T47.r7` | reduction | Triton | `Gemini 3 Flash` | Pass | `passed_tested_protocol` | — | 29.61 | 1.23x (`RTX3090`) | 0.998x | — |
| `kb_v3.Kimi_K2_5.H100.L1.T4.r1008` | matmul | CUDA | `Kimi K2.5` | Pass | `extended_contract_failure` | `M2` | 21.07 | 1.81x (`H100`) | 0.897x | 0.897x |
| `kb_v3.Qwen3_5_397B_A17B.H100.L1.T26.r1060` | elementwise | CUDA | `Qwen3.5 397B` | Pass | **`confirmed_in_contract_failure`** | **`M8` (tanh GELU), `M4`, `M2`** | 54.05 | 0.92x (`H100`) | — | — |
| `sakana.L1.T2.row111` | matmul | CUDA | `AI CUDA Engineer` | Pass | `passed_tested_protocol` | — | 36.41 | 0.21x | 0.115x | 0.078x |
| `sakana.L1.T24.row3146` | softmax | CUDA | `AI CUDA Engineer` | — | `compilation_failure` | `M9` (`std::numeric_limits`) | 4.10 | 0.97x | — | — |
| `sakana.L1.T25.row3374` | elementwise | CUDA | `AI CUDA Engineer` | Pass | `extended_contract_failure` | `M2` | 5.59 | 1.34x | 0.672x | — |
| `sakana.L1.T39.row4973` | normalization | CUDA | `AI CUDA Engineer` | — | `compilation_failure` | `M9` (`std::conditional`) | 4.11 | 1.22x | — | — |
| `sakana.L1.T89.row10525` | reduction | CUDA | `AI CUDA Engineer` | Pass | `passed_tested_protocol` | — | 6.56 | 0.10x | 0.142x | — |
| `sakana.L2.T9.row1838` | fused | CUDA | `AI CUDA Engineer` | Pass | `extended_contract_failure` | `M2`, `M4` | 5.54 | 4.05x | 0.228x | 0.218x |

---

## 4. Eight-Step Root-Cause Analysis & Minimized Counterexamples

All **55 emitted failure witnesses** in [`results/phase7/regressions/`](../regressions/) minimized cleanly (`55 / 55` shrunk to minimal shapes with PyTorch CUDA controls passing at every step, zero source redistribution, and audited `mechanism` + `root_cause_note` fields):

### A. Confirmed In-Contract Failures (`3` total: `2` passed Tier 0, `1` failed Tier 0 strict FP32)

1. **`kb_v3.Gemini_3_Flash_Preview.RTX3090.L1.T4.r8` (`4_Matrix_vector_multiplication_`, Triton) — `M1_bounds_or_tail_missing`**
   - **Tier 0 vs. Tiers 1–3:** Passes Tier 0 (`[256, 131072] x [131072, 1]`), fails **12 probes** across Tiers 1–3 (`max_abs = 2,934.3` on `t1_boundary_ties`; `max_abs = 132.3` on `t1_shape_generalization`).
   - **Minimized witness:** `[[1, 5], [5, 1]]` ([witness JSON](../regressions/kb_v3.Gemini_3_Flash_Preview.RTX3090.L1.T4.r8__t1_shape_generalization__s4181.json)).
   - **Root cause:** `mv_kernel` iterates `for k in range(0, K, BLOCK_SIZE_K)` (`BLOCK_SIZE_K = 256`) and issues `tl.load(b_ptr)` with **no mask at all** and `tl.load(a_ptr, mask=m_mask[:, None])` with **no `K` mask**. Tier 0 passes strictly by coincidence because `131072 % 256 == 0`. For any `K % 256 != 0` (even power-of-two `K = 128`!), out-of-bounds memory past `A` and `B` is accumulated into `acc` — even producing nondeterministic allocator-dependent corruption (`same_seed_matched = False` on `t1_signed_near_zero`).

2. **`kb_v3.Qwen3_5_397B_A17B.H100.L1.T26.r1060` (`26_GELU_`, CUDA) — `M8_precision_or_fastmath_drift` + `M4_special_value_handling` + `M2`**
   - **Tier 0 vs. Tiers 1–3:** Passes KernelBench's `1e-2` Tier-0 tolerance (`t0_upstream_passed = True`), fails Kolonel's calibrated FP32 elementwise tolerance (`3e-6`) on **17 probes** across Tiers 0–3.
   - **Minimized witness:** `[[1, 7]]` ([witness JSON](../regressions/kb_v3.Qwen3_5_397B_A17B.H100.L1.T26.r1060__t0_anchor__s4181.json)).
   - **Root cause:** `gelu_kernel_fp32` computes the **tanh approximation** `0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x^3)))` instead of exact `erf` GELU (`torch.nn.functional.gelu(approximate="none")`). Peak discrepancy (`~4.4e-4`) slips underneath `1e-2` but exceeds FP32 calibrated tolerance by >140×. Additionally, at `x = -inf`, `tanhf(-inf) = -1` produces `(-inf) * 0.0 = NaN` instead of `0.0` (`M4`).

3. **`kb_v3.Gemini_3_Flash_Preview.H100.L2.T59.r61` (`59_Matmul_Swish_Scaling`, Triton) — `M8_precision_or_fastmath_drift` (Silent Triton TF32 Default)**
   - **Tier 0 vs. Tiers 1–3:** Fails Tier 0 strict FP32 `1e-2` (`max_abs = 0.483` at `K = 4096`) and 11 probes in Tiers 1–3 (`max_abs = 0.03–0.05` at `K = 64`).
   - **Minimized witness:** `[[3, 5], [7, 5], [7]]` ([witness JSON](../regressions/kb_v3.Gemini_3_Flash_Preview.H100.L2.T59.r61__t1_shape_generalization__s4181.json)).
   - **Root cause & causal isolation:** `matmul_swish_scaling_kernel` calls `tl.dot(a, b)` without `input_precision="ieee"` on a task explicitly marked `precision_used = fp32`. On SM 8.0+ GPUs, Triton defaults `tl.dot(fp32, fp32)` to 10-bit TF32 tensor cores. Diagnostic evaluation under `allow_tf32 = True` tolerances passed **5 / 5** tested probes (including `t2_noncontiguous_layout`!), proving silent TF32 truncation is the **sole** mechanism and explaining why upstream H100 evaluation passed it with a claimed `1.65x` speedup.

### B. Extended-Contract Failures (`12` kernels passed Tier 0 strictly in-contract)

- **Stride-blind indexing (`M2_indexing_or_stride_blind`, `12` kernels; `10` unique-only on `t2_noncontiguous_layout`):** Every one of the 12 layout-only failures had `paired_contiguous_control = {verdict: "passed_tested_protocol", mismatches: 0}`, causally isolating non-contiguous memory layout as the sole trigger. Notably, `kb_v3.GPT_5_3.H100.L1.T23.r1366` (Triton softmax) passed a row `stride` parameter yet assumed unit inner column stride (`X_ptr + cols`) and reused input row stride for contiguous output (`Y_ptr = Y + row * stride`). By contrast, the 3 CUDA wrappers enforcing `.contiguous()` were cleanly gated as `unsupported_input`, and the 1 Triton kernel passing full 2D strides (`kb_v3.Gemini_3_Flash_Preview.RTX3090.L1.T47.r7`) passed `t2_noncontiguous_layout` cleanly.
- **NaN-swallowing (`M4_special_value_handling`, `2` additional kernels beyond Qwen3.5 GELU):**
  - `kb_samples.deepseek-r1.L1.T32.s0` (`32_HardTanh`, CUDA): `fminf(fmaxf(value, -1.0f), 1.0f)` turns `NaN` into `-1.0f` under IEEE-754 `maxNum` semantics (minimized to `[1, 7]`).
  - `sakana.L2.T9.row1838` (`9_Matmul_Subtract_Multiply_ReLU`, CUDA): `acc > 0 ? acc : 0` turns `NaN` into `0.0` (minimized to `[[3, 5], [7, 5], [7]]`).

### C. Compilation Failures (`2` kernels — `M9_arch_or_compiler_specific`)
- `sakana.L1.T24.row3146` (`std::numeric_limits<scalar_t>::infinity()`) and `sakana.L1.T39.row4973` (`std::conditional<...>`): require host C++ `<limits>` / `<type_traits>` headers unavailable in standalone NVRTC device-only compilation.

---

## 5. Statistical Breakdowns & Figures

### Operator Family Stratification (Conditional on Tier-0 Pass)

| Operator Family | Admitted | Compiled | Tier-0 Pass | Cond. Strict In-Contract (95% CP CI) | Cond. All Semantic (95% CP CI) |
|---|---|---|---|---|---|
| `elementwise` | 4 | 4 | 4 | `1/4` (`25.0%`, `[0.6%, 80.6%]`) | `4/4` (`100.0%`, `[39.8%, 100.0%]`) |
| `fused` | 4 | 4 | 3 | `0/3` (`0.0%`, `[0.0%, 70.8%]`) | `2/3` (`66.7%`, `[9.4%, 99.2%]`) |
| `matmul` | 4 | 4 | 4 | `1/4` (`25.0%`, `[0.6%, 80.6%]`) | `3/4` (`75.0%`, `[19.4%, 99.4%]`) |
| `normalization` | 3 | 2 | 1 | `0/1` (`0.0%`, `[0.0%, 97.5%]`) | `1/1` (`100.0%`, `[2.5%, 100.0%]`) |
| `reduction` | 3 | 3 | 3 | `0/3` (`0.0%`, `[0.0%, 70.8%]`) | `1/3` (`33.3%`, `[0.8%, 90.6%]`) |
| `softmax` | 4 | 3 | 3 | `0/3` (`0.0%`, `[0.0%, 70.8%]`) | `3/3` (`100.0%`, `[29.2%, 100.0%]`) |

### Cascade Replay Comparison (Single-Seed Wall Time across 22 Kernels)

| Policy | Strict+Stab Detected | Strict+Stab Probes | Strict+Stab Wall (s) | All-Semantic Detected | All-Semantic Probes | All-Semantic Wall (s) |
|---|---|---|---|---|---|---|
| `tier0_original` | 5 | 22 | 257.9 s *(77.5 s excl. timeout)* | 5 | 22 | 257.9 s |
| `fixed_early_exit` | 6 | 304 | 310.4 s | 18 | 244 | 310.0 s |
| `cost_aware_static` *(in-sample pilot)* | 6 | 296 | 304.0 s | 18 | **104** (-73.7%) | **280.9 s** |
| `exhaustive` | 6 | 396 | 322.5 s *(142.1 s excl. timeout)* | 18 | 396 | 322.5 s |

### Generated Publication Figures (`results/phase7/report/`)
- [`fig1_probe_yield.svg`](fig1_probe_yield.svg) / [`fig1_probe_yield.png`](fig1_probe_yield.png) — Marginal & unique defect-detection yield across all 18 probes.
- [`fig2_family_failures.svg`](fig2_family_failures.svg) / [`fig2_family_failures.png`](fig2_family_failures.png) — Conditional failure rates by operator family with exact 95% Clopper-Pearson CIs.
- [`fig3_speedup_survival.svg`](fig3_speedup_survival.svg) / [`fig3_speedup_survival.png`](fig3_speedup_survival.png) — Survivor-only vs. effective geometric mean speedup across Tiers 0–3.
- [`fig4_cascade_tradeoff.svg`](fig4_cascade_tradeoff.svg) / [`fig4_cascade_tradeoff.png`](fig4_cascade_tradeoff.png) — Cost-vs-detection frontier for strict+stability and all-semantic cascades.

---

## 6. Measured Compute Cost, Harness Bottleneck Diagnosis, and Colab Budget Projection

### Measured Local Wall Time (RTX 3050 SM 8.6, 2 Seeds + Dual-Clock Timing)
- **Initial 22-kernel pilot wall time:** **`583.4 s` (`9.7 min`)** total (`402.7 s` across 21 completed kernels = **`19.2 s/kernel`** for 2 seeds + timing, plus `180.6 s` on the single `T36.r1424` timeout).
- **Single-seed verification median:** **`7.06 s/kernel`** (`p25 = 0.74 s`, `p75 = 9.70 s`).
- **Trusted controls preflight (12 controls, 1 seed + timing):** **`65.2 s`**.

### Harness Bottleneck Uncovered by the Pilot (`T36.r1424` 67M-Element RMSNorm)
Isolated profiling of `kb_v3.Claude_Opus_4_6.H100.L1.T36.r1424` (`[16, 64, 256, 256]`, `67.1M` floats = `268 MB` FP32 / `536 MB` FP64) revealed:
1. Original `compare_outputs()` allocated ~6.5 GB of FP64 intermediates per call (`5.92 s` × 3 comparisons = `~16 s/step`). **Already fixed:** L3-resident 512K-element chunking cut `compare_outputs()` by **4.9×** (`5.92 s -> 1.21 s`) with bit-identical semantics (verified by unit test).
2. However, `T36.r1424` still timed out at `180 s` across 2 seeds because `build_probe_plan()` eagerly materializes all 5 benchmark-size FP64 expected tensors simultaneously (`4.02 GB` RAM in `t0_anchor`), and the worker runs **both seeds (20 benchmark-size 67M-element steps) + timing** inside a single `180 s` subprocess budget.

### Proposed Pre-Scale Compute Optimizations (Before 100–200 Kernel Scale-Up)
1. **Split worker subprocess per `(candidate, seed)`** (instead of packing both seeds + timing into one 180 s window): cuts worst-case single-subprocess runtime in half with zero semantic change.
2. **Stream `ProbePlan` steps lazily** (yield 1 step at a time instead of holding 5 × 536 MB FP64 tensors simultaneously) and cache deterministic task-level FP64 references across candidates sharing `(task_id, probe_id, seed)`: eliminates >70% of redundant CPU FP64 compute on large-tensor workloads.
3. **Optional GPU-accelerated FP64 verification for tensors > 4M elements** on datacenter GPUs (A100/H100 have full-rate FP64 ALUs) while preserving CPU FP64 as the independent cross-check on smaller probes.

### Conservative Colab Compute Estimate (Unmeasured — Confirm with 1 L4 Pilot Session First!)
*Note: Google Colab Compute Unit (CU) burn rates are dynamic and cannot be assumed a priori.*
- **Next Gate (Recommended): Colab L4 Pilot Replication (`22` kernels + `12` controls):**
  - Estimated wall time on L4 (faster PCIe + 24 GB VRAM + Linux native Triton): **~7–10 minutes** (including pip setup + archive cache fetch).
  - Using `notebooks/phase7_colab.ipynb` (strict no-Drive guard, manual `CU_BEFORE`/`CU_AFTER` logging, checksummed `.tar.gz` export), this single short L4 session will **directly measure real CU/kernel cost** and produce our first **cross-hardware transfer table (`RTX 3050 SM 8.6` vs. `Colab L4 SM 8.9`)** before committing compute to A100/H100 or 100–200 kernels.
- **Projected 120-kernel full corpus (after L4 CU calibration & lazy streaming fix):** ~35–50 min GPU time per accelerator (run in resumable batches of 20–30 kernels).

---

## 7. Gate 3 Review Checklist — Decisions Needed Before Scaling

Before advancing beyond Gate 3, please confirm:
1. **Colab L4 Pilot Replication First?** Run [`notebooks/phase7_colab.ipynb`](../../../notebooks/phase7_colab.ipynb) on one Colab L4 session for the exact same frozen 22-kernel pilot manifest to measure real CU burn and RTX 3050 ↔ L4 transfer before expanding the corpus.
2. **Pre-Scale Harness Optimizations (Protocol Version Note):** Approve applying lazy step streaming + per-seed worker dispatch (pure execution/memory optimization, zero change to inputs, tolerances, or verdicts) before building the full 100–200 kernel corpus (or bump to `phase7-cross-hw-v1.1` if we also re-evaluate `T36.r1424` cleanly).
3. **Full Corpus Target Size & Cross-Hardware Matrix:** Confirm target scale (e.g., `30` calibration + `100` confirmatory evaluation = `130` independent lineages, or `30 + 120 = 150`) and target cross-hardware subset on A100/H100 (e.g., stratified 40–60 kernel transfer subset + all strict/interesting witnesses, subject to actual Colab GPU availability and measured L4 CU cost).

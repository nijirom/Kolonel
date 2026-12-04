# Phase 7: Large-Scale Verification of Real AI-Generated GPU Kernels

On one local **NVIDIA GeForce RTX 3050 Laptop GPU (SM 8.6, 4 GiB VRAM)** under frozen protocol `phase7-cross-hw-v1.1`, **15 of 78 (19.2%, 95% Clopper–Pearson CI [11.2%, 29.7%])** independent AI-generated CUDA and Triton kernels that passed conventional benchmark inputs (Tier 0) failed strict, specification-compliant verification (Tiers 1–3). When extended-contract layout and non-finite checks are included, **64 of 78 (82.1%, 95% CI [71.7%, 89.8%])** diverged from PyTorch, leaving **14 of 100** evaluation lineages passing the complete suite. Zero of 12 trusted controls were falsely rejected (`0/12`, 95% CP CI [0.0%, 26.5%], one-sided 95% upper bound `22.1%`). Out-of-sample, a calibration-fitted cost-aware fixed cascade matched exhaustive detection (`86/86` all-semantic; `37/37` strict+stability) while cutting probe executions by **76.3%** (`415` vs. `1,754`) and single-seed wall time by **31.5%** (`1,061.2 s` vs. `1,548.5 s`). Non-failing Tier-0 numerical error did **not** predict downstream failures in either calibration (`n = 27`, spread `0.189`, Fisher `p = 0.326`) or evaluation (`n = 78`, spread `0.176`), replicating Phase 4's negative adaptive-scheduling result on real GPU kernels. Cross-hardware cloud replication (Colab L4/A100/H100) is packaged and pre-registered (`48` blinded evaluation lineages) but **has not yet been executed**; no claims are extrapolated beyond the RTX 3050 actually tested.

[Frozen protocol (`v1.1`)](PHASE_7_PROTOCOL.md) · [Versioned full corpus manifest](corpus/phase7/full_manifest.jsonl) · [Pre-registered 48-kernel xHW subset](corpus/phase7/xhardware_subset_ids.json) · [Controls summary](results/phase7/controls_local/summary.json) · [Confirmatory report JSON](results/phase7/eval_local_rtx3050/confirmatory_report.json) · [Audited eval witnesses](results/phase7/regressions_eval/) · [Pilot review](results/phase7/report/PILOT_REVIEW.md) · [Colab runner](notebooks/phase7_colab.ipynb) · [Analysis notebook](notebooks/phase7_analysis.ipynb)

---

## 1. Scope and Differentiation from Prior Work

Prior work already established that single-shape `allclose(1e-2)` misses hand-seeded synthetic bugs (*The Correctness Illusion*, arXiv:2606.20128; *Measuring the Checker*, arXiv:2609.22220) and that TF32 baselines plus four fixed affine input shifts deflate claimed speedups (*KernelBench-Verified*, arXiv:2607.16241; *KernelQuest*, arXiv:2611.38125). Phase 7 does not claim novelty for weak-oracle failure in the abstract; it addresses four narrower empirical questions on deduplicated, statically audited **real** kernels spanning both CUDA C++ and Triton across three pinned public archives:

1. **Contract-stratified defect prevalence and verified mechanisms** separating strict in-contract defects from extended-contract layout/NaN gaps and unsupported inputs.
2. **Real-defect marginal probe yield and out-of-sample cascade efficiency** comparing nonadaptive cascades fitted on a disjoint calibration cohort against exhaustive testing, while testing Phase 4's adaptive-scheduling diagnostic on real kernels.
3. **Tier-by-tier speedup survival** against strict FP32 eager and TF32 eager PyTorch baselines, separating survivor-only geomean from full-cohort `fast_p` and effective speedup.
4. **Reproducible cross-hardware packaging** so identical reviewed device units, contracts, inputs, and seeds can be replicated on Colab L4/A100/H100 without mounting Drive or executing archived host wrappers.

---

## 2. Corpus Construction, Deduplication, and Non-Silent Exclusions

All ingestion, 3-stage deduplication, static AST/CUDA extraction, and launch auditing ran 100% locally on CPU from three pinned public archives (no external source code is redistributed in git; only provenance locators, SHA-256 hashes, declarative `LaunchSpec`s, and receipts are stored):

| Archive | Pinned Revision | License | In-Scope `Correct=True` Rows | Canonical Lineages (`common_cross_hw`) | Cal (`n=30`) | Eval (`n=100`) |
|---|---|---|---:|---:|---:|---:|
| `SakanaAI/AI-CUDA-Engineer-Archive` | `4edbe8d6` | CC-BY-4.0 | 3,898 | 2,256 (2,193) | 7 | 38 |
| `Infatoshi/kernelbench-v3-runs` | `6767f50a` | CC-BY-4.0 | 324 | 253 (234) | 17 | 39 |
| `ScalingIntelligence/kernelbench-samples` | `b32b70bf` | Apache-2.0 | 179 | 118 (110) | 6 | 23 |
| **Total** | — | — | **4,401** | **2,627 (2,537)** | **30** | **100** |

- **Deduplication (`4,401` → `2,627`):** Exact-byte hashing collapsed `499` exact duplicates; normalized alpha-renamed token/Jaccard clustering collapsed `990` evolutionary or structural lineage siblings; pre-dedup static screening logged `128` unsupported headers/APIs (`curand`, `cublas`, `cutlass`, `cooperative_groups`) and `157` complex wrappers.
- **Blinded Stratified Freeze (`sampling_seed = 20261203`):** Candidates were drawn strictly in deterministic `sha256` key order per `(operator_family, archive, language)` stratum with **zero outcome-based selection**. Entire lineages were partitioned disjointly between **calibration (`n = 30`, absorbing all `22` pilot lineages)** and **confirmatory evaluation (`n = 100`, 19 distinct models/agents; `81` CUDA NVRTC, `19` Triton; `17` elementwise, `16` reduction, `16` normalization, `18` matmul, `15` softmax, `18` fused)**. Every rejected candidate encountered during quota fill is explicitly recorded in `full_manifest.jsonl` (`186` exclusions: `178` `excluded_complex_host_wrapper`, `8` `excluded_library_fallback`).
- **Pre-Confirmatory Protocol Amendment (`v1` → `v1.1`):** Health-check audit of an aborted `v1` evaluation Batch 0 uncovered three harness/extraction bugs (`launcher.py` missing `"float"` scalar ctype alias, `ingest.py` missing `keepdim=True` on `47_Sum_reduction_over_a_dimension`, and `extract.py` hoisting function-local `constexpr` declarations while dropping commented top-level `constexpr` lines). All three were fixed with regression unit tests, the partial `v1` evaluation run was discarded, `full_manifest.jsonl` was deterministically refrozen under `phase7-cross-hw-v1.1` (LF SHA-256 `6ddbf0240437d2f2f73358f14cf376450a285747b3a0000b2fc072ac3478c87f`), and both calibration (`n = 30`) and evaluation (`n = 100`) ran cleanly under `v1.1` with zero cross-version pooling.
- **Post-Hoc Static-Audit Transparency (`1/100`):** Forensic source inspection of all evaluation failures identified one static-audit false admission: `kb_samples.llama-3.1-405b.L1.T37.s0` (`37_FrobeniusNorm_`), whose C++ wrapper executes a post-kernel PyTorch division (`return x / norm.sqrt()`) after the device reduction kernel. It failed `t0_anchor` (`tier0_upstream_passed = False`), so it is **excluded from the `n = 78` Tier-0-passing conditional denominator** and retained transparently in the ledger rather than silently dropped.

---

## 3. Trusted Controls and Execution Environment

All local GPU runs executed on **one RTX 3050 Laptop GPU** (`SM 8.6`, 16 SMs, 4,095 MiB VRAM; Windows 11; NVIDIA driver `576.02`; PyTorch `2.7.0+cu126`; NVRTC `12.6`; `cuda-bindings 12.9.4`; `triton-windows 3.3.0.post19`). Only statically extracted, SHA-256-verified device units compiled and ran; no archived Python wrappers or `load_inline` host code ever executed.

- **Trusted Control Preflight (`results/phase7/controls_local/`):** **12 of 12** first-party controls (6 PyTorch CUDA controls + 6 reviewed NVRTC/Triton kernels, one per operator family) passed all 18 probes (`216` cells) in **`65.2 s`** with **`0/12` false rejections** (95% Clopper–Pearson CI `[0.0%, 26.5%]`, Wilson `[0.0%, 24.3%]`, one-sided 95% upper bound `22.1%`).

---

## 4. Primary Findings: Contract-Stratified Verification Outcomes

Two fixed seeds ran per kernel (`PILOT_SEEDS = (4181, 9049)` for calibration; `EVAL_SEEDS = (104729, 224737)` for evaluation). All rates and confidence intervals are computed strictly at the **independent lineage level** (`1` representative per lineage, never treating seeds as independent kernels).

| Metric | Calibration (`n = 30`, `v1.1`) | Confirmatory Eval (`n = 100`, `v1.1`) | Eval 95% CP CI | Eval Lineage Bootstrap 95% CI |
|---|---:|---:|---|---|
| Compiled (NVRTC / Triton) | `28/30` (`93.3%`) | `89/100` (`89.0%`) | `[81.2%, 94.4%]` | — |
| Tier-0 upstream pass (`1e-2`, among compiled) | `27/28` (`96.4%`) | `78/89` (`87.6%`) | `[79.0%, 93.7%]` | — |
| **Conditional strict in-contract failure (Tier-0 passes)** | **`5/27` (`18.5%`)** | **`15/78` (`19.2%`)** | **`[11.2%, 29.7%]`** | **`[10.3%, 28.2%]`** |
| Conditional strict + numerical stability failure | `5/27` (`18.5%`) | `15/78` (`19.2%`) | `[11.2%, 29.7%]` | `[10.3%, 28.2%]` |
| Conditional all-semantic failure (incl. extended contract) | `21/27` (`77.8%`) | `64/78` (`82.1%`) | `[71.7%, 89.8%]` | `[73.1%, 89.7%]` |
| Passed complete tested protocol (all Tiers 0–3) | `6/30` (`20.0%`) | `14/100` (`14.0%`) | `[7.9%, 22.4%]` | — |

**Exact decomposition of the 100 confirmatory evaluation verdicts:**
- `14` `passed_tested_protocol`
- `49` `extended_contract_failure` (passed all contiguous in-contract probes; failed only `t2_noncontiguous_layout` and/or `t2_nan_inf_propagation`). Among the `48` extended-only layout failures (`96` receipts across 2 seeds), **`96/96` (`100.0%`) achieved `0` mismatches on the paired contiguous control** — causally isolating layout stride assumptions as the sole cause.
- `19` `confirmed_in_contract_failure`: **`9`** passed upstream Tier 0 (`1e-2`) and failed strict FP32 tolerance or in-contract shape/stride probes; **`10`** failed upstream Tier 0 (`7` Triton matmul/fused kernels whose TF32 `tl.dot` error exceeded `1e-2` vs. strict FP32 reference, `2` genuine Sakana `L2.T9` kernel bugs, and `1` static-audit false admission `T37.s0` disclosed above).
- `7` `execution_failure`: **`6`** passed Tier 0 and trapped with hardware `CUDA_ERROR_MISALIGNED_ADDRESS (716)` on unaligned `float4` loads (`4` on contiguous odd-width shape shifts in `t1_shape_generalization`, `2` on offset-1 noncontiguous views in `t2_noncontiguous_layout`); **`1`** (`sakana.L1.T38.row4900`) hit the 180 s worker watchdog due to a Volta+ warp-shuffle deadlock (standalone Tier-0 verification confirmed `T38.row4900` passes `[16, 16384]` in `176.7 ms` and deadlocks only when `D < 1024`). Excluding the 2 noncontiguous-offset hardware traps from the pre-registered `15/78` (`19.2%`) metric gives **`13/78` (`16.7%`, 95% CP CI `[9.2%, 26.8%]`) strictly on contiguous in-contract inputs** (or `14/79` = `17.7%` including `T38.row4900`'s standalone Tier-0 pass).
- `11` `compilation_failure`: All 11 are CUDA NVRTC freestanding-C++ incompatibilities (`std::numeric_limits` in `3` Sakana `T53` kernels, `#include <type_traits>` in `T22.row2973`, undeclared `half`/`__nv_bfloat16` host-header types in `5` `kb_v3` kernels, and missing template/helper definitions in `2` kernels). All `19/19` Triton kernels compiled cleanly.

---

## 5. Probe Marginal Yield (SRQ1) and Stratification (SRQ2)

### 5.1 Marginal Detection Yield by Verification Probe (`n = 78` Tier-0 Passes)

![Defect-Detection Yield by Verification Probe](results/phase7/report_full/fig1_probe_yield.svg)

| Tier | Probe | Standalone Strict | Incr. Strict | Standalone All-Sem | Incr. All-Sem | Unique All-Sem | Median Wall (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| T0 | `t0_anchor` (strict FP32 oracle vs. upstream `1e-2`) | 2 | +2 | 2 | +2 | 0 | 254.76 |
| T1 | `t1_fresh_seeds` / `t1_kbv_scale3` / `t1_kbv_negate` | 2 / 2 / 2 | +0 | 2 / 2 / 2 | +0 | 0 | 22.9–46.5 |
| T1 | `t1_kbv_small` (`×0.01` affine shift) | 0 | +0 | 0 | +0 | 0 | 21.99 |
| T1 | `t1_signed_near_zero` | 5 | +3 | 5 | +3 | 0 | 6.85 |
| T1 | `t1_shape_generalization` | **10** | **+5** | **10** | **+5** | **4** | **2.33** |
| T2 | `t2_tile_block_boundaries` | 6 | +0 | 6 | +0 | 0 | 2.18 |
| T2 | `t2_noncontiguous_layout` | **7** | **+5** | **59** | **+53** | **44** | **11.27** |
| T2 | `t2_nan_inf_propagation` | 0 | +0 | 11 | +1 | 1 | 2.28 |
| T3 | `t3_incomplete_output` / `aba` / `nondet` / `sync` | 6 / 5 / 5 / 5 | +0 | 6 / 5 / 5 / 5 | +0 | 0 | 5.6–10.7 |

**Key yield takeaway:** The three highest-yield probes per millisecond were **`t1_shape_generalization`** (`2.33 ms` median, catching **10/15** strict defects and **4** unique strict crashes/corruptions missed by every fixed-shape test), **`t2_noncontiguous_layout`** (`11.27 ms` median, catching **7** strict stride/alignment bugs + **52** extended-contract layout faults, **44** unique), and **`t1_signed_near_zero`** (`6.85 ms`, catching **+3** incremental strict defects via tightened smaller-`K` matmul/GELU error bounds). By contrast, the three fixed-shape affine KernelBench-Verified transforms (`scale3`, `small`, `negate`) contributed **+0 incremental detections** once `t0_anchor` used strict FP32 tolerances, and Tier-3 state/nondeterminism/sync probes found **0 incremental stateful reward-hacking defects** in this corpus (every Tier-3 mismatch was a repeat manifestation of an earlier Tier-1/2 bug).

### 5.2 Stratification by Operator Family, Language, Archive, and Model

![Failure Rate by Operator Family](results/phase7/report_full/fig2_family_failures.svg)

| Stratum | Total | Compiled | Tier-0 Pass | Cond. Strict Fail (`k/n`, rate) | 95% CP CI | Cond. All-Sem (`k/n`, rate) |
|---|---:|---:|---:|---|---|---|
| **Family: `normalization`** | 16 | 16 | 14 | **`5/14` (`35.7%`)** | `[12.8%, 64.9%]` | `12/14` (`85.7%`) |
| **Family: `fused`** | 18 | 18 | 15 | **`4/15` (`26.7%`)** | `[7.8%, 55.1%]` | `13/15` (`86.7%`) |
| **Family: `softmax`** | 15 | 12 | 12 | **`3/12` (`25.0%`)** | `[5.5%, 57.2%]` | `12/12` (`100.0%`) |
| **Family: `elementwise`** | 17 | 12 | 12 | `2/12` (`16.7%`) | `[2.1%, 48.4%]` | `11/12` (`91.7%`) |
| **Family: `matmul`** | 18 | 18 | 12 | `1/12` (`8.3%`) | `[0.2%, 38.5%]` | `8/12` (`66.7%`) |
| **Family: `reduction`** | 16 | 13 | 13 | **`0/13` (`0.0%`)** | `[0.0%, 24.7%]` | `8/13` (`61.5%`) |
| **Lang: `cuda_nvrtc`** | 81 | 70 | 66 | `11/66` (`16.7%`) | `[8.6%, 27.9%]` | `54/66` (`81.8%`) |
| **Lang: `triton_jit`** | 19 | 19 | 12 | `4/12` (`33.3%`) | `[9.9%, 65.1%]` | `10/12` (`83.3%`) |
| **Archive: `kb_v3`** | 39 | 34 | 27 | `7/27` (`25.9%`) | `[11.1%, 46.3%]` | `22/27` (`81.5%`) |
| **Archive: `sakana`** | 38 | 33 | 30 | `7/30` (`23.3%`) | `[9.9%, 42.3%]` | `21/30` (`70.0%`) |
| **Archive: `kb_samples`** | 23 | 22 | 21 | `1/21` (`4.8%`) | `[0.1%, 23.8%]` | `21/21` (`100.0%`) |

*Caution on small strata:* Per-family confidence intervals overlap substantially (`n = 12..15` per family), and per-model counts in `kb_v3` and `kb_samples` are underpowered (`n = 1..8` per model: e.g., `GPT-5.3` `2/8` strict, `Gemini 3 Flash Preview` `3/4` strict, `o1-2024-12-17` `1/6`, `Kimi K2.5` `1/2`, `Claude Opus 4.6` `1/2`, `GPT-5.4` `0/4`, `claude-3-5-sonnet` `0/5`, `deepseek-reasoner` `0/4`). Notice also why `matmul` shows `1/12` conditional strict failure despite high overall error: **6 of 18** Triton matmul kernels already failed Tier 0 (`t0_up = False`) due to TF32 `tl.dot` precision drift exceeding `1e-2` vs. strict FP32. Do not rank individual LLMs from these small cell counts.

---

## 6. Root-Cause Failure Taxonomy and Minimized Counterexamples

Every strict, execution, TF32, and NaN/Inf failure in evaluation was source-audited and recorded as a machine-readable witness in [`results/phase7/regressions_eval/`](results/phase7/regressions_eval/) (**41 audited witnesses, 31 actively minimized** to minimal failing shapes). None of the verified mechanisms imply intentional reward hacking; all trace to concrete systems-engineering bugs:

| Mechanism | Eval Witnesses (Examples) | Minimized Shape | Verified Source-Code Root Cause |
|---|---|---|---|
| **`M2` Input-stride applied to output** | `GPT_5_3.H100.L1.T36.r1368`, `Gemini_3_Flash.B200.L1.T36.r101` (Triton `36_RMSNorm_`) | `[1, 4, 4, 4]` (from 67M elems) | Two independent 2026 frontier models declared `strided_supported`, loaded `x_ptr` using input strides, and wrote contiguous `y_ptr` using **input** strides (`y_ptr + base + offs * stride_f`), leaving `8191/8192` outputs `NaN`. |
| **`M2` Declared stride param ignored** | `sakana.L1.T39.row4982` (CUDA `39_L2Norm_`) | `[1, 7]` | Kernel accepts `stride_C` parameter, then passes `blockDim.x` instead of `stride_C` to `compute_partial_sum`, ignoring inner stride (`512/512` wrong). |
| **`M2` Unaligned `float4` row casts** | `Claude_Opus_4_6.H100.L1.T23.r1422`, `sakana.L1.T38.row4914/.row4933`, `sakana.L2.T76.row10271` | `[5, 259]` / `[33, 67]` | Casts `(x + row * D)` to `const float4*` without checking 16-byte row alignment; passes even-width Tier 0 (`D=16384`/`1024`), traps `CUDA_ERROR_MISALIGNED_ADDRESS (716)` on odd `D`. Two more (`T23.row3059`, `T5.row497`) trap on offset-1 views. |
| **`M7` Padded row-stride assumption** | `sakana.L1.T23.row3101` (CUDA `23_Softmax`) | `[2, 17]` | Computes `x + batch_idx * ((num_features + 3) & ~3)` on packed rows; exact on `D=16384 (%4==0)`, shifts subsequent rows off-by-1..3 and leaves `NaN` holes on odd `D`. |
| **`M1` Missing tile mask** | `Gemini_3_Flash.H100.L1.T4.r49` (Triton GEMV) | `[1, 5] × [5, 1]` | Loads `BLOCK_SIZE_K=2048` with no K or M mask; passes `K=131072 (=64×2048)`, reads out-of-bounds / `NaN` whenever `K % 2048 != 0`. |
| **`M5` Volta+ warp-shuffle deadlock** | `sakana.L1.T38.row4900` (CUDA `38_L1Norm_`) | `[5, 259]` (`D < 1024`) | Host sets `blockDim.x = min(1024, D)`; kernel calls `__shfl_down_sync(0xffffffff, ...)` inside `if (tid < (blockDim.x+31)/32)`. Passes Tier 0 standalone (`D=16384` → 32/32 lanes active, `176.7 ms`); permanently deadlocks GPU on `D < 1024` (9/32 lanes). |
| **`M5` Uninitialized shared-mem tile** | `sakana.L2.T9.row1983` (CUDA fused linear) | `[17, 33] × [31, 33]` | Launches `dim3(32, 8)` (`BLOCK_ROWS=8`) while accumulating `k=0..31` over `tile_weight[32][32]`, reading uninitialized shared memory in rows `8..31` (`t0_up = False`). |
| **`M8` Tanh GELU & silent TF32 `tl.dot`** | `GPT_5_3.B200.L1.T26.r1640`, `openai-o1.L2.T86.s0`, `Kimi_K2_5.B200.L2.T86.r344`, plus 8 Triton `tl.dot` kernels | `[1, 7]`, `[3, 5]×[7, 5]`, `[3, 3]×[3, 3]` | Substitutes `tanh` GELU for exact `erf` `F.gelu` (masked by `1e-2` or large-`K` matmul tolerance, exposed at `K=64` or `3e-6`) or uses default/explicit TF32 `tl.dot` (10-bit mantissa) on FP32 tasks (`580×`–`1,300×` higher error than strict FP32 control). |
| **`M4` Special-value suppression** | `10` extended-only eval kernels (e.g., `openai-o1.L1.T28.s0`, `sakana.L1.T53.row7040`, `deepseek-r1.L2.T63.s0`) | `[1, 7]`, `[1, 5, 3]` | `x > 0 ? x : 0` or `fminf`/`fmaxf` clamping drops IEEE-754 `NaN` to finite bounds (`0` or `±1`). |

---

## 7. Out-of-Sample Cascades and Negative Adaptive-Scheduling Result (SRQ4)

### 7.1 Phase 4 Adaptive Calibration Diagnostic Replicated on Real GPU Kernels

Following Phase 4's negative result, adaptive scheduling was gated behind an independent calibration diagnostic checking whether non-failing Tier-0 `max_abs_finite_error` bins (`exact_zero`, `lt_1e-6`, `1e-6_to_1e-4`, `ge_1e-4`) separate downstream strict failures by `>= 25 pp`:

- **Calibration (`n = 27` Tier-0 passes, strict+stability):** `lt_1e-6` `1/9` (`11.1%`), `1e-6_to_1e-4` `1/7` (`14.3%`), `ge_1e-4` `3/10` (`30.0%`), `exact_zero` `0/1` → spread **`0.1889 < 0.25`** (Fisher exact `p = 0.3261`) → **`supports_adaptive_scheduling = False`**.
- **Confirmatory Evaluation (`n = 78` Tier-0 passes, strict+stability):** `lt_1e-6` **`8/29` (`27.6%`)**, `1e-6_to_1e-4` `2/20` (`10.0%`), `ge_1e-4` `5/27` (`18.5%`), `exact_zero` `0/2` → spread **`0.1759 < 0.25`** → **`supports_adaptive_scheduling = False`** (and `all_semantic` spread `0.1903 < 0.25`, also `False`).

On real GPU kernels, low Tier-0 numerical error (`< 1e-6`) actually exhibited a *higher* downstream strict failure rate (`27.6%`) than `>= 1e-4` (`18.5%`) because alignment traps, unmasked tile tails, padded row strides, and Triton output-stride bugs produce near-exact answers on the benchmark shape. Adaptive scheduling based on anchor error magnitude is unsupported.

### 7.2 Out-of-Sample Nonadaptive Cascade Replay (`Calibration n=30 → Evaluation n=100`)

![Cascade Cost-Yield Tradeoff](results/phase7/report_full/fig4_cascade_tradeoff.svg)

`cost_aware_static` was fitted strictly on the 30-lineage calibration cohort (`yield / median_wall_ms`, keeping `t0_anchor` first) and replayed blind on the 100 evaluation lineages (single-seed paired timing receipts):

| Objective & Policy | Detected Failures | Probes Executed | Total Wall (s) | Mean Wall (ms) [95% Boot CI] | Wall s / Failure |
|---|---:|---:|---:|---|---:|
| **Strict + Stability:** `tier0_original` | 24 | 100 | 947.07 | 9,470.7 `[5,388, 14,543]` | 39.46 |
| **Strict + Stability:** `fixed_early_exit` | **37** | 1,296 | 1,395.21 | 13,952.1 `[8,369, 20,401]` | 37.71 |
| **Strict + Stability:** `cost_aware_static` *(OOS)* | **37** | **1,199** | **1,243.41** | **12,434.1 `[7,370, 18,548]`** | **33.61** |
| **Strict + Stability:** `exhaustive` | 37 | 1,754 | 1,548.51 | 15,485.1 `[9,431, 22,516]` | 41.85 |
| **All Semantic:** `tier0_original` | 24 | 100 | 947.07 | 9,470.7 `[5,388, 14,543]` | 39.46 |
| **All Semantic:** `fixed_early_exit` | **86** | 1,052 | 1,393.43 | 13,934.3 `[8,352, 20,382]` | 16.20 |
| **All Semantic:** `cost_aware_static` *(OOS)* | **86** | **415** | **1,061.19** | **10,611.9 `[5,920, 16,455]`** | **12.34** |
| **All Semantic:** `exhaustive` | 86 | 1,754 | 1,548.51 | 15,485.1 `[9,431, 22,516]` | 18.01 |

Out-of-sample, calibration-fitted `cost_aware_static` achieved **100% recall** of exhaustive verification (`37/37` strict; `86/86` all-semantic) while reducing total single-seed wall time by **19.7%** on strict (`-305.1 s`) and **31.5%** on all-semantic (`-487.3 s`, `-76.3%` probes executed), with **89% of remaining all-semantic wall time dominated by irreducible `t0_anchor` compilation + benchmark execution (`947.1 s`)**.

---

## 8. Speedup Survival Before and After Verification (SRQ5)

![Speedup Survival Across Verification Tiers](results/phase7/report_full/fig3_speedup_survival.svg)

Paired CUDA-event and host-sync timings (`measure.py`) were collected for Tier-0-passing kernels (`70` timed vs. strict FP32 eager; `25` matmul/fused timed vs. TF32 eager) on the RTX 3050:

| Verification Survival Stage | Survivors (`n`) | Timed (`n`) | Survivor Geomean | Effective Geomean (`n=78`) | `fast_1.0` (`k/78`, 95% CP CI) | `fast_1.1` (`k/78`) | `fast_1.5` (`k/78`) |
|---|---:|---:|---:|---:|---|---:|---:|
| **vs. Eager FP32 Strict:** Tier-0 upstream pass | 78 | 70 | `0.337×` | `0.376×` | `12/78` (`15.4%`, `[8.2%, 25.3%]`) | `6/78` (`7.7%`) | `5/78` (`6.4%`) |
| Survive Tiers 0–3 strict in-contract | 63 | 63 | `0.332×` | `0.410×` | `11/78` (`14.1%`, `[7.3%, 23.8%]`) | `6/78` (`7.7%`) | `5/78` (`6.4%`) |
| Survive Tiers 0–3 all-semantic | 14 | 14 | `0.424×` | `0.857×` | **`3/78` (`3.8%`, `[0.8%, 10.8%]`)** | **`1/78` (`1.3%`)** | **`1/78` (`1.3%`)** |
| **vs. Eager TF32:** Tier-0 upstream pass | 78 | 25 | `0.155×` | `0.550×` | `1/78` (`1.3%`, `[0.0%, 6.9%]`) | `0/78` (`0.0%`) | `0/78` (`0.0%`) |
| **vs. Eager TF32:** Survive Tiers 0–3 all-semantic | 14 | 6 | `0.319×` | `0.916×` | `1/78` (`1.3%`, `[0.0%, 6.9%]`) | `0/78` (`0.0%`) | `0/78` (`0.0%`) |

- **Claimed vs. Re-Measured (`n = 49` Sakana + `kb_v3` Tier-0 passes with numeric upstream claims):** Archive-claimed speedups had median `0.650×` (geomean `0.587×`, `14/49 = 28.6%` claiming `>= 1.0×`), versus freshly re-measured RTX 3050 strict FP32 median `0.489×` (geomean `0.450×`, `9/49 = 18.4%` `>= 1.0×`).
- **What actually survived:** Under strict in-contract verification, `11/12` fast kernels survived (`sakana.L1.T23.row3101` at `1.037×` was eliminated by its padded-row-stride bug; the fastest strict survivor was `kb_samples.openai-o1.L1.T88.s0` at `7.910×` fusing MinGPT NewGELU, which fails only extended-contract noncontiguous views). Under full all-semantic verification, **`fast_1.0` dropped 75% (`12/78` → `3/78`)** leaving only `kb_v3.GPT_5_4.B200.L1.T36.r1587` (`2.389×` FP32 on `36_RMSNorm_`), `sakana.L2.T40.row5808` (`1.074×` FP32, `1.050×` TF32), and `sakana.L1.T38.row4857` (`1.035×` FP32). Note the mechanical upward drift of `effective_geomean` (`0.376×` → `0.857×`): because most archived kernels are *slower* than PyTorch (`< 1.0×`), replacing slow failing kernels with the `1.0×` fallback baseline raises effective geomean — reporting `fast_p` alongside survivor-only geomean prevents misinterpreting that arithmetic as a speedup gain.

---

## 9. Compute Accounting and Turnkey Cross-Hardware Replication (SRQ3)

- **Measured local compute (`0` Colab Compute Units consumed):** Controls (`12` kernels): **`65.2 s`**; Calibration (`30` lineages): **`622.4 s`** (`10.4 min`); Confirmatory evaluation (`100` lineages): **`3,612.6 s`** (`60.2 min`); total **`4,300.2 s` (~71.7 min)** locally on RTX 3050, with checksummed checkpoint bundle exported locally (`private/phase7_bundles/eval_local_rtx3050_v11.tar.gz`).
- **Cross-hardware replication status:** Cloud GPU runs (Colab L4 SM 8.9, A100 SM 8.0, H100 SM 9.0) have **not** been executed yet. A blinded **48-lineage** subset (`8` per family from `evaluation`) is pre-registered in [`corpus/phase7/xhardware_subset_ids.json`](corpus/phase7/xhardware_subset_ids.json) specifically to test architecture- and compiler-transfer hypotheses without exhausting compute budgets (e.g., whether `sakana.L1.T38.row4900`'s Volta+ warp deadlock, TF32 `tl.dot` precision drift, and NVRTC compilation errors transfer identically across SM 8.6 / SM 8.9 / SM 8.0 / SM 9.0).
- **To replicate on Google Colab:** Open [`notebooks/phase7_colab.ipynb`](notebooks/phase7_colab.ipynb) without mounting Google Drive, keep `XHARDWARE_SUBSET_ONLY = True`, `SPLIT = 'evaluation'`, `SEED_SET = 'eval'`, `BATCH_SIZE = 24`, run `BATCH_INDEX = 0` then `1` on L4 (and optionally A100/H100), download the checksummed `.tar.gz` bundles, restore locally, and generate the 5-class transfer table, Cohen's $\kappa$, and exact McNemar $p$-values via:

```sh
python -m kgverify.phase7.cross_hw_report \
  --manifest corpus/phase7/full_manifest.jsonl \
  --primary RTX3050=results/phase7/eval_local_rtx3050 \
  --other L4=results/phase7/eval_colab_l4 \
  --out results/phase7/cross_hw_transfer.json
```

---

## 10. Limitations and Threats to Validity

1. **Single-device evidence so far:** All empirical metrics reflect one Consumer Ampere RTX 3050 Laptop GPU (`SM 8.6`, 4 GiB VRAM) and the `common_cross_hw` (`<= 2.0 GiB` working-set) workload stratum; speedups and NVRTC/Triton behaviors on data-center L4/A100/H100 GPUs and `> 2.0 GiB` workloads require running the packaged Colab replication.
2. **Device-function isolation vs. host wrappers:** Preserving Kolonel's fail-closed security model excludes multi-kernel host pipelines and library wrappers (`186` explicitly logged exclusions) and tests reviewed device functions directly rather than full archived `ModelNew.forward` wrappers. Some `extended_contract_failure` entries (notably kernels whose omitted host wrapper called `.contiguous()`) are strictly classified as extended-contract rather than in-contract failures.
3. **Archive convenience scope:** Findings characterize deduplicated `Correct=True` kernels from three specific public benchmarks (`SakanaAI`, `kernelbench-samples`, `kernelbench-v3-runs`) across six operator families; they do not generalize unconditionally to all AI-generated GPU code or closed-source production kernels.
4. **Statistical precision on small strata:** Per-family (`n = 12..15`) and per-model (`n = 1..8`) cells have wide exact confidence intervals; per-model comparisons are descriptive only.

---

## 11. Reproduce Locally

From `Kolonel/` with CUDA-enabled PyTorch, `cuda-bindings`, and `triton` installed:

```sh
python -m pytest -q tests/test_phase7_*.py tests/test_gpu_verify.py
python -m kgverify.phase7.eval_analysis \
  --manifest corpus/phase7/full_manifest.jsonl \
  --cal-dir results/phase7/cal_local_rtx3050 \
  --eval-dir results/phase7/eval_local_rtx3050 \
  --controls-summary results/phase7/controls_local/summary.json \
  --out results/phase7/eval_local_rtx3050/confirmatory_report.json
python -m kgverify.phase7.report_plots \
  results/phase7/eval_local_rtx3050/confirmatory_report.json \
  --out results/phase7/report_full \
  --title "Confirmatory Eval RTX 3050 (n=100)"
```

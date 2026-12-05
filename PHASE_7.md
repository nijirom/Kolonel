# Phase 7: Large-Scale Cross-Hardware Verification of Real AI-Generated GPU Kernels

Across **100 independent AI-generated CUDA and Triton lineages** on a local **NVIDIA GeForce RTX 3050 Laptop GPU (`SM 8.6`, 4 GiB VRAM)** under frozen protocol `phase7-cross-hw-v1.1`, **15 of 78 (19.2%, 95% Clopper–Pearson CI [11.2%, 29.7%])** kernels that passed conventional benchmark inputs (Tier 0) failed strict, specification-compliant verification (Tiers 1–3). Including extended-contract layout and non-finite checks, **64 of 78 (82.1%, 95% CI [71.7%, 89.8%])** diverged from PyTorch, leaving **14 of 100** passing the complete suite. Zero of 12 trusted controls were falsely rejected on any tested GPU (**`0/12` on RTX 3050 `SM 8.6`, `0/12` on NVIDIA L4 `SM 8.9`, and `0/12` on Tesla T4 `SM 7.5`**). Out-of-sample, a calibration-fitted cost-aware fixed cascade matched exhaustive detection (`86/86` all-semantic; `37/37` strict+stability) while cutting probe executions by **76.3%** (`415` vs. `1,754`) and single-seed wall time by **31.5%** (`1,061.2 s` vs. `1,548.5 s`), whereas non-failing Tier-0 numerical error failed to support adaptive scheduling in both calibration (`n = 27`, spread `0.189`, Fisher `p = 0.326`) and evaluation (`n = 78`, spread `0.176`), replicating Phase 4's negative result on real GPU kernels. Replicating the pre-registered blinded **48-lineage cross-hardware subset** across three NVIDIA architectures revealed **100.0% agreement (`48/48` lineages; `1,641/1,641` probe–seed cells; $\kappa = 1.000$)** between Ampere (`RTX 3050 SM 8.6`, Windows, CUDA `12.6`, Triton `3.3`) and Ada Lovelace (`NVIDIA L4 SM 8.9`, Linux, CUDA `13.0`, Triton `3.8`), versus **93.8% agreement (`45/48`; $\kappa = 0.829$; McNemar $p = 0.250$)** against Turing (`Tesla T4 SM 7.5`, running the **exact same Linux/CUDA 13.0/PyTorch 2.14.1/Triton 3.8 stack as L4**, with `2,402/2,402 = 100.0%` bit-identical inputs): **three Triton `tl.dot` kernels passed every probe on Turing `SM 7.5` (FP32 fallback) and failed strict FP32 tolerances by `358×`–`1,177×` on Ampere/Ada (`SM 8.6`/`8.9`, hardware TF32 Tensor Cores)**. Cloud A100 was unavailable (Colab auto-reassigned to L4) and H100 was not run; no claims are extrapolated beyond `SM 7.5`, `SM 8.6`, and `SM 8.9`.

[Frozen protocol (`v1.1`)](PHASE_7_PROTOCOL.md) · [Versioned full corpus manifest](corpus/phase7/full_manifest.jsonl) · [Pre-registered 48-kernel xHW subset](corpus/phase7/xhardware_subset_ids.json) · [Controls summary](results/phase7/controls_local/summary.json) · [Confirmatory report JSON](results/phase7/eval_local_rtx3050/confirmatory_report.json) · [Cross-HW: RTX3050 vs L4](results/phase7/cross_hw_rtx3050_vs_l4.json) · [Cross-HW: L4 vs T4](results/phase7/cross_hw_l4_vs_t4.json) · [Cross-HW: RTX3050 vs T4](results/phase7/cross_hw_rtx3050_vs_t4.json) · [Audited eval witnesses](results/phase7/regressions_eval/) · [Pilot review](results/phase7/report/PILOT_REVIEW.md) · [Colab runner](notebooks/phase7_colab.ipynb) · [Analysis notebook](notebooks/phase7_analysis.ipynb)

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
| **`M8` Tanh GELU, silent TF32 `tl.dot`, & swapped `N`/`K` unpack** | `GPT_5_3.B200.L1.T26.r1640`, `openai-o1.L2.T86.s0`, `Kimi_K2_5.B200.L2.T86.r344`, plus 8 Triton `tl.dot` kernels (incl. `Gemini_3_Flash.B200.L2.T86.r123`) | `[1, 7]`, `[3, 5]×[7, 5]`, `[3, 3]×[3, 3]` | Substitutes `tanh` GELU for exact `erf` `F.gelu` (masked by `1e-2` or large-`K` matmul tolerance) or uses default/explicit TF32 `tl.dot` (10-bit mantissa) on FP32 tasks (`358×`–`1,177×` higher error on Ampere/Ada vs. Turing FP32 fallback). `T86.r123` additionally unpacks `K_weight, N = self.linear.weight.shape` backwards (invisible on KB-v3's square `4096×4096`, leaving `65,536/131,072` right-half outputs unwritten `NaN` on rectangular `128×512 × 1024×512`). |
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

## 9. Cross-Hardware Replication Across Three GPU Architectures (SRQ3) and Compute Accounting

We replicated the pre-registered blinded **48-lineage** evaluation subset (`8` per family in [`corpus/phase7/xhardware_subset_ids.json`](corpus/phase7/xhardware_subset_ids.json)) across **three distinct NVIDIA microarchitectures** using identical SHA-256-verified device units, `LaunchSpec`s, contracts, and evaluation seeds (`104729, 224737`), without mounting Google Drive or executing archived host wrappers. Cloud A100 was unavailable at test time (Google Colab auto-reassigned A100 requests to L4) and H100 was not executed; results below strictly cover the three tested devices.

![Cross-Hardware Transfer Across 3 Architectures](results/phase7/report_full/fig5_cross_hardware.svg)

### 9.1 Hardware Environments, Trusted Controls, and Measured Compute

| Device & Microarchitecture | Host OS & Software Stack | Controls (`0` false rej.) | Lineages | Measured GPU Wall Time | Colab CU Accounting |
|---|---|---:|---:|---:|---|
| **RTX 3050 Laptop** (`SM 8.6`, Ampere, 4 GiB) | Windows 11, Driver `576.02`, CUDA `12.6`, NVRTC `12.6`, PyTorch `2.7.0+cu126`, Triton `3.3.0.post19` | `12/12` (`65.2 s`) | `30` cal + `100` eval | `4,300.2 s` (`71.7 min`) | `0` CUs (local GPU) |
| **NVIDIA L4** (`SM 8.9`, Ada Lovelace, 22 GiB) | Linux `6.6`, Driver `580.82.07`, CUDA `13.0`, NVRTC `13.0`, PyTorch `2.14.1+cu130`, Triton `3.8.0` | `12/12` (`40.6 s`) | `48` xHW eval | `1,559.6 s` (`26.0 min`) | `CU_BEFORE = 200.0` (balance `190.16` before T4 run) |
| **Tesla T4** (`SM 7.5`, Turing, 15 GiB) | **Identical to L4:** Linux `6.6`, Driver `580.82.07`, CUDA `13.0`, NVRTC `13.0`, PyTorch `2.14.1+cu130`, Triton `3.8.0` | `12/12` (`47.7 s`) | `48` xHW eval | `1,656.7 s` (`27.6 min`) | Observed rate `~2.17 CU/hr` (`batch0`: `190.16 → 187.00` = `3.16 CUs` logged) |

### 9.2 Pairwise Verdict Agreement and Controlled Pure-Silicon Discrepancy Isolation

| Hardware Pair | Software Stack Difference | Exact 8-Class Agreement (`k/48`, 95% CP CI) | Cohen's $\kappa$ | McNemar $p$ | Cell-Level Agreement (`k/1,641`) | Transfer Breakdown (`48` Lineages) |
|---|---|---|---:|---:|---:|---|
| **RTX 3050 (`SM 8.6`) vs. L4 (`SM 8.9`)** | Windows/CUDA 12.6/PyTorch 2.7/Triton 3.3 vs. Linux/CUDA 13.0/PyTorch 2.14/Triton 3.8 | **`48/48` (`100.0%`, `[92.6%, 100.0%]`)** | **`1.000`** | `1.000` | **`1,641/1,641` (`100.00%`)** | `33` hw-independent fail, `5` NVRTC compile fail, `10` pass |
| **L4 (`SM 8.9`) vs. T4 (`SM 7.5`)** | **Zero** (identical Linux/Driver/CUDA 13.0/PyTorch 2.14.1/Triton 3.8; `2,402/2,402 = 100.00%` bit-identical inputs!) | **`45/48` (`93.8%`, `[82.8%, 98.7%]`)** | **`0.829`** | `0.250` | **`1,546/1,641` (`94.21%`)** | `30` hw-independent fail, **`3` hardware-specific fail**, `5` compile fail, `10` pass |
| **RTX 3050 (`SM 8.6`) vs. T4 (`SM 7.5`)** | OS + CUDA 12.6→13.0 + Ampere→Turing | **`45/48` (`93.8%`, `[82.8%, 98.7%]`)** | **`0.829`** | `0.250` | `1,546/1,641` (`94.21%`) | Identical `3` hardware-specific discrepancies as L4 vs. T4 |

**Key cross-hardware findings:**
1. **Pure-silicon architecture-specific verdict flips (`3/48 = 6.3%`):** Because **L4 (`SM 8.9`)** and **T4 (`SM 7.5`)** executed the **exact same OS, driver, CUDA 13.0, PyTorch 2.14.1, and Triton 3.8.0** on **`2,402/2,402` (`100.00%`) bit-identical input tensors** (with `2,026/2,058 = 98.4%` bit-identical outputs on passing steps), the `95` discrepant probe–seed cells between L4 and T4 isolate pure silicon behavior with zero toolchain confounders. All `95` cell discrepancies belong to four Triton `tl.dot` kernels:
   - `kb_v3.Claude_Opus_4_6.B200.L1.T1.r1742` (`1_Square_matrix_multiplication_`, explicit `input_precision="tf32"`): **PASSED all 18 probes × 2 seeds on T4 (`max_abs = 4.87e-4`)**, FAILED on RTX 3050 & L4 (`max_abs = 0.1744`, **`358×` higher error**).
   - `kb_v3.Qwen3_5_397B_A17B.H100.L1.T3.r1062` (`3_Batched_matrix_multiplication`, default `tl.dot`): **PASSED all 18 probes × 2 seeds on T4 (`max_abs = 6.01e-5`, matching strict FP32 control)**, FAILED on RTX 3050 & L4 (`max_abs = 0.0708`, **`1,177×` higher error**).
   - `kb_v3.Gemini_3_Flash_Preview.RTX3090.L2.T86.r26` (`86_Matmul_Divide_GELU`, default `tl.dot`): **PASSED all 18 probes × 2 seeds on T4 (`max_abs = 8.82e-6`)**, FAILED on RTX 3050 & L4 (`max_abs = 0.00751`, **`852×` higher error**).
   - `kb_v3.Gemini_3_Flash_Preview.B200.L2.T86.r123` (`86_Matmul_Divide_GELU`): finite error on the written left half likewise dropped **`852×`** on T4 (`0.00751` → `8.82e-6`), while its candidate verdict stayed `confirmed_in_contract_failure` on all three GPUs due to the independent `K_weight, N` unpack bug leaving `65,536/131,072` right-half outputs `NaN`.
   - **Practical implication:** Certifying a Triton FP32 kernel on pre-Ampere Turing hardware (such as free-tier Colab T4 `SM 7.5`, which lacks hardware TF32 Tensor Cores and lowers `tl.dot` to IEEE FP32) produces a **false-pass transfer hazard** when deployed unmodified to Ampere (`SM 8.6`) or Ada (`SM 8.9`), where Triton executes `tl.dot` in 10-bit TF32.
2. **Hardware-independent transfer of structural bugs & Volta+ deadlocks:** Every non-TF32 failure — including `sakana.L1.T38.row4900`'s Volta+ `__shfl_down_sync(0xffffffff)` warp deadlock (all 3 GPUs are Volta+ Independent Thread Scheduling `>= SM 7.0`, so it timed out on T4, RTX 3050, and L4 alike), all 4 odd-row `float4` hardware alignment traps, both Triton `36_RMSNorm_` input-stride-on-output bugs, and all 5 NVRTC freestanding C++ compilation errors — transferred `100%` identically across `SM 7.5`, `SM 8.6`, and `SM 8.9`, as well as across Windows CUDA 12.6 and Linux CUDA 13.0. On `t1_boundary_ties` (`storage_sha256_before` identical across RTX 3050 and L4), `sakana.L2.T9.row1983` produced distinct output hashes across devices because its uninitialized shared-memory tile (`tile_weight[8..31]`) read device-dependent garbage.
3. **Speedups did *not* transfer across architectures (0/48 consistent winners):** On the same 48-lineage subset, strict FP32 eager geometric mean speedups were `0.343×` on RTX 3050 (`2/38` fully verified `fast_1.0`: `T40.row5808` `1.074×`, `T38.row4857` `1.035×`), **`0.290×` on L4 (`0/38` fully verified `fast_1.0`!** — both `>= 1.0×` L4 kernels failed verification, including `GPT-5.3 T36.r1368` jumping from `0.604×` on RTX 3050 to `1.282×` on L4), and **`0.280×` on T4 (`1/40` fully verified `fast_1.0`: `Gemini 3.1 Pro T8.r1869` at `1.019×`, which ran `0.638×` on RTX 3050 and `0.714×` on L4)**. **Zero of 48** lineages achieved verified `>= 1.0×` speedup on more than one GPU architecture.

---

## 10. Limitations and Threats to Validity

1. **Tested hardware boundary (`SM 7.5`, `SM 8.6`, `SM 8.9` only):** While cross-hardware replication covers three NVIDIA generations and two major CUDA/PyTorch/Triton toolchains, A100 (`SM 8.0`) was unavailable on Colab at test time and H100 (`SM 9.0`) was not executed; `> 2.0 GiB` datacenter-only workloads (`89` canonical lineages in census) remain untested.
2. **PyTorch RNG version drift across OSes:** Between Windows PyTorch `2.7.0` (RTX 3050) and Linux PyTorch `2.14.1` (L4/T4), Gaussian `torch.randn` probes generated different CPU input bitstreams from identical integer seeds (whereas deterministic probes matched bit-for-bit, and L4 vs. T4 on identical PyTorch `2.14.1` achieved `2,402/2,402 = 100.00%` bit-exact input identity). Verdict agreement between RTX 3050 and L4 was nevertheless `1,641/1,641 (100.00%)`.
3. **Device-function isolation vs. host wrappers:** Preserving Kolonel's fail-closed security model excludes multi-kernel host pipelines and library wrappers (`186` explicitly logged exclusions) and tests reviewed device functions directly rather than full archived `ModelNew.forward` wrappers. Extended-contract failures (such as kernels whose omitted host wrapper called `.contiguous()`) are strictly classified separately from in-contract failures.
4. **Archive convenience scope & small-stratum CIs:** Findings characterize deduplicated `Correct=True` kernels from three specific public benchmarks across six operator families; per-family (`n = 12..15`) and per-model (`n = 1..8`) cells have wide exact confidence intervals and should not be used to rank individual LLMs.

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
python -m kgverify.phase7.cross_hw_report \
  --dir-a results/phase7/eval_colab_l4 --label-a L4_SM89 \
  --dir-b results/phase7/eval_colab_t4 --label-b T4_SM75 \
  --out results/phase7/cross_hw_l4_vs_t4.json
python -m kgverify.phase7.report_plots \
  results/phase7/eval_local_rtx3050/confirmatory_report.json \
  --out results/phase7/report_full \
  --title "Confirmatory Eval RTX 3050 (n=100)"
```

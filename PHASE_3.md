# Phase 3: corpus and comparative verification baselines

**Finding:** on held-out fused and RMSNorm CPU implementations, a fixed full-menu order with early exit found all four controlled defects in 22 probes. The order fitted on calibration lineages found the same four in 26. At half the typical calibration budget, the fixed order still found all four; the fitted order found two. The two missed faults were tail errors: calibration placed layout and state before the tail probe. The decision to beat in Phase 4 is the hand-written early-exit order, not merely exhaustive execution without early exit.

## What was frozen and what ran

| Stratum | Coverage | Use and trust boundary |
|---|---|---|
| CPU controls | 27 implementations, nine operation lineages: add, ReLU, softmax, RMSNorm, LayerNorm, matrix multiplication, last-axis sum, fused multiply/add/ReLU, and unmasked scaled dot-product attention | One valid control and two controlled faults per lineage. Recurring categories: tail, stale state, layout, mutation, precision and numerical range. In-process, first-party only. CPU surrogates are **not GPU kernel measurements**. |
| Native Triton controls | Four reviewed variants, two lineages: the Phase 2 add and ReLU kernels, add dispatched on full tiles only, and ReLU dispatched on an incorrectly packed view | Executed natively on the local **RTX 3050 Laptop GPU**, separately from CPU rows. Tests perform safe, in-bounds work. Cost is synchronized verifier wall time, including transfers, reference, dispatch and evidence; not active GPU-seconds. |
| Agent-generated inventory | Two released [AI CUDA Engineer](https://huggingface.co/datasets/SakanaAI/AI-CUDA-Engineer-Archive/blob/4edbe8d6d0b417e05aaf8ec7e23f78aecdc5516b/README.md) submissions: ReLU and square matmul | Metadata-only, external-only, locally **unknown**. [Catalog](corpus/phase3/external.json) pins dataset revision, parquet row and column, generated source bytes' SHA-256, license evidence and provenance limits. No third-party source was imported, redistributed, compiled, scored, or used for fitting. |

[CPU manifest](results/phase3/cpu/manifest.json) and [GPU manifest](results/phase3/triton/manifest.json) contain the exact candidate list, group assignments, contracts, seeds, probe menu, source digests, framework pins and software/hardware identity. A label is assigned **by construction**, with hand-selected witnesses and reference calculations in [tests](tests/test_bench_corpus.py), not inferred from a policy's verdict. Variants sharing an operation implementation are not independent samples. These are original project controls, not a representative draw from generated programs.

**Probe menu.** Anchor (nominal input), odd tail, offset/strided layout, shifted distribution, state sequence, and three fixed-shape anchor transforms (×3, ×0.01, negate). A state sequence counts as one probe, not separate tests. CPU state uses two calls on the same buffers with fresh values; native state uses A–B–A. The CPU oracle evaluates FP64 on the actual quantized inputs; operations specify FP16 or FP32 input storage, FP32 output and op-specific tolerances. Native add/ReLU use the narrower Phase 1 FP32 out-buffer contract. Shapes, distribution shifts, ABI and tolerance differ between strata: **never pool the measurements**. See [CPU cases and references](kgverify/bench_cases.py) and [native suite](kgverify/bench_native.py).

**Splits.** Calibration uses seed 1307; evaluation uses 6509. No sibling, valid parent, or alternate seed from an evaluation lineage enters the same panel's training set. The primary CPU panel holds out fused and RMSNorm whole lineages, in families also present during calibration. With only one implementation ancestor per operation, this tests new operations too; it does not isolate implementation-only generalization. A second panel holds out all normalization lineages. A third removes **every lineage containing a stale-state fault** from calibration and scores its valid controls and stale variants only. Native panels train on add and test on ReLU, and vice versa. Panels overlap one another and must not be pooled as independent experiments. No meaningful joint family × fault × implementation claim at this size.

## Fair comparison

Eight deterministic or reproducibly seeded baselines share the same recorded cells and mandatory anchor. The oracle does not change by policy. A `fail` requires an observed witness; an `error` is not a failure. A complete short screen can yield `screen_pass`, **never final acceptance**. Full acceptance requires all eight probes to pass; a budget-truncated prefix without a witness is `not_verified`.

- **Standard**, **fixed short screen** and **Verified-style screen**: anchor alone; anchor/tail/layout/shift/state; and anchor plus the three affine transforms, respectively.
- **Fixed full menu with early exit**, **random**, **cheapest first**, **fitted static**: all eight available; stop at the first witnessed failure. Random order is keyed by candidate and seed, identical across budgets. Cheapest-first uses calibration medians. Fitted static orders uncovered invalid calibration implementations detected per estimated nanosecond. Neither ordering can adapt to a held-out observation beyond stopping.
- **Exhaustive:** buy every affordable probe even after a failure. With no budget limit this produces the finite-menu comparison ceiling, **not ground truth**.

Budgets are 25%, 50%, 100% of the panel's median total calibration cost per candidate, or unlimited. The next action must fit its calibration 75th-percentile duration; then charge its **observed** duration, including overshoot. An unaffordable next action stops a policy; it cannot inspect, skip or cherry-pick an unexecuted receipt. Comparisons use summed measured verifier action costs, not scheduler/database overhead or a latency guarantee. Collection order is shuffled with seed 419. Full matrices retain costs even after failures. No fitted order, budget or threshold uses evaluation outcomes.

**Published baselines:** `standard` borrows the nominal-reference idea from [KernelBench v0.1](https://github.com/ScalingIntelligence/KernelBench/blob/129232ea3c4cfa05c2dd5473bdb935d6246dc84b/src/eval.py). `verified_four` borrows the transformations from [KernelBench-Verified](https://github.com/facebookresearch/kernel_bench_verified/blob/3fdf6fec7372a4d0cb682635f00e7bdcbc55d50e/hidden_tests/level1/19_hidden.py), but uses the same local anchor values, not separately generated upstream cases. Both use local mutation checks, shapes, tolerances and decisions. Neither reproduces `fast_p`, TF32 performance or an upstream leaderboard. KernelQuest and KernelMutate are publication-pinned contextual comparators only: no runnable pinned verifier obtained. No number in the exports is a head-to-head result against either framework.

## Actual pilot results

Primary CPU holdout: six candidates (two valid, four defective). Unlimited budget. Action costs below are **totals for all six**, from paired replay. Screens and full decisions answer different questions.

| Policy | Invalids witnessed | Valid final acceptances | Probes | Total action-wall ms |
|---|---:|---:|---:|---:|
| Standard screen | 2/4 | 0/2 | 6 | 3.55 |
| Fixed short screen | 4/4 | 0/2 | 16 | 10.20 |
| Verified-style screen | 2/4 | 0/2 | 18 | 11.14 |
| Fixed full menu, early exit | 4/4 | 2/2 | 22 | 13.96 |
| Random order | 4/4 | 2/2 | 27 | 17.17 |
| Cheapest first | 4/4 | 2/2 | 22 | 13.96 |
| Fitted static | 4/4 | 2/2 | 26 | 17.23 |
| Exhaustive | 4/4 | 2/2 | 48 | 31.98 |

**Harder slices.** With the stale fault family unseen at calibration, the four-distribution screen detected **0/4**, even with unlimited budget. Keeping shape and state fixed while changing values did not exercise stale reuse across calls. On native GPU both anchor-only screens in the reciprocal holdouts missed their held-out defect; the unlimited full-menu orders detected each. Two GPU lineages do not establish GPU-family transfer. The absolute adapter costs include JIT/cache and order effects and must not be treated as steady-state estimates.

**Live check:** 12 CPU and 4 native GPU unlimited episodes re-executed the fitted-static and fixed full-menu early-exit policies, alternating which ran first across candidates. All 16 live verdicts matched the corresponding replay. Live CPU action-wall totals were 12.32 ms fitted vs 9.74 ms fixed; live native add→ReLU totals were 16.44 ms vs 11.02 ms. These are one audit run, not replicated latency statistics. The measured matrices contain 360 CPU cells (286 pass, 74 fail) and 64 native cells (60 pass, 4 fail); repeated occurrences of a defect across probes are not distinct invalid candidates.

### Outputs and reproduction

From the project root using the Phase 1 CPU or Phase 2 GPU environment:

```sh
python -m pytest -q -x tests/test_bench_corpus.py tests/test_bench_policies.py tests/test_bench_campaign.py
python -m kgverify.bench --backend cpu --out results/my-phase3-cpu
python -m kgverify.bench --backend triton --out results/my-phase3-gpu
python -m kgverify.bench --out results/my-phase3-gpu --report-only
```

- **CPU:** [all policy/budget metrics](results/phase3/cpu/comparison.csv), [detection–cost plot](results/phase3/cpu/tradeoff.svg), [decision traces](results/phase3/cpu/decisions.jsonl), [calibration](results/phase3/cpu/calibration.json), [live audit](results/phase3/cpu/live_audit.jsonl), [raw evidence](results/phase3/cpu/matrix.sqlite3).
- **Triton:** [all metrics](results/phase3/triton/comparison.csv), [plot](results/phase3/triton/tradeoff.svg), [decision traces](results/phase3/triton/decisions.jsonl), [calibration](results/phase3/triton/calibration.json), [live audit](results/phase3/triton/live_audit.jsonl), [raw evidence](results/phase3/triton/matrix.sqlite3).

One writer per directory. SQLite commits completed cells and live episodes; rerunning a matching configuration skips them. A changed source/environment/corpus requires a separate directory. `--report-only` regenerates replay exports from SQLite without executing candidate or GPU code. These pilot jobs run locally; policy budget simulation does not cap the cost of collecting the full research matrix. `cost_ns_per_detected` includes valid and invalid candidate costs and is blank when no defect was detected. CSVs report false acceptance/rejection, valid acceptance, invalid screen passes, abstentions, coverage, per-fault counts, probes and overruns. No provider billing, GPU occupancy or peak-memory estimate is synthesized from verifier wall time; per-batch allocator instrumentation belongs to [Phase 2](PHASE_2.md).

**Verification:** the three Phase 3 test files passed **119 tests in 4.06 s**, including native witness checks. Both benchmark commands ran; CPU produced 96 comparison rows, GPU 64. Offline regeneration of the native report succeeded. No external submissions, Colab sessions or RTX 3060 workloads were executed.

**Limits and next decision.** The primary panel has only two independent implementation ancestors; costs have one recorded observation per seed/candidate/probe. Counts are descriptive. Bootstrapping timers or treating mutants as independent would create spurious precision. Even 149 *independent*, zero-miss invalid cases would only bound a single miss probability below 2% at one-sided 95%, not establish the proposed paired noninferiority and cost objectives. A larger, independently adjudicated corpus and paired power analysis are needed before renting additional accelerators. For Phase 4, first test whether measured *nonterminal* evidence changes the next choice usefully against fixed early exit at matched budget and coverage. Use these now-inspected panels for development, and reserve **new** lineages for confirmatory evaluation. No result here supports adding a bandit yet.

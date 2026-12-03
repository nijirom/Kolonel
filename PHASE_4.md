# Phase 4: does a passing observation change the next useful test?

**Decision: retain fixed ordering with early exit as the default.** On this fresh CPU panel, the residual-aware scheduler selected **exactly the same probes** as both the status-only scheduler and its precomputed context-specific ordering at all four budgets. It can branch on numerical evidence (the controlled unit test demonstrates that); the measured data did not warrant that extra computation.

## What ran

[Protocol frozen before collection](PHASE_4_PROTOCOL.md) · [Scheduler](kgverify/adaptive_policy.py) · [New lineages](kgverify/adaptive_panel.py) · [Experiment runner](kgverify/adaptive_study.py)

Calibrated on 27 Phase 3 CPU implementations (216 new probe observations). Tested on 15 new controls from five held-out lineages (120 observations): pairwise tree and compensated reduction, outer-product matmul, log-domain softmax, and norm-based RMSNorm. Each has a valid implementation and two labeled defects with independent test witnesses. Both panels use the same eight Phase 3 probes, FP64 oracle and contract tolerances. Shared operators and bug categories are intentional; the study tests transfer to new implementation lineages, not unseen operator families. No third-party code ran.

Before collecting the holdout, leave-one-lineage-out calibration selected the manual full-menu order: 13 invalids detected versus 12 for each fitted fixed comparator at the calibration half-budget. Fitting then froze the test costs, budgets and reference cohorts. Neither the held-out candidate ID nor its defect label is an input to the scheduler.

## Scheduler

The anchor is mandatory. After each purchased receipt, the scheduler ranks affordable remaining probes by estimated probability of an observable failure divided by the calibration median wall time. It starts with the pooled rate, narrows to the operation (or family), then to matching observed statuses, then to matching bins of numerical error on passing tests. Each narrower nonempty cohort shrinks its estimate toward the preceding estimate using two pseudo-observations; an empty cohort uses the broader estimate. Equal scores use probe-menu order. This estimates yield on the calibration population, **not** the probability that a particular candidate is correct.

Passing CPU receipts contribute the largest absolute residual over their steps: zero, less than one eighth of `atol`, up to `atol`, or above it. A pass can exceed `atol` because the oracle also has relative tolerance. Missing numerical evidence adds no condition. A status-only ablation uses the same estimator, costs, budget and stopping rules, without residuals. Context-static computes the hypothetical all-pass ordering at calibration. The scheduler cannot turn a residual, an error, a skipped probe or budget exhaustion into a failure or an acceptance.

The budget limits **probe wall time**: admit using the calibration 75th percentile, then charge actual time even on overrun. Accept only after all eight pass. Exhaustive continues after a failure; the other policies stop at the first witness. For a fair test of ordering, *all* arms may skip an unaffordable probe for the next affordable one. This differs from Phase 3's prefix-only baseline admission; compare policies **within Phase 4**. Live complete-episode times include policy overhead, separately from this soft budget.

## Primary result

2.599 ms probe budget per candidate, half the median total calibration cost. Totals below are across all 15 held-out implementations in paired replay. None of the five valid controls completed the final protocol at this budget; all were deferred, not rejected.

| Policy | Invalids witnessed | Deferred, all candidates | Probes | Probe wall ms |
|---|---:|---:|---:|---:|
| Manual early exit (selected on calibration) | 7/10 | 8 | 45 | 26.58 |
| Pooled static | 8/10 | 7 | 45 | 27.20 |
| Context-static | 7/10 | 8 | 41 | 25.81 |
| Status-only greedy | 7/10 | 8 | 41 | 25.81 |
| Residual-aware greedy | 7/10 | 8 | 41 | 25.81 |
| Exhaustive, budget-limited | 7/10 | 8 | 58 | 34.70 |

Why the negative result is informative: all 12 held-out candidates that passed the anchor landed in the same `small` residual bin. The 26 subsequent adaptive choices at this budget drew on only one to three matching calibration implementations each. Context changed test order relative to manual for ten candidates; numerical evidence changed it relative to status-only for **none**. Adaptive alone detected the stale tree-sum result; manual alone detected the wrong layout in compensated summation. The pooled static order scored highest on this inspected holdout; selecting it retrospectively would not be an unbiased policy comparison.

With unlimited budget, adaptive and manual each detected all ten defects, accepted all five valid controls and ran 69 probes. Adaptive used 44.59 ms of replayed probe time, manual 43.83 ms, exhaustive 77.51 ms for 120 probes. The large improvement over exhaustive is available through **early exit**. Charging the 150.64 ms spent collecting calibration observations adds cost; it does not create an adaptive win.

**Live audit:** 90 fresh CPU episodes, with policy/candidate/budget order shuffled. At the primary budget, manual and adaptive each detected 9/10, accepted no valid controls, and spent 26.04 versus 27.68 ms respectively in *total episode* time over the panel. At unlimited budget both gave all 15 correct decisions; manual took 32.72 ms, adaptive 35.70 ms. No shared live probe changed its correctness evidence. Budgeted live and replay counts differ because admission charges actual measured costs, and the same nominal budget admits different prefixes across runs. Do not treat either set of timings as independent repetitions.

**GPU development replay:** 48 episodes over two previously inspected Phase 3 native ReLU controls, using archived add-control calibration from the RTX 3050 Laptop GPU. Removing residuals again changed no selected sequence. This was an offline compatibility check, not fresh hardware evaluation. No RTX 3060, data-center GPU, or Colab compute was used.

## Reproduce and inspect

From `KernelGuard/` in the Phase 3 environment:

```sh
python -m pytest -q -x tests/test_adaptive_policy.py tests/test_adaptive_panel.py tests/test_adaptive_study.py
python -m kgverify.adaptive_study --out results/my-phase4-cpu
python -m kgverify.adaptive_study --native-replay results/phase3/triton/matrix.sqlite3 --out results/my-phase4-native
```

One writer per output directory. SQLite commits complete CPU cells and live episodes; a matching rerun reuses them. The frozen manifest binds source hashes, environment, seeds, lineages, comparator choice, budgets and the hash of the calibration receipts. The callback API can read only the chosen probe; raw traces include status, evidence bin, predicted yield, empirical support, cost estimate, charge, and remaining budget. The native archive is read-only.

- CPU: [frozen calibration](results/phase4/cpu/frozen.json), [matrix and live receipts](results/phase4/cpu/observations.sqlite3), [policy traces](results/phase4/cpu/decisions.jsonl), [all metrics](results/phase4/cpu/comparison.csv), [paired ablations](results/phase4/cpu/paired.csv), [cost–detection plot](results/phase4/cpu/tradeoff.svg), [live summary](results/phase4/cpu/live_summary.json).
- Native replay: [all metrics](results/phase4/native-replay/comparison.csv), [paired ablations](results/phase4/native-replay/paired.csv), [calibration and recorded hardware](results/phase4/native-replay/frozen.json).
- Verification: **27 tests passed in 5.54 s**. Both CLI experiments completed: 360 CPU replay episodes and 48 native replay episodes. Tests cover a within-operation evidence-dependent branch, no hidden-probe reads, gate enforcement, cost overshoot, numerical controls, lineage separation and reuse of committed observations.

**Limitations and next task.** Five held-out CPU lineages with related mutants cannot establish population noninferiority, statistical superiority, or cross-device cost transfer. Do not retune the bins on these now-inspected candidates and call it a confirmation. Before adding a Bayesian or bandit policy, obtain more independently reviewed calibration implementations within the same operator, and measure whether *passing* evidence predicts a later witness beyond operation and pass/fail history. Keep a fixed order for Phase 5 comparisons unless that diagnostic succeeds on fresh lineages.

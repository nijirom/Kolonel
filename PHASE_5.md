# Phase 5: real CUDA submissions under distribution shift

Both submissions passed the publisher-shaped Gaussian tests on both seeds. The ReLU kernel diverged from PyTorch on two extensions: it read padding as data on a strided view and converted NaNs to zero. Square matmul passed every applicable case. Its wrapper expressly excludes noncontiguous operands; that is not a failed multiplication.

[Frozen protocol](PHASE_5_PROTOCOL.md) · [Raw receipts and build fingerprints](results/phase5/ledger.json) · [Machine-readable results](results/phase5/summary.json) · [Policy comparison](results/phase5/policy_replay.csv)

## What ran

We used the two submissions already selected in [Phase 3](corpus/phase3/external.json), not examples selected by their outcome here. Both are from Level 1 of [Sakana AI's AI CUDA Engineer archive](https://huggingface.co/datasets/SakanaAI/AI-CUDA-Engineer-Archive/blob/4edbe8d6d0b417e05aaf8ec7e23f78aecdc5516b/README.md): row 2550, `optimized_relu_streams_base`, and row 0, tiled square matrix multiplication. The publisher attributes the archive to its agent; we have no per-row model trajectory. The dataset card declares CC BY 4.0. The evidence package links the originals and does not redistribute their source.

The [source gate](kgverify/ood_archive.py) checked the dataset revision, row identity, complete source SHA-256 and paired reference hashes. After review of the CUDA bodies and wrappers, the [local controller](kgverify/ood_cuda.py) compiled the original device functions with NVRTC and launched the native binaries on one **RTX 3050 Laptop GPU** (SM 8.6; Windows 11; driver 576.02; PyTorch 2.7.0+cu126; loaded NVRTC 12.6; cuda-bindings 12.9.4). It reproduced the four ReLU chunks on four streams, and the 16×16 matmul tiles. Only the reviewed device code ran; no archived Python or host extension was loaded. The controller synchronizes around observations. These are device-function results, not full-extension concurrency tests or publisher speed measurements.

## Results by input

Each cell below summarizes seeds **4181 and 9049**. Across 22 case–seed combinations: **16 passed, 4 reproduced mismatches, 2 unsupported**. No errors or inconclusive outcomes. The two seeds are repetitions on the same kernels, not four submissions.

| Input | ReLU | Square matmul |
|---|---|---|
| Publisher-like Gaussian input | Pass, `[16, 16384]` | Pass, `2048×2048` |
| Changed shape | Pass, `[4, 259]` (partial blocks) | Pass, `65×65` (partial tiles, bounded integer values) |
| Changed values at original shape | Pass, near-zero grid including zero | Pass, signed integer matrix times identity |
| A–B–A on reused operand storage | Pass, `[4, 256]` | Pass, `64×64` |
| Noncontiguous input | **Mismatch** on an offset-one, stride-two view | **Unsupported** by wrapper; no dispatch |
| NaN and signed infinities | **Mismatch** on NaNs only | Not in menu |

- **Layout:** 892/1,024 and 900/1,024 logical answers were wrong. At flat index 1, the kernel returned the padding value `17` instead of `0.5652178` (seed 4181) or `0` (9049). Giving it the **same logical values packed contiguously** eliminated every mismatch on both seeds. The reviewed address calculation reads successive physical floats, without consulting the tensor stride.
- **Special values:** in each run all 171 NaNs in the fixed 1,024-element pattern became `0`; the other 853 elements matched, including both signs of infinity. The device comparison `x > 0` is false for NaN, whereas PyTorch ReLU preserves it. This pattern is identical across seeds; it is one witness, not independent samples of exceptional-value behavior.
- **Matmul:** maximum absolute errors against FP64 at the Gaussian anchor were `0.00047428` and `0.00047083`, within the predeclared implementation's per-element FP32 dot-product bound. All integer and identity cases matched exactly. The shape test changes values as well as size; it exercises tile edges but does not estimate an isolated shape effect.

The [oracle](kgverify/ood_cases.py) compares every element, not just output hashes. For ReLU it requires exact numerical values, matching NaN positions and matching infinity signs (not bitwise equality of signed zero). Gaussian matmul allows standard FP32 accumulation error proportional to `sum(abs(a_i*b_i))`, including FP64 reference rounding; small integer dot products and the identity have exact references. PyTorch CUDA controls at `highest` FP32 matmul precision passed all **34** comparisons, including state steps, confirmations and packed-layout controls. Input backing-storage hashes were unchanged. Each mismatch was rerun from fresh inputs and reproduced the same output hash, count and first differing element.

## What early exit bought

Paired replay, using the same timed receipts in fixed order. Case counts include unsupported admission checks; costs include input preparation, reference, control, transfers, evidence and any confirmation. They exclude the common fetch/build actions. An anchor pass is a screen, not final acceptance.

| Policy | Case–seed checks | ReLU result | Matmul result | Summed verifier wall time |
|---|---:|---|---|---:|
| Anchor only | 4 | Screen passed | Screen passed | 2,800.02 ms |
| Fixed order, first mismatch | 20 | Layout mismatch on both seeds | Passed applicable menu | 3,753.15 ms |
| Exhaustive | 22 | Layout **and** NaN mismatches on both seeds | Passed applicable menu | 3,758.59 ms |

Early exit gave the same candidate-level decisions, saving **5.44 ms** in this replay, but it never reached the NaN case. Use it for a first-mismatch decision; use the complete menu when the goal is to characterize failure modes. Total measured collection action time, including both builds, was **4.780 s**. Neither figure is a kernel speedup, an end-to-end service latency estimate or a basis for policy fitting.

## Reproduce

Use the project environment with CUDA-enabled PyTorch, one visible CUDA device, compatible NVRTC and the `archive-gpu` and `test` extras. From `KernelGuard/`:

```sh
python -m pip install -e ".[archive-gpu,test]"
KG_TEST_PINNED_ARCHIVE=1 OMP_NUM_THREADS=1 python -m pytest -q -x tests/test_ood_archive.py tests/test_ood_cases.py tests/test_ood_study.py
python -m kgverify.ood_study --out results/my-phase5 --budget-s 90
python -m kgverify.ood_study --out results/phase5 --report-only
```

The test command above uses shell environment-variable syntax. `--report-only` reads the supplied ledger without fetching source, compiling or accessing the GPU. Use a fresh directory for a fresh hardware run; a matching resume skips completed work. Use one writer per directory. The action budget is soft: an admitted action can overrun, and an unclosed reservation remains charged after recovery. Errors remain visible in the ledger.

**Verification:** 30 focused tests passed, including live archive identity, GPU storage layout, numerical comparison and checkpoint recovery. A second collection command on the completed directory added no attempts; offline regeneration produced the same decisions and costs. The 24 recorded attempts (2 builds, 22 cases), source fingerprints, controls, input integrity, repeats and policy sums were also checked against the raw ledger.

**Scope and next step:** the two ReLU differences matter if callers expect general PyTorch semantics; neither contradicts the observed finite contiguous benchmark results. Two selected implementations from one archive on one device cannot estimate a failure rate or cross-device transfer. No cloud compute was used. Keep these cases as regression witnesses. For a transfer study, reserve fresh independently reviewed implementations and a second device; for Phase 6, test isolation and recovery before opening submission intake.

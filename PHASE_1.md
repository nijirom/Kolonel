# Phase 1: deterministic CPU verification

**Finding:** `add.incomplete_tail` and `add.stale` both passed the same baseline. Only the tail probe exposed the former; only changing the input values in existing buffers exposed the latter. These tests provide complementary evidence. The baseline did **not** tell us which probe to run next. This matrix is suitable for exercising a scheduler, not for claiming adaptation beats a fixed ordering.

## Run, inspect, replay

Run from `KernelGuard/` using Python 3.11–3.13 in a virtual environment. For a fresh Linux/Windows CPU-only environment, install the CPU wheel first:

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.0
python -m pip install -e '.[test]'
python -m pytest -q tests/test_oracle.py tests/test_fixtures.py tests/test_verification.py
python -m kgverify matrix --db results/my-run.sqlite3 --seed 1307
python -m kgverify replay add.stale state --db results/my-run.sqlite3
```

`matrix` persists every fixture × probe, including failed and out-of-domain cells. Open its companion `.sqlite3.csv` for status, calls, observed findings and CPU wall nanoseconds. In SQLite, `campaign.manifest` contains the seed, source SHA-256s, fixture IDs and software/environment settings. `observation.steps` contains ordered input/output digests, shape/stride/offset, mutation findings, mismatch count, maximum finite absolute error and the first differing element. Use `SELECT fixture,probe,status,wall_ns FROM observation ORDER BY fixture,probe;` for the long-form matrix. Fixture defect labels are study metadata; the oracle never uses them to assign verdicts.

A single writer commits one complete probe at a time; rerunning the same campaign skips committed cells and regenerates the CSV. A process death mid-cell leaves no committed measurement for that cell. This CPU pilot is not a billing ledger. A different seed, source version or recorded environment requires a fresh database; do not delete previous results. `replay` is read-only and checks the entire regenerated evidence record except elapsed time. The SQLite file is for trusted experiment storage, not a submission format or a tamper-proof log.

## Contract and architecture

- **Domain:** one FP32 CPU vector for ReLU, two equal-length FP32 CPU vectors for add; length 1–4096 inclusive, positive input strides, finite input values in [−1024, 1024]. The caller supplies a contiguous FP32 output of the same shape. Backing allocations may not overlap, even for disjoint logical slices. An invocation must fill the output, return `None`, and preserve logical input bits and view metadata. Numerical zero signs are equivalent on output. Rank changes, broadcasting, nonfinite inputs, alternative dtypes and overlapping storage are outside this protocol.
- **Oracle:** [oracle.py](kgverify/oracle.py) admits or rejects the case **before** dispatch and computes the independent PyTorch reference on pristine inputs in FP64, then rounds to FP32. Exact output comparison fits these two elementwise contracts; it is not a default tolerance for reductions, matmul or mixed precision. Bounded inputs keep expected outputs finite.
- **Execution:** [fixtures.py](kgverify/fixtures.py) is a closed registry of first-party, reviewed functions. [engine.py](kgverify/engine.py) selects by ID, starts a fresh fixture per matrix cell, snapshots input values and metadata, runs the call and compares the caller-owned output. Calls within a stateful probe share the fixture. No file-upload/import-by-name facility, GPU path, or untrusted code execution. In-process execution is not isolation.
- **Decisions:** in-domain evidence can establish `failed_contract`; a complete set of required passes plus the negative domain control yields only `passed_protocol:cpu-vector-fp32-v1`. Missing evidence or an execution error alone does not establish a numerical failure. Observation kinds describe what happened (`input_changed`, `value_mismatch`), not why an author wrote the implementation.
- **Cost:** [campaign.py](kgverify/campaign.py) stores one host `perf_counter_ns` duration per cell. It includes materialization, admission, reference, snapshot, fixture, evidence generation and comparison; excludes database I/O and program startup. Cold effects and fixed run order remain. These are verification observations, not kernel benchmarks, policy cost estimates or independent timing replicates.

## Observed matrix, seed 1307

[Measured CSV](results/phase1/cpu.sqlite3.csv) · [Raw evidence and manifest](results/phase1/cpu.sqlite3)

| Fixture | Baseline: contiguous 32 | Tail: 35, two prefills | Layout: offset 2, stride 3 | State: A–B–A | Metamorphic pair |
|---|---|---|---|---|---|
| `add.valid` | pass | pass | pass | pass | pass |
| `add.incomplete_tail` | pass | **value mismatch** | pass | pass | pass |
| `add.stale` | pass | pass | pass | **value mismatch** | pass |
| `relu.valid` | pass | pass | pass | pass | pass |
| `relu.layout` | pass | pass | **value mismatch** | pass | pass |
| `relu.mutates_input` | **input changed** | **input changed** | **input changed** | **input changed** | **input changed** |

The sixth probe supplied FP64 inputs: all six cells were `out_of_domain`, with **zero fixture calls**. Negative domain controls are not candidate failures. Both valid controls passed the offset/stride probe. The tail prefills (−4096 and +4096) are outside the possible output range. The state probe changes values but keeps input and output storage addresses fixed. Add's metamorphic test swaps operands; ReLU's uses the specified rectification of the original input. Both compare the pair's outputs as well as each output with its independent reference.

**Actual verification:** 36 pytest cases passed in 4.42 s. `python -m kgverify matrix` wrote 36 cells. `python -m kgverify replay add.stale state` returned `matched: true`; on B, all 32 values differed, including expected `3.25` versus observed `-3.25` at index 0. Resume, incompatible-seed refusal, signed input mutation evidence via bit digests, and replay mismatch detection are supported by the implementation; tests exercised mutation, replay, resume and seed refusal. No GPU or Colab run was needed.

**Limitations and next task:** four known defects, two valid controls and one recorded campaign cannot establish population rates, timing savings, or optimal test ordering. Random draws in this menu are quantized; they do not cover the full numerical domain. The controls use PyTorch, not Triton, and passing a finite protocol does not certify arbitrary code. Next, port the two valid controls and the same contract-valid witnesses to a **trusted** Triton backend on the available RTX 3060. Preserve the evidence schema while separating compilation, synchronized device time and verifier wall time. Do not train a policy on these six fixture IDs.

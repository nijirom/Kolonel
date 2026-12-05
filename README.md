# Kolonel

How many tests does it take to catch a wrong GPU kernel? Kolonel compares fixed-order, exhaustive and adaptive verification policies, then tests what benchmark-shaped inputs miss in real agent-generated CUDA and Triton code across multiple GPU architectures.

## What the experiments found

- **19.2% of Tier-0-passing AI-generated kernels failed strict in-contract verification (n = 100), and 3/48 Triton verdicts flipped across GPU generations.** Across 100 deduplicated, lineage-disjoint CUDA and Triton evaluation kernels drawn blindly from three pinned public archives (`SakanaAI`, `kernelbench-v3-runs`, `kernelbench-samples`) on an RTX 3050 (`SM 8.6`), 89 compiled and 78 passed the upstream Tier-0 benchmark (`1e-2`). Among those 78 passes, **15/78 (19.2%, 95% Clopper–Pearson CI [11.2%, 29.7%])** failed strict in-contract verification (missing tile masks, unaligned `float4` row-width traps, padded row-stride shifts, input-stride-on-output Triton RMSNorm bugs, tanh-GELU / TF32 precision drift, plus a Volta+ `__shfl_down_sync` warp deadlock on `D < 1024`), and **64/78 (82.1%)** failed with extended-contract layout and NaN/Inf checks (`0/12` false rejections on trusted controls across all three GPUs). Out-of-sample, a calibration-fitted cost-aware fixed cascade matched exhaustive detection with **76.3% fewer probes** and **31.5% lower wall time** (`1,061.2 s` vs. `1,548.5 s`), while non-failing Tier-0 error again failed to support adaptive scheduling. Replicating the pre-registered **48-lineage** subset across three architectures gave **48/48 (100.0%, $\kappa = 1.000$)** agreement between RTX 3050 (`SM 8.6`) and Colab NVIDIA L4 (`SM 8.9`), but **45/48 (93.8%, $\kappa = 0.829$)** against Colab Tesla T4 (`SM 7.5`, identical Linux/CUDA 13.0/PyTorch 2.14.1/Triton 3.8 stack as L4): **3 Triton `tl.dot` kernels passed every probe on Turing `SM 7.5` (FP32 fallback) and failed by `358×`–`1,177×` on Ampere/Ada (hardware TF32 Tensor Cores)**. Zero of 48 lineages achieved verified `>= 1.0×` speedup vs. eager FP32 on more than one architecture (`3/78` on RTX 3050 full corpus; `0/38` on L4; `1/40` on T4). [Full Phase 7 cross-hardware report, protocol, receipts and Colab runner](PHASE_7.md)
- **A benchmark pass missed two ReLU behaviors (Phase 5 pilot).** On an RTX 3050 Laptop GPU, a reviewed CUDA device function from Sakana AI's archive passed the publisher-shaped Gaussian inputs on both seeds. On a strided tensor it returned up to 900 wrong values out of 1,024; packing the same values contiguously fixed every mismatch. A separate probe showed it converted all 171 NaNs to zero. The other submission, square matmul, passed every applicable case. [Experiment, controls and raw evidence](PHASE_5.md)
- **Stopping early mattered more than adapting the test order.** On 15 held-out CPU implementations with no budget cap, fixed-order early exit found all 10 seeded defects and accepted all 5 valid controls in 69 probes, versus 120 for exhaustive replay. Adding numerical-error feedback to the scheduler changed no test sequence across four budgets. [Preregistered comparison and limitations](PHASE_4.md)

![Cross-hardware verdict transfer and pure-silicon TF32 divergence across T4 SM 7.5, RTX 3050 SM 8.6, and L4 SM 8.9](results/phase7/report_full/fig5_cross_hardware.png)

## Try a reproducible failure without a GPU

From the repository root, with Python 3.11–3.13 in a virtual environment:

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.0
python -m pip install -e ".[test]"
python -m kgverify matrix --db private/demo.sqlite3 --seed 1307
python -m kgverify replay add.stale state --db private/demo.sqlite3
```

The matrix runs reviewed CPU fixtures. The stale-add fixture passes the ordinary numerical check; changing the input values in the same buffers exposes its cached output. Replay regenerates the inputs and checks the recorded evidence, not the elapsed time. [CPU protocol](PHASE_1.md)

## Explore the project

| Question | Implementation and evidence |
|---|---|
| What does existing work cover, and what is the threat model? | [Research design and prior work](PHASE_0.md) |
| How are GPU correctness and timing checked independently? | [Triton execution and measurement](PHASE_2.md) |
| How are policies compared without leaking implementation lineages? | [Benchmark corpus](PHASE_3.md) · [Scheduling study](PHASE_4.md) |
| How can a coding agent request verification without choosing its own tests? | [Six-tool MCP service, isolation, replay and dashboard](PHASE_6.md) |
| How often do benchmark-passing AI-generated CUDA/Triton kernels fail expanded verification? | [Phase 7 large-scale study (n=100)](PHASE_7.md) · [Frozen protocol](PHASE_7_PROTOCOL.md) · [Colab runner](notebooks/phase7_colab.ipynb) |

The local GPU experiments used reviewed device code. The MCP service was exercised end to end using disposable CPU WebAssembly workers. Untrusted native CUDA intake requires a [separately commissioned GPU host](guest/README.md); the project does not claim that deployment has been validated.

Original project code is [MIT licensed](LICENSE). External kernels are referenced by source, revision, and SHA-256 hash ([Phase 3](corpus/phase3/external.json) · [Phase 7](corpus/phase7/full_manifest.jsonl)), not redistributed or relicensed here.

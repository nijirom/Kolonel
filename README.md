# Kernel Verification Lab

How many tests does it take to catch a wrong GPU kernel? This research project (working title: *KernelGuard*) compares fixed-order, exhaustive and adaptive verification policies, then tests what benchmark-shaped inputs miss in real agent-generated CUDA code.

## What the experiments found

- **A benchmark pass missed two ReLU behaviors.** On an RTX 3050 Laptop GPU, a reviewed CUDA device function from Sakana AI's archive passed the publisher-shaped Gaussian inputs on both seeds. On a strided tensor it returned up to 900 wrong values out of 1,024; packing the same values contiguously fixed every mismatch. A separate probe showed it converted all 171 NaNs to zero. The other submission, square matmul, passed every applicable case. [Experiment, controls and raw evidence](PHASE_5.md)
- **Stopping early mattered more than adapting the test order.** On 15 held-out CPU implementations with no budget cap, fixed-order early exit found all 10 seeded defects and accepted all 5 valid controls in 69 probes, versus 120 for exhaustive replay. Adding numerical-error feedback to the scheduler changed no test sequence across four budgets. [Preregistered comparison and limitations](PHASE_4.md)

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

The local GPU experiments used reviewed device code. The MCP service was exercised end to end using disposable CPU WebAssembly workers. Untrusted native CUDA intake requires a [separately commissioned GPU host](guest/README.md); the project does not claim that deployment has been validated.

Original project code is [MIT licensed](LICENSE). External kernels are referenced by [source, revision and hash](corpus/phase3/external.json), not redistributed or relicensed here.

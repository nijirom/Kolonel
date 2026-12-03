# Phase 2: trusted Triton execution and paired GPU measurement

**Result:** both first-party FP32 kernels passed the Phase 1 correctness probes on the NVIDIA GeForce RTX 3050 Laptop GPU visible to this run. Both were **slower** than eager PyTorch on the small, hot, host-issued batch workload below. These are measurements of the two dispatch paths, not evidence about GPU kernel instruction latency, the RTX 3060, or the value of adaptive verification.

## Reproduce on a local NVIDIA GPU

Use a Python 3.11–3.13 virtual environment, one visible NVIDIA GPU (SM 8.0+), a driver compatible with the PyTorch CUDA build and Triton toolchain, and `nvidia-smi` in PATH. From the `KernelGuard` project root:

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.7.0+cu126
python -m pip install -e ".[gpu,test]"
python -m kgverify.gpu info
python -m kgverify.gpu run --ledger results/phase2/my-device.json --budget-s 90 --seed 1307
python -m kgverify.gpu replay add state --ledger results/phase2/my-device.json
```

Use `CUDA_VISIBLE_DEVICES` **before starting Python** on a multi-GPU host. The `gpu` extra selects Triton 3.3.0 on x86-64 Linux and the [Windows port](https://github.com/triton-lang/triton-windows) on AMD64 Windows. Detection checks the visible device, driver and installed compiler package; only an actual launch proves that the toolchain works. Interpreter mode is not accepted as GPU evidence. CPU-only development remains available through the [Phase 1 commands](PHASE_1.md); the GPU runner never silently falls back to CPU.

[Colab notebook](notebooks/trusted_triton.ipynb): provide a **reviewed** project copy, mount durable storage explicitly, select a GPU yourself, then enable setup/execution. The notebook uses exactly the local CLI and ledger, not an alternate benchmark. A CPU runtime with `RUN=False` spends no GPU work on this experiment. The possible compute-unit grant is not used as a runtime budget; check the account and release the accelerator after export.

## What the backend measures

- [Kernel implementation](kgverify/triton_kernels.py): one warp per 32-element program, masked input loads and output stores. Each operand has its own stride. PyTorch passes the address of the view's first logical element, so the offset must **not** be added a second time. These are correctness controls, not tuned kernels.
- [Verification](kgverify/gpu_verify.py): CPU domain admission and independent FP64→FP32 reference before launch. Copy the **backing allocation** then reconstruct the CUDA view, since moving a strided tensor directly can pack it. Refill the same GPU buffers for A–B–A. Synchronize before inspection; compare all output elements and input bits, metadata and pointer identity. The negative domain control never dispatches. All five in-domain probes and the negative control must close before performance measurement is scheduled. No arbitrary Python, Triton or CUDA source is accepted.
- [Measurement](kgverify/gpu_measure.py): within-contract length 4,095, FP32, contiguous. A fresh process and empty private Triton cache isolate compilation from prior correctness checks without deleting a user's cache. Record host compile/lookup duration, first launch through device completion, warmups, and two separate hot clocks. OS and driver caches are **not** cold-controlled. The outer action cost includes interpreter startup/teardown; the inner verifier duration does not.
- Triton and eager each use separate inputs with identical values and preallocated output. Both paths must match the independent reference and preserve inputs before and after hot timing. Eight warmup calls per method; ten paired samples, alternating which method leads, 64 launches per method per pair. CUDA events bracket a batch on the current stream; host wall time ends after device synchronization. Exclude transfers, comparison, output prefill and allocator queries from hot intervals. Event time can include idle gaps while Python launches work; there is no per-kernel active-SM claim. Triton wrapper argument validation/dispatch is included, just as eager dispatch is included.
- Store raw batches, medians and median absolute deviations, both clocks, and per-batch PyTorch allocator baseline/peak bytes. Allocator counters are **not** total process VRAM, a hard VRAM limit, or whole-verifier peak. Missing/inconsistent/unstable samples or failed measurement correctness withhold both speed ratios. Timing flags are diagnostics; never infer intent.

## Results on the available accelerator

[Raw JSON receipts, environment, source hashes and budget history](results/phase2/experiment.json). Seed 1307; driver 576.02; PyTorch 2.7.0+cu126; triton-windows 3.3.0.post19; SM 8.6. Each hot value below is the median for a **batch of 64**, not single-call latency.

| Operation | Compile/lookup wall (ms) | Triton event (ms/batch) | Eager event (ms/batch) | Triton synchronized wall (ms/batch) | Eager synchronized wall (ms/batch) |
|---|---:|---:|---:|---:|---:|
| Add | 407.14 | 2.619 | 0.805 | 2.661 | 0.831 |
| ReLU | 412.95 | 2.373 | 0.906 | 2.403 | 0.930 |

All pre/post checks passed for both paths and neither comparison triggered a timing flag. Measured action-wall sum was 8.124469 s for 14 completed actions: two operations × (six correctness cells + one paired measurement). Not a billing amount, device-busy time, or estimate of CU consumption. No Colab, RTX 3060, L4, A100 or H100 run was performed.

## Persistence and failure behavior

One writer per JSON ledger, same-directory temporary file and replacement after each reservation and completion. A committed result is reused on resume. A seed, source or recorded environment mismatch requires a new ledger. A lost `running` attempt keeps its reserved remaining allowance as an **estimate**, not a measured duration; increase the cumulative limit intentionally to retry after exhaustion. Errors are retained, not silently retried. Correctness replay compares deterministic evidence, not elapsed time. The ledger includes hardware identity; inspect before sharing. Keep immutable copies of all experiments, including errors.

The budget is a **soft action-boundary wall limit**, not a watchdog for a stuck driver or a spending cap. One started action can overrun it; bootstrap, inter-action persistence, idle rental and remote sync are outside the ledger's charge. The measurement subprocess has a separate timeout. Ordinary Python, CUDA contexts and Colab with mounted Drive are not an isolation mechanism for untrusted submissions.

## Exit check and next task

`python -m pytest -q -x tests/test_gpu_verify.py tests/test_gpu_measure.py tests/test_gpu_campaign.py`: **28 passed** in 7.83 s, including native GPU execution. `python -m kgverify.gpu run` wrote 14 actions; `replay add state` matched. Running the Colab notebook's code cells locally against the same ledger added zero actions and retained the original charges. Colab provisioning, the Linux toolchain, remote Drive interruption and cross-architecture transfer were not exercised.

**Next:** run this unchanged protocol on the user's RTX 3060 under a distinct ledger; compare evidence, not absolute timestamps. Then start Phase 3 with a provenance-tracked corpus and fixed, cheapest-first and exhaustive baselines. Do not fit a scheduler to two known-valid kernels or interpret ten within-session batches as ten independent machines.

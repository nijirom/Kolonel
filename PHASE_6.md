# Phase 6: an agent can request verification, not write its verdict

The [MCP endpoint](kgverify/mcp_service.py) queues a SHA-256 digest under a published contract. It does not import candidate code. A separate [worker](kgverify/service_verify.py) loads the authorized bytes from SQLite, rechecks the digest, generates the inputs, and compares returned buffers to the independent PyTorch reference. The submitter cannot supply executable host code, a filesystem path, a reference, a timeout, a seed, a score or a backend override.

| Placement | What can run | Admission boundary |
|---|---|---|
| `wasm-{add,relu}-fp32-v1` | Import-free WebAssembly core binary, CPU only | A real canary must run in a disposable Wasmtime worker. Fuel, linear-memory and OS process-memory caps; external wall deadline includes compilation. No WASI, filesystem, network or host function imports. |
| `cuda-vm-{add,relu}-fp32-v1` | CUDA **device source**, compiled by NVRTC inside a disposable Linux VM | Dedicated GPU and IOMMU group, pinned read-only guest image, no network/host shares, bounded binary pipe, tested device reset and operator acceptance for the current placement. Without that evidence it stays unavailable. No Docker, notebook or local CUDA fallback. |

These are different contracts. CPU observations are not GPU observations. Arbitrary Python, Triton wrappers and full PyTorch extensions are not service input formats. The earlier **reviewed-only** local GPU runners remain separate; no MCP tool can invoke them. See the [native worker commissioning guide](guest/README.md) for the actual host, image and device requirements. A passing GPU reset/control is not a claim about VRAM erasure, driver compromise or side channels.

## Run locally

Install from `KernelGuard/` into a service-owned environment:

```sh
python -m pip install -e ".[service,test]"
python -m kgverify.service --db private/jobs.sqlite3 authorize alice wasm-relu-fp32-v1 --baseline
python -m kgverify.service --db private/jobs.sqlite3 worker
```

`authorize` prints `artifact_sha256`; use `--file candidate.wasm` instead of `--baseline` to stage a particular binary. This grants access to the exact bytes for one principal and contract, not trust in their correctness. The worker runs until stopped; `worker --once` recovers unfinished work and processes at most one queued job. MCP and worker must point at the same local DB. When using an accepted native worker, pass the **same** operator-owned `--vm-config /absolute/path/config.json` before the subcommand on both.

For a local trusted-client demonstration, configure an MCP **stdio** server with `command` set to the absolute project Python executable and `args` set to `["-m","kgverify.service","--db","/absolute/path/jobs.sqlite3","serve","--principal","alice"]`. Only MCP frames go to stdout. Request:

```json
{"name":"submit_kernel","arguments":{"artifact_sha256":"<digest printed by authorize>","contract":"wasm-relu-fp32-v1","request_id":"trial-01"}}
```

`submit_kernel` returns `job_id` and `state`. Reusing the request ID for identical work under that principal returns the original job, even when quota is exhausted. A changed artifact under that key is rejected. `get_verification_status` takes `job_id`; states are `queued`, `running`, `completed`, `error` and `interrupted`. **`completed` means a decision was reached**, not that the kernel passed. `retrieve_correctness_report`, `retrieve_performance_report` and `compare_candidate_to_baseline` take the same `job_id`. `get_hardware_information` takes no arguments. Unknown fields are rejected. There are no tools for editing criteria, authorizing bytes, listing other jobs, reading live probe traces or changing reports.

**External agent deployment:** bind each authenticated identity to a fixed server invocation. For example, use a dedicated operator account with an SSH `authorized_keys` entry using `restrict,command="/opt/kg/venv/bin/python -I -m kgverify.service --db /srv/kg/private/jobs.sqlite3 serve --principal alice"` for Alice’s public key. Configure the client with `command: ssh` and `args: ["-T","kg-stdio@verifier"]`. The service package must be installed in that environment. Keep the executable, DB directory (including journal and worker lock), configuration and authorized-keys file outside the agent's read/write authority. The forced command ignores client arguments; disable other login methods for that account. For native placement use the dedicated service account and privileges described in the commissioning guide. A caller with a shell or filesystem access as the verifier user is **not isolated** by a principal string. No public listener or cloud resources are created by these commands.

## What the reports mean

The host runs the Phase 1 finite FP32 vector menu in fixed order: baseline, tail with two prefills, gapped layout, A–B–A on reused storage, metamorphic inputs, and a negative domain gate that must **not** dispatch. Strides and offsets are in elements; pointers are byte addresses. Whole input backings, including padding, are compared before/after. Output values are compared to an independent reference computed before dispatch. One candidate session spans the job. A witnessed disagreement stops work; a trap, malformed receipt, timeout or lost worker is not a numerical counterexample. There is no malicious-intent label.

Only a passing candidate is eligible for timing. Candidate and server-owned control receive the same input, ABI, backend, precision, one warmup, and five timed calls each; every output and input backing is checked. The host clock covers the synchronized **invocation round trip**, including IPC and readback. The report gives medians and the ratio of baseline to candidate; it never reports kernel speedup, event time or provider billing. Candidate runs first; this is a service-cost diagnostic, not a randomized performance experiment. Native kernel-only speed claims would need an independently validated device timing protocol. A baseline failure withholds the comparison.

## Operator observability and recovery

```sh
python -m kgverify.service --db private/jobs.sqlite3 dashboard
python -m kgverify.service --db private/jobs.sqlite3 dashboard --json
python -m kgverify.service --db private/jobs.sqlite3 inspect JOB_ID
python -m kgverify.service --db private/jobs.sqlite3 replay JOB_ID
```

The dashboard distinguishes terminal decisions, errors, observed worker-wall time and interrupted attempts of unknown cost. `inspect` includes state transitions, private seed, source/environment identities, per-probe hashes, mismatch details, timing samples and wall budget. Each completed probe is checkpointed privately. `replay` queues a **new, linked** attempt with the same artifact, contract and seed; it consumes quota and never rewrites the original. Compare the recorded environment and output hashes before treating a replay as a reproduction.

The [ledger](kgverify/service_store.py) atomically reserves a job before dispatch and publishes both reports together after teardown. An exclusive, OS-released lock allows one worker per ledger. On restart a `running` record becomes `interrupted/not_verified` with its private checkpoint intact; it does not become a free retry. Jobs and authorizations each have a separate lifetime limit of 64 per principal and 1,024 globally by default. Rows do not silently expire. Stop all processes and archive the complete DB before starting a new retention window; the new DB also starts a new idempotency domain.

## Verification

From the project directory:

```sh
python -m pytest -q -s tests/test_service_store.py tests/test_wasm_sandbox.py tests/test_vm_sandbox.py tests/test_mcp_service.py
```

The [service smoke receipt](results/phase6/smoke.json) contains public outcomes, environment and dashboard totals from a live stdio client, not simulated tool calls. Set `KG_PHASE6_SMOKE_EXPORT` to a new path when generating your own receipt. The tests exercise valid add/ReLU controls, a valid module submitted for the wrong operation, a malformed artifact, scoped reads, idempotency, replay, sandbox limits, deadline termination and worker recovery. They do not commission a GPU. The next acceptance step is a live known-control → forced teardown → reset → known-control run on an eligible dedicated GPU host; only then run a native submission through MCP.

**Observed on Windows:** both CPU controls passed. ReLU submitted under the add contract produced a value mismatch; malformed bytes returned `not_verified`. Neither received a performance comparison. A linked ReLU replay reproduced all output hashes. The dashboard recorded five attempts including that replay: four completed decisions and one execution error. The CUDA guest source cross-compiled to an x86-64 Linux ELF object using CUDA 12.9 headers; it was not linked, booted or run on a passed-through GPU. The Linux pipe/deadline and durable-quarantine tests were skipped on this host. No cloud job or native GPU submission ran.

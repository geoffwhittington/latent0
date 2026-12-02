# AGENTS.md — Latent0

## What this is

Latent0 (https://latent0.com) is a Rust research prototype. It tests whether a language model can run
inference on a *secret-key-transformed* latent representation without the processor learning the input.
`PROMPT.md` is the experiment specification and `IDEA.md` the long-term product vision (a distributed private
inference network). This is **not** an encryption system. Never describe it as cryptographically secure.

## Layout

- **One product executable: `latent0`** (`apps/cli`, `cargo build --release -p latent0-cli`). It
  runs the CLI (signup/login/token/run/chat/serve/contribute/balance/usage), the private client and
  the contributor party host in-process, plus the research (`latent0::cli`) and engine
  (`latent0 engine ...`) commands. The old `latent0-worker` service (`services/worker`) is retired
  from the product path.
- `crates/latent0-sdk`: the SDK used by the CLI and the desktop app (`Api`, `PrivateClient`,
  `Contributor`, `run_prompt`). Credits and wire protocol: `docs/CREDITS_AND_SDK.md`.

- `crates/latent0-field`: stable finite-field arithmetic, additive/Shamir sharing and compact encodings used by the CKKS experiment
- `crates/latent0-kernel`: stable quantized `QMatrix` representation and exact share-multiplication kernels; model conversion is still in the CKKS experiment crate
- `crates/latent0-registry`: signed manifest/plan types, shard layout and assembly, canonical JSON, and digest primitives
- `crates/latent0-verify`: worker identities, signed receipts, exposure policy, and checkpoint ledger
- `crates/latent0-worker`: content-addressed cache, integrity-checked shard download, and verified job execution
- `crates/latent0-research/src/model.rs`: SmolLM2-135M-Instruct (Llama) loading from the HF cache, plus a hand-written FP32 forward pass (embeddings in, final residual out)
- `crates/latent0-research/src/transform.rs`: keyed function-preserving transforms. Orthogonal or signed-permutation residual basis change `Q` with RMSNorm gains folded into the readers. Optional inner gauge: MLP perm+scale, V/O per-head maps, RoPE-commuting Q/K pair rotations
- `crates/latent0-research/src/key.rs`: private key (32-byte seed + spec), stored at `.latent0/private.key` with mode 0600, zeroized on drop
- `crates/latent0-research/src/payload.rs`: versioned `.latent0` binary format, plus the anonymous-pipe weight stream to the processor child
- `crates/latent0-research/src/inference.rs`: encrypt / process (trusted preparer → isolated `worker` child, env cleared, no key) / decrypt / baseline / attack
- `crates/latent0-research/src/attacks.rs`: processor-side attacks A–E (attacker only gets an `AttackerView`, never the key)
- `crates/latent0-research/src/benchmark.rs`: `latent0 benchmark` writes `results/benchmark.{json,md}`
- `results/REPORT.md`: research conclusions

- `crates/latent0-engine` (was `ckks/`): the private-inference engine. It contains the secret-sharing client, the in-process party host (`node.rs`), verification and the experiment CLI (`cli.rs`, the `latent0-ckks` binary). CKKS (experiment 2, poulpy) is behind the `ckks` feature and needs nightly Rust; everything else builds on stable. The CKKS experiment computes an encrypted 576-vector × public layer-0 `q_proj`; `latent0 process/decrypt` hand CKKS files (magic `LATENT0C`/`LATENT0D`) to the engine in-process (a `--features ckks` build). The secret seed is in `.latent0/ckks-secret.seed`
- `results/ckks.{json,md}`: produced by `./latent0-ckks benchmark`
- `crates/latent0-engine/src/engine.rs`: CKKS client and server (AVX2 + rayon poulpy backend, replicated layout, partition-aware period)
- `crates/latent0-engine/src/full.rs`: full-model client-aided session. Transports: single CKKS server, distributed CKKS (`dist.rs`), secret sharing (`ss.rs`). `forward_fused` is the 2-rounds-per-layer protocol
- `crates/latent0-engine/src/dist.rs` + `dist_cli.rs`: experiment 4. Pull-based coordinator (Unix socket), isolated workers, column partitions, homomorphic reduce, and the benchmarks
- `crates/latent0-engine/src/ss.rs`: experiment 5, the secret-sharing fast tier. Additive or Shamir sharing, exact limb kernel (AVX2), α-MAC and Freivalds checks, malicious party modes for tests
- `crates/latent0-engine/src/mpc.rs`: small Beaver-triple MPC demo
- `crates/latent0-engine/src/shard.rs`: model pieces (layer ranges), balanced plans. `crates/latent0-engine/src/channel.rs`: Noise NK encrypted
  client<->worker links. Workers start empty and get a LOAD {model, start..end} message; a later LOAD moves the piece
  (`Session::load_pieces`, `generate --shards N --reassign a:b,b:c`). See `docs/SHARDING.md`, `results/sharding.md`
- Experiment 6, verified shards (`docs/EXPERIMENT6.md`, `results/experiment6.md`):
  - `crates/latent0-registry`: canonical JSON, SHA-256, Ed25519-signed manifest/plan types, shard cutting and
    assembly. `crates/latent0-engine/src/registry.rs` adapts model loading and quantization through the registry callback.
  - `crates/latent0-worker`: content-addressed disk cache and verified worker. HELLO, then JOB; preloads shards
    into a RAM budget, unloads LRU and reloads on demand, computes on shard regions, signs receipts.
  - `crates/latent0-verify`: identities, receipts, the share-exposure ledger, and the HMAC-chained checkpoint ledger.
  - `crates/latent0-worker/src/cache.rs`: content-addressed disk cache, resumable downloads, and LRU eviction.
  - Verified mode runs inside `ss.rs` (`VCtx`): receipt checks, per-party Freivalds, replacement and retry.
- `services/coordinator` (own cargo workspace): the blind WebSocket relay + worker registry. Cluster mode
  (`LATENT0_COORDINATOR_PEERS`/`_SELF`/`_EPOCH`): HRW ownership of worker ids, epoch views, ownership leases,
  307 redirects (followed by `latent0_proto::byte_stream` relay helpers under the `latent0_proto::cluster`
  token-trust rule), draining on SIGTERM; relay tickets (`LATENT0_RELAY_TICKET_KEY`). See
  `docs/COORDINATOR_SCALING.md` and `deploy/coordinator-cluster/`
- `docs/PRODUCT_ARCHITECTURE.md`: **the product recommendation**. `docs/EXPERIMENT4.md`: the security model

## Commands

```bash
./setup.sh                                  # cargo build --release, copy to ./latent0, fetch model
./encrypt.sh "The capital of Finland is"    # -> input.latent0
./latent0 process input.latent0 output.latent0
./decrypt.sh output.latent0
./latent0 baseline "The capital of Finland is"
./latent0 attack input.latent0
./latent0 benchmark
cargo test --release                        # tests use real model weights (needs the HF cache)
./encrypt.sh --backend ckks "…" && ./latent0 process input.latent0 output.latent0 && ./decrypt.sh output.latent0
./latent0-ckks decrypt output.latent0 --reference "…"   # compare with plaintext
./latent0-ckks benchmark
```

```bash
scripts/check-all.sh                         # everything, locally: unit, real-weight engine suites, all e2e, lab smoke+vision
CHECK_QUICK=1 scripts/check-all.sh           # without the long engine suites
scripts/lab.sh research/tasks/<name>.json    # a research task end to end (see research/README.md)
```

Heavy runs (stacks, labs, big models) must leave ~30% of the machine free: wrap them in `scripts/capped.sh`
(CPU quota, memory limit, nice/ionice). `scripts/lab.sh` does this itself (`LAB_NO_CAP=1` to opt out).

Research tasks: the user describes a question in `research/tasks/<name>.md`; turn it into a task file
(`research/README.md`), run it with `scripts/lab.sh`, iterate, and record the results (`results/lab/`, PLAN Log).
The product CLI's help and `USERGUIDE.md` must stay identical (`latent0 guide`; a unit test enforces it).

Cargo lives at `~/.cargo/bin`. Add it to `PATH` if `cargo` is not found.

## Secret-sharing tier knobs (environment)

- `LATENT0_MODEL`: any SmolLM2 / Llama-architecture HF model id (135M, 360M and 1.7B tested).
- `LATENT0_SS_UNFUSED=1`: 4 rounds/layer, no product matrices. Use it for large models when worker RAM is tight. Pass
  `--unfused` to `generate` as well.
- `LATENT0_SS_I32=1`: 20-bit global-scale weights instead of the default 16-bit per-row weights.
- `LATENT0_SS_RELAY=1`: masked-relay aggregation (additive sharing only).
- `LATENT0_SS_FULL_SHARES=1`: information-theoretic full-vector shares instead of seed-compressed ones.
- `LATENT0_SHARDS=S` / `--shards S`: split the model into S pieces per party (or S CKKS servers).
  `LATENT0_SHARD_PLAN="0:10,10:31"` overrides the split. `LATENT0_LOAD_PARALLEL=k` limits concurrent LOADs (one box).
- `LATENT0_SS_PLAIN_LINKS=1`: disable link encryption (overhead measurements only).
- Bandwidth (`results/bandwidth.md`):
  - `LATENT0_SS_COMPACT=0` turns off compact replies from the t+1 active set.
  - `LATENT0_SS_LEGACY_WIRE=1` sends the old 64-bit wire.
  - `LATENT0_SS_ACT_BITS` caps activation precision of single-input rounds (default 20); fused rounds use
    `LATENT0_SS_FUSED_ACT_BITS` (default 28, they carry the raw residual stream).
  - `LATENT0_SS_HEDGE_MS` sets the straggler deadline floor.
- Experiment 6 verified mode (`generate --verified` or `LATENT0_VERIFIED=1`). Run
  `latent0-ckks registry register` first.
  - `LATENT0_REGISTRY_DIR` (default `.latent0-registry`), `LATENT0_CDN_DIR` (a CDN mirror),
    `LATENT0_COORDINATOR_KEY`.
  - `LATENT0_WORKERS_ROOT` (default `.latent0-workers`; holds the worker identities and caches),
    `LATENT0_LEDGER_DIR` (default `.latent0-ledger`).
  - `LATENT0_WORKER_MEM_BYTES` (RAM budget, LRU), `LATENT0_CACHE_MAX_BYTES` (disk cache).
  - `LATENT0_LEASE_MS`, `LATENT0_LEASE_STRIKES`.
  - These directories are gitignored. Never commit them.
- Test hooks (never set in normal use): `LATENT0_SS_WIRE_DIR`, `LATENT0_SS_TRANSCRIPT_DIR`, `LATENT0_SS_DEBUG_FIRST_ROUND`,
  `LATENT0_SLOW_MS`, `LATENT0_TEST_CORRUPT_FETCH`, `LATENT0_TEST_INTERRUPT_FETCH`, `LATENT0_TEST_REPLACEMENT_DIRS`,
  `LATENT0_SIM_CDN_MBPS`, `LATENT0_REPORT_PATH`.
- `--shares n [--threshold t] [--freivalds|--mac] [--malicious i:mode]` on `latent0-ckks generate`.
- The secret-sharing tests spawn processes that inherit env vars, so they serialize with a mutex. Keep that pattern
  for new tests.

## Invariants to keep

- The original HF model files are never modified. Transformed weights are never written to disk.
- The processor (`worker` / `attack-worker` child) never receives or loads the private key.
- Payloads never contain the prompt, token ids, the key, plaintext embeddings or plaintext outputs.
- Report attack results honestly. If an attack fails, that is not proof of security.

## Current findings (see results/REPORT.md)

Inference is exact: top-1 and top-10 agreement are 100%, and max |logit error| is about 1e-4. The privacy
mechanism fails, which puts the outcome in class **B (functional but insecure)**. Orthogonal maps preserve the
Gram matrix, so prompts are recovered with no key and no weights (attack B1). The key itself is recovered from
public and transformed weights through gauge-invariant circuits (attack D2).

Experiment 2 (CKKS, one 576×576 layer) works: the worker holds no secret, the error is ≈1e-6, the server
needs ≈0.7 s/layer on one core, and the client uploads 65 MB of rotation keys once.

Full-model client-aided CKKS: 52 s/token, and it also runs distributed over 3 partitioned workers. The
secret-sharing tier runs the full model at 0.1 s/token locally, with 100% top-1 agreement. Recommended product
configuration: Shamir t=2/n=4 + Freivalds + fused rounds (+ speculative decoding). Generation is
latency-bound: ≈ (2·layers+2) × RTT. The engine builds on stable Rust; its `ckks` feature needs nightly. AVX2/FMA are enabled for x86_64 in the root `.cargo/config.toml`.

## Automated cloud testing, model registration, and cost discipline

Agents can register models and run real multi-VM cloud benchmarks directly from this machine via `gcloud`
(`export PATH="$HOME/google-cloud-sdk/bin:$PATH"`, configured benchmark service account,
default zone `europe-west1-b`) as well as through GitHub Actions.

### Aggressive cost saving (mandatory)
- **Watch every cloud run actively.** Never fire-and-forget expensive VMs. Arm a short watchdog timer (5–8 min)
  and inspect live logs (`api.log`, worker logs) early to confirm the expected piece/worker placement and zero
  idle VMs or unintended disk-swap thrashing.
- **Shutdown and delete VMs immediately** on completion, error, stall, or misconfiguration. If anything looks wrong,
  abort first and debug offline — never leave VMs running while investigating.
- **Verify zero leaked VMs after every run or abort:**
  ```bash
  gcloud compute instances list --project=latent0
  ```
  Only `latent0-stable` may remain running. Never touch, stop, or delete `latent0-stable`.
- **Emergency teardown** (if a script is interrupted or fails to clean up):
  ```bash
  bash scripts/fleet.sh down --all --zone europe-west1-b
  bash scripts/fleet.sh bench-down --all --zone europe-west1-b
  gcloud compute instances list --project=latent0
  ```
- **Right-size before provisioning:**
  - Always preview with `--dry-run` ($0) and verify GCP quotas and disk types (`c3*`/`c4*` require `pd-balanced`,
    not `pd-ssd` — handled automatically by `scripts/fleet.sh` and `scripts/register-model-cloud.py`).
  - Do not spin up idle worker VMs: `latent0 contribute` divides `--memory-mib` by `--slots`, and
    `scheduler::need(bytes) = 1.1 * bytes + 256 MiB`. Size `WORKER_SESSIONS=1` and exact `pieces × parties`
    workers so pieces stay 100% resident in RAM with no wasted VMs.
  - Keep `max_runtime_min` tight; every ephemeral VM also runs a `systemd-run --on-active=<TTL>m /sbin/poweroff`
    dead-man switch (`scripts/fleet.sh gc` deletes expired VMs).

### Binary compatibility & secrets
- GCE VMs run **Ubuntu 24.04 LTS (GLIBC 2.39)**. If the local host runs a newer GLIBC (e.g. Ubuntu 26.04 / GLIBC
  2.43), never stage local `./latent0` binaries onto VMs — pass an Ubuntu 24.04 release tarball via
  `--tarball /tmp/l0-release/latent0-*.tar.gz` (from `.github/workflows/release.yml`).
- Coordinator Ed25519 signing key lives at `~/.config/latent0/coordinator-ed25519.key` (mode `0600`). **Never**
  print, log, or commit it (or any cloud service account credentials).

### Registering or updating a model (`scripts/register-model-cloud.py`)
- Provisions a right-sized ephemeral registrar VM (`l0reg-*`, `deploy/plan-model-registration.py`), downloads HF
  weights, quantizes & shards, verifies the signing key matches existing `gs://registry.latent0.com/coordinator.pub`,
  verifies every shard hash, uploads to `gs://registry.latent0.com` (`https://registry.latent0.com`), optionally
  updates & validates `models.json`, and deletes the VM in `finally:`.
- **Re-running on an already-registered model cleanly overwrites** its shards, signed manifest, and `aliases.json`
  entry (no `-n` flag).
- Command:
  ```bash
  export PATH="$HOME/google-cloud-sdk/bin:$PATH"
  python3 -u scripts/register-model-cloud.py \
    --hf-model <org/model> \
    --tarball /tmp/l0-release/latent0-*.tar.gz \
    --update-catalog
  ```
- Post-registration checklist: confirm `gcloud compute instances list --project=latent0` shows only
  `latent0-stable`, check `curl -fsS https://registry.latent0.com/aliases.json`, and commit/push `models.json`.

### Running multi-VM cloud benchmarks (`scripts/run-cloud-bench.py`)
- **Separate machines required:** every worker MUST run on its own separate GCE VM (`l0w-*`), never co-located
  on the bench control-plane VM (`l0b-*`). Workers connect to the control plane over restricted SSH port-forwards
  (`deploy/bench-worker-start.sh`), keeping API/coordinator loopback-only without weakening TLS/loopback checks.
- **No manual `LATENT0_SS_UNFUSED` toggle:** the API scheduler, warmer, and client auto-detect `fused` vs `unfused`
  per model from `aliases.json` (older tarballs before commit `21a8542` still get the bench-script fallback).
- **Fix product & client UX blockers before scaling bigger:** whenever testing surfaces something that makes no
  sense for real end-users (e.g., clients downloading full HF checkpoints or storing multi-GB shard caches, missing
  registry defaults, redundant full-model downloads), stop and fix it cleanly, verify on smaller models first
  (`135M → 7B`), and then resume scaling up.
- **Low-memory / high-worker-count coordination testing:** In addition to right-sized RAM-resident runs,
  periodically validate tight-RAM profiles (`worker-profiles/low-mem-2g.env`, `low-mem-piece.env`) with higher
  worker counts (e.g., 7B across 18–21 × 2.5 GiB VMs, or 32B/72B across many small-RAM nodes / cells) to prove
  multi-piece coordination, relay fan-out, operator isolation, and Freivalds verification under real consumer-node
  memory constraints.
- **Local vs CI artifacts & mandatory experiment archiving (`gs://runs.latent0.com`):**
  - Save every local run under `--artifacts-dir /tmp/bench-<name>`.
  - **Upload EVERY completed cloud benchmark/experiment run** to `gs://runs.latent0.com` (`https://runs.latent0.com`) using `scripts/upload-run.py`:
    ```bash
    export PATH="$HOME/google-cloud-sdk/bin:$PATH"
    python3 scripts/upload-run.py \
      --dir /tmp/bench-<name> \
      --title "<short title>" \
      --verdict "<good|bad|baseline|mixed|failed>" \
      --what-we-did "<what changed / what was tested>" \
      --what-next "<follow-up decision or next experiment>" \
      --notes "<detailed findings for details.txt>"
    ```
  - Each run is uploaded to `gs://runs.latent0.com/YYYY/MM/DD/<run-uid>/` with a `details.txt` file describing the experiment, config, metrics, and files.
  - `scripts/upload-run.py` also updates hierarchical CSV indexes with full numeric metrics (tokens/sec, TTFT, compute/network breakdown, CPU/machine type, peak RAM, network bytes, verification counts, cost, verdict, what was tried, what next) for easy graphing and deduplication:
    - `gs://runs.latent0.com/all.csv` (all experiments across time)
    - `gs://runs.latent0.com/YYYY/runs.csv` (year index)
    - `gs://runs.latent0.com/YYYY/MM/runs.csv` (month index)
    - `gs://runs.latent0.com/YYYY/MM/DD/runs.csv` (day index)
  - Before starting a new experiment, agents should inspect `gs://runs.latent0.com/all.csv` (or `https://runs.latent0.com/all.csv`) to check what has already been tested and avoid repeating redundant runs.
  - GitHub Actions passes `--upload-runs` to archive CI runs to `gs://runs.latent0.com`.
- **Public static asset CDN (`gs://cdn.latent0.com` → `https://cdn.latent0.com`):**
  - Agents also have upload access to `gs://cdn.latent0.com`, served publicly at `https://cdn.latent0.com` (for logos, static images, media, and public web/app assets as needed). Never upload secrets, keys, or private logs there.
- Command:
  ```bash
  export PATH="$HOME/google-cloud-sdk/bin:$PATH"
  python3 -u scripts/run-cloud-bench.py \
    --label bench:<model>-<N>w \
    --tarball /tmp/l0-release/latent0-*.tar.gz \
    --artifacts-dir /tmp/bench-<name> \
    --summary-out /tmp/bench-<name>/summary.md
  ```
- Compare completed runs side by side:
  `python3 scripts/run-cloud-bench.py --compare <summary1.json> <summary2.json>`

### Mandatory benchmark report & saved logs
Every cloud benchmark report MUST include:
1. **Comparison table** with all of:
   - `Total execution time` (scenario execution + total VM wall time)
   - `Time to first token` (TTFT in ms, noting cold shard download time separately)
   - `Tokens/second` (end-to-end tok/s)
   - `Decode tokens/second (once running)` (pure post-prefill decode tok/s and ms/tok from `per_generated_token_wall_s`)
   - `Verification failures` (and total verified receipts)
   - `Peak RAM per worker` (`VmHWM` MiB max across worker VMs + RSS)
   - `Network bytes transferred` (wire bytes + CDN shard bytes downloaded)
   - `Cloud cost per run` (USD across bench VM + all worker VMs)
   - `Separate worker VMs` (count and machine type)
2. **Saved & linked VM logs** for every VM (`logs/ctrl/{bootstrap,coordinator,api,signup}.log`,
   `logs/<scenario>/bench-run.log`, and per-worker `worker-*.log`, `worker-*-signup.log`, `worker-*-metrics.json`)
   plus per-request JSON reports and sample generated output.
3. **Honest diagnosis** of bottlenecks, cache misses, failures, or anomalies observed in the logs.

## Git

You are allowed to commit and push to `origin` (github.com/latent0ai/latent0) without asking first. Commit and
push **often**, after each meaningful working step, so work does not go missing. Never commit keys
(`.latent0/`), `.latent0` payloads, the `./latent0` binary or `target/`. `.gitignore` already covers these.
The `gh` CLI is installed and authenticated for `latent0ai/latent0` (use it to inspect Actions runs/logs, PRs, and labels).

## Autonomous execution protocol (for agents working through PLAN.md)

The goal is not to generate the whole codebase. It is to **continuously deliver a tested, working Latent0 system**
until every box in PLAN.md's "Final status" is ticked. `main` must always build and pass the fast test suites.

### 1. Starting or resuming a session (including after a context reset)
1. Read this file, then `PLAN.md`: Status table, the current item, and the **last Log entry** (the hand-off).
2. Check `git status` and `git log -10`. Finish or revert any half-done work described in the Log; never leave it
   ambiguous.
3. Check machine load (`uptime`, `free -g`, `df -h . /tmp`) before anything heavy.
4. Run the fast sanity checks:
   - `cargo build --release`;
   - the lib tests and `bandwidth`;
   - any suite the Log says was last red.

### 2. Selecting work
- Take the **highest-priority unblocked item** in PLAN.md's order. One item in progress at a time.
- Within it, pick the **smallest increment that moves its gate forward**.
- Don't start "later" items, and don't polish beyond the gate, unless that unblocks the current item.
- If the current item is blocked, record the blocker (§5) and move to the next unblocked item.

### 3. Implementing
1. For a new subsystem, write a short design note first: in `docs/`, or in the PLAN item.
2. Write the gate's test, or a slice of it, early, and make it pass.
3. Commit and push after each working step. Prefix unfinished-but-green commits with `WIP(<item>):`.
4. Keep research crates free of service code. Keep services in `services/`.

### 4. Two levels of done
Status values in PLAN.md are `not started` → `in progress` → **`implemented`** → **`verified`**.

- **implemented:** the code exists, its tests pass, and it is committed.
- **verified:** the item's **gate is demonstrated end to end on real components**, with evidence and an independent
  review (§6).
  - Example: P1 is verified only after three real WebSocket workers execute verified inference, including
    malicious-worker rejection and recovery.
  - Simulated, mocked or in-process substitutes do not count unless the gate says so.
- Never tick a Final-status box on "implemented".

### 5. Failures and blockers
- Reproduce the failure, fix the cause, and add a regression test.
- Do **not**:
  - skip, ignore or loosen a test or assertion to get green;
  - retry flaky tests until they pass (investigate the flakiness instead);
  - catch-and-ignore errors.
- After about three failed approaches to the same problem, stop and write a **Blocker** entry in the PLAN Log:
  symptom, evidence (commands and output), what was tried, hypotheses. Then move to the next unblocked item, or ask
  the user if the blocker needs a decision.
- **Runaway jobs:** stop them immediately (kill by PID, not `pkill -f`), and record what happened.

### 6. Evidence and independent review
- Every `verified` claim needs an **evidence record**, linked from the PLAN Log:
  - the exact commands;
  - commit hash;
  - test names and their results;
  - measurements in `results/<item>.md` (raw JSON in `results/<item>_runs/`).
- Follow the benchmark rules: local vs simulated WAN separate, no extrapolation presented as measured, synthetic data
  only.
- **Independent review before `verified`:**
  - Spawn a fresh reviewer agent (no shared context) and give it the code or diff, the gate text and the evidence,
    but **not your conclusion**.
  - Ask it to try to break the claim: missing cases, weakened checks, mocked components, privacy leaks.
  - Record its findings and how each was resolved.
  - For security-relevant items (P1, P2.0, P6, P7, P11, R4), also flag the item to the user.
- Report negative results honestly. A failed attack is not proof of security.

### 7. What the agent may and may not change
- **May**, recording the decision and its reason in the PLAN Log:
  - simplify the architecture (merge or split crates, choose libraries, adjust sub-steps or the internal order within
    an item) when that improves delivery.
- **May not:**
  - weaken **privacy**: workers or the coordinator seeing plaintext or more than one share slot per job; dropping
    end-to-end encryption; telemetry containing user data;
  - weaken **verification**: Freivalds on every outsourced linear map, receipt checks, exposure and checkpoint
    ledgers, honest reporting;
  - drop or soften a gate.
- **Ask the user first** for:
  - scope or priority changes between items;
  - anything that costs money, or uses external accounts or services;
  - public deployment, publishing packages, or real payments;
  - deleting user data;
  - the open product questions in PLAN.md.

### 8. Ending a session (and before any long-running job)
Append a **hand-off entry** to the PLAN Log:
- what was done, with commit hashes;
- the status changes;
- what is in progress and its exact state;
- the **exact next command or step**;
- open issues and blockers.

A fresh agent must be able to resume from the Log alone.

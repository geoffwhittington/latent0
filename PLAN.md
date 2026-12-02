# PLAN.md: from research prototype to the Latent0 product

This is the working plan. Keep it current: tick boxes, update **Status**, and append to the **Log** after every
working session. When something here conflicts with the code, the code is the truth; fix this file.

It has two tracks:
- **Research track (R):** extend the private-inference core (generalised building blocks, multimodal input, bandwidth,
  worker-side MPC, JEPA planning).
- **Product track (P):** turn it into a monorepo with reusable core packages, a central contribution server, accounts
  and earnings, apps on every platform that can contribute compute, and OpenAI- / AI-SDK-compatible endpoints.

**Scope (revised 2026-11-19 at the user's direction)**
- Near-term product work includes the CLI contributor, Rust WebSocket coordinator, and a separate tenant API with
  PostgreSQL accounts and Redis task/command push events. The API owns user, contributor and inference tokens.
- The CLI exposes loopback OpenAI-compatible endpoints and uses its logged-in account to select verified workers.
- Defer the website, desktop, mobile and JavaScript apps until the CLI/API vertical slice works.
- Research changes are in scope only when needed to deliver and verify this CLI path. Image and video generation
  remain deferred, with future readiness preserved.

**Assumption to confirm:** "typesafe ai compatible" is read as **Vercel AI SDK** compatibility (a provider package
plus endpoints the AI SDK's OpenAI-compatible provider can call with typed tool / structured-output schemas).

**Ground rules**
- Synthetic data only in tests and benchmarks.
- Never claim cryptographic security because an attack failed. Report negatives honestly.
- Commit and push often; never commit keys, `.latent0*` directories, binaries, `target/`, `node_modules/` or app build
  outputs.
- Benchmarks: keep local IPC and simulated WAN separate, and never present extrapolations as measured.
- Load discipline on the shared dev box (30 GB, 4 cores):
  - Cap concurrent workers.
  - Use `LATENT0_MAX_REPLACEMENTS`.
  - Check `free`/`uptime` before heavy runs.
  - Stop runaway jobs immediately.
- The earlier "no HTTP servers / APIs" rule applied to the research phase. **The product track explicitly builds
  servers and APIs.** Research crates stay free of network-service code; services live in `services/`.

---

## Final status (what "done" looks like)

When every box below is ticked, Latent0 is a working product in a monorepo.

**Core (Rust crates, reusable, documented, tested)**
- [ ] The experiments live in clean crates with stable APIs, no CLI glue, and WASM-compatible worker and client cores
      (see P0).
- [ ] Any registered model (Llama-family LLMs, a VLM, a V-JEPA encoder and predictor) runs on the verified
      secret-sharing tier. Outputs match plaintext; every round is Freivalds-verified; receipts, checkpoints and the
      exposure ledger are on. (R1, R2, R7)
- [ ] Client bandwidth is at least 30% below today's, and setup is fast (R3). The worker-side MPC tier executes whole
      blocks on workers (R4).

**Network**
- [ ] One central **WebSocket coordinator**. Every contributor (website, `/contribute`, desktop, mobile, JS SDK, CLI
      worker) connects outbound to it.
  - [ ] It registers capabilities, assigns jobs and shards, and relays end-to-end encrypted (Noise) frames between
        clients and workers.
  - [ ] It enforces the exposure policy and credits verified work.
- [ ] Shards come from the CDN; contributors cache them under limits.

**Accounts and earnings**
- [ ] Users log in on the website and link devices: desktop and mobile via login or device-code, browser via session,
      SDK and CLI via token.
- [ ] Anonymous contribution works and can be claimed by logging in during the session.
- [ ] Earnings ledger: credits per **verified** round (Freivalds-checked), visible per device and per day, in every
      app and on the website. Payouts in real money are out of scope until a payments, KYC and tax decision.

**Contribution controls (every app)**
- [ ] Schedules: time windows per weekday.
- [ ] Limits: CPU/GPU share, RAM, disk cache, bandwidth per day, battery or charger only, Wi-Fi only.
- [ ] **Smart contribute:** contributes only when the device is idle, at a low share, backing off instantly on user
      activity, heat or battery.

**Website (`apps/web`, separate from the API)**
- [ ] Login, account dashboard (contributed compute, verified rounds, credits earned, devices, history).
- [ ] Public **`/contribute`** page: anyone, even anonymous, can contribute from the browser; a prompt to log in to
      track it.
- [ ] Homepage **playground:** send a prompt and get the answer. The private client runs **in the browser** (WASM),
      so the prompt stays on the user's device. While the tab is open the visitor is automatically contributing, with
      visible disclosure and a pause control.

**Apps**
- [ ] **Desktop app (Rust, GPUI):**
  - [ ] contribution (schedules, limits, smart mode) and an earnings view;
  - [ ] a **local OpenAI-compatible and AI-SDK-compatible endpoint** (localhost) that runs the private client on the
        user's machine and proxies to the network with the user's credentials.
- [ ] **Native mobile apps (iOS: Swift, Android: Kotlin)** sharing the Rust core via UniFFI: contribution within OS
      limits, earnings, schedules, limits.
- [ ] **JavaScript SDK** (`@latent0/sdk`):
  - [ ] private inference client (WASM);
  - [ ] contributor runtime;
  - [ ] auth;
  - [ ] an AI SDK provider (`@latent0/ai-sdk-provider`).

**Cloud API (`services/api`, separate from the web)**
- [ ] Hosted OpenAI-compatible (`/v1/chat/completions`, `/v1/models`, streaming, tools / structured output) and
      AI-SDK-compatible endpoints. Login or API key now, paid plans later.
- [ ] **Its privacy level is stated honestly.** In the hosted API the private client runs in Latent0's cloud, so that
      gateway sees the prompt. Users who need the full guarantee use the desktop proxy, the JS SDK or the website
      playground, where the client runs on their own device. Running the hosted gateway inside a TEE is a later option.

**CLI worker (`apps/cli`)**
- [ ] `latent0 worker` runs a contributor from the terminal (servers, headless boxes, power users):
  - [ ] login or device-code linking, or an API token;
  - [ ] the same schedules, limits and smart mode as the apps (config file + flags);
  - [ ] live status in the terminal (`latent0 worker status`), plus earnings;
  - [ ] runs as a systemd / launchd service.

**Node telemetry and real-time monitoring**
- [ ] Every contribution node reports:
  - [ ] machine stats: CPU model / cores / load, RAM total / available, disks (capacity / free for the cache), GPU,
        OS / platform / arch, app kind and version, runtime (native / WASM / mobile), network RTT to the coordinator,
        battery / charging state where relevant;
  - [ ] its live state: contributing / idle / paused, current limits, resident shards, cache size.
- [ ] Reporting happens at HELLO and on every heartbeat (a few seconds). No user data, prompts or shares are ever in
      telemetry.
- [ ] Real-time tracking:
  - [ ] **Network-wide:** online nodes by platform / version / region, verified rounds per second, tokens per second,
        bytes in / out, round latency percentiles, failures / replacements / receipt rejections, queue depth.
  - [ ] **Per node:** throughput, verified vs rejected rounds, uptime, credits.
  - [ ] Live operator dashboard; per-user views of their own nodes on the website and in the apps.

**Operations**
- [ ] CI for all crates, apps and services.
- [ ] Reproducible benchmarks.
- [ ] A threat-model document per surface (browser contributor, mobile, desktop proxy, hosted API).

**Cloud registry & automated multi-VM testing (checkpoints)**
- [x] Stable production stack (`latent0-stable`: web, API, coordinator, Postgres, Redis, Caddy) + public GCS/CDN
      registry (`gs://registry.latent0.com` → `https://registry.latent0.com`) with automated metadata sync.
- [x] Ephemeral cloud model registration (`scripts/register-model-cloud.py` + `.github/workflows/register-model.yml`)
      with overwrite-on-rerun, signing-key verification, automatic `models.json` update (`--update-catalog`), and
      immediate VM teardown.
- [x] Automated separate-VM cloud benchmark harness (`scripts/run-cloud-bench.py`, `scripts/fleet.sh`,
      `deploy/bench-*.{sh,py}`) with one GCE VM per worker, full local VM log collection, `VmHWM` peak RAM, pure
      decode tok/s (once running), cost accounting, and strict VM cleanup.
- [x] Per-model automatic `fused`/`unfused` kernel detection in API scheduler, warmer, and client (commit `21a8542`,
      no global `LATENT0_SS_UNFUSED` toggle required).
- [ ] Multi-VM cloud baselines verified across the size ladder:
  - [x] `SmolLM2-135M` (3 separate VMs & 4 separate VMs, parallel runs verified, 0 rejected receipts).
  - [x] `Qwen2.5-7B-Instruct` (6 separate `c3-standard-4` VMs, 3 shares × 2 pieces `[(0,15),(15,29)]`, 7010.8 MiB peak RAM/worker 100% in RAM, `0.287 tok/s` / `3488 ms/tok` pure decode once running, 11,187 verified receipts, 0 failures, `$0.3333`).
  - [x] `Qwen2.5-32B-Instruct` (9 separate `c3-standard-8` VMs, 3 shares × 3 pieces `[(0,22),(22,44),(44,65)]`, 20,840.1 MiB peak RAM/worker 100% in RAM, `0.109 tok/s` / `9,190 ms/tok` pure decode once running, 25,443 verified receipts, 0 failures, `$2.4993`).
  - [x] `Qwen2.5-72B-Instruct` (18 separate `c3-standard-8` VMs, 3 shares × 6 pieces `[(0,13)..(68,81)]`, `23,892.4 MiB` peak RAM/worker 100% in RAM, `0.062 tok/s` / `16,093 ms/tok` pure decode once running, `4,815` verified receipts, `0` failures, `$2.8756`).
  - [x] Thin private client & Hosted API default migration (signed thin client bundle + registration-time signed public `verifier-meta` + zero-disk HTTP shard streaming + default CLI routed through `https://api.latent0.com` `/v1/chat/completions` + decoupled verifier `serve-client --listen` + opt-in distributed Shamir Freivalds preprocessing prototype `dist_fv.rs`; verified on `SmolLM2-135M` `$0.0281` & `Qwen2.5-7B` `$0.2161` on `e2-standard-4`, 0 local shards, 0 HF cache, 0 failures).
  - [x] Multimodal VLM (`SmolVLM-256M-Instruct`) + Decoupled Stateless API Gateway (`LATENT0_VERIFIER_ADDR`) multi-model LRU switching on separate GCE VMs (`bench:smolvlm-256m-3w` + `bench:smollm2-135m-3w`, `/tmp/bench-vlm-decoupled-3w`: `latent0-api` `13.1 MiB` RAM, `latent0-coordinator` `9.7 MiB` RAM, CLI `0 B` weights; standalone verifier served both VLM `--image` + text across separate 3-VM fleets with `0 / 10,107` verification failures, `$0.0234` + `$0.0323`, correctly identifying `"a red circle and a blue square"`).
  - [x] `Qwen/Qwen3-30B-A3B` MoE (128 experts / top-8, Option-B private client routing, Hosted API + Decoupled Verifier on **9 separate `c3-standard-8` VMs**, `3 shares × 3 pieces [(0,16),(16,32),(32,49)]`, `20,089.3 MiB` peak RAM/worker 100% in RAM, `latent0-api` `29.7 MiB` RAM, CLI `0 B` weights, `628.8 MiB` signed thin bundle vs `56.9 GiB` HF, `0.079 tok/s` / `12,723 ms/tok` pure decode, `0 / 2,895` verification failures, `$1.0165`).
  - [ ] Large MoE (`zai-org/GLM-4.5-Air` 106B) → frontier targets (`GLM-5.3`, `Mistral 4`).
- [ ] Reliability, recoverability & low-memory coordination gates on multi-VM cloud fleets:
  - [x] Mid-inference worker VM hard-kill + fresh-spare recovery (`bench:recovery-smollm2-135m-4w`: hard-stopped active GCE VM mid-decode, spare separate VM took over in `8.70s` incl. `7.07s` cold shard fetch, `1` retried round, `6,133` verified receipts, `0` failures, `$0.0693`).
  - [x] Low-memory high-worker-count sharding & coordination (`bench:qwen2.5-7b-24w`, `low-mem-2g`: **24 separate `e2-standard-2` VMs**, `3 shares × 8 pieces`, **`1,939.0 MiB` max RAM/worker** (<2 GiB!), `0.171 tok/s` / `5,852 ms/tok` pure decode once running, `11,187` verified receipts, `0` failures, `$0.4009`).
  - [x] Heterogeneous mixed-capability fleet coordination (`bench:qwen2.5-7b-12w`, `mixed-consumer-7b`: **12 separate VMs across 3 machine types** — `3× c3-standard-4 [8 GiB]` + `3× e2-standard-4 [5 GiB]` + `6× e2-standard-2 [2.5 GiB]`, automatic `3 shares × 1 piece × 4 parallel row slices`, mixed resident `3.8–4.8 GiB` + LRU-swapping `2.6 GiB` nodes cooperating seamlessly, `0.191 tok/s` / `5,238 ms/tok` decode, **`44,748` verified receipts, `0` failures**, `$0.3275`).
  - [x] Malicious worker tamper/forgery rejection & quarantine on separate VMs (`bench:security-smollm2-135m-4w`: 4 separate GCE VMs, worker-1 injected `mode=weights` tampering `w16[0]+=1` while signing valid receipts; caught by Freivalds on `layer 0 op 0`, replaced mid-session with honest spare VM in `16.80s`, permanently quarantined in Postgres `worker_perf`, Test 2 scheduled on 3 honest VMs in `0.08s` with `0` failures, exact outputs, `$0.0231`).
- [x] Rebuild Ubuntu 24.04 release tarball with `HEAD` via `scripts/build-release-ubuntu24.sh` (auto-detect kernel mode `21a8542`, 4.6× faster verifier streaming `c92c6ef`, matrix-by-matrix registration `f13679b`, 2.06× column-tiled kernel `9f7bc69`).
- [ ] Cross-region WAN RTT and GPU (`gpu-vulkan`) multi-VM cloud benchmarks.

---

## Status

States: `not started` → `in progress` → `implemented` (code + tests pass) → `verified` (gate demonstrated on real
components, with an evidence record and an independent review). See AGENTS.md, "Autonomous execution protocol".
Final-status boxes are only ticked at `verified`.

| item | state | next action |
|---|---|---|
| **P0** monorepo + core crates | in progress | Move verified LOAD/JOB and READY lifecycle messages to typed controls; preserve verification and replacement gates |
| **P1** coordinator API + WebSocket protocol | in progress | Exercise malicious-worker rejection and replacement recovery through the coordinator relay; then collect cross-host gate evidence |
| **P2** accounts, device linking, earnings ledger | in progress | credits, settlement, device-code login, **tokens with any mix of account/inference/contribute permissions** (2026-11-21, reviewed), logout revocation. Next: signed final receipts in settlement, Sybil-resistant pool admission, website `/link` page |
| **P3** contributor runtime (native + WASM) with schedules / limits / smart mode | not started | blocked on P0, P1 |
| **P4** website: dashboard, `/contribute`, playground | not started | blocked on P2, P3 |
| **P5** JS SDK + AI SDK provider | not started | with P3/P4 |
| **P6** desktop app (GPUI) + local OpenAI/AI-SDK endpoint | not started | blocked on P3 |
| **P7** cloud API (OpenAI + AI-SDK compatible) | in progress | Run the standardized API benchmark with 2, 4 and 6 workers; then tune queue limits and add tools/structured output |
| **P8** native mobile apps | not started | after P6 |
| **P9** CLI worker | in progress | v0.2.0 (2026-11-21): the terminal is the guide (`latent0 guide`, a test keeps help and USERGUIDE.md identical); `do` (private agent, permitted tools, sandboxed), `decide`, `serve` with typed structured output / tools / images / decisions (AI SDK + zod verified), device login, token permissions, `contribute --install-service`; next: launchd (macOS), cross-host evidence |
| **P10** node telemetry + real-time monitoring | not started | P10-basic is priority 5 |
| **P11** marketplace pricing and scheduling | not started | priority 8; simulator first |
| R1 generalised building blocks / plan DAG / multi-component registry | not started | after P0 (built in the new crates) |
| R2 multimodal input (VLM) | implemented | SmolVLM-256M private end to end: images through `serve` (data URLs), `run --image`, `decide --image`, typed output on images; lab vision-smoke 3/3. Needs bigger VLMs and the R1 generalisation |
| R3 bandwidth and round trips | partly done (`results/bandwidth.md`) | R3.5/R3.6 setup speed (needed by P3) |
| R7 JEPA prediction and planning | in progress | decision API delivered (`/v1/decisions`, `latent0 decide`: typed, verified, LLM/VLM-backed); the V-JEPA planner itself (7.1-7.6) not started |
| R4 worker-side MPC tier | not started | R4.1 design note |
| **S1** WAN round-trip scalability | verified (simulated WAN) | gate met: 2.22× median of 3 at 50 ms (client timer), identical output, two independent reviews; next: pass padding decision, RTT-aware placement |
| **S2** multiple concurrent quorums, operator isolation | implemented | 50 ms: 3w×4 sessions 2.48×, 9w 2.26×; LAN 9w 1.60× (4-core box). Gate needs ≥3 operators on separate hosts (labels used on one host) |
| **S3** worker acceleration (threads, GPU backends) | implemented | exact WGSL/wgpu kernel (`crates/latent0-gpu`), bit-identical on llvmpipe, Intel HD 630 (Vulkan/ANV), Quadro M2200 (NVK); kernel 1.5–3.3× the 8-thread CPU on Intel (one process per GPU); end to end on one host with 3 parties sharing the iGPU it is 3.9× slower than CPU (1.5B: 5.24 vs 1.33 s/token, identical output, 0 rejected) — a deployment needs one GPU per party/host. CUDA/ROCm/Metal untested (no hardware/driver). Next: cross-host GPU party; limb caching |
| **S4** larger models (Qwen2.5 0.5B→7B) + resource manager | implemented | verified end to end on the real stack (LAN, one host, shared pages): 0.5B 0.52 s/token, 1.5B fused 1.33, 3B unfused 1.24 (2 thr/worker), **7B unfused 2.68 s/token** (after the streamed client verifier kernel; 29 s/token before), all 0 rejected receipts; third independent review done (no high findings, fixes in). Gate met on one host; cross-host runs still needed |
| **S5** elastic scheduling | implemented | joins used within 0.7 s (warm); departures: claim-time spares (0.45–0.5 s) and spares requested from the API at failure time or for a worker unreachable at session start (0.55–0.76 s, s5h 6/6 verified); spares prefer model-warm workers; true capacity shortages fail closed. Next: cross-host runs |
| **S6** piece-aware scheduler + operator isolation | implemented | parties × pieces planner (`services/api/src/scheduler.rs`): an operator confined to one party, smallest piece count that fits advertised memory, exact-piece warmth, single-cost ranking; **Qwen2.5-7B verified across 9 workers (3 × 3 pieces, ~4.7 GB each), 2.75 s/token, identical output**; piece-aware recovery (cell replaced in 1.61 s). Needs independent review and multi-host runs |
| **C1** coordinator horizontal scaling | implemented | HRW ownership + epoch-fenced leases + draining + 307 redirects + API-minted relay tickets (`docs/COORDINATOR_SCALING.md`), 23 coordinator tests; needs independent review, ≥3-instance crash failover test, metrics, mTLS between instances |
| **C2** cloud registry & multi-VM benchmark automation | in progress | Live `latent0-stable` + `gs://registry.latent0.com` (`SmolLM2-135M#fused`, `Qwen2.5-7B#unfused`, `Qwen2.5-32B#unfused`, `Qwen2.5-72B#unfused`); verified on separate GCE VMs: `SmolLM2-135M` (3w/4w + mid-inference VM-kill recovery `$0.07`), `Qwen2.5-7B` (6w `$0.33`, 24w `<2 GiB` low-mem `$0.40`, 12w heterogeneous mixed-tier `$0.33`), `Qwen2.5-32B` (9w `$2.50`), and **`Qwen2.5-72B` (18w, 3×6 pieces, `0.062 tok/s`, 0/4,815 failures, `$2.88`)**; next: ship & verify Thin Private Client (signed client bundle + zero-disk HTTP shard streaming) on 135M → 7B, then scale to MoE (`Qwen3-30B-A3B` / `GLM-4.5-Air`) → `GLM-5.3` / `Mistral 4` |
| **S7** worker reputation + telemetry + public network page | implemented | profiles from client-observed verified jobs, classified outcomes, tiers incl. durable quarantine, audited overrides, bounded exploration; public aggregate `/v1/network/{summary,history,stream}` + real web page; strategy simulation in `results/scheduler-performance-comparison.md`. Needs independent review |
| **S8** elastic packing: many small pieces on many small nodes, swap and load/unload (`docs/ELASTIC_PACKING.md`) | in progress | **implemented** (CP1-CP8): elastic planner (packing, swap, diagnostics), slots/disk, coordinator prefetch, review fixes; live on one host: 12 small nodes ran 0.5B and 1.5B (1 GiB nodes, spread + swap), identical to plaintext. Next: open items in `docs/ELASTIC_PACKING.md`, 7B, separate machines |

**Order (revised 2026-11-19 at the user's direction: account API, Redis routing, and CLI inference first).**

| priority | deliverable | purpose |
|---|---|---|
| 1 | **P2-min/P7-min**: separate account and task API | users, scoped tokens, Postgres worker/task inventory, Redis events |
| 2 | **P1/P9**: CLI worker routing | outbound relay, account-linked heartbeat, pushed commands and tasks |
| 3 | **P9/P6-min**: local OpenAI endpoint | use the logged-in account's workers for verified local inference |
| later | web, desktop/mobile/JS apps, streaming/tools, earnings and cloud task execution | defer until the current vertical slice is reliable |

**The first vertical slice (revised 2026-11-19)**
- A separate Rust account/task API stores users, scoped tokens, worker records and queued tasks in PostgreSQL; Redis
  Streams journal task/command events and Pub/Sub pushes them to connected worker WebSockets.
- The Rust coordinator API persists relay records, tracks worker sessions and relays opaque end-to-end encrypted
  client-worker WebSocket frames.
- The CLI configures an identity and resource policy, runs within its schedule, and joins the coordinator over an
  outbound WebSocket; it also connects to the account API for commands and task offers. User/API tokens are stored in
  a 0600 local profile.
- `latent0 api serve` hosts loopback OpenAI-compatible models/chat endpoints. It runs verified local inference using
  the logged-in user's registered workers. Cloud chat currently creates a durable queued task and pushes offers;
  cloud execution/results are still open.
- Linux server/desktop first; text LLMs only. Web, hosted inference API and other apps follow after this works.
- Browser contribution remains an experiment; mobile comes later.

---

## Monorepo layout (target)

```
latent0/
  Cargo.toml                 # Rust workspace
  package.json, pnpm-workspace.yaml   # JS workspace
  crates/                    # reusable Rust core (no network services here)
    latent0-field            # F_p arithmetic, sharing (additive, Shamir, seeded), packing, compact replies
    latent0-kernel           # exact limb GEMM, QMatrix, (R1) linear-op IR, shard-region execution; SIMD + WASM SIMD128
    latent0-models           # model loading → IR (Llama today; ViT, VLM, V-JEPA in R1/R2/R7)
    latent0-registry         # manifests, canonical JSON, Ed25519 signing, shard cutting, CDN layout
    latent0-verify           # Freivalds, receipts, identities, exposure + checkpoint ledgers
    latent0-proto            # wire messages (worker ↔ coordinator ↔ client), versioned schema, Noise channel
    latent0-client           # private inference session: sharing, client-side nonlinear ops, KV cache, verification
    latent0-worker           # contributor runtime core: cache, RAM-budget LRU, job execution, receipts (WASM-capable)
    latent0-contrib          # schedules, limits, smart/idle policy, platform hooks (trait per OS)
    latent0-sysinfo          # node stats collection per platform (CPU, RAM, disks, GPU, OS, battery, version)
    latent0-ckks             # zero-trust CKKS tier (from ckks/: engine, full, dist)
    latent0-mpc              # (R4) worker-side MPC
    latent0-research         # experiment 1 (keyed transform, attacks) and benchmark harnesses; not a product dependency
  services/
    coordinator              # Rust: central WebSocket server (registry of workers, scheduling, relay, credits)
    telemetry                # Rust: ingest of node stats + live metrics (time-series store), real-time stream to dashboards
    api                      # Rust: cloud OpenAI- and AI-SDK-compatible HTTP API (separate deployable)
    accounts                 # Rust: users, devices, tokens, earnings ledger (Postgres); used by api + coordinator
  apps/
    cli                      # `latent0` terminal app: worker, status, login, earnings
    web                      # website (separate from the API): login, dashboard, /contribute, playground
    ops                      # internal real-time operator dashboard (network health, throughput)
    desktop                  # Rust + GPUI: contributor + local OpenAI/AI-SDK endpoint
    ios                      # Swift, Rust core via UniFFI
    android                  # Kotlin, Rust core via UniFFI
  packages/
    sdk-js                   # @latent0/sdk: WASM bindings of client + worker, auth, contribute
    ai-sdk-provider          # @latent0/ai-sdk-provider (Vercel AI SDK)
    ui                       # shared web UI components (stats, schedules, limits)
  bindings/
    uniffi                   # Rust → Swift/Kotlin bindings for latent0-worker + latent0-contrib + latent0-client
  docs/ results/ PLAN.md AGENTS.md
```

---

## P0: monorepo and clean core crates (target 2–3 weeks; **P0-min ≈ 1 week first**)

**Goal:** the experiments become reusable crates with clean APIs. Existing behaviour is preserved, and every
existing test passes from its new home.

**P0-min (do this first).** Extract only what the vertical slice needs:
- `latent0-field`, `latent0-kernel` (current kernels), `latent0-registry`, `latent0-verify`, `latent0-proto`,
  `latent0-client`, `latent0-worker`.
- A `Transport` trait with an in-process implementation and a WebSocket implementation.

The rest of P0 (full split, WASM, rustdoc polish) follows when needed. Don't finish every crate before exposing the
first API.

- [ ] **P0.1 Workspace skeleton:**
  - [x] Root `Cargo.toml` workspace.
  - [x] Move the existing `src/` and experiment 1 integration tests to `crates/latent0-research`.
  - [ ] Split `ckks/src` into the crates above.
    - [x] `latent0-field` owns field arithmetic, additive/Shamir sharing, and compact encodings; `ckks::ss` re-exports the API.
    - [x] `latent0-kernel` owns `QMatrix`, quantization, and exact share multiplication; `ckks::ss` re-exports the API.
    - [x] `latent0-registry` owns signed manifests, shard metadata/assembly, canonical JSON and digest helpers; CKKS retains a model-loading adapter.
    - [x] `latent0-verify` owns identities, receipts, exposure and checkpoint ledgers; CKKS re-exports the API.
    - [x] `latent0-worker` owns the content-addressed shard cache and verified job executor; CKKS re-exports both modules.
  - [x] `latent0-proto` defines versioned controls, opaque data frames, in-process/WebSocket transports, and a pinned
        Noise NK transport wrapper.
  - [ ] `latent0-client` owns the private inference session. It currently provides validated typed session config;
        `SsBackend` remains in CKKS pending worker transport decoupling.
  - [ ] Keep thin CLI binaries (`latent0`, `latent0-ckks`) in `crates/latent0-research/bin` or `tools/`.
  - [x] Keep shell build paths working (`setup.sh` builds the workspace package; CLI executable remains `target/release/latent0`).
- [x] **P0.2 Dependency hygiene.** The `ckks` crate currently needs nightly (poulpy) and AVX2 flags. Isolate that to
      `latent0-ckks`, so the other crates build on **stable** and for `wasm32-unknown-unknown`.
- [ ] **P0.3 Remove process and env coupling from the core:**
  - [ ] Today the session spawns `ss-party` child processes, and many knobs are env vars.
  - [x] Add typed `SessionConfig` for startup, protocol selection, runtime lease/retry/hedging/wire controls, and verified storage paths; legacy CLI envs are translated at the adapter.
  - [ ] Drive the session through `Transport` implementations (in-process, child process, WebSocket relay).
  - [ ] Env vars only in binaries and tests.
- [ ] **P0.4 Public APIs plus docs:** `Session::builder()`, `Worker::new(config)`, `Registry::open`, `verify::*`. Add
      rustdoc and examples.
- [ ] **P0.5 WASM builds:**
  - [x] `latent0-field`, `latent0-kernel` (scalar fallback), `latent0-registry`, `latent0-verify`, `latent0-proto`,
        `latent0-worker` and `latent0-client` compile to wasm32.
  - [x] Add and compile an opt-in SIMD128 kernel path.
  - [ ] Benchmark kernel throughput in a browser (Chrome headless) vs native, labelled as such.
- [ ] **P0.6 CI:** Rust stable + nightly matrix, wasm build, clippy, the test suites (gating heavy model tests behind
      a feature or label).
- [ ] **P0.7 Gate:**
  - [x] All existing suites pass in the workspace: `secret_sharing`, `sharding`, `bandwidth`, `verified`,
        `ckks_verify`, the lib tests, experiment 1.
  - [ ] A wasm32 worker computes one verified round against a native client in a test.

## P1: central WebSocket coordinator and protocol (target 3–4 weeks)

**Goal:** every contributor connects outbound to one coordinator; jobs, shards and encrypted traffic flow through
it.

- [ ] **P1.1 Protocol schema** (`latent0-proto`):
  - [ ] Versioned message types: HELLO (identity + capabilities + limits + node stats), JOB, READY, ROUND (encrypted
        payload), RECEIPT, HEARTBEAT (+ live stats), PAUSE / RESUME, CREDIT, STATS.
  - [ ] JSON for control, binary frames for data.
  - [ ] Generate TS types for the JS SDK and Swift/Kotlin via UniFFI.
- [ ] **P1.2 Coordinator service** (`services/coordinator`, Rust, tokio + axum WebSockets):
  - [ ] Connection auth: anonymous session token, or a user/device token.
  - [ ] Worker registry with capabilities, limits and live availability; heartbeats; leases.
- [ ] **P1.3 End-to-end encryption through the relay:**
  - [ ] Client ↔ worker Noise sessions are tunnelled through the coordinator, so it relays ciphertext and never sees
        shares.
  - [ ] Worker static keys are pinned from the coordinator-signed worker record (fixes today's "key over the spawn
        pipe").
  - [ ] Optional later: WebRTC direct links to cut the extra hop.
- [ ] **P1.4 Scheduler:**
  - [ ] Placement by capability, RAM budget, cached shards (prefer warm), region/RTT, and **operator-disjointness**.
  - [ ] Exposure-ledger enforcement.
  - [ ] Replacement with lease semantics (as fixed in experiment 6); replacement caps.
- [ ] **P1.5 Credits hook:** every verified round (reported by the client's verifier, matched to the worker's
      receipt) produces a credit event. The client is the verifier, so credits need its signed attestation; the
      coordinator cross-checks the receipts.
- [ ] **P1.6 Anonymous-contributor policy:**
  - [ ] Browser / anonymous workers count as **capacity, not privacy anchors**.
  - [ ] At least one share-holder per request comes from a vetted or long-standing identity, configurable per tier.
  - [ ] This follows from the Sybil analysis (earlier session notes, `docs/EXPERIMENT6.md` §6).
- [ ] **P1.6b Coordinator bandwidth and egress cost (measure BEFORE scaling past a few hundred workers):**
  - [ ] End-to-end encryption protects confidentiality but does not reduce bytes: the relay carries every share in
        and every reply out.
  - [ ] Order of magnitude from our measurements: ~2.6 MB of client upload per prompt token on 1.7B, plus replies.
  - [ ] Measure bytes relayed per token and per request, and $/GB egress at the target host.
  - [ ] Model the cost per 1M tokens.
  - [ ] Mitigations to evaluate:
    - WebRTC / QUIC direct client↔worker links, with the coordinator for control only;
    - regional relays;
    - placing relays where egress is cheap;
    - R3 bandwidth cuts.
  - [ ] Decision gate: relay vs direct, with numbers.
- [ ] **P1.7 Load tests:**
  - [ ] Thousands of simulated workers (synthetic).
  - [ ] Coordinator CPU and bandwidth per relayed round.
  - [ ] Relay latency added (local vs simulated WAN).
- [ ] **P1.8 Gate:** the existing verified test scenarios pass over the WebSocket transport (n=3, 135M), including
      the malicious-worker matrix.

## P2: accounts, device linking and the earnings ledger (target 2–3 weeks)

- [ ] **P2.1 Accounts service** (`services/accounts`, Postgres):
  - [ ] Users, devices, API keys and tokens.
  - [ ] Login: email magic link plus OAuth providers (decide which).
- [ ] **P2.2 Device linking:**
  - [ ] Desktop/mobile: in-app login, or a device-code flow (show a code, confirm on the website).
  - [ ] Browser: website session.
  - [ ] SDK/CLI: API token.
  - [ ] A device's Ed25519 worker identity is bound to the account.
- [ ] **P2.3 Anonymous → account claim:** anonymous `/contribute` sessions get a claim token; logging in during the
      session moves its verified credits to the account.
- [ ] **P2.0 Caveat: verified computation ≠ verified economic value.** Credits for verified rounds × FLOPs is a
      starting point to *measure* contributor economics, not a fair payout model.
  - [ ] Hardware differs in throughput, so payout should reward useful completed work, not effort.
  - [ ] A malicious client can collude with workers to generate credit-earning requests (wash trading).
  - [ ] Needed before any real-money payout:
    - **demand-backed work accounting:** only work for paying / quota-holding requests settles;
    - per-account and per-device rate limits;
    - anti-fraud: client-worker collusion detection, self-dealing checks (same account / operator / IP / ASN on both
      sides), anomaly detection on credit velocity;
    - a payout model based on completed, verified, demanded work (ties into P11).
- [ ] **P2.4 Earnings ledger** (P2-min: this item plus P2.1 login-or-token and the P2.5 totals only):
  - [ ] Append-only; credits = verified rounds × work units (FLOPs of the shard regions computed).
  - [ ] Per device, per day; tamper-evident (hash chain).
  - [ ] Unverified or rejected work earns nothing.
  - [ ] Cheaters are blocked (identity and account).
- [ ] **P2.5 Stats API** (read-only, used by web and apps): totals, per device, per day, current status.
- [ ] **P2.6 Gate:** a linked desktop worker and an anonymous browser worker both accrue credits for verified
      rounds; a malicious worker accrues none and is blocked.

## P3: contributor runtime: schedules, limits, smart contribute (target 3–4 weeks)

- [ ] **P3.1 `latent0-contrib` policy engine (shared by every app):**
  - [ ] schedules (weekly windows, time zone);
  - [ ] limits: CPU %, threads, RAM budget (feeds the worker's LRU budget), disk cache cap, bandwidth per day,
        on-charger-only, Wi-Fi-only, thermal;
  - [ ] pause/resume.
- [ ] **P3.2 Smart contribute:**
  - [ ] Idle detection per platform (OS idle time, screen lock, no fullscreen app, low CPU load).
  - [ ] Starts at a low share (e.g. 1 thread, small RAM budget) and ramps up slowly.
  - [ ] **Yields within ~1 s** on user input, heat or a battery drop.
  - [ ] Never on battery below a threshold.
- [ ] **P3.3 Platform hooks** (trait implementations):
  - [ ] Linux, macOS, Windows (desktop).
  - [ ] Browser (Page Visibility, `navigator.hardwareConcurrency`, Web Workers, an energy heuristic).
  - [ ] iOS and Android (P8).
- [ ] **P3.4 Native runtime:** `latent0-worker` + `latent0-contrib` + WebSocket transport as one embeddable
      component; a CLI `latent0-worker` for servers.
- [ ] **P3.4b Platform priority:** Linux, macOS and Windows first, both native and CLI. Browser contribution is an
      **experiment** (P3.5). Mobile is later (P8).
- [ ] **P3.5 WASM runtime (experiment):**
  - [ ] Note that **WebGPU acceleration is a separate implementation path** (WGSL compute kernels with their own
        exactness proofs), not a byproduct of the WASM CPU kernels. Track it as its own item if the experiment shows
        demand. the same component in Web Workers, with OPFS for the shard cache (quota-aware) and
      SharedArrayBuffer/threads when cross-origin isolated.
- [ ] **P3.6 Gate:**
  - [ ] Policy unit tests (schedules, limits, ramp, yield latency).
  - [ ] A browser worker and a desktop worker serve verified rounds within their limits.
  - [ ] Measured yield time on user activity.

## P4: website (`apps/web`, separate deploy from `services/api`) (target 3–4 weeks)

- [ ] **P4.1 Stack:** decide the framework (e.g. Next.js or SvelteKit + `packages/ui`). Talk to `services/accounts`
      and the coordinator only through their public APIs.
- [ ] **P4.2 Auth:** login/logout, device management, API keys.
- [ ] **P4.3 Dashboard:**
  - [ ] Contributed compute, verified rounds, credits earned (totals and history).
  - [ ] Per-device status, schedules and limits (edit remotely).
- [ ] **P4.4 `/contribute` (public):**
  - [ ] Anyone can start contributing in the browser (WASM worker), with live stats.
  - [ ] Anonymous by default, with a "log in to keep your credits" claim.
  - [ ] Clear disclosure of resource use; pause/stop.
- [ ] **P4.5 Homepage playground:**
  - [ ] A prompt box. The **private client runs in the browser** (WASM `latent0-client`), so the prompt stays local.
  - [ ] Shows verified-round count and receipts.
  - [ ] **While the tab is open after a submission, the visitor auto-contributes**, with a disclosure banner and a
        one-click pause (honest consent UX; check legal requirements per region).
- [ ] **P4.6 Gate:**
  - [ ] Playground answer matches plaintext top-1 for a small model.
  - [ ] Contribution credits show on the dashboard after login.
  - [ ] Lighthouse/perf budget on the contribute page (doesn't freeze the tab).

## P5: JavaScript SDK and AI SDK provider (target 2–3 weeks, alongside P4)

- [ ] **P5.1 `@latent0/sdk`:**
  - [ ] `createClient({ auth })` → private chat completions (client runs locally in WASM / Node).
  - [ ] `contribute({ limits, schedule, smart })`.
  - [ ] Typed events (rounds, credits, receipts).
- [ ] **P5.2 `@latent0/ai-sdk-provider`:** a Vercel AI SDK provider (`streamText`, `generateObject` with
      zod/structured output, tools). Typed end to end.
- [ ] **P5.3 Node runtime:** the same SDK on Node (native addon via napi-rs or WASM) for server-side agents.
- [ ] **P5.4 Gate:** the AI SDK example app streams a private completion and a structured object; contract tests
      against the OpenAI-compatible schema.

## P6: desktop app (Rust + GPUI) (target 4–6 weeks)

- [ ] **P6.1 App shell (GPUI):**
  - [ ] Status (contributing / idle / paused), earnings, devices.
  - [ ] Schedule editor, limits, smart-contribute toggle.
  - [ ] Login / device-code linking; tray/menu-bar presence; auto-start.
- [ ] **P6.2 Embedded contributor:** `latent0-worker` + `latent0-contrib`, connected to the coordinator.
- [ ] **P6.3 Local endpoint** on `127.0.0.1`:
  - [ ] **OpenAI-compatible** `/v1/chat/completions` (streaming, tools, JSON schema) and `/v1/models`.
  - [ ] **AI-SDK-compatible** (the OpenAI-compatible provider plus typed structured output).
  - [ ] It runs the **private client locally** and talks to the network with the user's credentials.
  - [ ] Local auth token so other local users or apps can't use it unasked.
- [ ] **P6.4 Packaging:** macOS (signed, notarised), Windows, Linux. Auto-update.
- [ ] **P6.5 Gate:**
  - [ ] An off-the-shelf OpenAI client and an AI SDK app work against localhost unchanged.
  - [ ] Contribution respects schedules and limits.
  - [ ] Earnings update.

## P7: cloud API (`services/api`) (target 2–3 weeks)

**Streaming design note (2026-11-19):** Keep the durable task dispatcher as the only inference executor. The CKKS
client emits generated text deltas as JSONL on stdout while it runs; the dispatcher publishes those deltas to a
task-scoped Redis Pub/Sub channel. The HTTP handler subscribes before enqueueing the task, then converts events to
OpenAI SSE chunks. The final verified completion is still written to Postgres. Streaming exposes generated text to
the authenticated API caller, but never sends prompts or shares on the stream channel. Redis Pub/Sub is transient;
the durable task result remains the recovery path if the SSE connection drops. The dispatcher has no fixed generation
count: FIFO tasks launch as soon as each can reserve a worker quorum. It uses the minimum three-worker Shamir t=2
quorum when available, starts additional jobs while another full quorum remains, and uses spare workers for
replacement when they cannot form another quorum. Two workers can run t=1; one worker cannot safely serve a Shamir
generation because its single share would reveal the input. Requests wait in a bounded durable queue (1,024 queued
cloud chat tasks per account); each API token has a 600-request/minute chat limit. Both streaming and buffered HTTP
handlers subscribe before enqueueing and wait for task completion events,
avoiding repeated database status polls under load. API-managed chat jobs do not fan out no-op task offers to every
worker.

- [ ] **P7.1 Endpoints:** OpenAI-compatible `/v1/chat/completions` (SSE streaming), `/v1/models`, tools, structured
      output; AI-SDK compatible. Auth by login session or API key; **billing hooks stubbed (paid later)**.
- [ ] **P7.2 Hosted private client:** the gateway runs `latent0-client` and dispatches to the network through the
      coordinator.
  - [ ] Document the trust difference prominently: the gateway sees prompts.
  - [ ] Record a TEE-hosted gateway as a later option.
- [ ] **P7.3 Rate limits and quotas per account;** usage records feed the future billing.
- [ ] **P7.4 Gate:** OpenAI SDK and AI SDK contract tests pass against the hosted API; verified-round receipts are
      attached to responses (header or metadata).

## P8: native mobile apps (target 6–8 weeks)

- [ ] **P8.1 Shared core via UniFFI:** `latent0-worker`, `latent0-contrib`, the transport.
- [ ] **P8.2 iOS (Swift / SwiftUI):**
  - [ ] Login, earnings, schedules and limits.
  - [ ] Contribution only while the app is foreground or in permitted windows. iOS forbids long-running background
        compute; `BGProcessingTask` gives short, OS-chosen windows (on charger, Wi-Fi).
  - [ ] **Expect modest contribution;** state this in the app.
- [ ] **P8.3 Android (Kotlin / Compose):**
  - [ ] Foreground-service contribution with a persistent notification.
  - [ ] Charger, Wi-Fi and thermal constraints via WorkManager.
- [ ] **P8.4 Gate:** both apps serve verified rounds under their constraints; earnings sync with the website.

## P9: CLI worker (`apps/cli`) (target 1–2 weeks, with P3)

- [ ] **P9.0 Target public CLI UX (see [USERGUIDE.md](USERGUIDE.md)):**
  - [ ] Unified single-executable UX across four command groups:
    - `ACCOUNT`: `signup`, `login`, `logout`, `whoami`
    - `AI`: `models`, `run <prompt> [--model <key>] [--contribute] [--contribute-name <name>]`, `chat [--model <key>] [--contribute]`, `do [<task>] [--non-interactive] [--contribute]`, `serve [--bind 127.0.0.1:8790]`
    - `NETWORK`: `contribute --name <name> [--group <group>] [--token <token>]` (automatic device identity, grouping, and worker lifecycle; no manual worker app setup)
    - `ACTIVITY`: `usage`, `balance`
  - [ ] Scoped non-interactive auth via `--token`, `LATENT0_API_TOKEN`, and `LATENT0_CONTRIBUTE_TOKEN` for CI/containers.
- [ ] **P9.1 Commands:**
  - [ ] `latent0 worker init`, `worker config`, `worker register` and `worker status` (initial config/API slice implemented).
  - [ ] `latent0 login` (device-code) and `latent0 token set` (later; current API uses an operator bearer token).
  - [ ] `latent0 worker run` (foreground) and `latent0 worker install` (systemd user unit / launchd agent).
  - [ ] Live `worker status` (state, rounds/s, credits, limits, cache) and `latent0 earnings`.
  - [ ] Resource caps, weekly schedules and smart mode are persisted in TOML; runtime enforcement remains to implement.
- [ ] **P9.2 Headless smart mode:** use system load / idle time rather than UI input. A server profile can contribute
      100% within limits.
- [ ] **P9.3 Uses the shared runtime:** `latent0-worker` + `latent0-contrib` + `latent0-sysinfo` +
      `latent0-proto`. Single static binary per platform; also a container image.
- [ ] **P9.4 Replaces the old research binaries' `ss-party` for real deployments.** The research binaries remain for
      experiments.
- [ ] **P9.5 Gate:** a CLI worker on another machine (or container) joins the coordinator, serves verified rounds,
      respects its limits, and shows credits on the website.

## P10: node telemetry and real-time monitoring (target 2–3 weeks; schema with P1)

- [ ] **P10.1 `latent0-sysinfo`:** collect CPU (model, cores, load), RAM (total / available), disks (total / free on
      the cache volume), GPU (vendor, VRAM where available), OS / platform / arch, app kind and version, runtime
      (native / WASM / mobile), battery / charging, coordinator RTT.
  - Browser: what the platform exposes (`hardwareConcurrency`, `deviceMemory`, UA-CH, storage estimate).
  - Mobile: OS APIs.
- [ ] **P10.2 Reporting:** full stats at HELLO; deltas and live state on each heartbeat (≈5 s).
  - [ ] Throughput counters per node: rounds served / verified / rejected, bytes, compute time, resident shards,
        cache hits.
  - [ ] **Privacy rule:** telemetry never contains prompts, shares, outputs, or anything derived from user data. Only
        machine and throughput facts. Documented in the privacy policy.
- [ ] **P10.3 Ingest + storage** (`services/telemetry`): from the coordinator into a time-series store (decide
      ClickHouse / Timescale / Prometheus-compatible). Retention policy; per-node rollups.
- [ ] **P10.4 Real-time metrics:**
  - [ ] Network-wide: online nodes (by platform / version / region / runtime), verified rounds/s, tokens/s, bytes/s,
        round latency p50/p95/p99, escalations, replacements, receipt rejections, Freivalds failures, queue depth,
        coordinator load.
  - [ ] Streamed live (WebSocket / SSE) to dashboards.
- [ ] **P10.5 Dashboards:**
  - [ ] `apps/ops` (internal, live network view, alerts).
  - [ ] Website and app views of a user's own nodes (live throughput, history).
  - [ ] Public network stats on `/contribute` (aggregate only).
- [ ] **P10.6 Scheduler feedback:** the scheduler uses live stats (RTT, load, measured throughput) for placement and
      to prefer warm caches.
- [ ] **P10.7 Gate:**
  - [ ] With 3+ real nodes (CLI, desktop, browser), the ops dashboard shows each node's stats and live throughput
        within ≈5 s.
  - [ ] Network totals match the earnings ledger's verified rounds.
  - [ ] A synthetic load test with 1,000+ simulated nodes keeps ingest latency within budget.

## P11: marketplace pricing and scheduling (target 4–6 weeks; after P2-min and P7)

**Goal:** the mechanism behind Latent0's pricing proposition: dynamic pricing, customer price ceilings and
willingness to wait. Without it there are contribution credits but no marketplace.

- [ ] **P11.1 Worker offers:** workers or operators publish bids, a price per unit of verified work, or accept a
      market rate. Hardware class, availability window and region are attached (from P10 telemetry).
- [ ] **P11.2 Customer orders:**
  - [ ] Every request carries a **maximum price** and a **deadline / willingness to wait** (interactive vs batch).
  - [ ] API: OpenAI-compatible fields plus extensions (headers or metadata) for price ceiling and latency class.
- [ ] **P11.3 Matching and queueing:**
  - [ ] Match requests to worker capacity under price ceilings, privacy constraints (operator-disjointness, vetted
        minimum) and latency class.
  - [ ] Queue batch work for cheaper windows (idle contributors at night).
- [ ] **P11.4 Estimated completion time and price quotes** before a request runs, from live telemetry (P10)
      and the queue state.
- [ ] **P11.5 Verified-work settlement:**
  - [ ] Settle only rounds that passed verification for requests that were paid for (demand-backed, see P2.0).
  - [ ] Failed or rejected work is not paid; cheaters are slashed / blocked.
- [ ] **P11.6 Platform margin and fees;** a settlement ledger separate from the contribution credits; reports.
- [ ] **P11.7 Simulation first:** an agent-based market simulator with synthetic workers and demand, to tune
      matching, pricing and anti-fraud before real money.
- [ ] **P11.8 Gate:**
  - [ ] Simulated market with 1,000+ workers and synthetic demand: price ceilings respected, deadlines met at quoted
        rates, settlement totals reconcile with verified rounds.
  - [ ] Collusion scenarios in the simulator don't profit.

---

## S: scaling, WAN, acceleration and larger models (user directive, 2026-11-19)

The user directed the next sessions to make Latent0 scale: WAN round trips first, then concurrent quorums, worker
acceleration, larger models and elastic scheduling. These items take priority over the P-items above, in this
order: **S1 → S2 → S3 → S4 → S5**. Security properties (end-to-end confidentiality, Freivalds on every
outsourced linear map, signed plans/receipts, exposure and checkpoint ledgers, operator separation) may not be
weakened by any of them. Deliverables: `results/{model-scaling-analysis,gpu-backend-analysis,
elastic-worker-scaling,distributed-performance-optimization,security-invariants}.md`, raw JSON next to them.

Development machine (inventory in `results/resource-inventory.json`): i7-7820HQ 4C/8T, 30 GiB RAM, 255 GB free
disk, no usable CUDA (Quadro M2200 on nouveau, no NVIDIA driver), Intel HD 630 + Mesa Vulkan, no ROCm, no Metal,
no root (no `tc netem`: WAN is simulated with `tools/netem-proxy`).

- **S1 WAN round trips.** The fused protocol needs 2·layers+2 sequential client↔worker rounds per target pass;
  per token ≈ rounds × (RTT + per-round work).
  - [x] userspace WAN proxy (`tools/netem-proxy`, delay/jitter/bandwidth) and `L0E_WORKER_DELAY_MS` in
        `scripts/e2e-full-stack.sh`; `scripts/wan-sweep.sh`.
  - [ ] baseline real-stack sweep at RTT 0/5/20/50/100 ms (decode, TTFT, plain vs fused prefill).
  - [ ] client-side draft speculative decoding in the product client (`serve-client`), fixed width.
  - [ ] RTT-adaptive prefill protocol (plain only when saved compute > extra rounds × measured round cost).
  - [ ] measured comparison and security argument in `results/distributed-performance-optimization.md`.
  - [ ] study: fewer rounds per pass (client-side layer-0 QKV / LM head), cross-request batching per round,
        worker-side MPC (R4) for co-located worker groups.
  - Gate S1: at 50 ms RTT, measured verified decode tokens/s improves ≥2× over the baseline on a model with a
    usable draft, with identical verified output, and the security argument is reviewed independently.
- **S2 concurrent quorums.** Gate: with 6 and 9 workers from ≥3 operators, aggregate verified throughput rises
  over 3 workers while no quorum contains two workers of one operator; measured on the real stack.
- **S3 worker acceleration.** Gate: measured protected-op and end-to-end speedups for CPU threads; any GPU
  backend bit-exact against the CPU kernel on at least one real device; untestable vendors reported as such.
- **S4 larger models + resource management.** Gate: Qwen2.5-0.5B and -1.5B verified end to end with budgets
  enforced and artifacts cleaned through the manifest; 3B/7B attempted within the box limits or the exact hardware
  need reported.
- **S5 elastic scheduling.** Gate: a worker that joins mid-run becomes useful without manual steps, and a
  departure during inference recovers, both on the real stack.

---

## Research track

## R1: generalise the kernel, registry and plan (target 3–4 weeks)

**Goal:** any model whose heavy parts are linear maps can be registered, sharded, executed by verified workers and
checked by Freivalds. That covers a ViT, a CNN block, a UNet/DiT block and a JEPA predictor, not just Llama layers.

- [ ] **1.1 Linear-op IR** (`ckks/src/ops.rs`, new)
  - [ ] `Linear { W, bias: Option }`. The client adds the public bias after reconstruction (keeps the worker map
        purely linear and Freivalds-checkable).
  - [ ] `Conv2d` via im2col, with stride, padding and dilation. Grouped/depthwise conv as block-diagonal matrices.
  - [ ] `PatchEmbed` (a conv with stride = kernel) and `CrossAttnProj` (queries from one stream, keys/values from
        another).
  - [ ] Fused blocks: generalise today's round A/B to "[x₁ | x₂] → [A x₁ | B x₁ + C x₂]" built from IR ops.
  - [ ] Exactness bounds per op (limb arithmetic, |W|·cols headroom) carried in the IR, not hard-coded.
- [ ] **1.2 Client-side non-linear catalogue** (`ckks/src/nonlinear.rs`, new)
  - [ ] RMSNorm, LayerNorm (mean + bias), GroupNorm, GELU (exact/tanh), SiLU, softmax, RoPE / 2D-RoPE / learned
        position embeddings, timestep embedding.
  - [ ] Each has a plaintext reference and a unit test against candle.
- [ ] **1.3 Execution plan as a DAG** (`registry.rs`)
  - [ ] `ExecutionPlan { nodes: [ {id, kind: linear|client, op, inputs, tensors, outputs} ] }`, signed and digested
        as today.
  - [ ] The Llama plan is re-expressed in the DAG with **identical digests of the kernel tensors**. The plan digest
        changes; record that in the Log.
  - [ ] Skip connections and multi-input nodes (needed by UNet/DiT later).
  - [ ] Per-node round assignment: which nodes share one client↔worker round.
- [ ] **1.4 Multi-component manifests**
  - [ ] `components: [vision_tower, projector, language_model, …]`, each with tensors, shards and source files.
  - [ ] `registry register --pipeline <name>` for HF repos with several weight files (e.g. SmolVLM).
  - [ ] Conv kernels sharded by output channel; the shard size target is unchanged.
- [ ] **1.5 Generic model loader** (`ckks/src/models/`)
  - [ ] Llama (existing), ViT/SigLIP, a small CNN block, a small UNet/DiT block (weights only, no generation loop),
        and the V-JEPA encoder and predictor.
  - [ ] The architecture is described by config → IR, not by hand-written Rust per model.
- [ ] **1.6 Worker kernel and verification on the IR**
  - [ ] Workers execute IR nodes over shard regions, with the existing LRU and RAM budget.
  - [ ] Freivalds vectors per IR node (rᵀM for any linear node, including conv-as-matrix); per-party checks
        unchanged.
  - [ ] Receipts name IR node ids instead of `layer.N.round_a`.
- [ ] **1.7 Tests**
  - [ ] Bit-exact (integer) private execution vs a plaintext integer reference for: one ViT block, one conv layer,
        one DiT block (single forward, no sampling) and the V-JEPA predictor block.
  - [ ] The whole existing suite passes unchanged: `secret_sharing`, `sharding`, `bandwidth`, `verified`,
        `ckks_verify`.
  - [ ] Attack tests re-run on a non-Llama model (weights / scales / plan tampering on a ViT).

**Gate R1:** a ViT encoder and one DiT block run privately with verified workers and match the plaintext integer
reference exactly. All existing tests pass.

---

## R2: multimodal input with a VLM (target 2–4 weeks)

**Goal:** SmolVLM-class models answer questions about images privately. The image never leaves the client in the
clear.

- [ ] **2.1 Pipeline:** image → encoder → projector → LLM (with image tokens) → text.
- [ ] **2.2 Default mode: local encoder.**
  - [ ] The vision tower (and projector) runs on the client in plaintext. Only the LLM is outsourced.
  - [ ] Record the client CPU time and RAM this costs.
- [ ] **2.3 Optional mode: private encoder.** The vision tower runs on the workers like any other IR (phase 1), for
      weak clients. Measure bytes per image and rounds per image.
- [ ] **2.4 Batched image tokens:** all patch tokens of an image go in one round per layer (round count independent
      of image size; bandwidth proportional to it).
- [ ] **2.5 Audio, optional stretch:** same pattern with a small audio encoder (local by default).
- [ ] **2.6 Tests and benchmark**
  - [ ] Synthetic test images only (generated patterns and shapes, no real photos).
  - [ ] Top-1 answer tokens match plaintext.
  - [ ] Attack suite on the VLM pipeline.
  - [ ] `results/multimodal.md`: bytes and latency per image (local vs private encoder), per token, cold and warm.

**Gate R2:** a private VLM answer matches plaintext top-1. With a local encoder, the per-image overhead is only the
LLM's image-token prefill. Numbers are published.

---

## R3: bandwidth and round-trip reductions (target 3–6 weeks)

**Goal:** halve client bytes again and cut rounds where possible. This is needed for image-heavy inputs, JEPA
batches and, later, generation.

Done already (see `results/bandwidth.md`): seeded Shamir, 61-bit packing, compact replies from t+1, a 28-bit
activation cap (−43%).

- [ ] **3.1 Smaller field**
  - [ ] Study p ≈ 2⁴⁰–2⁴⁵: exactness bounds per IR op, a new limb split, accuracy impact.
  - [ ] Prototype behind a flag.
  - [ ] Expected saving 25–35% (estimate, to be measured).
- [ ] **3.2 Per-node activation precision:** a precision budget per IR node (logits need more than ViT MLPs),
      chosen by measured accuracy, not guessed.
- [ ] **3.3 Fused rounds for ViT/DiT/predictor blocks:** extend the 2-rounds-per-layer trick through the plan DAG
      (1.3).
- [ ] **3.4 Speculative decoding with a local draft model** for the LLM side of a VLM. It exists for text; reuse it.
- [ ] **3.5 Faster hashing for setup**
  - [ ] SHA-256 with hardware acceleration (`sha2` `asm`) or BLAKE3 for cache re-checks.
  - [ ] Option to verify on download only (Freivalds covers execution).
  - [ ] Target: 1.7B warm setup under 15 s (today 45–99 s).
- [ ] **3.6 Client rᵀW cache:** compute the secret Freivalds vectors once per model per client (kept local and
      secret), not per session (1.7B: today 74–94 s per session).
- [ ] **3.7 Benchmarks:** bytes per token / per image token / per JEPA candidate before and after, local IPC and
      simulated WAN kept separate.

**Gate R3:** at least −30% client bytes on the VLM and JEPA workloads with no accuracy loss; 1.7B verified setup
under 20 s warm.

---

## R7: JEPA-style prediction and decision models (target 4–6 weeks; after 1, ideally after 3)

**Goal:** private, verifiable planning with a V-JEPA-style encoder and action-conditioned predictor. Observations
and plans stay private; every decision is provably computed with the approved model.

- [ ] **7.1 Models:** register the V-JEPA 2 (ViT-L class) encoder and its action-conditioned predictor (or a
      smaller open equivalent) through phase 1. Note the licences in the manifest.
- [ ] **7.2 Encoder placement:** local by default; private via phase 1/2 for weak clients.
- [ ] **7.3 Batched predictor rollouts**
  - [ ] N candidate action sequences × horizon in one round per predictor layer.
  - [ ] Scoring and selection (sample-and-select / CEM loop) on the client.
  - [ ] Rounds independent of N; bytes proportional to N.
- [ ] **7.4 Decision receipts:** a signed per-decision bundle with model digest, plan digest, all round receipts,
      checkpoint chain and the chosen action's digest (the action itself stays private). "This decision was
      computed with the approved model": Freivalds-verified, receipts for attribution.
- [ ] **7.5 Synthetic environment:** a toy simulator (grid or point-mass world) generating synthetic observations.
      No real-world data.
- [ ] **7.6 Tests**
  - [ ] Same chosen action as plaintext planning.
  - [ ] A tampered predictor (weights / plan) is caught before the decision is released.
  - [ ] Latency per decision vs N and horizon, local and simulated WAN.
- [ ] **7.7 Honest scope:** document that real-time control loops (≤100 ms) are out of reach over WAN round trips;
      the target is offline / slow planning or co-located workers.

**Gate R7:** a private planning step selects the same action as plaintext; tampering is caught; decisions per second
measured.

---

## R4: worker-side MPC tier (target 2–4 months; design starts early)

**Goal:** a tier where the workers evaluate the non-linear steps among themselves, so the client sends inputs once
and receives outputs once. This is required for generation later and helps heavy encoders and JEPA batches now.

- [ ] **4.1 Design note** (`docs/WORKER_MPC.md`)
  - [ ] Choose the scheme: replicated 3-party honest-majority sharing (ABY3/Falcon-style) vs client- or
        dealer-provided Beaver triples (extend `mpc.rs`).
  - [ ] Threat model: honest majority among co-located, independent operators.
  - [ ] Integrity: Freivalds for linear parts plus MAC'd shares or replicated cross-checks for non-linear parts.
  - [ ] Cost model: worker↔worker bytes, rounds, GPU need.
- [ ] **4.2 Non-linear MPC primitives**
  - [ ] Comparisons, ReLU/GELU/SiLU approximations, exp and reciprocal for softmax, rsqrt for norms.
  - [ ] Fixed-point truncation.
  - [ ] Accuracy per primitive vs plaintext.
- [ ] **4.3 Worker↔worker links:** authenticated and encrypted (Noise, as today). Real sockets between processes,
      plus a simulated inter-worker latency knob separate from client latency.
- [ ] **4.4 Execution of the plan DAG fully on workers**, with the client only at the input and output nodes.
      Client bytes ≈ input + output size.
- [ ] **4.5 Verification and operations:** extend receipts, checkpoints and the exposure ledger to inter-worker
      rounds. Replacement mid-MPC means re-sharing state; design it so it never gives one identity two shares.
- [ ] **4.6 Benchmarks:**
  - [ ] one ViT block and one LLM layer fully on workers;
  - [ ] client bytes vs the client-aided tier;
  - [ ] worker↔worker bytes and latency;
  - [ ] CPU now, GPU flagged as unmeasured.

**Gate R4:** one transformer block executes end-to-end on workers with MPC non-linear steps, matches plaintext within
tolerance, and has client bytes ≈ input + output. Measured worker↔worker cost published.

---

## Generation readiness (do not build generation; do not block it)

Each item must hold when its phase lands.

- [ ] Plan DAG supports **repeated subgraphs** (denoising steps) and **skip connections** (UNet). (1.3)
- [ ] IR covers conv, GroupNorm, timestep embedding, cross-attention. (1.1, 1.2)
- [ ] Registry supports multi-component pipelines (text encoder, denoiser, VAE decoder). (1.4)
- [ ] Client-side sampler step is a catalogue entry (`nonlinear.rs`), so a diffusion loop is "plan + sampler", not
      new protocol code. (1.2)
- [ ] Per-node precision budgets exist (diffusion tolerates less). (3.2)
- [ ] Worker-side MPC executes whole blocks, so a generation step never has to round-trip through the client. (4.4)
- [ ] Worker capability classes (CPU/GPU, VRAM) are in HELLO and used by placement. (4.3 / ops)
- [ ] Benchmarks report per pass and per step, so a 20–50-step loop can be costed from them.

---

## Open questions (resolve as we go; record answers in the Log)

Product:
- A. Web framework (Next.js vs SvelteKit), auth providers, Postgres hosting, time-series store for telemetry.
- B. Confirm "typesafe ai" = Vercel AI SDK compatibility.
- C. Credit units and exchange: FLOP-based work units? When do credits become money (payments, KYC, tax)?
  P2.0 requires demand-backed accounting and anti-fraud first.
- H. Coordinator relay egress cost per 1M tokens (P1.6b): relay vs direct links.
- I. Market design (P11): bids vs posted prices, how willingness to wait maps to price, and the margin.
- D. Minimum share of vetted / long-standing identities per request (the anonymous-contributor policy), per tier.
- E. Relay through the coordinator (simple, an extra hop) vs WebRTC direct links (faster, harder NAT handling).
- F. Auto-contribution on the website playground: consent wording and regional legal requirements.
- G. Telemetry retention and what is shown publicly.

Research:

1. Which exact open VLM and JEPA checkpoints (licences, sizes that fit this 30 GB box)?
2. Smaller field: is a ~2⁴⁰ prime enough for ViT/predictor exactness at useful precision?
3. Worker-side MPC: honest-majority 3PC (fast, needs ≥3 independent operators) vs a dishonest-majority approach
   (slower)? Product decision tied to operator vetting.
4. GPU access for phase 4 benchmarks (none on this box; CPU-only numbers must be labelled as such).
5. Does the Freivalds-based integrity story need a public-verifiability option (zk) for decision receipts in
   phase 7, or is client verification enough for the target buyers?

---

## Log

- 2026-11-18: Plan created. Starting point:
  - Experiment 6 complete: registry, CDN shards, verified workers, receipts, exposure ledger, checkpoints.
  - Bandwidth −43%.
  - All suites passing except that `verified.rs` has not been re-run in full since the lease fix (only the
    lease/death test was).
  - First action next session: re-run `cargo test --release --test verified -- --test-threads 1` when the machine
    is idle.

- 2026-11-18: Added the product track (P0–P10) and the "Final status" section.
  - Monorepo with clean core crates; central WebSocket coordinator.
  - Accounts, device linking and the earnings ledger.
  - Contributor runtime with schedules / limits / smart mode.
  - Website (dashboard, public `/contribute`, playground with in-browser private client and auto-contribution).
  - JS SDK + AI SDK provider; GPUI desktop app with a local OpenAI/AI-SDK endpoint; separate cloud API.
  - Native mobile apps, the CLI worker, node telemetry and real-time monitoring.
  - Nothing built yet. First step is P0.1 (workspace skeleton).
- 2026-11-18: Review feedback incorporated:
  - Reordered towards a usable vertical slice: P0-min → P1 → P9 → P6-min (OpenCode) → P10-basic → P2-min →
    P4/P7 → P11.
  - Added P2.0 (verified compute ≠ economic value: demand-backed accounting, anti-fraud, collusion).
  - Added P1.6b (measure coordinator relay egress before scaling; consider direct links).
  - Desktop/server OS first; browser contribution is an experiment (WebGPU is a separate path); mobile later.
  - Added P11 marketplace pricing and scheduling.
  - **Next action: P0-min.**
- 2026-11-18: Added the autonomous execution protocol to AGENTS.md:
  - session start / resume from this Log;
  - work selection;
  - implemented vs verified;
  - failures and blockers;
  - evidence and independent review;
  - what may be simplified (architecture) vs never weakened (privacy, verification, gates);
  - hand-off entries.

  **Hand-off:**
  - Next action: P0-min.
  - First, when the machine is idle, re-run the full `verified` suite: it has not been run in full since the lease
    fix (`cd ckks && cargo test --release --test verified -- --test-threads 1`).

- 2026-11-18: Started P0-min. Added `docs/P0_MIN_EXTRACTION.md` with crate-boundary order and invariants.
  - Baseline: root `cargo build --release` passed; root `cargo test --release --lib` passed (0 unit tests).
    `cargo test --release bandwidth` selected 0 tests in the root package and was not treated as CKKS evidence.
    `cd ckks && cargo test --release --test verified -- --test-threads 1` passed: 9 passed, 0 failed, 736.00 s.
  - Commit `5bd8145` records the extraction design and baseline; pushed to `origin/main`.
  - Moved the existing package to `crates/latent0-research`, made the root a Cargo workspace, redirected CKKS's
    path dependency, relocated its integration tests, and updated `setup.sh` to build the workspace package.
  - Post-move checks passed: release build; lib tests; metadata; research integration tests (10/10); CKKS release
    build; bandwidth (5/5); ckks_verify (1/1); secret_sharing (11/11); sharding (4/4). The verified suite passed
    immediately before the mechanical relocation (9/9, 736 s). `bash -n setup.sh encrypt.sh decrypt.sh demo.sh`
    passed. `cargo fmt --all -- --check` reports formatting differences in the moved research source; no source
    content was changed as part of the move, and formatting was not a gate for this increment.
  - This is a partial P0.1 workspace skeleton only: CKKS modules remain in the separate `ckks/` workspace, and
    no product core crates or transport API have been extracted. P0 remains `in progress`.
  - Next action: identify a cohesive, low-coupling module from `ckks/src`, extract it into its named workspace
    crate with compatibility re-exports, then run the affected suite and the root build.

- 2026-11-18: Extracted the secret-sharing field primitives into `crates/latent0-field`.
  - Moved Mersenne-prime arithmetic, additive and Shamir sharing, packed integers, and compact replies; retained
    compatibility re-exports in `ckks/src/ss.rs`.
  - Added unit tests for field arithmetic/packing and seeded-share reconstruction.
  - Checks passed: `cargo test --release -p latent0-field` (2/2); `cargo build --release -p latent0`;
    `cargo test --release -p latent0 --tests -- --test-threads 1` (10/10); from `ckks/`, `cargo build --release`
    and `cargo test --release --test bandwidth --test secret_sharing -- --test-threads 1` (16/16).
    `cargo fmt --package latent0-field -- --check` and `git diff --check` passed.
  - No verification claim is made for P0: the remaining core crate splits, transport API, WASM gate and independent
    review are still outstanding.
- 2026-11-18: Began extracting the matrix kernel into `crates/latent0-kernel`.
  - Moved `QMatrix`, its weight quantization, and exact share multiplication; `ckks::ss` re-exports the type and
    configuration functions for compatibility. Added a field-reference test for quantized matrix application.
  - Passed: kernel unit test (1/1), stable root release build, CKKS release build from `ckks/`, bandwidth (5/5),
    secret_sharing (11/11), sharding (4/4), and the post-extraction verified suite (9/9, 738.23 s).
  - Commit `36e46f7` contains the kernel extraction and was pushed to `origin/main`.
  - Next action: move `ckks/src/cache.rs` into `crates/latent0-worker` and preserve its integrity/LRU behavior.

- 2026-11-18: Extracted canonical hashing/JSON helpers to `crates/latent0-registry` and moved the receipt,
  identity, exposure-ledger, and checkpoint-ledger implementation to `crates/latent0-verify`.
  - Existing CKKS module paths are preserved with registry helper re-exports and the `latent0_ckks::verify` alias.
  - Tests passed: registry unit tests (2/2), stable root release build, nightly CKKS release build, and targeted
    verified cases `manifests_are_canonical_signed_and_tamper_evident`, `share_exposure_policy`, and
    `worker_death_and_late_results` (each passed).
  - The full verified suite passed 9/9 immediately before these moves; the three affected security paths were
    rerun afterward. P0 remains in progress, with the full manifest registry and worker/client crates still in CKKS.
  - Next action: extract cache and worker job execution into `crates/latent0-worker`, preserving the original module path.

- 2026-11-18: Moved the verified worker's content-addressed cache to `crates/latent0-worker/src/cache.rs`.
  - CKKS keeps the compatibility path `latent0_ckks::cache`; cache digest checks use `latent0-registry`.
  - Passed: stable `cargo test --release -p latent0-worker` and root build; nightly CKKS release build;
    `cdn_and_cache_integrity` (1/1, 117.72 s) and `memory_budget_lru_is_exact` (1/1, 77.63 s).
  - `cargo fmt` for the new worker crate and `git diff --check` passed. The complete verified suite had passed
    immediately before this cache move; both cache-specific gate tests passed after it.
  - Next action: move verified worker job execution into `latent0-worker`, preserving receipt verification,
    per-party Freivalds, exposure accounting and replacement semantics.

- 2026-11-18: Moved the manifest/shard registry implementation into `latent0-registry` and the verified job
  executor into `latent0-worker`.
  - `ckks/src/registry.rs` is now a thin model-fetch/quantization adapter; `ckks::registry` and `ckks::worker`
    remain compatibility paths. The registry core receives quantized matrices through a callback.
  - This ordering keeps model loading out of the stable core and unblocks extracting the worker without making it
    depend on the experiment package.
  - Passed after the move: stable `cargo test --release --workspace -- --test-threads 1` (15 tests);
    nightly CKKS release build; full verified suite `cargo test --release --test verified -- --test-threads 1`
    (9 passed, 0 failed, 714.21 s). The full gate covers corruption rejection, malicious workers, LRU, exposure,
    worker death and recovery.
  - P0 remains `in progress`; no end-to-end WebSocket transport or WASM worker round exists yet.
  - Next action: implement the typed `Transport` trait and an in-process pair in `latent0-proto`; then add its
    WebSocket adapter without weakening end-to-end worker/client encryption.

- 2026-11-18: Added `latent0-proto` and its transport boundary.
  - Added versioned HELLO/JOB/READY/ROUND/RECEIPT/HEARTBEAT/PAUSE/RESUME/CREDIT/STATS controls, opaque binary data
    frames, a typed async `Transport`, bounded in-process pairs, and a WebSocket adapter mapping controls to text
    JSON and data to binary frames. Transport does not inspect payloads; end-to-end encryption stays at callers.
  - Added `docs/TRANSPORT_DESIGN.md` before implementation.
  - Passed: `cargo test --release -p latent0-proto` (2/2), `cargo build --release --workspace`, formatting check,
    and `git diff --check`. The WebSocket adapter compiles; an end-to-end WebSocket test remains for the P1 gate.
  - P0 remains in progress: client extraction, process/env decoupling, workspace split of remaining CKKS modules,
    WASM, CI and full existing-suite gate remain.
  - Next action: extract a minimal client API around the existing secret-sharing session, first mapping its current
    entry points and process/env dependencies; do not change protocol behavior until the client boundary is tested.

- 2026-11-18: Added the stable `latent0-client` crate and typed session startup config.
  - `SsBackend::start_configured` now accepts `SessionConfig`; existing positional callers remain on a compatibility
    wrapper. Validation covers party count, Shamir threshold and malicious-party indices. The established value
    `worker_threads = 0` retains its automatic behavior.
  - Initial secret-sharing tests exposed that zero-thread configuration was a supported legacy setting. Removed the
    invalid restriction; no test or assertion was weakened.
  - Passed: `cargo test --release -p latent0-client` (1/1), stable workspace release build, nightly CKKS release
    build, secret-sharing suite (11/11, 247.54 s), and verified suite (9/9, 717.12 s). `cargo fmt` passed for the
    new client crate. The old CKKS file has pre-existing formatting drift, so it was not reformatted wholesale.
  - P0 remains in progress: `SsBackend` still owns child-process startup and reads environment variables; the new
    `latent0-proto::Transport` is not wired into it. Remaining module splits, WASM, CI and full workspace gate are
    outstanding.
  - Next action: extract `SpawnCfg`/party lifecycle behind a client-side worker transport adapter, preserving
    `env_clear`, pinned Noise keys, per-party isolation and replacement semantics; then route `SsBackend` through
    that adapter before moving session logic into `latent0-client`.

- 2026-11-18: Added a WebSocket transport round-trip test and reran the existing suite gate after client config.
  - The WebSocket test uses actual client/server WebSocket framing over an in-memory duplex stream and confirms
    text control decoding, ordered binary data, and byte preservation.
  - Passed: protocol tests (3/3), stable workspace tests (19/19), CKKS `bandwidth` (5/5), `ckks_verify` (1/1),
    `sharding` (4/4), `secret_sharing` (11/11), and `verified` (9/9, 717.12 s). CKKS release build and stable
    workspace release build passed. Formatting and `git diff --check` passed.
  - P0.7's existing-suite subgate is checked. The WASM verified-round gate remains outstanding; P0 is not complete.
  - Next action: move worker process lifecycle behind the client transport boundary. Preserve environment clearing,
    pinned Noise identities, worker isolation, and replacement/late-result handling during the refactor.

- 2026-11-18: Established WASM compilation for every extracted stable core crate.
  - Installed the `wasm32-unknown-unknown` target and checked field, kernel, registry, verify, proto, client and worker.
    Two missing entropy backends were found and fixed: `getrandom 0.4/wasm_js` for the field RNG and
    `getrandom 0.3/wasm_js` for tungstenite's masking RNG.
  - Made registry and verifier private-key creation compile portably while retaining 0600 on Unix. On non-Unix
    targets, private key file creation returns an error because restrictive permissions cannot be enforced.
  - P0.2 is checked: nightly/AVX2 CKKS remains isolated in the nested `latent0-ckks` workspace; all extracted core
    crates build on stable and compile to WASM. P0.5 compile subgate is checked; SIMD128 and browser benchmarking
    remain.
  - After the portability changes, `cargo test --release --workspace -- --test-threads 1` passed (19 tests), and
    `manifests_are_canonical_signed_and_tamper_evident` passed with Unix 0600 key creation preserved.
  - Next action remains moving worker process lifecycle behind the client transport boundary; retain the WASM-safe
    core boundary and keep process APIs in a native adapter.

- 2026-11-18: Added opt-in WASM SIMD128 to the exact kernel's 32-bit weight dot products.
  - `latent0-kernel/wasm-simd128` uses two-lane `f64x2` multiplication/accumulation when compiled with
    `-C target-feature=+simd128`; default builds keep the scalar fallback. SIMD loads use explicitly aligned
    temporary pairs, and the partial-sum integer bounds are unchanged.
  - Passed: kernel integer-reference test (1/1); WASM SIMD compile with
    `RUSTFLAGS='-C target-feature=+simd128' cargo check --target wasm32-unknown-unknown -p latent0-kernel --features wasm-simd128`;
    scalar WASM check of all seven extracted stable crates. No browser benchmark or actual WASM execution claim yet.
  - P0.5 compile subgate is complete. Browser/native benchmark and P0.7's WASM verified round remain outstanding.
  - Next action: continue P0.3 by moving worker process lifecycle behind an adapter that can be driven by the typed
    transport, without moving OS process APIs into the WASM-capable client core.

- 2026-11-18: Moved session startup behavior from environment reads into `SessionConfig`.
  - Typed options now cover model id, shard count/plan, fused mode, i32 weights, verified workers, masked relay,
    link encryption, and full-vector shares, alongside party/threshold/check settings. The old positional startup
    wrapper translates existing environment settings. LOAD flags and link handshakes use the stored config.
  - `shard::plan_ranges_with` accepts validated explicit ranges; the environment-based function remains a
    compatibility adapter. Added a gap-rejection test for explicit plans.
  - Passed: nightly CKKS release check; secret-sharing (11/11, 243.80 s); verified (9/9, 721.49 s); sharding
    (4/4, 218.28 s). These suites cover old env settings, verified aliases/LOADs, replacement, and reassignment.
  - Runtime lease/hedging, replacement, load concurrency, compact/legacy wire, and activation precision are now
    stored in `SessionConfig`; only the compatibility environment adapter reads these knobs. Worker process launch,
    verified registry paths, test hooks, and the live session transport still use the experimental CKKS adapter.
    The session is not yet transported through `latent0-proto`; P0.3 remains in progress.
  - Passed after this change: secret-sharing (11/11, 241.83 s), verified (9/9, 714.84 s), sharding (4/4,
    491.96 s), bandwidth (5/5), CKKS verification (1/1), stable workspace tests (22 tests), CKKS release build,
    formatting, and `git diff --check`.
  - Next action: extract a native `WorkerLink` adapter for the current stdio process and Noise framing, then route
    party creation through it; preserve env clearing, pinned identities, replacement and late-result handling.

- 2026-11-18: Added message-level Noise NK over `latent0-proto::Transport`.
  - Client handshakes pin the worker static key; worker identity private bytes are zeroized on drop. Both controls
    (serialized as the versioned JSON envelope) and opaque data are encrypted into outer binary frames, so a WebSocket
    relay sees ciphertext only. Large messages use ordered, bounded 64 MiB fragmentation and per-record Noise nonces.
  - Added a design note before implementation. Tests use an in-process pair and actual WebSocket framing; they cover
    a 180 KB multi-record payload, control delivery, wrong-key rejection and ciphertext tampering.
  - Passed: protocol tests (6/6), stable workspace tests (22 tests), WASM compilation of all extracted stable
    crates, nightly CKKS release build, protocol formatting and `git diff --check`.
  - This is a usable transport adapter but is not yet wired into `SsBackend`; the old stream Noise path remains the
    live process adapter. P0.3 and P1.3 are still open.
  - Next action: adapt the native party reader/writer threads to use a `WorkerLink` backed by
    `NoiseTransport<Transport>`, then rerun the full secret-sharing and verified suites before replacing the old
    stream framing.

- 2026-11-18: Moved runtime protocol controls into typed session configuration.
  - `SessionConfig` now owns lease timeout, hedge deadline, lease strikes, replacement cap, concurrent LOAD limit,
    compact/legacy reply mode, and activation precision. Existing CLI environment variables are translated in
    `SsBackend::start_full`; `start_configured` now uses the supplied values rather than rereading them during rounds.
  - This keeps process launch, verified registry paths and diagnostic/test hooks in the CKKS adapter; it does not
    yet remove process coupling or route live traffic through the extracted transport crate.
  - Passed: secret-sharing (11/11, 241.83 s), verified (9/9, 714.84 s), sharding (4/4, 491.96 s), bandwidth
    (5/5), CKKS verification (1/1), stable workspace release tests (22 tests), CKKS release build, formatting,
    and `git diff --check`.
  - P0 remains in progress. The transport wrapper exists and its actual WebSocket framing tests pass, but it is
    not yet connected to inference. No WASM verified round, browser benchmark or CI gate has been demonstrated.
  - Next action: adapt the native `WorkerLink` boundary to a pump over `latent0-proto::Transport`, preserving
    Noise identity pinning, private worker streams, replacement and late-result semantics. First define and test
    an opaque data-frame mapping for the existing party protocol before replacing child stdio.

- 2026-11-18: Put native worker process ownership behind `WorkerLink`.
  - `Party` now holds a worker link that exposes opaque framed sends, closure, completion status, and an optional
    native process id for RSS metrics. `StdioWorkerLink` owns the child, writer queue and process reaping; session
    scheduling and replacement code no longer directly accesses child handles or writer channels. Startup banner,
    key pinning, current Noise stream handshake and all wire bytes remain unchanged.
  - The first version exposed child-specific status/kill types. Review during implementation showed that would not
    admit remote links, so the interface now models closed/close/wait_closed and optional local PID instead.
  - Passed: CKKS release check; secret-sharing (11/11, 241.32 s); verified suite (9/9, 758.41 s) before the
    final transport-neutral method naming; targeted final-version worker-death/late-results case (1/1,
    167.04 s); `git diff --check`. The full verified run includes malicious replacement, eviction, exposure, and
    retry cases; the final method change only normalizes process lifecycle behind the existing adapter.
  - P0.3 remains in progress: the link is still stdio-backed and the worker still uses the legacy Noise byte
    stream. No claim is made that `latent0-proto::Transport` carries live inference traffic yet.
  - Next action: test an opaque-data-frame pump from `WorkerLink` to the async protocol transport, then adapt
    worker-side handshake/framing to `NoiseTransport`; keep pinned identities, private shares and replacement
    semantics intact. Full stable transport and WASM verified-round gates remain outstanding.

- 2026-11-18: Added typed verified-storage paths to `SessionConfig`.
  - Configured sessions can now select registry, shard CDN, worker identity/cache root, and exposure/checkpoint
    ledger directories. `VCtx` and the extracted verifier ledgers use those explicit paths; direct callers with no
    paths use documented local defaults. The positional/CLI compatibility adapter captures the old environment
    variables once at startup. The configured session no longer rereads path environment variables.
  - Added `ExposureLedger::open_in` and `CheckpointLedger::open_in`, preserving existing `open` compatibility
    helpers. Added a unit test proving both ledgers honor the explicit directory.
  - Passed: ledger test (1/1); stable workspace tests (23 total); full verified suite (9/9, 876.88 s); targeted
    final-version worker death/late-result recovery (1/1, 106.54 s); CKKS release check; formatting and
    `git diff --check`.
  - P0.3 remains open for worker process/env launch, diagnostic hooks, and live typed transport integration.
    Verified paths now have typed API support but do not make inference transport-independent.
  - Next action: move worker launch environment construction into a native binary adapter config, then connect
    the session's opaque worker messages to `latent0-proto::Transport` and test a verified real-worker round.

- 2026-11-18: Moved verified worker RAM and cache budgets into `SessionConfig`.
  - Direct configured sessions now specify per-worker memory and content-cache byte limits. The compatibility
    adapter parses `LATENT0_WORKER_MEM_BYTES` and `LATENT0_CACHE_MAX_BYTES` once; `VCtx` sends them to workers
    from typed settings. The remaining worker environment pass-through in this code path is limited to test
    fault-injection/CDN simulation hooks.
  - Passed: client formatting, CKKS release check, and exact `memory_budget_lru_is_exact` verified worker gate
    (1/1, 60.66 s). Existing full verified suite passed 9/9 (876.88 s) on the preceding storage-path change.
  - P0.3 remains in progress because model cache inheritance and child launch still live in the CKKS native
    adapter, and inference is not yet transported over `latent0-proto`.
  - Next action: connect `WorkerLink` to the async protocol transport with a bounded pump for opaque party data;
    retain Noise identity pinning and validate replacement/late-result handling over that link.

- 2026-11-18: Made native worker launch paths explicit and minimized inherited environment.
  - `SessionConfig` now carries the worker executable, home directory, and optional HF cache roots. The CLI
    compatibility adapter snapshots `LATENT0_CKKS_EXE`, `HOME`, `HF_HOME`, and `HF_HUB_CACHE`; `StdioWorkerLink`
    startup receives those values through `SpawnCfg`. Child processes start with a cleared environment and no
    inherited `PATH`. Classic workers receive configured model-cache roots; verified workers still receive only
    an empty offline HF cache and never the host model cache. Generated protocol settings and test-only diagnostic
    hooks remain explicit.
  - Passed: CKKS release check; secret-sharing (11/11, 242.00 s); exact verified worker RAM-budget test (1/1,
    64.01 s); client formatting. The previous complete verified suite passed 9/9 (876.88 s) after storage-path
    configuration.
  - P0.3 still remains open for live `latent0-proto` traffic and worker-side typed launch/handshake. Process
    creation stays in the native CKKS adapter.
  - Next action: connect `WorkerLink` to `latent0-proto::Transport` with a bounded opaque-data pump and validate
    worker replacement, Noise identity pinning and late-result rejection over it.

- 2026-11-18: Moved native worker executable and model-cache inheritance into typed launch configuration.
  - `SessionConfig` now carries an optional worker executable, home directory, HF_HOME, and HF_HUB_CACHE. The CLI
    adapter captures legacy variables once; `SpawnCfg` passes only configured cache paths, generated worker settings,
    and the known test diagnostic hooks. `PATH` and unrelated parent environment variables are no longer inherited.
    Verified workers still override HF_HOME to an empty offline directory and receive no HF_HUB_CACHE.
  - Passed: CKKS release check; secret-sharing (11/11, 242.00 s); exact verified LRU/RAM-budget test (1/1,
    64.01 s); client formatting. The preceding full verified run passed 9/9 (876.88 s).
  - P0.3 remains in progress. Worker process creation is now more explicitly configured but still belongs to the
    CKKS adapter, and inference traffic still uses the legacy stream Noise transport.
  - Next action: implement a bounded typed-transport pump for opaque worker bytes, then adapt the worker-side
    startup/Noise handshake and exercise a verified replacement round over that path.

- 2026-11-18: Added a bounded byte-stream adapter for the typed transport.
  - New `latent0-proto::byte_stream::ByteStream<T>` maps legacy stream writes into ordered opaque `Data` records
    capped at 1 MiB and reconstructs arbitrary partial reads. It rejects control frames in the stream and oversized
    data frames. It composes under `NoiseTransport<T>` so authentication happens before legacy protocol parsing.
  - Tests cover multi-megabyte fragmentation/reassembly, invalid control frames, and a 2 MiB stream round-trip over
    actual WebSocket framing plus pinned Noise. The byte-stream adapter is not yet connected to `StdioWorkerLink`;
    live inference still uses direct child stdio and legacy stream Noise.
  - Passed: protocol tests (9/9), stable workspace tests (26 tests), WASM `latent0-proto` check, formatting, and
    `git diff --check`.
  - P0.3 remains open. This adds the byte mapping needed for migration but does not claim a real remote worker or
    transport-backed inference round.
  - Next action: add a bounded blocking pump between `StdioWorkerLink` child pipes and `ByteStream<Transport>`,
    retaining backpressure, EOF/close semantics, and the current Noise handshake; prove it first with worker tests.

- 2026-11-18: Made the typed transport genuinely full duplex.
  - The original `Transport` methods required exclusive `&mut` access, which prevented a pending receive from
    coexisting with a send on the same connection. `Transport::send/recv` now use shared references. WebSocket
    transports split and synchronize their sink/stream halves; in-process receive queues are synchronized; and
    `NoiseTransport` keeps independent locked nonce/frame state per direction.
  - Added a real WebSocket + pinned Noise test that sends and receives simultaneously in both directions.
  - Passed: protocol tests (10/10), stable workspace tests (27 tests), WASM protocol check, CKKS release check,
    and `git diff --check`. Existing byte-stream tests continue passing over Noise and WebSocket.
  - This is foundational only: no `WorkerLink` bridge is active yet. P0.3 remains open.
  - Next action: implement a bounded blocking byte-stream pump usable by native stdio reader/writer threads, then
    route one existing `ss-party` worker through an in-process `Transport` pair without changing protocol bytes.

- 2026-11-18: Routed local `ss-party` child pipes through typed byte-stream transport.
  - Added native `BlockingByteStream<T>` with independent blocking `Read`/`Write` halves, bounded 1 MiB data frames,
    serialized ordering per direction, and an explicit empty-data half-close. A shared two-thread Tokio runtime
    drives blocking protocol threads; the runtime/net dependencies are native-target-only so WASM builds stay
    supported.
  - `spawn_party` now connects its existing child stdin/stdout to a bounded in-process `Transport` pair. The
    startup banner, worker key announcement, legacy stream Noise handshake, and all application protocol bytes
    pass through that pair unchanged. Inner Noise still encrypts shares. This validates local transport decoupling;
    it is not a remote worker, WebSocket inference path, or live `NoiseTransport` session.
  - Passed: secret-sharing (11/11, 242.48 s), verified (9/9, 743.50 s), sharding (4/4, 219.80 s), bandwidth
    (5/5), CKKS verification (1/1), stable workspace suites (28 tests), WASM checks for all extracted stable
    crates, protocol tests (11/11), CKKS release check, formatting, and `git diff --check`.
  - P0.3 remains open. Worker bytes cross `latent0-proto::Transport` only through its in-process implementation;
    the endpoint is still selected internally and child process creation remains native.
  - Next action: introduce an explicit worker transport endpoint/factory at the session boundary, then test a
    remote WebSocket worker using `NoiseTransport` while preserving replacement, share-exposure, and EOF rules.

- 2026-11-18: Added selectable WebSocket framing to the local worker bridge.
  - `SessionConfig` now selects `InProcess` or `WebSocket`; `LATENT0_SS_TRANSPORT=websocket` is translated at the
    legacy CLI adapter. The WebSocket option uses actual WebSocket frames over an in-memory duplex stream, with
    bounded byte-stream framing at the child-pipe boundary. This exercises the transport implementation in the
    full local session while retaining the existing inner stream Noise handshake and worker process lifecycle.
  - Added an object-safe boxed transport adapter so the session can select a transport implementation at runtime.
  - Passed: WebSocket-mode secret-sharing (11/11, 242.56 s), verified suite (9/9, 823.67 s), WebSocket sharding
    eavesdropper test (1/1), protocol tests (11/11), WASM checks for `latent0-proto` and `latent0-client`, CKKS
    release check, formatting, and `git diff --check`.
  - This remains a local in-memory WebSocket bridge; it does not prove remote workers, worker-addressed sessions,
    or live inference using `NoiseTransport`. P0.3 remains in progress.
  - Next action: replace the in-memory WebSocket pair with a worker-addressed WebSocket endpoint and make the
    live session use the pinned `NoiseTransport`, preserving replacement, share-exposure, and EOF semantics.

- 2026-11-18: Added native WebSocket endpoint constructors to `latent0-proto`.
  - `connect_websocket` opens a native `ws://` client connection; `accept_websocket` upgrades one accepted TCP
    connection. Both return the existing typed transport, intended to be wrapped by pinned `NoiseTransport`.
    The listener is supplied by its host, keeping service lifecycle and authorization outside the research crate.
  - A loopback TCP test performs an actual WebSocket upgrade, pinned Noise NK handshake, and protected frame
    exchange. Native-only Tokio networking and WebSocket connect features preserve the WASM build.
  - Passed: endpoint test (1/1), protocol suite (12/12), WASM `latent0-proto` + `latent0-client` check, CKKS
    release check, formatting, and `git diff --check`.
  - This validates the network-capable transport primitive only; it does not connect `SsBackend` to a remote
    worker or provide TLS, coordinator authorization, reconnect, or production deployment.
  - Next action: add worker endpoint URL and pinned identity to `SessionConfig`; then implement remote
    `WorkerLink` startup and protocol over `NoiseTransport`, retaining existing replacement and verification.

- 2026-11-19: Added typed remote worker endpoints and the client-side WebSocket `WorkerLink` path.
  - `SessionConfig.worker_endpoints` assigns an endpoint URL and out-of-band pinned Noise static key to each
    party/shard slot. Validation checks endpoint count, `ws://` URL shape, key presence, WebSocket selection,
    end-to-end encryption, and rejects local Unix-socket masked relay for remote workers.
  - `spawn_party` can now either launch its local child as before or connect to the configured remote WebSocket.
    Remote startup verifies the announced Noise key against the configured pin before opening the existing stream
    Noise NK channel. Remote process ids are absent; closure and replacement are tracked from the link reader.
  - Added a real TCP WebSocket mock-worker test that completes the Noise handshake and exchanges encrypted
    protocol bytes, plus a wrong-key rejection test. This exercises link startup only; the repository still has
    no worker-side WebSocket service, so full remote model inference/replacement is not yet demonstrated.
  - Passed: remote link tests (2/2), release build, all stable workspace tests, client config tests (2/2),
    WASM `latent0-proto` + `latent0-client`, CKKS release check, secret-sharing (11/11, 242.61 s), bandwidth
    (5/5), sharding (4/4, 734.11 s), verified (9/9, 808.97 s), CKKS verification (1/1), client/protocol
    formatting, and `git diff --check`.
  - P0.3 remains in progress. The live remote path still carries the established stream Noise protocol inside
    WebSocket byte frames; it does not yet use typed `NoiseTransport` for session payloads. Remote service
    hosting, durable identity provisioning, TLS termination, and a complete network gate remain outstanding.
  - Next action: implement a worker-side WebSocket bridge that runs the existing party protocol and owns its
    stable identity, then exercise a full verified session across separate worker processes.
  - Resume check: `git status --short && cd ckks && ~/.cargo/bin/cargo test --release remote_websocket -- --nocapture`.

- 2026-11-19: Added a standalone worker-side WebSocket host and demonstrated verified remote inference.
  - New `services/worker` provides `latent0-worker keygen` for persistent owner-only Noise identities and `serve` for a
    bounded number of isolated `ss-party` child processes. It upgrades WebSockets, bridges bounded byte streams,
    clears the child environment, and configures verified workers offline with their own empty HF home, coordinator
    key, and RAM/cache budgets. It defaults to loopback and one connection; TLS termination and service admission
    controls remain deployment responsibilities.
  - The party process loads its configured persistent Noise key and zeroizes private identity material on drop.
    Added a typed-config `Session::start_shares_configured` API and a real full-model integration test using two
    pinned loopback WebSocket worker processes with signed registry shards, Freivalds verification, receipts and
    checkpoints. The first attempt exposed an incorrect test registry/CDN layout; using the registry's standard
    authoritative CDN layout fixed it without changing verification checks.
  - Evidence: `cd ckks && ~/.cargo/bin/cargo test --release --test remote_workers -- --test-threads 1 --nocapture`
    passed (1/1, 30.01 s). Both workers independently downloaded and hash-checked 67 shards (462 MB each); the
    session achieved the asserted top-1 match and <1e-2 maximum logit error, verified both load receipts, accepted
    round receipts, rejected none, and checkpointed every round. This is a same-machine loopback demonstration,
    not a cross-host or WAN measurement.
  - Also passed: worker service tests (1/1) and release build; `cargo build --release`; stable workspace lib tests
    (20 tests); bandwidth (5/5); remote identity-pin tests (2/2); WASM checks for `latent0-proto` and
    `latent0-client`; `git diff --check`.
  - P0 remains **in progress**, not verified: no independent review has been recorded, the end-to-end test uses
    loopback workers, the remote application protocol still uses the established stream Noise channel inside
    WebSocket byte frames, and no remote replacement/failure-recovery scenario is demonstrated. The service is a
    host adapter, not the central coordinator required by P1.
  - Next action: add an end-to-end remote worker rejection/replacement test using the existing malicious-worker and
    replacement hooks; then continue migrating session payloads to the typed `NoiseTransport` protocol.
  - Resume check: `git status --short && cd ckks && ~/.cargo/bin/cargo test --release --test remote_workers -- --test-threads 1 --nocapture`.

- 2026-11-19: Added explicit fresh-endpoint pools for verified remote worker replacement.
  - `SessionConfig.replacement_endpoints` now carries separately pinned remote workers in replacement order. Startup
    validates every endpoint identity and URL; the session consumes a new endpoint when a remote worker is retired.
    Local replacement behavior is unchanged. If a remote slot fails and no fresh endpoint is configured, replacement
    stops with a clear error instead of reconnecting to the same worker identity.
  - Added a real verified full-model test where an isolated remote `ss-party` exits mid-operation. The test confirms
    the client opens a different pinned worker endpoint, the replacement has a distinct verified worker identity,
    the result retains plaintext top-1 agreement, receipts are accepted, and every round is checkpointed.
  - Evidence: `cd ckks && ~/.cargo/bin/cargo test --release --test remote_workers -- --test-threads 1 --nocapture`
    passed (2/2, 94.62 s); reran the strengthened replacement assertion separately and it passed (1/1, 64.73 s).
    `~/.cargo/bin/cargo test --release -p latent0-client` passed (2/2); release checks for `latent0-client` and
    `latent0-ckks` passed; `git diff --check` passed.
  - P0 remains in progress. Replacement is demonstrated on same-host loopback endpoints; no WAN, central coordinator,
    or independent review is available yet. The application protocol remains the legacy stream Noise protocol inside
    WebSocket byte frames, and replacement capacity must be supplied explicitly by the caller.
  - Next action: continue P0.3 by moving the remaining worker launch, failure and replacement orchestration behind
    a reusable client/worker link API; then migrate application frames to typed `NoiseTransport` controls.
  - Resume check: `cd ckks && ~/.cargo/bin/cargo test --release --test remote_workers -- --test-threads 1 --nocapture`.

- 2026-11-19: Activated typed NoiseTransport on the real remote WebSocket inference path (`4ca56fd`).
  - Added native blocking adapters that handshake `NoiseTransport` over real WebSocket endpoints, then expose a
    bounded byte stream over encrypted typed data frames. Remote clients pin the worker key before sending or
    receiving application bytes; the worker service authenticates with its persistent identity before launching
    `ss-party`. The legacy stream Noise handshake remains nested inside as a migration layer, so the existing
    application protocol and verification flow remain unchanged.
  - Wrong-key rejection now occurs during the typed Noise handshake. The persistent key announcement inside the
    legacy protocol is also checked against the configured pin. Updated the design note to distinguish live remote
    NoiseTransport use from the in-memory local WebSocket test mode.
  - Evidence: `cd ckks && ~/.cargo/bin/cargo test --release remote_websocket -- --nocapture` passed (2/2);
    `cd ckks && ~/.cargo/bin/cargo test --release --test remote_workers -- --test-threads 1 --nocapture` passed
    (2/2, 94.60 s), including full verified inference and remote replacement through fresh pinned endpoints.
    Worker service tests passed (1/1), worker service release build passed, CKKS release check passed, WASM checks
    for `latent0-proto` and `latent0-client` passed, and `git diff --check` passed.
  - P0 remains in progress: the nested legacy channel has not yet been removed; control messages are not yet used
    for job scheduling, and there is no central coordinator, TLS listener, or cross-host measurement. No `verified`
    status is claimed pending the plan's independent review requirement.
  - Next action: move startup and session lifecycle to typed controls so the service no longer relies on a nested
    legacy byte protocol; retain inner Noise only until the typed protocol carries all worker messages.
  - Resume check: `cd ckks && ~/.cargo/bin/cargo test --release --test remote_workers -- --test-threads 1 --nocapture`.

- 2026-11-19: Moved remote worker bootstrap from an opaque prelude to typed HELLO controls (`d1e45cb`).
  - The host now consumes the child startup marker and static key locally, confirms the child key matches its
    persistent service identity, then sends an encrypted versioned HELLO control with identity and capabilities.
    The client validates HELLO after its pinned typed Noise handshake and before opening the existing inner worker
    stream. The startup marker and public key are no longer sent as application stream bytes. Invalid child startup
    now terminates and reaps the child before returning an error.
  - Added blocking control send/receive methods for the native byte-stream adapter. The service test uses a child
    that emits the real startup prelude, checks the typed HELLO, and verifies the byte pump. Remote inference and
    replacement tests both exercise this typed bootstrap with real verified worker processes.
  - Evidence: `cd ckks && ~/.cargo/bin/cargo test --release remote_websocket -- --nocapture` passed (2/2);
    `cd ckks && ~/.cargo/bin/cargo test --release --test remote_workers -- --test-threads 1 --nocapture` passed
    (2/2, 94.46 s); worker service tests passed (1/1); root release build, CKKS release check, WASM checks for
    `latent0-proto` and `latent0-client`, and `git diff --check` passed.
  - P0 remains in progress: typed HELLO is the only lifecycle control in use; LOAD/JOB/READY and the compute
    protocol still run through the nested legacy stream. No coordinator or cross-host demonstration exists.
  - Next action: replace the legacy LOAD startup exchange with typed JOB/READY controls while preserving signed
    shard verification, exposure accounting, and replacement semantics.
  - Resume check: `cd ckks && ~/.cargo/bin/cargo test --release --test remote_workers -- --test-threads 1 --nocapture`.


- 2026-11-19: Re-scoped product work to a Rust coordinator API and CLI contributor; added the first API + CLI slice (`7b9c24e`).
  - Per the user's direction, the web site, hosted inference API, desktop/mobile/JS apps, accounts and earnings are
    deferred until a useful CLI vertical slice exists. Rust was selected for the coordinator API to share protocol
    types and tooling with the existing Rust worker/client code. `docs/CLI_API_DESIGN.md` records the boundary.
  - Added `services/coordinator`, a separate Axum service with public health, bearer-authenticated worker registration,
    inventory, status, heartbeat and deregistration. It records worker identity, platform, capabilities, configured
    thread/RAM/cache caps, weekly windows and smart-mode preference. Heartbeats exceeding registered caps are rejected;
    a worker ID cannot be rebound to a different pinned key. The service binds loopback by default and requires an
    explicit flag for non-loopback HTTP binds. Its WebSocket session route explicitly returns 501; relay is not done.
  - Added the `latent0 worker init/config/register/status` CLI surface in `apps/cli`, integrated into the existing
    `latent0` binary. Init writes a persistent 0600 Noise identity and TOML config. Config commands set threads, RAM,
    cache, weekly windows, pause and smart-mode preferences. Register/status call the coordinator API using
    `LATENT0_COORDINATOR_TOKEN`. The former hidden research payload worker was renamed internally to
    `worker-payload`; legacy CKKS `worker --id` forwarding remains intact.
  - The CLI now has `worker run`: it applies weekly schedule, manual pause, Linux load-average smart-mode gating,
    worker thread/RAM/cache limits, direct verified WebSocket hosting, and periodic coordinator heartbeats. Startup
    registers the worker and Ctrl-C stops the host and reports paused. The worker host binary is explicitly named
    `latent0-worker`; without that Cargo bin name, `setup.sh` and the CLI could not find the service executable.
    The coordinator still has no outbound worker sessions, relay, discovery, or verified job assignment. Direct hosts
    are therefore useful only to clients that already know and can reach the endpoint.
  - Evidence: root release build, coordinator release build, worker service release build, `latent0-cli` tests (2/2),
    coordinator tests (2/2), worker service tests (1/1), targeted rustfmt checks, `bash -n setup.sh`, and
    `git diff --check` passed. A local coordinator + real CLI run registered a worker configured for 3 threads,
    3072 MiB RAM, 4096 MiB cache and an inactive Wednesday schedule; the worker emitted repeated heartbeats and
    `worker status` showed live state `paused` after shutdown. This confirms control-plane and schedule behavior, not
    a real inference job through the coordinator.
  - Evidence: `cargo test --manifest-path services/coordinator/Cargo.toml` passed (2/2);
    `cargo test --release --manifest-path apps/cli/Cargo.toml` passed (2/2);
    `cargo build --release --package latent0` passed; coordinator release build passed. A local coordinator was started
    with a test bearer token and the actual CLI completed `worker init`, config (3 threads, 3072 MiB RAM, 4096 MiB
    cache, Mon-Fri 18:00-23:00, smart mode), `worker register` and `worker status` successfully over HTTP.
  - `setup.sh` now builds `latent0-coordinator`; README documents the early control-plane commands and current limit.
  - P9 remains in progress. Next action: implement P1 outbound sessions and an end-to-end verified job dispatched to
    a CLI-managed worker; preserve direct hosting as a diagnostic path. Do not call a merely registered/available
    worker contributing until the coordinator confirms verified work.
  - Resume check: `~/.cargo/bin/cargo test --release --package latent0-cli && ~/.cargo/bin/cargo test --manifest-path services/coordinator/Cargo.toml && ~/.cargo/bin/cargo test --manifest-path services/worker/Cargo.toml`.
  - Coordinator status starts as `registered` (not `available`) and changes only after an explicit heartbeat; this avoids
    presenting a key/config record as a connected or contributing worker. The registry is currently in-memory and the
    common bearer token is an MVP control-plane credential, not device authentication; both need hardening before
    external use.
  - Formatting: the changed `latent0-cli` and coordinator packages pass their targeted rustfmt checks. A repo-wide
    `cargo fmt --all --check` reports formatting drift in untouched research files; those files were left unchanged.

- 2026-11-19: Added foreground CLI worker execution and direct-host policy enforcement (`808da61`).
  - `latent0 worker run` now registers on startup, starts the verified worker host only while the configured schedule
    allows contribution and smart-mode load is below its configured threshold, applies thread/RAM/cache settings,
    and sends periodic heartbeats. Ctrl-C requests shutdown and the worker reports paused. Smart load detection is
    currently Linux-only; unsupported systems remain paused in smart mode. The host is a direct WebSocket endpoint,
    not an outbound coordinator session.
  - Added endpoint and coordinator signing-key configuration. Fixed the worker service binary name so the build and
    CLI agree on `latent0-worker`; `setup.sh` now builds/copies it alongside the coordinator.
  - Evidence: `cargo build --release --package latent0`, coordinator and worker release builds passed; CLI tests 2/2,
    coordinator tests 2/2, worker service tests 1/1; targeted rustfmt checks, `bash -n setup.sh`, and `git diff
    --check` passed. A local coordinator and actual CLI registered a worker (3 threads, 3072 MiB RAM, 4096 MiB cache),
    ran it with an inactive Wednesday schedule, emitted heartbeats, and `worker status` showed `paused`. This test
    exercised registration and policy reporting, not an inference job through the coordinator.
  - P1 and P9 remain in progress; no verified status is claimed. Commit `808da61` was pushed to `origin/main`.
  - Next action: design and implement the smallest P1 relay increment that lets a worker establish an outbound
    authenticated WebSocket session to the coordinator, preserving end-to-end Noise and pinned worker identity.
    Connect the CLI's `worker run` to it only after protocol behavior is testable.
  - Resume check: `git status --short && git log -5 --oneline && ~/.cargo/bin/cargo test --release --package latent0-cli && ~/.cargo/bin/cargo test --manifest-path services/coordinator/Cargo.toml && ~/.cargo/bin/cargo test --manifest-path services/worker/Cargo.toml`.

- 2026-11-19: Implemented the first real CLI → coordinator relay → verified inference slice (`a750c76`), then fixed
  an independent-review finding in relay cleanup (`7c17372`); both commits are pushed to `origin/main`.
  - The coordinator accepts authenticated outbound worker and client WebSockets and pairs one client with one worker.
    It relays opaque frames; Noise NK remains end-to-end and the client pins the worker identity. The CLI worker now
    defaults to relay mode, advertises its coordinator session URL, and supports WSS. Explicit worker endpoints can
    be selected by `latent0-ckks generate`; automatic discovery/assignment is not implemented.
  - A real local run used one coordinator and four separate CLI-managed worker processes with Shamir t=2/n=4,
    Freivalds and verified shards. One generated token completed: encrypted and plaintext top-1 both `Helsinki`,
    top-10 overlap 100%, max absolute logit difference 1.04e-2. It used 62 round trips, 25.3 s same-host wall time,
    8.1 s homomorphic compute, 7.9 MB uploaded and 16.1 MB downloaded. The four parties downloaded 1.8478 GB total
    from the same-host/local CDN (not a WAN result); 186 receipts were accepted, none rejected; 62 checkpoints
    covered 50,021 bytes. No worker failures or replacements occurred. This is real-component implementation
    evidence, not the full P1 gate: malicious-worker rejection/recovery and an independent review of the final
    version remain outstanding.
  - Checks before the review fix: `cargo test --release --workspace --lib` (24 passed),
    `cargo test --manifest-path services/coordinator/Cargo.toml` (4 passed, rerun after the final race guard),
    `cargo test --manifest-path services/worker/Cargo.toml` (1 passed),
    `cargo test --release --package latent0-cli` (4 passed),
    `cargo +nightly test --release --bin latent0-ckks relay_cli_tests` (1 passed),
    `cargo +nightly check --release`, release builds for CLI/coordinator/worker/CKKS, targeted rustfmt checks,
    `bash -n setup.sh`, `git diff --check`, and `./latent0-ckks registry verify` (34 signed shards, 462 MB).
    The local API/CLI registration, schedule, start, status and stop flow was exercised against the coordinator.
  - Independent review of `a750c76` found that an old WebSocket task could erase state for a newer session after a
    disconnect/re-register race. Fixed by assigning each relay a monotonically increasing session ID and scoping
    cleanup to that ID (`7c17372`). Added `stale_relay_cleanup_preserves_a_newer_session_for_same_worker`.
    After the fix, `~/.cargo/bin/cargo test --manifest-path services/coordinator/Cargo.toml` passed (5/5),
    targeted `rustfmt` and `git diff --check` passed. P1 remains in progress pending a fresh review of the fix and
    the full malicious-worker/replacement gate.
  - P9 remains in progress: worker execution and coordinator relay work, but service installation, restart-safe
    re-registration, automatic assignment and remaining contribution controls are open. The shared bearer token
    and in-memory coordinator registry are MVP limitations.
  - Exact next step: add a malicious relay worker scenario to the remote verified integration test, prove its
    receipt/Freivalds failure is rejected and a replacement completes the request; then run that test with four
    actual CLI worker processes.
  - Resume command: `~/.cargo/bin/cargo test --manifest-path services/coordinator/Cargo.toml && git status --short`.

- 2026-11-19: Made the coordinator registry restart-safe (`2b516e9`, pushed to `origin/main`).
  - Worker registrations, limits, schedules, capabilities and last heartbeat metadata are saved as an atomic JSON
    snapshot at `.latent0-coordinator/workers.json` by default; `--state-file` / `LATENT0_COORDINATOR_STATE`
    selects another path. Deregistration removes the saved record. Restart restores worker identity/config but resets
    relay connectivity and heartbeat load/state to `registered`, so stale live status is never presented as current.
  - Added `coordinator_registry_survives_restart_and_resets_transient_state`; ignored the default state directory;
    documented the path and restart behavior in README.
  - Evidence: `~/.cargo/bin/cargo test --manifest-path services/coordinator/Cargo.toml` passed (6/6);
    `~/.cargo/bin/cargo build --release --manifest-path services/coordinator/Cargo.toml` passed;
    targeted rustfmt and `git diff --check` passed.
  - P1 and P9 remain in progress. Persistence is a single-process local snapshot, not a multi-instance database or
    backup strategy. Next action remains the relay malicious-worker rejection/replacement gate.
  - Resume command: `~/.cargo/bin/cargo test --manifest-path services/coordinator/Cargo.toml && git status --short`.

- 2026-11-19: Implemented the account/task API and CLI-linked worker/API vertical slice (`5e8e1b6`, pushed to
  `origin/main`).
  - Added the separate `services/api` Rust service with PostgreSQL accounts, hashed user/contributor/API tokens,
    durable worker/task records, task outbox, Redis Streams and Pub/Sub worker event delivery. `docker-compose.yml`
    starts loopback-only Postgres/Redis with persistent volumes. Non-loopback API binds require explicit opt-in and
    TLS termination.
  - CLI signup/login/link-token flows save credentials under a 0600 profile. CLI workers register and heartbeat
    against the account API, reconnect to its authenticated event WebSocket, and accept pause/resume/status/shutdown
    commands. Task offers currently reach workers, but workers do not claim or execute those cloud tasks yet.
  - `latent0 api serve` exposes loopback OpenAI-compatible `/v1/models` and `/v1/chat/completions`, authenticates
    the account's API tokens, and runs actual verified secret-sharing inference against that account's online worker
    set. Prompts now go to the CKKS client over stdin, not a child-process argument. This supports non-streaming,
    text-only greedy generation; streaming/tool/structured output and native AI SDK streaming are not implemented.
    Cloud `/v1/chat/completions` remains a durable task-creation route returning 202, not hosted inference.
  - End-to-end exercised signup/login/token linking; worker registration, WebSocket events and remote pause/resume;
    task creation and worker task offers; Redis outage/recovery through the PostgreSQL outbox; and a real 4-worker
    verified local OpenAI request (HTTP 200, one generated token, 24.07 s). That full request preceded the stdin
    prompt-pipe hardening; the updated CKKS binary now compiles and its CLI help confirms stdin input, but the full
    inference request has not yet been repeated after this last change.
  - Evidence/checks in this turn: CLI release tests 5/5; API tests 2/2; coordinator tests 6/6; workspace library
    tests 25/25; release builds for CLI, API and nightly CKKS; `bash -n setup.sh`; `git diff --check`.
  - P2, P7 and P9 remain in progress. No final-status checkbox is ticked. Current gaps include task claiming and
    execution/results, token revocation/expiry, rate limits, native AI SDK streaming, resource-control UI/commands,
    production deployment and independent review of this new API slice.
  - Exact next step: run a real local OpenAI completion through the stdin-pipe version with four linked workers;
    then add task claim/ack/result APIs and have CLI workers execute only tasks explicitly assigned to them.
  - Resume command: `~/.cargo/bin/cargo test --release --workspace --lib && ~/.cargo/bin/cargo test --manifest-path services/api/Cargo.toml && ~/.cargo/bin/cargo test --manifest-path services/coordinator/Cargo.toml && git status --short`.

- 2026-11-19: Completed cloud chat task execution and ran the public API end to end (`8c96b3f`, pushed to
  `origin/main`; evidence: [`results/api-cloud-e2e.md`](results/api-cloud-e2e.md)).
  - The account API now leases chat tasks durably, reserves up to four primary workers plus four standby replacements,
    starts the existing CKKS client with Shamir threshold-2 shares, Freivalds and verified shards, commits the
    OpenAI completion, and releases worker reservations. Expired task leases are recovered on restart and by the
    background dispatcher. `/v1/chat/completions` waits for the result and returns HTTP 200 with `chat.completion`,
    usage and a Latent0 verification marker; `GET /v1/tasks/{id}` returns the durable result. Generic tasks remain
    async and are published to Redis with task IDs/metadata only. Chat prompts are stored in Postgres as durable task
    payloads and piped to the trusted CKKS client over stdin; the API is therefore a trusted client boundary.
  - The local CLI OpenAI endpoint now also includes token usage and an appropriate stop/length finish reason. Added
    `scripts/e2e-cloud-api.sh`, which checks the model list, makes a real completion request and verifies the stored
    task record.
  - End-to-end evidence: separate API process + Docker PostgreSQL 17/Redis 7 + coordinator + four real CLI-managed
    workers; `/v1/models` HTTP 200; `/v1/chat/completions` HTTP 200 in 24.186659 s; one generated token (`A`), usage
    8 prompt / 1 completion token, `verified: true`; task `7d26ccdf-1d18-4b19-886c-a239f709b6b2` completed after
    one attempt in 23.94 s according to Postgres; all worker reservations were released. Redis event fields were
    `event_id,kind,task_id,type,user_id`, with no prompt. This is same-host evidence; it does not prove WAN latency
    or malicious-worker rejection in this API request.
  - Checks: `cargo test --manifest-path services/api/Cargo.toml` (4/4), `cargo test --release --package latent0-cli`
    (5/5), `cargo test --release --workspace --lib` (25 passed), coordinator tests (6/6), release builds for the API
    and CLI, `bash -n setup.sh scripts/e2e-cloud-api.sh`, and `git diff --check` passed.
  - P7 remains in progress: no native AI SDK data-stream route, tools, structured output, quotas or SDK contract tests
    yet. P2 remains in progress pending token revocation/expiry and recovery. P9 remains in progress pending service
    installation and cross-host recovery evidence. No plan item is marked verified.
  - Exact next step: add a supported OpenAI-compatible provider contract test for the OpenAI SDK and typed AI SDK, then
    implement per-token request/concurrency limits without changing worker verification or task privacy.
  - Resume command: `~/.cargo/bin/cargo test --manifest-path services/api/Cargo.toml && XDG_CONFIG_HOME=/tmp/l0full/xdg LATENT0_API_URL=http://127.0.0.1:18789 scripts/e2e-cloud-api.sh` (requires PostgreSQL, Redis, coordinator and four linked workers).

- 2026-11-19: Added optional encrypted CLI-to-account-API submissions while preserving the plaintext cloud API
  (implementation/evidence `4ef513a` and dispatcher hardening `3c30476`, both pushed to `origin/main`).
  - `latent0 api submit [PROMPT]` (or stdin) now encrypts the request locally with an account client key and
    ChaCha20-Poly1305 before creating an `e2ee.chat.completion` task. The authenticated API stores and relays
    ciphertext only; the CLI claims worker leases, runs verified inference, encrypts the result, and decrypts it
    locally. Request/result AAD binds direction, account and task ID. The existing cloud `/v1/chat/completions`
    is unchanged and remains a normal plaintext OpenAI-compatible endpoint for API-token callers; it sees prompts.
  - Real E2E passed with Postgres 17, Redis 7, coordinator, four real CLI workers and the API container isolated as
    UID 65534 without the client profile mounted. Task `94a5d80e-07f9-4000-a89a-67ee2d1d3216` completed with
    verified inference; a random sentinel was absent from the API task response, Postgres row and Redis events.
    Evidence: [`results/api-private-e2e.md`](results/api-private-e2e.md) and its raw JSON.
  - Measured same-host timing: API create 18 ms, claim 9 ms, result upload 17 ms, verified inference 25.522 s,
    total 25.570 s. Inference used 62 round trips, 8.093 s prefill wall, 102,719,460 bytes down and 51,227,652
    bytes up. Round-trip and data volume dominate; worker locality, warm sessions, protocol traffic reduction and
    measured speculative decoding are the practical optimization directions.
  - The ordinary cloud endpoint was rerun successfully after diagnosis: HTTP 200 in 37.28 s, generated `A`,
    8 prompt / 1 completion token, verified true, task `ec902663-e2eb-4cd6-8fc4-1ebad447d099`. Running two API
    dispatchers against one database let the private-only instance claim and fail the plaintext task (it had no
    CKKS binary); after it stopped, stale worker heartbeats held a request queued until one account API process was
    restarted at the URL in worker profiles. Evidence and raw summary are in `results/api-cloud-e2e.md` and
    `results/api-cloud-e2e-rerun.json`. Do not run multiple task dispatchers against the same DB.
  - Added PostgreSQL advisory-lock election so only one API instance runs the cloud chat dispatcher. Verified the
    second API instance remains available while the first owns the lock. With both API processes live, the plaintext
    E2E passed in 24.45 s (`A`, verified, task `a1bb2fd0-afa1-4c59-83ab-98dbe0c91ee9`), then private E2E passed
    in 26.074 s (verified, task `5b16179b-e6cf-4973-99ee-a65891356da5`; sentinel absent from API/DB/Redis).
    See `results/api-cloud-e2e.md` and `results/api-private-e2e.md`.
  - Checks: CLI tests 6/6; API tests 5/5; release builds for CLI/API passed. Private E2E and sentinel checks passed.
    `scripts/e2e-private-api.sh` now supports running DB/Redis inspections through Docker when host client tools are
    unavailable. No P7 gate or Final-status checkbox is marked verified; SDK contract coverage, streaming, quotas,
    malicious-worker API recovery and independent review remain open.
  - Checks after dispatcher election: API tests 5/5; API release build passed; cloud and private E2Es passed with two
    API processes sharing Postgres and one dispatcher. Earlier CLI tests were 6/6 and CLI/API release builds passed.
    `bash -n` for both E2E scripts and `git diff --check` passed before this final evidence update.
  - Added pinned OpenAI and AI SDK live contract checks (`906adb9`, pushed). After clean `npm ci`, both passed against the actual API and
    four linked workers: OpenAI SDK 7.60.0 received a verified `chat.completion`; AI SDK 7.0.177 with OpenAI provider
    4.0.121 generated text through `provider.chat(model)`. The default AI SDK OpenAI provider path used `/v1/responses` and correctly
    failed with 404 because only Chat Completions is implemented. Evidence: `tests/sdk-contract/RESULTS.md` and
    `results/api-sdk-contract-e2e.json`. This covers the currently supported non-streaming contract, not the full
    P7.4 gate (streaming/receipts remain open).
  - P7 remains in progress; no gate is verified. OpenAI/AI SDK contract tests, SSE streaming, quotas, malicious-worker
    API recovery, and independent review remain open.
  - Exact next step: add SSE streaming from the real generation path (not buffered pseudo-streaming), then enforce
    per-token request/concurrency limits and rerun both SDK clients against the resulting contracts.
  - Resume command: `npm ci --prefix tests/sdk-contract && LATENT0_API_URL=http://127.0.0.1:18789 LATENT0_API_KEY="$(jq -r '.api_tokens[0]' /tmp/l0full/xdg/latent0/account.json)" npm test --prefix tests/sdk-contract` (requires local Postgres, Redis, coordinator and four linked workers).

- 2026-11-19: Implemented verified worker cache reuse and model-aware cloud placement (`834b8af`; evidence in
  [`results/api-cache-affinity-e2e.md`](results/api-cache-affinity-e2e.md)). Same signed model/piece/plan JOBs now
  preserve resident `QMatrix` shards in a long-lived worker process; READY inventory is checked against the signed
  piece and its receipt. Successful plaintext API tasks persist READY cache inventory and the scheduler prefers
  recently warm workers for the requested model. `/v1/workers` includes that inventory. Private tasks remain
  model-blind at the API.
  - Real six-worker API batch: three verified one-token completions in 24.966, 25.724 and 25.350 s. Same four
    workers selected each time; each reported 34/34 verified disk-cache hits, zero misses and zero downloaded bytes.
    This is warm-cache stability evidence only: earlier diagnostic calls had warmed all test caches, so it does not
    prove a cold-to-warm latency gain. READY was 4.79–4.92 s per worker. Separate RAM reuse regression passed twice.
  - Limit: the worker service launches an isolated `ss-party` process per WebSocket connection. RAM-resident weights
    therefore do not persist between separate API tasks. Cross-request resident reuse needs a session lifecycle
    redesign. The current API scheduler uses model cache history, not queue depth/RTT, and sends LOAD on demand via
    the verified JOB; it does not speculatively preload.
  - Initial E2E attempts found that the API was reading readiness from the wrong report path and mapping worker
    protocol IDs to account worker IDs by slot. Both were corrected; the final real batch passed with verified worker
    mapping. Test workers also need a live account heartbeat process while the isolated E2E stack runs.
  - API tests passed 5/5 and the API release build passed. The worker reuse regression passed twice with the real
    registry/shard setup. No Final-status checkbox or plan item is marked verified by this evidence.
  - Exact next step: continue the product API track at SSE streaming, then measure a controlled cold/warm cache pair
    and add queue depth/RTT-aware placement before claiming latency improvement. To repeat this batch, run
    `XDG_CONFIG_HOME=/tmp/l0cache/xdg LATENT0_API_URL=http://127.0.0.1:18790 LATENT0_E2E_RUNS=3 scripts/e2e-cache-affinity.sh`
    with PostgreSQL, Redis, API, coordinator, six linked workers and active worker heartbeats.

- 2026-11-19: Removed stale verified-test fixtures and tightened contributor resource defaults.
  - Disk inspection found 426 old `ckks/target/tmp/l0v-*` test fixture directories consuming about 225 GiB. No project
    processes were using them. Removed those fixtures; root filesystem usage fell from 380 GiB to 157 GiB, with free
    space rising from 36 GiB to 260 GiB. Also removed stale synthetic `/tmp` share, wire, relay, shard and distributed
    test fixtures, freeing about 2.6 GiB of tmpfs. Kept `.latent0-workers` (26 GiB), `.latent0-registry` (3.7 GiB),
    `/tmp/l0full`, `/tmp/l0cache` and other API/CLI profiles intact.
  - Fixed `ckks/tests/verified.rs` to register its per-process fixture directories for cleanup at normal test-process
    exit, preventing successful verified-test runs from accumulating model shards indefinitely.
  - CLI worker defaults now use one Rayon thread, smart scheduling enabled, a 35% normalized load threshold, a 2 GiB
    resident-shard budget and a 2 GiB disk cache. Smart scheduling checks Linux `MemAvailable` and requires the
    configured resident-shard budget plus 1 GiB of extra headroom before starting. Standalone worker defaults now
    cap resident shards at 25% of available RAM (at most 2 GiB) and cap disk cache at 2 GiB; explicit limits remain
    configurable. The resident budget does not claim to cap all process RSS: one shard operation may need additional
    transient memory.
  - Checks: CLI policy regression test passed (1/1); worker default RAM/cache tests passed (2/2); nightly verified
    integration test compiled with `--no-run`; `git diff --check` passed. No model-backed suite or benchmark was run.
  - No PLAN item status changed. P7 remains in progress. The machine has no running project `cargo`, `rustc`, API,
    coordinator or worker processes; active Codex app-server infrastructure was left alone.
  - Exact next step: continue P7 at real SSE generation. Inspect `services/api` task completion and CKKS token output,
    add a token-emission path that yields chunks during generation, then expose OpenAI SSE events without buffering
    the completed answer. Keep build parallelism capped at two jobs and avoid model-backed benchmarks until needed.

- 2026-11-19: Implemented and exercised real SSE streaming for P7.
  - Implementation commit: `b287bd5` (pushed to `origin/main`).
  - CKKS generation now emits JSONL token deltas; the API subscribes to task-scoped Redis Pub/Sub before enqueueing,
    forwards OpenAI SSE chunks, and finishes with verified usage metadata. Cloud generations are serialized through
    one dispatcher permit so queued work does not reserve contributors or spawn unbounded process groups. Added a
    valid majority threshold for two-worker inference and a regression test.
  - Real E2E passed the OpenAI SDK and AI SDK contracts in both buffered and streaming modes using PostgreSQL, Redis,
    the coordinator and two linked workers. Both streamed `A`; OpenAI received `latent0.verified: true`; AI SDK
    returned `finishReason: length`. Workers ran at one thread, 35% load, and 2 GiB RAM/cache limits. The CKKS
    client peaked around 0.6 GiB RSS and available system memory remained above 20 GiB. Full details and exact build
    commands are in [`tests/sdk-contract/RESULTS.md`](tests/sdk-contract/RESULTS.md).
  - API tests passed 7/7, API release build passed, workspace release build passed with two jobs, CKKS nightly
    release build passed, Node syntax check passed and `git diff --check` passed. The stale ignored
    `target/release/latent0-ckks` worker binary was refreshed from the CKKS release build after it failed to decode
    the current readiness schema. Test tasks, outbox/Redis events, temporary logs and every spawned process were
    cleaned. No P7 status or Final-status box is marked verified; tools, structured output, quotas and independent
    review remain open.
  - Exact next step: implement per-token request/concurrency limits and quotas, then add the tool/structured-output
    contract gate. Keep cloud generation concurrency at one until measured worker capacity justifies raising it.

- 2026-11-19: Measured a larger real cloud generation; evidence in
  [`results/api-speed-16-token.md`](results/api-speed-16-token.md).
  - One verified streamed response with `max_tokens=16` completed in 124.67 s, with first text at 25.09 s: 0.128
    completion tokens/s including setup and time-to-first-text. It hit the token cap and included visible model
    control-token strings, so this is pipeline timing, not an answer-quality result or steady-state benchmark.
  - Two workers were limited to one thread, 35% load, and 2 GiB resident/cache budgets; the API ran one request at a
    time. Sampled CKKS client RSS was about 0.63 GiB, and available memory remained about 20 GiB. The test task,
    events, logs and all processes were cleaned; warm worker profiles and caches were retained.
  - Exact next step remains per-token rate limits and quotas; keep concurrency at one while investigating decoding
    quality and collecting repeated speed samples.

- 2026-11-19: Added capacity-based cloud generation scheduling and a repeatable SDK benchmark set.
  - Implementation commit: `09feded` (pushed to `origin/main`). Removed the global generation semaphore. The durable
    FIFO dispatcher now claims work whenever a worker quorum
    is free and can spawn concurrent jobs without a configured generation-count cap. It uses three shares for the
    minimum Shamir t=2 quorum when available, uses spare workers for replacements, and splits pools into additional
    quorums as they become free. Two workers provide t=1; one worker cannot complete this private Shamir protocol.
    The queue is bounded at 1,024 pending cloud chats per account and API tokens are limited to 600 chat requests per
    minute. Workers and CKKS clients remain limited to one thread; worker RAM/cache budgets remain 2 GiB in the
    local profiles.
  - Added database indices for free workers and FIFO queues, plus a nullable worker-cache task reference using
    `ON DELETE SET NULL` so benchmark cleanup can delete task rows without losing warm-cache history. Added
    `tests/sdk-contract/benchmark-samples.json` and `scripts/e2e-cloud-benchmark.sh` for short prompt, long
    prefill, multi-token decode and four-request burst runs. Raw results are in
    [`results/api-scheduler-benchmark-2workers.json`](results/api-scheduler-benchmark-2workers.json),
    [`results/api-scheduler-benchmark-4workers.json`](results/api-scheduler-benchmark-4workers.json) and the
    current allocation run [`results/api-scheduler-benchmark-4workers-current.json`](results/api-scheduler-benchmark-4workers-current.json).
  - Two-worker baseline latencies were 25.71 s (short, one token), 37.43 s (long prefill, one token), 45.65 s (four
    tokens), and 102.17 s (four-request burst). The current four-worker t=2 run measured 25.98 s, 38.93 s, 47.70 s
    and 105.10 s. Requests in both burst runs executed serially; four workers cannot form two three-worker quorums.
    This does not show a per-generation speedup from two to four workers.
  - A six-worker burst launched two generations concurrently, but temporary workers 5 and 6 logged smart-mode
    service pauses and reconnected; both requests stayed processing for more than three minutes. Excluded this
    incomplete run from speed claims. Cleaned benchmark tasks/events, temporary profiles/caches, service and worker
    processes; marked the four existing synthetic-account workers offline after stopping them. Cleanup initially
    failed where `last_task_id` was non-nullable; after applying migration 0006, removed all six remaining synthetic
    task rows and confirmed there were no matching task rows or Redis events. Warm preexisting caches were kept.
  - Evidence and limitations are in [`tests/sdk-contract/RESULTS.md`](tests/sdk-contract/RESULTS.md). The local
    machine has 4 CPUs and 30 GiB RAM. The six-worker result exposes same-host preemption/recovery behavior; it is not
    a distributed multi-host throughput result. Model layers within one generation are sequential, and one Shamir
    worker cannot safely substitute for a quorum.
  - API unit tests passed 8/8; API release build passed; benchmark Node syntax, shell syntax, JSON parsing and
    `git diff --check` passed. No Plan gate or Final-status box is marked verified.
  - Exact next step: diagnose why smart-mode service shutdown during a live worker session leaves the client task
    processing after workers reconnect. Inspect with
    `rg -n "smart_idle|stop_child|serve_relay_connection|lease_timeout|receive_frame" apps/cli/src/lib.rs services/worker/src ckks/src/ss.rs`;
    add a regression and rerun the six-worker burst with the 35% threshold and one-thread caps. A one-worker secure
    mode would require a separate protocol (for example single-worker encrypted inference), because reusing one
    identity for multiple Shamir shares reveals the input.

- 2026-11-19: Cloud API speed work without weakening privacy or verification; evidence in
  [`results/api-speed-optimizations.md`](results/api-speed-optimizations.md) and
  [`results/api-benchmark-3workers-fast.json`](results/api-benchmark-3workers-fast.json).
  - Commits: `c4c3814` (TCP_NODELAY on all relay/WebSocket links, row-major Freivalds setup, relay
    benchmark script), `a63429c` (persistent isolated party host serving framed sessions), `b491a14`
    (long-lived verified client `latent0-ckks serve-client` owned by the API, ChatML + stop at end of
    turn, relay reconnect without the 409/2 s gap, client 503 retry), `e36943a` (per-account client-side
    prefix KV cache + public system-turn entry, worker warm preload of the last signed job), `27cadf3`
    (exact kernel: register accumulators, vector exact reduction, Mersenne combine).
  - Real stack (`scripts/e2e-full-stack.sh`: Postgres, Redis, API, coordinator, 3 CLI workers, t=2,
    one thread each): 4-token request 45.65 s → 3.17 s; four-request burst 102.17 s → 6.78 s; 172-token
    prefill request 37.43 s → 16.97 s; repeated short prompt 0.8 s; 32-token decode 0.26 s/token. All
    responses verified, zero rejected receipts. Relay decode alone went 7.0 → 0.25 s/token.
  - Tests: new `latent0-proto` Nagle regression (4.07 s → 0.02 s for 50 rounds; fails without the fix),
    worker-service two-sessions-one-host test, kernel exactness tests (full i16 range, shares up to p-1,
    batch 1–9, ragged columns) and reduction edge tests, `rt_q` reference test. `ckks` lib tests, both
    `remote_workers` integration tests (incl. dead-worker replacement), coordinator 6/6, worker service,
    API 8/8 passed.
  - Decision (recorded): plain-op (unfused) prefill would save ≈45% of worker prefill arithmetic, but
    the signed fused plan does not list those ops and workers rightly refuse them; it would need a newly
    signed plan. Not done.
  - No PLAN item or Final-status box changes state; P7 stays in progress. Independent review of these
    changes is still due before any `verified` claim (security-relevant: P1/P7 transport and client).
  - Exact next step: remove the ≈0.6 s dispatch gap between serialized tasks (event-driven dispatcher
    instead of 250 ms polling), then try fixed-width model-free speculative decoding in
    `ckks/src/daemon.rs` (fixed width so per-step batch size leaks nothing). Re-run
    `scripts/e2e-full-stack.sh` after each step.

- 2026-11-19: Independent review of the speed changes (`066da83..27cadf3`), by a fresh reviewer agent given
  the diff, the invariants and the gate context, but not the conclusions. It found no privacy or verification
  regression. Fresh per-session Freivalds vectors, signed-registry reference matrices, per-session worker
  state, account-scoped prefix reuse, daemon socket permissions and kernel exactness bounds were all checked
  and found sound. Findings and resolutions (fixed in `89e78c5`):
  - High: an empty client session (connect then close) wedged the persistent worker host. Fixed: the child
    acknowledges empty sessions. Real-child framing test `ckks/tests/framed_sessions.rs` fails without the fix.
  - Medium: prefix KV was not tied to the model/plan, was stored before `finish()` and had no TTL; reused
    prefixes lacked provenance. Fixed: kernel-keyed entries, stored after success, 900 s TTL, and
    `prefix_verified_in_job` / `verified_job` in reports and API responses.
  - Low, all fixed:
    - coordinator: per-relay cancel senders, and a paired relay returns 503 instead of an unread socket
      (new test);
    - client retries only on `HTTP error: 503`;
    - host health independent of client network errors;
    - warm preload uses the cache only;
    - repeated chat-marker stripping, including `<|endoftext|>`.
  - Low, accepted: the daemon uses one rayon thread for concurrent sessions (performance only), and an
    account's KV stays in the trusted client's memory until its TTL expires (documented).

- 2026-11-19 (continued): further speed work after the review.
  - Commits:
    - `c0b2b38`: event-driven dispatch.
    - `89e78c5`: review fixes.
    - `92b6e41`: BLAKE3 per-round digests and plain-op prefill. This commit extends the signed fused plan
      with the plain per-layer ops. SmolLM2-135M was re-registered: new model digest
      `sha256:a7afb0cb…`, 0 new shard bytes.
  - Evidence:
    - `results/api-speed-optimizations.md`
    - `results/api-benchmark-3workers-fast.json`
    - verified suite 10/10, bandwidth 5/5, `remote_workers` 2/2, `framed_sessions`, ckks lib 11/11,
      coordinator 7/7, API 9/9.
  - Full stack (3 workers): long prompt 10.51 s, 4-token answer 2.55 s, burst of four 5.54 s, 32 tokens
    9.36 s at 0.236 s/token, warm repeated prompt 0.43–0.83 s. All responses verified.
  - Negative result: prompt-lookup speculative decoding gives 1.19 tokens/pass on chat; not pursued.
  - A second independent review, of `92b6e41` (BLAKE3 + plan extension), was started; record its outcome
    here.
  - Exact next step: act on that review. Then consider multi-thread workers (contributor policy), and run a
    2-host or simulated-RTT benchmark to choose `LATENT0_PREFILL_PLAIN_MIN` for WAN.
  - Second independent review (of `92b6e41`): no privacy or verification regression. The reviewer ran
    malicious tamper/weights/scales/plan/forge-meta workers during plain-prefill rounds; all were caught and
    replaced with bit-identical results. Findings resolved in the next commit:
    - plain-prefill tests added to `ckks/tests/verified.rs` (pass, 181 s);
    - `PROTOCOL` bumped to `latent0-ss/3`, and workers refuse manifests for another protocol, so version
      skew fails at LOAD instead of marking honest old workers as cheaters (135M re-registered:
      `sha256:7404923b…`);
    - checkpoint-chain test added;
    - the plain-vs-fused logit difference (6.6e-3) documented.

- 2026-11-19 (S-track session, user directive: WAN, quorums, acceleration, larger models, elastic).
  - Commits `77e3278`..`3b3d1a7` (pushed). New: `tools/netem-proxy` (WAN simulation without root),
    `crates/latent0-sysinfo` (`results/resource-inventory.json`), `ckks/src/spec.rs` (client-side draft
    speculative decoding, fixed width, default k=3), RTT-adaptive prefill and optional client-side LM head in
    `serve-client`, Qwen2 support (biases client-side, multi-file safetensors, untied head, client-only
    load), `ckks/src/models.rs` + `latent0-ckks models plan|fetch|register|status|cleanup` (estimates match
    the registered 135M kernel exactly), coordinator multi-relay slots + worker relay loops + CLI
    `--max-sessions/--operator`, API `task_workers` capacity + operator-distinct quorums (migration 0007),
    kernel `W16` (owned or shared read-only weight bytes).
  - Evidence: `results/distributed-performance-optimization.md`, `results/security-invariants.md`,
    raw `results/wan_runs/`, `results/elastic_runs/`. Baseline 135M decode 0.33 → 6.86 s/token from 0 to
    100 ms RTT (62 rounds/token). 360M + 135M draft: 2.66× (20 ms), 1.98× by client timer at 50 ms (k=3),
    2.46× (100 ms, k=4); output prefix identical in every run. S2 at 50 ms: aggregate 0.257 → 0.638 tok/s
    with 4 sessions per worker on the same 3 workers; 0.581 with 9 workers / 3 quorums.
  - Independent review done (fresh agent): 9 findings, all fixed or documented in
    `results/security-invariants.md` (stop-token KV panic, queue stall with operator labels, untied local
    head, labels missing from the exposure ledger, measurement method, timing channel partly fixed, slot
    oversubscription, thread/RAM split). Security-relevant ones (2, 4, 7) flagged to the user.
  - Tests: ckks lib 16/16, speculative 4/4, bandwidth 5/5, remote_workers 2/2, framed_sessions, coordinator
    8/8, API 10/10, verify 3/3, kernel 4/4, cli 7/7. `verified` 11/12 under heavy concurrent load:
    `worker_death_and_late_results` failed once at `stale_rejected >= 1` (load-sensitive: the slow worker's
    late frame was not read before the session ended); it passed alone on the idle box (117 s). Not caused by
    this work (lease/stale code untouched); assertion left as is; needs a deterministic variant.
  - In progress at hand-off: `/tmp/.../scratchpad/evidence.sh` (log `results/evidence-run.log`): S1 50 ms
    ×3 repeats (`results/wan_runs/spec360m-rep{1,2,3}`), S2 reruns with quorum logs
    (`results/elastic_runs/rerun`, `results/elastic_runs/lan`).
  - Exact next steps: (1) compute S1 medians from the API logs' `decode 32 tokens` client timers; (2) S5
    join/leave run on the real stack; (3) register `Qwen/Qwen2.5-0.5B-Instruct` with
    `./latent0-ckks models register` and run the stack with `LATENT0_API_MODELS`; (4) worker cache: map
    verified shard files into `W16::Shared` so co-located parties share pages (3B/7B on one box);
    (5) GPU: wgpu/Vulkan port of the exact kernel, bit-exact test on the Intel iGPU.

- 2026-11-19 (S-track, second half). Commits `d1842d9`..`6ac5e0e` (pushed).
  - S1 gate evidence: 3 repeats at 50 ms RTT, k=3, client decode timers 155.17 s → 69.88 s (median
    **2.22×**), full output SHA-256 identical in all 6 runs (`results/wan_runs/spec360m-rep*`). Second
    independent review of the fixes: no privacy break; 8 findings fixed in `ee08c50` (W16 soundness, queue
    stall, e2ee capacity, ledger namespaces `op:`/`id:`, config validation, SQL/Rust label rule, stop-test
    path, dist.rs head). S1 marked verified for **simulated** WAN only (no genuine remote hosts here).
  - S2: quorum composition logged per task (operator-distinct in every run); LAN and 50 ms sweeps in
    `results/elastic_runs/`. A real-stack regression (readiness mapping broke once labels reached the
    ledger) was fixed via `verified-id:` capabilities.
  - S5: `L0E_LATE_WORKERS` / `L0E_KILL_WORKER` hooks; spares per task; client skips unreachable
    replacements; setup-time worker death detected in ~1 s (was a 1 h hang; regression test `die-on-job`).
  - S4: Qwen2.5-0.5B registered via `models register` and verified on the real stack (0.52 s/token LAN,
    0 rejected receipts); worker shards memory-mapped (`W16::Shared`, `LATENT0_SHARED_CACHE_DIR`).
  - Tests (latest): verified 12/12 (mmap path; `cdn_and_cache_integrity` fault injection now restores write
    access to 0444 cache files), remote_workers 2/2 (+ dead-candidate regression), speculative 4/4, ckks lib
    16/16, API 10/10, coordinator 8/8, cli 7/7, verify 3/3, kernel 4/4, worker 3/3.
  - Exact next steps: (1) S5 fresh-spare request at failure time (client→API); (2) S4 Qwen2.5-1.5B unfused,
    then 3B with `LATENT0_SHARED_CACHE_DIR` + Pss measurement; (3) S3 WGSL exact kernel on lavapipe, real
    GPU after `sudo usermod -aG render,video jdt`; (4) prefill download reduction (133 MB for 39 tokens);
    (5) cross-host runs for S2/S1 gates on genuinely separate machines.


- 2026-11-19/20 (overnight, S3 + S4). Commits `2b761db`..`02f47ac` (pushed). Another agent works in
  `services/web` and the API's account/earnings code in parallel: always `git pull --rebase` before pushing.
  - S3 GPU: `crates/latent0-gpu`, an exact WGSL/wgpu kernel behind `latent0_kernel::Accel`.
    - Exactness: f32 FMAs on 8-bit limbs × signed/unsigned weight bytes; every partial sum is an integer
      below 2^24. Bit-identical to the CPU kernel on llvmpipe, Intel HD 630 and Quadro M2200 (NVK) in
      `crates/latent0-gpu/tests/exact.rs` (4 tests).
    - Speed: Intel 3.0–3.8 G weight·tokens/s, 1.5–3.3× the 8-thread CPU kernel on model-sized matrices;
      the Quadro is clock-limited under nouveau. Raw data: `results/gpu_runs/`, doc
      `results/gpu-backend-analysis.md`.
    - Integration: CLI `--gpu`, `LATENT0_GPU`, verified workers only. Fused-round products go to the
      device in one submission (`apply_many`). `LATENT0_GPU_MIN_WORK` (default 4M) keeps small products
      on the CPU. GPU sessions need `sg render -c …` until the next login.
  - S4 models, all verified on the real stack with 0 rejected receipts (LAN, one host, shared weight
    pages). Raw data in `results/model_runs/`:
    - Qwen2.5-1.5B fused: 1.33 s/token.
    - Qwen2.5-3B unfused: 1.24 s/token with 2 threads per worker.
    - Qwen2.5-7B unfused: 2.68 s/token. It was 29 s/token while the client held a resident 14 GB
      verifier kernel; client kernels above 4 GiB are now streamed per Freivalds set.
    - Registration measured and estimated in `results/model-scaling-analysis.md`.
  - Fixes: per-shard fetch lock for the shared store; the job-start cache check no longer hashes
    (the digest is checked at load); the client daemon exits on stdin EOF from process start; stack
    cleanup kills the API's children; the remote_workers assertion moved to the right test; the
    planner has `--shared-pages` and a measured unfused registration overhead.
  - Third independent review (fresh agent): no high findings. Mediums fixed: Freivalds streaming errors
    propagate with one refill at a time; GPU only for verified workers; shared store documented as
    single-operator only. Lows fixed or documented. Table in `results/security-invariants.md`.
    **Flag to the user:** the shared shard store must never be shared between operators.
  - Tests: verified 12/12 + new streamed test; `worker_death_and_late_results` failed once under two
    concurrent model registrations and passed alone on the idle box. Its stale-reply path depends on
    load; a deterministic variant is still owed. Also passing: remote_workers 2/2, speculative 4/4,
    ckks lib 16/16, gpu exact 4/4 ×3 adapters, worker 4/4, kernel, cli.
  - Exact next steps:
    1. Qwen2.5-1.5B with GPU workers on the stack (`L0E_GPU=intel`, run under `sg render`), compared
       with 1.33 s/token on the CPU.
    2. A deterministic `worker_death_and_late_results`.
    3. Shorten the 7B client warm-up (1562 s): hash each shard once per stream, or keep a per-process
       verified-file cache.
    4. S5: request a fresh spare at failure time.
    5. Cross-host runs.
  - Addendum (03:00–04:15).
    - Full suite on `32ecc15`: verified 13/13, remote_workers 2/2, speculative 4/4.
    - `worker_death_and_late_results` made deterministic with a `slow-once` worker (`7c65fd8`).
      It passes idle and with 4 CPU burners.
    - Several Freivalds sets are computed per kernel stream. This fixed a 436–473 s setup wait
      for the second session.
    - The streamed-verifier test now really covers the streamed path.
    - WAN 50 ms:
      - 7B: 8.63 s/token without a draft, 6.77 with the 0.5B draft (passes 31→13, compute-bound).
      - 1.5B: 6.75 s/token without a draft, **2.93** with the draft (2.30×).
      - Identical outputs and 0 rejected receipts throughout.
    - Next: S5 fresh spare at failure time; cross-host runs; draft k=2 for compute-bound targets;
      limb caching in the GPU kernel.

- 2026-11-20 (morning, user request: fresh spares and large-model startup). Commits `cf89186`..HEAD.
  - S5 fresh spares:
    - Client `SessionConfig.spare_provider`, with a daemon↔API `need_spare`/`spare` exchange. The API
      reserves an operator-distinct, preferably warm, worker and waits up to 30 s.
    - Also used for workers unreachable at session start.
    - Real stack: s5h 6/6 verified, with fresh spares replacing slots in 0.55–0.76 s.
  - Startup for big pooled models (`docs/LARGE_MODEL_STARTUP.md`):
    - Cached verifier metadata and a persistent consume-once Freivalds set pool (`ckks/src/fvpool.rs`).
    - Cold start is one pass, verifying each shard once and in parallel.
    - Workers skip re-hashing unchanged shards (inode+ctime records).
    - 7B client start: cold 1562 → 250 s, warm 3.0 s.
  - Next:
    - A faster digest (BLAKE3; registry format change) and verified records for the client's registry.
    - Copy-free `assemble`.
    - A vectorized multi-r rᵀW.
    - Cross-host runs.

- 2026-11-20 (day, user requirements 21–28: reputation, intelligent scheduling, network dashboard). Commits `76ec991`..HEAD.
  - Piece-aware scheduler.
    - API planner binds each operator to one party and picks the smallest piece count that fits the
      advertised `mem:`. Pieces come from a min–max partition of registry layer bytes.
    - The daemon accepts `pieces`/`piece_plan`; spares are piece-aware.
    - 7B on 9 workers (`results/piece_runs/q7b-9w`): 2.75 s/token, 10850 receipts, 0 rejected.
    - Recovery of one cell mid-decode (`recovery-135m-b`): 1.61 s.
  - Reputation (`reputation.rs`), telemetry (`network.rs`, migrations 0011–0012), owner and admin
    endpoints, and a real NetworkPage that replaces the hardcoded chart.
    - Docs: `docs/WORKER_REPUTATION.md`, `docs/NETWORK_TELEMETRY.md`.
    - Results: `results/worker-reputation-benchmarks.md`, `results/scheduler-performance-comparison.md`
      (simulation).
  - BLAKE3 shard payload digests: algorithm-agile; new registrations default to blake3; SHA-256 registrations
    still verify. Verifier pool: memory-only mode, scrub before delete, CACHEDIR.TAG.
  - Mistakes found and fixed:
    - `18c1778` deleted the 10 API unit tests through an over-broad edit; they were restored verbatim.
    - `worker_death_and_late_results` was still timing-dependent; it is now deterministic (stale-once;
      2-party lease check) and passes idle and under full CPU load.
  - Tests: API 28 (+1 ignored simulation), ckks lib 18, remote_workers 4, verified 13 (the late-result test was
    rerun deterministically), registry, worker and fvpool tests.
  - In progress at hand-off: `models register --unfused Qwen/Qwen2.5-7B-Instruct` with BLAKE3 (log
    `results/model_runs/register-7B-blake3.log`). Afterwards measure the cold client start and worker load
    against the SHA-256 numbers (250 s cold client).
  - Next:
    1. Independent review of S6/S7 (security-relevant: operator-isolation planner, public telemetry).
    2. Measure RTT separately from compute (the simulation shows it is the biggest win).
    3. Genuine multi-host runs.
    4. 14B and larger need more RAM than this host (14B unfused kernel ≈ 28 GB), i.e. multi-host.
    5. Onboarding micro-benchmark.
    6. GPU-aware cost per operation class.

  - Addendum (afternoon):
    - Fourth independent review fixed: pinned-key attribution; failed-session facts; quarantine by key
      and for spares; telemetry clamping, suppression and caching; append-only override audit.
    - BLAKE3 7B registration took 16.5 min.
    - Downloads use batched durability: one syncfs per job instead of an fsync per shard.
  - **Blocker / hardware:** the SSD logged SATA command timeouts and I/O errors (54, "potential data loss" on 4
    cache shards) during the cold 9-worker download at 08:59–09:04. Heavy disk work is stopped. The user should check the
    disk (SMART, cabling, firmware) before more multi-GB runs. Evidence:
    `results/piece_runs/q7b-9w-blake3-cold/kernel-disk-errors.log`.


- 2026-11-20 (overnight, user directive: single binary + SDK + credits + coordinator scaling +
  performance experiments, local bench only). Commits `9b87b5b`..HEAD (pushed). Full report:
  `results/overnight-2026-11-20.md`.
  - **Single binary.** `ckks/` → `crates/latent0-engine`; CKKS is behind `--features ckks`
    (nightly), and the product builds on stable. `latent0` (apps/cli) runs the CLI, the private
    client and the contributor party host in-process (`engine::node`), plus the research and
    engine commands. `services/worker` is retired from the product path. Root `./latent0` is now
    built with `cargo build --release -p latent0-cli`.
    - Equivalence: e2e output hashes are identical before and after.
    - Controlled A/B (old vs new): 14.48 vs 14.19 s per 64 tokens, identical outputs.
    - `remote_workers` 4/4.
  - **SDK** `crates/latent0-sdk`.
  - **Credits** (`docs/CREDITS_AND_SDK.md`), migrations 0014–0015:
    - scoped tokens;
    - reservations;
    - worker-attested two-phase settlement;
    - `run --contribute --max-wait`.
    - e2e: a 0-credit requester earned 10 credits through verified work in about 2 min, then
      ran its prompt.
  - **Coordinator scaling** (`docs/COORDINATOR_SCALING.md`): implemented. The review left
    consensus gaps open (exclusive leases under partition, authenticated views).
  - **Decoding.**
    - Exact speculative decoding at 50 ms RTT: 2.34× on SmolLM2-360M (identical output,
      0 rejected).
    - On loopback: 0.98× (compute-bound).
    - Cascade measured negative (`results/cascade_runs/`).
  - **Reviews:** two independent reviews done. Findings and fixes are in the report §5. Flagged
    to the user: the open-pool Sybil risk and the in-process co-location risk.
  - **Exact next steps:**
    1. Signed final receipts in settlement.
    2. Pool admission (stake or probation).
    3. Consensus leases for the coordinator.
    4. Separate-process contributor option for `run --contribute`.
    5. Streaming `serve` and device-code login.
    6. A weak-draft cascade test (7B target, 0.5B draft).
    7. Cross-host runs.

- 2026-11-21 (early morning, before this session; no hand-off was written). Commits `954cf3e`..`effd240`:
  MB slicing (`docs/MB_SLICING.md`), MoE option B (GraniteMoE, `docs/MOE_SHARDING.md`), private VLM (SmolVLM),
  local prefix KV reuse, adaptive draft width, region-aware placement, review fixes, and
  `results/network_perf/`. See those commits and docs for evidence and gaps.

- 2026-11-21 (midday, user directive: continue, run e2e, **keep all tests local, no cloud**). New host
  install: same i7-7820HQ laptop, a fresh Ubuntu 26.04 on an NVMe (the failing SATA SSD from the 11-20 blocker is
  gone). Installed rustup (stable 1.100), build deps, docker + compose (Postgres/Redis local), and the HF cache
  (SmolLM2-135M/360M, SmolVLM-256M, granite-3.1-1b-a400m, Qwen2.5-0.5B). The repo git identity is set locally.
  `gh` is not logged in (not needed for now).
  - Fixes: `9506eff` research integration tests pointed at the old `latent0` bin name (now
    `latent0-research`; the workspace `--all-targets` build was broken since `d2a722a`). `e2e-full-stack.sh`
    now creates its output directory.
  - Tests, all green on real weights:
    - research 11/11; workspace lib tests;
    - engine: bandwidth 5, secret_sharing 11, sharding 3, framed_sessions 1, sliced 2, moe 2, vlm 2,
      speculative 4, remote_workers 4, verified 13;
    - coordinator 23; API 32 (+1 ignored); sdk/cli/proto.
  - E2E, local loopback only (evidence in `results/e2e_2026-11-21/`):
    - `scripts/e2e-full-stack.sh` (3 workers, OpenAI endpoint): 5/5 cases verified, exit 0.
    - `scripts/e2e-credits.sh`: a 0-credit requester earned credits through verified work, then ran its prompt
      (113 s).
    - `scripts/bench-product.sh` (360M + 135M draft, 32 tokens): base 0.386 s/token, spec 0.364
      (1.06×, compute-bound loopback); identical to base 3/3; 0 rejected receipts.
    - `e2e-cloud-api.sh` was not run (cloud task path; the user said no cloud for now).
  - Next (local only):
    1. Signed final receipts in settlement.
    2. Pool admission (stake or probation).
    3. Separate-process contributor option for `run --contribute`.
    4. Streaming `serve` and device-code login.
  - Afternoon (same session). Commits `445cac8`..`8863e14`, all pushed:
    - `445cac8` streaming `latent0 serve` (OpenAI SSE). Checked with the official `openai` SDK: streamed text
      equals non-streamed text, plus usage and `[DONE]` (`tests/sdk-contract/serve-stream.cjs`).
    - `caa2717` device-code login (RFC 8628): API endpoints, `latent0 login`, `login --approve`. It also
      fixed `whoami`, which got 401 with scoped tokens.
    - `0459088` `latent0 contribute --install-service/--uninstall-service`: a systemd user unit, verified live
      (online in 1 s, graceful offline). The unit test runs `systemd-analyze verify`.
    - Independent review of the device login and streaming. No token without approval, no double issue.
      Six findings, all fixed in `8863e14`:
      - two-step approval with requester info;
      - atomic per-user and per-IP limits;
      - a per-IP start limit;
      - name sanitising;
      - `serve` timeouts and limits;
      - aborted streams charged for the delivered tokens.
      Documented as open: phishing by design, e-mail on approval, payout re-auth, the `/link` web page.
    - Found and fixed: `latent0 worker run` never attested usage (settlements showed 0 attestations).
      Completed and aborted sessions now settle with 3 attestations
      (`results/e2e_2026-11-21/settlement-abort.txt`).
    - Lessons:
      - A bash script run in the background ignores SIGINT; stop held stacks with SIGTERM to the script PID.
      - Replace `./latent0` with `install` (the API's serve-client keeps it busy).
      - `pkill -f` matched this shell; kill by PID only (as AGENTS.md says).
    - `5c6889d` server-side token revocation (`POST /v1/tokens/revoke`, used by `latent0 logout` and account
      switches), covered by the device-login e2e.
    - Regression after `8863e14`, all green: remote_workers 4/4, speculative 4/4, verified 13/13, vlm 2/2,
      full-stack 5/5 verified, credits e2e.
    - Next (local only):
      1. Signed final receipts in settlement.
      2. Pool admission / probation (Sybil).
      3. launchd for macOS.
      4. Website `/link` page (web app not in this repo).

- 2026-11-21 (evening, user directive: token permissions, the next items, a fully working product, terminal = guide,
  easy long research tasks, text + multimodal + decision models, a typesafe AI-compatible endpoint, worker versions).
  Local tests only. Commits `021622c`..HEAD, all pushed.
  - **Tokens** carry any mix of account / inference / contribute (`021622c`, `scripts/e2e-token-scopes.sh`).
    Also fixed: `--token X <cmd>` fell through to the legacy CLI.
  - **Worker versions** (`115a32b`, `docs/WORKER_VERSIONS.md`, `scripts/e2e-worker-versions.sh`):
    - min version and protocol policy; refused workers get 426 and become `outdated` (never scheduled);
    - upgrade notices; product version 0.2.0.
  - **Typesafe endpoint** (`72584f4`, `docs/LOCAL_API.md`):
    - JSON-Schema-constrained decoding on the client (`engine/constrain.rs`);
    - OpenAI translation (`sdk/openai.rs`): json_schema/json_object, tools, images, `/v1/decisions`.
    - Vercel AI SDK 7 + zod against the real stack: 6/6 text checks and 3/3 vision checks.
    - The hosted API still answers 501 for these: the typed path is the private `serve`.
  - **`latent0 do`** (agent.rs): verified, schema-constrained tool calls; sandboxed tools. **`latent0 decide`.**
  - **Terminal = guide** (`fe0ec9e`): `latent0 guide [topic]`; help = the guide's reference; a unit test enforces it.
  - **Research tasks** (`353007c`, `research/README.md`, `scripts/lab.sh`, `tests/lab/run.mjs`, `latent0 reference`):
    - lab smoke 7/7 identical to plaintext, 0 rejected receipts;
    - vision-smoke 3/3;
    - agent-fix: see below.
  - **Independent review** (`5b89dd9`). Scopes held up. Fixed:
    - agent write through a dangling symlink (HIGH);
    - process-group timeouts, output bounds, env scrub, terminal-escape spoofing, FIFO reads;
    - decoder exponential unions, dead ends (maxLength, big ints, anyOf siblings, $ref loops);
    - client registry trust anchor read from the working directory;
    - PATCH reviving outdated workers.
  - **Bugs found by live runs:**
    - client state and registry paths relative to the cwd;
    - `whoami` with scoped tokens;
    - 503 retried forever (now 120 s, with the reason);
    - planner memory fit for 1.5B needs `mem_mib` ≥ 7168 (`need()` = 1.1 × kernel + 256 MiB).
  - **Honest limits:**
    - small models make weak agents: 0.5B claimed success falsely; the lab checks results, not claims;
    - decoding is greedy only;
    - the R7 planner is not built;
    - the open-pool Sybil risk remains.
  - Next:
    1. Agent quality with larger models (lab agent-fix).
    2. The hosted API typed path, if wanted (the gateway sees prompts).
    3. Signed final receipts in settlement, pool admission.
    4. launchd.
    5. Cross-host runs.
  - Later the same evening:
    - `1de0da9`: workers are held on a short lease (180 s) that the client renews; a killed client freed them in
      46 s (before: one hour).
    - Lab agent-fix (Qwen2.5-1.5B): 1/2 runs really fixed the bug. About 60 s per step is the per-session
      Freivalds set: next optimisation.
    - `scripts/check-all.sh` (everything local in one command) and the full regression in
      `results/regression/20261121T160251Z.md`: all green after the follow-up (see that file).

- 2026-11-21 (night) **S8 elastic packing** (user directive: many small pieces on many nodes, as many as fit per node,
  load/unload when nodes are short, a smart coordinator; the weekly quota is running out, so commit after every
  checkpoint).
  - Design and checkpoints CP1–CP8: `docs/ELASTIC_PACKING.md`. CP1 done.
  - Checked already:
    - the ledger allows several pieces of one party on one operator;
    - the client has no dedup of repeated endpoints (CP4 must prove it live);
    - workers advertise no disk capacity yet (CP3).
  - **Resume at CP2**, `services/api/src/scheduler.rs`:
    - `fill_open` must let a worker fill several open cells up to its free slots (the `Cand` needs
      `slots_free` and `disk`);
    - add a swap tier to `fits`;
    - rank whole plans by estimated s/token;
    - return a diagnostic when nothing fits (`credits.rs` create_session maps it to the 503 message).
  - **CP2 done.** `scheduler::plan_elastic`:
    - RAM tier first (smallest S; a worker fills several cells of ONE party, one slot each; unused workers
      preferred), then the swap tier (pieces up to `disk:`; least disk bytes/token);
    - `Err` = a human diagnostic, which `create_session` returns as the 503 message;
    - request `allow_swap` (default true), `LATENT0_API_MAX_PIECES` (default 32);
    - the grant has a `placement` block (mode, swap bytes, est. s/token, max pieces per worker);
    - migration 0020: one `task_workers` row per cell (PK task, worker, cell), so slot accounting is unchanged.
  - Tests: 5 new, including a 300-fleet randomised invariant check (operator confined to one party, cells ≤ slots).
  - **Learned:** piece boundaries are common to all parties and memory is per slot. So capacity must be offered as
    many small slots (a big node = many slots); one huge slot cannot take fine pieces.
  - **Resume at CP3:**
    - contributors and `worker run` advertise `disk:<cache bytes>`;
    - slots by default = clamp(RAM / 2 GiB, 1, 8) when the user gives no `--slots`.
    - Files: `crates/latent0-sdk/src/contributor.rs` (capabilities, `ContributorConfig.slots`),
      `apps/cli/src/main.rs` `contributor_config`, `apps/cli/src/lib.rs` `WorkerConfig::capabilities`.
  - **CP3 done.**
    - Contributors and `worker run` advertise `disk:<cache bytes>`.
    - `latent0 contribute --slots` defaults to clamp(RAM / 2 GiB, 1, 8) (`auto_slots`, unit-tested).
  - **Resume at CP4:** live run on the local stack with small per-slot RAM, so pieces must pack several per node.
    - `research/tasks/elastic-pack-135m.json`: 3 workers, `mem_mib` 2048, `sessions` 4 (512 MiB per slot, so
      SmolLM2-135M, 462 MB kernel, needs ≥2 pieces).
    - Expect identical output to plaintext; check the API log ("x N pieces") and the grant's `placement`.
  - **CP4 done (live, real stack).** `research/tasks/elastic-pack-135m.json` (3 nodes × 4 slots of 512 MiB):
    - the planner split SmolLM2-135M into 2 pieces `[(0,17),(17,31)]`, and each node held BOTH pieces of its party;
    - 3/3 cases identical to plaintext, 0 rejected receipts;
    - evidence: `results/lab/elastic-pack-135m/*/report.md` and `placements.log`.
  - Gotchas:
    - `worker run` needs threads ≥ sessions;
    - after API changes, `install -m 755 services/api/target/release/latent0-api ./latent0-api` (the lab and e2e
      scripts use `./latent0-api`).
  - **Resume at CP5:** swap mode live. Workers with 1 slot of ~600 MiB RAM and a disk cache of ≥ 2 GiB cannot hold
    the 135M kernel (`need` ≈ 0.77 GB) in RAM. Expect `placement.mode = swap` and identical output, and measure
    s/token vs RAM mode. Then the same with Qwen2.5-0.5B or 1.5B.
  - **CP5 done (live).** `research/tasks/elastic-swap-05b.json`:
    - Qwen2.5-0.5B (1.67 GB kernel) on 3 nodes with 1 GiB RAM and a 3 GiB disk cache; whole model as one piece
      per node;
    - each worker kept 1.06 GB resident (budget 1.1 GB) and reloaded the rest from its disk cache every token
      (cache hits 18 → 60 → 102);
    - 2/2 cases identical to plaintext, 0 rejected receipts; text 3.8 s for 12 tokens;
    - **caveat:** the OS page cache serves the "disk" reads from RAM on this host, so real low-RAM nodes will
      be slower; not measured yet.
    - Evidence: `results/lab/elastic-swap-05b/*/placements.log`.
    - `scripts/lab.sh` now maps `stack.cache_mib`.
  - **Resume at CP6:** the coordinator's ahead-of-time smartness.
    - The API tracks demand per model (sessions in the last hour). A periodic warmer plans each demanded model
      over IDLE workers (`plan_elastic`) and pushes `prefetch {model, start, end}` commands
      (`publish_command`, `worker:<id>:events`) to workers whose `worker_model_cache` lacks the planned range.
    - The worker fetches and verifies those shards into its disk cache; the cache LRU evicts cold models (the
      "unload a section, load another" step).
    - Worker side: `apps/cli/src/lib.rs` `run_worker` event loop (handles pause/resume/...); SDK contributor:
      add an event stream later.
    - Read `crates/latent0-worker/src/worker.rs` accept/preload (~l.262-430) for how a job fetches shards.
  - **CP6 done (live).** The coordinator warms models ahead of demand:
    - `services/api/src/warmer.rs`: a periodic warmer plans demanded models (last hour) over IDLE workers with
      `plan_elastic` and pushes `prefetch {job, manifest}` commands; a 6 h cooldown per worker and piece;
      `LATENT0_PREFETCH=0` turns it off; `POST /v1/admin/prefetch {model}` warms one model now;
    - prefetched pieces count as warm in `create_session`;
    - worker side: `PartyPool::prefetch` runs the normal verified job (signature, hash, disk cache, RAM preload)
      on an idle host and returns it warm; `worker run` handles the command in the background;
    - **LRU eviction of the disk cache is the "unload"**.
    - `scripts/e2e-prefetch.sh` (`results/e2e_2026-11-21/prefetch.json`): 3 cold workers loaded SmolLM2-360M in
      ~3 s after one admin call; a repeat call was a no-op; the first real request fetched nothing new.
    - Not yet: the SDK `latent0 contribute` does not listen for commands (only `worker run` does). Add an event
      stream to `crates/latent0-sdk/src/contributor.rs` (copy `worker_event_loop` from `apps/cli/src/lib.rs`).
  - **Resume at CP7:** proof with a big model over many small, uneven nodes on this laptop (30 GB RAM, 8 threads).
    - Qwen2.5-7B, fused kernel ≈ 15 GB; download about 15 GB; register `./latent0 models register
      Qwen/Qwen2.5-7B-Instruct`. Disk: check `df -h .`; 78 GB was free.
    - Suggested fleet: 9–12 `worker run` nodes with uneven RAM (1–3 GiB per slot, 2–4 slots) via lab.sh.
    - lab.sh gives every worker the same mem today: add per-worker `L0E_MEM_MIB_LIST` to
      `scripts/e2e-full-stack.sh`, or pass `mem_mib` as a list.
    - Expect swap or multi-piece placement; compare with plaintext (the 7B plaintext reference needs about 30 GB of
      f32 RAM, too much here: set `compare_plaintext: false` and compare against a verified RAM-mode run instead,
      or use Qwen2.5-1.5B for the plaintext check).
  - **CP7a done (live).** `research/tasks/elastic-many-05b.json`:
    - 12 `worker run` nodes, 3 operators (4 nodes each), RAM 768 MiB–2.3 GiB, 1–3 slots;
    - Qwen2.5-0.5B (1.67 GB) fits on no node; the planner cut it into 4 pieces per party
      `[(0,7),(7,14),(14,21),(21,25)]`, and each node held one piece of its operator's party;
    - 4/4 cases identical to plaintext (text ×2, json_schema, decision, catalog decode-4), 0 rejected receipts;
      text 4.3 s for 12 tokens;
    - evidence: `results/lab/elastic-many-05b/*/report.md`, `placements.log`.
    - New: per-node fleets in `scripts/e2e-full-stack.sh` (`L0E_MEM_MIB_LIST`, `L0E_SESSIONS_LIST`,
      `L0E_THREADS_LIST`) and `scripts/lab.sh` (`stack.mem_mib_list`, `sessions_list`, `threads_list`,
      `operators`).
    - Disk: worker caches under `.latent0-workers/*` are regenerable test state. 25 GB were deleted
      (54 GB free now).
  - **Resume at CP7b:**
    - Qwen2.5-1.5B (5.6 GB fused kernel, registered) over 9–12 small nodes with packing and swap; its plaintext
      reference needs ~6 GB RAM (fits);
    - then 7B: it needs ~15 GB HF download + kernel; check disk; use the unfused kernel
      (`LATENT0_SS_UNFUSED=1` for API, client and workers) if the fused one does not fit.
  - **Then CP8:** independent review of S8 (scheduler security invariants, prefetch command trust, slot
    accounting), docs, PLAN status.
  - **CP7b done (live).** `research/tasks/elastic-swap-many-15b.json`:
    - Qwen2.5-1.5B (5.6 GB fused kernel) on 12 nodes with 1 GiB RAM each (3 operators × 4);
    - planned as 4 pieces per party `[(0,7),(7,15),(15,23),(23,29)]` spread over each operator's nodes, AND
      swapped: each node's piece is 1.31 GB on a 1.1 GB budget, ~1.07 GB resident, the rest reloaded from disk
      every token;
    - 2/2 cases identical to plaintext (the decision correctly "east"), 0 rejected of 1887 receipts;
    - 36.6 s (text) and 88.3 s (decision) wall, including session setup: slow, as expected;
    - evidence: `results/lab/elastic-swap-many-15b/*/`.
  - CP8 (independent review of S8) is running; resume by applying its findings.
  - **CP8 done.** Independent review of S8: the security invariant held (an operator never in two parties).
    Fixed:
    - H1: a node's pieces must fit its disk;
    - H2: per-cell attestations, summed (migration 0022); largest-remainder payout;
    - H3: the warmer targets only pool and own workers, quarantine by key, no prefetch while paused, one at a
      time;
    - unknown RAM = 1 cell; swap-fit spares; early exit.
    - Regression after the fixes: API 43/43, e2e-prefetch OK, e2e-credits OK, lab elastic-pack-135m 3/3. Each
      packed worker attested 2 cells, summing 307 = the client's claim.
    - Open items: `docs/ELASTIC_PACKING.md` § Open.
  - **Resume:** S8 open items (shared cache pin set, multi-cell replacement, receipt-free prefetch with an ack,
    CDN URL allowlist, SDK contributor commands, CLI placement note), then 7B on a host with more disk, then
    separate machines.
  - **Scale-up (user: "try an even larger model; slow is fine"; heavy runs capped at ~70% of the machine via
    `scripts/capped.sh`, which `lab.sh` applies itself).**
    - **Qwen2.5-7B ran on 12 nodes with 1.5 GiB RAM each** (`research/tasks/elastic-7b.json`): unfused kernel
      14.1 GB; 3 operators × 4 nodes; 4 pieces per party; each node swapping from one shared shard store.
      - "Capital of Finland?" → "Helsinki" (134 s); decision → "east" (248 s);
      - 0 rejected of 3390 receipts;
      - no plaintext comparison: the 7B f32 reference needs ~30 GB, a test-tool limit, not a system limit;
      - evidence: `results/lab/elastic-7b/*/`.
    - Fixed on the way:
      - a shared shard store evicted shards peers had just fetched ("shard vanished after download"); recent
        shards are now kept;
      - lab stacks skip the hosted-chat client (`L0E_NO_API_CLIENT`);
      - task `env`, and unfused registration in the lab.
    - Disk: the user enlarged it to 3.6 TB.
    - **Next: Qwen2.5-14B** (downloaded): `scripts/capped.sh ./latent0 models register --unfused
      Qwen/Qwen2.5-14B-Instruct`, then `research/tasks/elastic-14b.json` (same fleet shape).
    - **Qwen2.5-14B ran on the same 12 nodes × 1.5 GiB** (`research/tasks/elastic-14b.json`): unfused kernel
      28.0 GB; 4 pieces per party `[(0,12),(12,25),(25,38),(38,49)]`; each node holds a ~6.6 GB piece with
      1.6 GB resident and swaps the rest from the shared store.
      - "Capital of Finland?" → "Helsinki" (309 s); decision → "east" (659 s); 0 rejected receipts;
      - evidence: `results/lab/elastic-14b/*/` (plus `elastic-14b-firstrun-fetch-timeout/`, where the lab runner's
        fetch gave up at 300 s, now fixed with node:http).
      - Scaling seen on this host (same fleet): 7B 134 s, 14B 309 s for a one-word answer, about linear in size.
    - **Next: Qwen2.5-32B** (download running): register `--unfused` (~64 GB kernel), task `elastic-32b`
      (copy `elastic-14b.json`; `cache_mib` ≥ 131072).
  - **User directive (2026-11-21 night): keep scaling up in incremental steps toward GLM 5.3; find and fix
    issues; speed comes later.** Route (dense size, then architectures):
    1. Qwen2.5-72B (dense qwen2, size step; download started);
    2. Qwen3-8B (qwen3: q/k RMSNorm per head; engine support needed);
    3. Qwen3-30B-A3B (qwen3_moe: 128 experts top-8; extend the option-B MoE path, `docs/MOE_SHARDING.md`);
    4. GLM-4.5-Air (glm4_moe: shared expert, sigmoid router with bias and grouped top-k, partial RoPE, first
       dense layers);
    5. GLM-4.7 / GLM-5.x, then **GLM 5.3**: check its HF config first; likely ~750B total, so ~1.5 TB download
       + ~1.5 TB kernel on the 3.4 TB disk.
    - Engine today: `latent0-research/src/model.rs` accepts llama, qwen2, granitemoe (+ idefics3 VLM).
    - **Qwen2.5-32B ran on the same 12 nodes × 1.5 GiB** (`research/tasks/elastic-32b.json`, kernel 64.0 GB, 4
      pieces of 16 layers, ~15.6 GB per node with 1.6 GB resident):
      - "Helsinki" (732 s); decision "east" (1603 s); 0 rejected receipts; evidence `results/lab/elastic-32b/*/`.
      - Scaling on this host so far (one-word answer): 7B 134 s → 14B 309 s → 32B 732 s, roughly linear in model
        bytes (the disk store is the bottleneck: ~1 pass per layer reads each node's swapped part).
    - **Route updated (user: include DeepSeek, open weights):** after Qwen3 / Qwen3-MoE, **DeepSeek-V2-Lite**
      (16B MoE with MLA attention, MIT licence) before GLM-4.5-Air: GLM-5 uses DeepSeek-style MLA and sparse
      attention, so DeepSeek support is a stepping stone. DeepSeek-V3/R1 (671B) goes with the biggest GLM step.
    - **Step 2 done: Qwen3 architecture** (`research/tasks/arch-qwen3-06b.json`, results `results/lab/arch-qwen3-06b/`):
      - explicit `head_dim` (`Config::q_dim()` = heads × head_dim, used for the qkv/o shapes, client attention,
        registry regions, kernel column width);
      - per-head q/k RMSNorm before RoPE (plaintext model and private client);
      - Qwen3-0.6B: 3/3 cases identical to plaintext (text with think tags, json_schema, decision), 0 rejected.
      - Regression: engine lib, equivalence, sharding, moe pass.
      - Also: the planner diagnostic now counts disk (shards are cached on disk before loading); a duplicate
        catalog entry was fixed; `qwen3-0.6b` added to the catalog (alpha).
    - Next: Qwen2.5-72B when its download finishes (size step); Qwen3-30B-A3B (qwen3_moe: routing on the
      client, 128 experts top-8; see `moe_gate_acts` in full.rs and the GraniteMoE option-B path); DeepSeek-V2-Lite
      (MLA); GLM-4.5-Air.
    - **Step 3a done: Qwen3-MoE architecture** (`qwen3_moe`): config translation (num_experts, moe_intermediate_size;
      refuses decoder_sparse_step > 1, mlp_only_layers, or no norm_topk_prob); a dense view of
      `mlp.experts.{j}.*` plus the router `mlp.gate`. Softmax + top-k renormalisation = the existing top-k softmax
      (option B: the client gates, workers never see routing).
      - `research/tasks/arch-qwen3moe-tiny.json` (trl-internal-testing tiny random model, q_dim 64 > hidden 8): 2/2
        cases identical to plaintext, 0 rejected.
      - Next: the real Qwen3-30B-A3B (61 GB) after the 72B run.
    - **GLM 5.3 architecture identified** (tiny-random/glm-5.3 config): `glm_moe_dsa` (DeepSeek-V3.2 style).
      - MLA (q_lora_rank, kv_lora_rank, qk_nope/rope head dims, v_head_dim), interleaved RoPE;
      - DSA sparse attention: the indexer picks the top-k past tokens; for prompts shorter than index_topk it is
        exactly full attention, so start with full attention;
      - MoE: sigmoid scores + e_score_correction_bias for choice (noaux_tc), weights normalised × routed_scaling
        (2.5), 1 shared expert, first_k_dense_replace dense layers;
      - FP8 e4m3 weights with block scales (dequantise on load);
      - an MTP layer (ignore).
      - **Sub-steps:**
        - A. `glm4_moe` (GLM-4.5-Air: partial RoPE 0.5, qkv bias, qk norm, sigmoid noaux_tc MoE + shared + dense
          first layers) on trl-internal-testing/tiny-Glm4MoeForCausalLM;
        - B. MLA + interleaved RoPE + FP8 dequant + DSA-as-full on tiny-random/glm-5.3 (also covers DeepSeek-V3
          style; DeepSeek-V2 adds YaRN);
        - C. the real models in size order.
      - **Design for heterogeneous layers (dense first layers vs MoE):** pad the dense view to one width
        W = max(dense inter, (routed+shared) × expert inter) with zero rows/columns (exact; wasteful for the
        dense layers). Shared experts = extra "experts" with gate 1.
    - **Step A (glm4_moe) implemented**:
      - partial RoPE (`Config::rotary_dim`, plaintext and client);
      - sigmoid noaux_tc routing (`moe_sigmoid_row`: choice by score + correction bias, normalised × scale);
      - shared experts and the dense first layers zero-padded into one dense-view width (`moe_gate_columns`);
      - `router_bias`.
      - `research/tasks/arch-glm4moe-tiny.json`: 2/2 identical to plaintext, 0 rejected.
      - Pending: compare the plaintext against the HF reference implementation (`tools/archcheck/hf_compare.py`:
        greedy tokens of transformers vs `latent0 reference` raw mode; torch CPU installing in the scratch venv).
        Real GLM-4.5-Air: the dense-view width is (128+1) × 1408 = 181,632 columns, so check the
        kernel's weight-bit selection (`set_wbits_for_cols`) for precision.
    - **Architecture check vs HF transformers 5.24 (CPU)**: greedy 12 tokens are identical for
      tiny-Qwen3MoE, tiny-GLM4MoE, Qwen3-0.6B and SmolLM2-135M (`results/archcheck/hf_compare_2026-11-21.jsonl`;
      `tools/archcheck/hf_compare.py`). The plaintext implementations are right; the verified tier equals them.
    - **Step B design (glm_moe_dsa / DeepSeek-V3 MLA on the verified tier)**, from transformers
      `GlmMoeDsaAttention`:
      - round 1 (existing Qkv slot, input_layernorm folded): [q_a | kv_a] = [W_q_a ; W_kv_a_with_mqa] · x;
      - client: q_r = RMSNorm(q_a) (gain folded into the next map), c = RMSNorm(kv_pass), k_rot = kv_a's last
        qk_rope dims;
      - **new round QkvB** (block-diagonal [W_q_b·diag(g_q) 0; 0 W_kv_b·diag(g_kv)] on [q_r | c]) → q (heads ×
        (nope+rope)), [k_nope | v] (heads × (nope + v_head));
      - client: interleaved RoPE on q_rot and the shared k_rot; k = [k_nope | k_rot] per head; attention with
        scale (nope+rope)^-0.5 (× yarn mscale if rope_type yarn); v_head ≠ qk head size; o_proj as now
        (heads × v_head → hidden).
      - Engine work:
        - a new op index for QkvB (ss op table, registry regions/plan, stream_quantized_opts raw_layer);
        - `attend()` gets the expansion step;
        - KV cache with separate k/v widths.
      - DSA indexer: ignored, so attention is full. Exact while the context ≤ `index_topk` (enforce: refuse
        longer).
      - FP8: dequantise `weight_scale_inv` blocks in `canonical_tensor`.
      - MoE: as glm4_moe (sigmoid noaux_tc, shared expert, dense first layers via `mlp_layer_types` /
        first_k_dense_replace).
      - Order: plaintext model + FP8 → `hf_compare` on tiny-random/glm-5.3 → protocol round → lab
        arch-glm53-tiny → real models (DeepSeek-V2-Lite / GLM-4.7-Flash-class first, then bigger).
    - **Step B1 done: GLM 5.3 (glm_moe_dsa) plaintext model**:
      - `Config::mla` (MlaWeights: q_a/q_a_norm/q_b, kv_a/kv_a_norm/kv_b) in full and cached forward;
      - interleaved RoPE (`rope_interleaved`, HF output layout);
      - FP8 e4m3 block dequantisation (`dequant_fp8`, `Config::fp8_block`);
      - glm4 MoE reused;
      - DSA indexer ignored, i.e. full attention.
      - **Matches HF transformers token for token on tiny-random/glm-5.3** (12 greedy tokens,
        `results/archcheck/hf_compare_2026-11-21.jsonl`).
      - Next, B2: the protocol (QkvB round) so GLM-5.3 runs on the verified tier.
    - **Step B2 done (7941a0a): MLA on the verified tier, with no extra round.** The design changed from the
      QkvB round: the client already sees the stage-1 activations in plaintext, so it applies the public
      expansions q_b/kv_b itself, along with the latent RMSNorms and interleaved RoPE.
      - Workers compute op 0 = [q_a_proj (or q_proj) | kv_a_proj_with_mqa] · RMSNorm(x) on shares.
      - Fused rounds work unchanged, because stage 1 is linear in the normalised residual.
      - The manifest gains an optional `architecture.mla_stage1` (absent for other models, so their digests are
        unchanged).
      - Lab `arch-glm53-tiny`: 3/3 identical to plaintext, 2502 receipts, 0 rejected.
      - Client cost for real GLM-5: q_b + kv_b ≈ 2.6 G MAC per token (78 layers), done with candle f32 matvecs. Fine
        for a desktop client.
    - **glm4_moe_lite (GLM-4.7-Flash) added (4c6daff)**: GLM-5's architecture without DSA.
      - HF check on tiny-random/glm-4.7-flash matches (one prompt hits a 1.9e-4 logit tie at step 14).
      - Lab `arch-glm47flash-tiny`: identical, 0 rejected.
      - **DSA guard**: glm_moe_dsa refuses contexts > index_topk (2048) in both the plaintext model and the
        client (`Config::check_context`).
    - **Next (real models, ascending):**
      1. Qwen2.5-72B unfused registration, then `elastic-72b`. Running since 22:19; it reads ~145 GB of bf16
         at ~170 MB/s; log in the session scratchpad `reg72b.log`.
      2. **GLM-4.7-Flash real** (31 GB bf16, downloading via `hf download zai-org/GLM-4.7-Flash`), then lab
         `real-glm47flash` (to write: about 16 nodes, swap; compare_plaintext needs the plaintext reference,
         about 62+ GB f32 resident, so compare a short prompt only, or skip the comparison as for 32B).
      3. DeepSeek-V2-Lite: needs deepseek_v2 (YaRN RoPE with mscale, softmax greedy top-k without
         norm_topk_prob, q_lora None). Not implemented yet.
      4. GLM-4.5-Air (glm4_moe, 106B); then GLM-5 (zai-org/GLM-5, 744B bf16 ≈ 1.5 TB; disk OK).
- **2026-11-21 23:05, scale-up toward GLM 5.3: checkpoint.**
  - Done (pushed):
    - 9eb832b `deepseek_v2` (YaRN; softmax greedy routing without renorm; group-limited routing for every MoE
      family). The YaRN maths is pinned to transformers values by `model::yarn_tests`.
    - `fix(kernel)`: the 16-bit kernel is exact beyond 2^16 columns (segments added mod p). Real MoE dense views
      are 98k–526k wide and used to be refused.
    - 1ee1875 streamed plaintext reference. It is automatic when the f32 weights exceed MemAvailable/2. Streamed
      and in-RAM references are identical on 8 families.
  - **Real GLM-4.7-Flash, plaintext, streamed:** "The capital of France is" → " Paris. The capital of the United
    Kingdom". 1:26 for 8 tokens, peak RSS 18.5 GB (mostly mapped file pages).
  - In progress:
    - background chain: the Qwen2.5-72B unfused registration (≈60% at 23:00, 91 GB of shards written), then lab
      `elastic-72b`;
    - next: `./latent0 models register --unfused zai-org/GLM-4.7-Flash`, then `scripts/lab.sh
      research/tasks/real-glm47flash.json`.
  - Open:
    - The GLM-5 client keeps q_b/kv_b in f32 (≈15 GB for 78 layers). Keep bf16 and convert per use before
      GLM-5.
    - The real DeepSeek-V2-Lite is not downloaded yet.
    - Qwen3-30B-A3B real.
- **2026-11-21 23:48: Qwen2.5-72B unfused registration done.** 47:12 wall, peak RSS 22.4 GB (`/usr/bin/time -v`,
  mapped checkpoint pages included). Lab `elastic-72b` started automatically: 12 × 1.5 GiB nodes, swap,
  compare_plaintext false. A streamed 72B reference would read ≈145 GB per token. After it, register
  GLM-4.7-Flash and run `real-glm47flash`.
- **2026-11-22 00:12: Qwen2.5-72B runs on the verified tier** (`results/lab/elastic-72b/20261121T232306Z`).
  - Fleet: 12 nodes × 1.5 GiB RAM (3 operators × 4), swapping from the shared store; 143 GB unfused kernel.
  - Result: "Helsinki" in 1750 s (6 tokens incl. prompt prefill); 2889 receipts verified, 0 rejected.
  - The first attempt failed only in the lab harness, whose 600 s endpoint wait ran out while the client was
    still verifying the kernel (fixed: `serve_ready_s`).
  - Scale ladder so far: 7B 134 s, 14B 309 s, 32B 732 s, 72B 1750 s (the same question on the same fleet).
- **2026-11-22 01:30: real GLM-4.7-Flash verified, identical to plaintext.**
  - First run (`results/lab/real-glm47flash/20261122T003140Z`): ChatML prompt, 3402 receipts, 0 rejected, 1536 s.
    The answer was malformed ("HHelsinki</im") because chat_prompt always used ChatML.
  - Fixed: GLM and DeepSeek templates, pinned to transformers' rendering; stop tokens added. Plaintext now
    answers "Helsinki" and stops.
  - Background chain bt8wwo8j9: GLM lab rerun with the correct template → register DeepSeek-V2-Lite → lab
    `real-deepseekv2lite`.
  - GLM-4.5-Air download started (≈220 GB); task `research/tasks/real-glm45air.json`.
  - Registration times: GLM-4.7-Flash 19:06, peak 22 GB, 59.6 GB kernel.
- **2026-11-22 02:00: real DeepSeek-V2-Lite verified** (`results/lab/real-deepseekv2lite/`).
  - " Helsinki", identical to the streamed plaintext reference; 654 receipts, 0 rejected; 244 s on 12 × 1.5 GiB
    nodes.
  - Registration 11:02, 31.9 GB kernel, peak 20 GB.
  - Bug found on real weights and fixed: with no q low rank the client expanded q again (crash). Regression model
    `tools/archcheck/make_tiny_deepseek_noqlora.py` plus lab `arch-deepseekv2-noqlora-tiny`.
  - Real models verified so far: Qwen2.5 7B, 14B, 32B and 72B; GLM-4.7-Flash; DeepSeek-V2-Lite.
  - Next: GLM-4.5-Air (download running), then GLM-5.
  - Perf note: verifier kernel "assemble" takes 256 s for DeepSeek-V2-Lite. That is client preparation, not per
    token; look at it later.
- **2026-11-22 02:40: GLM-5.3 path and memory.**
  - `zai-org/GLM-5.3` is published: glm_moe_dsa, FP8 e4m3 128×128, 78 layers, 256 + 1 experts, rope θ 8e6,
    756 GB. That is exactly the supported architecture. `zai-org/GLM-5.3-Flash` is a different architecture
    (`glm5_next`: hybrid linear attention, hyper-connections) and is not supported.
  - **Disk:** GLM-5.3 needs 756 GB to download plus a ≈1.5 TB unfused kernel. About 2.3 TB is free after GLM-4.5-Air,
    which is too tight: ask the user before deleting older models or kernels.
  - **Registration RAM, done:**
    - MoE MLPs are quantised in row chunks from the per-expert tensors (`model::canonical_rows`, `ss`
      `lean_mlp`; `LATENT0_REGISTER_WHOLE_LAYERS=1` restores the old path).
    - Byte-identical: the same signed digests on the tiny GLM4-MoE, GLM-5.3, DeepSeek-V2 and Qwen3-MoE models.
    - The estimate is updated.
  - **Registration RAM, still open for GLM-5.3:** one layer's *quantised* gate|up is 12.9 GB. `register_stream`
    takes whole layers, digests whole tensors and copies row blocks into Parts, so peak is about 2 × 19 GB.
    - Needed: a streaming registry API (rows in → shards written, tensor and quantisation digests incremental).
    - The digests must stay byte-identical for existing models.
- **2026-11-22 03:30: GLM-5.3 readiness.**
  - Done today:
    - chunked MoE registration (byte-identical);
    - matrix-by-matrix registry with incremental digests (byte-identical on 9 configurations);
    - FP8 MLA expansions kept in FP8 on the client (exact);
    - opt-in CDN hardlinks for same-host labs (`LATENT0_CDN_HARDLINK=1`);
    - streamed plaintext reference (routed experts only);
    - wide-row kernel;
    - DSA context guard.
  - **Disk:** GLM-5.3 = 756 GB FP8 download + ≈1.53 TB unfused kernel (dense view: 78 × 3 × 6144 × 526,336 i16).
    With hardlinks that is ≈2.3 TB, about equal to the free space after GLM-4.5-Air. Needs the user's OK to
    delete regenerable older checkpoints and kernels: Qwen2.5 7B/14B/32B/72B ≈ 241 GB checkpoints + ≈260 GB
    kernels, plus the lab shard store.
  - **Expected time on this laptop** (to measure with Air first):
    - registration ≈ 8–10 h;
    - verifier preparation hours (it reads the whole kernel);
    - generation hours per answer (dense view: all 256 experts computed on shares, by design).
  - Background chain bmb04up08: GLM-4.5-Air registration (started 03:00), then lab `real-glm45air`.
- **2026-11-22 05:15: GLM-4.5-Air registered**, unfused, chunked MoE path.
  - 1:13:44 wall, 216.7 GB kernel (estimate 210.4 GB), peak RSS 21.5 GB (mapped pages included).
  - Its lab `real-glm45air` (started 03:27) was **stopped by Claude Code's low-memory reaper**, with the whole
    process tree, while the session was idle. The GLM-5.3 download (`hf download`, ≈4.9 GB RSS) was running in
    parallel with the 12-node stack.
  - Not restarted, pending the user. Next time run the Air lab alone, with no parallel download.
  - The GLM-5.3 download is still running (PID 888190).
- **2026-11-22 04:35: the GLM-5.3 download was stopped at the user's request** (PID 888190 killed).
  - State: 69/141 shards complete (345 GB) in `~/.cache/huggingface/hub/models--zai-org--GLM-5.3`.
  - Resume later with `hf download zai-org/GLM-5.3`: completed shards are kept, and partial `.incomplete` blobs
    may resume.
  - Nothing else is running.
- **2026-11-22 06:00: small cells and no-leak MoE speed-ups (user directive: no routing leak; smaller pieces).**
  - **Cells:** the account API cuts a model that does not fit RAM into pieces × row slices of at most
    `max_cell_bytes` (default 1 GiB). The slices of a piece run on different nodes; nodes hold several cells
    (one slot each); the swap minimum per slot is 256 MiB.
    - DeepSeek-V2-Lite, 4 slots per node: 4 × 4 cells per party, ≈2 GB each, instead of one 8 GB piece per
      node.
    - One-laptop caveat: all simulated nodes share 5.6 cores, so parallel slices plus 4× the messages ran slower
      here (359 s vs 244 s, old kernel). Separate machines are needed to measure the parallel gain.
  - **Verifier kernel streaming 4.6× faster:** 232.6 s → 50.8 s for 31.9 GB. Tensor digests (single-threaded
    soft SHA-256) are now checked on background threads with no copy; failure still fails the stream (tested).
  - **Kernel column tiles 2.06× end to end on MoE:** DeepSeek-V2-Lite at the same placement, 346 s → 168 s,
    identical, 0 rejected. Microbenchmark at 4 threads: prefill 7.4 → 15.5 G MAC/s.
  - **Next MoE/no-leak ideas:**
    - the kernel is still well below AVX2 peak: integer madd (`_mm256_madd_epi16`) with 15-bit limbs;
    - worker read-ahead of the next op's shards in swap mode;
    - choose layer pieces vs slices per fleet (slices only pay off on separate machines).
- **2026-11-22 07:00: Cloud registry & separate-VM 7B benchmark verified; incremental scale-up path to 30B → 70B → GLM-5.3 / Mistral 4.**
  - **Done (pushed):**
    - `ad89a39` registered `Qwen/Qwen2.5-7B-Instruct#unfused` (`sha256:429e13f421db20448d8b357f6669a78c2c35b97a3c2919c4c44f98637f9643e3`, 906 shards, 14,146.7 MB, uploaded at 658.6 MiB/s) via `scripts/register-model-cloud.py` (`e2-standard-8`, ~$0.05, deleted immediately); updated `models.json`.
    - `259f34e` added pure post-prefill **decode tokens/second (once running)** and `ms/tok` to benchmark summaries.
    - `c957dd3` fixed GCP `c3*`/`c4*` boot disk type (`pd-balanced`, since C3/C4 rejects `pd-ssd`).
    - `353d205` + `21a8542` fixed a real production scheduler bug: API scheduler, API warmer, and client now auto-detect `#fused` vs `#unfused` per model from `aliases.json` with no global `LATENT0_SS_UNFUSED` env toggle.
    - `ba0a312` set `WORKER_SESSIONS=1` on `cpu-4t-8g.env` (and `cpu-8t-32g.env`) because `latent0 contribute` divides `--memory-mib` by `--slots`.
    - `e50a45a` documented automated cloud testing, model registration, aggressive VM cost discipline, and mandatory benchmark reports in `AGENTS.md` and `PLAN.md` (`C2`).
  - **Real multi-VM cloud baseline — `Qwen/Qwen2.5-7B-Instruct` (`bench:qwen2.5-7b-6w`, 6 separate `c3-standard-4` worker VMs + 1 `c3-standard-8` bench VM, `/tmp/bench-qwen7b-6w`):**
    - Placement: `3 shares × 2 pieces [(0, 15), (15, 29)]`, 6.99 GB/worker, **100% resident in RAM** (`VmHWM` peak `7,010.8 MiB`, RSS `6,743–6,910 MiB`, 0 swapping).
    - Tests: `2/2 PASS` (`text-short-next-token` + `text-decode-32`), coherent 32-token output, **11,187 verified receipts, 0 verification failures**.
    - Speed: **`0.287 tok/s` pure decode once running** (`3.488 s/tok` mean, `3.461 s/tok` median, `3.074–3.968 s` range over 31 decode tokens; `108.14s` decode wall); `0.220 tok/s` end-to-end (`145.34s` for `text-decode-32`: `36.97s` prefill + `108.14s` decode); cold worker fetch `112.1s` on test 1 only.
    - Network & cache insight: `3.50 GiB` wire bytes across 3,729 round trips; OS NIC `os_net_rx_bytes` on each worker was `~7.2 GB` total across BOTH tests — proving workers **did** reuse their disk/RAM cache on test 2 (the worker's `fetch.bytes_downloaded` counter is cumulative across jobs rather than per-job!).
    - Cost & cleanup: **`$0.3333`** total; all 7 ephemeral VMs deleted immediately (`gcloud compute instances list` confirmed only `latent0-stable` running).
  - **Next (user direction: incremental cloud scale-up prioritizing reliability, recoverability, multi-node sharding, privacy & verification):**
    1. Build fresh Ubuntu 24.04 release tarball locally via `scripts/build-release-ubuntu24.sh` ($0 cloud cost) containing `HEAD` (auto-detect kernel mode, 4.6× faster verifier streaming, matrix-by-matrix registration, small cells, 2.06× column-tiled kernel).
    2. Register & benchmark **32B** (`Qwen/Qwen2.5-32B-Instruct`, 3 pieces × 3 parties = 9 separate `c3-standard-8` VMs, ~21.7 GiB/worker in RAM) and verify piece-aware sharding + reliability.
    3. Test **multi-VM recoverability** (worker kill / spare replacement & malicious worker rejection on real separate VMs).
    4. Scale incrementally to **72B** (`Qwen/Qwen2.5-72B-Instruct`) → **MoE** (`Qwen3-30B-A3B` / `GLM-4.5-Air`) → frontier targets (**GLM-5.3**, **Mistral 4**), fixing every reliability, disk, memory, or protocol blocker along the way and logging checkpoints.
- **2026-11-22 08:18: `Qwen/Qwen2.5-32B-Instruct` (30B class, 64 GB) registered and verified across 9 separate GCE VMs!**
  - **Done (pushed):**
    - `47796f7` added `scripts/build-release-ubuntu24.sh` (local Docker Ubuntu 24.04 release builder, `$0` cloud cost); built `/tmp/l0-release/latent0-47796f7fef53.tar.gz` (GLIBC 2.39) with streaming registration, 4.6× faster verifier streaming, small cells, 2.06× column-tiled kernel, and automatic per-model `fused`/`unfused` detection.
    - `69d2c0e` right-sized streaming registrar VMs (`e2-standard-16`, `$0.59/hr` up to 160 GiB) and added direct in-region `gcloud storage cp -I` shard staging on the bench VM.
    - `25af86c` registered `Qwen/Qwen2.5-32B-Instruct#unfused` (`sha256:7e6030c0945cab818d05cb754783471ef42a15bda20fc1b7b27ea6b9f02338c1`, 257 tensors, 3,933 shards, 63,987.6 MB, uploaded at **1.0 GiB/s**, registrar VM `e2-standard-16` deleted immediately, ~$0.28); updated `models.json`.
  - **Real multi-VM cloud baseline — `Qwen/Qwen2.5-32B-Instruct` (`bench:qwen2.5-32b-9w`, 9 separate `c3-standard-8` worker VMs + 1 `c3-standard-8` bench VM, `/tmp/bench-qwen32b-9w`):**
    - Placement: `3 shares × 3 pieces × 1 slices [(0, 22), (22, 44), (44, 65)]`, ~21.46 GB/worker, **100% resident in RAM** (`VmHWM` peak `20,840.1 MiB`, RSS `20,207–20,673 MiB`, 0 swapping, 0 idle VMs).
    - Tests: `2/2 PASS` (`text-short-next-token` + `text-decode-32`), exact fluent 32-token output, **25,443 verified receipts, 0 verification failures**.
    - Speed: **`0.109 tok/s` pure decode once running** (`9,189.7 ms/tok` mean, `9,200 ms/tok` median, `8.904–9.638 s/tok` tight range over 31 decode tokens; `284.88s` decode wall); `0.082 tok/s` end-to-end (`389.27s` for `text-decode-32`: `103.28s` prefill + `284.88s` decode); cold worker fetch `458.6s` on test 1 only (OS NIC `os_net_rx_bytes` = `21.3–22.4 GB` per worker across BOTH tests, confirming warm cache reuse on test 2).
    - Network & cost: `11.55 GiB` wire bytes across 8,481 round trips; **`$2.4993`** total; all 10 ephemeral VMs deleted immediately (`gcloud compute instances list` confirmed only `latent0-stable` running).
  - **Key scaling learnings for 72B / MoE / GLM-5.3:**
    1. **Idle worker cost during bench VM prep (~$1.10 on 32B, ~$3.50+ on 72B):** all 9 worker VMs sat idle for ~17.5 min while the bench VM staged 60 GiB shards + 61 GiB HF files + warmed the verifier pool. Fix next: stage shards + warm client on the bench VM *before* provisioning the worker fleet!
    2. **Client HF safetensors download bottleneck:** `load_client_model` downloads all HF safetensors shards (~61 GB on 32B, ~135 GB on 72B, ~756 GB on GLM-5.3!) solely to read ~10–100 MB of 1D RMSNorm weights + embeddings/lm_head. Long-term fix: store client-side norms + embeddings in a dedicated registry bundle (or HTTP Range-fetch only those tensor byte ranges from HF) so end-user clients download ~1–2 GB instead of 60–756 GB!
  - **Next:**
    1. Land bench-VM pre-staging before worker provisioning in `run-cloud-bench.py` + `bench-run-scenario.py` (huge cost savings for 72B+).
    2. Verify real multi-VM **mid-inference worker-kill & spare recovery** (`recovery` gate on separate GCE VMs).
    3. Register and run **70B class (`Qwen/Qwen2.5-72B-Instruct`)** across separate GCE VMs, then continue to MoE (`Qwen3-30B-A3B` / `GLM-4.5-Air`) → `GLM-5.3` / `Mistral 4`.
- **2026-11-22 09:08: Multi-VM recoverability, 24-VM low-memory (<2 GiB) sharding, and 12-VM heterogeneous mixed-capability parallel row-slicing ALL verified on separate GCE VMs!**
  - **Done (pushed):**
    - `4cfcf33` added `--prepare-only` bench VM pre-staging before worker provisioning (eliminating idle worker billing) and wired real S5 mid-inference GCE VM hard-stop (`kill_worker_after_s`).
    - `d6417c3` + `f3d8434` added `low-mem-2g.env` (`2.5 GiB` `e2-standard-2`, `$0.067/hr`), heterogeneous `MIXED_PROFILES` support in `scripts/fleet.sh` + `scripts/run-cloud-bench.py`, `--worker-profile` override, and 3 mixed-tier profiles (`mixed-consumer-7b.env`, `mixed-heavy-small.env`, `mixed-edge-skewed.env`).
  - **Verified cloud gates (0 verification failures, 0 leaked VMs):**
    1. **Mid-inference VM kill recovery (`bench:recovery-smollm2-135m-4w`, `/tmp/bench-recovery-4w`, `$0.0693`):** hard-stopped active worker VM `l0w-...-2` 10s into 32-token decode; fresh separate spare VM took over in `8.70s` (incl. `7.07s` cold shard fetch), `1` retried round, `6,133` verified receipts, `0` failures.
    2. **24-VM low-memory high-fan-out (`bench:qwen2.5-7b-24w`, `low-mem-2g`, `/tmp/bench-qwen7b-24w-lowmem`, `$0.4009`):** `Qwen/Qwen2.5-7B-Instruct` across **24 separate `e2-standard-2` VMs** (`3 shares × 8 pieces`), **`1,939.0 MiB` peak RAM/worker** (<2 GiB!), `0.171 tok/s` (`5,852 ms/tok`) pure decode once running, `11,187` verified receipts, `0` failures.
    3. **12-VM heterogeneous mixed-capability fleet (`bench:qwen2.5-7b-12w`, `mixed-consumer-7b`, `/tmp/bench-qwen7b-12w-mixed`, `$0.3275`):** `Qwen/Qwen2.5-7B-Instruct` across **3× `c3-standard-4` (8 GiB) + 3× `e2-standard-4` (5 GiB) + 6× `e2-standard-2` (2.5 GiB)**; scheduler automatically chose **`3 shares × 1 piece × 4 parallel row slices`**; `8G/5G` nodes stayed resident (`3.8–4.8 GiB`) while `2.5G` nodes streamed cleanly inside `2.63 GiB` peak RAM; `0.191 tok/s` (`5,238 ms/tok`) pure decode, **`44,748` verified receipts, `0` failures**.
  - **In progress:** `Qwen/Qwen2.5-72B-Instruct` registration on ephemeral `e2-standard-16` (`l0reg-1122081918-1267727`, 82% quantized: `117 GB / ~143 GB`, `7,616` shards). Next: run 72B across separate GCE VMs (incl. mixed-tier or 18-worker RAM-resident), then continue to MoE (`Qwen3-30B-A3B` / `GLM-4.5-Air`) → `GLM-5.3` / `Mistral 4`.
- **2026-11-22 10:25: `Qwen/Qwen2.5-72B-Instruct` (70B class, 143 GB) registered and verified across 18 separate GCE VMs (`$2.88`, 0/4,815 failures)! Pivoting to fix Thin Private Client next (user directive).**
  - **Done (pushed):**
    - `64d514e` registered `Qwen/Qwen2.5-72B-Instruct#unfused` (`sha256:46db5c34a05e428f8af2771ec9c60f67bd4c140a6cfdf2c68790dc847a878986`, 8,709 shards, 142.94 GB) on ephemeral `e2-standard-16` (deleted immediately); updated `models.json`.
  - **Real multi-VM cloud baseline — `Qwen/Qwen2.5-72B-Instruct` (`bench:qwen2.5-72b-18w`, 18 separate `c3-standard-8` worker VMs + 1 `c3-standard-8` bench VM, `/tmp/bench-qwen72b-18w`):**
    - Placement: `3 shares × 6 pieces [(0,13),(13,26),(26,40),(40,54),(54,68),(68,81)]`, **100% resident in RAM** (`VmHWM` peak `23,892.4 MiB`, `22,174–23,892 MiB` across all 18 VMs, 0 swapping, 0 idle VMs).
    - Tests: `2/2 PASS` (`text-short-next-token` + `text-decode-4`), coherent output (`"Rain forms when water"`), **`4,815` verified receipts, `0` verification failures**.
    - Speed: **`0.062 tok/s` pure decode once running** (`16,093.3 ms/tok` mean: `[15.978s, 16.040s, 16.262s]` over 3 decode tokens; `48.28s` decode wall); `0.016 tok/s` end-to-end (`text-decode-4`: 4 tok in `253.14s`); TTFT `190,783.3 ms`; cold worker fetch `589.6s` on test 1 only (OS NIC `os_net_rx_bytes` = `23–25 GB`/worker across BOTH tests, confirming warm cache reuse on test 2).
    - Network & cost: `12.37 GiB` wire bytes across `1,605` round trips; **`$2.8756`** total (`--prepare-only` saved `~$4.70`); all 19 ephemeral VMs deleted immediately.
  - **In progress (user directive: fix client resource footprint first before scaling further):**
    - Implementing **Thin Private Client**: (1) coordinator-signed compact client bundle (`config.json`, `tokenizer.json`, `model.safetensors` with *only* client-side tensors: embeddings, 1D RMSNorms, biases, routers, MLA client maps — `~55 MB` on 135M, `~1.1 GB` on 7B, `~2.4 GB` on 72B vs `136 GB` HF download), and (2) zero-disk bounded-prefetch HTTP shard streaming for the client Freivalds verifier (`stream_kernel_for_client`, 0 GB shards stored on client disk, persists only tiny `fvpool`).
    - Next: compile + unit tests + rebuild Ubuntu 24.04 tarball + verify Thin Private Client end to end on 135M → 7B on separate GCE VMs (`e2-standard-4` bench VM, 0 HF cache, 0 local shards), then continue scaling to MoE (`Qwen3-30B-A3B` / `GLM-4.5-Air`) → `GLM-5.3` / `Mistral 4`.
- **2026-11-22 11:28: Hosted API migration (`https://api.latent0.com` default), Thin Client + Signed `verifier-meta`, decoupled verifier, and distributed Freivalds preprocessing prototype verified!**
  - **Done (pushed):**
    - `3aa8cc2`: Signed thin client bundle (`config.json`, `tokenizer.json`, compact `model.safetensors` with client tensors only), zero-disk bounded-prefetch HTTP shard streaming (`stream_kernel_for_client`), out-of-the-box CLI CDN defaults. Verified on separate GCE VMs: `SmolLM2-135M` (`56.1 MiB` disk, 0 local shards, 0 HF cache, `$0.0281`, PASS 3/3) and `Qwen2.5-7B` (`1.05 GiB` disk vs 28 GB, `$0.2161` vs `$0.3333`, `e2-standard-4` bench VM, 0/11,187 verification failures, PASS 2/2).
    - `dcfb7c6` + `d9d4104`: Migrated default CLI (`run`, `chat`, `do`, `decide`) to hosted `POST /v1/chat/completions` (`https://api.latent0.com`, overridable via `LATENT0_API_URL` / `--api-url`, `--local` preserved); upgraded `services/api` hosted path for `pool:network` elastic/slice scheduling, relay tickets, JSON Schema structured output (`do` tools stay 100% local), multi-model LRU verifier pool, and decoupled remote verifier (`LATENT0_VERIFIER_ADDR` ↔ `latent0 engine serve-client --listen`); added registration-time Ed25519-signed public `verifier-meta` (`0.98 MB` on 135M); built opt-in Shamir-shared distributed Freivalds preprocessing prototype (`crates/latent0-engine/src/dist_fv.rs`) + architecture/security analysis (`docs/HOSTED_VERIFICATION_ARCHITECTURE.md`, incl. multimodal & future image/video/audio generation).
    - Live 3-VM Hosted API cloud verification (`bench:smollm2-135m-3w`, `/tmp/bench-hosted-135m-3w`): CLI ran with **0 local model weights/shards/Freivalds/registry env**, hosted `latent0-api` verified signed thin bundle + signed `0.98 MB` `verifier-meta` + zero-disk HTTP stream, PASS 3/3, warm setup `0.08–0.10s`, TTFT `3,805–6,555 ms` (42% faster via hosted prefix KV reuse), `0.786 tok/s` decode, **`0/7,140` verification failures**, **`$0.0217`**, all 4 VMs deleted.
    - Caught & fixed `spawn_pool_refill` low-water-mark bug from live `api.log` (previously re-streamed the model to refill 1 set after every single request; now batches refills at `<= target/2` for 4×–8× lower verifier bandwidth).
  - **Next:** Rebuild tarball with the low-water-mark refill fix when ready, verify hosted API on 7B + multimodal / MoE (`Qwen3-30B-A3B` / `GLM-4.5-Air`) → `GLM-5.3` / `Mistral 4`, and run `bench:security-smollm2-135m-4w` malicious-worker quarantine gate on separate VMs.
- **2026-11-22 13:41: 6-VM Hosted API `Qwen2.5-7B-Instruct` & 4-VM Malicious Worker Quarantine Security Gate BOTH PASSED on separate GCE VMs; hosted multimodal (`image_url`) + GLM/DeepSeek chat templates shipped!**
  - **Done (pushed):**
    - `efb4a9a`: Low-water-mark `fvpool` background refill (`<= target/2`), eliminating redundant per-request full-model streams (confirmed 0 background re-streams in live `api.log`!).
    - `36105c0`: Wired OpenAI multimodal `image_url` data URLs (up to 8 MiB, no remote URL fetch) + VLM `<image>` formatting + GLM/DeepSeek chat templates into hosted `/v1/chat/completions`, `serve-client`, and default CLI `run --image` / `decide --image`; wired real weight-tamper fault injection & Postgres quarantine assertions for `bench:security-smollm2-135m-4w`.
  - **Live cloud verifications (separate GCE VMs, 0 leaked VMs):**
    1. **6-VM Hosted API `Qwen/Qwen2.5-7B-Instruct` (`bench:qwen2.5-7b-6w`, `/tmp/bench-hosted-qwen7b-6w`):** `e2-standard-4` hosted API + 6× `c3-standard-4` workers (`3 × 2 pieces [(0,15),(15,29)]`); CLI had **0 B** local weights/shards/Freivalds; hosted verifier used `1.13 GiB` total (`1.05 GiB` signed bundle + `113 MiB` 8-set `fvpool`, **0 local shards, 0 HF cache**); PASS 2/2, **`0.272 tok/s` (`3,670.5 ms/tok`) pure decode**, warm TTFT `17,741 ms` (63% faster via hosted prefix KV reuse), **`0/11,187` verification failures**, **`$0.2568`**.
    2. **4-VM Malicious Worker Tamper & Quarantine Security Gate (`bench:security-smollm2-135m-4w`, `/tmp/bench-security-135m-4w`):** 4 separate `e2-standard-2` VMs (worker-1 ran `mode=weights`, modifying `w16[0] += 1` while signing valid Ed25519 receipts); Freivalds caught the tampering on **`layer 0 op 0`**, replaced it mid-session with honest spare VM in `16.80s`, **permanently quarantined worker-1 in Postgres (`workers_quarantined: 1`)**, Test 2 ran on the 3 honest VMs in `0.08s` warm setup with `0` failures and exact outputs, **`$0.0231`**.
  - **Next:** Register & verify a multimodal VLM (`HuggingFaceTB/SmolVLM-256M-Instruct`) over the Hosted API (`image_url`) and continue scaling up to MoE (`Qwen3-30B-A3B` / `GLM-4.5-Air`) → `GLM-5.3` / `Mistral 4`.

- **2026-11-22 14:42: Multimodal VLM (`SmolVLM-256M-Instruct`) Hosted API + Decoupled Stateless Gateway (`LATENT0_VERIFIER_ADDR`) Multi-Model LRU Switching PASSED on separate GCE VMs!**
  - **Done (pushed):**
    - `1f442a0`: Fixed per-model `LOCAL_HEAD_ROW_S` in `daemon.rs` (preventing tied/untied LM-head leaks when a multi-model `serve-client --listen` switches models), raised verifier IPC line cap to `16 MiB` (matching 12 MiB HTTP body / 8 MiB image limit), added `<end_of_utterance>` stop token for SmolVLM/Idefics3, cleaned `services/api` compiler warnings, preserved `stable` status in `deploy/update-models-catalog.py`, wired `"image"` modality synthetic PNG into `deploy/bench-run-scenario.py` + `bench:smolvlm-256m-3w`, and added `--decoupled-verifier` (`DECOUPLED_VERIFIER=1` / `LATENT0_VERIFIER_ADDR=127.0.0.1:9090`) + control-plane process RAM probing to `deploy/bench-control-plane.sh` and `scripts/run-cloud-bench.py`.
    - `d329801`: Registered `HuggingFaceTB/SmolVLM-256M-Instruct#fused` to `gs://registry.latent0.com` (`sha256:d9cc7bfb...`, 34 shards / `462.1 MB`, Ed25519-signed `243.9 MB` thin client bundle containing full SigLIP vision tower + connector, Ed25519-signed `0.98 MB` public `verifier-meta`) and updated `models.json`.
  - **Live cloud verification (`/tmp/bench-vlm-decoupled-3w`, `--decoupled-verifier`, separate GCE VMs, 0 leaked VMs):**
    - **Stateless API gateway proven:** `latent0-api` peaked at **`13.1 MiB` RAM** (`13.1 MiB` RSS); `latent0-coordinator` peaked at **`9.7 MiB` RAM** (`8.9 MiB` RSS); CLI had **`0 B` local weights/shards/Freivalds/HF cache**. Standalone multi-model verifier (`serve-client --listen 127.0.0.1:9090`) peaked at `1,069.2 MiB` (`747.1 MiB` RSS holding both models in LRU) with `0` local shards and `0` HF cache, loading signed `verifier-meta` (`0 shard scan for metadata`) for both models with `0` redundant background streams.
    - **Scenario 1 — `bench:smolvlm-256m-3w` (3× `e2-standard-2`):** PASS 2/2 (`vision-synthetic-grid` + `text-short-next-token`), `0.818 tok/s` (`1,221.8 ms/tok`) pure decode, `478.3 MiB` max worker RAM, **`0 / 3,336` verification failures**, **`$0.0234`**. On the synthetic PNG (`--image`), streamed: *"The shapes visible in this synthetic test image are a red circle and a blue square"*.
    - **Scenario 2 — `bench:smollm2-135m-3w` (3× `e2-standard-2`, same decoupled verifier without restart):** PASS 3/3, `0.801 tok/s` (`1,248.1 ms/tok`) pure decode, `413.9 MiB` max worker RAM, **`0 / 6,771` verification failures**, **`$0.0323`**.
  - **Next:** Scale up to MoE (`Qwen/Qwen3-30B-A3B` and/or `zai-org/GLM-4.5-Air` — already audited HF tensor schemas, 100% match `is_client_tensor_name`) → frontier targets (`GLM-5.3`, `Mistral 4`).

- **2026-11-22 16:15: First Live Cloud MoE Model (`Qwen/Qwen3-30B-A3B`, 128 experts / top-8) PASSED 2/2 on 9 separate GCE VMs (`$1.0165`)!**
  - **Done (pushed):**
    - `aa3728f`: Fixed `cdn_bytes_downloaded` double-counting across tests in `deploy/bench-run-scenario.py` (`max` vs `sum`).
    - `beae850`: Registered `Qwen/Qwen3-30B-A3B#unfused` to `gs://registry.latent0.com` (`sha256:0475ef29...`, `193` tensors, `3,782` shards / `60.46 GB`, **`647.9 MB`** signed thin client bundle vs `56.87 GiB` HF checkpoint — **88× smaller**, **`30.10 MB`** signed public `verifier-meta`, registrar VM deleted); updated `models.json`; added fresh `models.json`/`tests.json` overlay to `bench-control-plane.sh` and pre-warm probe for decoupled `serve-client --listen 127.0.0.1:9090` before provisioning worker VMs (saving `~$0.49` on 30B by completing the `464.7s` shard stream on the single `$0.147/hr` control plane before booting 9× `c3-standard-8`).
  - **Live 9-VM cloud verification (`/tmp/bench-hosted-qwen3-30b-a3b-9w`, `--workers 9 --decoupled-verifier`, 0 leaked VMs):**
    - **Placement:** `3 shares × 3 pieces [(0, 16), (16, 32), (32, 49)]` across 9 separate `c3-standard-8` VMs (`19,918–20,089 MiB` peak RAM/worker, **100% resident in RAM, `0 B` swap**).
    - **Gateway / Verifier / CLI:** CLI **`0 B`** weights/shards/Freivalds; stateless `latent0-api` **`29.7 MiB` peak RAM**; `latent0-coordinator` **`17.4 MiB` peak RAM**; standalone verifier `7,075.3 MiB` peak / `4,679.0 MiB` RSS (`773.09 MiB` disk = `628.82 MiB` bundle + `144.26 MiB` `fvpool`, **0 local shards, 0 HF cache**).
    - **Performance & verification:** PASS 2/2 (`text-short-next-token` -> `"<think>"`, `text-decode-4` -> `"<think>\nOkay,"`), warm setup `1.10s` (down from `443.75s` cold), warm prefill `113.38s` (-45% via `24/39` prefix KV cache), **`0.079 tok/s` (`12,723.0 ms/tok`) pure decode** with Option-B full expert privacy, **`0 / 2,895` verification failures**, **`$1.0165`** total cloud cost.
    - Raised `LATENT0_FV_POOL` default in `deploy/bench-control-plane.sh` from `2` -> `4` so 2-request benchmarks don't trigger a background refill during Request 1 (`verifier.log` showed `2 -> 1 <= target/2`).
  - **Next:** Scale up to **106B MoE (`zai-org/GLM-4.5-Air`)** or test **low-memory / mixed-capability MoE coordination** → frontier targets (**`GLM-5.3`**, **`Mistral 4`**).

- **2026-11-22 19:28: Live `/stats` real-time dashboard deployed to `latent0-stable`, Stage 1+2 verifier preprocessing completed, and explicit scheduler-managed shard residency lifecycle implemented.**
  - **Done (pushed):**
    - `eeb4cf4` + `87cba1b`: Built real-time `/stats` dashboard merging `/network` (with `/network -> /stats` redirect and navbar links updated), tracking live **tokens/s**, **input tokens**, **output tokens**, top-level **model filter**, per-model breakdown, and an auto-scaling single-screen GitHub-contribution-style worker activity grid (`newly_connected`, `load`, `process`, `unload`, `idle`, `invalid`, `offline`, loaded model & shard range) over multiplexed SSE (`summary`, `workers`, `metrics`) with salted opaque slot IDs (`w-<8hex>`) and zero PII. Added migration `0023_network_model_tokens.sql`.
    - **Manual production deploy to `latent0-stable`:** Built Ubuntu 24.04 (GLIBC 2.39) tarball and deployed via `deploy/deploy-on-vm.sh` (with pre-migration DB backup + `LATENT0_REGISTRY_BUCKET=gs://registry.latent0.com`); verified `https://latent0.com/stats`, `https://api.latent0.com/health`, `/v1/network/metrics`, and `/v1/network/workers`.
    - `3373bde` + `6aa0474`: Completed Stage 1 + Stage 2 verifier preprocessing research (`results/verifier_preprocessing_research.md`): Encrypt-then-MAC at-rest protection (`L0FVSET2`) in `fvpool.rs`, default `LATENT0_FV_POOL=16` with configurable low-water trigger and multi-core background refill (`LATENT0_FV_REFILL_THREADS`), shared L1-blocked `QMatrix::rt_mul_batch` in `latent0-kernel`, `VWorker::preprocess_fv_tensor`, seed-compressed batched `dist_fv` verified bit-identical on real `SmolLM2-135M` across 4 real `VWorker`s (`0.274s`, `35.7×` less I/O at `N=1`; `238.5×` less I/O on 7B MLP shape) catching real `weights`/`scales` attacks via `CheaterIdentified`.
    - **GPU benchmark findings (stopped per user directive; 0 leaked VMs):** `g2-standard-8` (L4) was stocked out on-demand in `europe-west4-{a,b,c}` and `us-central1-{a,b,c}`; `n1-standard-8` + Tesla T4 provisioned in `europe-west1-{b,c,d}`, uncovered and fixed two real bugs (`latent0-gpu` `--gpu auto` now refuses software `llvmpipe` CPU rasterizers; `bench-worker-start.sh` installs matching `libnvidia-gl-*-server` and fails fast if no hardware GPU binds). Headless GCE T4 lacked Vulkan DRM render device exposure; all ephemeral VMs deleted immediately (confirmed only `latent0-stable` running). Sticking to CPU for routine work; GPU reserved for targeted future checks.
    - **Explicit scheduler-managed shard residency lifecycle (this commit):**
      - `VWorker` (`crates/latent0-worker/src/worker.rs`) and `PartyPool` (`crates/latent0-engine/src/node.rs`) now retain content-addressed shards in RAM across consecutive inference and verification-preparation jobs (never wiping `resident` on job completion/switch/error), enforcing `budget` strictly via LRU `pressure_evictions`, tracking `reloads` vs cold `loads`, and supporting explicit `evict_model`, `evict_shards`, and `invalidate_model_version` commands.
      - Wired `evict` & `invalidate` commands in `apps/cli`, automatic stale-version invalidation + `POST /v1/admin/residency/{evict,invalidate}` in `services/api/src/warmer.rs`, residency heartbeats in `latent0-sdk`, and aggregated anonymized `residency` metrics (`cache_hits`, `ram_hits`, `disk_hits`, `evictions`, `reloads`, `by_model` residency) in `services/api/src/network.rs` + `/stats` UI.
  - **Next:** Refresh `latent0-stable` with the new residency metrics build, then run a real multi-VM CPU cloud test verifying warm cross-job shard retention (`0` reloads / `0` redownloads across back-to-back inference requests and multi-model residency).

- **Desktop contribution app (P6 slice, 2026-11-22):** `c5725c1` adds in-process relay shutdown, live session counts, and Windows support in the shared worker code. `50d667d` adds the GPUI [desktop contributor](apps/desktop/README.md) with browser device login, scoped token overrides, a local weekly schedule, and tray activity. The broader P6 gate remains open.
  - **Linux:** `cargo build --locked --release --manifest-path apps/desktop/Cargo.toml` and `cargo test --locked --release --manifest-path apps/desktop/Cargo.toml` passed. The Xvfb smoke used a local API fixture for login and tested credential switching, schedule cutoff, tray close/reopen, pause, and quit. A pinned Noise session through the local coordinator changed the tray title and icon frames while active.
  - **Also passed:** `cargo check --locked --manifest-path apps/desktop/Cargo.toml --target x86_64-pc-windows-gnu`, CLI tests, SDK and worker library tests, the two relay shutdown tests, and the engine bandwidth suite.
  - **Next:** Run the [Desktop builds workflow](.github/workflows/desktop.yml) once native runner use is approved. Launch the macOS and Windows builds and check browser login, schedule transitions, window reopening, and Quit on each host.

- **Desktop resource controls (P6 slice):** `865886e` adds saved CPU thread, model shard RAM, and shard cache budgets. Saving changes reconnects an enabled contributor when its schedule allows it. A dedicated CPU pool takes the new thread count on restart, and lowering the cache budget trims old shards before the worker advertises.
  - **Checks:** `cargo test --locked --release --manifest-path apps/desktop/Cargo.toml`, `cargo test --locked --release -p latent0-worker --lib`, and `cargo test --locked --release -p latent0-engine --lib replaced_compute_pool_uses_the_new_thread_count` passed. The Linux GUI smoke verified saving and relaunch with the edited budgets, old relay shutdown, new advertised capacities, and cache eviction. The Windows GNU target passed `cargo check --locked --manifest-path apps/desktop/Cargo.toml --target x86_64-pc-windows-gnu`.
  - **Next:** Build and launch on a Mac with `cargo +1.100.0 run --locked --release --manifest-path apps/desktop/Cargo.toml` to exercise the resource editor there. The broader P6 gate remains open.

- **Speculative decoding by default (`--draft auto`):** `1d0627d` adds `--draft <auto|off|mtp|lookup|MODEL_ID>` and `--draft-k N` to `latent0 run`/`chat` (and `PrivateClient::prepare_with_draft`). Auto tries native MTP, then the catalog-paired draft if cached, then a small self-draft if the target's weights are cached, then zero-weight prompt lookup; it never downloads a neural draft. Adaptive k adds WAN tiers (≥100 ms/round → 8, ≥250 ms → 10) and the first session estimates round cost from its own prefill. The contributor now backs off quietly on relay drops that happen before a session starts; these used to spam "Compute task failed" on the M1 worker. Results in `3bfdc38` / `results/speculative-auto.md`: on the local stack at ~0.25 s/round, self-draft is 12.69 → 1.56 s/tok with byte-identical output and 0 rejected receipts; lookup is only 1.09× on non-copying text.
  - **Checks:** `cargo test --release -p latent0-engine --lib -- spec lookup_draft q8_draft mtp_draft`, `cargo test --release -p latent0-engine --test speculative` (5/5, including the new lookup exactness test), `cargo test --release -p latent0-cli -p latent0-sdk`.
  - **Next:** The user re-profiles on the 3× M1 Max relay (`latent0 run … --draft auto --stats --report`). Not yet done: an independent review, and wiring drafts into the no-token `engine generate` research path.
  - **Review follow-up (`6428193`, `6152920`):** an independent reviewer agent covered `6f549ed..cadebfe`. Fixes made:
    - Acceptance no longer counts proposals cut off by the token budget, so telemetry stops shrinking k.
    - Contributor relay-drop classification, backoff reset and interruptible sleeps.
    - Paired-draft RAM check; `LATENT0_DRAFT_K` parse.
    - Stats: effective width, and tokens per pass including the prefill pass.
    - Explicit `LATENT0_DRAFT_MODEL=off` for benchmark baselines.

    New speed work:
    - Bounded auto-download of small drafts (≤ 1200 MB, HEAD size probe).
    - Persisted client round cost and telemetry (`~/.cache/latent0/client-net.json`).
    - 0.1 s/round prior, so the first run picks fused prefill.
    - Cost-model k for the first session.

    Local WAN stack result: p1 630 → 85 s (7.4×), p2 618 → 99 s (6.3×), output identical, 0 rejected receipts (`results/speculative-auto.md` v2).

    Open (reviewer, not fixed):
    - One draft per process (`OnceLock`): a later `prepare_with_draft` with other options keeps the first draft.
    - Auto MTP can still fetch a large `.l0mtp` (old behaviour).
    - `include_str!` of `models.json` blocks `cargo publish` of the engine crate.
    - Lookup acceptance reveals verbatim copying through the pass count; this should go in the privacy docs.
- 2026-11-25 hosted drafting + speed ceiling (9e58072 and this commit). Following the user's decision, the
  hosted API is now the trust boundary: it sees the prompt, and workers see only shares.
  - `latent0 run`/`chat` default to the hosted API (`--local` / `LATENT0_LOCAL_INFERENCE=1` for on-device).
  - The API's `serve-client` resolves `--draft auto` per target model. The per-model draft map replaces the
    `OnceLock`, which resolves the "one draft per process" open item.
  - The chat API takes `"draft": "auto"|"off"`.
  - Local e2e: hosted 88 s at ~0.25 s/round with 9.6 tokens/pass. Output is identical to off, and the client
    downloaded nothing.
  - On localhost: off 9.4 tok/s, auto 12.1 tok/s, 1.6 ms/round floor.
  - `results/speed-ceiling.md`: 30 tok/s on GLM-5.3 is not reachable with per-layer client-aided rounds
    (needs under 1 ms/round across 160–320 rounds). GLM-5.3 is not registered either.
  - Next, ranked:
    1. co-locate the API and coordinator; regional API instances;
    2. fused MoE;
    3. GLM MTP / tree drafting;
    4. batched worker kernel;
    5. product decision on confidential-computing GPUs for 30 tok/s on large models.
- 2026-11-25 attention on the API + packet review.
  - `docs/PROTOCOL_FLOW.md` is a packet-level review with a mermaid flow chart: bytes and CPU per round, 10
    ranked items, a status table, and the design for precomputed seed-party replies.
  - Built:
    - `LocalAttention`: the hosted client runs QKV/O, workers run the MLP/experts only. Unfused/MoE kernels drop
      from 4 to 2 rounds/layer. Granite MoE test is exact; e2e Qwen2.5-0.5B: 488.9 s → 255.2 s, and 42.8 s
      with draft, identical output (`results/local-attention.md`).
    - No hedge escalation when n = t+1.
    - `recv_at` stamped before receipt verification.
  - Checked: the worker kernel already batches tokens and is f64-FMA bound (~95 µs/token for 1536×576 at 2 threads,
    flat over width 1-16), so the "batched kernel" idea gives nothing on CPU.
  - Next:
    1. precomputed seed replies (worker protocol change; one worker on the critical path);
    2. warm links across requests;
    3. signature-only receipts.
- 2026-11-25 precomputed seed-party replies (on by default for t=2/n=3; `LATENT0_SS_PRECOMPUTE=0` turns it off).
  - Seed workers get their ordinary requests up to 4 rounds early, so rounds wait on the full-share worker only.
  - No worker change. Privacy and verification are unchanged: one slot per worker, per-party Freivalds and a
    receipt on every reply. Mispredict → normal round; failure → off for the session.
  - Test: verified 2-of-3 run gives exact logits; decode 75.8 → 30.3 s with two 300 ms seed workers; a cheating
    seed worker is caught.
  - E2e hosted, 2 distant (150 ms) + 1 near: 310.5 → 83.1 s with byte-identical output, and 99.7 → 31.7 s with
    draft (`results/precompute.md`).
  - Fixed the privacy test's positive control (`party_transcripts_contain_no_plaintext`): the client encodes per
    token, so the test now mirrors that and searches every per-token scale. Green.
  - **Open, pre-existing (red before this session too):** `tests/verified.rs::plain_prefill_in_fused_verified_session`.
    Plain prefill differs from fused by max |dlogit| 0.68 (limit 1e-2); top-1 still matches, but greedy output
    can diverge after a plain prefill. Next: find which plain op loses precision (per-token scale vs per-row
    weight fracs?).
- 2026-11-25 fused-round precision regression found and fixed; precompute follows the nearest worker.
  - Bisected `plain_prefill_in_fused_verified_session` (red since e8ac19f). That commit lowered the default
    activation cap from 28 to 18 bits. Fused rounds carry the raw residual stream, whose outliers made them
    0.69 logits off plaintext; plain rounds were 8.8e-3 off.
  - Now: single-input rounds 20 bits (`LATENT0_SS_ACT_BITS`, 5.7e-3), fused rounds 28 bits
    (`LATENT0_SS_FUSED_ACT_BITS`, 1.0e-2). The test now also asserts both paths are < 2e-2 from plaintext.
  - Precompute changes:
    - the full-share (critical-path) slot goes to the lowest-latency party, chosen while nothing is in flight;
    - the round sequence is learned per model independent of token count and shared across sessions, so
      decode pass 1 (and prefill of later requests) is precomputed too;
    - no prediction across a pass boundary for passes over 32 tokens.
  - Verified test with the near worker at party 1: decode 75.8 s → 15.3 s, exact logits.
- 2026-11-25 setup and precompute follow-ups.
  - Session start connects all worker cells in parallel (TCP/WS, Noise, HELLO). E2e at ~0.25 s/round: setup
    2.37 s → 0.94 s per request.
  - Precompute fixes:
    - Waits until every party has a latency sample. The shared round map made the second request prefetch
      before any measurement, which left a distant worker on the critical path: 304 s instead of 75 s in e2e.
    - Re-picks the nearest party on every top-up (20% hysteresis).
    - Early seed replies are no longer latency samples.
    - The verified test now asserts a second request in the same process is fast as well.
  - All engine suites green: verified 20/20 (first time since e8ac19f), secret_sharing, speculative,
    sharding, remote_workers, framed_sessions, sliced.
  - Note: the sliced suite writes ~3 GB to `$TMPDIR` (tmpfs /tmp is ~16 GB and mostly used by other
    artifacts); run suites with `TMPDIR=target/test-tmp`.
- 2026-11-25 adaptive prefetch depth (8277640).
  - Depth = far/near latency ratio + 2 (≤ 64 rounds, ≤ 256 MB of pending replies).
  - E2e hosted with two workers 150 ms away and one near: 32 tokens in 4.0 s with draft (9.6 tok/s decode,
    TTFT 0.48 s), versus 77.1 s without precompute; byte-identical. Verified test decode 75.8 → 1.6 s.
  - Deployment implication: the round latency is the *nearest* worker's. Put one (untrusted, third-party)
    worker in the API's region; distant volunteers only need throughput. Any two workers still learn nothing.
  - Next:
    - compact reply for the full-share party in precomputed rounds (today full 61-bit; ~50% more bytes on the
      critical-path reply);
    - pipeline HELLO/JOB (1 RTT at setup);
    - signature-only receipts (wire change, needs new workers);
    - scheduler: guarantee one low-latency worker per quorum.
- 2026-11-25 local attention without the full checkpoint (`crates/latent0-engine/src/attn_fetch.rs`).
  - When the target model is not cached, the hosted client range-fetches just the q/k/v/o tensors (safetensors
    header + byte ranges, bf16/f16/f32) instead of the whole model. `LATENT0_LOCAL_ATTENTION_FETCH_MB` caps it
    (default 4096); `LATENT0_LOCAL_ATTENTION=1` fetches at any size; MLA (FP8) models still need the full
    checkpoint and only with `=1`. Always RAM-checked. Public weights only.
  - Test `attn_fetch::tests::range_fetch_equals_full_checkpoint_load` (ignored, network): bit-identical to the
    full-checkpoint load for Qwen2.5-0.5B (88 MB, 8.8 s) and Qwen2.5-7B, 4 files (1644 MB, 43 s; vs 15 GB).
    `LATENT0_ATTN_FETCH_TEST_MODEL` picks the model.
  - Next: e2e hosted run with an uncached unfused (MoE) model to confirm 2 rounds/layer from the fetched
    projections; then the earlier list (compact full-share reply, HELLO/JOB pipelining, signature-only receipts,
    one low-latency worker per quorum).
- 2026-11-25 latency-aware network (user directive: fastest reliable, privacy/security intact, automated recovery,
  decide autonomously). Design: `docs/LATENCY_AWARE_SCHEDULING.md`. Commits 7b382cf, (regional) next, 480b56c,
  a77511e, d6ce9fc.
  - Scheduler: party 0 = anchor (lowest latency, critical path with precompute); seed parties ranked by compute vs
    the anchor's pace (workers under the pace tie → reputation decides, GPUs stay free for big models). Operator
    rule unchanged for every party. Spares nearest-first. Unit tests in `scheduler.rs`.
  - `worker_perf.per_region_net_ms` (reply − compute per measuring region, `LATENT0_API_REGION`); scheduling uses
    region RTT + model compute.
  - Regional API instances: `api_instances` heartbeat (migration 0026), `regions.rs`: defer a hosted task ≤1.5 s
    to a live region with a clearly nearer worker. Needs a regional relay per region to pay off (deployment).
  - Credits: anchor bonus `LATENT0_ANCHOR_BONUS_PCT` (25) out of the same pool; **hosted tasks now settle**
    (`settle_hosted`: charge ≤ balance, other accounts' workers paid by verified replies; before, hosted never
    charged or paid). Exploration claims now really place one probation worker in a seed party (before, newcomers
    never got work once warm preferred workers existed).
  - Engine: precompute pauses and resumes after failures instead of staying off. Verified test with a cheating
    seed worker replaced mid-session: decode 75.7 s → 4.1 s, precomputed 59 → 298 of 310 rounds, exact output.
  - E2E (local, real stack): `e2e-full-stack.sh` green; `e2e-credits.sh` rewritten for the unified CLI and green
    (requester at 0 credits earns 22 via exploration then runs; anchor ≥ seed per reply in 25 settlements).
    Note: the e2e scripts run `./latent0-api` / `./latent0` from the repo root; copy fresh builds there first
    (an earlier "green" run in this session used a stale 03:59 binary).
  - Not done (decision): speed-weighted piece boundaries (no trusted per-byte throughput measure yet).
  - Ops: GitHub Actions blocked by billing since 2026-11-24 evening (all release builds fail at job start).
    Ubuntu 24.04 bundles via `scripts/build-release-ubuntu24.sh`. A leftover e2e stack from a previous session
    (holding the dispatcher lock in local Postgres) was stopped by PID.
  - Next: cloud bench `bench:smollm2-135m-3w` with `--wan-rtt-ms-list 0,150` (near anchor + far seeds) vs
    `--wan-rtt-ms 150`; independent review findings (running); deploy to latent0-stable is the user's call.
- 2026-11-25 latency floor + local layers (user goal: a usable tok/s; optimise indefinitely).
  - Independent investigation `docs/LATENCY_FLOOR.md`: floor ≈ rounds/pass × RTT_nearest / tokens/pass (2L+1
    rounds fused; 2 nonlinear client steps per layer). With a near worker the binding limit for a client that can
    hold the model is its own hardware: the critical-path worker still does a full-size (slower, exact) matmul.
    Network value = capacity, aggregate throughput, models the client cannot hold. Bandwidth is a second floor
    for 72B / private-expert MoE. Precompute only covers t=2/n=3 unsliced parties.
  - Implemented `full::LocalLayers` (f244a7f): client runs the first K dense layers when a local layer is cheaper
    than its 2 rounds (measured, per width bucket, fixed per session). Verified test 62→42→1 rounds, exact.
  - Fixed inverted worker latency (timed_replies): far seed workers looked fastest, the scheduler dropped the
    near worker (B4 runs 27.9 s / 23.5 s). Persisted round sequence: first request after restart 16–21 s → 4.5 s.
  - Local near/far runs (`results/latency_runs/`): 32-token decode 74.2 s (all far) → 6.7–7.8 s (one near).
  - Open: credits e2e had one run where the API's verified client never finished starting (no "ready" line,
    hosted requests waited forever); rerunning. Next: near/far run with local layers; 7B local layers
    (bf16/int8 local kernel to cut memory/time); precompute for sliced parties (72B / MoE).
- 2026-11-25 maximum security only + usable speed (user directive: privacy is non-negotiable, the client is the
  user's device, no trusted hardware, the API computes nothing; TEE client nodes rejected and reverted).
  - Tested and discarded (not committed): plaintext distributed inference (10–100× faster, no privacy).
  - Local-first (`docs/LOCAL_FIRST.md`): a layer costs ms on the device vs 2 RTTs to a worker, so the device runs
    everything it can hold. Models that fit run entirely on the device (no workers, no credits, no API call):
    commits 01a48c8, b0ee49b, 930d35f. Measured, CLI with no API reachable: SmolLM2-135M 85 tok/s (whole command
    1.3 s), Qwen2.5-1.5B 14.5 tok/s (engine ready 2.4 s from the on-disk INT8 cache, 3.4 GB RSS).
  - Larger models: the device holds the first K layers (`LocalLayers`), the rest is secret-shared and verified;
    `results/latency_runs/D-local.json`: workers 30 ms away, 32-token request 27.8 s → 2.15 s.
  - CLI/SDK default = private client on the user's device (6ad5ec4); relay-measured worker RTT for user-side
    scheduling (coordinator ping/pong → `relay_rtt_ms`).
  - Next (models too big for the device): INT8 `LocalLayers` (4× more layers per GB), early-exit draft from the
    device's layers + paired draft, tree speculation, near workers / direct links; research: co-located n=5 MPC
    cluster for nonlinearities (rounds over the user's link once per pass).
- 2026-11-25 network path is the product again (user: "use the network"); local-first and local layers are
  opt-in (`LATENT0_LOCAL_FIRST=1`, `LATENT0_LOCAL_LAYERS=auto`).
  - Per-user latency memory (`user_worker_rtt`, migration 0028): the client reports its measured RTT per worker
    at settlement; the API uses it only for that user's anchor choice.
  - Direct client↔worker links with relay fallback (`--direct-listen/--direct-url`, 2e00e95). Known gap: direct
    listeners are not ticket-gated (compute abuse, not privacy); signed tickets planned.
  - Wider speculation for high-acceptance drafts (`MAX_DRAFT_K` = 48 for the self-draft, cost-model chosen).
  - Local network-path runs: 0 ms 8 tok/s, 5 ms 5.6 tok/s, 30 ms 1.5 tok/s (SmolLM2, `results/latency_runs/`).
  - Tonight: user e2e run; `docs/RUNBOOK_TONIGHT.md`. Next levers: `docs/NETWORK_SPEED_NEXT.md` (tree
    speculation, regional relay ownership, NAT traversal, signed direct-link tickets).
- 2026-11-25 (afternoon) network-path speed + product readiness for the user's e2e run tonight.
  - Ticket-gated direct links (0540b19, merged): Control::Ticket after HELLO, coordinator
    `POST /v1/workers/{id}/verify-ticket`; forged tickets refused (test).
  - Tree speculation (opt-in `LATENT0_TREE_SPEC=1`, 188eade): exact; 3.15 → 3.43 tokens/pass with a
    different-model draft.
  - Background private client (`latent0 client-daemon`, ec28abb): repeat runs 10.9 s → 4.3 s locally.
  - Width cap 48 for the self-draft; note: on this laptop the measured per-row cost (~0.15 s/pass with 3
    workers + client on one CPU) keeps the cost model at k≈6–8; dedicated workers will go wider.
  - Considered and rejected for now: an integer (madd) exact kernel on AVX2 (no gain without VNNI);
    regional relay ownership (registry/relay owner split; needs multi-region deployment to test);
    precompute for n=4 (intricate change in ss.rs; wait for real-run data).
  - Bundles: /tmp/l0-release/latent0-<sha>.tar.gz (final one built from HEAD after the last regression).

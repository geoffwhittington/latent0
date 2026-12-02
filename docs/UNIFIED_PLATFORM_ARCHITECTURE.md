# Latent0 — Unified Distributed Inference Network Architecture

## 1. Existing Architecture Audit

Before implementing the unified platform, the repository consists of:

### Root Workspace (`Cargo.toml`)
- `crates/latent0-field`: Finite-field arithmetic, additive/Shamir secret sharing, compact encodings.
- `crates/latent0-kernel`: Quantized `QMatrix` representation and exact share-multiplication kernels.
- `crates/latent0-client`: Verified secret-sharing client primitives.
- `crates/latent0-proto`: Noise NK transport, relay tickets (`l0t1`), cluster peer routing, byte streams.
- `crates/latent0-registry`: Signed manifests, canonical JSON, SHA-256/BLAKE3 digests, shard slicing/assembly.
- `crates/latent0-verify`: Ed25519 worker identities, signed receipts, share-exposure ledger, HMAC-chained checkpoint ledger.
- `crates/latent0-worker`: Content-addressed shard disk cache, LRU eviction, verified job execution.
- `crates/latent0-engine`: Full secret-sharing tier (`ss.rs`), in-process party host (`node.rs`), shard planner (`shard.rs`), model lifecycle (`models.rs`, `registry.rs`), experiment CLI (`cli.rs`).
- `crates/latent0-sdk`: Client SDK (`Api`, `PrivateClient`, `Contributor`, `Credentials`, `Profile`, `run_prompt`, OpenAI helpers).
- `crates/latent0-gpu`, `crates/latent0-sysinfo`, `crates/latent0-research`: GPU kernels, host resource inspection, research experiments.
- `apps/cli` (`latent0`): Product CLI with in-process private client & contributor host, plus legacy `worker`/`auth`/`api` and `engine` commands. Currently uses interactive device-code `login`/`logout` and saved session profiles.

### Standalone Services & Apps
- `services/api` (`latent0-api`): Axum + PostgreSQL (`sqlx`, migrations `0001`–`0023`) + Redis. Handles accounts, scoped tokens, `worker_groups`, `workers`, `tasks`, `credit_ledger`, `inference_sessions`, `worker_perf`, `network_samples`, `network_counters`, `network_model_counters`, piece-aware scheduler (`scheduler.rs`), warmer (`warmer.rs`), and public telemetry (`network.rs`).
- `services/coordinator` (`latent0-coordinator`): Axum WebSocket relay + worker registry with HRW cluster mode and relay ticket verification.
- `services/web` (`@latent0/web`): React 19 + Vite 6 + React Router 7 SPA served via Express (`index.js`). Currently hosted-only; `/stats` exposes per-slot `slot_id`, hardware, model/shard inspector, transition ticker, and a synthetic "Preview/Simulate" mode.
- `apps/desktop` (`latent0-desktop`): GPUI native tray/window app managing a single `Contributor` worker and device-code login.

### Identified Gaps Against Unified Platform Specification
1. **Unified Local Binary & Runtime**: `latent0` currently requires a remote API/coordinator for `serve`; running `latent0` with no args only prints help. It does not embed the local coordinator, API gateway, pool/credit/model services, registry artifact server, or web frontend.
2. **CLI Authentication**: `latent0 login`/`logout` and saved CLI login sessions exist; must move to environment-variable-driven credentials (`LATENT0_API_TOKEN`, `LATENT0_API_URL`, etc.) with zero interactive terminal login.
3. **Frontend Deployment Context**: No hosted/local/desktop context switch; local mode must hide marketing/Docs/Pricing and open directly to the account/pool dashboard with top-level `Latent0 | Stats | Account`.
4. **Pools & Cross-Pool Authorization**: `worker_groups` are single-owner flat tags without personal pools, team roles, independent cross-pool permission grants (contribute vs use compute vs spend credits), bilateral authorization, or non-transitivity.
5. **Policy-Aware Scheduler**: `scheduler.rs` schedules across own workers + `pool:network` without configurable routing policies (local-only, allowlist, own-first, partner-then-public, fallback rules, spending limits, hybrid billing, or dry-run explanations).
6. **Tokenless Worker Enrollment & Idle-First Contribution**: Workers currently require a user/contribute API token; need cryptographic identity enrollment, open contribution pools by slug (`--pool <slug>`, `--public`), and idle-first resource/preemption policies.
7. **Pool-Scoped Credits**: Credits are currently user-scoped without pool balances, own-worker free execution, idempotent ledger keys, or scoped credit-spending grants with daily/monthly/per-request caps.
8. **Model Management & Registry Serving**: Model catalog (`models.json`), registration jobs, enable/disable/remove lifecycle, and streaming Range-capable registry serving need unification across CLI, local server, and hosted API.
9. **Public Stats Privacy & Pool Stats**: Public `/v1/network/workers` and `/stats` currently expose persistent `slot_id`, GPU/threads/RAM, loaded model/shard, transition ticker, and simulated data. Must strictly enforce **anonymous worker status blocks only** publicly while providing permission-filtered detailed worker views on `/pools/{slug}/stats`.
10. **Desktop Integration**: `apps/desktop` must drive the unified local runtime and reuse the same shared frontend & management APIs.

---

## 2. Target Architecture

```text
+-----------------------------------------------------------------------------+
|                         Shared Frontend (services/web)                      |
|  DeploymentContext: hosted | local | desktop  (from backend /v1/context)    |
|  - Hosted: Landing, Stats (anon blocks), Models, Docs, Pricing, Dashboard   |
|  - Local/Desktop: Stats, Account (Pool Dashboard, Pools, Workers, Models,   |
|                   Credits, Tokens, Policies, Runtime Controls)              |
+-------------------------------------+---------------------------------------+
                                      | HTTP / SSE / WS
        +-----------------------------+-----------------------------+
        |                                                           |
        v                                                           v
+-------------------------------+                     +-------------------------------+
|  Unified Binary (`latent0`)   |                     | Hosted Services (independent) |
|  - CLI (env-var auth only)    |                     | - `latent0-api` (PG + Redis)  |
|  - `latent0` / `latent0 serve`|                     | - `latent0-coordinator` (WS)  |
|    * Embedded Web UI          |                     | - `services/web`              |
|    * Local API Gateway        |                     +---------------+---------------+
|    * Embedded WS Coordinator  |                                     |
|    * Local Registry Server    |                                     |
|    * Eligible Local Worker    |                                     |
|  - `--role coordinator|api`   |                                     |
|  - `latent0 worker/contribute`|                                     |
+---------------+---------------+                                     |
                |                                                     |
                +-----------------------+-----------------------------+
                                        |
                                        v
                +-----------------------------------------------+
                |      `crates/latent0-platform` (shared)       |
                |  - pools: personal/team pools, roles, grants  |
                |  - routing: 19-check scheduler, dry-run       |
                |  - enrollment: tokenless Ed25519/Noise, idle  |
                |  - credits: pool ledger, idempotency, grants  |
                |  - models: catalog, jobs, enable/disable, CDN |
                |  - stats: Public/Pool/Admin projections       |
                +-----------------------+-----------------------+
                                        |
                                        v
                +-----------------------------------------------+
                |   Existing Verified Inference Engine (kept)   |
                |  `latent0-engine`, `latent0-field`,           |
                |  `latent0-kernel`, `latent0-verify`,          |
                |  `latent0-worker`, `latent0-registry`,        |
                |  `latent0-proto` (Shamir + Freivalds + Noise) |
                +-----------------------------------------------+
```

## 3. Implementation Plan (14 Phases)
1. **Phase 1 — Repository audit & architecture doc**: This document.
2. **Phase 2 — Shared `crates/latent0-platform` core**: Pools, cross-pool grants, bilateral auth, non-transitivity, routing policy & 19-point scheduler, tokenless worker enrollment & idle-first policy, pool-scoped idempotent credits & spending grants, model registration/lifecycle & Range registry serving, and 3-tier stats projections (anonymous public blocks, permission-filtered pool cards, admin telemetry).
3. **Phase 3–9 — Hosted API (`services/api`) & Migrations (`0024_unified_platform.sql`)**: Additive non-destructive PostgreSQL migration preserving all existing users, tokens, workers, worker_groups, credits, and telemetry; wire `/v1/context`, `/v1/pools/*`, `/v1/models/*`, `/v1/stats/*`, `/v1/workers/enroll`, and enforce strict public stats privacy on `/v1/network/workers` & `/v1/network/stream`.
4. **Phase 10–11 — Unified `latent0` Binary (`apps/cli` + `crates/latent0-sdk`)**: Remove interactive `login`/`logout`, env-var auth, embedded standalone runtime (`latent0` & `latent0 serve` with embedded coordinator, API gateway, registry server, local worker, embedded web frontend), independent roles (`--role coordinator|api`), `latent0 models`, `latent0 pools`, `latent0 status`, `latent0 contribute --public|--pool <slug>`.
5. **Phase 2, 10, 13 — Shared Frontend (`services/web`)**: `DeploymentContext` (hosted/local/desktop), redesigned landing page with animated network routing diagram, public `/models`, `/docs`, `/pricing`, privacy-strict `/stats` with anonymous blocks only, `/pools/:slug/stats` with permission-filtered detailed worker cards/filters/pagination/controls, pool dashboard compact summary, live header network status indicator, model enablement & preparation progress UI, pool permissions & routing & credits UI.
6. **Phase 12 — Desktop Integration (`apps/desktop`)**: Connect desktop app to manage the unified local runtime (`latent0 serve --desktop`), persist idle/public contribution opt-in safely, and open/integrate the shared frontend.
7. **Phase 14 — Packaging & Validation**: Update `.github/workflows/release.yml`, run full local unit & integration test suites covering all journeys and privacy/security invariants (zero cloud benchmarks or paid VMs).

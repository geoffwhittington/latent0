# Phase 27 — Public Technical Preview Launch Plan & Execution Kit

This document operationalizes all six deliverables of **Phase 27 (Public Technical Preview)** once Phase 26 empirical economics and the 24-hour churn soak are signed off.

---

## 1. Open-Source the Compiler and Worker Runtime

- **License:** **GNU Affero General Public License v3.0 (`AGPL-3.0-only`)** ([`LICENSE`](../LICENSE)).
- **Public Crates Included:**
  - **Cryptographic Core & Transport:** `crates/latent0-field`, `crates/latent0-kernel`, `crates/latent0-proto` (pinned `Noise_NK`, authenticated STUN, simultaneous UDP hole punching).
  - **Verified Shards & Worker Runtime:** `crates/latent0-registry`, `crates/latent0-verify`, `crates/latent0-worker`, `crates/latent0-engine`, `crates/latent0-sdk`, `apps/cli`.
  - **Phase 15–17 Compiler & Single-Worker FHE:** `crates/latent0-pkshard`, `crates/latent0-universal`.
  - **Control Plane:** `services/coordinator` (blind relay + authenticated STUN + punch broker).
- **Pre-Public Release Checklist (Human Action Required):**
  1. Run secret scan (`git log -p | grep -E "l0_api_|l0_contrib_|BEGIN PRIVATE KEY|coordinator-ed25519"` — confirm zero secrets in history; rotate any test tokens exposed in chat/logs).
  2. Tag `v0.1.0-preview` via `.github/workflows/release.yml` to publish prebuilt Ubuntu 24.04 x86_64, macOS Apple Silicon (`aarch64-apple-darwin`), and Windows binaries + SHA-256 checksums.
  3. Flip repository visibility (or mirror open-source crates) to public on `github.com/latent0ai/latent0`.

---

## 2. Publish Reproducible Performance & Power Benchmarks

Every benchmark claim in the public preview is backed by deterministic scripts and raw JSON artifacts:

- **Linux x86_64 + Intel RAPL Energy:**
  ```bash
  bash scripts/repro-benchmarks.sh
  ```
  Produces verified protocol tests, real-weight 10–20× activation compression metrics (`results/activation_compression.md`), and physical RAPL `psys` + `package-0` + `dram` power/cost metrics (`docs/PHASE26_EMPIRICAL_ECONOMICS.md`).
- **macOS Apple Silicon (`powermetrics` + Metal):**
  ```bash
  sudo bash scripts/bench-power-mac.sh
  bash scripts/physical-deploy/install-and-bench-mac.sh
  ```
- **NVIDIA CUDA (`nvidia-smi` power + native CUDA kernels) & AMD ROCm:**
  ```bash
  bash scripts/physical-deploy/install-and-bench-nvidia.sh
  bash scripts/physical-deploy/install-and-bench-amd.sh
  ```
- **Archive & Publish:** Upload verified multi-machine runs to `https://runs.latent0.com` via `scripts/upload-run.py` so external developers can inspect `all.csv` and raw per-request JSON reports.

---

## 3. Launch the Public Developer Preview

- **Live Endpoints:** `https://latent0.com` (dashboard + live SSE network view), `https://api.latent0.com` (OpenAI-compatible `/v1/chat/completions` + private client sessions), `https://coord.latent0.com` (blind relay + authenticated STUN UDP/3478), `https://registry.latent0.com` (Ed25519-signed shards for `135M`, `360M`, `1.5B`, `7B`).
- **Pre-Launch Production Hardening (Human Ops Action):**
  1. Upgrade control-plane VM from `e2-small` (`2 GiB`) to `e2-medium` (`4 GiB`) or `c3-standard-4` when opening public signups, and keep `latent0-stable` running 24/7 with automated Postgres backups (`pg_dump` to GCS).
  2. Open GCP VPC firewall rule `udp:3478` to `latent0-stable` (safe now that STUN strictly requires signed `0x8020` Latent0 tickets and silently drops all unauthenticated UDP traffic!).
  3. Set conservative public preview signup grants (`LATENT0_SIGNUP_GRANT_CREDITS=5000`) and per-IP rate limits on `/v1/users`.
  4. Verify `scripts/soak-24h.py --duration-hours 24` completes a full 24-hour continuous churn soak with `0` verification failures and `>= 99%` request completion.

---

## 4. Recruit the First 100 Independent Contributors

Guided directly by our Phase 26 empirical economics (`docs/PHASE26_EMPIRICAL_ECONOMICS.md`), **do not recruit randomly dispersed slow CPUs first**:

- **Target Hardware Mix for the First 100 Nodes:**
  - **40× Apple Silicon Macs (M1/M2/M3/M4, 16–64 GB Unified RAM, residential fiber)** — best performance-per-watt (`~28 W` active, `$0/GB` home fiber).
  - **40× Consumer Desktop GPUs (RTX 3090 / 4090 / 4080, 16–24 GB VRAM, residential fiber)** — unlocks competitive `$0.30–$4.50 / 1M` 7B inference and `$0.01 / 1M` Single-Worker FHE decisions.
  - **20× Bare-Metal Colocation Nodes (Hetzner / OVH in Frankfurt, Helsinki, Ashburn, London)** — `99.5%` uptime anchor nodes that guarantee `< 1 ms` metro `RSS3P` islands even while consumer nodes join and leave!
- **Metro Concentration Strategy:** Target **3–5 core metros first** (e.g. Frankfurt/EU-Central, London, US-East/Ashburn, US-West/SF) so each metro immediately has `>= 15` distinct operators (`>= 5` independent 3-party quorums).
- **Onboarding Funnel:**
  1. One-line install + `latent0 contribute` via [CONTRIBUTING.md](../CONTRIBUTING.md).
  2. Automatic reputation warmup (`probation → active → tier 0`) visible live on `https://latent0.com`.
  3. Anchor bonus (`LATENT0_ANCHOR_BONUS_PCT=25`) automatically rewards low-RTT, high-bandwidth, high-uptime early contributors.

---

## 5. Approach Companies Interested in Federated Private Compute

- **Ideal Early Design-Partner Verticals (where cryptographic privacy beats raw unencrypted token cost):**
  1. **Regulated Healthcare / Clinical Triage & Claims Routing:** Zero PHI leaves hospital/insurer control; `PrivateOrgOnly` pools split shares across 3 distinct internal BUs or partner hospitals.
  2. **Financial Services / Compliance & Fraud Scoring (Laya System One / Reranking):** Single-Worker FHE (`$0.01–$0.05 / 1M` decisions, 1 RTT, post-quantum) runs on existing on-prem servers with `$0` cloud data egress.
  3. **European Sovereign AI & Legal Document Analysis:** Strict EU-jurisdiction placement (`SharedFederation` or `PrivateOrgOnly`) with verifiable Ed25519 receipts & HMAC checkpoint audit logs.
- **Pilot Offer (4-Week Turnkey PoC):**
  - Deploy 3 isolated `latent0 contribute` nodes inside the customer's own VPC/on-prem enclaves (`$0` credit fee on own pool).
  - Run their real prompts/documents through `Qwen2.5-7B-Instruct` or encrypted reranking with full verification logs and zero prompt visibility to any single host or Latent0's control plane.

---

## 6. Independent Cryptographic Security Review (RFP Brief)

Use [`SECURITY.md`](../SECURITY.md) directly as the technical scope annex when engaging an independent audit firm:

- **Recommended Audit Firms:** Trail of Bits, Quarkslab, NCC Group, Cure53, or Least Authority (strong Rust + MPC/FHE/Noise expertise).
- **Estimated Engagement:** 3–4 weeks (2 senior cryptographers/systems engineers), focusing on the 6 modules listed in `SECURITY.md` (`latent0-field`, `latent0-engine/src/{ss.rs,compact_wire.rs}`, `latent0-proto/src/{noise.rs,nat.rs,ticket.rs}`, `latent0-registry`, `latent0-verify`, `services/api/src/{scheduler.rs,credits.rs}`, and `latent0-pkshard`).
- **Mandatory Deliverables:**
  1. Publicly publishable final audit report (hosted at `docs/audits/`).
  2. Verification of all security invariants (zero operator co-location, Freivalds soundness, Noise_NK pinning, authenticated STUN silent drop, Ed25519 shard integrity, credit conservation).
  3. Remediation verification pass for all Critical/High/Medium findings prior to removing the "Technical Preview" banner.

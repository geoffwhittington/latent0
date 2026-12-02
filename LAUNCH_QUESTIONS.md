# Latent0 — Launch Questions, Honest Readiness Audit & HN Playbook

**Date:** 2026-11-30  
**Purpose:** Direct, unvarnished answers to the key pre-launch questions before posting to Hacker News (or any public launch), backed by live checks against `https://api.latent0.com`, `https://latent0.com`, and `https://cdn.latent0.com`.

---

## 1. Direct Answers to Your Pre-Launch Assessment

### Q1. "I would not expect many paying customers immediately."
**Agreed — and we should explicitly avoid optimizing Day 1 for revenue.**
- Nobody buys credits for an unproven distributed inference network on sight.
- New users registering with TOTP 2FA on `https://latent0.com` already receive `10,000` free starter credits (`LATENT0_SIGNUP_GRANT_CREDITS=10000` live on `latent0-stable`), which is enough to run dozens of verified sessions immediately with zero payment friction.
- **Day-1 objective:** get skeptics to run one real private prompt (`latent0 run`) or connect one worker (`latent0 contribute --public`) and see verifiable receipts (`receipts verified N rejected 0`) — not to collect Stripe cards.

---

### Q2. "I would also not assume HN visibility translates into 100 nodes. There's a considerable gap between clicking a link and installing unfamiliar software on your computer."
**Agreed 100%.**
- Typical HN click → CLI install conversion for an unfamiliar Rust binary is roughly **0.2%–1%**. A solid 150-point Show HN thread (~5,000–10,000 visits) realistically yields **10–40 installs** and **4–15 persistent nodes**, not 100.
- We also replaced the hardcoded `100` target on `/stats` with a **dynamic calculation from the actual registered model manifests** (currently **`88` nodes / `700 GiB` RAM** to keep all 5 registered models including 72B warm simultaneously), while making clear that **just 4 independent operators** unlock full verified `t=2, n=4` distributed-Freivalds inference on `135M`, `360M`, and `1.5B`, and **12 nodes** already cover everything up through `7B`.
- **To narrow the install trust gap:**
  1. Show the exact build-from-source path (`git clone` + `cargo build --release -p latent0-cli`) right next to the prebuilt binary — HN readers trust compiling an open repo far more than `curl | sh`.
  2. Publish verifiable `SHA256SUMS.txt` + GitHub Actions build provenance (SLSA / reproducible CI artifact link) so anyone can audit what went into the binary.
  3. Let people inspect live network activity (`/stats`) and try the hosted sandbox **before** installing anything.

---

### Q3. "Even a relatively small HN thread could give you your first independent distributed deployment. That is a stronger validation than another benchmark on your own machines."
**Completely right — this is the single most important milestone.**
- Running 4 accounts on one workstation proves protocol correctness and hardware ceilings, **not** cryptographic operator independence.
- The first time a prompt from User A executes across machines owned by Strangers B, C, D, and E across different ISPs/ASNs — with `0` rejected Freivalds receipts, `0 B` model weights downloaded by User A, and User A's plaintext never leaving their laptop — **that** is the true proof-of-concept milestone.
- We should frame the HN post explicitly around **inviting 4–12 independent engineers to form the first real multi-party verified inference quorum together**, rather than pretending a massive network already exists.

---

### Q4. "Given what we discussed about registering a company only if there is actual interest, I wouldn't change that plan yet."
**Agreed. Keep it pre-incorporation until real external pull appears.**
- Concrete "incorporate when" bar (suggested):
  - **Independent network proof:** `>= 10` genuinely independent third-party nodes staying online across `>= 48h` (distinct ASNs / organizations), executing real verified inference without founder intervention.
  - **Pull signal:** `>= 3` teams or builders explicitly asking to deploy a **private compute pool** (e.g., pooling office Macs/GPUs for internal private inference) OR willing to pre-pay for hosted/federated usage.
- Until then, registering a company adds accounting, tax, and compliance drag with zero upside.

---

### Q5. THE DECISIVE QUESTION:
> *"When you post, will someone be able to install a worker, join the public network and watch a real inference request execute across multiple independent machines, without your involvement?"*

#### Honest Verdict Today (Right Now): **NOT YET — 4 Specific Gaps Must Be Closed First (~Half a Day of Work)**

I audited the live production endpoints (`https://latent0.com`, `https://api.latent0.com`, `https://cdn.latent0.com`) right now. Here is the exact truth:

| # | Live Audit Finding (Checked 2026-11-30) | Impact on an HN Stranger | Exact Fix Required Before Posting |
|---|---|---|---|
| **1** | **Stale CDN release binary (`v0.3.0`, commit `88900390`, Nov 29)** on `https://cdn.latent0.com/releases/v0.3.0/` | Anyone running `install.sh` today gets yesterday's binary **without** the lightweight client (`dist_fv` default, DPF-PIR, remote LM head), without the 4.6×–12.7× speedups (`lazy spare`, `Lookup=0.15`, bounded prefetch), and without GPU/VRAM capability reporting. | Publish `v0.3.1` from current `main` (`a2a4b4f+`) to `cdn.latent0.com`, update `install.sh` + `releases.js` + `SHA256SUMS.txt` + GitHub Releases (`gh release create`). |
| **2** | **No macOS binary (`darwin-arm64`) — `install.sh` exits with `Unsupported OS: Darwin`** | **50–65% of HN readers are on Apple Silicon Macs.** Today they hit an immediate hard error on `curl \| sh` and bounce. | Add a `macos-14` (`aarch64-apple-darwin`) build job to `.github/workflows/release.yml`, publish `latent0-v0.3.1-darwin-arm64.tar.gz` to `cdn.latent0.com`, and add `Darwin/arm64` support to `install.sh` (plus document `xattr -d com.apple.quarantine` if unsigned, or ad-hoc/Developer ID sign). |
| **3** | **Cold-start chicken-and-egg (`0` workers currently online on `api.latent0.com`)** | If 1, 2, or 3 HN strangers connect workers while `0` others are online, they sit idle below the 4-operator `t=2, n=4` quorum and **nothing executes**. | Before posting, line up **3–4 transparently labeled seed nodes** operated by genuinely separate friends/machines across distinct networks (or explicitly run a small `t=1, n=3` / `t=2, n=4` warm seed fleet + clearly disclose *"3 founder/friend seed nodes are online so the very first external contributor immediately joins a live quorum"*). Also run a lightweight automated **public demo heartbeat** (1 small verified prompt every 2–5 minutes while `>= 4` nodes are online) OR let any contributor trigger a live test prompt in 1 command so they *immediately* watch their terminal process verified shares! |
| **4** | **`latent0-stable` is an `e2-small` (`2 vCPU`, `2 GiB RAM`)** | Runs Postgres + Redis + `latent0-api` + `latent0-coordinator` + web + hosted inference daemon on one `2 GiB` VM. An HN front-page spike (200+ concurrent SSE `/stats` tabs + 30 WebSocket workers + hosted chat requests) risks OOMing the control plane mid-launch. | Resize `latent0-stable` to `e2-standard-2` (`2 vCPU / 8 GiB RAM`, ~$0.07/hr ≈ ~$12 for launch week) or `e2-standard-4` (`4 vCPU / 16 GiB RAM`) for launch week, and verify SSE connection limits + Nginx proxy buffers + rate limits on `/v1/auth/register/*` and `/v1/chat/completions`. |

**Once those 4 items are done (and verified by a cold end-to-end rehearsal on a clean Mac + clean Linux VM), the answer to your decisive question becomes an unambiguous YES:**
1. Stranger installs `latent0` (15 MB binary, SHA-256 verified, or `cargo build --release`).
2. Stranger signs up at `https://latent0.com/register` (TOTP 2FA — zero email delivery failures, instant `10,000` free starter credits) and runs `latent0 login` (browser device-code flow) + `latent0 contribute --public` — OR runs `latent0 contribute --public` anonymously in 10 seconds.
3. Their worker automatically enrolls an Ed25519 identity, connects to `wss://coord.latent0.com`, preloads signed shards from `https://registry.latent0.com`, and shows live verified round execution + credit accrual in their terminal (`--verbose` / default live logs) and aggregate status on `https://latent0.com/stats`.
4. Anyone else runs `latent0 run --local --stats "The capital of Finland is"` — downloads `< 3 MB` static artifacts (`0 B` weights), executes `t=2, n=4` distributed Freivalds + 3-party DPF-PIR across the independent machines, and prints exact latency, bytes transferred, receipts verified/rejected, and generated tokens — **zero founder involvement required**.

---

## 2. Real Performance Metrics You Can Honestly Cite on HN

All numbers below are measured on real code with **zero security relaxations** and **`0` rejected receipts** (full reports: [results/e2e_live_benchmarks.md](results/e2e_live_benchmarks.md) and [results/lightweight_client_validation.md](results/lightweight_client_validation.md)).

### Live Production Control Plane (`https://api.latent0.com`, 104 ms Transatlantic RTT, `t=2/n=4` Distributed Freivalds + 3-Party DPF-PIR + Remote LM Head)
- **SmolLM2-135M (Local Private Client):** `2.24 MB` static client download, **`0 B` weight shards downloaded by client**, `15.16 MB` one-time `dist_fv` preprocessing, `192 ms` 3-party DPF-PIR, `0.14 s` prefill, **`7.01 tok/s` (`143 ms/tok`)** decode (`4.6×` faster after live profiling optimizations; `10×` faster than naive transatlantic RTT thanks to seed-party prefetching).
- **SmolLM2-360M (Local Private Client):** `2.24 MB` static download, `0 B` shards, `26.35 MB` `dist_fv` prep, `275 ms` DPF-PIR, `0.30 s` prefill, **`4.07 tok/s` (`246 ms/tok`)** decode.
- **Qwen2.5-1.5B (Local Private Client):** `7.34 MB` static download, `0 B` shards, `328 ms` warm 3-party DPF-PIR over a 151,936-vocab (`466 MB`) embedding table, `0.54 tok/s` even when LRU-streaming a `5.6 GB` model on 4 GiB workers.

### Multi-Scale Hardware Ceiling (`135M` up to `106B` MoE on One 8-Core / 30 GiB Machine)
- **`SmolLM2-135M` (`t=2/n=4`):** `9.75 tok/s` (`103 ms/tok`), `81.9 MB` peak client RSS (`VmHWM`), `4,500 / 0` receipts verified/rejected, 100% exact top-1 match vs native FP32.
- **`SmolLM2-360M` (`t=2/n=4`):** `4.62 tok/s` (`217 ms/tok`), `115.4 MB` client `VmHWM`, `4,800 / 0` receipts.
- **`Qwen2.5-1.5B Q4` (`q4_g32`, `t=2/n=4`):** `2.29 tok/s` (`437 ms/tok`), `146.3 MB` client `VmHWM`, `1.21 GB` worker storage (`3.7×` smaller than `i16`), exact top-1 on first 5 tokens.
- **`Qwen2.5-7B` (`t=2/n=4`, 2 pieces × 4 workers):** `0.36 tok/s`, `235.6 MB` client `VmHWM`, `2,748 / 0` receipts.
- **`Qwen2.5-72B` (`143 GB`, 12 workers × `1.5 GiB` RAM cap) & `GLM-4.5-Air 106B` (`217 GB`, 12 workers × `1.5 GiB` RAM cap):** Both execute end-to-end across 12 sharded workers where **no single worker holds more than `1.5 GiB` in RAM**, producing coherent verified output (`0` rejected receipts), though NVMe-bound at `~0.01 tok/s` when all 12 workers share one 30 GiB workstation.

> **HN credibility rule:** State upfront that the benchmarks above ran on one workstation (and against `api.latent0.com` over a 104 ms transatlantic link), and **explicitly disclaim** that 4 local accounts on one machine do *not* constitute cryptographic operator independence. HN rewards radical honesty and destroys hidden caveats.

---

## 3. Hard HN Questions You *Will* Get Asked (And Honest Answers)

### 1. "Is this crypto / blockchain / another DePIN token?"
**No.** No coin, no blockchain, no wallet, no tokenomics. Just Rust, standard Shamir secret sharing over $\mathbb{F}_{2^{61}-1}$, DPF-PIR, Freivalds verification, Noise-NK encrypted peer links, and plain accounting credits (with 0-credit free execution inside your own private/office compute pool).

### 2. "What is the exact security model? Don't tell me it's 'encrypted AI' if it isn't FHE."
- **Honest answer:** This is **multi-party secret sharing (MPC-style outsourced linear layers), not FHE**.
  - **Privacy:** Activations are Shamir secret-shared at threshold `t=2` across `n=4` independent operators over $\mathbb{F}_{2^{61}-1}$. Embeddings use 3-party collusion-private BGI-15 DPF-PIR. Non-linearities (RMSNorm, RoPE, SiLU, softmax, KV cache, sampling) stay on the user's device. Any coalition of **up to `t` (`<= 2`) colluding operators** learns **information-theoretically zero** about the prompt or activations. If **`t+1` (`>= 3`) operators collude**, they *can* reconstruct activations.
  - **Integrity:** Every linear map is checked with fresh client-random distributed Freivalds (`Pr[cheat] <= 1 / (2^{61}-1)`) plus Ed25519-signed receipts and coordinator-signed per-tensor weight fingerprints (`SHA256(s^T W mod P)`). That catches adaptive cheaters up to `t` colluders AND catches all-worker wrong-weight substitution. It does **not** defeat adaptive `n`-of-`n` collusion forging `W'` to collide with the public fingerprint (for that, pass `--verify-mode centralized`, or future succinct PCS/FRI proofs).
  - **Hosted API vs Local Private Client:** Be 100% explicit — calling `POST https://api.latent0.com/v1/chat/completions` runs the client on our server (so our server sees the prompt, just like OpenAI). Running `latent0 run` / `latent0 serve` locally keeps the prompt strictly on your own machine.

### 3. "How do you prevent Sybil attacks? Four accounts could all be operated by one adversary!"
- **Honest answer:** On the open public network today, **we do not cryptographically solve Sybil resistance yet** — and `/stats` explicitly labels `authenticated_operator_accounts` with *"distinct accounts do not cryptographically prove independent real-world entities"*.
- Today, true trust-domain independence works cleanly in two ways:
  1. **Known-operator / private pools** (e.g., 4 friends, 4 universities, or 4 cloud accounts/regions you control or trust separately).
  2. **Public network defense-in-depth roadmap:** distinct ASN / BGP prefix diversity, hardware/TEE attestation, reputation & stake/tenure gating, and user-selectable pinned operator allowlists.

### 4. "Why should I run an unfamiliar binary on my personal computer? What is the attack surface?"
- Workers **never execute arbitrary code or untrusted models** — they only load SHA-256 verified, Ed25519-signed quantized weight shards from the registry and run fixed matrix-vector multiply kernels (`QMatrix`) inside explicit `--memory-mib`, `--cache-mib`, and `--threads` limits.
- Workers initiate outbound WebSocket/Noise-NK connections (no port-forwarding required; LAN direct mode is opt-in).
- **Pre-launch nice-to-have:** Document how to run `latent0 contribute` inside a minimal unprivileged Docker container (`docker run --read-only --cap-drop=ALL --memory=4g ...`) — a 1-liner Docker worker command **dramatically** increases HN install conversion among security-conscious engineers!

### 5. "Why is it slower than running `llama.cpp` locally?"
- Because every transformer layer takes `2` (fused) or `4` (unfused) network round trips (`~2L+2` RTTs per token) plus finite-field arithmetic and verification.
- On a 1B model that already fits on your laptop, `llama.cpp` will always win on speed (in fact, Latent0's own CLI supports local-first execution!).
- Latent0 exists for two cases local `llama.cpp` cannot solve:
  1. **Models too large for your device (70B–100B+)** without sending plaintext prompts to a single cloud provider.
  2. **Pooling spare RAM/GPUs across a team or community** while mathematically verifying every worker's matmuls.

### 6. "What happens if a worker is flaky, slow, or malicious mid-generation?"
- Every round is checked immediately via Freivalds + Ed25519 receipts.
- Lazy spare dispatch keeps `t+1` active workers running and reserves the spare(s) for hedged straggler rescue or cheater replacement.
- A bad worker is attributed per-party, logged in the local exposure ledger, quarantined in the scheduler, and replaced mid-session with `0` corrupted output tokens.

### 7. "Legal / abuse question: if my machine helps run someone else's private prompt, am I hosting illegal content?"
- Because inputs and outputs are information-theoretically uniform random elements of $\mathbb{F}_{2^{61}-1}$ on every single worker, **no worker ever receives, stores, or generates plaintext prompts or responses** (technically analogous to encrypted transit/routing infrastructure). Still, clearly publish a plain-English Terms of Service / Acceptable Use Policy before scaling public usage.

### 8. "Why does the lightweight client still transfer `15–62 MB` before token 1?"
- Break it down honestly:
  - Static client downloads: **`2.2–7.7 MB`** (`135M–7B`, `< 10 MB` target met).
  - Model weight shards downloaded by client: **`0 B`**.
  - One-time `dist_fv` preprocessing traffic: **`15–62 MB`** (the client exchanges random challenge vectors with workers so it never has to download gigabytes of weights to verify matmuls). In persistent daemon mode, preprocessing sets are pooled and reused across warm sessions (`< 2 s` warm start).

---

## 4. Everything Else You Should Check & Prepare Before Hitting "Submit"

### A. Half-Day Pre-HN Technical Checklist (Highest ROI First)
1. **[Must-have] Cut & publish `v0.3.1` to `cdn.latent0.com` + GitHub Releases** including **`darwin-arm64`** (Apple Silicon), `linux-x86_64`, `linux-arm64`, `windows-x86_64`, and update `install.sh` to support macOS + verify `SHA256SUMS.txt`.
2. **[Must-have] Publish a 1-line Docker worker option** (`ghcr.io/latent0ai/latent0-worker` or `Dockerfile.worker`) with `--cap-drop=ALL --memory=4g` for security-minded HN contributors who won't run a host binary.
3. **[Must-have] Resize `latent0-stable` to `e2-standard-2` (`8 GiB RAM`) or `e2-standard-4` (`16 GiB RAM`)** for launch week + verify Postgres `max_connections`, Nginx `worker_connections` (SSE streams hold connections open!), and rate limits on `/v1/auth/register/*` and `/v1/chat/completions`.
4. **[Must-have] Solve the 0-node cold start:** Have 3–4 real, transparently disclosed seed nodes running across separate hosts before posting, AND test the exact stranger workflow end-to-end on a brand-new machine (`curl | sh` → `latent0 contribute --public` → run a prompt from a second machine → verify the stranger's worker processed rounds & earned credits without you touching anything).
5. **[Must-have] Check public repo polish:** Make sure `README.md` opens with a 30-second explanation, architecture diagram, honest threat model, real benchmark table, and copy-paste quickstart (both "Try a private prompt in 60s" and "Contribute a node in 60s"). Ensure zero internal scratch notes or stale claims ("experiment only" vs current product CLI) confuse readers.
6. **[High-value] Make the first 60 seconds visually rewarding for a new worker:** When someone runs `latent0 contribute --public`, make sure their terminal clearly prints:
   - `"Connected to public network (your node is #N online; warm fleet: X / Y GiB)"`
   - Live log lines whenever a verified inference session uses their worker (`"served 62 verified rounds (0 rejected) · +12 credits earned"`).
7. **[High-value] TOTP recovery note:** Since email is disabled, make sure users on `/register` clearly see a reminder to **save their 32-character Base32 TOTP secret** (loss of authenticator = locked account with no email reset!).

### B. How to Frame the Show HN Post
- **Lead with the engineering novelty + live falsifiable demo, not hype:**
  - Good title angle: *"Show HN: Latent0 – Verified distributed LLM inference over Shamir secret sharing + DPF-PIR (Rust)"*
  - First comment (post immediately after submitting):
    1. What it actually does (and does **not** do — not FHE, not crypto/blockchain, explicit `t=2/n=4` collusion threshold).
    2. What broke and what surprised you while building it (e.g., our earlier orthogonal-transform attack B1/D2 that forced pivoting to secret sharing — **HN LOVES honest failed-experiment stories!**; DPF-PIR physical DRAM benchmarks vs theory; catching WAN prefetch bufferbloat).
    3. Concrete invitation: *"We have 3–4 seed nodes live right now. If you want to help run the first truly independent multi-party verified inference quorum, here's the 60-second CLI/Docker/from-source command and live `/stats` page."*
    4. Ask for specific technical critique (Sybil resistance on public networks, succinct PCS/FRI commitments to eliminate `dist_fv` preprocessing traffic, Q4 fused kernels).

### C. What Success Looks Like 72 Hours After Launch
Don't judge success by upvotes or immediate revenue. Track these 4 concrete signals:
1. **First independent quorum:** Did `>= 4` genuinely independent strangers (distinct ISPs/ASNs) execute real verified inference end-to-end with zero founder intervention?
2. **Retention:** How many third-party nodes are still online 48–72 hours after the HN spike fades?
3. **Private-pool interest:** Did developers/teams ask about running Latent0 across their own Macs/servers/office GPUs? (Historically, self-hosted private pools are often a much faster path to real paying B2B users than a public volunteer marketplace.)
4. **Technical pull:** Quality of GitHub issues, PRs, cryptographic review comments, and inbound developer emails.

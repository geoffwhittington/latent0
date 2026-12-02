<p align="center">
  <img src="services/web/public/brand/latent0-wordmark-primary-transparent.svg" alt="Latent0" height="46" />
</p>

<h3 align="center">Private, verifiable distributed AI inference across ordinary hardware.</h3>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GNU%20AGPLv3-7c3aed.svg" alt="GNU AGPLv3" /></a>
  <a href="https://latent0.com/stats"><img src="https://img.shields.io/badge/network-live%20stats-10b981.svg" alt="Live Stats" /></a>
  <a href="https://latent0.com/try"><img src="https://img.shields.io/badge/sandbox-try%20live-6366f1.svg" alt="Try Live" /></a>
  <a href="https://latent0.com/self-hosted"><img src="https://img.shields.io/badge/guide-self--hosted-0ea5e9.svg" alt="Self-Hosted Guide" /></a>
</p>

<p align="center">
  <a href="https://latent0.com">Website</a> ·
  <a href="https://latent0.com/stats">Live Network</a> ·
  <a href="https://latent0.com/try">Try a Prompt</a> ·
  <a href="https://latent0.com/self-hosted">Self-Hosting</a> ·
  <a href="https://latent0.com/harnesses">Coding Harnesses</a> ·
  <a href="SECURITY.md">Security Model</a>
</p>

---

**Latent0** lets you run LLMs (from `135M` up to `100B+` parameters) across multiple ordinary machines—without any single worker seeing your prompt and without your client downloading gigabytes of model weights—behind a standard OpenAI-compatible API (`/v1/chat/completions`).

- **Lightweight Private Client:** `0 B` local model weights (`2–8 MB` static artifacts for `135M–7B`), 3-party collusion-private **DPF-PIR** remote embeddings, and remote LM head projection.
- **Mathematically Verified Execution:** Outsourced linear layers run under **Shamir secret sharing** (`t=2, n=4` over $\mathbb{F}_{2^{61}-1}$) with fresh client-random **Freivalds checks** (`<= 2^-61` cheat probability), Ed25519-signed worker receipts, and coordinator-signed per-tensor weight fingerprints.
- **Local-First & Zero Lock-In:** Run everything on `127.0.0.1:8080` for free, pool your office/home machines over Noise-NK encrypted LAN, or connect to the public network. Drop-in compatible with **OpenCode, OpenAI Codex CLI, Pi, Claude Code, Aider, Cline, Continue, Cursor**, and any OpenAI SDK.

<p align="center">
  <img src="docs/screenshots/home.png" alt="Latent0 Landing Page" width="960" />
</p>

---

## Screenshots

| Local Self-Hosted Dashboard (`127.0.0.1:8080`) | Public Network Telemetry & Live Prompt Tester (`/stats`) |
|---|---|
| ![Local Dashboard](docs/screenshots/local-dashboard.png) | ![Public Network Stats](docs/screenshots/public-stats.png) |

| AI Coding Harnesses (`/harnesses`) | Self-Hosting Guide (`/self-hosted`) |
|---|---|
| ![Coding Harnesses](docs/screenshots/harnesses.png) | ![Self-Hosted Guide](docs/screenshots/self-hosted.png) |

---

## Run Locally From Source (Cargo)

Requires **Rust (stable)** and **Node.js 20+** (to compile the embedded web UI).

```bash
git clone https://github.com/latent0ai/latent0.git
cd latent0

# 1. Build the embedded web dashboard
(cd services/web && npm ci && npm run build)

# 2. Compile the unified latent0 binary
cargo build --release -p latent0-cli

# 3. Start the local server, dashboard, and OpenAI-compatible API
./target/release/latent0
```

You can also compile and launch in one step with `cargo run`:

```bash
cargo run --release -p latent0-cli -- --help
cargo run --release -p latent0-cli -- serve --bind 127.0.0.1:8080
```

Running `latent0` starts the complete local runtime on loopback:

```text
Dashboard: http://127.0.0.1:8080
API:       http://127.0.0.1:8080/v1
Pool:      personal (0 credits spent on your own hardware)
```

- **Local-first by default:** binds only to `127.0.0.1`, never joins the public network automatically, and never downloads models until you enable one.

### Quick OpenAI-Compatible Smoke Test

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "HuggingFaceTB/SmolLM2-135M-Instruct",
    "messages": [{"role": "user", "content": "What is the capital of Finland?"}],
    "max_tokens": 48,
    "temperature": 0
  }'
```

---

## Common Commands

### Private Inference Client (Prompts Never Leave Your Device)

```bash
# Sign in via browser device-code flow (uses TOTP 2FA — no email required)
latent0 login

# Run a verified secret-shared prompt across the network (0 B local weights)
latent0 run --local --stats --model HuggingFaceTB/SmolLM2-135M-Instruct \
  "Explain Shamir secret sharing in two sentences."
```

### Contribute Compute (Public Network or Private Pool)

```bash
# Contribute idle compute to the public network (sign in first to earn credits)
latent0 contribute --public --only-when-idle --memory-mib 8192 --cache-mib 32768

# Or attach a machine to your own private team/home pool
latent0 contribute --api-url http://<LAN_IP>:8080 --key l0_pcontrib_... --memory-mib 8192
```

### Private Office / Home LAN Pool

```bash
# On the controller host
latent0 serve --bind 0.0.0.0:8080
latent0 pools create "Home Lab"
latent0 pools routing home-lab --mode own_first --public-enabled false
latent0 pools token create home-lab --label "Mac-Studio-1"
```

### Self-Host the Full Multi-User Control Plane

See [`https://latent0.com/self-hosted`](https://latent0.com/self-hosted) for the complete guide.

```bash
# Start Postgres 17 + Redis 7
docker compose up -d

# Build standalone API and blind WebSocket/STUN coordinator
cargo build --release --manifest-path services/api/Cargo.toml
cargo build --release --manifest-path services/coordinator/Cargo.toml

# Run coordinator and API (migrations run automatically; TOTP 2FA built in)
./services/coordinator/target/release/latent0-coordinator --bind 0.0.0.0:9000

DATABASE_URL=postgres://latent0:latent0@127.0.0.1:5432/latent0 \
REDIS_URL=redis://127.0.0.1:6379 \
LATENT0_WEB_DIR=./services/web/build \
LATENT0_SIGNUP_GRANT_CREDITS=10000 \
./services/api/target/release/latent0-api --bind 0.0.0.0:8080
```

### Register & Serve Your Own Signed Model Shards

```bash
latent0 engine registry register \
  --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --registry-dir ./.latent0-registry

latent0 serve --role registry --registry-dir ./.latent0-registry --bind 0.0.0.0:8090
```

### Native Desktop Tray App

```bash
(cd services/web && npm ci && npm run build)
cargo build --locked --release --manifest-path apps/desktop/Cargo.toml
./apps/desktop/target/release/latent0-desktop
```

See [`USERGUIDE.md`](USERGUIDE.md) for the complete CLI reference (`latent0 guide`).

---

## Measured Performance Snapshot

Measured with **distributed Freivalds verification (`t=2, n=4`)**, **3-party DPF-PIR remote embeddings**, **remote LM head**, **`0 B` client weight shards**, and **`0` rejected receipts** (8-core x86_64 AVX2 host, 30 GiB RAM):

| Model | Static Client DL | Client Peak RAM | Decode Speed (Local Ceiling) | Live WAN via `api.latent0.com` (104 ms RTT) |
|---|---:|---:|---:|---:|
| `SmolLM2-135M-Instruct` (`i16`) | `2.2 MB` | `81.9 MB` | **`9.75 tok/s`** | **`7.01 tok/s`** |
| `SmolLM2-360M-Instruct` (`i16`) | `2.2 MB` | `115.4 MB` | **`4.62 tok/s`** | **`4.07 tok/s`** |
| `Qwen2.5-1.5B-Instruct` (`q4_g32`) | `7.3 MB` | `146.3 MB` | **`2.29 tok/s`** | — |
| `Qwen2.5-1.5B-Instruct` (`i16`) | `7.6 MB` | `251.1 MB` | **`1.08 tok/s`** | `0.54 tok/s` (LRU) |
| `Qwen2.5-7B-Instruct` (`i16`, 2 pieces) | `8.2 MB` | `235.6 MB` | **`0.36 tok/s`** | — |
| `Qwen2.5-72B` / `GLM-4.5-Air 106B` (12 × 1.5 GiB workers) | `16–77 MB` | `0.7–1.6 GiB` | `0.01 tok/s` (NVMe-bound on 1 box) | — |

Full benchmark reports & raw JSON traces: [`results/e2e_live_benchmarks.md`](results/e2e_live_benchmarks.md) · [`results/lightweight_client_validation.md`](results/lightweight_client_validation.md).

---

## Honest Security Model

### Local Private Client vs. Hosted `/v1` Gateway (Crucial Distinction)

| Execution Mode | Endpoint | Who Sees Plaintext Prompts & Outputs? | Who Sees Secret Shares? |
|---|---|---|---|
| **Local Private Client** (`latent0 run`, local `latent0` server, Desktop) | `http://127.0.0.1:8080/v1` | **Only your device** (end-to-end prompt privacy) | Workers only |
| **Hosted `/v1` Gateway** (`api.latent0.com`, web demo) | `https://api.latent0.com/v1` | **The hosted gateway operator** (just like a standard hosted LLM API; *not* end-to-end private from the gateway) | Workers only |

Use the **Local Private Client** whenever prompt confidentiality from the gateway operator matters.

### What Is Verified (and Under What Assumptions)

- **Secret sharing, not FHE:** Production inference uses threshold Shamir secret sharing (`t=2, n=4` over $\mathbb{F}_P$, $P = 2^{61}-1$). Any coalition of **up to `t` (`<= 2`) colluding operators** learns information-theoretically zero about prompts or activations; **`>= t+1` (`3+`) colluding operators** can reconstruct activations.
- **Outsourced linear projections (Freivalds checks):** Freivalds verifies *only* the outsourced linear matrix-vector multiplications over $\mathbb{F}_P$ (or repeated independent compact `M31`/`M19` challenges). Under the assumptions of **fresh, independently sampled secret client challenges** and exact non-wrapping finite-field arithmetic (`|W_q x_q| < P/2`), a tampered linear reply passes a single check over $\mathbb{F}_P$ with probability at most $1/P \approx 2^{-61}$. Non-linearities (RMSNorm, RoPE, SiLU, softmax, KV cache, sampling) run locally on the client and are not outsourced.
- **Authenticated weight binding:** Consistency alone does not prove workers used the registered weights. Distributed Freivalds (`n >= t+2` independent operators) binds verification to **coordinator-signed per-tensor weight fingerprints `SHA256(s^T W mod P)`**, catching non-adaptive weight substitution even across all `n` workers. Defending against adaptive `n`-of-`n` collusion deliberately forging `W'` to match a public fingerprint requires `--verify-mode centralized` (or future succinct PCS/FRI proofs).
- **Ed25519 receipts establish attribution, not correctness:** Signed receipts cryptographically bind a worker's identity key to `(job_id, round, layer, blake3(payload))` for cheater quarantine and credit settlement. They do **not** by themselves prove the matrix computation was correct—correctness relies on Freivalds verification plus authenticated shard/fingerprint binding.
- **Operator independence:** Distinct accounts on an open public network do not cryptographically prove independent real-world entities. For guaranteed trust-domain separation today, use private or known-operator pools.
- **Historical research baseline:** `crates/latent0-research` (Experiment 1 keyed transforms) is **not** cryptographically secure and is retained only as a documented negative baseline ([`results/REPORT.md`](results/REPORT.md)).

Full threat model & vulnerability reporting: [`SECURITY.md`](SECURITY.md).

---

## Repository Layout

| Path | Description |
|---|---|
| [`apps/cli`](apps/cli) | Unified `latent0` CLI, local server, private client, worker host & embedded dashboard |
| [`apps/desktop`](apps/desktop) | Native system-tray desktop app hosting the local runtime |
| [`crates/latent0-engine`](crates/latent0-engine) | Secret-sharing engine, DPF-PIR, distributed Freivalds, speculative decoding & sharding |
| [`crates/latent0-field`](crates/latent0-field), [`-kernel`](crates/latent0-kernel), [`-proto`](crates/latent0-proto) | Finite-field arithmetic, quantized share kernels, Noise NK & UDP NAT traversal |
| [`crates/latent0-registry`](crates/latent0-registry), [`-verify`](crates/latent0-verify), [`-worker`](crates/latent0-worker), [`-platform`](crates/latent0-platform) | Ed25519-signed manifests, receipt/exposure ledgers, content-addressed cache & pool domain core |
| [`services/api`](services/api), [`services/coordinator`](services/coordinator), [`services/web`](services/web) | Hosted/self-hosted control plane API (TOTP 2FA + Turnstile), blind relay/STUN & React web UI |

---

## Testing & Contributing

```bash
cargo test --release -p latent0-platform -p latent0-cli
cargo test --manifest-path services/api/Cargo.toml --bin latent0-api
cargo test --manifest-path services/coordinator/Cargo.toml
cargo test -p latent0-field -p latent0-kernel -p latent0-proto -p latent0-registry -p latent0-verify -p latent0-worker
(cd services/web && npm run build)
```

Contributions are welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md).

---

## License

Latent0 is free and open-source software licensed under the **GNU Affero General Public License v3.0 (`AGPL-3.0-only`)** — see [`LICENSE`](LICENSE).

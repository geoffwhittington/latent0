# Contributing to Latent0

Thank you for helping build private, verifiable distributed AI inference.

## Ways to Contribute

1. **Run a Contributor Node (First 100 Independent Contributors Program)**
   - Earn verified work credits and help test multi-operator NAT traversal, diverse hardware, and real-world WAN latency.
   - Supported platforms: Linux (x86_64/ARM64), macOS (Apple Silicon M1–M4), NVIDIA CUDA & AMD ROCm GPUs.
   - Quickstart:
     ```bash
     cargo build --release -p latent0-cli
     ./target/release/latent0 contribute \
       --api-url https://api.latent0.com \
       --token "<YOUR_CONTRIBUTOR_TOKEN>" \
       --name "my-node-1" \
       --memory-mib 4096 \
       --cache-mib 16384
     ```
2. **Submit Reproducible Hardware & Power Benchmarks**
   - Run `bash scripts/repro-benchmarks.sh` on Linux/macOS (or the platform kits in `docs/PHYSICAL_TESTING_GUIDE.md` for Apple Metal / NVIDIA CUDA / AMD ROCm) and attach the resulting JSON summary to a PR or GitHub Discussion.
3. **Contribute Code to the Compiler, Engine, or SDK**
   - Core crates:
     - `crates/latent0-field`, `crates/latent0-kernel`, `crates/latent0-proto` — field arithmetic, share matmul, Noise_NK & UDP NAT traversal.
     - `crates/latent0-registry`, `crates/latent0-verify`, `crates/latent0-worker` — signed shard registry, receipt ledger, content-addressed cache.
     - `crates/latent0-engine`, `crates/latent0-sdk`, `apps/cli` — private client, verified worker host, unified `latent0` CLI.
     - `crates/latent0-pkshard`, `crates/latent0-universal` — Phase 15–17 compiler, `L0SHRD04` shards, and Single-Worker FHE runtime.

## Development Workflow

- Run fast unit & protocol checks before opening a PR:
  ```bash
  cargo test --release -p latent0-proto -p latent0-client -p latent0-sdk --lib
  cargo test --release -p latent0-engine --lib
  (cd services/coordinator && cargo test --release)
  (cd services/api && cargo test --release scheduler)
  ```
- Keep `USERGUIDE.md` identical to `latent0 guide` output (enforced by unit tests).
- Never commit private keys (`.latent0/`), API tokens, `.latent0` payloads, or `target/`.
- Never describe `crates/latent0-research` transforms as cryptographically secure; report all security and accuracy benchmarks honestly.
- Every code change must start from a tracked task or ticket. Reference the ticket in the pull request title or body, and keep the link to that task in the code review thread so the change can be traced from task to code and back.
- Do not merge a pull request until it has the required peer review approvals and any required code-owner review.

## Licensing

Latent0 is licensed under the **GNU Affero General Public License v3.0 (`AGPL-3.0-only`)** — see [`LICENSE`](LICENSE). By submitting a pull request or other contribution, you agree that your contribution is licensed under the GNU AGPLv3.

# Security Policy & Independent Cryptographic Audit Scope

## Supported Scope & Honest Security Boundaries

Latent0 separates its **production private-inference runtime** from its **historical research experiments**:

1. **Production Secret-Sharing Tier (`crates/latent0-engine`, `crates/latent0-field`, `crates/latent0-kernel`, `crates/latent0-proto`, `crates/latent0-registry`, `crates/latent0-verify`, `crates/latent0-worker`):**
   - **Local Private Client vs. Hosted `/v1` Gateway (Critical Boundary):** End-to-end prompt privacy holds **only** when running the private client locally (`latent0 run`, `http://127.0.0.1:8080/v1`, or Latent0 Desktop). Calling `https://api.latent0.com/v1/chat/completions` (or the website demo) executes the client **on the hosted gateway**, which therefore sees plaintext prompts and responses just like a conventional hosted API (downstream workers still see only secret shares).
   - **Privacy model:** Honest-majority / threshold Shamir secret sharing (`t=2, n=4` default) over finite prime fields (`P = 2^61 - 1`, compact `M31 = 2^31 - 1` / `M19 = 2^19 - 1`) with strict **operator-distinct quorum isolation** (no operator holds more than one share of a session).
   - **Integrity model (exact scope & assumptions):**
     - *Outsourced linear projections (Freivalds):* Verifies only the outsourced finite-field matrix-vector multiplications. Under **fresh, independently sampled secret client challenges** and exact non-wrapping arithmetic (`|W_q x_q| < P/2`), a tampered linear reply passes a single check over `F_P` with probability `<= 1/P ≈ 2^-61` (`<= 2^-62` with 2× `M31`; `<= 2^-76` with 4× `M19`). Non-linearities (RMSNorm, RoPE, SiLU, softmax, KV cache, sampling) run locally on the client and are not outsourced.
     - *Authenticated weight binding:* Consistency alone does not prove workers used the registered weights. Distributed Freivalds (`n >= t + 2` independent operators) binds checks to SHA-256 content-addressed Ed25519-signed manifests (`coordinator.pub`) and coordinator-signed per-tensor weight fingerprints `SHA256(s^T W mod P)` (catching non-adaptive substitution even across all `n` workers; adaptive `n`-of-`n` collusion requires `--verify-mode centralized` or succinct PCS/FRI proofs).
     - *Signed receipts = attribution, not correctness:* Ed25519-signed worker receipts and HMAC-chained checkpoint ledgers cryptographically bind a worker key to `(job_id, round, layer, blake3(payload))` for cheater attribution, quarantine, and credit settlement. Receipts alone do **not** establish computational correctness.
   - **Private embeddings & remote LM head:** The lightweight client defaults to collusion-private 3-party BGI-15 DPF-PIR remote embedding lookups and remote LM head projection so clients never need model-sized local weight storage (`0 B` local transformer weights).
   - **Transport model:** End-to-end pinned `Noise_NK` encrypted channels over direct TCP/WS, simultaneous UDP NAT hole punching (`UdpFrameTransport`), or blind coordinator WebSocket relay. Coordinator STUN (`UDP/3478`) silently drops all packets lacking a valid signed `0x8020` Latent0 worker/client ticket.
   - **Non-goals / explicit assumptions:** Privacy breaks if `>= t + 1` distinct operators in the same session collude (`3+` for `t=2, n=4`). On an open public network, distinct authenticated operator accounts do not by themselves cryptographically prove independent real-world entities (Sybil resistance requires trusted pools or external operator attestation). Metadata such as model ID, approximate token count, and timing are visible to the API/coordinator.
2. **Single-Worker Confidential FHE Tier (`crates/latent0-pkshard`, `crates/latent0-universal`):**
   - Post-quantum RLWE/RNS-CKKS single-worker encrypted execution (`L0SHRD04` signed 64B-aligned shards, separated from tenant `CustomerEvalKeyBundle`).
3. **Historical Research Prototype (`crates/latent0-research`):**
   - **NOT cryptographically secure** (documented in `results/REPORT.md` as Class B: functional but broken by Gram-matrix attack B1 and circuit-invariant key recovery D2). Retained strictly as a reproducible negative research baseline; never used in production inference.

## Reporting a Vulnerability

Please report security issues privately to **security@latent0.com** (or via GitHub Private Vulnerability Reporting on `latent0ai/latent0`).
- Do **not** open public GitHub issues for unpatched cryptographic, authentication, or sandbox vulnerabilities.
- Include reproduction steps, affected commit SHA, and impact assessment.
- We acknowledge reports within 48 hours and aim to release patches and advisories within 14 days for critical issues.

## Independent Cryptographic Security Review Packet (Phase 27 Audit Scope)

External auditors should scope review across these exact modules and security invariants:

| Audit Area | Primary Files | Core Invariants to Verify |
|---|---|---|
| **1. Finite-Field & Secret Sharing** | `crates/latent0-field/src/`, `crates/latent0-engine/src/ss.rs`, `crates/latent0-engine/src/compact_wire.rs` | Uniform share masking, no wrap-around leakage (`|W_q x_q| < P/2`), seed-PRG domain separation (ChaCha20), Shamir Lagrange reconstruction & compact `(k, c)` bit-bound soundness. |
| **2. Malicious Worker Verification** | `crates/latent0-engine/src/ss.rs`, `crates/latent0-verify/src/`, `crates/latent0-engine/src/fvpool.rs` | Freivalds randomness secrecy & non-reuse, receipt binding to `(job_id, round, layer, blake3_payload_hash, worker_key)`, tamper/replay/equivocation detection & quarantine. |
| **3. Transport, Noise_NK & NAT Traversal** | `crates/latent0-proto/src/{noise.rs,nat.rs,ticket.rs,byte_stream.rs}`, `services/coordinator/src/main.rs` | Static worker public-key pinning (MITM prevention), relay ticket scoping (`worker_id`, `role`, TTL clamp, constant-time HMAC), authenticated-only STUN (`0x8020`, silent drop, rate limit), UDP punch token binding & replay protection. |
| **4. Shard Supply-Chain Integrity** | `crates/latent0-registry/src/`, `crates/latent0-worker/src/cache.rs`, `crates/latent0-engine/src/compact_wire.rs` (`L0SHRD04`) | Canonical JSON signing transcript, Ed25519 domain separation, strict SHA-256 verification before mmap/load, zero execution of unsigned tensors. |
| **5. Multi-Operator Scheduler & Credit Accounting** | `services/api/src/{scheduler.rs,credits.rs,main.rs}` | Strict operator-distinct party assignment (never >1 share per operator on public pool), no RFC1918/loopback direct-endpoint leakage across users, atomic credit reservation/settlement & zero self-minting. |
| **6. Single-Worker FHE & Compiler** | `crates/latent0-pkshard/src/{phase15_single_worker_fhe.rs,phase15_compiler_baking.rs,phase17_whole_model_compiler.rs}` | RLWE parameter security level (`>= 128-bit` PQ), noise budget / rescaling correctness, strict separation of public `L0SHRD04` shards from per-tenant `CustomerEvalKeyBundle`, constant-pattern public-weight-only tile skipping (zero input timing side-channel). |

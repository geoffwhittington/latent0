# Latent0 Phase 4 — Production Public-Key-Bound Distributed Inference Architecture & Specifications

**Status:** Phase 4 Design & Implementation Specification (built from Phase 3 commit `4c787e0`)  
**Scope:** Integration of Track N11 (`PkSealedMpc2P`, `L0PKSH01`/`L0HOP001`/`L0RESP01`) and Track N10 (control-plane-only coordinator + direct P2P worker pipelines) into the production Latent0 workspace (`crates/`, `services/`, `apps/cli`).

---

## 1. Milestone A — Codebase & Integration Audit

### 1.1 Existing Production Components Audited

| Component | Path | Existing Capability | Phase 4 Integration Gap |
|---|---|---|---|
| **Protocol Crate** | `crates/latent0-proto` | Versioned JSON `Control`, `Frame`, Noise NK (`snow`), cluster HRW/tickets | Needs versioned `ExecutionPath`, `StageAssignment`, `TrustDomain`, `SessionReservation`, `RollingWindowLease`, and `ShardArtifactRef` control-plane types |
| **Platform Crate** | `crates/latent0-platform` | Pools, bilateral grants, 19-point routing policy, tokenless worker enrollment, credit ledger, stats projection | Needs `ExecutionPath` planning with strict cross-lane operator/org/trust-domain independence across primary + standby + failover history |
| **Coordinator Service** | `services/coordinator` | Worker registration, heartbeats, cluster HRW ownership, WebSocket relay (`/v1/workers/{id}/session`) | Currently relays Shamir WebSocket frames; must add **strictly control-plane-only** `ExecutionPath` planning, Ed25519 permit signing, artifact inventory tracking, rolling window reservations, replica failover lookup, and receipt accounting with **0 B** inference payload relay |
| **Unified Local Server & API** | `apps/cli/src/server.rs`, `services/api/src/main.rs` | OpenAI `/v1/models`, `/v1/chat/completions`, pools, credits, embedded web UI | `apps/cli/src/server.rs:642` currently returns a **placement-only stub response** (`[latent0 local verified placement...]`). Must wire real distributed autoregressive inference with SSE streaming, session create/status/cancel, usage accounting, and live operational dashboard telemetry |
| **Shard Runtime & Compiler** | `experiments/model-compiler/runtime/src/{pk_shard_compiler,p2p_pipeline}.rs` | Experimental `L0PKSH01` / `L0HOP001` / `L0RESP01`, 4-shard linear projection demo, hand-rolled X25519 | Needs production `crates/latent0-pkshard` + `latent0-shard` binary (`compile`, `execute`, `serve`): separate reusable signed compiled shards from session keys; audited crypto crates (`ring`/`curve25519-dalek`, `chacha20poly1305`, `ed25519-dalek`, `hmac`/`sha2`) validated against RFC 9180; **full protected transformer execution** (embeddings, RMSNorm, RoPE, causal attention + KV cache, Softmax, SwiGLU, LM head) |
| **Existing Shamir Backend** | `crates/latent0-engine` (`ss.rs`, `full.rs`, `node.rs`), `crates/latent0-field` (`F_{2^61-1}`) | Production Shamir `t=2/n=4` + Freivalds verified inference | **Preserved untouched** as an existing supported execution backend and benchmark baseline |

### 1.2 Audited Cryptographic Libraries Available in Workspace `Cargo.lock`

Phase 4 uses established, reviewed cryptographic crates already pinned in `Cargo.lock`:
- **X25519 (RFC 7748):** `curve25519-dalek` (`MontgomeryPoint::mul_clamped`, constant-time, supports deterministic test vectors) + `ring` (`0.17.14`).
- **AEAD (RFC 8439):** `chacha20poly1305` (`0.10.1`, `ChaCha20Poly1305`).
- **KDF / MAC / Hashing:** `hmac` (`0.12.1`) + `sha2` (`0.10.9` / `0.11.1`, RFC 5869 HKDF-SHA256) + `blake3`.
- **Digital Signatures (RFC 8032):** `ed25519-dalek` (`2.2.0`) for artifact signing, coordinator `ExecutionPath` permits, and worker execution receipts.
- **Memory Hygiene:** `zeroize` (`1.x`) for ephemeral keys, session secrets, and one-time masks.

---

## 2. Mandatory Trust Model & Threat Analysis

### 2.1 Trust Boundaries

```mermaid
flowchart LR
    App["Application / OpenAI Client"] -->|HTTPS / SSE| API["Trusted API Gateway<br/>(Tokenize, Share, HPKE Seal/Open,<br/>Reconstruct, Sample, Stream)"]
    API -.->|"Control Plane ONLY<br/>(Plan, Reserve, Renew, Failover, Receipts)<br/>0 B Inference Data"| Coord["Untrusted Coordinator<br/>(Control Plane Only:<br/>No Weights, No Payloads)"]
    Coord -.->|"Signed ExecutionPath Permit"| A1
    Coord -.->|"Signed ExecutionPath Permit"| B1

    subgraph LaneA["MPC Lane A (Trust Domain / Operator Alpha)"]
        A1["Shard A1<br/>Layers 0..k1"] -->|L0HOP002| A2["Shard A2<br/>Layers k1..k2"]
        A2 -->|L0HOP002| A3["Shard A3<br/>Layers k2..L + LM Head"]
    end

    subgraph LaneB["MPC Lane B (Trust Domain / Operator Beta)"]
        B1["Shard B1<br/>Layers 0..k1"] -->|L0HOP002| B2["Shard B2<br/>Layers k1..k2"]
        B2 -->|L0HOP002| B3["Shard B3<br/>Layers k2..L + LM Head"]
    end

    API -->|"L0HOP002 (DPF/Share A)"| A1
    API -->|"L0HOP002 (DPF/Share B)"| B1
    A1 <-->|"Direct P2P 2PC MPC<br/>(Beaver / DCF / Trunc)"| B1
    A2 <-->|"Direct P2P 2PC MPC"| B2
    A3 <-->|"Direct P2P 2PC MPC"| B3
    A3 -->|"L0RESP02 (HPKE to API pk)"| API
    B3 -->|"L0RESP02 (HPKE to API pk)"| API
```

- **Trusted Boundary:** The hosted API Gateway (and its optional dedicated preprocessing dealer). It receives plaintext prompts, applies chat templates, tokenizes, generates secret shares & 2-party DPF keys, seals payloads under worker HPKE public keys, receives terminal `L0RESP02` ciphertexts directly from terminal workers, reconstructs logits, runs sampling, and streams SSE tokens. It does **not** require a GPU or full model weights.
- **Untrusted Control Plane (Coordinator):** Plans routes, enforces pool/credit/trust-domain policies, tracks worker artifact residency and health, signs `ExecutionPath` permits, handles rolling reservations and standby failover, and validates receipts. **Strictly never receives** prompts, tokens, embeddings, activations, shares, KV caches, private keys, intermediate handoffs, or final results (`0 B` inference payload invariant).
- **Untrusted Workers (Independent Operators):** Hold public compiled model shards and execute one MPC share lane (`Lane A` or `Lane B`). No single worker or single operator/trust domain ever receives reconstructable plaintext prompts, tokens, activations, KV caches, or logits.

### 2.2 Honest Security Properties & Explicit Limitations

We explicitly distinguish four separate security properties (never conflating them):

1. **Semi-Honest Confidentiality (Active Default — `PkSealedMpc2P`):**
   - **Assumption:** The two MPC lanes (`Lane A` and `Lane B`) belong to **non-colluding independent operators / trust domains**, and neither colludes across historical failovers for the same session.
   - **Guarantee:** Under non-collusion, every message received by any worker in Lane A (or Lane B) is computationally/information-theoretically indistinguishable from uniform randomness over `Z_{2^64}` (additive secret shares, 2-party DPF keys, Beaver masked openings, uniform-masked exact truncation openings). Public-key encryption (RFC 9180 HPKE) protects **transport confidentiality, sender/recipient binding, and AAD integrity** — it does **not** by itself hide computation from the decrypting worker; **MPC** protects the computation.
   - **Explicit Limitation:** If an adversary compromises or operates **both** Lane A and Lane B (collusion / Sybil attack), all activations and prompt inputs for that session are recoverable. Separate PIDs, containers, or VMs are **never** treated as proof of independent ownership; trust-domain enforcement relies on authenticated operator/organization identity policies, whose limits against Sybil registration are explicitly documented.
2. **Computation Integrity (Malicious Worker Detection):**
   - **Linear Layers:** Verified via **Ring-Sound Freivalds** over `Z_{2^64}` (`64` independent `{0, 1}` checks ⇒ unconditional `<= 2^{-64}` soundness even against MSB zero-divisor attacks; see §6) and/or prime-field `F_{2^61-1}` checks.
   - **Transport & Pipeline Ordering:** Every `L0HOP002` and `L0RESP02` frame uses RFC 9180 HPKE / AEAD with full execution metadata bound as AAD + monotonic sequence numbers + route epochs, rejecting tampering, replay, cross-session injection, wrong-order stages, and unauthorized workers.
   - **Explicit Limitation:** Semi-honest 2PC Beaver triples and DCF nonlinearities do **not** provide full malicious-model zero-knowledge security (e.g., SPDZ MACs on every Beaver gate / authenticated garbling). A malicious worker corrupting a nonlinear Beaver opening can cause an incorrect output (detected if MAC/SPDZ or redundant lane verification is enabled, not prevented by transport AEAD alone). We explicitly distinguish **semi-honest MPC + authenticated transport + linear Freivalds** from full malicious-secure 2PC.
3. **Signed Execution Receipts (Accountability, NOT Mathematical Proof):**
   - Ed25519-signed `ShardReceipt` chains prove which worker identity attested to executing `(session_id, path_id, epoch, stage, token_pos, input_digest, output_digest)` for credit settlement and auditability. A signed receipt is **not** a mathematical proof that the computation was performed honestly.
4. **Availability & Automatic Failover:**
   - Warm standby replicas + encrypted share checkpoints + route epochs allow session recovery without restarting generation while strictly enforcing that no operator accumulates both lanes' shares across failovers.

---

## 3. Autoregressive Inference Sequence Diagram

```mermaid
sequenceDiagram
    participant App as OpenAI Client
    participant API as Trusted API Gateway
    participant Coord as Control-Plane Coordinator
    participant WA as Lane A Workers (A1..As)
    participant WB as Lane B Workers (B1..Bs)

    App->>API: POST /v1/chat/completions (stream=true)
    API->>Coord: POST /v1/paths/plan (model, ctx_budget, window=64, privacy=mpc2p)
    Note over Coord: Checks pools, credits, warm artifacts,<br/>distinct trust domains (Lane A != Lane B)<br/>0 B inference payload
    Coord-->>API: Signed ExecutionPath + RollingWindowLease + Standbys
    API->>WA: SessionInit (Signed ExecutionPath + Session HPKE Bind + Preprocess Quota)
    API->>WB: SessionInit (Signed ExecutionPath + Session HPKE Bind + Preprocess Quota)

    Note over API,WB: Prefill (prompt tokens 0..P-1) & Decode loop (0 coordinator calls per token!)
    loop For each token t in authorized window
        API->>WA: L0HOP002 (HPKE to A1 pk: DPF/Input Share A, seq, pos)
        API->>WB: L0HOP002 (HPKE to B1 pk: DPF/Input Share B, seq, pos)
        WA<<->>WB: Direct P2P 2PC MPC (RMSNorm, Attention+KV, Softmax, SwiGLU)
        WA->>WA: Direct L0HOP002 Stage A1 -> A2 -> ... -> As
        WB->>WB: Direct L0HOP002 Stage B1 -> B2 -> ... -> Bs
        WA->>API: L0RESP02 (HPKE to API pk: Logit Share A)
        WB->>API: L0RESP02 (HPKE to API pk: Logit Share B)
        Note over API: Decrypt L0RESP02, Reconstruct Logits, Sample Token t+1
        API-->>App: SSE data: {"choices":[{"delta":{"content":"..."}}]}
        opt Window approaching renewal threshold (async)
            API->>Coord: POST /v1/paths/{id}/renew (window += 64)
            Coord-->>API: Updated Signed Lease
        end
    end
    API->>Coord: POST /v1/paths/{id}/settle (Signed ShardReceipts)
```

---

## 4. Versioned Specifications

### 4.1 Reusable Signed Compiled Model Shard (`L0PKSH02`)

Replaces Phase 3's `L0PKSH01` by **strictly separating immutable reusable model artifacts from session-specific cryptographic keys**. Rotating API/worker session keys never requires recompiling or re-downloading model weights.

```text
+-------------------------------------------------------------------+
| Magic: b"L0PKSH02" (8 bytes)                                      |
| FormatVersion: u32 LE (= 2)                                       |
| HeaderLen: u32 LE                                                 |
| HeaderJSON (canonical JSON, UTF-8):                               |
|   - artifact_id: "sha256:<hex>" (over payload + canonical meta)   |
|   - model_id: String ("HuggingFaceTB/SmolLM2-135M-Instruct", ...) |
|   - model_arch: { hidden_size, intermediate_size, num_layers,     |
|       num_heads, num_kv_heads, head_dim, vocab_size,              |
|       rms_norm_eps, rope_theta, tie_word_embeddings, qkv_bias }   |
|   - shard_index: u32, total_shards: u32                           |
|   - layer_start: u32, layer_end: u32                              |
|   - has_embedding: bool, has_final_norm: bool, has_lm_head: bool  |
|   - target_abi: "x86_64-linux-avx2" | "x86_64-linux-generic" |    |
|                 "aarch64-linux-neon" | ... (extensible to GPU)    |
|   - quant_format: "q4_g64_z64" | "q8_row_z64"                     |
|   - mpc_protocol: "pk_sealed_mpc2p_z64_v1"                        |
|   - fixed_point_frac_bits: u32 (= 16)                             |
|   - input_contract:  { dim, repr: "z64_additive_share" | "dpf" }  |
|   - output_contract: { dim, repr: "z64_additive_share" }          |
|   - kv_cache_layout: { layers, kv_heads, head_dim, bytes_per_tok }|
|   - preprocessing_req_per_token: { beaver_muls, truncs, dcfs }    |
|   - supported_modes: ["serve", "execute", "speculative"]          |
|   - payload_sha256: [u8; 32]                                      |
|   - publisher_ed25519_pk: [u8; 32]                                |
| Signature: Ed25519 signature (64 bytes) over SHA256(HeaderJSON)   |
| BinaryTensorPayload:                                              |
|   - Quantized Q4_g64 / Q8 weights (row-packed for AVX2),          |
|     exact integer scales (scaled by 2^16), folded RMSNorm gammas, |
|     optional QKV biases (Qwen2.5), RoPE cos/sin tables            |
+-------------------------------------------------------------------+
```

**Invariant:** `L0PKSH02` **never** contains private decryption keys, session public keys, reusable secret masks, or secret shares. It is content-addressed by `artifact_id` (`sha256:...`), resumably downloadable, deduplicated across workers, and verified via Ed25519 signature + `payload_sha256` before mmap/load.

### 4.2 Public-Key Session Binding & `ExecutionPath` Permit (v1)

Issued and Ed25519-signed once by the Coordinator:

```json
{
  "version": 1,
  "path_id": "uuid",
  "session_id": "uuid",
  "model_id": "HuggingFaceTB/SmolLM2-135M-Instruct",
  "model_version": "sha256:...",
  "privacy_mode": "pk_sealed_mpc2p_v1",
  "route_epoch": 1,
  "api_recipient_x25519_pk": "<hex 32B>",
  "api_recipient_endpoint": "127.0.0.1:19100",
  "context_budget": 4096,
  "generation_budget": 512,
  "window_tokens": 64,
  "window_start_pos": 0,
  "window_end_pos": 64,
  "issued_at_unix_ms": 1764000000000,
  "expires_at_unix_ms": 1764000300000,
  "estimated_credits": 0,
  "lanes": [
    {
      "party_id": 0,
      "trust_domains": ["op:alpha"],
      "stages": [
        {
          "stage_index": 0,
          "worker_id": "w-a0",
          "operator_domain": "op:alpha",
          "org_id": "org-alpha",
          "worker_ed25519_pk": "<hex 32B>",
          "worker_x25519_pk": "<hex 32B>",
          "p2p_endpoint": "127.0.0.1:19201",
          "artifact_id": "sha256:...",
          "layer_start": 0,
          "layer_end": 15,
          "permitted_predecessor": "api",
          "permitted_successor": "w-a1",
          "peer_mpc_worker_id": "w-b0",
          "peer_mpc_endpoint": "127.0.0.1:19301",
          "peer_mpc_x25519_pk": "<hex 32B>",
          "standby_replicas": ["w-a0-standby"]
        }
      ]
    }
  ],
  "coordinator_ed25519_pk": "<hex 32B>",
  "coordinator_signature": "<hex 64B>"
}
```

**Trust-Domain Independence Invariant:**
For every session `S` across all route epochs `e = 1, 2, ...`:
`Union_{e}(TrustDomains(Lane A, e)) ∩ Union_{e}(TrustDomains(Lane B, e)) == ∅`
Both at initial planning and during every failover/standby promotion, the coordinator records historical operator/org/trust-domain assignments per `(session_id, party_id)` and refuses any assignment that would expose both lanes' shares to the same operator/org/trust domain over time.

### 4.3 Direct Binary Handoff (`L0HOP002`) & Terminal Response (`L0RESP02`)

Every worker-to-worker handoff (`L0HOP002`) and terminal worker-to-API delivery (`L0RESP02`) uses **RFC 9180 HPKE Base Mode** (`DHKEM(X25519, HKDF-SHA256)`, `HKDF-SHA256`, `ChaCha20Poly1305`):

```text
+-------------------------------------------------------------------+
| Magic: b"L0HOP002" or b"L0RESP02" (8 bytes)                       |
| Version: u16 LE (= 2)                                             |
| Flags: u16 LE (bit 0 = speculative, bit 1 = dpf_embedding_input)  |
| SessionId: [u8; 16] (UUID bytes)                                  |
| PathId: [u8; 16] (UUID bytes)                                     |
| RouteEpoch: u64 LE                                                |
| TokenPos: u32 LE                                                  |
| BatchPos: u32 LE                                                  |
| StageIndex: u16 LE                                                |
| PartyId: u8 (0 = Lane A, 1 = Lane B)                              |
| TensorDType: u8 (1 = Z64AdditiveShare, 2 = DpfKey, 3 = Z64Logits) |
| SourceIdHash: [u8; 16] (truncated SHA256 of sender worker/api id) |
| DestIdHash: [u8; 16] (truncated SHA256 of receiver worker/api id) |
| ArtifactIdHash: [u8; 16]                                          |
| TensorDim0: u32 LE (batch / seq len), TensorDim1: u32 LE (hidden) |
| SequenceNo: u64 LE (strictly monotonic per (session, stage))      |
| HpkeEnc: [u8; 32] (ephemeral X25519 encapsulated public key)      |
| CiphertextLen: u32 LE                                             |
| Ciphertext: [u8; CiphertextLen] (ChaCha20Poly1305 ciphertext+16B) |
+-------------------------------------------------------------------+
AAD = exact raw header bytes [0 .. offset_of(HpkeEnc)] (112 bytes)!
```

**Strict Receiver Validation (before decryption/execution):**
1. Verify magic, version, `session_id`, `path_id`, and `route_epoch == active_epoch`.
2. Verify `source_id_hash == expected_predecessor` and `dest_id_hash == self_id` and `artifact_id_hash == loaded_artifact`.
3. Verify `sequence_no > last_accepted_seq` (rejects replays, duplicates, and out-of-order frames).
4. Verify `token_pos` within authorized rolling window `[window_start, window_end)`.
5. Decrypt via RFC 9180 HPKE `Open(sk_self, HpkeEnc, info="latent0-hop-v2", aad=Header[..112], ct)`. Any 1-bit modification of metadata OR payload causes AEAD authentication failure and immediate rejection.

---

## 5. Complete 2-Party MPC Transformer Protocol Over `Z_{2^64}`

All intermediate activations and KV-cache values are represented as 2-party additive shares `x = x_0 + x_1 (mod 2^64)` with fixed-point fractional scale `S = 2^16 = 65536` (`f = 16`, signed `i64` range `±1.4×10^{14}`, resolution `1.5×10^{-5}`).

### 5.1 Exact Wrap-Free 2PC Fixed-Point Truncation (`trunc_f`)
Given `[x]` with `|x| < 2^{62}`, let `x_pos = x + 2^{62} in [0, 2^{63})`. Using a strictly one-time preprocessed tuple `(r_p, [r >> f]_p, [msb(r)]_p)` where `r` is uniform in `Z_{2^64}`:
1. Parties open `u = (x_pos + r) mod 2^{64}` (1 P2P round; `u` is perfectly uniform in `Z_{2^64}`, leaking 0 bits).
2. Exact wrap bit `W = msb(r) · (1 - msb(u))` (exact integer identity for all `0 <= x_pos < 2^{63}`).
3. Output `[x >> f]_p = p_0·(u >> f) - [r >> f]_p + (1 - msb(u))·[msb(r)]_p·2^{64-f} - p_0·2^{62-f} (mod 2^{64})`.
- **Wrap error probability:** `0.000%` (strictly `<= 1 ULP = 2^{-16}`).
- **Leakage:** `0 bits` (information-theoretic).

### 5.2 Operator-by-Operator Coverage (Zero Plaintext Substitution)

| Operator | 2PC Protocol | Communication Rounds | Accuracy vs FP32 |
|---|---|---|---|
| **Embedding Lookup** | Default: **Worker-side 2-Party DPF** (`EvalFull` on `V` rows → exact additive share `E[tok]`; `0` token ID leakage, `0 MB` API embedding RAM). Optional explicitly configured & measured API-side fallback. | `0` P2P rounds | Exact (`0` error vs quantized `E`) |
| **Linear Projections** (`Q,K,V,O,Gate,Up,Down,LMHead`) | Local exact modular matvec `W_q · x_p mod 2^64` on `Q4_g64`/`Q8` compiled weights + exact `trunc_f` | `0` for matvec + `1` trunc | Exact wrt quantized weights (`Q4`/`Q8`) |
| **RoPE** | Public `cos/sin(pos, freq)` fixed-point 2×2 rotation — 100% linear on secret shares | `0` (fused with Q/K trunc) | `< 3×10^{-5}` |
| **Residual Add** | Local `h_p.wrapping_add(delta_p)` | `0` | Exact (`0` error) |
| **RMSNorm** | 1-round Beaver square `x^2` + local sum + 1-round 32-bucket 2PC DCF (`4^k` scaling) + 3-iter Newton-Raphson `inv_sqrt` + 1-round Beaver scale (RMSNorm `gamma` folded into downstream linear weights at compile time!) | `~7` batched P2P rounds | `< 10^{-5}` relative |
| **Causal Attention (`Q K^T`, `P V`)** | Batched Beaver dot-product against colocated protected KV-cache shares (`K_p`, `V_p`); causal mask enforced publicly via `j <= pos` | `1` round (`Q K^T`) + `1` round (`P V`) | `< 10^{-4}` |
| **Softmax** | Protected max via 2PC DCF tree (`ceil(log2(seq))` rounds, batched across all heads) + range-reduced `exp(z) = 2^{-k}·P_4(r)` via 1-round DCF + 1-round reciprocal (`12`-bucket DCF + 3-iter NR) | `~ceil(log2(seq)) + 6` batched rounds | `< 10^{-4}` |
| **SiLU + SwiGLU** | 16-interval piecewise cubic on `[-8, 8]` (1-round batched 2PC DCF) + Beaver `x^2, x^3` + Beaver `silu(g) * u` | `4` batched P2P rounds | `< 2×10^{-5}` |
| **KV Cache** | Colocated per-shard persistent `Z_{2^64}` secret shares (`SessionState` machine), never transferred per token; encrypted share snapshots for failover | `0` per token | Exact |

### 5.3 Strict One-Time Preprocessing Hygiene
Every session maintains a monotonic `preprocess_cursor: u64` over its pre-allocated/replenished Beaver triples, truncation tuples, and DCF keys. Retries, failed hops, and speculative rollbacks **strictly advance** (never rewind) `preprocess_cursor` and wipe consumed material with `zeroize`.

---

## 6. Mathematical Review: Ring-Sound Freivalds Over `Z_{2^k}`

### 6.1 Why Prime-Field Bounds Fail Over `Z_{2^32}` and `Z_{2^64}`
In Phase 3 Track N11, `freivalds_check_ring32` ran `2` random vector checks `r^T y == (r^T W) x (mod 2^32)` and claimed `2^{-64}` soundness. **This bound is mathematically invalid over `Z_{2^k}`** because `Z_{2^k}` is a ring with zero divisors (`2^m`, `1 <= m < k`), not a field:
- Suppose a malicious worker adds error `e = (2^{k-1}, 0, ..., 0)^T ≠ 0 (mod 2^k)`.
- For any uniform `r in Z_{2^k}^m`, `r^T e = r_0 · 2^{k-1} ≡ 0 (mod 2^k)` whenever `r_0` is even — **probability `1/2`**!
- Thus `2` checks only achieve `1/4` detection failure probability (`75%` detection), NOT `2^{-64}`!

### 6.2 Phase 4 Provably Sound Ring Freivalds (`<= 2^{-64}` Unconditional)
**Theorem:** Let `W in Z_{2^k}^{m × n}`, `x in Z_{2^k}^n`, `y in Z_{2^k}^m` with error `e = y - W x ≠ 0 (mod 2^k)`. Sample `t` independent random binary vectors `r^{(1)}, ..., r^{(t)} ← {0, 1}^m` uniformly. Then:
`Pr[∀ℓ ∈ {1..t}: (r^{(ℓ)})^T y ≡ ((r^{(ℓ)})^T W) x (mod 2^k)] ≤ 2^{-t}`.

**Proof:** Since `e ≠ 0 (mod 2^k)`, there exists at least one coordinate `j` with `e_j ≠ 0 (mod 2^k)`. Condition on any fixed values of `{r_i : i ≠ j}` and let `C = Σ_{i ≠ j} r_i e_i (mod 2^k)`. Then:
- For `r_j = 0`: `r^T e ≡ C (mod 2^k)`.
- For `r_j = 1`: `r^T e ≡ C + e_j (mod 2^k)`.
Since `e_j ≠ 0 (mod 2^k)`, `C ≢ C + e_j (mod 2^k)`, so **at most one** of `r_j ∈ {0, 1}` yields `r^T e ≡ 0 (mod 2^k)`. Hence each independent trial passes with probability `≤ 1/2`, and `t = 64` independent trials achieve soundness error **`≤ 2^{-64}`** unconditionally for every nonzero error `e` in `Z_{2^32}` or `Z_{2^64}` — with **zero multiplications** needed for `r^T W` (pure conditional additions!).

Phase 4 implements this exact `64`-trial binary ring-sound Freivalds verifier AND includes an automated adversarial test demonstrating the `Z_{2^32}` MSB zero-divisor attack against naive 2-check verification vs `100%` detection under ring-sound Freivalds.

---

## 7. Implementation Milestones (B → K)

1. **Milestone B:** `crates/latent0-pkshard` + `latent0-shard` CLI (`compile`, `inspect`, `execute`, `serve`), `L0PKSH02` signed reusable shards (`Q4_g64`/`Q8`), RFC 9180 HPKE verified against official test vectors, ring-sound Freivalds.
2. **Milestone C:** `crates/latent0-proto::execution_path` + `services/coordinator` control-plane-only `ExecutionPath` planner, trust-domain independence across epochs/failovers, rolling window reservations, persistent TCP P2P `L0HOP002`/`L0RESP02` transport.
3. **Milestone D:** Complete 2PC transformer execution (`DPF` embedding, `Q4`/`Q8` linear, RoPE, RMSNorm, causal attention, Softmax, SwiGLU, LM head) generating **real coherent LLM responses** on `SmolLM2-135M-Instruct` matched against plaintext FP32.
4. **Milestone E:** Persistent colocated protected KV cache, `SessionState` machine, zero-reload/zero-coordinator-call token-by-token streaming decode.
5. **Milestone F:** Real `/v1/chat/completions` (streaming SSE + non-streaming), `/v1/sessions` (create/status/cancel), usage accounting, and operational dashboard telemetry in `apps/cli/src/server.rs` (replacing the placement-only stub).
6. **Milestone G:** Async rolling window renewal, cancellation, and live automatic worker failover across all 7 pipeline phases with real recovery timing and trust-domain history enforcement.
7. **Milestone H:** Scale & verify real coherent generation on `SmolLM2-360M`, `Qwen2.5-1.5B-Instruct`, and `Qwen2.5-7B-Instruct`.
8. **Milestone I & J:** Critical-path profiling, round/serialization/batching optimization, and protected speculative decoding with exact sampling + protected KV commit/rollback.
9. **Milestone K:** Full adversarial security test suite, complete local RTT benchmark matrix (`0..100 ms`), Track N11 `42.42 ms` vs full-7B reconciliation, `docs/PHASE4_REPORT.md`, and `gs://runs.latent0.com` archive.

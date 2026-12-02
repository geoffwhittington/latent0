# Latent0 Lightweight Inference Client Architecture

> **Status:** Production Default Design & Cryptographic Audit  
> **Scope:** Client-side O(1)-parameter-independent private verified inference across 135M–100B+ models

## 1. Core Architectural Principle

Inference consumers MUST NOT require downloading, storing, or holding model weights proportional to total model parameter count (`O(P)`). A lightweight device (`< 256 MB` RAM, `< 10 MB` static client artifacts where architecture permits, `< 50 MB` total cold transfer before token 1) must be able to run confidential, verified inference on distributed 100B+ models without any individual worker holding the full model.

### Previous Bottlenecks (Measured on `Qwen/Qwen2.5-7B-Instruct`)

| Client Component | Legacy Default | Share of Cold Transfer | New Lightweight Default |
|---|---:|---:|---:|
| Centralized Freivalds `r^T W` shard stream | `14,146.7 MB` | `81.6%` | **`0 MB` shards** (`~15–20 MB` distributed Freivalds wire) |
| Local `i16` `lm_head` shard fetch | `1,090.0 MB` | `6.3%` | **`0 MB`** (remote verified `lm_head` by default; explicit opt-in) |
| Full `embed_tokens` table in thin bundle | `1,090.7 MB` | `6.3%` | **`0 MB` static** (`~1–2 KB/tok` batched DPF-PIR lookup) |
| Blocking HF paired draft download | `~988.0 MB` | `5.7%` | **`0 MB` blocking** (zero-download lookup/ordinary decode; async bg draft) |
| Static client metadata (`config`, `tokenizer`, 1D norms/biases, signed `verifier-meta`) | `~8.5 MB` | `0.05%` | **`~4–9 MB`** (dense 135M–72B; MoE routers bounded by layer count) |
| **Total cold client transfer before token 1** | **`~17.32 GB`** | `100%` | **`< 30 MB` (7B), `< 50 MB` (72B / 106B MoE)** |

---

## 2. Distributed Freivalds Verification & Security Audit (Items 1 & 2)

### Protocol Overview (`dist_fv.rs` + `ss.rs`)
For every outsourced linear map `W` (`rows × cols`) in the signed manifest, the client needs a single-use random Freivalds pair `(r, v = r^T W mod P)` over `F_P` (`P = 2^61 - 1`):
1. The client samples a fresh OS-seeded challenge `r ∈ F_P^rows` and constructs degree-`t` Shamir shares `r^(j) = R(j+1)` for `j ∈ 0..n` using seed compression (parties `0..t` receive 32-byte ChaCha20 seeds; parties `t..n` receive explicit shares).
2. The client binds a fresh 16-byte random `preprocess_nonce` to `PREPROCESS_FV_CMD` and sends batched tensor challenge shares over Noise NK channels to all `n >= t + 2` workers holding each piece.
3. Each worker computes `v^(j) = (r^(j))^T W mod P` on its manifest-verified resident shards (`QMatrix::rt_mul_batch`) and returns an **Ed25519-signed receipt** over `SHA-256("latent0.fv-preprocess.v1" || job_id || model_digest || execution_plan_digest || party_idx || nonce || blake3(payload))`.
4. The client verifies every worker's Ed25519 signature against its pinned key from `HELLO`, checks that all `n` reply shares lie on a unique degree-`<= t` polynomial `V(x)` via Lagrange syndrome checking, and reconstructs `v = V(0)`.
5. For **sparse MoE models (e.g., 106B `GLM-4.5-Air`)**, the always-active backbone (`qkv`, `o`, dense MLP layers, shared experts, `lm_head`) is preprocessed at session start, while routed experts are preprocessed lazily on first activation via the exact same signed `PREPROCESS_FV_CMD` path (`0 B` weight shards downloaded by the client).

### Threat Model & Security Audit Matrix

| Attack Vector | Defense Mechanism | Enforcement / Fail-Closed Behavior |
|---|---|---|
| **Malicious worker corrupts `v^(j)`** | Degree-`<= t` Lagrange syndrome check across `n >= t + 2` shares (`dist_fv::verify_and_reconstruct`) | **Probability 1 detection** for `<= n - t - 1` cheaters; unique cheater pinpointing & quarantine when `n >= t + 3`. Fails closed immediately. |
| **Collusion of `<= t` workers** | Information-theoretic degree-`t` Shamir secrecy of `r` | `<= t` workers learn **0 bits** of `r` and cannot forge a consistent degree-`t` polynomial `V'(x)`. |
| **Collusion of `>= t + 1` workers** | **Explicit security boundary** (same `<= t` non-collusion boundary as secret-sharing input privacy) | Enforced by **strict operator independence**: before `PREPROCESS_FV_CMD`, every piece's `n` parties MUST have `n` distinct Ed25519 `worker_key`s AND `n` distinct `operator` labels. Never silently downgraded; returns explicit error if unmet (`--verify-mode centralized` provides unconditional soundness even against `n`-of-`n` collusion). |
| **Incorrect registered / substituted weights** | Manifest Ed25519 signature + `verifier-meta` Ed25519 signature + per-shard SHA-256 + `model_digest` & `execution_plan_digest` bound into signed preprocessing receipt | Any worker holding mismatched weights produces a share inconsistent with honest workers (caught with prob 1); tampered `verifier-meta` fails Ed25519 verification at load time. |
| **Inconsistent / truncated / malformed responses** | Strict length/count validation + finite-field range check (`< P`) + degree-`t` check | Fails closed; never falls back to unverified inference. |
| **Replay / cross-job / cross-party attacks** | Fresh 16-byte random `preprocess_nonce`, `job_id`, `model_digest`, `execution_plan_digest`, `party_index`, and `uid` bound into worker's Ed25519 signature | Stale or replayed frames fail nonce/signature/UID verification and are rejected. |
| **Challenge leakage across sessions** | Single-use consume-once `FvSet`s; encrypted-at-rest `L0FVSET2` pool scrubs & unlinks on claim; fresh OS entropy per `r` | A challenge vector `r` is never reused across sessions or exposed in logs/telemetry. |

### Explicit Unsupported Configuration Policy (No Silent Downgrade)
If distributed verification is required (`--verify-mode distributed`, or lightweight default when `client-lite` has no local shards), the client **never silently lowers `t`, skips Freivalds, or ignores operator collisions**. It returns an explicit actionable error when:
- `n < t + 2` (e.g., `t = 2, n = 3` lacks the redundancy point for degree-`t` verification; requires `n >= 4` for `t = 2` or explicit `t = 1, n = 3`),
- Fewer than `n` distinct operators/keys are assigned to a piece (unless explicitly overridden in a single-machine dev test via `LATENT0_ALLOW_SAME_OPERATOR=1`),
- `slices > 1` (MB column slicing requires centralized or per-slice preprocessing), or
- Signed `verifier-meta` is absent for the model digest.

---

## 3. Remote LM Head by Default (Item 3)

- **`LATENT0_CLIENT_LM_HEAD` defaults to `0` (remote execution).**
- The final `lm_head` linear projection executes as a standard verified, Freivalds-checked secret-shared round across the workers (which already hold the `lm_head` shards).
- Saves `1.09 GB` (`7B`), `2.5 GB` (`72B`), and `~1.3 GB` (`106B`) of client download and RAM.
- Local LM head execution remains available as an explicit opt-in (`--local-lm-head` / `LATENT0_CLIENT_LM_HEAD=1`) when the user wants to trade local RAM/download for 1 fewer WAN round/pass.

---

## 4. Cryptographically Private Remote Embedding Lookup — DPF-PIR (Item 4)

### Why Plain Range-Fetch Fails Privacy
Fetching prompt rows via HTTP `Range` requests from a CDN or worker leaks the exact prompt token IDs to the server.

### Protocol (`crates/latent0-engine/src/dpf_pir.rs` + `EMBED_PIR_CMD`)
1. **Static artifact separation:** Model registration stores `"embed_tokens"` (`vocab_size × hidden_size`, quantized `i16` or `q4_g32`) as a coordinator-signed shard inside the worker manifest (held by piece-0 workers, never the full model on one node) and emits a compact **`client-lite` bundle** containing only `config.json`, `tokenizer.json`, and 1D norms/biases/routers (zero `embed_tokens` bytes).
2. **2-Party BGI Distributed Point Function (DPF) over `F_P`:**
   - Tree depth `d = ceil(log2(vocab_size))` (e.g., `d = 18` for `152k` vocab).
   - PRG expansion via keyed Blake3/ChaCha20 (16-byte seeds + 1-bit control flags → 32-byte left/right child seeds + 2 control bits), with final `F_P` conversion word `CW_last` so `Eval(0, k_0, i) + Eval(1, k_1, i) ≡ 1 (mod P)` iff `i == alpha`, else `0 (mod P)`.
   - **Key size per token:** `16 + 18 × 19 + 8 = ~366 bytes`! A batched 64-token prompt sends only `~23 KB` per server.
   - **Computational privacy:** Each individual server's key `k_b` is computationally indistinguishable from uniform random bytes — leaking **0 bits** of the token IDs to any single worker.
3. **Threshold Privacy & Malicious Verification (`t`-private + Verified):**
   - For `t = 1` (`n >= 3` independent workers): run **2 independent DPF pairs** `(w_0, w_1)` and `(w_1, w_2)` (or 3 pairs `(0,1), (1,2), (0,2)` for instant cheater pinpointing). Reconstruct `E_A = y_0^{(A)} + y_1^{(A)}` and `E_B = y_1^{(B)} + y_2^{(B)}` over `F_P` and require **exact bit-for-bit equality `E_A == E_B`**. Any single malicious worker modifying its reply is caught with **probability 1**!
   - For `t = 2` (`n >= 4` independent workers): **3-party additive PIR** (`f_0 + f_1 + f_2 = e_alpha mod P`) via independent 2-party DPF decomposition or `O(sqrt(N))` 3-party DPF across two 3-worker subsets `(0,1,2)` and `(1,2,3)` — leaks **0 bits** to any coalition of 2 workers and catches any single cheater with probability 1!
   - Every `EMBED_PIR` response is **Ed25519-signed** by the worker binding `(job_id, model_digest, embed_shard_digest, pir_nonce, party_idx, blake3(reply))`.
4. **Batched Execution:** All `L` prompt tokens are sent in one `EMBED_PIR_CMD` message; each worker expands the `L` DPF vectors in parallel and computes `L` dot products in a **single sequential memory pass** over its resident `embed_tokens` shard (`O(L · V + V · D)` amortized memory traffic).

---

## 5. Non-Blocking Speculative Drafting & Remote Drafting (Item 5)

- **Zero blocking on startup:** `PrivateClient::prepare_with_draft` NEVER blocks waiting for a Hugging Face neural draft download.
  - `--draft auto` starts immediately with zero-download **prompt-lookup drafting** (`Draft::lookup`, `0 B` RAM/disk, `0 ms` startup) — or a small cached draft only if it already fits inside the client's RAM budget (`LATENT0_CLIENT_MEM_MB`, default `256 MB`).
  - Optional background neural draft download (`LATENT0_BG_DRAFT=1`, off by default when RAM budget `< 512 MB`) checks both `LATENT0_CLIENT_MEM_MB` and `LATENT0_DRAFT_DISK_MB` before spawning a background thread; when ready, it hot-swaps atomically into the running client/daemon between sessions.
- **Remote speculative drafting (`--draft remote` / `LATENT0_REMOTE_DRAFT_URL`):** Supports delegating draft token proposals to an optional remote OpenAI-compatible small-model endpoint (e.g. a small 135M/0.5B model on the pool), verifying every proposed token locally against the target's exact verified logits so output remains **bit-identical** to greedy target decoding.

---

## 6. Signed Q4 (`q4_g32`) Worker Artifacts & Hardware-Aware Placement (Item 6)

- `q4_g32` (`Packed4x32`: 4-bit symmetric per-32-element group quantization, `0.5625 B/param`) cuts worker weight RAM & disk by **~3.5×** compared to `i16`:
  - `Qwen2.5-7B`: `14.15 GB (i16)` → **`~4.1 GB (q4_g32)`**
  - `Qwen2.5-72B`: `142.9 GB (i16)` → **`~41.0 GB (q4_g32)`**
  - `GLM-4.5-Air (106B MoE)`: `~212 GB (i16)` → **`~60.5 GB (q4_g32)`** (with lazy MoE loading only `~5 GB` backbone upfront!)
- All `q4_g32` shards are signed in the coordinator's Ed25519 manifest (`dtype: "q4_g32"`), paired with signed `verifier-meta` and `client-lite` bundles, and verified by `dist_fv` using the exact same `QMatrix::rt_mul_batch` integer kernel.
- **Hardware-aware shard placement** (`services/api/src/scheduler.rs`): matches `q4_g32` capability (`capabilities ? 'q4_g32'`), accounts for per-slot worker RAM & GPU (`accel:gpu`), and splits large 72B/106B models across `S` layer pieces so **no individual computer needs to hold the full model**.

---

## 7. Research: Compact Verification Commitments & Reusable Preprocessing Without Additional Worker Trust (Item 7)

Distributed Freivalds (`dist_fv`) achieves `O(1)` client download (`0 B` weights) and millisecond verification, but its soundness relies on `<= t` non-collusion (threshold soundness, matching secret-sharing privacy). What if we want **unconditional / cryptographic soundness even if all `n` workers collude**, *without* the client downloading `W`?

### Evaluated Approaches

| Scheme | Client Static State | Client Verify Time / Layer | Worker Prover Overhead (7B MLP `18944×3584`) | Collusion Soundness | Practical Today? |
|---|---:|---:|---:|---|---|
| **Centralized Streamed Freivalds** *(current strict)* | `0 B` disk (`14.15 GB` streamed once/batch) | `< 1 ms` | `0 ms` (native matmul) | **Unconditional** (`n`-of-`n`) | Yes (for server verifiers with NVMe cache, not thin clients) |
| **Distributed Shamir Freivalds (`dist_fv`)** *(new lightweight default)* | `< 2 MB` (`verifier-meta`) | `< 1 ms` | `~35 ms` / batch (`N=1`) | **Threshold (`<= t`)** | **Yes — production-ready now** |
| **Multilinear KZG / IPA / FRI Commitment + Sumcheck** *(Maverick / zkLLM / Gupta et al. 2026)* | `~50–200 KB` (1 commitment per matrix, coordinator-signed once) | `~2–10 ms` (field ops + pairings / FRI queries) | **`~1.5–8 s` per matrix** (CPU) / `~100–400 ms` (GPU MSM/FFT) | **Cryptographic (`n`-of-`n`!)** | **Research track** — viable for *offline batched preprocessing* (`v = r^T W` once per 16–32 sessions, amortized to `< 50 ms/session` on GPU), NOT yet viable inline per token on CPU |
| **Reusable Verifiable Preprocessing via LPN / Ring-LWE Linear Commitments** | `~100 KB` | `< 2 ms` | `~50–200 ms` | **Computational (`n`-of-`n`)** | **Promising near-term**: coordinator publishes a small random-projection matrix `A · W` (`k × cols`, `k = 128`, ~`1 MB` total for 7B); client cannot derive fresh secret `r` from fixed `A` alone (soundness breaks if `A` is public & reused!), so `A` must be combined with a hidden-matrix PCS or fresh Sumcheck proof |

### Key Takeaway & Recommended Hybrid Path
1. **Why fixed public sketches (`A · W`) are NOT safe alone:** If `A` is public and static, colluding workers know `ker(A)` and can add any error `e ∈ ker(A)` without detection. Therefore, *reusable* preprocessing against `n`-of-`n` colluding workers requires either:
   - **Private per-client encrypted pools** (already built: `L0FVSET2` encrypted-at-rest pools amortized over 16–32 sessions), OR
   - **A succinct opening proof against a polynomial commitment `Com(W)`** (Sumcheck + FRI/Brakedown/KZG) evaluated at a fresh client challenge `r` — where **one single prover pass** computes `N = 16` fresh `(r_k, v_k = r_k^T W)` pairs simultaneously and proves their batch linear combination `sum_k gamma^k r_k^T W` in **one single commitment opening proof**, amortizing prover overhead by `16×`!
2. **Concrete recommendation for Latent0:**
   - **Today (Production Default):** Use **Signed Distributed Freivalds (`dist_fv`)** for lightweight clients (matches the `<= t` non-collusion assumption of secret-sharing privacy, `< 20 MB` wire, `< 2s` setup, catches any malicious minority with prob 1), and keep **Centralized Streamed Freivalds** (`--verify-mode centralized`) for high-assurance server verifiers that require unconditional `n`-of-`n` soundness.
   - **Next Research Milestone:** Implement a batched **Brakedown / FRI-over-Mersenne-61 (`F_P`)** multilinear commitment (`Com(W)` = 32-byte Merkle root per matrix in the signed manifest, `~10 KB` total for 72B!) where workers generate a single batched opening proof for `v = r^T W` across `N = 16` sets — natively aligned with Latent0's `P = 2^61 - 1` field and requiring zero trusted setup!

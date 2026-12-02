# Track N11 — Public-Key-Bound Compiled Model Shards (`L0PKSH01`), Fast Encrypted-Prompt Execution & Worker-to-Worker Binary Handoff

**Hardware:** Intel Core i7-7820HQ (4C/8T, AVX2+FMA+F16C, 30 GiB DDR4) — 100% local execution.  
**Implementation:** `runtime/src/pk_shard_compiler.rs`, `benchmarks/src/bin/track_pk_shards.rs`, `benchmarks/tests/crypto_correctness.rs` (**8/8 crypto tests + 17/17 compiler tests = 25/25 passing**, including official **RFC 7748 Section 6.1 X25519 test vectors**).  
**Raw Data:** `results/track_n/n11_pk_sharded_compiler.json`  
**Archive:** [runs.latent0.com/2026/11/27/mc-track-n11-pk-shards](https://runs.latent0.com/2026/11/27/mc-track-n11-pk-shards/)

---

## 1. Research Question & The Key-Ownership Subtleties

**User Vision:** Compile a pretrained model with Latent0 and break it into independent executable pieces (shards) with a public key baked in, such that:
1. A prompt can be submitted **encrypted**,
2. Each compiled shard executes **fast and securely** without learning the prompt, intermediate activations, or decryption key, and
3. Each shard outputs **either** an **encrypted final response** OR a **compact encrypted binary** pushed directly to the next worker shard.

### Crucial Security Distinction: *Whose* Public Key Is Baked Into the Compiled Shards?

Before writing a line of cryptography, we must separate two completely different security models:

1. **Baking a single Platform/Coordinator public key (`pk_latent0`):**
   - *Protects against:* Untrusted community workers (they cannot decrypt prompts, activations, or outputs).
   - *Does NOT protect against:* Whoever holds `sk_latent0`. If one server holds `sk_latent0`, that server can decrypt user prompts.
   - *How to fix it:* Either (a) generate `pk_latent0` via **Threshold Distributed Key Generation (DKG)** so `sk_latent0` is secret-shared across a `t`-of-`n` committee and no single machine ever holds it, OR (b) bake an **organization/user's own public key (`pk_org`)** into a customer-specific shard bundle, OR (c) bake **shard-to-shard peer public keys (`pk_shard_k`)** into the compiled pieces and pass the **end-user's ephemeral session public key (`pk_user`)** in the signed request envelope so ONLY the user's device can decrypt the final `L0RESP01` output!
2. **Fundamental Cryptographic Impossibility Law (Why "One Single Untrusted Worker + Fast Plaintext-Speed Native Exec + Pure Math" Does Not Exist):**
   - If a **single untrusted worker** receives an encrypted prompt under `pk` and runs fast non-FHE math, it *cannot* compute `W x` without either:
     - **A. Pure Homomorphic Encryption (FHE — Backend B):** Worker never decrypts; computes directly on ciphertexts using public evaluation/Galois keys (`NEXUS` NDSS'25, `THOR` CCS'25). **Zero collusion assumption**, 1-shot non-interactive, but **`~500×–1,500×` slower** on CPU (requires Track M compact cores or GPU NTT acceleration).
     - **B. Public-Key-Sealed Multi-Party / Sharded MPC (Backend A — RECOMMENDED FAST PURE CRYPTO):** Prompt is encrypted 1-shot under entry shards' public keys (`X25519/HPKE`) as secret shares over `Z_{2^32}`. Two (or `t`-of-`n`) non-colluding worker lanes execute compiled quantized shards at native integer speed, evaluate nonlinearities (`SiLU`, `RMSNorm`, `Softmax`, `Argmax`) peer-to-peer via Beaver triples / Function Secret Sharing (`SIGMA` PETS'24, `Orca` S&P'24, `SHARK` S&P'25), push **HPKE-sealed encrypted binaries (`L0HOP001`)** directly to the next shard, and seal final output shares directly under **`recipient_pk` (`L0RESP01`)**! **Fast (`ms`), 1 client RTT, 0 B coordinator payload relay, information-theoretic privacy against `< t` colluding workers, `2^-64` malicious Freivalds integrity!**
     - **C. Hardware-Attested Public-Key Shards (Backend C — TEE: Intel TDX / AMD SEV-SNP / NVIDIA CC):** Shard generates `(sk_enclave, pk_enclave)` inside attested silicon; prompt is HPKE-sealed to `pk_enclave`, executed with our native `BP3_g64` AVX2 kernel (`8.10 tok/s` on 7B!), and HPKE-sealed to `pk_next_enclave` (`~100 us`). Fastest possible, but trusts silicon vendor + side-channel mitigations. **Best defense-in-depth:** Layer Backend A (2-party MPC across heterogeneous hardware/operators) *on top of* Backend C!

---

## 2. Compiled Shard Binary Format (`L0PKSH01`) & Wire Contracts

Every compiled shard piece is a self-contained binary file (`*.l0pksh`) verified by SHA-256 on load:

```text
+-------------------------------------------------------------------+
| Magic: "L0PKSH01" (8 B) | Manifest Len (u32) | JSON Manifest      |
|  - model_name, shard_id, total_shards, lane_id, rows, cols        |
|  - shard_pk: [u8; 32] (X25519 pubkey of this shard worker)        |
|  - output_target:                                                 |
|      NextWorkerBinary { next_shard_id, next_shard_pk: [u8; 32] }  |
|      OR EncryptedResponse { recipient_pk: [u8; 32] }              |
|  - weight_sha256: SHA-256 of packed quantized weights             |
+-------------------------------------------------------------------+
| Packed 4-bit Signed Quantized Weights (0.5 B/weight, exact Z_2^32)|
+-------------------------------------------------------------------+
```

- **Inter-Shard Binary Output (`L0HOP001`):** `b"L0HOP001" || eph_pk(32B) || ChaCha20(y_share) || HMAC-SHA256(32B)` — authenticated with `AAD = "L0:s{sid}:sh{next_id}:ln{lane}"`, so **NO other shard or session can open or replay it!**
- **Final Encrypted Response (`L0RESP01`):** `b"L0RESP01" || eph_pk(32B) || ChaCha20(y_share) || HMAC-SHA256(32B)` — sealed directly to the baked-in **`recipient_pk`**, so **NOT EVEN THE FINAL SHARD WORKER** can decrypt the response!

---

## 3. Verified Experimental Benchmarks

### 3.1 RFC 7748 X25519 + ChaCha20 + HMAC-SHA256 HPKE Microbenchmark

Verified bit-for-bit against the **official RFC 7748 Section 6.1 Curve25519 test vector** (`test_n11_rfc7748_x25519_and_hpke_tamper_rejection`):

| Activation Payload | Sealed Binary Size | Overhead | `pk_seal` Time | `pk_open` Time |
|---:|---:|---:|---:|---:|
| `1,024 B` | `1,088 B` | `+64 B` | `101.8 us` | `55.2 us` |
| `4,096 B` | `4,160 B` | `+64 B` | `132.2 us` | `69.7 us` |
| `14,336 B` *(full 7B `3584×4B`)* | `14,400 B` | `+64 B` | **`157.9 us`** | **`107.3 us`** |
| `65,536 B` | `65,600 B` | `+64 B` | `345.8 us` | `292.9 us` |

### 3.2 Backend A (`PkSealedMpc2P`): End-to-End 4-Shard Disk Binary Execution (Real Model Weights!)

Each model was compiled into `4 × 2 = 8` real standalone `L0PKSH01` files on disk, reloaded with SHA-256 verification, fed a 1-shot HPKE-encrypted prompt, forwarded across 4 shards via `L0HOP001` encrypted binaries with `2× Freivalds` (`2^-64`) on every hop, and decrypted by `recipient_sk`:

| Model (`4 Shards × [m×n]`) | Disk Size / Lane | Encrypted Prompt (`1-shot`) | 4-Shard Exec (+ `2× Freivalds` + HPKE) | Inter-Shard `L0HOP001` Binaries | Final `L0RESP01` Response | Recipient Decrypt | Client Intermediate RTTs | Exact 0-Error? |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| **SmolLM2-135M** `4×[576×576]` | `0.63 MiB` | `4,736 B` (`0.41 ms`) | **`3.51 ms`** | `14,256 B` | `4,752 B` | `0.23 ms` | **`0`** | **TRUE** |
| **Qwen2.5-1.5B** `4×[1536×1536]` | `4.50 MiB` | `12,416 B` (`0.25 ms`) | **`8.24 ms`** | `37,296 B` | `12,432 B` | `0.14 ms` | **`0`** | **TRUE** |
| **Qwen2.5-7B** `4×[3584×3584]` | `24.50 MiB` | `28,800 B` (`0.32 ms`) | **`42.42 ms`** | `86,448 B` | `28,816 B` | `0.21 ms` | **`0`** | **TRUE** |

### 3.3 Backend B (`LeveledRnsBgv`): Real `>=128-bit` PQ 2-Limb RNS BGV + Exact Inter-Shard Modulus Switching!

Solving our earlier N10 depth-2 wraparound (`err = 33647`), we implemented **asymmetric 2-limb RNS Leveled BGV** (`N = 4096`, `q_0 = 59-bit`, `q_1 = 50-bit`, `log2(Q) = 109 <= 109` per HE Standard `>=128-bit` post-quantum security, Fermat `t = 65537`), with:
- **True Public-Key Encryption** (`pk` ONLY — no secret key needed to encrypt prompts!),
- **Shared-Digit CRT Gadget Decomposition** (`19` 6-bit digits at Level 1, `10` at Level 0),
- **Exact Inter-Shard BGV Modulus Switching (`Q = q_0 · q_1 → q_0`)** in `~0.6 ms` (cutting ciphertext handoff size in HALF `128 KiB → 64 KiB` and dividing noise by `q_1 ~ 2^50`!), and
- **Compile-Time `q_1 mod t` Folding** into Shard 1's NTT diagonals (zero extra noise!):

| 2-Shard FHE Pipeline (`Shard 0 → ModSwitch → Shard 1`) | Public-Key Encrypt | Input CT | Shard 0 (`L1 + ModSwitch`) | Handoff CT | Shard 1 (`L0`, ~3× faster!) | Decrypt | Total 2-Shard | Galois Keys | **Max Int Error** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`128×128 → 128×128`** *(Track M compact core)* | `6.5 ms` | `128 KiB` | `874.4 ms` (`msw 0.59 ms`) | **`64 KiB`** | **`273.1 ms`** | `1.84 ms` | **`1,147.5 ms`** | `51.9 MiB` | **`0` (EXACT!)** |
| **`256×256 → 256×256`** *(Track M structural core)* | `6.3 ms` | `128 KiB` | `1,274.0 ms` (`msw 0.63 ms`) | **`64 KiB`** | **`422.3 ms`** | `2.32 ms` | **`1,696.3 ms`** | `74.1 MiB` | **`0` (EXACT!)** |

---

## 4. Direct Head-to-Head Architectural Decision Matrix for Latent0

| Architecture | Security Model | Client RTTs / tok | Coordinator Payload | Wire / Hop (`7B`) | Speed vs Pure FHE | Practical Recommendation |
|---|---|---:|---:|---:|---:|---|
| **Backend A: `PkSealedMpc2P` (`L0PKSH01` + X25519 HPKE + `Z_{2^32}` + FSS/Beaver + `2× Freivalds`)** | **Pure Crypto:** 128-bit ECC + IT 2-party/threshold non-collusion + `2^-64` malicious integrity | **`1`** | **`0 B`** | `14.4 KiB / lane` | **`~500×–1,300×` faster** | **PRIMARY PRODUCTION ARCHITECTURE** for fast, secure, sharded Latent0 inference (`~3.2–7.5 tok/s` WAN with N7 spec!). |
| **Backend B: `LeveledRnsBgv` (Asymmetric 2-Limb RNS + ModSwitch)** | **Pure Post-Quantum FHE:** `>=128-bit` RLWE, **ZERO collusion assumption** | **`1`** | **`0 B`** | `64–128 KiB` | `1×` (`~1.1–1.7 s` / 2 cores) | **HIGH-ASSURANCE TIER:** Pair with Track M compact cores (`128×128`/`256×256`) + GPU NTT acceleration for single-operator zero-collusion workloads. |
| **Backend C: `AttestedTeePkShard` (`L0PKSH01` + X25519 HPKE + Native `BP3_g64`)** | **Hardware Attestation:** Trusts CPU/GPU silicon TEE (TDX/SEV-SNP/NV-CC) | **`1`** | **`0 B`** | `14.4 KiB` | **`~5,000×` faster** (`8.1 t/s` 7B) | **DEFENSE-IN-DEPTH:** Run Backend A's 2 non-colluding lanes on *different* TEE vendors (e.g., Intel TDX + AMD SEV-SNP) so breaking privacy requires compromising BOTH silicon vendors AND colluding operators simultaneously! |

### Concrete Latent0 Implementation Blueprint (Next Engineering Steps)
1. **Compile:** `latent0 compile --model Qwen2.5-7B --shards 8 --recipient-pk <pk_hex> --mode pk-mpc-z32` emits `shard_0..7_lane{A,B}.l0pksh` with baked-in next-hop X25519 pubkeys, `recipient_pk`, and SHA-256 weight digests.
2. **Encrypt Prompt (Client):** Client calls `encrypt_prompt_for_pk_shards(prompt_embeds, session_id, shard0_pk_A, shard0_pk_B)` → sends ONE `~28 KiB` encrypted packet (`0.32 ms`), then waits.
3. **Execute & Forward (Workers):** Each worker verifies incoming `L0HOP001` MAC, runs exact `Z_{2^32}` compiled matvec + P2P FSS/Beaver nonlinearity (`SIGMA`/`SHARK` style) + `2× Freivalds`, and pushes the `L0HOP001` binary straight to the next shard over persistent TCP (Coordinator relays `0 B`).
4. **Decrypt Output (Recipient Only):** Final shard seals output shares under `recipient_pk` (`L0RESP01`); only the holder of `recipient_sk` decrypts (`0.21 ms`).

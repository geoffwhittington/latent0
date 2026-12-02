# Phase 9 Security Backends & Adversarial Audit (`docs/PHASE9_SECURITY_BACKENDS.md`)

> **Scope:** Phase 9 Tracks P, R (§12), U (§§19–21), and Security Test Suite (§30).
> **Evidence JSONs:** [`results/phase9_runs/track_pu_backends.json`](../results/phase9_runs/track_pu_backends.json), [`results/phase9_runs/track_t_compact_v9.json`](../results/phase9_runs/track_t_compact_v9.json)
> **Source Code:** [`crates/latent0-pkshard/src/phase9_backends.rs`](../crates/latent0-pkshard/src/phase9_backends.rs), [`crates/latent0-pkshard/src/phase9_compact.rs`](../crates/latent0-pkshard/src/phase9_compact.rs)
> **Hardware:** Local Intel Core i7-7820HQ (4C/8T AVX2+FMA+AES-NI), 30 GiB DDR4, zero cloud compute.

---

## 1. Executive Summary

Phase 9 systematically evaluates **five distinct cryptographic execution backends** under a single unified security comparison framework, without ever weakening privacy silently or misrepresenting security assumptions:

1. **Backend A — True 0-Round Non-Interactive Leveled RNS-RLWE / CKKS (`N = 4096`, `100-bit` RNS, `>= 128-bit` PQ):**
   - Executed live via standalone CLI (`phase9-backends-bench --input fhe_encrypted_input.bin --output fhe_encrypted_output.bin`) with **zero secret keys on the worker, 0 interactive rounds, 0 B worker-to-worker traffic, and 0 B coordinator data plane**.
   - Single-level SIMD `PolySiLU-2` (`0.125 x^2 + 0.5 x + 0.25`): `128.0 KiB → 64.0 KiB` ciphertext, `640 KiB` RLK, **`22.72 ms`** worker eval, **`max_abs_err = 6.26e-5`**, **`cosine = 1.000000`**.
   - **Honest Full-LLM Blocker:** A 28-layer `Qwen2.5-7B` `PolyNet` transformer requires `~140` multiplicative levels (`5/layer`), far exceeding the 1–3 levels available without bootstrapping. Therefore pure single-worker FHE is **immediately practical for 1-level shallow blocks (e.g., Laya decision head)**, but **impractical for full 28–30L LLM generation on CPU** without bootstrapping (`~60–280 s/tok`).
2. **Backend B — 3-Party Replicated Secret Sharing (`Rss3P` / ABY3, Zero Trusted Dealer):**
   - Eliminates the trusted offline dealer completely (**`96 B` total offline state** = 3 pairwise PRG seeds vs `1.59 GB/tok` in 2PC DCF!).
   - Achieves **1-round `8 B`/link multiplication** + **0-round zero-wrap `Z_{2^{128}} → Z_{2^{64}}` local truncation**: on `Qwen2.5-7B` crypto-friendly, **`140` rounds**, **`9.49 MB/link`** (`28.47 MB` total across 3 directed links), `356 ms` local compute (**`2.8×` faster at 0.2 ms LAN than 2PC**, `0.22 tok/s` direct 30 ms WAN).
   - **Trade-off:** Shifts trust from *1-of-2 + trusted dealer* to *honest-majority 1-of-3 workers* (2 colluding workers recover plaintext — explicitly verified in `sec30_5_collusion_threshold_boundary`).
3. **Backend C — Constant-Round (`O(1)` = 2 Rounds) Free-XOR Half-Gate Garbled Circuit:**
   - Verified live on 32-bit unsigned comparison (`32` AND gates, `32 B/gate` + OT labels = **`1,536 B/cmp`**, `0.057 ms/cmp`, **strictly 2 rounds**).
   - Beats log-depth DCF max trees on round count at extreme WAN (`>= 50 ms` RTT), but explodes wire traffic `~384×` vs 4-byte `u32` DCF openings (`~20 KB/elem` for piecewise SiLU -> `> 10 GB/tok` on 7B SwiGLU!). Useful **only** for low-width comparisons (e.g., `argmax` / router top-k), not `18,944`-wide MLP layers.
4. **Backend D — `HybridExecutionIsland` (Metro 2PC Islands + Cross-Geo RFC 9180 HPKE Handoffs):**
   - Places tightly coupled non-colluding worker pairs (`Operator A` & `Operator B`) inside low-latency metro islands (`0.2 ms` intra-island RTT), exchanging **only `3 × 2` compact `28 KiB` HPKE shard handoffs (`168 KiB` total cross-geo wire!)** over `30–100 ms` WAN!
   - **Hits BOTH WAN Throughput Targets Simultaneously:**
     - `Qwen2.5-7B`: **`1.66 tok/s` at 30 ms WAN** (beats `>= 1 tok/s` target!), **`3` WAN hops**, **`168 KiB` cross-geo wire** (matches the exact `3 × 2 × 28 KiB` ordinary activation handoff floor!).
     - `SmolLM2-135M`: **`9.24 tok/s` at 30 ms WAN** (beats `>= 3 tok/s` target by `3.1×`!), **`1` WAN hop**, **`9.2 KiB` cross-geo wire**!
5. **Track R §12 — Slalom Masked Linear Execution (Formally Refuted for Standalone Multi-Layer LLMs):**
   - Live attack `run_slalom_analysis_and_attacks()` recovers exact `x_1 - x_2` (`max_err = 2.23e-10`) whenever mask `r` is reused across 2 inputs. Even with fresh masks, nonlinear layers (`RMSNorm`, `Softmax`, `SiLU`) force either plaintext unmasking (breaks confidentiality), `O(layers)` API round-trips (violates `0` intermediate API rounds), or upgrading to 2PC/HE.

---

## 2. Side-by-Side Cryptographic Backend Matrix (`Qwen2.5-7B`, `seq = 16`, 28 Layers)

| Backend | Security Assumption | Non-Interactive In-Shard? | Trusted Dealer? | Corruption Threshold | Online Wire (Total / Per-Link) | Seq. Rounds (WAN) | Offline / Key Bytes | Local CPU (ms) | Est. `0.2 ms` LAN (ms) | Est. `30 ms` WAN (tok/s) | Coord Data Plane |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Phase 5 Baseline (2PC DCF+ABY2)** | 2-of-2 semi-honest + dealer + PRG | No | Yes | 1 of 2 | `49.67 MB` / `24.84 MB` | `732` | `1,700 MB` | `11,800` | `11,946` | `0.030` | `0 B` |
| **`CompactMpcV9 ExactPretrained`** | 2-of-2 semi-honest + dealer + PRG | No | Yes | 1 of 2 | `28.95 MB` / `14.47 MB` | `672` | `1,589 MB` | `10,533` | `10,668` | `0.033` | `0 B` |
| **`CompactMpcV9 PolySiLU-2`** | 2-of-2 semi-honest + dealer | No | Yes | 1 of 2 | `20.46 MB` / `10.23 MB` | `644` | `145 MB` | `6,146` | `6,275` | `0.039` | `0 B` |
| **`CompactMpcV9 FullCryptoFriendly`** | 2-of-2 semi-honest + dealer | No | Yes | 1 of 2 | `16.83 MB` / `8.42 MB` | `169` | `119 MB` | `5,507` (`480` Q4-opt) | `514–5,541` | `0.180` | `0 B` |
| **Backend B: `RSS3P` / ABY3 (3PC)** | Honest-majority 1-of-3 + pairwise PRG | No | **No** | 1 of 3 | `28.47 MB` / **`9.49 MB`** | **`140`** | **`96 B`** | **`356`** | **`384`** | `0.219` | `0 B` |
| **Backend D: `HybridExecutionIsland`** | 2-of-2 per metro island + HPKE cross-geo | Per-WAN-hop | Yes | 1 of 2 / island | **`168 KiB`** WAN (`8.45 MB` metro) | **`3`** WAN | `165 MB` | `480` | `514` | **`1.656`** | `0 B` |
| **Backend A: Leveled RNS-RLWE FHE** | Post-quantum RLWE (`>=128-bit`), 1 worker | **YES (`0` rds)** | **No** | **Single worker (0-collusion)** | `192 KiB` (`128→64 KiB`) / 1L | **`0`** | `640 KiB` RLK | `22.7` / 1L (`>60 s` 28L bootstrap) | `22.7` / 1L | `19.0` (1L) / `<0.02` (28L) | `0 B` |

> **Honest Note on `CompactMpcV9 ExactPretrained` Layer-11 Outlier Finding (`SmolLM2-135M`):**
> Live testing on `SmolLM2-135M` revealed a crucial precision boundary: our 4-byte `u32` `CompactSquareU32` (`[-2^{30}, +2^{30})` at `f = 16`, i.e., `±16,384`) achieves `cos = 0.999726` (1L) and `cos = 0.997321` (5L), but drops to `cos = 0.22881` across all 30 layers when `SmolLM2-135M`'s real Layer-11 massive activation outlier (`|h| = 24,120.1 > 16,384`) wraps the `u32` offset (whereas `SmolLM2-360M` without that spike stays much higher at `0.82570`). **Architectural takeaway:** Use `u64` (`8 B`) specifically for `CompactRmsPrepV9` Round 1 (`+1.61 MB` across 56 RMSNorms on 7B) or scale residual activations to `f = 14` (`±65,536` in `u32`, still 4 bytes!) so Layer-11 spikes NEVER wrap.

---

## 3. Standalone 0-Round Non-Interactive FHE Proof-of-Concept (Track P)

Executed live as a standalone worker binary with zero secret keys:

```bash
target/release/phase9-backends-bench \
  --input results/phase9_runs/fhe_encrypted_input.bin \
  --output results/phase9_runs/fhe_encrypted_output_cli.bin
# Output:
# 0-round FHE worker done: in=131094 B -> out=65558 B in 24.97 ms (0 interactive rounds, 0 secret keys)
```

| Parameter / Measurement | Value |
|---|---|
| Scheme | Leveled RNS-CKKS (`Z_Q[X]/(X^N+1)`, SIMD canonical slot packing) |
| Ring degree `N` | `4096` (`2048` real SIMD slots) |
| RNS Modulus `Q = Q0 * Q1` | `100` bits (`Q0 = 1125899906826241`, `Q1 = 1125899906629633`, both `≡ 1 mod 8192`) |
| Post-Quantum Security Level | `>= 128-bit` RLWE (HE Standard Table 1 permits `log2(Q) <= 109` at `N = 4096`) |
| Input / Output Ciphertext (`L0FHE001`) | `131,094 B` (`128.0 KiB`) → `65,558 B` (`64.0 KiB`) after RNS rescaling |
| Public Relinearization Key (`RLK`) | `655,360 B` (`640.0 KiB`, 5-digit base-`2^{20}` gadget) |
| Interactive Rounds / Coordinator Bytes | **`0` rounds** / **`0 B`** |
| Worker Execution Time (`PolySiLU-2`) | **`22.72 ms`** (in-process) / **`24.97 ms`** (standalone CLI) |
| Decrypted Accuracy vs FP64 (`64` slots in `[-3, +3]`) | **`max_abs_err = 6.26e-5`**, **`cosine = 0.9999999998`** |
| Multiplicative Depth Used / Budget | `1 / 1` (28-layer 7B `PolyNet` requires `~140` levels → bootstrapping mandatory) |

---

## 4. Complete §30 Adversarial Security Test Suite Verification

All **13 adversarial security categories** mandated by §30 plus 8 functional cryptographic tests (**21/21 total**) are implemented and pass under `cargo test --release --lib -p latent0-pkshard phase9_`:

| §30 Category | Executable Test Name | Result | What It Verifies / Proves |
|---|---|---|---|
| **§30.1 Known-plaintext** | `sec30_1_known_plaintext_indistinguishability` | **PASS** | `|corr| < 0.15` on single-party 2PC share, single-party RSS3P view, and RLWE ciphertext `c0` |
| **§30.2 Chosen-input IND-CPA** | `sec30_2_chosen_input_ind_cpa` | **PASS** | Re-encrypting identical plaintexts yields distinct randomized RLWE ciphertexts |
| **§30.3 Replay attack** | `sec30_3_replay_attack_rejected` | **PASS** | Replaying an RFC 9180 HPKE hop under a modified `token_index` AAD fails AEAD authentication |
| **§30.4 Cross-session leakage** | `sec30_4_cross_session_independence` | **PASS** | Independent per-session masks yield uncorrelated transcripts across identical prompts |
| **§30.5 Collusion threshold** | `sec30_5_collusion_threshold_boundary` | **PASS** | Explicitly verifies 1-of-3 RSS3P reveals nothing AND 2-of-3 colluding DOES recover exact secret |
| **§30.6 Malicious tampering** | `sec30_6_malicious_intermediate_result_detected` | **PASS** | Single 1-LSB injection in `y = W x` caught by randomized Freivalds check |
| **§30.7 Mask reuse (Slalom)** | `sec30_7_mask_reuse_attack_demonstrated` | **PASS** | Reusing Slalom mask recovers `x_1 - x_2` to `2.23e-10`; fresh mask `|corr| = 0.067` |
| **§30.8 Preprocessing reuse** | `sec30_8_beaver_preprocessing_reuse_leakage` | **PASS** | Explicitly proves reusing a Beaver mask `a` leaks exact `x_1 - x_2` (validating strict one-time consumption) |
| **§30.9 Selective failure / malformed** | `sec30_9_malformed_ciphertext_and_share_rejected` | **PASS** | Invalid magic headers and truncated `L0FHE001` ciphertexts rejected cleanly |
| **§30.10 Timing & shape invariance** | `sec30_10_wire_shape_invariance` | **PASS** | `CompactMulU32` sends bit-identical byte length & round counts for `0.0` vs `-12345.5` |
| **§30.11 Crash state recovery** | `sec30_11_worker_crash_checkpoint_recovery` | **PASS** | Deterministic RSS3P state replay reproduces bit-identical shares |
| **§30.12 Key compromise isolation** | `sec30_12_key_compromise_blast_radius` | **PASS** | Compromising Worker 1's X25519 HPKE key cannot decrypt Worker 0's hop |
| **§30.13 Unauthorized path** | `sec30_13_unauthorized_execution_path_rejected` | **PASS** | Substituting an unauthorized worker into a coordinator-signed route fails Ed25519 verification |

> **Security Epistemology Note:** Passing these 13 adversarial tests verifies implementation discipline against concrete known attacks and confirms declared collusion boundaries; it is **not** a substitute for formal cryptographic proofs, which rest on standard RLWE hardness (Backend A), additive/replicated secret-sharing simulation proofs (Backends B/D), Free-XOR Half-Gate security (Backend C), and RFC 9180 HPKE IND-CCA2 security.

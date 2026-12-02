# Latent0 Phase 3 Final Research Report: Competitive Compilation, Larger-Than-RAM Streaming, Global Structural Compilation & Encrypted P2P / Public-Key Shards

**Hardware:** Intel Core i7-7820HQ @ 2.90 GHz (4C/8T, AVX2+FMA+F16C, 30 GiB DDR4 @ `33.36 GB/s` peak read, Samsung 990 EVO Plus NVMe @ `3.00–3.12 GB/s` cold seq read) — **100% Local Execution ($0 cloud compute)**.  
**Test Suite:** **25/25 passing** (`17/17 correctness.rs` + `8/8 crypto_correctness.rs`, 0 compiler warnings).

---

## 1. Complete Archive Index (`runs.latent0.com` & Detailed Reports)

| Track | Detailed Report | Archived Run (`runs.latent0.com`) | Headline Verified Result |
|---|---|---|---|
| **Phase 3 Competitive (`135M–7B` vs `llama.cpp`)** | [COMPETITIVE-BENCHMARKS.md](COMPETITIVE-BENCHMARKS.md), [BANDWIDTH-ANALYSIS.md](BANDWIDTH-ANALYSIS.md), [COMPILER-OPTIMIZATION.md](COMPILER-OPTIMIZATION.md) | [mc-p3-competitive-135m-7b](https://runs.latent0.com/2026/11/27/mc-p3-competitive-135m-7b/) | **`Qwen2.5-7B` `bp3_g64_gptq_qr`:** **`8.10 tok/s` (`+19.1%` vs `llama.cpp Q4_0`)**, `-23.8%` smaller (`3,114 MiB`), `PPL 7.651`; **`sub3_mixed_285`:** **`8.80 tok/s` (`+29.4%`)**, `-31.4%` smaller. Identical `Q4_0` matches 4T (`6.76` vs `6.80`, `86.9%` DDR4) and beats 1T (`+6.8%`). |
| **Track L (`.latent` v3 Larger-Than-RAM Streaming)** | [LARGE-MODEL-RESULTS.md](LARGE-MODEL-RESULTS.md) | [mc-track-l-stream-v3-gt-ram](https://runs.latent0.com/2026/11/27/mc-track-l-stream-v3-gt-ram/) | **`38.11 GiB` `Qwen2.5-72B`** single binary ran on **30 GiB RAM**: `pread-ring` saturated **`3.02 GB/s` (`100%` NVMe ceiling)** at `1.64 GiB` `VmHWM` (`0.08 tok/s`); `mmap-evict` ran at **`739.5 MiB` `VmHWM` / `72.3 MiB` steady RSS (`540×` < binary!)**. On `7B`, `mmap-evict` hits `8.01 tok/s` (`92%` of resident) at `73 MiB` RSS. |
| **Track M (Global Cross-Tensor Structural Compilation)** | [REPRESENTATION-DISCOVERY.md](REPRESENTATION-DISCOVERY.md) | [mc-track-m-structural](https://runs.latent0.com/2026/11/27/mc-track-m-structural/) | Proved genuine learned subspaces vs matched random controls (`-30%` to `-40%` error). **`DeepSeek-V2-Lite` 64E:** `moe_svd_50_bp4_bp3` (`1.52 bpw`, `2.96×` < Q4) hits **`cos = 0.9287`**, **`top6 = 162.0 us`** — **faster than BOTH `Q4` (`1.41×`) and `BP3` (`1.11×`)**! `moe_svd_70` (`0.59 bpw`) hits `87.7 us` (`2.61×` > Q4). Proves `100B → 19–23 GB` is feasible for sparse MoE; dense all-layer zero-shot MLP sharing requires recovery tuning. |
| **Track N & N10 (Crypto Compilation & Live TCP P2P)** | [reports/TRACK_N_CRYPTO_COMPILATION.md](reports/TRACK_N_CRYPTO_COMPILATION.md) | [mc-track-n-crypto-p2p](https://runs.latent0.com/2026/11/27/mc-track-n-crypto-p2p/) | N1 transforms broken (`1e-14` / `Gram=1.0`, honestly rejected); `Z_{2^32}` ring cuts wire `2.82×–2.87×` vs Shamir `F_{2^61-1}` with `Freivalds` catching 1-bit tamper; live 4-shard TCP P2P pipeline relays **`0 B` via Coordinator**, auto-fails over on crash in **`9.53 ms`**, and reaches **`22.6×–43.6×` WAN speedup** over coordinator-Shamir. |
| **Track N11 (Public-Key-Bound Compiled Shards `L0PKSH01`)** | [reports/TRACK_N11_PK_SHARDED_COMPILER.md](reports/TRACK_N11_PK_SHARDED_COMPILER.md) | [mc-track-n11-pk-shards](https://runs.latent0.com/2026/11/27/mc-track-n11-pk-shards/) | Real RFC 7748 X25519 HPKE (`+64 B`, `158 us` on 7B vector) + standalone `L0PKSH01` disk shards: **Backend A (`PkSealedMpc2P`)** runs 4 shards of `7B` in **`42.42 ms`** (`0` intermediate client RTTs, `L0HOP001` worker binary handoff, `L0RESP01` recipient-only response, `exact = TRUE`). **Backend B (`LeveledRnsBgv`, `59+50`-bit asymmetric RNS, `>=128-bit` PQ)** with exact inter-shard modulus switching (`Q → q_0`, `0.6 ms`) hits **`MAX_INT_ERR = 0`** across 2 FHE shards (`1,148–1,696 ms`) with zero collusion assumption! |

---

## 2. Direct, Honest Answers to the Central Research Questions (§27)

1. **Can expensive offline hardware-aware compilation beat optimized native `llama.cpp` on the same CPU?**
   - **YES on decode throughput & artifact size (`+19.1%` to `+29.4%` faster and `-23.8%` to `-31.4%` smaller on `Qwen2.5-7B`; `+18.9%` to `+34.2%` faster vs `Q4_K_M` on `Qwen2.5-1.5B`; `+34%` 1T faster & better PPL than `Q3_K_S`!)**.
   - **Honest caveat:** `llama.cpp` still wins multi-token prompt prefill (`PP64`, `1.5×–2.1×`) because it dispatches tiled GEMM (`LLAMAFILE`), whereas our runtime currently uses GEMV during prefill.
2. **Where is the physical hardware wall, and how close did we get?**
   - DDR4 4T ceiling is **`33.36 GB/s`**. At `7B` scale, Latent0 `Q4Repack4x32` hits **`28.98 GB/s` (`86.9%` of raw DDR4)** — proving microkernel tuning alone is saturated and breaking the wall requires fewer bytes per weight (`BP3_g64`, `2.85 bpw` mixed, or Track M structural factorization).
3. **Which hypotheses were falsified (negative results that shaped a better design)?**
   - *Interleaved 3-bit bitplanes:* **Falsified** (`-4.7%` 4T / `-21.1%` 1T slower on 7B due to 96B cache-line splits). Separate MSB-first planes are faster AND give free progressive precision.
   - *Post-QuaRot lossless entropy coding (G6):* **Falsified** (entropy rises `3.753 → 3.789` bits = i.i.d. random control `3.790`).
   - *Zstd chunk compression on NVMe (Track L):* **Falsified** (`-2.1%` size gain vs `-37%` cold-NVMe slowdown).
   - *QuaRot + activation block-skipping (G1):* **Falsified** (`R4` equalizes `down_proj` RMS `max/p10 = 1.15×–1.76×`).
   - *Local CPU `3b→4b` self-speculative decoding:* **Falsified at `0 ms` RTT** (`14.7` vs `27.2 t/s` on 1.5B), **yet flipped into a `2.9×–3.1×` / `22.6×` win on WAN encrypted inference (Track N7/N10)!**
   - *Standalone keyed weight transforms (Track N1):* **Falsified / Rejected** (`~1e-14` known-plaintext & `cos=1.0` zero-plaintext Gram recovery).
   - *Training-free all-layer dense MLP cross-layer sharing (Track M3):* **Falsified without recovery tuning** (direct factor execution beats Q4 speed `+14%` to `+39%`, but zero-shot 32-layer error compounding collapses dense PPL, whereas same-layer MoE experts share aligned subspaces cleanly).
4. **Can a `>30 GiB` model run out of a single self-contained binary on a `30 GiB` RAM machine?**
   - **YES (Proved on `38.11 GiB` `Qwen2.5-72B-Instruct`)**: `219–253 ms` startup, `739.5 MiB` peak `VmHWM` (`72.3 MiB` steady RSS) in `MmapEvict`, and **`3.02 GB/s` (`100%` of raw NVMe ceiling)** in double-buffered `PreadRing`!
5. **Can a model be compiled into public-key-bound pieces that accept an encrypted prompt and output an encrypted response or next-worker binary — fast AND secure?**
   - **YES — with an explicit cryptographic choice documented in `TRACK_N11_PK_SHARDED_COMPILER.md`:**
     - **Fast + Secure Pure Crypto (`PkSealedMpc2P`, `L0PKSH01` + X25519 HPKE + `Z_{2^32}` 2-party/threshold P2P shards + FSS/Beaver + `2× Freivalds`):** `~500×–1,300×` faster than FHE (`42 ms` across 4 `7B` shards), 1 client RTT, `0 B` coordinator payload relay, `+64 B` wire overhead, recipient-only final decryption.
     - **Zero-Collusion Pure FHE (`LeveledRnsBgv`, `59+50`-bit asymmetric RNS + exact inter-shard modulus switching):** `MAX_INT_ERR = 0` across 2 shards (`1.15–1.70 s` on Track M `128×128`/`256×256` cores), 1 client RTT, zero collusion assumption.
     - **Defense-in-Depth Maximum Speed:** Layer `PkSealedMpc2P`'s 2 non-colluding lanes across heterogeneous attested TEEs (e.g., Intel TDX + AMD SEV-SNP).

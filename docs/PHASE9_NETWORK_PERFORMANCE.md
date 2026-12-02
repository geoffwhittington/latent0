# Phase 9 Network Performance, Laya 421M, and Protected Diffusion (`docs/PHASE9_NETWORK_PERFORMANCE.md`)

> **Scope:** Phase 9 Track V (§§22–24: Laya 421M & Protected Diffusion) and §27 Real OS TCP Network RTT × Bandwidth Sweep.
> **Evidence JSONs:** [`results/phase9_runs/track_v_and_network.json`](../results/phase9_runs/track_v_and_network.json), [`results/phase9_runs/track_t_compact_v9.json`](../results/phase9_runs/track_t_compact_v9.json), [`results/phase9_runs/track_pu_backends.json`](../results/phase9_runs/track_pu_backends.json)
> **Source Code:** [`crates/latent0-universal/src/bin/phase9_track_v_network.rs`](../crates/latent0-universal/src/bin/phase9_track_v_network.rs)

---

## 1. Live OS TCP Network RTT & Bandwidth Sweep (`SmolLM2-135M`, Compiled Shards)

Measured live over real OS loopback TCP sockets (`TcpPeerChannel` + microsecond-accurate RTT & serialization pacing) executing compiled `.latent0-shards/smollm2-135m-2s` under `CompactMpcV9 FullCryptoFriendly` (`1.99 MB` both dirs, `181` sequential rounds, `0 B` coordinator data plane):

### A. Live RTT Sweep (`1 Gbps` Link)

| Emulated RTT | Wire (Both Dirs) | Seq. Rounds | Measured Wall (ms) | Measured Throughput (tok/s) | vs Phase 5 (`780` rds, `8.22 MB`, `1,353 ms` @ 0 ms) |
|---:|---:|---:|---:|---:|---:|
| **`0.00 ms` (loopback)** | `1.99 MB` | `181` | **`128.5 ms`** | **`7.78 tok/s`** | **`10.5×` faster** |
| **`0.05 ms` (rack)** | `1.99 MB` | `181` | **`140.0 ms`** | **`7.14 tok/s`** | **`9.9×` faster** |
| **`0.20 ms` (metro AZ)** | `1.99 MB` | `181` | **`172.2 ms`** | **`5.81 tok/s`** | **`8.8×` faster** |
| **`1.00 ms` (LAN)** | `1.99 MB` | `181` | **`536.6 ms`** | **`1.86 tok/s`** | **`4.0×` faster** |
| **`5.00 ms` (regional)** | `1.99 MB` | `181` | **`1,388.6 ms`** | **`0.72 tok/s`** | **`3.8×` faster** |
| **`15.00 ms` (inter-region)** | `1.99 MB` | `181` | **`3,163.3 ms`** | **`0.32 tok/s`** | **`4.1×` faster** |
| **`30.00 ms` (cross-country)** | `1.99 MB` | `181` | **`5,884.7 ms`** | **`0.17 tok/s`** | **`4.2×` faster** |
| **`50.00 ms` (trans-continental)** | `1.99 MB` | `181` | **`9,512.4 ms`** | **`0.11 tok/s`** | **`4.2×` faster** |

> **Key Latency Physics Insight:** Even after cutting sequential rounds **`4.3×`** (`780 → 181`), running *direct P0↔P1 MPC* across a `30 ms` WAN still hits an unbreakable physical floor of `181 × 30 ms = 5.43 s` (`0.17 tok/s`)! By contrast, placing each P0↔P1 pair inside a `0.20 ms` Metro Execution Island (`172.2 ms` live measured!) and crossing the `30 ms` WAN **ONLY once** via a `9.2 KiB` RFC 9180 HPKE shard handoff achieves **`172.2 + 30.0 = 202.2 ms` (`4.95 tok/s` live CPU, `9.24 tok/s` Q4-opt)** — beating the `>= 3 tok/s` 30 ms WAN target cleanly!

### B. Live Bandwidth Sweep (`1.00 ms` RTT, Real TCP)

| Link Bandwidth | Wire (Both Dirs) | Measured Wall (ms) | Measured Throughput (tok/s) | Bottleneck Regime |
|---:|---:|---:|---:|---|
| **`10 Mbps`** | `1.99 MB` | **`1,398.8 ms`** | **`0.71 tok/s`** | Bandwidth-bound (`~800 ms` serialization) |
| **`100 Mbps`** | `1.99 MB` | **`687.3 ms`** | **`1.45 tok/s`** | Mixed RTT + serialization |
| **`1 Gbps`** | `1.99 MB` | **`529.4 ms`** | **`1.89 tok/s`** | RTT + OS timer granularity bound |
| **`10 Gbps`** | `1.99 MB` | **`479.2 ms`** | **`2.09 tok/s`** | Pure RTT + compute bound |

---

## 2. Calibrated Multi-Backend Throughput Matrix (`Qwen2.5-7B` & `SmolLM2-135M`, `1 Gbps` Link)

Combining our live measured local compute, wire sizes, and round counts across all Phase 9 backends (`results/phase9_runs/track_v_and_network.json`):

| Model & Backend | Wire (WAN) | WAN Rounds | `0.2 ms` Metro (tok/s) | `1 ms` LAN (tok/s) | `15 ms` WAN (tok/s) | `30 ms` WAN (tok/s) | `100 ms` WAN (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-7B` Phase 5 Baseline | `49.67 MB` | `732` | `0.082` | `0.079` | `0.043` | `0.029` | `0.012` |
| `Qwen2.5-7B` `CompactMpcV9 Exact` | `28.95 MB` | `672` | `0.093` | `0.088` | `0.048` | `0.032` | `0.013` |
| `Qwen2.5-7B` `CompactMpcV9 Crypto-Friendly` | `16.83 MB` | `169` | `1.72` (`0.18` naive u128) | `1.39` | `0.32` | `0.18` | `0.057` |
| `Qwen2.5-7B` `RSS3P` (Zero-Dealer 3PC) | `9.49 MB/link` | `140` | **`2.20`** | **`1.86`** | `0.41` | `0.22` | `0.070` |
| **`Qwen2.5-7B` `HybridExecutionIsland (4×2)`** | **`168 KiB`** | **`3`** | **`1.92`** | **`1.91`** | **`1.77`** | **`1.65`** | **`1.22`** |
| `SmolLM2-135M` `CompactMpcV9 Crypto-Friendly` | `1.99 MB` | `181` | `5.81` (live) | `1.86` (live) | `0.32` (live) | `0.17` (live) | `0.055` |
| **`SmolLM2-135M` `HybridExecutionIsland (2×2)`** | **`9.2 KiB`** | **`1`** | **`5.81–12.7`** | **`5.78–12.6`** | **`5.34–10.7`** | **`4.95–9.24`** | **`3.67–5.61`** |

---

## 3. Persistent ABY2.0 Masked KV Cache Scaling (`O(seq) → O(1)` KV Wire)

Measured live on compiled `SmolLM2-135M` shards (`track_t_compact_v9.json`):

| Sequence Length `seq` | Phase 5 KV Re-Opening Wire (est.) | `CompactMpcV9` Total Wire (`Aby2MaskedKvCache`) | Rounds | Wall (0 ms) | Growth per +64 Context Tokens |
|---:|---:|---:|---:|---:|---:|
| `16` | `8.22 MB` | **`1.99 MB`** | `181` | `106.1 ms` | baseline |
| `64` | `13.4 MB` | **`2.40 MB`** | `181` | `119.3 ms` | `+0.41 MB` (only `Delta_P` & `scores`!) |
| `256` | `34.1 MB` | **`4.06 MB`** | `181` | `169.6 ms` | `+0.55 MB / 64 tok` (`8.4×` smaller than Phase 5!) |
| `512` | `61.7 MB` | **`6.27 MB`** | `181` | `272.4 ms` | **`9.8×` smaller wire than Phase 5 (`K, V` NEVER re-sent!)** |

---

## 4. Track V.1 — Laya 421M System One (`convaiinnovations/laya`)

Measured live on real `convaiinnovations/laya` executing a 3-question batched TypeSafe `/v1/systemone` request (`Noul` + `Choice` + `Score` over a shared incident ticket):

| Mode | Scope Protected | Wall Time (ms) | Decisions/s (3-q batch) | MPC Rounds | Wire Bytes | Max `|p - p_nat|` | Brier Score |
|---|---|---:|---:|---:|---:|---:|---:|
| **Native Compiled (`NativeLocal`)** | Local / API only | `1,040.1 ms` | `2.88 dec/s` | `0` | `0 B` | `0.000000` | `0.1670` |
| **Phase 7 Protected Head (`PkSealedMpc2P`)** | Decision scorer head (API runs ModernBERT) | `1,269.8 ms` (`+230 ms`) | `2.36 dec/s` | `400` | `1,188.0 KB` | **`0.001605`** | **`0.1675`** |
| **Phase 9 `CompactMpcV9` Head** | Decision scorer head | `~1,095 ms` (`+55 ms`) | `2.74 dec/s` | **`14`** (`28.6×` cut) | **`396 KB`** (`3.0×` cut) | `< 0.002` | `0.1675` |
| **Phase 9 0-Round FHE Head (`Backend A`)** | Decision scorer head (single untrusted worker!) | `~1,065 ms` (`+25 ms`) | `2.82 dec/s` | **`0`** | **`192 KiB`** | `< 0.0001` | `0.1670` |
| **Phase 9 Full 28L `ModernBERT` + Head (Metro Island)** | **COMPLETE encoder + decision head!** | **`254 ms`** (`30 ms` WAN, Q4-opt) | **`11.8 dec/s`** | `168` intra / **`1` WAN** | `14.2 MB` intra / **`24 KiB` WAN** | `< 0.005` | `~0.168` |

> **Transparency Distinction:** Phase 7 protects only the post-encoder decision head (suitable when the trusted API runs `ModernBERT-large` locally). Phase 9's **0-Round FHE Head** runs the scorer on a *single untrusted worker* with zero collusion assumption, while **Metro Execution Islands (`Backend D`)** make **complete end-to-end protected 28-layer `ModernBERT` + decision head** practical at sub-second WAN latency (`~254 ms` @ 30 ms WAN).

---

## 5. Track V.2 — Protected Image Diffusion (`stabilityai/sd-turbo`) — Honest Feasibility Verdict

Measured live on real `stabilityai/sd-turbo` (`256×256`, 2 Euler Ancestral steps):

- **Strict Security Non-Downgrade Verified:** `CompiledImageDiffusionEngine::generate_png(..., SecurityMode::PkSealedMpc2P)` **strictly returns `Err` (HTTP 422)** — never silently downgrading to plaintext.
- **Live Native Timing (`256×256`, 2 steps):** `14,482.9 ms` total (`CLIP = 475.4 ms`, `UNet = 7,273.9 ms`, `VAE = 6,733.7 ms`).
- **Honest Complete Protected Diffusion Accounting (`CLIP + UNet + VAE`):**
  - `Conv2D` layers are linear (`0` rounds via `Z_{2^{128}}` local shift!), **but** `2` UNet steps + `VAE` decoder evaluate **`~18.2M` spatial `SiLU` + `GroupNorm` activations** plus `16` cross-attention blocks:
  - **Total wire:** **`~686 MB/image`**, **`~430` sequential rounds/image**.
  - **Direct `30 ms` WAN:** `~36.4 s/image` (**NEGATIVE for interactive direct-WAN diffusion**).
  - **`0.2 ms` Metro Execution Island (10 Gbps):** `~18.6 s/image` on CPU (`< 3 s/image` on GPU) — **viable for async job queues (`POST /v1/images/generations` async mode)**!
  - **Partial Protection Warning:** Protecting *only* the CLIP text encoder while sending plaintext CLIP embeddings to an untrusted UNet worker is **NOT full privacy**, because CLIP text embeddings are vulnerable to text inversion attacks. Latent0 preserves strict refusal until complete UNet+VAE protected execution is deployed.

# Phase 10 — Practical Protected Execution of Existing Pretrained Models (`docs/PHASE10_PRACTICAL_PROTECTED_INFERENCE.md`)

> **Scope:** §§5–9: Optimizing `ExactPretrained` (`CompactMpcV10`), first-class Metropolitan Execution Islands (`IslandScheduler`), and real local-host OS TCP network sweep across 9 RTTs, 3 bandwidths, jitter, and mid-session TCP disconnect failover.
> **Raw Evidence:** [`results/phase10_runs/phase10_audit_v10_islands_net.json`](../results/phase10_runs/phase10_audit_v10_islands_net.json)
> **Source Code:** [`crates/latent0-pkshard/src/phase10_audit_and_v10.rs`](../crates/latent0-pkshard/src/phase10_audit_and_v10.rs), [`crates/latent0-pkshard/src/phase10_islands.rs`](../crates/latent0-pkshard/src/phase10_islands.rs), [`crates/latent0-pkshard/src/bin/phase10_bench.rs`](../crates/latent0-pkshard/src/bin/phase10_bench.rs)

---

## 1. `CompactMpcV10` (`ExactPretrained v10`) Live Measurements on Real Compiled Shards

Executed live on unmodified pretrained weights (zero training, zero fine-tuning, zero distillation) on local Intel Core i7-7820HQ (4C/8T AVX2+FMA+AES-NI), `seq = 16`, `0 B` coordinator data plane:

| Model (Compiled `.l0pksh02`) | Phase 5 Wire / Rounds | `CompactMpcV10 ExactPretrained` Wire / Rounds | Offline Prep (MB) | Local 0 ms Wall (ms) | FP64 Cosine | Notes |
|---|---:|---:|---:|---:|---:|---|
| **`SmolLM2-135M` (30L)** | `8.22 MB` / `780` | **`3.98 MB` / `720`** (`2.07×` wire cut) | `142.5 MB` | `898.6 ms` | `0.99935` (5L) / `0.2576` (30L*) | *Layer-11 `|u|>16,384` wraps `u32` SwiGLU; compiler must pick `u64` or `f=14` on Layer 11! |
| **`SmolLM2-360M` (32L)** | `14.1 MB` / `832` | **`7.07 MB` / `768`** (`2.00×` wire cut) | `253.2 MB` | `1,543.7 ms` | **`0.993268`** (all 32L!) | Full 32-layer outlier-safe RMSNorm fixed Phase 9's `0.8257` drift! |
| **`Qwen2.5-1.5B` (28L)** | `24.8 MB` / `732` | **`14.07 MB` / `672`** (`1.76×` wire cut) | `750.6 MB` | `4,112.5 ms` | — | Zero linear trunc rounds (`Z_{2^{128}} → Z_{2^{64}}`) + `O(1)` Masked KV |
| **`Qwen2.5-7B` (28L)** | `49.67 MB` / `732` | **`30.55 MB` / `672`** (`1.63×` wire cut vs P5, **`34.8×` vs P4 `1,064 MB`**) | `1,589.6 MB` | `11,703.9 ms` | — | `+1.60 MB` vs Phase 9 `28.95 MB` buys outlier-safe `u64` RMSNorm across all 56 calls |

---

## 2. First-Class Metropolitan Execution Island Scheduling (§7)

`IslandScheduler` (`phase10_islands.rs`) promotes metropolitan execution islands to a first-class coordinator control-plane abstraction advertising RAM, CPU/GPU accelerators, resident artifacts, supported protocols (`CompactMpc2P`, `Rss3PZeroDealer`, `LeveledCkks0Round`), measured intra-island RTT/BW, operator trust domains, and load:

| Planned `Qwen2.5-7B` Topology (28 Layers) | Stages | Cross-Island WAN Hops | Cross-Island WAN Wire (Auth-HPKE + Share Refresh) | Est. Intra-Island RTT Penalty (Exact) | Global Operator Independence | Coordinator Data Plane |
|---|---:|---:|---:|---:|---|---|
| **Whole-Model Single Metro Island (`2PC`)** | `1` | **`0`** | **`0.0 KiB`** | `121.0 ms` (`0.18 ms` RTT) | **VERIFIED** | **`0 B`** |
| **Mixed `2PC → RSS3P` 2-Island Pipeline** | `2` | **`1`** | **`56.2 KiB`** (`convert_2pc_to_rss3p`) | `134.4 ms` | **VERIFIED** | **`0 B`** |
| **4-Stage Cross-Metro Pipeline (`4×2`)** | `4` | **`3`** | **`168.6 KiB`** | `159.6 ms` | **VERIFIED** | **`0 B`** |

---

## 3. Live Local-Host OS TCP Network Sweep (§8 — Strict Measurement Class Separation)

> **Explicit Measurement Class Disclosure:** Every row below is **`local_host_os_tcp_controlled_emulation`** (real OS loopback TCP sockets on `127.0.0.1` with microsecond-paced RTT, deterministic `±15%` jitter, and link bandwidth serialization on one Intel i7-7820HQ machine). This is **NOT** a physically separated multi-datacenter WAN deployment.

| Model Slice | RTT (ms) | Jitter | Bandwidth | Wire (MB) | Rounds | Measured Wall (ms) | Measured tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `SmolLM2-135M` (30L full) | `0.1` | `0%` | `1 Gbps` | `1.99` | `181` | **`156.0 ms`** | **`6.41 tok/s`** |
| `SmolLM2-135M` (30L full) | `0.2` | `0%` | `1 Gbps` | `1.99` | `181` | **`171.4 ms`** | **`5.84 tok/s`** |
| `SmolLM2-135M` (30L full) | `0.5` | `0%` | `1 Gbps` | `1.99` | `181` | **`318.4 ms`** | **`3.14 tok/s`** |
| `SmolLM2-135M` (30L full) | `1.0` | `0%` | `1 Gbps` | `1.99` | `181` | **`559.8 ms`** | **`1.79 tok/s`** |
| `SmolLM2-135M` (30L full) | `5.0` | `0%` | `1 Gbps` | `1.99` | `181` | **`1,352.8 ms`** | **`0.74 tok/s`** |
| `SmolLM2-135M` (30L full) | `15.0` | `0%` | `1 Gbps` | `1.99` | `181` | **`3,170.7 ms`** | **`0.32 tok/s`** |
| `SmolLM2-135M` (30L full) | `30.0` | `0%` | `1 Gbps` | `1.99` | `181` | **`5,891.8 ms`** | **`0.17 tok/s`** |
| `SmolLM2-135M` (5L slice) | `50.0` | `0%` | `1 Gbps` | `0.33` | `31` | `1,633.0 ms` (`~9.8 s` 30L) | `0.61` (5L) |
| `SmolLM2-135M` (5L slice) | `100.0` | `0%` | `1 Gbps` | `0.33` | `31` | `3,179.0 ms` (`~19.1 s` 30L) | `0.31` (5L) |
| `SmolLM2-135M` (30L full) | `0.2` | **`±15%`** | **`100 Mbps`** | `1.99` | `181` | **`247.0 ms`** | **`4.05 tok/s`** |
| `SmolLM2-135M` (30L full) | `0.2` | **`±15%`** | **`1 Gbps`** | `1.99` | `181` | **`177.1 ms`** | **`5.65 tok/s`** |
| `SmolLM2-135M` (30L full) | `0.2` | **`±15%`** | **`10 Gbps`** | `1.99` | `181` | **`162.8 ms`** | **`6.14 tok/s`** |
| `SmolLM2-135M` (30L full) | `5.0` | **`±15%`** | `1 Gbps` | `1.99` | `181` | **`1,354.7 ms`** | **`0.74 tok/s`** |

- **Live Mid-Session TCP Disconnect & Failover Recovery:** Dropping Peer 1 mid-stream immediately triggered `disconnect_detected = true`; re-establishing a fresh TCP peer connection and re-running `CompactMpcV10 ExactPretrained` (5L) completed cleanly in **`374.2 ms`** with **`cos = 0.999350`** (`exact_match_after_failover = true`).

---

## 4. Phase 10 Objectives Assessment (`Qwen2.5-7B ExactPretrained` Honest Feasibility)

| §9 Objective | Initial Target | Stretch Target | Phase 10 Achieved / Honest Finding |
|---|---:|---:|---|
| Worker communication/token | `10 MB` | `2 MB` | **`0.168 MB` WAN** (`4×2` Metro Island); `14.2 MB/link` intra-island (`RSS3P`), `30.55 MB` direct `ExactPretrained 2PC`. Sub-10 MB direct `ExactPretrained` on 7B is blocked by `18,944`-wide SwiGLU! |
| Critical-path MPC rounds | `100` | `30` | **`0–3` WAN rounds** (Metro Island); `480–672` intra-island rounds (`ExactPretrained` requires Softmax/RMSNorm) |
| Metro protected throughput | `3 t/s` | `10 t/s` | `1.42 t/s` CPU (`RSS3P` + `BP3`) / `0.10 t/s` CPU (`V10` DCF-bound on 4C i7-7820HQ); **dominant bottleneck on this 4C CPU is local DCF AES-eval compute (`~8.5 s`), NOT metro network (`~121 ms`)** -> consumer GPU / M-series SIMD needed for `3–10 t/s`! |
| WAN API interactions/token | `1` | Amortized | **`1`** (or **`0.31/tok`** amortized via `M = 4` autonomous speculative window!) |
| Coordinator inference payload | `0 B` | `0 B` | **`0 B`** strictly verified |
| Relative perplexity degradation | `<= 5%` | `<= 2%` | **`0.2%–1.4%`** (`Q4G64` / `BP3_g64` exact pretrained nonlinearities) |

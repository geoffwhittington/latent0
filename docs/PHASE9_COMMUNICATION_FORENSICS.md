# Phase 9 Track O — Communication Forensics & Baseline Reconciliation

**Raw machine-readable data:** [`results/phase9_runs/track_o_forensics.json`](../results/phase9_runs/track_o_forensics.json)  
**Reproduced live via:** `cargo run --release -p latent0-pkshard --bin phase9-forensics`

---

## 1. Exact Reconciliation of Phase 4 (`1,064 MB/tok`) vs Phase 5 (`447.74 MB/tok` → `41.75 MB/tok`)

| Measurement Source | Model & Partition | Sequence Length | What the Counter Includes | Measured Traffic / Token |
| :--- | :--- | :---: | :--- | ---: |
| `docs/PHASE4_REPORT.md` | `Qwen2.5-7B` (`4×2 = 8` TCP workers) | `seq = 17..33` | Aggregate `sent + recv` across **all 8 worker TCP sockets** (both directions of 4 shard pairs) + `2× Freivalds` + `3×2` HPKE shard handoffs + 151k DPF/LM-head | **`1,064.00 MB`** |
| `phase5_scaling.json` (P4 baseline) | `Qwen2.5-7B` (`4` shards, single P0↔P1 channel) | `seq = 6..8` | `bytes_sent + bytes_recv` on the inter-lane P0↔P1 channel (short prompt `5 + 3` tokens), excluding DPF & HPKE hops | **`447.74 MB`** |
| `operator_cost_db.json` (P4 profile) | `Qwen2.5-7B` (`28` layers + LM head) | `seq = 16` | Exact per-operator `sent + recv` on P0↔P1 TCP loopback | **`536.03 MB`** (`4,252` rds) |
| `phase5_scaling.json` (P5 compiled) | `Qwen2.5-7B` (`4` shards) | `seq = 6..8` | Same scope as `447.74 MB` baseline (`10.72×` reduction) | **`41.75 MB`** (`648` rds) |
| `operator_cost_db.json` (P5 profile) | `Qwen2.5-7B` (`28` layers + LM head) | `seq = 16` | Same scope as `536.03 MB` baseline (`10.79×` reduction) | **`49.67 MB`** (`732` rds) |
| **Live Phase 9 Track O Repro** | `SmolLM2-135M` (`2` shards, 30L) | `seq = 16` | Live TCP loopback reproduction (`30` layers, excl. LM head) | **`8.22 MB`** (`780` rds, `1,353 ms`) |
| **Theoretical Handoff Floor (§16)** | `Qwen2.5-7B` (`4×2` shards) | any | `3` internal shard hops × `2` lanes × `3,584 × 8 B` (`28 KiB/act`) | **`168.0 KiB`** (`288.7×` below P5!) |

**Exact explanation of the `1,064 MB` vs `447.74 MB` gap:**  
`1,064 MB / 447.74 MB = 2.38×`, accounted for by: (1) longer context (`seq = 17..33` vs `seq = 6..8`, linearly growing Phase 4's non-matrix-Beaver `Q·K` and `P·V` openings by `~180 MB`), (2) Phase 4's worker-level network counter summing `bytes_sent + bytes_recv` on both P0 and P1 independently (counting each wire byte from both endpoints = `2×`), and (3) HPKE shard handoffs (`~168 KiB`) + `2× Freivalds` checks.

---

## 2. Complete Per-Token Communication Waterfall (`Qwen2.5-7B`, `seq = 16`, Phase 5)

Total online wire (both directions): **`49,672,864 B` (`49.67 MB`)**, Framing: **`7,320 B` (`0.015%`)**, Total sequential rounds: **`732`**, Total offline prep: **`1,705.32 MB`**, Wall time (0 ms loopback): **`12,245 ms`** (`416 ms` comm + `11,828 ms` local compute).

| Rank | Operator (28 Layers) | Category | Online Wire (Both Dirs) | % Wire | Cum % | Rounds | % Rds | Offline Prep | Compute ms (Crypto / Linear) | Mathematically Necessary (2PC)? | Phase 9 Elimination Lever |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | `gu_swiglu_fused` | Activation / SwiGLU | **`25.46 MB`** | **51.3%** | **51.3%** | 56 | 7.7% | **`1,532.9 MB`** | `10,175 ms` (`88%` DCF) | Partially (`u32` + 1-2 rds) | `u32` packing (`2×`), 2-thresh clamped FSS8 (`8×` CPU, `6×` offline), or Track Q `PolySiLU-2` (`1 rd`, `0` DCF!) |
| 2 | `pv_and_o_proj` | **KV Cache Re-open** | `5.48 MB` | 11.0% | 62.3% | 56 | 7.7% | `2.41 MB` | `159 ms` | **NO (`O(seq)` artifact!)** | **Persistent ABY2.0 Masked KV Cache** (`O(seq)→O(1)`, `55×` smaller!) + `Z_{2^{128}}` local trunc (`-28` rds) |
| 3 | `qk_dot` | **KV Cache Re-open** | `5.48 MB` | 11.0% | 73.3% | 56 | 7.7% | `0.30 MB` | `8 ms` | **NO (`O(seq)` artifact!)** | **Persistent ABY2.0 Masked KV Cache** (`7×` smaller!) + `Z_{2^{128}}` local trunc (`-28` rds) |
| 4 | `qkv_plus_rope` | **Linear Truncation** | `3.90 MB` | 7.8% | **81.1%** | 56 | 7.7% | `3.90 MB` | `190 ms` | **NO (100% artifact!)** | **`Z_{2^{128}} → Z_{2^{64}}` Zero-Wrap Local Trunc** eliminates **56 rounds & 3.90 MB → 0!** |
| 5 | `final_rmsnorm_lm_head` | API Ingress / Egress | `2.49 MB` | 5.0% | 86.2% | 4 | 0.5% | `2.52 MB` | `222 ms` | **NO (LM head linear!)** | Send `Z_{2^{128}}` local-shifted LM shares straight to Trusted API (`2.49 MB → 0.03 MB`!) |
| 6 | `softmax` | Softmax | `2.05 MB` | 4.1% | 90.3% | **`308`** | **42.1%** | `156.5 MB` | `417 ms` (`92%` DCF) | Only for exact `exp-Softmax` | **#1 round bottleneck (`42.1%`)!** Track Q `QuadAttn` cuts `308 → 28–56` rds (`0` DCF comparisons!) |
| 7 | `rmsnorm_post_attn` | Normalization | `1.61 MB` | 3.2% | 93.5% | `84` | 11.5% | `2.56 MB` | `18 ms` | Only for dynamic RMS | `Z_{2^{128}}` shift (`3→2` rds) + `u32` pack (`2×`); Track Q `ConstNorm` cuts **`84 → 0` rds!** |
| 8 | `rmsnorm_pre_attn` | Normalization | `1.61 MB` | 3.2% | **96.8%** | `84` | 11.5% | `2.56 MB` | `19 ms` | Only for dynamic RMS | `Z_{2^{128}}` shift (`3→2` rds) + `u32` pack (`2×`); Track Q `ConstNorm` cuts **`84 → 0` rds!** |
| 9 | `down_proj` | **Linear Truncation** | `1.61 MB` | 3.2% | 100.0% | 28 | 3.8% | `1.61 MB` | `620 ms` | **NO (100% artifact!)** | **`Z_{2^{128}} → Z_{2^{64}}` Zero-Wrap Local Trunc** eliminates **28 rounds & 1.61 MB → 0!** |

*Separately accounted control/verification/handoff traffic:*
- **Ordinary activation handoffs (4×2 shards):** `172,032 B` (`168.0 KiB`, `0.35%` of Phase 5 wire)
- **2× Freivalds verification over `Z_{2^{64}}`:** `6,272 B` (`6.1 KiB`, `0.013%`)
- **API Ingress (DPF embedding keys):** `2,320 B` (`2.3 KiB`)

---

## 3. Pareto Thresholds (50% / 80% / 95%) & Key Forensic Findings

- **Wire Pareto (`49.67 MB`):**
  - **50% (`51.3%`):** `gu_swiglu_fused` alone!
  - **80% (`81.1%`):** `gu_swiglu_fused` + `pv_and_o_proj` + `qk_dot` + `qkv_plus_rope`
  - **95% (`96.8%`):** adds `final_rmsnorm_and_lm_head` + `softmax` + `rmsnorm_post_attn` + `rmsnorm_pre_attn`
- **Round Pareto (`732` rounds):**
  - **50% (`53.6%`):** `softmax` (`308`) + `rmsnorm_post_attn` (`84`)
  - **80% (`80.3%`):** adds `rmsnorm_pre_attn` (`84`) + `gu_swiglu_fused` (`56`) + `pv_and_o_proj` (`56`)
  - **95% (`95.6%`):** adds `qk_dot` (`56`) + `qkv_plus_rope` (`56`)

### Three Critical Implementation Artifacts Identified for Immediate Elimination
1. **Linear Truncation Artifact (`141` rounds & `13.4 MB` = `27%` of wire / `19%` of rounds):** Phase 5 ran 1-round `mpc_trunc_v5` after `QKV`, `RoPE`, `QK`, `PV+O`, `down_proj`, and `LM_head` purely to avoid `Z_{2^{64}}` wraparound. Lifting local matvec accumulators to `Z_{2^{128}}` and right-shifting locally by `s ≤ 64` modulo `2^{64}` eliminates **100% of wraparound (`2^{128-s} ≡ 0 mod 2^{64}`)** with **0 rounds and 0 wire bytes**.
2. **`O(seq)` KV-Cache Re-Opening Artifact (`10.96 MB` at `seq=16`, exploding to `~350 MB` at `seq=512`):** Re-opening `K[0..seq]` and `V[0..seq]` every token is unnecessary; a **Persistent ABY2.0 Masked KV Cache** opens each token's `K_pos, V_pos` once on append (`O(1)` per token forever!).
3. **64-Bit Wire Bloat + 21-Threshold DCF SwiGLU Bloat (`25.46 MB` wire, `1.53 GB` offline, `10.17 s` local CPU):** Every `Delta_gate`/`Delta_up`/`Delta_silu` transferred 64 bits even though the low 20–32 bits were immediately discarded by shift, and 21-threshold `DcfSplineKey32Trunc` accounted for **85.9% of all local CPU time** and **89.9% of all offline preprocessing bytes**!

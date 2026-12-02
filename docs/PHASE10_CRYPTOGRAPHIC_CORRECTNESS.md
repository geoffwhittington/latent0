# Phase 10 — Cryptographic Correctness & Security Audit (`docs/PHASE10_CRYPTOGRAPHIC_CORRECTNESS.md`)

> **Scope:** §4 Focused cryptographic audit of Phase 9–10 mechanisms: `Z_{2^{128}} → Z_{2^{64}}` local shift, `u32` narrow packing, `Aby2MaskedKvCache`, `RSS3P` (ABY3), `CKKS` RLWE parameter estimation, cross-island share refresh, sender-authenticated HPKE, and active-malicious SPDZ MAC verification.
> **Raw Evidence:** [`results/phase10_runs/phase10_audit_v10_islands_net.json`](../results/phase10_runs/phase10_audit_v10_islands_net.json)
> **Source Code:** [`crates/latent0-pkshard/src/phase10_audit_and_v10.rs`](../crates/latent0-pkshard/src/phase10_audit_and_v10.rs), [`crates/latent0-pkshard/src/phase10_islands.rs`](../crates/latent0-pkshard/src/phase10_islands.rs)

---

## 1. Formal Correctness Proof: `Z_{2^{128}} → Z_{2^{64}}` Zero-Wrap Local Truncation

### Mathematical Specification
- **Representation:** Fixed-point signed integer `x in Z` with `|floor((x + 2^{s-1}) / 2^s)| < 2^{63}` and shift `1 <= s <= 64`, encoded in two's complement modulo `2^{128}` as `X = x mod 2^{128} in [0, 2^{128})`.
- **Share Generation:** Uniform additive sharing `s_0 <-$ Z_{2^{128}}`, `s_1 = (X - s_0) mod 2^{128}` (for 3PC RSS3P: `s_0, s_1 <-$ Z_{2^{128}}`, `s_2 = (X - s_0 - s_1) mod 2^{128}`).
- **Local Truncation Operation (`local_trunc_z128_to_z64`):**
  - Party 0: `y_0 = ((s_0.wrapping_add(1u128 << (s - 1))) >> s) as u64`
  - Party 1: `y_1 = (s_1 >> s) as u64`

### Exact Algebraic Proof (Zero Wraparound for ALL Shares — Including Adversarial Shares!)
Write `s_0' = (s_0 + 2^{s-1}) mod 2^{128}`. Over the integers `Z`, there exists `K in {0, 1, 2}` such that:
```text
s_0' + s_1 = (x + 2^{s-1}) + K * 2^{128}
```
Decompose by Euclidean division by `2^s`:
- `s_0' = q_0 * 2^s + r_0` (`0 <= r_0 < 2^s`)
- `s_1  = q_1 * 2^s + r_1` (`0 <= r_1 < 2^s`)
- `x + 2^{s-1} = q_x * 2^s + r_x` (`0 <= r_x < 2^s`)

Since `(r_0 + r_1) ≡ r_x (mod 2^s)` and `0 <= r_0 + r_1 < 2 * 2^s`, we have `r_0 + r_1 = r_x + c * 2^s` with **carry `c in {0, 1}`**. Substituting and dividing by `2^s`:
```text
q_0 + q_1 = q_x - c + K * 2^{128 - s}
```
Reducing both sides modulo `2^{64}`: since `1 <= s <= 64`, we have **`128 - s >= 64`**, so **`2^{128 - s} ≡ 0 (mod 2^{64})`**! Therefore:
```text
(y_0 + y_1) mod 2^{64} = (q_x - c) mod 2^{64},   c in {0, 1}
```
- **Individual share wrap:** `s_0` wrapping `2^{128}` (either during addition of `2^{s-1}` or in `s_0 + s_1`) changes `K` by `±1`, which multiplies `2^{128-s} ≡ 0 (mod 2^{64})` and **vanishes identically**!
- **Signed representation:** Two's complement mod `2^{128}` maps negative `x` to `2^{128} + x`, shifting `K` by `+1` and again vanishing mod `2^{64}`.
- **Required range assumption:** ONLY that the shifted output `q_x - c` fits in signed `i64` (`[-2^{63}, 2^{63}-1]`), i.e., `|x| < 2^{63+s} - 2^s`.
- **Rounding / carry error:** Strictly `c in {0, 1}` (`<= 1` LSB) for 2PC; strictly `c in {0, 1, 2}` (`<= 2` LSB) for 3PC RSS3P.
- **Confidentiality:** Purely local deterministic function of each party's own share — **0 bits leaked**.

### Exhaustive & Adversarial Verification (`phase10_exhaustive_small_ring_and_adversarial_z128_truncation_audit`)

| Test Domain | Total Cases Verified | Large Wraparound Failures | Max LSB Error | Status |
|---|---:|---:|---:|---|
| Exhaustive small ring `Z_{256} → Z_{16}` (`s = 1..4`, ALL `256` shares × ALL valid `x`) | **`108,544`** | **`0`** | **`1` LSB** | **PROVEN** |
| Adversarial + randomized `Z_{2^{128}} → Z_{2^{64}}` 2PC (incl. `s_0 in {0, 1, 2^{127}, 2^{128}-1}`) | **`50,720`** | **`0`** | **`1` LSB** | **VERIFIED** |
| Adversarial + randomized `Z_{2^{128}} → Z_{2^{64}}` 3PC RSS3P | **`50,000`** | **`0`** | **`2` LSB** | **VERIFIED** |

---

## 2. Audit of Narrow 4-Byte `u32` Packing & Phase 9 Outlier Bug Fix

- **Root Cause Found in Audit:** `u32` `msb`-corrected openings (`u = (x + 2^{30}) + a mod 2^{32}`) require **`|x| < 2^{30}`** (`±16,384` at `f = 16`). While 0-bit leakage holds for ALL `x`, values with `|x| >= 16,384` silently wrap `2^{31}`.
- **Real-Weight Impact Measured:**
  - Upgrading RMSNorm Round 1 to **`OutlierSafeRmsPrepV10` (`u64`, range `±2^{61} ≈ ±35 trillion`)** immediately lifted **32-layer `SmolLM2-360M` `CompactMpcV10 ExactPretrained`** from `cos = 0.8257` (Phase 9) to **`cos = 0.993268`**!
  - Isolated Layer-11 spike test (`phase10_outlier_safe_rmsnorm_v10_handles_24120_layer11_spike`, injecting `x[42] = -24,120.125`) passed with **`cos > 0.9999`**!
  - **Remaining Honest Finding on `SmolLM2-135M` 30L:** Even with `u64` RMSNorm, `SmolLM2-135M` has `cos = 0.99935` on 5 layers but drops to `cos = 0.2576` across all 30 layers because `SmolLM2-135M`'s Layer-11 outlier also exceeds `±16,384` inside `CompactMulU32` (`SwiGLU` `silu(g) * u` at `f = 16`). **Mandatory Compiler Rule:** Compile-time calibration range analysis MUST select `u64` (or `f = 14`, range `±65,536` in `u32`) on any layer whose calibrated max activation exceeds `8,192` (`2×` safety margin).

---

## 3. Honest Lattice Security Estimator Audit of CKKS / RLWE Parameters

> **Audit Correction to Phase 9:** Phase 9 informally cited HE Standard Table 1 (`log2(Q) <= 109` at `N = 4096`) as "`>= 128-bit` PQ". Phase 10 implemented an explicit ADPS16 / Albrecht primal uSVP BKZ Core-SVP estimator (`estimate_rlwe_security`) + exact **CDT Discrete Gaussian (`sigma = 3.2`)** replacing Phase 9's approximate Irwin-Hall sum.

| Ring `N` | `log2(Q)` | Secret Dist. | Est. BKZ `beta` | Classical BDGL16 (`0.292β+16.4`) | Classical Core-SVP (`0.292β`) | Quantum Core-SVP (`0.265β`) | Honest Production Verdict |
|---:|---:|---|---:|---:|---:|---:|---|
| `4096` | `109` | ternary `{-1,0,1}` | `336` | `114.5 b` | `98.1 b` | `89.0 b` | **REJECTED** (< 128b under primal uSVP) |
| `4096` | `100` | ternary `{-1,0,1}` | `382` | `127.9 b` | `111.5 b` | `101.2 b` | **BORDERLINE / NOT 128b PQ** (Phase 9 corrected!) |
| `4096` | `88` | ternary `{-1,0,1}` | `459` | **`150.4 b`** | **`134.0 b`** | `121.6 b` | `>= 128b` Classical Core-SVP, `< 128b` Q-CoreSVP |
| **`8192`** | **`180`** | ternary `{-1,0,1}` | `435` | **`143.4 b`** | `127.0 b` | `115.3 b` | `>= 128b` Classical BDGL16 |
| **`8192`** | **`160`** | ternary `{-1,0,1}` | `515` | **`166.8 b`** | **`150.4 b`** | **`136.5 b`** | **PRODUCTION `>= 128b` BOTH Classical & Quantum PQ** |
| **`8192`** | **`100`** | ternary `{-1,0,1}` | `975` | **`301.1 b`** | **`284.7 b`** | **`258.4 b`** | **HIGH-MARGIN `> 256b` PQ (Used in Phase 11–12 CKKS!)** |

---

## 4. Additional Security Mechanisms Audited & Hardened in Phase 10

| Property | Status | Implementation / Verification |
|---|---|---|
| **Persistent `Aby2MaskedKvCache` freshness** | **Audited & Enforced** | Fresh `b_k[pos], b_v[pos]` per `(session, layer, pos)` + fresh `a_q[t], c_qk[t,pos]` per token; session dealer zeroizes masks on close; failover requires fresh share refresh + disjoint operator |
| **Cross-island share refresh** | **Implemented & Tested** | `refresh_shares_z64` adds/subtracts fresh `r` before every island boundary (`phase10_authenticated_hpke_hop_and_cross_island_share_refresh`) |
| **HPKE sender authentication** | **Upgraded & Tested** | Phase 9 Base-mode HPKE lacked sender auth; Phase 10 adds Ed25519 signature over `(enc || aad || ct)` (`seal_authenticated_hop`/`open_authenticated_hop`), rejecting spoofed workers |
| **Nonlinear active integrity (SPDZ MAC)** | **Implemented & Tested** | `SpdzMacContext` (odd `alpha in Z_{2^{64}}`) catches 1-LSB active tampering in nonlinear outputs (`phase10_spdz_mac_catches_1lsb_nonlinear_tampering`), closing the linear-only Freivalds gap |
| **`RSS3P` (ABY3) dealer-free audit** | **Audited** | Zero offline dealer (`96 B` pairwise PRG seeds negotiated via authenticated X25519); honestly documents stronger `1-of-3` honest-majority non-collusion assumption & optional active MAC overhead (`~1.1×` wire) |
| **Global cross-island operator independence** | **Implemented & Tested** | `IslandScheduler` tracks lane-0 vs lane-1+ operator sets across ALL stages/islands and rejects flipped or overlapping collusion paths (`phase10_island_scheduler_rejects_cross_island_operator_collusion`) |
| **Mixed-backend conversion (`2PC ↔ RSS3P`)** | **Implemented & Tested** | `convert_2pc_to_rss3p` (`24 B/elem`) and `convert_rss3p_to_2pc` (`16 B/elem`) preserve bit-exact secrets with fresh randomness and `0` extra rounds (`phase10_mixed_backend_2pc_rss3p_roundtrip_is_bit_exact`) |

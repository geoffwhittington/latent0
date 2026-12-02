# Phase 6: Sparse MoE Execution & Privacy Analysis (`Qwen3-30B-A3B`)

## 1. Current Dense MoE Execution in Latent0

In Latent0's strict-privacy secret-sharing protocol (`crates/latent0-engine/src/full.rs`, `ss.rs`, and `crates/latent0-research/src/model.rs`), Mixture-of-Experts (MoE) models execute via **Option B (Dense View + Client-Side Secret Gating)**:

- **Architecture (`Qwen/Qwen3-30B-A3B`):**
  - `num_hidden_layers = 48`, `hidden_size = 2048`, `num_experts = 128`, `num_experts_per_tok = 8`, `moe_intermediate_size = 768`.
  - Dense stacked MLP intermediate width: $W_{\text{dense}} = 128 \times 768 = 98,304$ columns.
  - Total parameters: **30.5B** (29.0B in MoE MLPs = **95.1%**, 1.5B in attention + embeddings/head).
  - Active parameters per token: **3.3B** (only `8 / 128 = 6.25%` of expert weights contribute to any token!).
- **Current execution flow per layer ($l \in 0..48$):**
  1. `Op::Qkv` and `Op::O`: standard attention projections (`~1.0B` params across 48 layers).
  2. `Op::Gu`: workers multiply secret-shared $x$ against **all 128 stacked experts' `gate_proj` + `up_proj`** ($196,608 \times 2048$).
  3. **Client-side gating (`moe_gate_acts`):** the client holds the tiny public router matrix (`128 × 2048`) in its thin client bundle, computes top-8 softmax gates locally in `< 0.05 ms`, multiplies the 8 selected experts' activations by their gate weights, and **zeros out all 120 unselected experts' activations** (`92,160` zeros).
  4. `Op::Down`: the client secret-shares the full `98,304`-element vector (unselected experts are fresh uniform random shares of `0` in $\mathbb{F}_P$) and workers multiply against **all 128 stacked experts' `down_proj`** ($2048 \times 98,304$).
- **Measured `i16` baseline (`bench-hosted-qwen3-30b-a3b-9w`, 9× `c3-standard-8`):**
  - Decode: **`0.079 tok/s` (`12,723 ms/tok`)**, `193` rounds/tok, `~61 GB` `i16` weights (`~18.7 GB` `q4_g32`), `4.30 GB` wire bytes over 4 tokens (`~1.07 GB/tok` total across prefill+decode; `~300+ MB/tok` decode wire traffic dominated by the `196,608`-wide `Gu` replies and `98,304`-wide `Down` uploads!).
  - **Privacy guarantee:** **Information-theoretic Shamir privacy.** Because every unselected expert receives uniformly random shares of `0` and all 128 experts are always executed identically, any collusion of $\le t$ workers learns **zero bits** about which experts were selected.

---

## 2. Anatomy of True Sparse MoE Execution (8 of 128 Experts)

If workers execute only the selected expert subset $S_l \subset \{0, \dots, 127\}$ ($|S_l| = k = 8$):

### 2.1 Compute & Wire Traffic Reduction
| Component per layer (`Qwen3-30B-A3B`) | Dense (`128/128` experts) | True Sparse (`8/128` experts) | Reduction |
|---|---:|---:|---:|
| MoE `Gu` + `Down` weight bytes (`q4_g32`) | `340.8 MB` | `21.3 MB` | **16.0×** |
| Total model active weights / token (`q4_g32`) | `~17.6 GB` | `~1.8 GB` (`1.02 GB` MoE + `~0.75 GB` attn+head) | **~9.8×** |
| `Gu` output elements / layer | `196,608` | `12,288` | **16.0×** |
| `Down` input elements / layer | `98,304` | `6,144` | **16.0×** |
| Attention + `lm_head` rounds | `97` rounds/tok | `97` rounds/tok | `1.0×` |
| Total sequential rounds / token | `193` rounds/tok | `193` rounds/tok | `1.0×` |

### 2.2 Expert-Specific Shard Addressing & Signed Manifest Binding
- **Zero-copy contiguous addressing:** In Latent0's existing dense-view manifest, expert $e \in \{0..127\}$ already occupies contiguous rows `[e*768 .. (e+1)*768]` of `gate`, `[98304 + e*768 .. 98304 + (e+1)*768]` of `up`, and contiguous columns `[e*768 .. (e+1)*768]` of `down` (all multiples of `Q4_GROUP_SIZE = 32`!).
- **Recommended manifest extension (for opt-in sparse):** Store each expert's `(gate_up, down)` either as:
  1. Explicit `experts` sub-regions (`rows: [e*768, (e+1)*768]`) with per-expert digests bound in the Ed25519-signed manifest, **or**
  2. Per-expert shards (`layers.{l}.e{e}` ≈ `2.66 MB` in `q4_g32`), enabling fine-grained LRU residency caching on low-RAM workers.
- **Exact Freivalds verification:** Because `r^T W` is linear across experts, precomputed Freivalds sets $(r_l, v_l)$ split cleanly by expert:
  - For `Gu`: client extracts the `2 × 768` sub-vector $r_{l,e}$ for each $e \in S_l$ and verifies $\sum_{e \in S_l} r_{l,e}^\top y_{l,e} = \big(\sum_{e \in S_l} v_{l,e}\big)^\top x \bmod P$.
  - For `Down`: client restricts $v_l$ to the `8 × 768` active columns $v_{l, S_l}$ and verifies $r_l^\top y = \sum_{e \in S_l} v_{l,e}^\top m_{l,e} \bmod P$.
  - **Soundness remains exact $\le 1/P$**, receipts remain Ed25519-signed with `expert_ids` bound into the transcript hash, and HMAC checkpoints remain unchanged.

### 2.3 Router Computation, Synchronization & Residency
- **Zero extra network rounds for routing:** The client **already** holds `router.weight` (`128 × 2048` FP32 = `1 MB/layer`, `48 MB` total) inside the thin client bundle! Computing `top_k(x · W_router^T)` takes `< 0.05 ms/layer` on the client right before issuing `Op::Gu`, so expert IDs `S_l` piggyback directly inside the `Op::Gu` and `Op::Down` request header with **0 extra RTTs**.
- **Expert residency & caching:** In `q4_g32`, all 48 layers of `Qwen3-30B-A3B` occupy only **`~17.6 GB`** total (`~5.9 GB/worker` across 3 pieces on `32 GiB` VMs, or `~17.6 GB` on a **single** `32 GiB` worker!). Thus 100% of all 6,144 experts remain hot in worker RAM (`0` cache misses, `0` disk reloads) while each token only reads `8/128` experts from DRAM.

---

## 3. Privacy & Security Impact of Sparse MoE Routing

### 3.1 Threat Model: Why Routing Disclosure Leaks Private Inputs
In strict Shamir privacy, workers see only uniformly random shares in $\mathbb{F}_P$ and learn **only** `(model_id, prompt_length, output_length)`.

If the client sends selected expert IDs $S_l \subset \{0..127\}$ to workers in plaintext:
1. **Direct Layer-0 Token Fingerprinting:** At layer 0, the router input is `RMSNorm(embed(token_id))` (deterministic function of the single input token, independent of context!). Even with `top_k = 8`, there are $\binom{128}{8} \approx 1.43 \times 10^{12}$ possible combinations — far larger than the `151,936`-token vocabulary! A passive worker with access to the public `embed_tokens` + `layer_0.router` table can **invert $S_0$ directly back to the exact input token ID** (or a tiny 1–3 token equivalence class) with **no access to activation shares at all**!
2. **Multi-Layer Semantic Fingerprinting:** Across all 48 layers, $(S_0, \dots, S_{47})$ leaks `48 × 40 ≈ 1,920` bits of context-dependent routing trace per token, revealing language, code vs prose, domain/topic, and high-frequency phrases.
3. **Conclusion:** Routing-disclosed sparse MoE **breaks input token confidentiality** against any single honest-but-curious worker. **It MUST NEVER be enabled by default.**

### 3.2 Evaluating Padded / Decoy Expert Selection (`k_eff = 8 + d`)
Suppose the client queries the `8` real experts plus `d` decoy experts (e.g., `d = 24` → `32/128` experts queried, `4×` compute reduction), zeroing out decoy contributions before `Op::Down`:
- **Layer-0 vulnerability persists:** Because `S_0` is a deterministic function of `token_id`, the worker checks which vocabulary tokens $v$ satisfy $S_0^{\text{true}}(v) \subseteq S_0^{\text{observed}}$ (`|S_0^{obs}| = 32`). For a random 32-subset of 128, the false-positive probability for any wrong token is $\binom{32}{8}/\binom{128}{8} = 7.3 \times 10^{-6}$, so across `151,936` vocab tokens only `~1.1` false tokens match on average! Even with **3× decoy padding (`32/128` experts)**, a passive worker STILL recovers the **exact layer-0 input token with ~50% unique identification** (and **~100% unique identification** when intersecting layers 0 and 1)!
- **Frequency & correlation attacks:** Across a 50-token prompt, real experts follow a skewed Zipf distribution while uniform decoys are flat; repeating words produce identical real subsets intersecting cleanly across decoy draws.
- **Honest verdict:** Naive padded/decoy selection **does NOT preserve Shamir privacy** (even at `d = 24` / `32/128` experts, layer-0 inversion succeeds!). To prevent layer-0 inversion via padding alone would require $k_{\text{eff}} \ge 96$–$112$ out of `128`, eliminating the speedup!
- **One narrow partial mitigation (Layer-0 Dense + Upper-Layer Padded):** Keeping layers `0..2` dense (`128/128`) prevents trivial single-token dictionary lookup from `embed(token)`, while upper layers (`3..47`) are contextual; however, upper-layer routing still leaks topic/language/semantic clusters and is **still NOT cryptographically private**.

### 3.3 What *IS* Strictly Privacy-Preserving?
1. **Strict Privacy Dense MoE (Current Default):** Workers execute all `128/128` experts. Zero routing metadata leaked. Accelerated by `q4_g32` (`~3.46×` smaller weights, lower RAM/compute) + multi-token speculative verification (where a batch of `k+1 = 5` tokens naturally activates `~30–40` distinct experts anyway).
2. **Strict Privacy + Oblivious Expert Linear-Combination / Wire Compression (Feasible Research Path):**
   - Workers still read all 128 experts (so compute remains $O(E)$ — preserving information-theoretic zero leakage of $S_l$), **OR**
   - Using 2-server **Distributed Point Functions (DPF)** / secret-shared one-hot expert selection vectors $\mathbf{u}_1, \dots, \mathbf{u}_8 \in \mathbb{F}_P^{128}$, workers compute the `8` selected experts' linear combination $\sum_{e=0}^{127} u_{j,e} W_e$ *inside* the worker before multiplying by $x$ (or use client-side secret-shared projection) — cutting **`Gu`/`Down` network bandwidth by `16×`** (`~300 MB/tok → ~25 MB/tok`) with **zero routing disclosure**, though worker compute remains `O(128)` (dense).
   - Alternatively, **Hardware TEE (Intel TDX / AMD SEV-SNP) + Oblivious RAM / Batched Multi-Tenant Routing** can hide per-user routing inside an attested enclave, but introduces hardware-trust assumptions outside Latent0's pure Shamir threat model.

---

## 4. Three-Way Comparison (`Qwen3-30B-A3B` with `q4_g32`, 9× `c3-standard-8`)

| Dimension | Option 1: Strict Privacy Dense MoE (**DEFAULT**) | Option 2A: Strict Privacy Wire-Compressed Dense / 2B: Padded-Decoy (`32/128`) | Option 3: Opt-In Routing-Disclosed Sparse (`8/128`, `--allow-routing-disclosure`) |
|---|---|---|---|
| **Shamir Privacy Guarantee** | **100% Preserved** (0 bits of routing leaked to $\le t$ workers) | **2A:** 100% Preserved (0 bits leaked) <br> **2B:** **WEAKENED** (layer-0 token inversion still succeeds at `32/128`; upper-layer semantic leakage) | **BROKEN FOR ROUTING METADATA** (layer-0 token ID & semantic trace exposed to any single worker; activations remain shared) |
| **Freivalds / Receipts / Manifest** | Exact ($\le 1/P$), Ed25519, HMAC | Exact ($\le 1/P$), Ed25519, HMAC | Exact ($\le 1/P$) on selected experts, Ed25519 (`expert_ids` signed), HMAC |
| **Active Expert Compute** | `128 / 128` (`1.0×`) | **2A:** `128 / 128` (`1.0×`) <br> **2B:** `32 / 128` (`4.0×` less MoE compute) | **`8 / 128` (`16.0×` less MoE compute; `~9.8×` less total weight read)** |
| **Wire Traffic / Token** | `~300 MB/tok` (`Gu`+`Down` dense) | **2A:** `~25 MB/tok` (`~12×` less wire) <br> **2B:** `~80 MB/tok` (`~3.8×` less wire) | **`~25 MB/tok` (`~12×` less wire)** |
| **Expected Decode Speed (`q4_g32`, est.)** | Measured in Phase 5B (dense `q4_g32` baseline) | **2A:** ~1.2–1.5× over dense (removes wire/serialize bottleneck only) <br> **2B:** ~3–3.5× over dense | **~6–10× over dense `q4_g32`** (shifts bottleneck from 30B MoE compute to 193-round RTT + 1.8 GB active compute) |
| **Worker RAM (`q4_g32`)** | `~17.6 GB` total (~`5.9 GB`/worker across 3 pieces) | Same (`~17.6 GB` total; all 128 experts stay resident) | Same (`~17.6 GB` total resident, or LRU cached on small nodes) |
| **Default Policy Recommendation** | **YES — Mandatory default for strict privacy** | **2A:** Worth pursuing for WAN bandwidth savings <br> **2B:** **Do NOT ship as "private"** (false sense of security) | **Explicit opt-in ONLY** (for non-confidential / public-routing workloads with explicit UX warning & flag) |

## 5. Security & Verification Assessment (7-Point Audit)

| Question | Exact Answer in Latent0 |
|---|---|
| **1. Are router decisions currently private?** | **YES (in `DenseStrict` default).** Client runs `router(x)` locally on private `x`, zeros unselected experts, and sends fresh uniform shares of `0` for unselected experts. Workers run all `128/128` experts identically — zero bits of routing metadata leaked to any $\le t$ colluding workers. |
| **2. Which parties observe selected expert IDs in sparse mode?** | Every worker executing layer $l$ receives the active row/column ranges for layer $l$ inside its Noise NK encrypted request. The blind coordinator never sees plaintext expert IDs (only ciphertext frame lengths, which reflect batch union size $|S_l|$). |
| **3. Does dispatching only selected experts leak information previously concealed?** | **YES — unambiguously.** Leakage profile expands from `(model_id, prompt_len, output_len)` to `(model_id, prompt_len, output_len, S_l per layer)`. At layer 0, `S_0 = top_k(router_0(RMSNorm(embed(token_id))))` is deterministic per input token, enabling dictionary inversion against the public embedding/router tables. |
| **4. Does top-k routing require reconstructing private activations on untrusted nodes?** | **NO.** In Latent0's client-aided architecture, the trusted client already owns and reconstructs its own activations for attention/RoPE/RMSNorm/SiLU. Top-k routing runs 100% locally on the client in `< 0.05 ms/layer` with **0 extra network rounds**; workers NEVER reconstruct activations. |
| **5. Does sparse execution change the Shamir trust threshold?** | **Split by data class:** Activation *values* (`x`, `m`, `y`) preserve exact Shamir degree-$t$ / $n$-party threshold privacy. Routing *metadata* (`S_l`) drops to threshold `0` for any worker assigned layer $l$ (unless layer $l$ is kept dense via `dense_prefix_layers`). |
| **6. Does Freivalds verification remain sound under conditional expert execution?** | **YES — exact $\le 1/P \approx 4.3 \times 10^{-19}$ soundness!** Per-expert `Gu` Freivalds vectors `v_e = r_{gate,e}^T W_{gate,e} + r_{up,e}^T W_{up,e} mod P` verify $\sum_{e \in S_l} r_e^\top y_e = (\sum_{e \in S_l} v_e)^\top x \bmod P$; dense `Down` Freivalds `(r, v)` restricts to active columns $r^\top y = \sum_{e \in S_l} v_e^\top m_e \bmod P$. Every request cryptographically commits to `(axis, ranges)` inside `inrec` -> `input_checkpoint_digest`, signed into each Ed25519 receipt, and logged in the HMAC checkpoint chain. |
| **7. Can malicious workers manipulate routing decisions to bypass computation?** | **NO.** Client computes `router(x)` locally on Freivalds-verified `Qkv`/`O` outputs (`1 - 1/P` checked *before* routing!). Workers cannot alter `S_l`, skip an active expert, substitute wrong weights, or forge receipts without being caught with probability $1 - 1/P$ and replaced. |

## 6. Implemented Architecture & Policy

1. **Strict-Privacy Dense MoE (`MoeRoutingMode::DenseStrict`) remains the immutable default.** Latent0 NEVER silently discloses expert IDs or weakens Shamir privacy.
2. **True Sparse MoE (`MoeRoutingMode::SparseRoutingDisclosed`, opt-in via `LATENT0_SPARSE_MOE=1` / `--sparse-moe`)** executes ONLY router-selected experts (plus any shared experts and dense leading layers) across both `q4_g32` (`Packed4x32` zero-spill AVX-512 VNNI / AVX2 / NEON) and `i16`:
   - Zero re-registration required (operates directly on existing signed `#unfused-q4` and `#unfused` shards).
   - Unselected expert shards/rows/columns are never loaded, read, multiplied, transmitted, reconstructed, or verified.
   - Optional defense-in-depth `LATENT0_SPARSE_MOE_DENSE_PREFIX=1` keeps layer 0 dense to block trivial single-token `embed(token)` lookup inversion while executing layers `1..47` sparsely.
3. **Do not ship padded/decoy sparse MoE as "strictly private":** our combinatorial analysis ($\binom{32}{8}/\binom{128}{8} = 7.3 \times 10^{-6}$) proves that even 4× decoy padding leaks exact layer-0 input tokens against a single passive worker.
4. **Strict-privacy future path:** Combine **`q4_g32` dense MoE + speculative decoding (`k=4..6`)** (amortizing dense expert reads across `k+1` tokens with zero routing disclosure) or DPF/oblivious linear-combination wire compression.

---

## 7. Measured GCP Multi-VM Benchmark Results (2026-11-23, commit `ea526f8a6a82`)

Controlled CPU-only multi-VM benchmark on **identical** signed manifest (`Qwen/Qwen3-30B-A3B#unfused-q4`, `sha256:b6d075f4de0dbeef57b50d0cc5192ff7d67cf8969a3ad4b152ebf0018be25008`, `17,479.5 MB`, `1,094` shards), identical separate GCE worker VMs (`3× c3-standard-8`, `cpu-8t-32g`) + `c3-standard-4` control plane in `europe-west1-b`, identical prompts (`text-short-next-token`, `text-decode-4`), identical 100% RAM residency, and unconditional Ed25519 + Freivalds verification:

| Metric | `i16` Dense MoE (`9× c3-standard-8`, historical) | `q4_g32` Dense MoE (`3× c3-standard-8`) | `q4_g32` True Sparse MoE (`3× c3-standard-8`, `--sparse-moe`) | Sparse vs Dense (`q4_g32`) |
|---|---|---|---|---|
| **Decode tok/s (once running)** | `0.079 tok/s` | `0.428 tok/s` | **`2.246 tok/s`** | **`5.25×` faster** (`28.5×` vs `i16`) |
| **Decode latency / token** | `12,723.0 ms/tok` | `2,336.4 ms/tok` | **`445.5 ms/tok`** | **`-80.9%` (`5.24×` faster)** |
| **Warm TTFT (`text-decode-4`)** | `113,376.2 ms` | `34,676.4 ms` | **`12,875.0 ms`** | **`2.69×` faster** |
| **End-to-end tok/s (`text-decode-4`)** | `0.026 tok/s` | `0.091 tok/s` | **`0.246 tok/s`** | **`2.70×` faster** |
| **Active experts / decode token** | `128 / 128` (`100%`) | `128 / 128` (`100%`) | **`8 / 128` (`6.25%`)** | **`16.0×` fewer** |
| **Active experts (`text-decode-4` prefill+decode)** | `110,592 / 110,592` (`331,776` matmuls) | `110,592 / 110,592` (`331,776` matmuls) | **`36,687 / 110,592`** (`110,061` matmuls) | **`3.01×` fewer overall** (`16.0×` in decode) |
| **Worker compute / decode token** | — | `980.8 ms/tok` (`gu`: `531.6`, `down`: `396.6`) | **`129.1 ms/tok`** (`gu`: `41.8`, `down`: `36.6`) | **`7.60×` faster** (`gu` `12.71×`, `down` `10.84×`) |
| **Network RTT + transfer / decode token** | — | `534.2 ms/tok` | **`137.0 ms/tok`** | **`3.90×` faster** |
| **Wire bytes / decode token** | — | `247.26 MB/tok` | **`30.55 MB/tok`** | **`8.09×` smaller (`-87.6%`)** |
| **Sequential distributed rounds / token** | `193` | `193` | `193` | Unchanged (`4×48 + 1`) |
| **Worker peak RAM (`VmHWM`)** | `20,089.3 MiB` (1/3 model) | `17,067.0 MiB` (full 30B) | **`16,980.6 MiB`** (full 30B) | 100% RAM resident, 0 evictions |
| **Verification failures / receipts** | `0 / 2,895` | `0 / 2,895` | **`0 / 2,895`** | Exact Freivalds ($\le 1/P$) preserved |
| **Sample output (`text-decode-4`)** | `"<think>\nOkay,"` | `"<think>\nOkay,"` | **`"<think>\nOkay,"`** | Bit-identical tokens |
| **Cloud cost per run** | `$1.0165` | `$0.1442` | **`$0.1167`** | **`-19.1%`** (`8.71×` cheaper than `i16`) |
| **Archive (`gs://runs.latent0.com`)** | — | [`bench-c3-q4-dense-30b-a3b-3w-21c5ba1e`](https://runs.latent0.com/2026/11/23/bench-c3-q4-dense-30b-a3b-3w-21c5ba1e/) | [`bench-c3-q4-sparse-30b-a3b-3w-22e0192f`](https://runs.latent0.com/2026/11/23/bench-c3-q4-sparse-30b-a3b-3w-22e0192f/) | Logged in `all.csv` |

### Post-Sparse Critical-Path Breakdown (`445.5 ms/tok` Decode)

With MoE FFN compute cut by `11.8×` (`928.2 → 78.4 ms/tok`) and decode wire bytes cut by `8.09×` (`247.3 → 30.55 MB/tok`), **worker compute is no longer the primary bottleneck**:

- **Network RTT + transfer:** `137.0 ms/tok` (**`30.8%`**) across `193` sequential rounds (`~0.71 ms/round` intra-zone RTT)
- **Worker computation:** `129.1 ms/tok` (**`29.0%`**) — `gu` `41.8 ms`, `down` `36.6 ms`, `qkv` `19.4 ms`, `o` `17.7 ms`, `lm_head` `13.6 ms`
- **Crypto + wire encode/serialize + Noise:** `91.7 ms/tok` (**`20.6%`**)
- **Scheduling + straggler sync:** `47.9 ms/tok` (**`10.8%`**)
- **Verification (Ed25519 receipts + Freivalds + HMAC checkpoint):** `31.5 ms/tok` (**`7.1%`**)
- **Client plaintext (RoPE, attention, RMSNorm, router, SwiGLU, argmax):** `30.1 ms/tok` (**`6.8%`**)

**Next highest-ROI engineering investment:** Combine **True Sparse MoE `q4_g32`** with **adaptive speculative decoding** (e.g., local 0.6B/1.7B draft verifying `k=4..6` tokens per pass) so all `193` sequential RTT barriers (`137 ms/tok` + `48 ms/tok` straggler sync) are amortized across `3.5–5` accepted tokens per pass — pushing 30B CPU-only verified inference toward **`~5–8+ tok/s`**.

---

## 8. Per-Token Sparse MoE (`TokenRows`/`TokenCols`) + Adaptive Speculative Decoding (2026-11-23, commit `8f81657d27ba`)

Testing speculative decoding (`Qwen/Qwen3-0.6B` AVX-512 INT8 `Q8Draft`, `35.6 ms/tok`, `83.3%` acceptance) immediately exposed two multi-token bottlenecks, both fixed and verified end-to-end on identical `3× c3-standard-8` + `c3-standard-4` GCP clusters (`text-short-next-token`, `text-decode-4`, `text-decode-32`, `0` verification failures):

1. **Batch-Union Explosion → Per-Token Sparse MoE (`TokenRows`/`TokenCols`, `233295c859a0`):** Multi-token sparse batches previously evaluated the union `U` of active experts for every token (`~23–95 / 128` experts per token), wasting ~65–90% of MoE compute and wire traffic in speculative passes and prefill. Switching to per-token sparse intervals (`TokenRows` for `Op::Gu`, `TokenCols` for `Op::Down`) with grouped-by-expert `Packed4x32` weight reuse (4t/2t/1t AVX-512 VNNI) and exact per-token Freivalds ($\le 1/P$) locked total expert evaluations to exact **`6.25%` (`8/128`) across all prefill and speculative passes**.
2. **Background `fvpool` Refill Starvation (`41ab89192237`):** Added a 1.5s idle debounce + between-layer yielding in `freivalds_sets_streamed` while `ACTIVE_SESSIONS > 0` and `pool.count() > 0`, eliminating background `17.5 GB` stream + `r^T W` CPU contention during live decode.
3. **Analytical Session-Fixed `adaptive_k_for_session` (`e5bf5abae6a2`, `41ab89192237`):** Wired prior-session `(verify_base_s, verify_per_tok_s, prior_alpha)` + prompt-independent startup `draft_step_s` into `adaptive_k_optimal` (`k = 0..8`, strictly fixed before decode, zero acceptance side-channel). On sub-ms GCP LAN it automatically selected `k = 2` (`width = 3`), beating both `k = 0` and `k = 4`; on WAN (`10–40 ms` RTT) it scales automatically to `k = 4..7`.

### Full Measured Progression on `Qwen/Qwen3-30B-A3B` (CPU-Only Distributed Shamir + Freivalds)

| Configuration (`Qwen/Qwen3-30B-A3B`, `0` verification failures) | Workers | Warm TTFT | End-to-End tok/s | Decode tok/s | Decode ms/tok | Decode Rounds/tok | Cloud Cost / Run | Archive (`runs.latent0.com`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`i16` Dense MoE** (baseline) | `9× c3-standard-8` | `113,376 ms` | `0.026 tok/s` | `0.079 tok/s` | `12,723 ms/tok` | `193.0` | `$1.0165` | — |
| **`q4_g32` Dense MoE** | `3× c3-standard-8` | `34,676 ms` | `0.091 tok/s` | `0.428 tok/s` | `2,336 ms/tok` | `193.0` | `$0.1442` | [`21c5ba1e`](https://runs.latent0.com/2026/11/23/bench-c3-q4-dense-30b-a3b-3w-21c5ba1e/) |
| **`q4_g32` Sparse MoE (batch-union)** | `3× c3-standard-8` | `12,875 ms` | `0.246 tok/s` | `2.246 tok/s` | `445.5 ms/tok` | `193.0` | `$0.1167` | [`22e0192f`](https://runs.latent0.com/2026/11/23/bench-c3-q4-sparse-30b-a3b-3w-22e0192f/) |
| **`q4_g32` Per-Token Sparse MoE (32t, no draft)** | `3× c3-standard-8` | **`3,703 ms`** | `1.582 tok/s` | `2.138 tok/s` | `467.7 ms/tok` | `193.0` | **`$0.1151`** | [`60b440f0`](https://runs.latent0.com/2026/11/23/bench-c3-q4-pertok-sparse-30b-3w-32t-60b440f0/) |
| **`q4_g32` Per-Token Sparse MoE + `Qwen3-0.6B` adaptive spec (`k=2`, 32t)** | `3× c3-standard-8` | `3,993 ms` | `1.646 tok/s` | `2.384 tok/s` | `419.4 ms/tok` | `72.4` | `$0.1251` | [`8fc08cf1`](https://runs.latent0.com/2026/11/23/bench-c3-q4-pertok-sparse-adapt-30b-3w-8fc08cf1/) |
| **`+` Priority 1: Crypto & Serialization (`ring` Noise NK, fused compact decode, streaming Shamir, `Full`-first dispatch)** | `3× c3-standard-8` | `3,476 ms` | `1.828 tok/s` | `2.667 tok/s` | `375.0 ms/tok` | `72.4` | `$0.2148` | [`03875677`](https://runs.latent0.com/2026/11/23/bench-c3-q4-p1-crypto-ser-30b-3w-03875677/) |
| **`+` Priorities 2 & 3: Async Checkpoint Chain, Overlapped Draft KV-Sync, SIMD Router, MoE TinyLFU, RTT-EMA Active Set (LAN)** | `3× c3-standard-8` | **`3,430–3,527 ms`** | **`1.827–1.858 tok/s`** | **`2.689–2.736 tok/s`** | **`365.4–371.8 ms/tok`** | **`72.4`** (`2.58×` fewer!) | `$0.079`/regime (`$0.7099` / 9 regimes) | [`7eb5ca61`](https://runs.latent0.com/2026/11/23/bench-c3-q4-p234-wan-sweep-30b-3w-v2-7eb5ca61/) |

---

## 9. Priorities 1–4: Crypto/Serialization, Barrier Reduction, Expert Residency & Real WAN Validation (`9c381a30` → `e7a667a`)

### Priority 1 — Crypto & Serialization Overhaul (`9c381a309cc0`, zero security/auth weakening)
Profiled on exact `Qwen3-30B-A3B` (`width = 3`, 193 rounds/pass) shapes (`crates/latent0-engine/tests/crypto_ser_profile.rs`), then measured end-to-end on identical `3× c3-standard-8` + `c3-standard-4` GCP clusters (`text-decode-32`, 100% bit-identical output, `0` verification failures across `9,264` receipts):
- **Hardware-accelerated Noise NK (`snow` `ring-accelerated`) + zero-copy / zero-`memset` `SecureWriter` & `SecureReader` + removed redundant outer `BufReader(1M)`/`BufWriter(1M)`** (`noise_decrypt_s`: `30.74 → 20.61 ms/tok`, `1.49×`; `noise_encrypt_s`: `6.53 → 4.54 ms/tok`, `1.44×`).
- **Fused lockstep branchless `compact_decode_packed_into` (`w <= 57` single `u64` unaligned load + 4096-chunk `rayon`) + zero-copy `parse_compute_owned`** (`serialize_down + reconstruct`: `18.20 → 10.16 ms/tok`, `1.79×`; microbench `3.35×` 1-thread / `4.31×` parallel).
- **Zero-alloc streaming & multiplication-free `make_seeded_shamir` (`t=2, n=3: f(3) = v + 3(s_2 - s_1)`, parallelized via `ChaCha20Rng::set_word_pos`)** (`crypto_share_s`: `13.61 → 8.59 ms/tok`, `1.58×`).
- **Hoisted `encode_scaled` (`round_ties_even` → hardware `vroundsd`, zero `powi`, zero `i128` division) + parallel large-output decode** (`encode_decode_s`: `20.87 → 13.92 ms/tok`, `1.50×`).
- **`Full`-first party dispatch + pre-encoded sparse descriptor + worker streaming `HashRecorder` + direct canonical `Receipt` JSON** (`sched_straggler_sync_s`: `43.17 → 28.37 ms/tok`, `1.52×`; `worker_sign_critical_s`: `5.00 → 3.13 ms/tok`, `1.60×`).
- **Measured End-to-End LAN Gain:** `2.384 → 2.667 tok/s` (`+11.9%` decode, `419.4 → 375.0 ms/tok`), e2e `1.646 → 1.828 tok/s`, warm TTFT `3.99s → 3.48s`.

### Priorities 2 & 3 — Barrier Reduction, Draft Overlap & Expert Placement (`808dfabb503f`)
- **Async Pipelined `CheckpointLedger::accept_async`:** Moves `BLAKE3(acc[0])` + canonical JSON + HMAC-SHA256 + disk write onto a dedicated sequential thread (preserving bit-identical HMAC-SHA256 chaining, flushing strictly at `lm_head` before emitting tokens): `verify_checkpoint_s` `5.26 → 0.98 ms/tok` (`5.4×`).
- **Overlapped Final Draft KV-Sync Step:** Runs the `(k+1)`-th acceptance-independent `q8.step(d_k, c, false)` concurrently with target `fwd` via `std::thread::scope`: `draft_s` `40.1 → 30.9 ms/tok` (`1.30×`).
- **Pre-cached Contiguous SIMD `router_f32`** in `CachedLayerNorms` (eliminating per-layer `candle_core::Tensor::matmul` allocations).
- **MoE-Aware TinyLFU + Backbone Pinning (`VWorker`) & RTT-EMA Straggler-Aware Active Set (`SsBackend`):** Pins `qkv`/`o`/`lm_head` above cold `.gu`/`.down` expert shards, tracks decayed hit frequency for Zipf hot-expert retention, and avoids slow straggler parties on 15/16 rounds when spares exist (rotating spares every 16th round for continuous verification).
- **Measured LAN Result:** `2.689–2.736 tok/s` (`365.4–371.8 ms/tok`, **`+14.8%` faster than `8fc08cf1`**, and **`+16.3%`** on no-draft `2.138 → 2.487 tok/s`).

### Priority 4 — Real Measured WAN Sweep (`0 / 10 / 20 / 40 ms` RTT on Separate GCP VMs)
Measured across 9 controlled regimes on `1× c3-standard-4` control plane + `3× c3-standard-8` separate worker VMs with `tc netem` applied strictly to worker→client traffic (`BENCH_INTERNAL_IP/32`, leaving CDN/SSH unaffected, ping-verified on all 3 workers). All 9 regimes produced **100% bit-identical output text** with **`0` verification failures across `101,904` decode-32 receipts** (`106,536` total), peak worker RAM `16,808.4 MiB`, total sweep cost `$0.7099` (`$0.079`/regime), archived at [`7eb5ca61`](https://runs.latent0.com/2026/11/23/bench-c3-q4-p234-wan-sweep-30b-3w-v2-7eb5ca61/):

| Measured RTT (`ping`) | Mode | Auto-Selected Width (`k`) | Passes (32t) | Decode Rounds/tok | Decode Wall (32t) | Decode tok/s | Decode ms/tok | Speedup vs No-Draft | Verif Failures |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **0.25 ms (LAN)** | No-Draft (`k=0`) | `1` (`k=0`) | `31` | `187.0` | `12.87 s` | `2.487 tok/s` | `402.2 ms` | `1.00×` | `0 / 18,528` |
| **0.25 ms (LAN)** | Fixed `k=3` (`w=4`) | `4` (`k=3`) | `10` | `60.3` | `13.35 s` | `2.396 tok/s` | `417.3 ms` | `0.96×` | `0 / 6,369` |
| **0.25 ms (LAN)** | **Live `adaptive_k`** | **`3` (`k=2`)** | `12` | **`72.4`** (`2.58×` fewer) | **`11.90 s`** | **`2.689 tok/s`** | **`371.8 ms`** | **`1.08×`** | `0 / 7,527` |
| **10.27 ms WAN** | No-Draft (`k=0`) | `1` (`k=0`) | `31` | `187.0` | `74.31 s` | `0.431 tok/s` | `2,322.1 ms` | `1.00×` | `0 / 18,528` |
| **10.27 ms WAN** | **Live `adaptive_k`** | **`6` (`k=5`)** | **`8`** | **`48.2`** (`3.88×` fewer) | **`31.03 s`** | **`1.031 tok/s`** | **`969.7 ms`** | **`2.39×`** | `0 / 5,211` |
| **20.27 ms WAN** | No-Draft (`k=0`) | `1` (`k=0`) | `31` | `187.0` | `134.94 s` | `0.237 tok/s` | `4,216.7 ms` | `1.00×` | `0 / 18,528` |
| **20.27 ms WAN** | **Live `adaptive_k`** | **`8` (`k=7`)** | **`6`** | **`36.2`** (`5.17×` fewer!) | **`38.37 s`** | **`0.834 tok/s`** | **`1,199.1 ms`** | **`3.52×`** | `0 / 4,053` |
| **40.26 ms WAN** | No-Draft (`k=0`) | `1` (`k=0`) | `31` | `187.0` | `255.49 s` | `0.125 tok/s` | `7,984.0 ms` | `1.00×` | `0 / 18,528` |
| **40.26 ms WAN** | **Live `adaptive_k`** | **`7` (`k=6`)** | **`7`** | **`42.2`** (`4.43×` fewer) | **`69.92 s`** | **`0.458 tok/s`** | **`2,185.0 ms`** | **`3.66×`** | `0 / 4,632` |

**Key empirical WAN findings:**
1. **`adaptive_k_for_session` works out-of-the-box with zero manual tuning:** On LAN it rightly picks `width = 3` (beating fixed `width = 4` `2.689` vs `2.396 tok/s`), and automatically widens to `width = 6` at `10 ms` (**`2.39×`** speedup), `width = 8` at `20 ms` (**`3.52×`** speedup, **`36.2` rounds/tok** — `5.17×` fewer rounds!), and `width = 7` at `40 ms` (**`3.66×`** speedup).
2. **Real `40 ms` TCP BDP / CWND discovery:** At `40 ms` RTT, large `gu` (`~420 KB/party`) and `lm_head` (`~5.1 MB/party`) bursts exceed TCP's default congestion window after brief inter-round pauses (`tcp_slow_start_after_idle`), adding extra `40 ms` RTTs (`verify_base_s = 13.34 s`, `verify_per_tok_s = 0.735 s`), which `adaptive_k` detected automatically by choosing `width = 7` instead of overshooting. Tuning TCP socket buffers / `tcp_slow_start_after_idle = 0` or reducing compact reply bits on `q4_g32` is a clear next WAN lever.

---

## 10. Compact Per-Token Wire Encoding, Expert-Aligned Sharding, Cache Telemetry & 106B Scaling (`e8ac19f` → `f1013a3`)

### 1. Wire Traffic Reduction via Per-Token 18-bit Fixed-Point Scaling (`e8ac19f`)
Earlier experiments (`results/bandwidth.md`) observed high logit error (`0.12`) at `act_bits=20` because `act_cap_bits` scaled the entire batch against token 0 (BOS)'s `50×` activation spike, robbing `5–7` bits of precision from every other token. Replacing batch-max scaling with **per-token power-of-two scaling** (zero wire overhead, fixed-length, identical `F_P` linearity, untouched Shamir privacy and exact $\le 1/P$ Freivalds soundness) and tightening `round_bits` (`+2 → +1`, strictly preserving $|y| < 2^{k-1}$) reduced logit drift by **`38–69×`** on `SmolLM2-135M` (`crates/latent0-engine/tests/compact_act_bits.rs`):

| Format | `act_bits` | `avg_bits` | `bytes_down` Save | `max \|Δlogit\|` (batch-max) | `max \|Δlogit\|` (per-token) | Top-10 | 8-tok Gen Exact | Esc / FV Err |
|---|---:|---:|---:|---:|---:|---:|:---:|---:|
| `q4_g32` | `28` | `51.59` | `0.0%` | `0.000e0` | `0.000e0` | `10/10` | ✅ | `0 / 0` |
| `q4_g32` | `20` | `43.59` | `-14.6%` | `3.861e-2` | **`1.731e-3`** (`22×` better) | `10/10` | ✅ | `0 / 0` |
| `q4_g32` | **`18` (new default)** | **`41.60`** | **`-18.2%`** | `2.531e-1` | **`4.480e-3`** (`56×` better) | **`10/10`** | ✅ | **`0 / 0`** |
| `q4_g32` | `16` | `39.60` | `-21.8%` | `5.574e-1` | `1.461e-2` (`38×` better) | `10/10` | ✅ | `0 / 0` |
| `q4_g32` | `14` | `37.59` | `-25.5%` | `1.734e0` (diverged) | `4.678e-2` (`37×` better) | `10/10` | ✅ | `0 / 0` |

### 2. Identical-Session-State 30B LAN & WAN Re-Verification (`7156c324`)
Re-ran all 9 regimes on `Qwen/Qwen3-30B-A3B#unfused-q4` (`3× c3-standard-8`, `e8ac19f`, `$0.7441`) with **100% identical warm prefix-cache state** (`text-decode-4,text-decode-32`) across `adapt`, `k3`, and `nospec` (`0` escalations, **`0` verification failures across `102,483` decode-32 receipts**, **100% bit-identical 32-token output** across all 9 regimes and matching the earlier `act_bits=28` baseline, peak RAM `16,787.4 MiB`, archived at [`7156c324`](https://runs.latent0.com/2026/11/23/bench-c3-q4-wire18-wan-parity-30b-3w-7156c324/)):

| Measured RTT | Mode | Width | Rounds/t | Wire (MB/tok) | `avg_bits` | Decode tok/s | ms/tok | Warm TTFT | Speedup vs No-Draft | Cache Hit% | Verif Failures |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0.26 ms (LAN)** | No-Draft (`k=0`) | `1` | `187.0` | **`24.92`** (`-26.3%` vs `33.8`) | `44.6` | **`2.577`** (`+3.6%`) | `388.0 ms` | `3,283 ms` | `1.00×` | `98.5%` | `0 / 18,528` |
| **0.26 ms (LAN)** | Fixed `k=3` (`w=4`) | `4` | `60.3` | `31.59` | `44.9` | `2.479` (`+3.5%`) | `403.5 ms` | `3,490 ms` | `0.96×` | `97.1%` | `0 / 6,369` |
| **0.26 ms (LAN)** | **Live `adaptive_k`** | **`3`** | **`72.4`** | **`28.47`** (`-15.8%`) | `44.9` | **`2.736`** | **`365.4 ms`** | `3,513 ms` | **`1.06×`** | `94.8%` | `0 / 7,527` |
| **10.27 ms WAN** | No-Draft (`k=0`) | `1` | `187.0` | `24.92` | `44.6` | `0.437` | `2,290.6 ms` | `5,285 ms` | `1.00×` | `99.1%` | `0 / 18,528` |
| **10.27 ms WAN** | **Live `adaptive_k`** | **`6`** | **`48.2`** | `37.87` | `45.0` | **`1.042`** | **`960.1 ms`** | `5,433 ms` | **`2.38×`** | `98.8%` | `0 / 5,211` |
| **20.28 ms WAN** | No-Draft (`k=0`) | `1` | `187.0` | `24.92` | `44.6` | `0.237` | `4,214.5 ms` | `9,863 ms` | `1.00×` | `99.4%` | `0 / 18,528` |
| **20.28 ms WAN** | **Live `adaptive_k`** | **`7`** | **`42.2`** | `38.65` | `45.1` | **`0.755`** | **`1,324.2 ms`** | `7,310 ms` | **`3.19×`** | `99.2%` | `0 / 4,632` |
| **40.29 ms WAN** | No-Draft (`k=0`) | `1` | `187.0` | `24.92` | `44.6` | `0.126` | `7,959.3 ms` | `11,220 ms` | `1.00×` | `99.5%` | `0 / 18,528` |
| **40.29 ms WAN** | **Live `adaptive_k`** | **`7`** | **`42.2`** | `38.65` | `45.1` | **`0.460`** | **`2,175.4 ms`** | `11,268 ms` | **`3.65×`** | `99.4%` | `0 / 4,632` |

### 3. Expert-Aligned Sharding, Measured Cache-Hit Rates & Actual Weight-Loading Delays
- **Co-Located Expert-Aligned Shard Cutting (`crates/latent0-registry/src/manifest.rs`):** For unfused MoE models (`ei % 32 == 0`), each routed expert group gets its own shard containing `[gu_gate_rows, gu_up_rows, down_cols]`, shared experts get dedicated `.expert.shared` shards (pinned as backbone), and attention (`qkv`/`o`) never mixes with routed experts. `VWorker::job` preloads backbone shards first, and `apply_regions_q4_token_cols` was upgraded to run full AVX-512 VNNI `Packed4x32` directly over column-split `.down` shards.
- **Controlled Local Tight-RAM A/B Benchmark (`compact_act_bits::tight_ram_moe_lru_vs_tinylfu_residency_ab`, 4 layers × 32+1 experts, 35% RAM budget, 40 Zipf tokens):**
  - **Pure LRU:** `348` loads, `263` reloads, `348` evictions, `82.24%` RAM hit rate, `149.0 ms` weight-load delay.
  - **MoE TinyLFU + backbone pinning + backbone-first preload:** `275` loads, `190` reloads (**`-27.8%`**), `275` evictions, **`85.97%`** RAM hit rate (**`+3.73 pp`**), **`116.8 ms`** weight-load delay (**`-21.6%`**).

### 4. Scaling to 106B (`zai-org/GLM-4.5-Air#unfused-q4`, CPU-Only)
Registered `zai-org/GLM-4.5-Air#unfused-q4` (`sha256:08d3c4bf8555...`: 106B total / ~12B active, 46 layers, 128 routed + 1 shared expert, **`6,139` expert-aligned shards = `57.72 GiB`**, `10.10 MB` mean = 1 expert/shard, `1.29 GB` thin-client bundle, `54.04 MB` signed `verifier-meta`) and benchmarked on identical 8-vCPU Sapphire Rapids CPU workers (`k=0` no-draft):

| Model & Regime | Separate Worker VMs | RAM Budget | Decode tok/s | Decode ms/tok | Warm TTFT | Wire (MB/t) | Active Experts | Steady-State Cache Hit% | Reloads / Worker | Weight-Load Delay | Verif Failures | Cost | Archive |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **30B (`3B` active, `k=0` baseline)** | `3× c3-standard-8` | `26 GiB` (100%) | `2.577` | `388.0 ms` | `3,283 ms` | `24.92` | `6.3%` (8/128) | `100.0%` (`98.5%` cum.) | `0` | `0.0s` (steady) | `0 / 18,528` | `$0.083`/reg | [`7156c324`](https://runs.latent0.com/2026/11/23/bench-c3-q4-wire18-wan-parity-30b-3w-7156c324/) |
| **106B (`12B` active) Full-RAM** | `3× c3-highmem-8` | `61 GiB` (100%) | **`1.074`** (`1.095` on 4t) | **`931.0 ms`** | **`7,985 ms`** | **`59.00`** (`avg 45.25b`) | **`7.0%`** (9/129) | **`100.0%`** (`91.3%` cum.) | **`0`** | **`0.0s` (steady)** | **`0 / 20,535`** | `$0.755` | [`2bf5dd35`](https://runs.latent0.com/2026/11/23/full-ram-61g-2bf5dd35/) |
| **106B (`12B` active) Tight-RAM TinyLFU** | `3× c3-standard-8` | `24 GiB` (`41.6%`) | `0.192` | `5,195.1 ms` | `82,300 ms` | `59.00` | `7.0%` (9/129) | **`89.63%`** (`83.6%` cum.) | `3,776` | **`193.5s`** (`43.9 ms`/shard) | **`0 / 19,980`** | `$0.81` | [`88b4bba6`](https://runs.latent0.com/2026/11/23/tight-ram-lfu-88b4bba6/) |

**Honest 106B findings & next bottlenecks:**
1. **Architecture scales sub-linearly from 30B → 106B:** Moving from 30B (`3B` active) to 106B (`12B` active — **`3.5×` more total params, `4.0×` more active params**) on identical 8-vCPU Sapphire Rapids workers increased decode latency by only **`2.40×`** (`388 → 931 ms/tok` = **`1.074 tok/s`**), matching our original dense 7B baseline (`1.100 tok/s`) at **`15×` the total parameter count** with **`1.65 GiB` client disk footprint** (`0` local shards, `0` HF safetensors) and **`0` verification failures**.
2. **Tight-RAM 106B diagnosis (`24 GiB` on 32 GiB VMs):** Expert-aligned 1-expert-per-shard sharding + TinyLFU enabled a 106B model to run end-to-end on three 32 GiB CPU VMs (`26.0 GiB` RSS, `100%` bit-identical output, **`89.63%`** steady-state RAM hit rate), while revealing the exact bottleneck: each missed `10.1 MB` expert shard took **`43.9 ms`** to reload (sequential `ensure()` + `from_region_bytes` + on-demand `pack4x32()`), adding `~4.24s/tok` across `~96` misses/tok. (The follow-up `tight-ram-lru` regime aborted with a reconnect 503 + worker exit at layer 30 op 2 and is not claimed as a speedup.)
3. **Clear highest-leverage next steps for 106B:** (a) **Persist `Packed4x32` layout in the worker's local disk cache + parallel `ensure()`**, (b) **pair 106B with a compatible GLM draft model**, (c) **benchmark on genuinely heterogeneous multi-region hardware**, and (d) **cut cold downloads and disk footprint for real home networks**.

---

## Round 4: Prepacked `.p4x32` Disk Cache, Parallel Prefetch, Heterogeneous Multi-Region 106B & Home-Network Lazy MoE (`ec8542d` → `8548fdc`)

### 1. Prepacked `.p4x32` Zero-Copy Disk Cache & Honest Page-Fault / Disk-Bandwidth Benchmark (`ec8542d`, `1d283f9`)
- **Implementation:** Added `Q4BufU8`/`Q4BufU16` zero-copy `Mapped` storage (`crates/latent0-kernel/src/q4.rs`) and `L0P4X32\x01` worker-local prepacked shard files (`<cache>/packed/<hex>.p4x32`, 64-byte cache-line aligned, cryptographically bound to the signed manifest's `payload_digest` + body BLAKE3 with automatic corruption detection & rebuild). Immediately after persisting a `.p4x32` file on first pack, the worker drops its temporary `Owned` heap buffers and remaps zero-copy onto clean read-only `RssFile` pages (`1d283f9`), eliminating multi-threaded glibc `RssAnon` heap fragmentation (`30.5 GiB` OOM on 32 GiB VMs → **`1.46–1.56 GiB` `RssAnon`**, a **`20×` reduction**).
- **Parallel `ensure_many` + bounded cross-layer `Prefetcher`:** Multi-shard cold expert misses load concurrently (`LATENT0_LOAD_CONCURRENCY=4`), and a single non-blocking background thread (`sync_channel(4)`) issues `posix_fadvise(POSIX_FADV_WILLNEED)` for the top-2 predicted non-resident experts of `layer + 1` (zero RSS increase, zero eviction pressure).
- **Honest Local Real-Disk Microbenchmark (`worker::tests::bench_packed_expert_reload_page_faults_and_disk_bw`, 8 GLM-4.5-Air-sized `9.31 MiB` expert shards = `74.46 MiB` on real ext4/NVMe, including actual sparse `gu` matmul touching every page):**

| Case | Load (`ms`) | `ms`/shard | Compute+Fault (`ms`) | Total (`ms`) | Eff. BW (`MiB/s`) | `ru_minflt` | `ru_majflt` | `.p4x32` Hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Old raw + `pack4x32` (serial, WARM OS cache) | `155.04` | `19.38` | `4.64` | `159.68` | `466` | `15,426` | `0` | `0` |
| 2. Old raw + `pack4x32` (serial, COLD `DONTNEED`) | `144.89` | `18.11` | `4.49` | `149.38` | `498` | `15,831` | `8` | `0` |
| 4. New `.p4x32` mmap (par=4, WARM OS cache) | **`0.36`** | **`0.05`** | **`5.43`** | **`5.79`** (`27.6×` faster) | `12,862` | **`673`** (`23×` fewer) | **`0`** | `8` |
| 5. New `.p4x32` mmap (serial, COLD `DONTNEED`) | `6.41` | `0.80` | `14.24` | `20.65` (`7.2×` faster) | `3,606` | `677` | `144` | `8` |
| 6. New `.p4x32` mmap (par=4, COLD `DONTNEED`) | `2.63` | `0.33` | `14.75` | `17.38` (`8.6×` faster) | `4,284` | `701` | `149` | `8` |
| 7. New `.p4x32` + 15 ms `fadvise WILLNEED` (COLD) | `1.67` | `0.21` | `14.44` | **`16.11`** (`9.3×` faster) | `4,623` | `692` | `143` | `8` |

### 2. Genuinely Heterogeneous Multi-Region 106B Cloud Benchmark (`scripts/run-106b-hetero-bench.py`)
Ran `zai-org/GLM-4.5-Air#unfused-q4` across **3 different GCP European regions, 3 different CPU families/ISAs, 2 RAM tiers, and 2 disk tiers** with **real inter-region fiber (NO `tc netem`)**:
- **Control Plane (`europe-west1-b`, Belgium):** `c3-standard-8` (8 vCPU Sapphire Rapids, 32 GiB RAM).
- **Worker 1 (`europe-west1-b`, Belgium):** `c3-standard-8` — Intel Xeon Platinum 8481C (Sapphire Rapids, AVX-512 VNNI), 32 GiB RAM (`24 GiB` tight budget), **`0.19–0.21 ms`** RTT, `250 GB pd-balanced` (**`261 MB/s`** direct read).
- **Worker 2 (`europe-west4-a`, Netherlands):** `n2d-highmem-8` — **AMD EPYC 7B13 (Milan, AVX2+FMA only — no AVX-512)**, 64 GiB RAM (`61 GiB` full budget), **`7.57 ms`** real WAN RTT, `300 GB pd-ssd` (**`442–465 MB/s`** direct read).
- **Worker 3 (`europe-north1-a`, Finland):** `n2-standard-8` — Intel Xeon @ 2.80 GHz (Ice Lake, AVX-512 VNNI), 32 GiB RAM (`24 GiB` tight budget), **`31.13 ms`** real cross-Europe WAN RTT, `400 GB pd-balanced` (**`312 MB/s`** direct read). *(Note: an earlier attempt using `180 GB pd-standard` HDD stalled during initial 58 GiB shard ingestion because GCP throttles `180 GB pd-standard` to `21.6 MB/s` sustained writes.)*

| Regime (`text-decode-32`, 106B) | Decode tok/s | Decode ms/tok | TTFT | `gu_wall` | `gu_crit` | Reloads (Tight W1/W3) | Steady Reload `ms`/shard | `.p4x32` Hits | Verif Failures | Archive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **R1: Baseline (`packed=0`, serial, `k=0`)** | `0.075` | `13,382 ms` | `111.2 s` | `232.1 s` | `125.0 s` | `3,773` each | `28–36 ms` | `0` | `0 / 18,176` | [`7fd8d567`](https://runs.latent0.com/2026/11/23/hetero-nopack-nospec-7fd8d567/) |
| **R2a: `.p4x32` + prefetch (pass 1 warm-up)** | `0.112` (`1.50×`) | `8,927 ms` | `62.9 s` | `102.1 s` (`2.27×`) | `51.7 s` (`2.42×`) | `3,773` each | writing+hitting | `7,546` | `0 / 17,846` | (in v3) |
| **R2b: `.p4x32` + prefetch (steady-state)** | **`0.117`** (`1.57×`) | **`8,531 ms`** | **`9.0 s`** (warm) | **`79.8 s`** (`2.91×`) | **`25.6 s`** (`4.89×`) | `3,119` delta/w | **`1.02–1.38 ms`** (**`30–40×` faster!**) | **`100%`** (`6,238/6,238`) | **`0 / 17,760`** | [`591f0d52`](https://runs.latent0.com/2026/11/23/hetero-p4x32-nospec-591f0d52/) |
| **R3: `.p4x32` + `GLM-4.5-DRAFT-0.6B` (`adaptive_k`)** | **`0.124`** (`1.66×`) | **`8,073 ms`** | `46.9 s` | **`76.3 s`** (`3.04×`) | **`25.6 s`** (`4.89×`) | steady | **`1.0–1.4 ms`** | **`100%`** | **`0 / 17,841`** | (v3 total `$1.10`) |

- **Honest Priority C finding (`jukofyork/GLM-4.5-DRAFT-0.6B-v3.0`):** Verified 100% tokenizer-identical (`vocab=151,552`, exact vocab/merges/added tokens) and loaded cleanly into our INT8 `Q8Draft` engine at **`17.9 ms/tok`** on `c3-standard-8` (`0` verification failures across `2,328` `text-decode-4` receipts). However, on `text-decode-4` (`width=5`), its exact greedy acceptance rate against `GLM-4.5-Air` was only **`1/12` (`8.3%`)** while widening the batch activated more unique cold experts per pass. Our analytical `adaptive_k` optimizer detected this and automatically selected `k=0` (`width=1`) on `text-decode-32`, preventing a throughput regression. A higher-agreement distilled GLM-4.5 draft model (e.g., 1.5B–3B) is needed before speculation pays off on 106B.
- **Remaining multi-region bottleneck:** After `.p4x32` + parallel prefetch cut `gu_crit` by **`4.89×`** (`125.0 s → 25.6 s`), **`206.2 s` (82.4%)** of the remaining `250.3 s` decode wall time is pure cross-continent RTT (`5,735` rounds × `31.1 ms` Finland WAN = `178.4 s` speed-of-light floor).

### 3. Home-Network Optimization: Lazy MoE Worker Streaming, Compact Single-Copy `.p4x32` & Lazy On-Demand Verifier Freivalds (`013b56c`, `8548fdc`)
To make 30B/106B MoE viable on real home connections without multi-hour multi-GB upfront downloads or 115 GiB disk caches:
1. **Lazy On-Demand MoE Worker Streaming (`LATENT0_LAZY_MOE=1` default):** `VWorker::job()` fetches only always-active backbone shards upfront (`qkv`, `o`, `lm_head`, `.expert.shared`, dense prefix layers), deferring all routed expert shards to parallel on-demand streaming (`fetch_verified_bytes`) directly into RAM → `.p4x32` (never writing a raw shard to disk).
2. **Compact Single-Copy `.p4x32` Disk Cache (`LATENT0_COMPACT_PACKED=1` default):** `Cache` treats `.p4x32` as a first-class shard in `has_file`, `inventory`, `used_bytes`, and `evict_for` (with an `O(1)` atomic-byte fast path, serialized `evict_lock` + 10% hysteresis, and backbone shard protection), unlinking redundant raw `<sha256>/<hex>` files after `.p4x32` remap (`-50%` disk storage immediately, zero registry changes).
3. **Lazy On-Demand MoE Verifier Freivalds (`LATENT0_LAZY_FV_MOE=1` default):** `stream_backbone_for_client` streams only backbone shards upfront (pipelined across 12 threads), draws fresh secret challenges `r_gu`/`r_down`, and `ensure_lazy_moe_fv` lazily streams & verifies only newly activated expert shards **overlapped with worker execution** (computing both `v_gu` and `v_down` in one pass, zero weight bytes persisted to client disk, **100% unconditional $\le 1/P$ Freivalds soundness** — verified end-to-end against malicious `"weights"` workers in `verified::lazy_moe_home_network_streams_only_backbone_and_active_experts_and_catches_cheaters`).
4. **Lazy MoE API Scheduler Admission (`services/api/src/scheduler.rs`):** Budgets MoE worker admission by active working set (`shared + ~16–21` hot experts/layer) instead of all 128 experts so home nodes with `8–32 GiB` caches are admitted cleanly.
5. **Measured Cold 106B Home-Network Cloud Proof (`3× c3-standard-8`, `24 GiB` RAM, `32 GiB` disk cache cap — less than half the 57.7 GiB model!):**
   - **Cold worker startup download:** `61,979.5 MB` (`419.1 s`) → **`5,763.3 MB` (`43.97 s`)** — **`10.8×` less download (`-90.7%`), `9.5×` faster cold startup** (deferred `5,760` routed experts = `56.22 GB`).
   - **Cold client/verifier stream:** `61,979.5 MB` (`342.2 s`, `r^T W` `96.8 s`) → **`5,763.3 MB` (`110.4 s` pre-pipelining, `r^T W` `6.0 s` — `16×` faster)** — **`10.8×` less download (`-90.7%`)**; pipelined `stream_backbone_for_client` further cuts the `104.4 s` serial-layer stream overhead.
   - **Worker disk footprint:** `115 GiB` (`raw + .p4x32`) → **`33 GiB` total** (`3,041` compact `.p4x32` files, only `75` raw files, **`-71%` disk**), `RssAnon = 1.47 GiB`, `0` OOMs, **`0` rejected out of `2,244` receipts**.
   - **Honest home-network takeaway:** On a 106B single-piece (`pieces=1`) job, a 15-token prefill + 4 decode tokens still activates `~2,900` unique routed experts (`~29 GB`) across 45 layers — proving that **combining Lazy MoE + Compact `.p4x32` WITH multi-piece pipeline sharding (`pieces = 4..8`)** is essential for real home contributors (cutting per-node backbone to **`~720 MB`** and total active working set to **`~3–4 GB`** on 106B, or **`~190 MB`** backbone / **`~1–2 GB`** working set on 30B).

---

## Round 5: Sub-Second 106B on 8 Small-Cache Machines (`24 GiB` Strict Cap), Expert-Parallel Slicing (`slices=2`), Native MTP Layer 46 & 4-Country Hetero-WAN (`a9f43f4` → `c10aba0`)

### 1. Root-Cause Audit of the `32 GiB` Cap vs `33 GiB` Footprint (`e617dd7`)
In Round 4's cold test, a worker with a `32 GiB` disk-cache cap briefly showed `33 GiB` on disk. Auditing `crates/latent0-worker/src/cache.rs` established two concrete causes:
1. **Unlinearized parallel `.p4x32` writes:** concurrent downloads raced between `rename()` and `approx_bytes.store(used)`, allowing in-flight reservations to briefly exceed the cap under heavy parallelism.
2. **Fix:** Linearized `.p4x32` `rename`, `approx_bytes.fetch_add`, and `DiskReservation` release inside `evict_lock` (verified by 5/5 parallel stress tests in `latent0-worker` + live cloud worker probes showing **`20.09–21.30 GiB`** strictly inside a **`24.0 GiB`** cap with **`0` evictions** and `RssAnon = 885–910 MiB`).

### 2. Architectural Upgrades for Sub-Second 106B (`t=2/n=4`, Zero Security Weakening)
Every security invariant remained unchanged: **Shamir `t=2/n=4`** across 4 independent operators, **Noise NK AEAD**, **signed Ed25519 receipts**, **HMAC checkpoints**, **fixed session speculation width**, and **exact unconditional `<= 1/P` Freivalds verification** (zero `FvSet` reuse across sessions, `LATENT0_PREFIX_CACHE_MB=0`):
1. **Expert-Parallel Sparse-MoE Slicing (`slices=2`, `a3eb1b0`, `8c8b240`, `c10aba0`):** Replaced idle `pieces=2, slices=1` pipeline splitting (where half of the 8 workers sat idle on every layer) with zero-duplication `pieces=1, slices=2` expert-parallel slicing (`moe_shard_owned_by_slice`: routed experts `e % r`, shared expert `L % r`, dense `qkv`/`o` row-sliced 50/50 — **zero manifest changes**). All 8 machines (64 vCPUs) compute simultaneously on every layer while keeping each worker's cache under `24 GiB`.
2. **Compact Replies on Sliced Sparse `down` (`c10aba0`):** Enabled `REPLY_COMPACT` on `sliced_sparse_down` using `cbits = compact_high_bits(active.len() * r_sl)` so all `3 × 2 = 6` slice partial-sum streams decode in one zero-copy pass while keeping party #4 on `REPLY_HOLD` (**`5,888 / 5,888` compact rounds**, eliminating `1,801` stale late replies and `25%` wasted 4th-party work).
3. **Deterministic Slice Affinity (`c10aba0`):** Sorted each `(party, piece)` slice-group by `worker_id` in `services/api/src/main.rs` so back-to-back sessions never swap Slice 0 ↔ Slice 1 caches (`29.81 s → 0.50 s` warm setup).
4. **Native `GLM-4.5-Air` MTP Layer 46 Speculative Decoding (`e617dd7`):** Fixed exact math (unfolding `target.final_norm` when `Q4LocalHead.norms_folded == true`, feeding post-`model.norm` hidden states into `hnorm`, returning post-`shared_head.norm` hidden states recursively), raising greedy acceptance from `0/9` → **`20/36` (`55.6%`, `2.67 tok/pass`, `12` passes for 32 tokens, `44 ms/tok` local draft overhead, `100%` bit-exact output)**. Published at `https://cdn.latent0.com/mtp/08d3c4bf8555f2ac7cc470b47ce32c29ad439aeff40008f68e4ce8c35c0d7026.l0mtp`.
5. **Smart RTT-Based Shamir Seed Placement & Straggler Exclusion (`e617dd7`, `a3eb1b0`):** Placed the `t=2` 32-byte PRF seeds on the two slowest WAN parties (`FI` and `DE`) and full vectors on nearby parties (`BE`, `NL`); RTT-sorted active-set selection excluded `31 ms` Finland on `>99%` of rounds (`1/32` periodic refresh).
6. **Enforced Fork-per-Connection `TCP_NODELAY=1` mTLS Tunnel (`c10aba0`):** Fixed a missing `bench_tls.key` in worker `scp` that had caused silent fallback to `ssh -N -L` (`40 ms` OpenSSH delayed-ACK stalls on 96 KB frames), cutting 96 KB tunnel RTT from `34 ms` → **`0.86 ms`**.

### 3. Measured 8-Machine 106B Cloud Benchmark Results (`text-decode-32`, `t=2/n=4`, `24 GiB` Cap, Zero Prefix Cache)

| Configuration & Regime | Separate Worker VMs (4 Operators) | Total Exec | Warm TTFT | E2E tok/s | Decode tok/s | Decode ms/tok | Verified Receipts (Fail) | Max Worker Resident / Cache | Wire Total (MB) | Cloud Cost | Archive |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Round 4 Baseline (`R2b`, 3-country, `k=0`)** | `1× c3` BE, `1× n2d` NL, `1× n2` FI (`31ms`) | `~265 s` | `9,000 ms` | `0.114` | `0.117` | `8,531.0 ms` | `17,760` (`0`) | `24 GiB` tight | `1,888` | `$1.10` | [`591f0d52`](https://runs.latent0.com/2026/11/23/hetero-p4x32-nospec-591f0d52/) |
| **Hetero-WAN `v4` (`p=2, s=1`, `k=0` warm)** | `2× c3` BE, `2× c3` NL, `2× n2` DE, `2× n2` FI | `238.27 s` | `25,192 ms` | `0.135` | `0.147` | `6,815.7 ms` | `17,666` (`0`) | `20.81 GiB` / `24 GiB` | `3,294` | `$1.899` | [`34c10fdc`](https://runs.latent0.com/2026/11/24/bench-106b-8w-hetero-wan-v4-34c10fdc/) |
| **Hetero-WAN `v4` (`p=2, s=1`, MTP `k=3` warm)** | `2× c3` BE, `2× c3` NL, `2× n2` DE, `2× n2` FI | `171.43 s` | `23,634 ms` | `0.187` | `0.230` | `4,349.7 ms` | `7,188` (`0`) | `22.01 GiB` / `24 GiB` | `4,475` | (in `v4`) | [`34c10fdc`](https://runs.latent0.com/2026/11/24/bench-106b-8w-hetero-wan-v4-34c10fdc/) |
| **LAN `s2` (`p=1, s=2`, `k=0` warm, `c10aba0`)** | **`8× c3-standard-8` (`0.2 ms` RTT)** | **`38.00 s`** | **`9,917 ms`** | **`0.852`** | **`1.143`** | **`874.9 ms`** | **`35,328` (`0`)** | **`21.49 GiB` / `24 GiB`** | `4,276` | `$1.743` | [`63aa4837`](https://runs.latent0.com/2026/11/24/bench-106b-8w-lan-s2-v3-63aa4837/) |
| **LAN `s2` (`p=1, s=2`, MTP `k=3` warm, `c10aba0`)** | `8× c3-standard-8` (`0.2 ms` RTT) | `52.95 s` | `10,152 ms` | `0.609` | `0.906` | `1,104.0 ms` | `14,352` (`0`) | `22.68 GiB` / `24 GiB` | `5,786` | (in LAN) | [`63aa4837`](https://runs.latent0.com/2026/11/24/bench-106b-8w-lan-s2-v3-63aa4837/) |
| **Hetero-WAN `s2` (`p=1, s=2`, `k=0` warm)** | `2× c3` BE, `2× c3` NL (`7.5ms`), `2× n2` DE (`7.5ms`), `2× n2` FI (`31ms`) | `130.27 s` | `20,747 ms` | `0.246` | `0.288` | `3,477.0 ms` | `35,332` (`0`) | `21.49 GiB` / `24 GiB` | `4,283` | `$2.173` | [`88e72dfc`](https://runs.latent0.com/2026/11/24/bench-106b-8w-hetero-wan-s2-88e72dfc/) |
| **Hetero-WAN `s2` (`p=1, s=2`, MTP `k=3` warm)** | `2× c3` BE, `2× c3` NL (`7.5ms`), `2× n2` DE (`7.5ms`), `2× n2` FI (`31ms`) | **`98.21 s`** | **`20,026 ms`** | **`0.327`** | **`0.459`** | **`2,177.0 ms`** | **`14,356` (`0`)** | **`22.68 GiB` / `24 GiB`** | `5,793` | (in WAN) | [`88e72dfc`](https://runs.latent0.com/2026/11/24/bench-106b-8w-hetero-wan-s2-88e72dfc/) |

### 4. Honest Diagnosis & Scaling Template to 355B (`GLM-4.5`) and 744B (`GLM-5 / GLM-5.3`)
- **Sub-second 106B proven on 8 ordinary CPU machines:** `LAN s2` (`k=0`) hit **`874.9 ms/tok` (`1.143 tok/s`)** with `0` evictions, `0` rejected receipts, `5,888/5,888` compact rounds, `375 ms/tok` worker compute, `116 ms/tok` network, and `9.8 ms/tok` exact Freivalds verification.
- **Why `k=0` beat MTP `k=3` on LAN while MTP `k=3` beat `k=0` by `1.60×` on 4-country WAN:** Exact 5-limb AVX-512 VNNI on 8-vCPU nodes is compute-bound for `width=4` (`11.64 s → 21.06 s` on LAN), so on `0.2 ms` LAN `k=0` wins (`875 ms` vs `1,104 ms`); on 4-country WAN (`7.5 ms` NL/DE, `31 ms` FI), cutting sequential rounds by `59.4%` (`5,704 → 2,208`) saves **`45.1 s`** of WAN RTT (`81.1 s → 36.0 s`), making MTP `k=3` **`1.60×` faster** (`3,477 → 2,177 ms/tok`) and **`3.92×` faster** than Round 4 (`8,531 ms/tok`).
- **Remaining WAN gap to `< 1.0 s/tok` across countries:** In `Hetero-WAN s2` MTP `k=3` (`2,177 ms/tok`), `967 ms/tok` is older Ice Lake `n2-standard-8` compute (vs `679 ms/tok` on `c3-standard-8`) and `1,161 ms/tok` is pure `2,208`-round cross-country WAN RTT (`~16 ms/round` including mTLS + WS relay). Reaching `< 1.0 s/tok` across countries requires (a) `slices=4` (16 workers, halving `width=4` compute to `~350 ms/tok`), (b) direct QUIC/Noise worker links (removing coordinator relay + mTLS hop overhead), and (c) higher-width / multi-head native MTP (`k=4..5` when `slices=4` reduces `width=5` compute below WAN RTT).
- **Scaling template to 355B (`GLM-4.5`, ~32B active, 92 layers) & 744B (`GLM-5 / GLM-5.3`, ~40B active, ~78–92 layers):**
  - **Storage & RAM per ordinary `24 GiB` node:** Expert-parallel `slices = 4..8` + `pieces = 1..2` (16–32 ordinary nodes across 4 independent operators) keeps every node's active `.p4x32` working set strictly under `20–24 GiB` with `~1 GiB` `RssAnon` and zero disk thrashing.
  - **Compute & WAN scaling:** Active compute scales with active params / `slices` (e.g., 744B `40B` active at `slices=8` = `5B` active/node — *less* compute per node than 106B at `slices=2` (`6B` active/node)!). Sequential WAN rounds scale linearly with `2 × layers` (`~368` rounds/pass for 92 layers) and are cut by `~2.5–3.0×` via native MTP layers, keeping exact `<= 1/P` Freivalds overhead `< 30 ms/tok`.







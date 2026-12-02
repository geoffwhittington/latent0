# Native Packed INT4 (`q4_g32`) CPU Architecture & Security Specification

## 1. Objective

Reduce Latent0's CPU-only distributed inference worker compute (`618.88 ms/tok`, `68.1%` of `Qwen2.5-7B` decode latency), model storage, and worker RAM by **~3.0–3.56×** while preserving **100% of Latent0's Shamir secret-sharing privacy, exact Freivalds verification over $\mathbb{F}_P$ ($P = 2^{61} - 1$), Ed25519 receipts, HMAC checkpoint chains, and signed manifests**.

## 2. Empirical Phase 4 Evolution: `q4_g128` (Folded) → `q4_g32` (Unfolded + MSE + `i16` Head)

Initial Phase 1 design considered `q4_g128` (`G = 128`, absmax `[-7, +7]`) with RMSNorm gains folded into linear weights (`qkv * g1`, `gu * g2`, `lm_head * norm`). Phase 4 end-to-end validation on `SmolLM2-135M-Instruct` proved our distributed engine was bit-exact (484/484 Freivalds checks passed; distributed logits matched plaintext quantized reference to 6 digits), but exposed two fundamental quantization quality bottlenecks:

1. **RMSNorm gain folding destroys 4-bit dynamic range:** `input_layernorm.weight` and `post_attention_layernorm.weight` exhibit **1,500×–3,400×** channel-to-channel ratios in Llama/SmolLM2/Qwen models. Folding them into 4-bit weights crushes non-outlier channels in the same group to `0` or `±1`.
2. **Group size `G = 32` + MSE-optimal scale + `i16` `lm_head`:** Empirically measured on `SmolLM2-135M-Instruct` (`"The capital of Finland is"`):
   - `g128` + absmax + folded norms + `q4` head: `cos = 0.8975`, `top1 = " characterised"` (mismatch)
   - `g32` + absmax + folded norms + `i16` head: `cos = 0.9402`, `top1 = " the"`
   - `g32` + absmax + unfolded norms + `i16` head: `cos = 0.9818`, `top1 = " the"`
   - **`g32` + MSE-optimal scale + `[-8, +7]` + unfolded norms + `i16` head:** **`cos = 0.9898`, `top1 = " Helsinki"` (exact top-1 match even on a 135M model!)**

Keeping `lm_head` at `i16` follows `llama.cpp Q4_K_M` best practice: `lm_head` is only 4–7% of 7B/30B model weights and runs once per token, while all transformer layers (`qkv`, `o`, `gu`, `down` — 112 of 113 rounds on 7B, 192 of 193 rounds on 30B) execute in native packed `q4_g32`.

## 3. Exact Integer Grouped Quantization (`q4_g32`) Over $\mathbb{F}_P$

Each transformer layer weight matrix $W \in \mathbb{R}^{R \times C}$ is partitioned along columns into groups of size $G = 32$ ($B = \lceil C / 32 \rceil$ groups per row), matching `llama.cpp Q4_0` granularity and mapping 1-to-1 onto a 64-byte CPU cache line (`4 rows × 16 bytes`).

For each row $r \in \{0, \dots, R-1\}$:

1. **Per-row power-of-two scale** $f_r \in \mathbb{Z}$:
   $$A_r = \max_c |W_{r,c}|, \qquad A_r \cdot 2^{f_r} \le 32760 < A_r \cdot 2^{f_r + 1}.$$
   Every scaled weight $v_{r,c} = W_{r,c} \cdot 2^{f_r}$ satisfies $|v_{r,c}| \le 32760$.

2. **Per-group exact integer scale** $m_{r,g} \in \{0, \dots, 4095\}$ (`u16`, 2 bytes per 32 weights), chosen at registration time via MSE-optimal search over $\alpha \in \{1.00, 0.92, 0.85, 0.78, 0.72, 0.65\}$ minimizing $\sum_{k=0}^{31} (v_{r,32g+k} - m_{r,g} \cdot q_{r,g,k})^2$ (zero runtime overhead).

3. **Full 16-level signed 4-bit weights** $q_{r,g,k} \in \{-8, \dots, +7\}$ (offset-binary stored as $u = q + 8 \in \{0, \dots, 15\}$, 2 weights per byte).

4. **Exact effective integer matrix** $W_{\mathrm{eff}} \in \mathbb{Z}^{R \times C}$:
   $$W_{\mathrm{eff}}[r, 32g + k] \triangleq m_{r,g} \cdot q_{r,g,k}.$$
   **Exact magnitude bound:**
   $$|W_{\mathrm{eff}}[r, c]| \le 4095 \times 8 = 32,760 < 2^{15}.$$
   This matches `i16` (`wbits = 15`) identically: zero change to activation fixed-point scaling (`act_frac_wb`), compact reply Cauchy–Schwarz bounds (`round_bits`), or field headroom in $\mathbb{F}_{2^{61}-1}$.

5. **Storage footprint:** $16\text{ B}$ packed nibbles + $2\text{ B}$ `u16` group scale = **$18\text{ B}$ per 32 weights ($4.50\text{ bits/weight}$)** vs $64\text{ B}$ for `i16` (**$3.56\times$ smaller** for all transformer layers; **`~3.0×–3.46×` smaller overall** including the `i16` `lm_head`).

## 4. Exact 4-Limb SIMD Arithmetic & Overflow Proofs

Each secret-shared activation $s_c \in [0, P)$ is converted to signed $x_c = \mathrm{to\_signed}(s_c) \in [-(2^{60}-1), 2^{60}-1]$ and split into 4 exact `i16` limbs in base $2^{15}$:
$$x_c = a_0[c] + 2^{15} a_1[c] + 2^{30} a_2[c] + 2^{45} a_3[c], \quad a_0, a_1, a_2 \in [0, 32767],\; a_3 \in [-32768, 32767].$$

Inside each 32-weight cache-line group:
- **AVX-512BW (`vpmaddwd` + `vfmadd231pd`, zero horizontal reductions inside the column loop):**
  - `_mm512_madd_epi16(w32, x_j)` produces 16 `i32` lanes with $|\text{lane}| \le 2 \cdot 8 \cdot 32768 = 524,288 = 2^{19}$.
  - Folding 16 → 8 `i32` lanes gives $|d_8[k]| \le 2^{20} \ll 2^{31}-1$ (2,048× integer headroom).
  - Converting to exact `f64` (`_mm512_cvtepi32_pd`) and accumulating `acc = fmadd_pd(d8_f64, m_f64, acc)` adds exact integers bounded by $2^{20} \cdot 4095 < 2^{32}$ per group. Because IEEE-754 `f64` represents all integers up to $2^{53}$ exactly, accumulation is **100% bit-exact up to 67,125,248 columns** (each lane cast to `i64` before the final 8-way sum).
- **AVX2+FMA:** 8 → 4 `i32` lanes ($|d_4[k]| \le 2^{21}$), exact integer-valued `fmadd_pd` up to **33,562,624 columns** (340× wider than Qwen3-30B-A3B's 98,304 columns). Includes both `4r×1t` and `4r×2t` multi-token weight-reuse kernels.
- **ARM64 NEON:** Exact pure-integer `vmlal_s16` + `vmlal_s32` into `i64` accumulators (zero horizontal reductions inside the column loop).
- **Scalar fallback:** Pure `i32`/`i64` accumulation + `combine_limbs_4x15` (`i128` → `reduce_i128`).

## 5. Security, Verification & Shamir Accounting

- **Shamir privacy:** Identical to `i16`. Unfolding public RMSNorm gains (`input_layernorm`, `post_attention_layernorm`, `model.norm`) onto the client applies only public weights already in the thin client bundle before secret sharing; workers still receive uniformly random elements of $\mathbb{F}_P$.
- **Shamir share size (honest accounting):** 4-bit weights do **not** yield 4-bit secret shares. Activation shares remain uniform 61-bit elements of $\mathbb{F}_P$, so per-token wire bytes remain identical (`~38.84 MB/tok` on 7B). The speedup comes from **3.0–3.56× smaller model storage, worker RAM, and DRAM weight bandwidth**, plus faster SIMD execution.
- **Freivalds soundness:** Exact $\le 1/P \approx 4.3 \times 10^{-19}$ per round (`rt_mul_batch` computes exact $r^\top W_{\mathrm{eff}} \bmod P$). Any 1-bit weight or scale corruption is caught deterministically.
- **Signed manifests & backward compatibility:**
  - `KernelInfo.weight_format = "q4-g32-pow2"`, `wbits = 15`, `norms_folded = false`, alias `#unfused-q4`.
  - `KernelInfo.norms_folded` uses `#[serde(default = "default_norms_folded", skip_serializing_if = "is_true")]`, leaving canonical JSON and Ed25519 signatures of all existing `i16`/`i32` manifests 100% bit-identical.
  - Workers explicitly advertise `"q4_g32"` in `Control::Hello` and validate every tensor `dtype` + `m_{r,g} <= 4095` at shard load time.

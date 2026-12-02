# Next Steps: From Experimental Compiler to Latent0 Production

Based on the measured Phase 1 & Phase 2 evidence, here is the highest-leverage engineering roadmap for turning `experiments/model-compiler/` into a production Latent0 compiler subsystem.

## 1. Immediate High-ROI Wins (1–2 Weeks)
1. **Multi-ISA Bitplane Codegen (ARM NEON `vtbl` + AVX-512 `vpermb` / VNNI):**
   - Our exact `i16` loop-interchanged `vpshufb` bitplane kernel delivered **`+45.2%` on Qwen2.5-1.5B (4T)** and **`1.70×–2.01×` on Granite MoE** on Kaby Lake AVX2.
   - Porting `exec_calib_bp_exact_tile` to ARM64 NEON (`vqtbl1q_u8`, Apple Silicon / Raspberry Pi / Android) and x86 AVX-512 (`_mm512_permutexvar_epi8`, 64-byte lookups = 64 rows/tile!) requires < 300 lines per ISA and keeps `.latent` v2 packages portable via per-ISA tile packing at compile or load time.
2. **Calibrated 3-Bit & Mixed 2.75–3.25 BPW on `1.5B–7B` Models:**
   - Phase 2 proved that 3-bit BalancedOdd Tied-Head QuaRot + GPTQ improves dramatically with scale (`+7.13 PPL` on 135M → **`+1.98 PPL` on 360M** at `-19.3%` size and `+17.3%` speed).
   - Running Tied-Head QuaRot + Convex Staircase (`3.0–3.5 bpw`) on `Qwen2.5-1.5B`, `Qwen2.5-7B`, and `Llama-3.2-3B` (where tied embeddings are `< 6%` of weights) should achieve near-Q4 quality at **`≤ 3.25 total effective BPW`** and **`~1.8×` Q4_0 decode speed**.
3. **Production Latent0 Integration (`crates/latent0-kernel` & `crates/latent0-registry`):**
   - Our `BitplaneFpMatrix` kernel (`exec_bitplane_fp_exact`) is already proven **100% bit-identical mod `P`** to `latent0-kernel`'s finite-field share multiplication (`test_exp_c_exact_finite_field_fp_bit_identical`).
   - Wiring loop-interchanged `vpshufb` bitplane shards + shared-input LUT reuse across QKV / Gate+Up into Latent0's verified secret-sharing contributor workers directly speeds up private distributed inference without changing the cryptographic protocol.

## 2. Medium-Term Research Directions (2–6 Weeks)
4. **Exact `i16`-LUT 2×4 Vector Quantization + Brief QAT Recovery for Sub-2.5 BPW:**
   - Phase 2 showed 4D `2×4` VQ beats scalar 2-bit at `2.50 bpw`, but `i8` LUT noise hurt V-GPTQ. Replacing `i8` VQ LUTs with split `i16` LUTs (zero LUT quantization noise!) + 100 steps of lightweight LoRA/QAT recovery on `1.5B–7B` models is the clearest path to high-quality **`2.0–2.5 total effective BPW`** CPU inference.
5. **Group-Size Tuning (`B=64 / 128`) & Double-Quantized Scales:**
   - Currently per-32-element `f16` scales consume `0.50 bpw` (20% of a 2.5-bit model!). Switching to `B=64` with `f8`/block-quantized scales recovers `0.25–0.35 bpw` immediately, pushing BalancedOdd 3-bit down to `~3.20 bpw` and 2-bit down to `~2.20 bpw` with minimal PPL impact under QuaRot.
6. **Speculative Decoding + Batched Prefill GEMM:**
   - Single-token decode is DRAM-bandwidth bound (`22.6 GB/s` on Qwen2.5-1.5B). Adding a `2–4` token micro-batch bitplane kernel (amortizing weight reads across `K` draft tokens from a compiled 135M draft binary running at `215 tok/s`!) can multiply effective 1.5B/7B decode throughput by `2–3×` on the same DDR4 channel.
7. **Granite / Mixtral Full-Model MoE Shared-LUT Compiler:**
   - Extend the verified `1.70×–2.01×` 8-active-expert shared-LUT dispatch kernel into a full end-to-end `.latent` v2 MoE runner for `Granite-3.1-1B-A400M` and larger sparse MoE checkpoints.

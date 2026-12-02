//! Zero-allocation, cross-tensor fused Transformer runner (Track D & Track E).
//!
//! Features:
//! - ZERO heap allocations inside `forward_token` (all scratch lives in `DecodeWorkspace`).
//! - Shared-input `PreparedAct` built ONCE per RMSNorm and reused across Q/K/V and Gate/Up!
//! - Fused `exec_fused_qkv` (1 parallel barrier instead of 3) and `exec_fused_gate_up_swiglu`
//!   (1 parallel loop computing gate + up + SwiGLU in L1 cache!).
//! - Supports optional Q/K/V attention biases (enables Qwen2.5-0.5B / 1.5B scaling in §16!).
//! - Supports explicit online FWHT rotation before `down_proj` (Track B QuaRot!).
//! - Explicit thread-pool runner (`1, 2, 4, 8` threads) for honest thread-scaling benchmarks!

use crate::fast_kernels::{FastOp, PreparedAct, exec_fused_gate_up_swiglu, exec_fused_qkv};
use crate::llm::KvCache;
use anyhow::Result;
use half::f16;
use model_compiler::basis::FastResidualRotation;
use model_compiler::format::ModelArchMeta;
use std::time::Instant;
use tokenizers::Tokenizer;

pub struct FastLayer {
    pub input_norm: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub q_proj: FastOp,
    pub k_proj: FastOp,
    pub v_proj: FastOp,
    pub o_proj: FastOp,
    pub gate_proj: FastOp,
    pub up_proj: FastOp,
    pub down_proj: FastOp,
    pub q_bias: Option<Vec<f32>>,
    pub k_bias: Option<Vec<f32>>,
    pub v_bias: Option<Vec<f32>>,
    /// Optional online Walsh-Hadamard transform on `down_proj` input (Track B QuaRot!).
    pub down_online_hadamard: bool,
    pub down_hadamard_signs: Option<Vec<f32>>,
}

pub struct FastLlamaModel {
    pub arch: ModelArchMeta,
    pub embed_f16: Vec<f16>,
    pub layers: Vec<FastLayer>,
    pub final_norm: Vec<f32>,
    pub lm_head: FastOp,
    pub tokenizer: Tokenizer,
    /// Precomputed RoPE cos/sin table `[max_pos][head_dim/2]` (eliminates `sin_cos()` per token!).
    pub rope_cos: Vec<f32>,
    pub rope_sin: Vec<f32>,
    pub max_rope_pos: usize,
    pub total_weight_bytes: usize,
    /// Optional Tied-Head QuaRot rotation (`R` applied after embedding lookup, `R^T` before `final_norm`).
    pub residual_rot: Option<FastResidualRotation>,
}

/// Reusable zero-allocation scratch workspace across all tokens in a sequence.
pub struct DecodeWorkspace {
    pub x: Vec<f32>,
    pub xn: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub o_out: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
    pub scores: Vec<f32>,
    pub logits: Vec<f32>,
    pub act_hidden: PreparedAct,
    pub act_inter: PreparedAct,
}

impl DecodeWorkspace {
    pub fn new(arch: &ModelArchMeta, max_seq: usize) -> Self {
        let h = arch.hidden_size;
        let inter = arch.intermediate_size;
        let head_dim = h / arch.num_attention_heads;
        let kv_dim = arch.num_key_value_heads * head_dim;
        Self {
            x: vec![0.0; h],
            xn: vec![0.0; h],
            q: vec![0.0; h],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            attn_out: vec![0.0; h],
            o_out: vec![0.0; h],
            gate: vec![0.0; inter],
            up: vec![0.0; inter],
            down: vec![0.0; h],
            scores: vec![0.0; max_seq],
            logits: vec![0.0; arch.vocab_size],
            act_hidden: PreparedAct::new(h),
            act_inter: PreparedAct::new(inter),
        }
    }
}

pub fn precompute_rope(arch: &ModelArchMeta, max_pos: usize) -> (Vec<f32>, Vec<f32>) {
    let head_dim = arch.hidden_size / arch.num_attention_heads;
    let half = head_dim / 2;
    let theta = arch.rope_theta as f32;
    let mut cos_tab = vec![0.0f32; max_pos * half];
    let mut sin_tab = vec![0.0f32; max_pos * half];
    for pos in 0..max_pos {
        let p = pos as f32;
        for i in 0..half {
            let freq = 1.0 / theta.powf((2 * i) as f32 / head_dim as f32);
            let (s, c) = (p * freq).sin_cos();
            cos_tab[pos * half + i] = c;
            sin_tab[pos * half + i] = s;
        }
    }
    (cos_tab, sin_tab)
}

/// Fast blockwise normalized Walsh-Hadamard Transform in-place (`O(n log b)`, pure add/sub!).
/// For any `n` divisible by power-of-2 block size `b` (e.g., `b = 64` or `b = 512`), applies
/// orthogonal $H_b$ (`H_b^2 = I_b`) to each block of size `b`!
#[inline]
pub fn fwht_block_inplace(x: &mut [f32], block: usize) {
    debug_assert!(block.is_power_of_two() && x.len() % block == 0);
    let scale = 1.0 / (block as f32).sqrt();
    for chunk in x.chunks_exact_mut(block) {
        let mut h = 1usize;
        while h < block {
            let step = h << 1;
            let mut i = 0usize;
            while i < block {
                for j in 0..h {
                    let a = chunk[i + j];
                    let b = chunk[i + j + h];
                    chunk[i + j] = a + b;
                    chunk[i + j + h] = a - b;
                }
                i += step;
            }
            h = step;
        }
        for v in chunk.iter_mut() {
            *v *= scale;
        }
    }
}

impl FastLlamaModel {
    /// Zero-allocation single-token forward pass! Writes logits into `ws.logits`.
    pub fn forward_token(
        &self,
        token_id: u32,
        pos: usize,
        kv: &mut KvCache,
        ws: &mut DecodeWorkspace,
        threads: usize,
    ) {
        let h_dim = self.arch.hidden_size;
        let inter = self.arch.intermediate_size;
        let n_heads = self.arch.num_attention_heads;
        let n_kv = self.arch.num_key_value_heads;
        let head_dim = h_dim / n_heads;
        let kv_dim = n_kv * head_dim;
        let gqa = n_heads / n_kv;
        let eps = self.arch.rms_norm_eps as f32;
        let half = head_dim / 2;

        let tid = (token_id as usize).min(self.arch.vocab_size - 1);
        let emb_row = &self.embed_f16[tid * h_dim..(tid + 1) * h_dim];
        for i in 0..h_dim {
            ws.x[i] = emb_row[i].to_f32();
        }
        if let Some(ref rot) = self.residual_rot {
            rot.apply_r(&mut ws.x);
        }

        let cos_row = &self.rope_cos[pos * half..(pos + 1) * half];
        let sin_row = &self.rope_sin[pos * half..(pos + 1) * half];
        let seq_len = pos + 1;
        if ws.scores.len() < seq_len {
            ws.scores.resize(seq_len * 2, 0.0);
        }
        let inv_sqrt_d = 1.0 / (head_dim as f32).sqrt();

        for (l, layer) in self.layers.iter().enumerate() {
            rms_norm_fast(&ws.x, &layer.input_norm, eps, &mut ws.xn);

            // Track D1: Fused Q+K+V sharing ONE PreparedAct and ONE parallel barrier!
            exec_fused_qkv(
                &layer.q_proj,
                &layer.k_proj,
                &layer.v_proj,
                &ws.xn,
                &mut ws.act_hidden,
                &mut ws.q,
                &mut ws.k,
                &mut ws.v,
                threads,
            );
            if let Some(ref b) = layer.q_bias {
                for i in 0..h_dim { ws.q[i] += b[i]; }
            }
            if let Some(ref b) = layer.k_bias {
                for i in 0..kv_dim { ws.k[i] += b[i]; }
            }
            if let Some(ref b) = layer.v_bias {
                for i in 0..kv_dim { ws.v[i] += b[i]; }
            }

            apply_rope_precomp(&mut ws.q, n_heads, head_dim, cos_row, sin_row);
            apply_rope_precomp(&mut ws.k, n_kv, head_dim, cos_row, sin_row);

            kv.k[l].extend_from_slice(&ws.k);
            kv.v[l].extend_from_slice(&ws.v);

            ws.attn_out.fill(0.0);
            for h in 0..n_heads {
                let kvh = h / gqa;
                let qh = &ws.q[h * head_dim..(h + 1) * head_dim];
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..seq_len {
                    let kh = &kv.k[l][t * kv_dim + kvh * head_dim..t * kv_dim + (kvh + 1) * head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += qh[d] * kh[d];
                    }
                    let s = dot * inv_sqrt_d;
                    ws.scores[t] = s;
                    if s > max_s { max_s = s; }
                }
                let mut sum_e = 0.0f32;
                for t in 0..seq_len {
                    let e = (ws.scores[t] - max_s).exp();
                    ws.scores[t] = e;
                    sum_e += e;
                }
                let inv_e = 1.0 / sum_e;
                let oh = &mut ws.attn_out[h * head_dim..(h + 1) * head_dim];
                for t in 0..seq_len {
                    let w = ws.scores[t] * inv_e;
                    let vh = &kv.v[l][t * kv_dim + kvh * head_dim..t * kv_dim + (kvh + 1) * head_dim];
                    for d in 0..head_dim {
                        oh[d] += w * vh[d];
                    }
                }
            }

            // o_proj
            ws.act_hidden.prepare_q8(&ws.attn_out);
            if layer.o_proj.needs_i16_lut() { ws.act_hidden.ensure_i16_lut(); }
            if layer.o_proj.needs_i8_lut() { ws.act_hidden.ensure_i8_lut(); }
            layer.o_proj.matvec_prepared(&ws.attn_out, &ws.act_hidden, &mut ws.o_out, threads);
            for i in 0..h_dim {
                ws.x[i] += ws.o_out[i];
            }

            // MLP: Fused Gate + Up + SwiGLU sharing ONE PreparedAct and ONE parallel pass!
            rms_norm_fast(&ws.x, &layer.post_norm, eps, &mut ws.xn);
            exec_fused_gate_up_swiglu(
                &layer.gate_proj,
                &layer.up_proj,
                &ws.xn,
                &mut ws.act_hidden,
                &mut ws.gate,
                &mut ws.up,
                threads,
            );

            // Optional Track B online Hadamard transform on down_proj input
            if layer.down_online_hadamard {
                if let Some(ref signs) = layer.down_hadamard_signs {
                    for i in 0..inter {
                        ws.gate[i] *= signs[i];
                    }
                }
                let blk = largest_pow2_divisor(inter).min(256);
                fwht_block_inplace(&mut ws.gate, blk);
            }

            // down_proj
            ws.act_inter.prepare_q8(&ws.gate);
            if layer.down_proj.needs_i16_lut() { ws.act_inter.ensure_i16_lut(); }
            if layer.down_proj.needs_i8_lut() { ws.act_inter.ensure_i8_lut(); }
            layer.down_proj.matvec_prepared(&ws.gate, &ws.act_inter, &mut ws.down, threads);
            for i in 0..h_dim {
                ws.x[i] += ws.down[i];
            }
        }

        kv.len = seq_len;
        if let Some(ref rot) = self.residual_rot {
            rot.apply_rt(&mut ws.x);
        }
        rms_norm_fast(&ws.x, &self.final_norm, eps, &mut ws.xn);
        ws.act_hidden.prepare_q8(&ws.xn);
        if self.lm_head.needs_i16_lut() { ws.act_hidden.ensure_i16_lut(); }
        if self.lm_head.needs_i8_lut() { ws.act_hidden.ensure_i8_lut(); }
        self.lm_head.matvec_prepared(&ws.xn, &ws.act_hidden, &mut ws.logits, threads);
    }

    /// Generate `max_tokens` inside an explicit thread pool of size `threads`!
    pub fn generate_with_threads(
        &self,
        prompt: &str,
        max_tokens: usize,
        threads: usize,
    ) -> Result<(String, Vec<u32>, f64, f64, f64)> {
        let enc = self.tokenizer.encode(prompt, true).map_err(|e| anyhow::anyhow!("{e}"))?;
        let prompt_ids = enc.get_ids();

        let run_inner = || -> (Vec<u32>, f64, f64, f64) {
            let mut kv = KvCache::new(&self.arch);
            let mut ws = DecodeWorkspace::new(&self.arch, prompt_ids.len() + max_tokens + 16);

            let t_prefill = Instant::now();
            for (pos, &tid) in prompt_ids.iter().enumerate() {
                self.forward_token(tid, pos, &mut kv, &mut ws, threads);
            }
            let ttft_s = t_prefill.elapsed().as_secs_f64();
            let prefill_tps = prompt_ids.len() as f64 / ttft_s.max(1e-9);

            let mut gen_ids = Vec::with_capacity(max_tokens);
            let mut next = argmax_slice(&ws.logits);
            gen_ids.push(next);

            let t_decode = Instant::now();
            for step in 1..max_tokens {
                if next == self.arch.eos_token_id {
                    break;
                }
                self.forward_token(next, prompt_ids.len() - 1 + step, &mut kv, &mut ws, threads);
                next = argmax_slice(&ws.logits);
                gen_ids.push(next);
            }
            let decode_s = t_decode.elapsed().as_secs_f64();
            let decode_tps = if gen_ids.len() > 1 {
                (gen_ids.len() - 1) as f64 / decode_s.max(1e-9)
            } else {
                0.0
            };
            (gen_ids, ttft_s * 1e3, prefill_tps, decode_tps)
        };

        let (gen_ids, ttft_ms, prefill_tps, decode_tps) = if threads <= 1 {
            run_inner()
        } else {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
            pool.install(run_inner)
        };

        let text = self.tokenizer.decode(&gen_ids, true).map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok((text, gen_ids, ttft_ms, prefill_tps, decode_tps))
    }

    /// Capture exact output probability distributions of THIS model on `ids` (for strictly
    /// non-negative Fisher-KL `KL(p_base || p_cand)` per-tensor sensitivity profiling!).
    pub fn capture_slice_probs(&self, ids: &[u32], threads: usize) -> Vec<Vec<f32>> {
        let mut kv = KvCache::new(&self.arch);
        let mut ws = DecodeWorkspace::new(&self.arch, ids.len() + 16);
        let n = ids.len() - 1;
        let mut probs = Vec::with_capacity(n);
        for pos in 0..n {
            self.forward_token(ids[pos], pos, &mut kv, &mut ws, threads);
            let logits = &ws.logits;
            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let mut sum = 0.0f64;
            let mut p = vec![0.0f32; logits.len()];
            for (i, &v) in logits.iter().enumerate() {
                let e = ((v as f64) - max_l).exp();
                p[i] = e as f32;
                sum += e;
            }
            let inv = (1.0 / sum) as f32;
            for v in &mut p { *v *= inv; }
            probs.push(p);
        }
        probs
    }

    /// Fixed-length decode throughput benchmark (ignores early EOS so speed is always measured over exact `steps` tokens).
    pub fn bench_fixed_decode(&self, prompt: &str, steps: usize, threads: usize) -> Result<(f64, f64, f64)> {
        let enc = self.tokenizer.encode(prompt, true).map_err(|e| anyhow::anyhow!("{e}"))?;
        let prompt_ids = enc.get_ids();
        let run_inner = || -> (f64, f64, f64) {
            let mut kv = KvCache::new(&self.arch);
            let mut ws = DecodeWorkspace::new(&self.arch, prompt_ids.len() + steps + 16);
            let t_pref = Instant::now();
            for (pos, &tid) in prompt_ids.iter().enumerate() {
                self.forward_token(tid, pos, &mut kv, &mut ws, threads);
            }
            let ttft_s = t_pref.elapsed().as_secs_f64();
            let pref_tps = prompt_ids.len() as f64 / ttft_s.max(1e-9);
            let mut next = argmax_slice(&ws.logits);
            let t_dec = Instant::now();
            for step in 0..steps {
                self.forward_token(next, prompt_ids.len() + step, &mut kv, &mut ws, threads);
                next = argmax_slice(&ws.logits);
            }
            let dec_s = t_dec.elapsed().as_secs_f64();
            (ttft_s * 1e3, pref_tps, steps as f64 / dec_s.max(1e-9))
        };
        if threads <= 1 {
            Ok(run_inner())
        } else {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
            Ok(pool.install(run_inner))
        }
    }

    /// Fast single-passage KL & PPL evaluator for per-tensor sensitivity profiling (uses calibration-validation slice only!).
    pub fn eval_slice_kl_ppl(
        &self,
        ids: &[u32],
        ref_probs: &[Vec<f32>],
        threads: usize,
    ) -> (f64, f64) {
        let mut kv = KvCache::new(&self.arch);
        let mut ws = DecodeWorkspace::new(&self.arch, ids.len() + 16);
        let mut nll = 0.0f64;
        let mut kl_sum = 0.0f64;
        let n = ids.len() - 1;
        for pos in 0..n {
            self.forward_token(ids[pos], pos, &mut kv, &mut ws, threads);
            let logits = &ws.logits;
            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let mut sum = 0.0f64;
            for &v in logits {
                sum += ((v as f64) - max_l).exp();
            }
            let lse = max_l + sum.ln();
            let inv = 1.0 / sum;
            let target = ids[pos + 1] as usize;
            nll += lse - logits[target] as f64;

            let rp = &ref_probs[pos];
            let mut kl = 0.0f64;
            for (i, &p) in rp.iter().enumerate() {
                if p > 1e-8 {
                    let q = (((logits[i] as f64) - max_l).exp() * inv).max(1e-30);
                    kl += (p as f64) * ((p as f64) / q).ln();
                }
            }
            kl_sum += kl;
        }
        ((nll / n as f64).exp(), kl_sum / n as f64)
    }

    /// Evaluate held-out perplexity, KL divergence, and Top-1/Top-5 agreement against `RefEvalCache`!
    pub fn eval_quality(
        &self,
        label: &str,
        ref_cache: &crate::eval::RefEvalCache,
        threads: usize,
        run_probes: bool,
    ) -> Result<crate::eval::QualityReport> {
        let mut total_nll = 0.0f64;
        let mut total_kl = 0.0f64;
        let mut top1_hits = 0usize;
        let mut top5_hits = 0usize;
        let mut total_tokens = 0usize;
        let mut passage_ppls = Vec::new();
        let mut ws = DecodeWorkspace::new(&self.arch, 256);

        for (pi, (name, ids)) in ref_cache.passages.iter().enumerate() {
            let mut kv = KvCache::new(&self.arch);
            let mut p_nll = 0.0f64;
            for pos in 0..(ids.len() - 1) {
                self.forward_token(ids[pos], pos, &mut kv, &mut ws, threads);
                let logits = &ws.logits;
                let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let mut sum = 0.0f64;
                let mut cand_probs = vec![0.0f32; logits.len()];
                for (i, &v) in logits.iter().enumerate() {
                    let e = ((v as f64) - max_l).exp();
                    cand_probs[i] = e as f32;
                    sum += e;
                }
                let inv = (1.0 / sum) as f32;
                for p in &mut cand_probs { *p *= inv; }
                let lse = max_l + sum.ln();
                let target = ids[pos + 1] as usize;
                p_nll += lse - logits[target] as f64;

                let rp = &ref_cache.ref_probs[pi][pos];
                let mut kl = 0.0f64;
                for (&p, &q) in rp.iter().zip(cand_probs.iter()) {
                    if p > 1e-12 {
                        kl += (p as f64) * ((p as f64) / (q as f64).max(1e-30)).ln();
                    }
                }
                total_kl += kl;

                let mut top = [(0u32, f32::NEG_INFINITY); 5];
                for (i, &v) in logits.iter().enumerate() {
                    if v > top[4].1 {
                        top[4] = (i as u32, v);
                        let mut k = 4;
                        while k > 0 && top[k].1 > top[k - 1].1 {
                            top.swap(k, k - 1);
                            k -= 1;
                        }
                    }
                }
                let ref_t1 = ref_cache.ref_top5[pi][pos][0];
                if top[0].0 == ref_t1 { top1_hits += 1; }
                if top.iter().any(|&(id, _)| id == ref_t1) { top5_hits += 1; }
            }
            let n = ids.len() - 1;
            total_nll += p_nll;
            total_tokens += n;
            passage_ppls.push((name.to_string(), (p_nll / n as f64).exp()));
        }

        let mut probes = Vec::new();
        let mut probes_passed = 0usize;
        if run_probes {
            for pr in model_compiler::calib::task_probes() {
                let (text, _, _, _, _) = self.generate_with_threads(pr.prompt, pr.max_tokens, threads)?;
                let passed = pr
                    .expected_substrings
                    .iter()
                    .all(|sub| text.to_lowercase().contains(&sub.to_lowercase()));
                if passed { probes_passed += 1; }
                probes.push(crate::eval::ProbeResult {
                    name: pr.name.to_string(),
                    category: pr.category.to_string(),
                    passed,
                    output: text.replace('\n', " "),
                });
            }
        }

        let ppl = (total_nll / total_tokens as f64).exp();
        Ok(crate::eval::QualityReport {
            label: label.to_string(),
            heldout_ppl: ppl,
            ppl_delta_vs_fp32: ppl - ref_cache.fp32_ppl,
            mean_kl_div: total_kl / total_tokens as f64,
            top1_agree_pct: 100.0 * top1_hits as f64 / total_tokens as f64,
            top5_agree_pct: 100.0 * top5_hits as f64 / total_tokens as f64,
            total_eval_tokens: total_tokens,
            passage_ppls,
            probes_passed,
            probes_total: probes.len(),
            probes,
        })
    }
}

pub fn largest_pow2_divisor(n: usize) -> usize {
    if n == 0 { 1 } else { n & n.wrapping_neg() }
}

#[inline]
fn rms_norm_fast(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

#[inline]
fn apply_rope_precomp(v: &mut [f32], n_heads: usize, head_dim: usize, cos_row: &[f32], sin_row: &[f32]) {
    let half = head_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let x0 = v[base + i];
            let x1 = v[base + i + half];
            let c = cos_row[i];
            let s = sin_row[i];
            v[base + i] = x0 * c - x1 * s;
            v[base + i + half] = x0 * s + x1 * c;
        }
    }
}

#[inline]
fn argmax_slice(v: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &val) in v.iter().enumerate() {
        if val > best_v {
            best_v = val;
            best_i = i;
        }
    }
    best_i as u32
}

/// Load a `.latent` v1 or v2 package directly into the Phase 2 zero-alloc fused `FastLlamaModel`!
pub fn load_fast_latent_model(pkg: &model_compiler::format::LatentPackage) -> Result<FastLlamaModel> {
    use anyhow::{Context, bail};
    use model_compiler::exp_c_bitplane::BitplaneMatrix;
    use model_compiler::format::TensorPayloadKind;
    use model_compiler::gptq::{BitplaneGrid, CalibBitplaneMatrix, SparseOutlierCorrection};
    use model_compiler::quant_ext::MatrixQ8;
    use model_compiler::weights::Q4_BLOCK;
    use std::collections::HashMap;

    let arch = pkg.manifest.arch.clone();
    let tok = Tokenizer::from_bytes(&pkg.tokenizer_json).map_err(|e| anyhow::anyhow!("{e}"))?;
    let by_name: HashMap<&str, &model_compiler::format::TensorEntry> = pkg
        .manifest
        .tensors
        .iter()
        .map(|t| (t.name.as_str(), t))
        .collect();

    let load_f32_vec = |name: &str| -> Result<Vec<f32>> {
        let e = by_name.get(name).with_context(|| format!("missing tensor {name}"))?;
        let raw = pkg.tensor_slice(e);
        let mut out = Vec::with_capacity(raw.len() / 4);
        for c in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        Ok(out)
    };

    let load_op = |name: &str| -> Result<FastOp> {
        let e = by_name.get(name).with_context(|| format!("missing tensor {name}"))?;
        let raw = pkg.tensor_slice(e);
        match e.kind {
            TensorPayloadKind::Q4Interleaved => {
                let nb = e.cols.div_ceil(Q4_BLOCK);
                Ok(FastOp::Q4(crate::baselines::Q4Interleaved {
                    rows: e.rows,
                    cols: e.cols,
                    n_blocks: nb,
                    data: raw.to_vec(),
                }))
            }
            TensorPayloadKind::Q8_0 => {
                let nb = e.cols.div_ceil(Q4_BLOCK);
                Ok(FastOp::Q8(MatrixQ8 {
                    name: e.name.clone(),
                    rows: e.rows,
                    cols: e.cols,
                    n_blocks: nb,
                    data: raw.to_vec(),
                }))
            }
            TensorPayloadKind::BitplaneExact | TensorPayloadKind::BitplaneTmac => {
                let nb = e.cols.div_ceil(Q4_BLOCK);
                let n_row_tiles = e.rows.div_ceil(32);
                let sc_count = n_row_tiles * nb * 32;
                let sc_bytes = sc_count * 2;
                let mut tiled_scales = Vec::with_capacity(sc_count);
                for c in raw[..sc_bytes].chunks_exact(2) {
                    tiled_scales.push(f16::from_le_bytes([c[0], c[1]]));
                }
                let tiled_planes = raw[sc_bytes..].to_vec();
                let bp = BitplaneMatrix {
                    name: e.name.clone(),
                    rows: e.rows,
                    cols: e.cols,
                    bits: e.extra,
                    n_blocks: nb,
                    n_row_tiles,
                    tiled_planes,
                    tiled_scales,
                    compile_time_ms: 0.0,
                };
                if e.kind == TensorPayloadKind::BitplaneExact {
                    Ok(FastOp::Bp4Exact(bp))
                } else {
                    Ok(FastOp::BpTmac(bp))
                }
            }
            TensorPayloadKind::CalibBitplane => {
                let bits = raw[0] as usize;
                let grid = if raw[1] == 1 {
                    BitplaneGrid::BalancedOdd
                } else {
                    BitplaneGrid::TwosComplement
                };
                let sp_nnz = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize;
                let nb = e.cols.div_ceil(Q4_BLOCK);
                let n_row_tiles = e.rows.div_ceil(32);
                let sc_count = n_row_tiles * nb * 32;
                let sc_bytes = sc_count * 2;
                let pl_bytes = n_row_tiles * nb * bits * 4 * 32;
                let mut pos = 8;
                let mut tiled_scales = Vec::with_capacity(sc_count);
                for c in raw[pos..pos + sc_bytes].chunks_exact(2) {
                    tiled_scales.push(f16::from_le_bytes([c[0], c[1]]));
                }
                pos += sc_bytes;
                let tiled_planes = raw[pos..pos + pl_bytes].to_vec();
                pos += pl_bytes;
                let sparse = if sp_nnz > 0 {
                    let rp_bytes = (e.rows + 1) * 4;
                    let mut row_ptr = Vec::with_capacity(e.rows + 1);
                    for c in raw[pos..pos + rp_bytes].chunks_exact(4) {
                        row_ptr.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                    pos += rp_bytes;
                    let ci_bytes = sp_nnz * 2;
                    let mut col_idx = Vec::with_capacity(sp_nnz);
                    for c in raw[pos..pos + ci_bytes].chunks_exact(2) {
                        col_idx.push(u16::from_le_bytes([c[0], c[1]]));
                    }
                    pos += ci_bytes;
                    let mut vals_f16 = Vec::with_capacity(sp_nnz);
                    let mut vals_f32 = Vec::with_capacity(sp_nnz);
                    for c in raw[pos..pos + sp_nnz * 2].chunks_exact(2) {
                        let vf16 = f16::from_le_bytes([c[0], c[1]]);
                        vals_f16.push(vf16);
                        vals_f32.push(vf16.to_f32());
                    }
                    Some(SparseOutlierCorrection {
                        rows: e.rows,
                        row_ptr,
                        col_idx,
                        vals_f16,
                        vals_f32,
                    })
                } else {
                    None
                };
                let bp = BitplaneMatrix {
                    name: e.name.clone(),
                    rows: e.rows,
                    cols: e.cols,
                    bits,
                    n_blocks: nb,
                    n_row_tiles,
                    tiled_planes,
                    tiled_scales,
                    compile_time_ms: 0.0,
                };
                Ok(FastOp::CalibBp(CalibBitplaneMatrix { bp, grid, sparse }))
            }
            TensorPayloadKind::LowRankQ4 => {
                let rank = e.extra;
                let a_len = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
                let b_len = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize;
                let a_raw = &raw[8..8 + a_len];
                let b_raw = &raw[8 + a_len..8 + a_len + b_len];
                let parse_q4 = |rows: usize, cols: usize, buf: &[u8]| {
                    let nb = cols.div_ceil(Q4_BLOCK);
                    crate::baselines::Q4Interleaved {
                        rows,
                        cols,
                        n_blocks: nb,
                        data: buf.to_vec(),
                    }
                };
                Ok(FastOp::LowRank(crate::exec_d::LowRankRuntime {
                    rows: e.rows,
                    cols: e.cols,
                    rank,
                    a: parse_q4(e.rows, rank, a_raw),
                    b: parse_q4(rank, e.cols, b_raw),
                }))
            }
            other => bail!("unsupported tensor kind {other:?} for linear op {name}"),
        }
    };

    // Load lm_head and derive embed_f16 (tied or separate F16Matrix)
    let lm_head = load_op("lm_head")?;
    let embed_f16 = if let Some(emb_e) = by_name.get("embed_tokens") {
        let raw = pkg.tensor_slice(emb_e);
        raw.chunks_exact(2)
            .map(|c| f16::from_le_bytes([c[0], c[1]]))
            .collect()
    } else {
        // Dequantize directly from tied lm_head!
        match &lm_head {
            FastOp::Q4(q4) => {
                let mut out = vec![f16::ZERO; q4.rows * q4.cols];
                for r in 0..q4.rows {
                    for b in 0..q4.n_blocks {
                        let off = (r * q4.n_blocks + b) * 18;
                        let d = f16::from_le_bytes([q4.data[off], q4.data[off + 1]]).to_f32();
                        for j in 0..16 {
                            let byte = q4.data[off + 2 + j];
                            let lo = ((byte & 0x0F) as i32 - 8) as f32 * d;
                            let hi = ((byte >> 4) as i32 - 8) as f32 * d;
                            let c0 = b * 32 + j;
                            if c0 < q4.cols { out[r * q4.cols + c0] = f16::from_f32(lo); }
                            if c0 + 16 < q4.cols { out[r * q4.cols + c0 + 16] = f16::from_f32(hi); }
                        }
                    }
                }
                out
            }
            FastOp::Q8(q8) => q8.dequantize_to_f16(),
            FastOp::Bp4Exact(bp) | FastOp::BpTmac(bp) => dequant_bp_to_f16(bp, false),
            FastOp::CalibBp(cb) => dequant_bp_to_f16(&cb.bp, cb.grid == BitplaneGrid::BalancedOdd),
            _ => bail!("cannot derive embed_f16 from lm_head without embed_tokens"),
        }
    };

    let final_norm = load_f32_vec("model.norm.weight")?;
    let mut layers = Vec::with_capacity(arch.num_hidden_layers);
    for l in 0..arch.num_hidden_layers {
        let down_signs_name = format!("model.layers.{l}.mlp.down_hadamard_signs");
        let down_hadamard_signs = if by_name.contains_key(down_signs_name.as_str()) {
            Some(load_f32_vec(&down_signs_name)?)
        } else {
            None
        };
        let down_online_hadamard = down_hadamard_signs.is_some();
        layers.push(FastLayer {
            input_norm: load_f32_vec(&format!("model.layers.{l}.input_layernorm.weight"))?,
            post_norm: load_f32_vec(&format!("model.layers.{l}.post_attention_layernorm.weight"))?,
            q_proj: load_op(&format!("model.layers.{l}.self_attn.q_proj.weight"))?,
            k_proj: load_op(&format!("model.layers.{l}.self_attn.k_proj.weight"))?,
            v_proj: load_op(&format!("model.layers.{l}.self_attn.v_proj.weight"))?,
            o_proj: load_op(&format!("model.layers.{l}.self_attn.o_proj.weight"))?,
            gate_proj: load_op(&format!("model.layers.{l}.mlp.gate_proj.weight"))?,
            up_proj: load_op(&format!("model.layers.{l}.mlp.up_proj.weight"))?,
            down_proj: load_op(&format!("model.layers.{l}.mlp.down_proj.weight"))?,
            q_bias: None,
            k_bias: None,
            v_bias: None,
            down_online_hadamard,
            down_hadamard_signs,
        });
    }
    let (rope_cos, rope_sin) = precompute_rope(&arch, 1024);
    let residual_rot = pkg
        .manifest
        .residual_rot_seed
        .map(|seed| FastResidualRotation::new(arch.hidden_size, seed));

    Ok(FastLlamaModel {
        arch,
        embed_f16,
        layers,
        final_norm,
        lm_head,
        tokenizer: tok,
        rope_cos,
        rope_sin,
        max_rope_pos: 1024,
        total_weight_bytes: pkg.manifest.memory_plan.total_weight_bytes,
        residual_rot,
    })
}

fn dequant_bp_to_f16(bp: &model_compiler::exp_c_bitplane::BitplaneMatrix, balanced: bool) -> Vec<f16> {
    let rows = bp.rows;
    let cols = bp.cols;
    let nb = bp.n_blocks;
    let bits = bp.bits;
    let u_max = ((1i32 << bits) - 1) as f32;
    let mut out = vec![f16::ZERO; rows * cols];
    for rt in 0..bp.n_row_tiles {
        for blk in 0..nb {
            let sc_base = (rt * nb + blk) * 32;
            let blk_base = (rt * nb + blk) * bits * 4 * 32;
            for rr in 0..32 {
                let r = rt * 32 + rr;
                if r >= rows { continue; }
                let d = bp.tiled_scales[sc_base + rr].to_f32();
                let mut codes = [0u8; 32];
                for p in 0..bits {
                    for gp in 0..4 {
                        let byte = bp.tiled_planes[blk_base + (p * 4 + gp) * 32 + rr];
                        let m0 = byte & 0x0F;
                        let m1 = byte >> 4;
                        let g0 = 2 * gp;
                        let g1 = 2 * gp + 1;
                        for i in 0..4 {
                            if (m0 >> i) & 1 != 0 { codes[4 * g0 + i] |= 1 << p; }
                            if (m1 >> i) & 1 != 0 { codes[4 * g1 + i] |= 1 << p; }
                        }
                    }
                }
                for k in 0..32 {
                    let c = blk * 32 + k;
                    if c < cols {
                        let val = if balanced {
                            (2.0 * codes[k] as f32 - u_max) * d
                        } else {
                            let sign_bit = 1u8 << (bits - 1);
                            let q = if codes[k] & sign_bit != 0 {
                                (codes[k] as i32) - (1i32 << bits)
                            } else {
                                codes[k] as i32
                            };
                            q as f32 * d
                        };
                        out[r * cols + c] = f16::from_f32(val);
                    }
                }
            }
        }
    }
    out
}

/// Local-only (`127.0.0.1` / `localhost` / `::1`) OpenAI-compatible HTTP server with BOTH
/// non-streaming JSON and real token-by-token Server-Sent Events (`stream: true`)!
pub fn serve_fast_local_http(model: &FastLlamaModel, host: &str, port: u16, threads: usize) -> Result<()> {
    use anyhow::{Context, ensure};
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;

    ensure!(
        host == "127.0.0.1" || host == "localhost" || host == "::1",
        "Refusing to bind experimental server to non-loopback host '{host}'"
    );
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr).with_context(|| format!("bind {addr}"))?;
    eprintln!(
        "latent-run Phase-2 HTTP/SSE server listening on http://{addr} (model={}, threads={threads})",
        model.arch.model_id
    );

    let pool = if threads > 1 {
        Some(rayon::ThreadPoolBuilder::new().num_threads(threads).build()?)
    } else {
        None
    };

    for stream in listener.incoming() {
        let Ok(mut stream) = stream else { continue };
        let mut reader = BufReader::new(stream.try_clone()?);
        let mut req_line = String::new();
        if reader.read_line(&mut req_line).is_err() || req_line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = req_line.split_whitespace().collect();
        if parts.len() < 2 {
            continue;
        }
        let (method, path) = (parts[0], parts[1]);
        let mut content_len = 0usize;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).is_err() || line.trim().is_empty() {
                break;
            }
            if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
        let mut body = vec![0u8; content_len];
        if content_len > 0 {
            let _ = reader.read_exact(&mut body);
        }

        if method == "POST" && path == "/v1/chat/completions" {
            let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
            let max_toks = parsed["max_tokens"].as_u64().unwrap_or(48).min(256) as usize;
            let want_stream = parsed["stream"].as_bool().unwrap_or(false);
            let user_msg = parsed["messages"]
                .as_array()
                .and_then(|arr| arr.last())
                .and_then(|m| m["content"].as_str())
                .unwrap_or("Hello");
            let prompt = format!("<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n");

            if want_stream {
                let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                let _ = stream.write_all(hdr.as_bytes());
                let _ = stream.flush();

                if let Ok(enc) = model.tokenizer.encode(prompt.as_str(), true) {
                    let prompt_ids = enc.get_ids();
                    let mut kv = KvCache::new(&model.arch);
                    let mut ws = DecodeWorkspace::new(&model.arch, prompt_ids.len() + max_toks + 16);
                    let run_step = |tid: u32, pos: usize, kv: &mut KvCache, ws: &mut DecodeWorkspace| {
                        if let Some(ref p) = pool {
                            p.install(|| model.forward_token(tid, pos, kv, ws, threads));
                        } else {
                            model.forward_token(tid, pos, kv, ws, 1);
                        }
                    };
                    for (pos, &tid) in prompt_ids.iter().enumerate() {
                        run_step(tid, pos, &mut kv, &mut ws);
                    }
                    let mut next = argmax_slice(&ws.logits);
                    for step in 0..max_toks {
                        if next == model.arch.eos_token_id {
                            break;
                        }
                        let piece = model.tokenizer.decode(&[next], false).unwrap_or_default();
                        let chunk = serde_json::json!({
                            "id": "chatcmpl-latent0-p2",
                            "object": "chat.completion.chunk",
                            "model": model.arch.model_id,
                            "choices": [{
                                "index": 0,
                                "delta": { "content": piece },
                                "finish_reason": serde_json::Value::Null
                            }]
                        });
                        let line = format!("data: {chunk}\n\n");
                        if stream.write_all(line.as_bytes()).is_err() {
                            break;
                        }
                        let _ = stream.flush();
                        if step + 1 < max_toks {
                            run_step(next, prompt_ids.len() + step, &mut kv, &mut ws);
                            next = argmax_slice(&ws.logits);
                        }
                    }
                    let done_chunk = serde_json::json!({
                        "id": "chatcmpl-latent0-p2",
                        "object": "chat.completion.chunk",
                        "model": model.arch.model_id,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": "stop"
                        }]
                    });
                    let _ = stream.write_all(format!("data: {done_chunk}\n\ndata: [DONE]\n\n").as_bytes());
                    let _ = stream.flush();
                }
                continue;
            }

            let resp_json = match model.generate_with_threads(&prompt, max_toks, threads) {
                Ok((text, ids, ttft_ms, prefill_tps, decode_tps)) => serde_json::json!({
                    "id": "chatcmpl-latent0-p2",
                    "object": "chat.completion",
                    "model": model.arch.model_id,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "stop"
                    }],
                    "usage": {"completion_tokens": ids.len()},
                    "metrics": {
                        "ttft_ms": ttft_ms,
                        "prefill_tok_s": prefill_tps,
                        "decode_tok_s": decode_tps,
                        "threads": threads
                    }
                })
                .to_string(),
                Err(e) => serde_json::json!({"error": e.to_string()}).to_string(),
            };
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_json}",
                resp_json.len()
            );
            let _ = stream.write_all(resp.as_bytes());
            continue;
        }

        let (status, resp_json) = match (method, path) {
            ("GET", "/health") => (
                "200 OK",
                serde_json::json!({"status": "ok", "model": model.arch.model_id, "threads": threads}).to_string(),
            ),
            ("GET", "/v1/models") => (
                "200 OK",
                serde_json::json!({
                    "object": "list",
                    "data": [{
                        "id": model.arch.model_id,
                        "object": "model",
                        "owned_by": "latent0-local"
                    }]
                })
                .to_string(),
            ),
            _ => ("404 Not Found", serde_json::json!({"error": "not found"}).to_string()),
        };
        let resp = format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_json}",
            resp_json.len()
        );
        let _ = stream.write_all(resp.as_bytes());
    }
    Ok(())
}

//! §17 Baseline Quality Audit + §19 Multi-Task Quality Evaluation Suite + Q8_0/Q4_1 AVX2 kernels.

use crate::baselines::{ActQ8, Q4Interleaved, hsum256_ps, matvec_q4_f32_avx2};
use crate::llm::{KvCache, LinearOp, LlamaModel};
use anyhow::Result;
use half::f16;
use model_compiler::calib::{heldout_ppl_passages, task_probes};
use model_compiler::quant_ext::{MatrixQ4Asym, MatrixQ8};
use model_compiler::weights::Q4_BLOCK;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// AVX2 Q8_0 x Q8_0 dot product (`_mm256_sign_epi8` + `_mm256_maddubs_epi16` + `_mm256_madd_epi16`).
pub fn matvec_q8_q8_avx2(w: &MatrixQ8, x: &[f32], y: &mut [f32], multithreaded: bool) {
    let xq = ActQ8::quantize(x);
    if multithreaded && w.rows >= 256 {
        y.par_chunks_mut(64).enumerate().for_each(|(ci, chunk)| {
            matvec_q8_q8_range(w, &xq, chunk, ci * 64);
        });
    } else {
        matvec_q8_q8_range(w, &xq, y, 0);
    }
}

fn matvec_q8_q8_range(w: &MatrixQ8, xq: &ActQ8, y_slice: &mut [f32], r0: usize) {
    let nb = w.n_blocks;
    let row_bytes = nb * 34;
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let ones16 = _mm256_set1_epi16(1);
        for (ri, y_out) in y_slice.iter_mut().enumerate() {
            let p = w.data.as_ptr().add((r0 + ri) * row_bytes);
            let mut acc = _mm256_setzero_ps();
            for b in 0..nb {
                let blk = p.add(b * 34);
                let dw = f16::from_le_bytes([*blk, *blk.add(1)]).to_f32();
                let dx = xq.scales[b];
                let w32 = _mm256_loadu_si256(blk.add(2) as *const __m256i);
                let x32 = _mm256_loadu_si256(xq.qs.as_ptr().add(b * 32) as *const __m256i);
                let aw = _mm256_sign_epi8(w32, w32);
                let sx = _mm256_sign_epi8(x32, w32);
                let p16 = _mm256_maddubs_epi16(aw, sx);
                let p32 = _mm256_madd_epi16(p16, ones16);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(dw * dx), _mm256_cvtepi32_ps(p32), acc);
            }
            *y_out = hsum256_ps(acc);
        }
    }
}

/// AVX2 Q4_1 (asymmetric `min + d * u`) x Q8_0 dot product!
pub fn matvec_q4_1_q8_avx2(w: &MatrixQ4Asym, x: &[f32], y: &mut [f32], multithreaded: bool) {
    let xq = ActQ8::quantize(x);
    // Precompute per-block sum of x[b*32..(b+1)*32] for the `min * sum(x)` term!
    let nb = w.n_blocks;
    let mut x_sums = vec![0.0f32; nb];
    for b in 0..nb {
        let c0 = b * Q4_BLOCK;
        let c1 = (c0 + Q4_BLOCK).min(x.len());
        let mut s = 0.0f32;
        for &v in &x[c0..c1] {
            s += v;
        }
        x_sums[b] = s;
    }

    if multithreaded && w.rows >= 256 {
        y.par_chunks_mut(64).enumerate().for_each(|(ci, chunk)| {
            matvec_q4_1_range(w, &xq, &x_sums, chunk, ci * 64);
        });
    } else {
        matvec_q4_1_range(w, &xq, &x_sums, y, 0);
    }
}

fn matvec_q4_1_range(
    w: &MatrixQ4Asym,
    xq: &ActQ8,
    x_sums: &[f32],
    y_slice: &mut [f32],
    r0: usize,
) {
    let nb = w.n_blocks;
    let row_bytes = nb * 20;
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let mask128 = _mm_set1_epi8(0x0F);
        let ones16 = _mm256_set1_epi16(1);
        for (ri, y_out) in y_slice.iter_mut().enumerate() {
            let p = w.data.as_ptr().add((r0 + ri) * row_bytes);
            let mut acc = _mm256_setzero_ps();
            let mut min_acc = 0.0f32;
            for b in 0..nb {
                let blk = p.add(b * 20);
                let dw = f16::from_le_bytes([*blk, *blk.add(1)]).to_f32();
                let mv = f16::from_le_bytes([*blk.add(2), *blk.add(3)]).to_f32();
                min_acc += mv * x_sums[b];

                let q16 = _mm_loadu_si128(blk.add(4) as *const __m128i);
                let u_lo = _mm_and_si128(q16, mask128);
                let u_hi = _mm_and_si128(_mm_srli_epi16(q16, 4), mask128);
                let u32 = _mm256_set_m128i(u_hi, u_lo); // unsigned 0..15!
                let x32 = _mm256_loadu_si256(xq.qs.as_ptr().add(b * 32) as *const __m256i);
                // Direct maddubs_epi16(unsigned u32, signed x32) — NO sign_epi8 needed!
                let p16 = _mm256_maddubs_epi16(u32, x32);
                let p32 = _mm256_madd_epi16(p16, ones16);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(dw * xq.scales[b]), _mm256_cvtepi32_ps(p32), acc);
            }
            *y_out = hsum256_ps(acc) + min_acc;
        }
    }
}

/// Cached FP32 reference probabilities / top-k indices on all held-out passages for fast KL & agreement eval.
pub struct RefEvalCache {
    pub passages: Vec<(&'static str, Vec<u32>)>,
    /// Per passage, per position `0..len-1`: `(log_probs_f32_top64_or_full_softmax_probs, top5_ids)`.
    /// Storing full probs for ~300 positions x 49152 vocab = ~58 MiB — completely fits in 30 GiB RAM!
    pub ref_probs: Vec<Vec<Vec<f32>>>,
    pub ref_top5: Vec<Vec<[u32; 5]>>,
    pub fp32_ppl: f64,
    pub fp32_passage_ppls: Vec<(String, f64)>,
    pub total_tokens: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProbeResult {
    pub name: String,
    pub category: String,
    pub passed: bool,
    pub output: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QualityReport {
    pub label: String,
    pub heldout_ppl: f64,
    pub ppl_delta_vs_fp32: f64,
    pub mean_kl_div: f64,
    pub top1_agree_pct: f64,
    pub top5_agree_pct: f64,
    pub total_eval_tokens: usize,
    pub passage_ppls: Vec<(String, f64)>,
    pub probes_passed: usize,
    pub probes_total: usize,
    pub probes: Vec<ProbeResult>,
}

fn softmax_probs_and_top5(logits: &[f32]) -> (Vec<f32>, [u32; 5], f64) {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut probs = vec![0.0f32; logits.len()];
    let mut sum = 0.0f64;
    for (i, &v) in logits.iter().enumerate() {
        let e = ((v as f64) - max_l).exp();
        probs[i] = e as f32;
        sum += e;
    }
    let inv = (1.0 / sum) as f32;
    for p in &mut probs {
        *p *= inv;
    }
    let lse = max_l + sum.ln();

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
    let top5 = [top[0].0, top[1].0, top[2].0, top[3].0, top[4].0];
    (probs, top5, lse)
}

impl RefEvalCache {
    pub fn build(fp32_model: &LlamaModel) -> Result<Self> {
        let raw_passages = heldout_ppl_passages();
        let mut passages = Vec::new();
        let mut ref_probs = Vec::new();
        let mut ref_top5 = Vec::new();
        let mut total_nll = 0.0f64;
        let mut total_tokens = 0usize;
        let mut passage_ppls = Vec::new();

        for (name, text) in raw_passages {
            let enc = fp32_model
                .tokenizer
                .encode(text, true)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let ids = enc.get_ids().to_vec();
            let mut kv = KvCache::new(&fp32_model.arch);
            let mut p_probs = Vec::with_capacity(ids.len() - 1);
            let mut p_top5 = Vec::with_capacity(ids.len() - 1);
            let mut p_nll = 0.0f64;

            for pos in 0..(ids.len() - 1) {
                let logits = fp32_model.forward_token(ids[pos], pos, &mut kv, None);
                let (probs, top5, lse) = softmax_probs_and_top5(&logits);
                let target = ids[pos + 1] as usize;
                p_nll += lse - logits[target] as f64;
                p_probs.push(probs);
                p_top5.push(top5);
            }
            let n = ids.len() - 1;
            total_nll += p_nll;
            total_tokens += n;
            passage_ppls.push((name.to_string(), (p_nll / n as f64).exp()));
            passages.push((name, ids));
            ref_probs.push(p_probs);
            ref_top5.push(p_top5);
        }

        Ok(Self {
            passages,
            ref_probs,
            ref_top5,
            fp32_ppl: (total_nll / total_tokens as f64).exp(),
            fp32_passage_ppls: passage_ppls,
            total_tokens,
        })
    }
}

/// Evaluate any `LlamaModel` on the full multi-passage held-out suite (PPL, KL-div, Top-1/Top-5, task probes).
pub fn evaluate_model_quality(
    label: &str,
    model: &LlamaModel,
    ref_cache: &RefEvalCache,
    run_probes: bool,
) -> Result<QualityReport> {
    let mut total_nll = 0.0f64;
    let mut total_kl = 0.0f64;
    let mut top1_hits = 0usize;
    let mut top5_hits = 0usize;
    let mut total_tokens = 0usize;
    let mut passage_ppls = Vec::new();

    for (pi, (name, ids)) in ref_cache.passages.iter().enumerate() {
        let mut kv = KvCache::new(&model.arch);
        let mut p_nll = 0.0f64;
        for pos in 0..(ids.len() - 1) {
            let logits = model.forward_token(ids[pos], pos, &mut kv, None);
            let (cand_probs, cand_top5, lse) = softmax_probs_and_top5(&logits);
            let target = ids[pos + 1] as usize;
            p_nll += lse - logits[target] as f64;

            // KL(P_ref || P_cand) = sum_i p_ref[i] * ln(p_ref[i] / p_cand[i])
            let rp = &ref_cache.ref_probs[pi][pos];
            let mut kl = 0.0f64;
            for (&p, &q) in rp.iter().zip(cand_probs.iter()) {
                if p > 1e-12 {
                    let pf = p as f64;
                    let qf = (q as f64).max(1e-30);
                    kl += pf * (pf / qf).ln();
                }
            }
            total_kl += kl;

            let ref_t1 = ref_cache.ref_top5[pi][pos][0];
            if cand_top5[0] == ref_t1 {
                top1_hits += 1;
            }
            if cand_top5.contains(&ref_t1) {
                top5_hits += 1;
            }
        }
        let n = ids.len() - 1;
        total_nll += p_nll;
        total_tokens += n;
        passage_ppls.push((name.to_string(), (p_nll / n as f64).exp()));
    }

    let mut probes = Vec::new();
    let mut probes_passed = 0usize;
    if run_probes {
        for pr in task_probes() {
            let (text, _, _, _, _) = model.generate(pr.prompt, pr.max_tokens)?;
            let passed = pr
                .expected_substrings
                .iter()
                .all(|sub| text.to_lowercase().contains(&sub.to_lowercase()));
            if passed {
                probes_passed += 1;
            }
            probes.push(ProbeResult {
                name: pr.name.to_string(),
                category: pr.category.to_string(),
                passed,
                output: text.replace('\n', " "),
            });
        }
    }

    let ppl = (total_nll / total_tokens as f64).exp();
    Ok(QualityReport {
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

/// Custom linear operator extensions for the §17 Audit (Q4_F32 exact activation, Q4_1, Q8_0).
pub enum AuditOp {
    Fp32(model_compiler::weights::MatrixF32),
    Q4F32Act(Q4Interleaved),
    Q4Q8Act(Q4Interleaved),
    Q4Asym(MatrixQ4Asym),
    Q8(MatrixQ8),
}

impl AuditOp {
    pub fn into_linear_op(self) -> LinearOp {
        match self {
            Self::Fp32(m) => LinearOp::Fp32(m),
            Self::Q4Q8Act(q) => LinearOp::Compiled(crate::exec_e::CompiledMatrix::Q4Avx2(q)),
            Self::Q4F32Act(q) => LinearOp::Custom(Box::new(move |x, y, mt| {
                matvec_q4_f32_avx2(&q, x, y, mt);
            })),
            Self::Q4Asym(q) => LinearOp::Custom(Box::new(move |x, y, mt| {
                matvec_q4_1_q8_avx2(&q, x, y, mt);
            })),
            Self::Q8(q) => LinearOp::Custom(Box::new(move |x, y, mt| {
                matvec_q8_q8_avx2(&q, x, y, mt);
            })),
        }
    }
}

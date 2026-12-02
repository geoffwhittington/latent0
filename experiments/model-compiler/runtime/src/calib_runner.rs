//! Multi-domain calibration activation & Hessian collector over any `TransformedModel`
//! (original, QuaRot-rotated, or AWQ-scaled).

use crate::baselines::matvec_f32_avx2;
use crate::fast_llm::{fwht_block_inplace, largest_pow2_divisor, precompute_rope};
use crate::llm::KvCache;
use anyhow::Result;
use model_compiler::basis::{FastResidualRotation, TransformedLayer, TransformedModel};
use model_compiler::bp_group::{BlockHessianAccum, BlockHinv};
use model_compiler::calib::calibration_texts;
use model_compiler::format::ModelArchMeta;
use model_compiler::gptq::HessianAccum;
use model_compiler::weights::SafetensorsModel;
use tokenizers::Tokenizer;

pub struct ModelHessians {
    pub attn_in: Vec<HessianAccum>,
    pub o_in: Vec<HessianAccum>,
    pub mlp_in: Vec<HessianAccum>,
    pub down_in: Vec<HessianAccum>,
    pub head_in: HessianAccum,
    pub total_calib_tokens: usize,
}

/// Collect exact second-moment Hessians `H = (2/N) X X^T` across all 8 calibration domains
/// (strictly disjoint from held-out evaluation!) by running FP32 inference through `tm`.
pub fn collect_model_hessians(
    tm: &TransformedModel,
    arch: &ModelArchMeta,
    tok: &Tokenizer,
    max_tokens_per_domain: usize,
) -> Result<ModelHessians> {
    let h_dim = arch.hidden_size;
    let inter = arch.intermediate_size;
    let n_layers = arch.num_hidden_layers;
    let n_heads = arch.num_attention_heads;
    let n_kv = arch.num_key_value_heads;
    let head_dim = h_dim / n_heads;
    let kv_dim = n_kv * head_dim;
    let gqa = n_heads / n_kv;
    let eps = arch.rms_norm_eps as f32;
    let half = head_dim / 2;

    let mut attn_in = (0..n_layers).map(|_| HessianAccum::new(h_dim)).collect::<Vec<_>>();
    let mut o_in = (0..n_layers).map(|_| HessianAccum::new(h_dim)).collect::<Vec<_>>();
    let mut mlp_in = (0..n_layers).map(|_| HessianAccum::new(h_dim)).collect::<Vec<_>>();
    let mut down_in = (0..n_layers).map(|_| HessianAccum::new(inter)).collect::<Vec<_>>();
    let mut head_in = HessianAccum::new(h_dim);

    let (rope_cos, rope_sin) = precompute_rope(arch, max_tokens_per_domain + 32);
    let mut total_tokens = 0usize;

    for (_domain, text) in calibration_texts() {
        let enc = tok.encode(text, true).map_err(|e| anyhow::anyhow!("{e}"))?;
        let ids: Vec<u32> = enc.get_ids().iter().take(max_tokens_per_domain).copied().collect();
        if ids.is_empty() {
            continue;
        }

        let mut kv = KvCache::new(arch);
        let mut l_attn_buf: Vec<Vec<Vec<f32>>> = vec![Vec::with_capacity(ids.len()); n_layers];
        let mut l_o_buf: Vec<Vec<Vec<f32>>> = vec![Vec::with_capacity(ids.len()); n_layers];
        let mut l_mlp_buf: Vec<Vec<Vec<f32>>> = vec![Vec::with_capacity(ids.len()); n_layers];
        let mut l_down_buf: Vec<Vec<Vec<f32>>> = vec![Vec::with_capacity(ids.len()); n_layers];
        let mut head_buf: Vec<Vec<f32>> = Vec::with_capacity(ids.len());

        let mut x = vec![0.0f32; h_dim];
        let mut xn = vec![0.0f32; h_dim];
        let mut q = vec![0.0f32; h_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut attn_out = vec![0.0f32; h_dim];
        let mut o_out = vec![0.0f32; h_dim];
        let mut gate = vec![0.0f32; inter];
        let mut up = vec![0.0f32; inter];
        let mut down = vec![0.0f32; h_dim];
        let mut scores = vec![0.0f32; ids.len()];
        let inv_sqrt_d = 1.0 / (head_dim as f32).sqrt();

        for (pos, &tid) in ids.iter().enumerate() {
            let row_idx = (tid as usize).min(arch.vocab_size - 1);
            x.copy_from_slice(&tm.embed_tokens.data[row_idx * h_dim..(row_idx + 1) * h_dim]);
            if let Some(ref rot) = tm.residual_rot {
                rot.apply_r(&mut x);
            }
            let cos_row = &rope_cos[pos * half..(pos + 1) * half];
            let sin_row = &rope_sin[pos * half..(pos + 1) * half];
            let seq_len = pos + 1;

            for (l, layer) in tm.layers.iter().enumerate() {
                rms_norm(&x, &layer.input_norm, eps, &mut xn);
                l_attn_buf[l].push(xn.clone());

                matvec_f32_avx2(&layer.q_proj, &xn, &mut q, true);
                matvec_f32_avx2(&layer.k_proj, &xn, &mut k, true);
                matvec_f32_avx2(&layer.v_proj, &xn, &mut v, true);
                if let Some(ref b) = layer.q_bias { for i in 0..h_dim { q[i] += b[i]; } }
                if let Some(ref b) = layer.k_bias { for i in 0..kv_dim { k[i] += b[i]; } }
                if let Some(ref b) = layer.v_bias { for i in 0..kv_dim { v[i] += b[i]; } }

                apply_rope(&mut q, n_heads, head_dim, cos_row, sin_row);
                apply_rope(&mut k, n_kv, head_dim, cos_row, sin_row);

                kv.k[l].extend_from_slice(&k);
                kv.v[l].extend_from_slice(&v);

                attn_out.fill(0.0);
                for h in 0..n_heads {
                    let kvh = h / gqa;
                    let qh = &q[h * head_dim..(h + 1) * head_dim];
                    let mut max_s = f32::NEG_INFINITY;
                    for t in 0..seq_len {
                        let kh = &kv.k[l][t * kv_dim + kvh * head_dim..t * kv_dim + (kvh + 1) * head_dim];
                        let mut dot = 0.0f32;
                        for d in 0..head_dim { dot += qh[d] * kh[d]; }
                        let s = dot * inv_sqrt_d;
                        scores[t] = s;
                        if s > max_s { max_s = s; }
                    }
                    let mut sum_e = 0.0f32;
                    for t in 0..seq_len {
                        let e = (scores[t] - max_s).exp();
                        scores[t] = e;
                        sum_e += e;
                    }
                    let inv_e = 1.0 / sum_e;
                    let oh = &mut attn_out[h * head_dim..(h + 1) * head_dim];
                    for t in 0..seq_len {
                        let w = scores[t] * inv_e;
                        let vh = &kv.v[l][t * kv_dim + kvh * head_dim..t * kv_dim + (kvh + 1) * head_dim];
                        for d in 0..head_dim { oh[d] += w * vh[d]; }
                    }
                }

                l_o_buf[l].push(attn_out.clone());
                matvec_f32_avx2(&layer.o_proj, &attn_out, &mut o_out, true);
                for i in 0..h_dim { x[i] += o_out[i]; }

                rms_norm(&x, &layer.post_norm, eps, &mut xn);
                l_mlp_buf[l].push(xn.clone());

                matvec_f32_avx2(&layer.gate_proj, &xn, &mut gate, true);
                matvec_f32_avx2(&layer.up_proj, &xn, &mut up, true);
                for i in 0..inter {
                    let g = gate[i];
                    gate[i] = (g / (1.0 + (-g).exp())) * up[i];
                }
                if layer.down_online_hadamard {
                    if let Some(ref s) = layer.down_hadamard_signs {
                        for i in 0..inter { gate[i] *= s[i]; }
                    }
                    let blk = largest_pow2_divisor(inter).min(256);
                    fwht_block_inplace(&mut gate, blk);
                }
                l_down_buf[l].push(gate.clone());
                matvec_f32_avx2(&layer.down_proj, &gate, &mut down, true);
                for i in 0..h_dim { x[i] += down[i]; }
            }

            if let Some(ref rot) = tm.residual_rot {
                rot.apply_rt(&mut x);
            }
            rms_norm(&x, &tm.final_norm, eps, &mut xn);
            head_buf.push(xn.clone());
            total_tokens += 1;
        }

        for l in 0..n_layers {
            attn_in[l].add_batch(&l_attn_buf[l]);
            o_in[l].add_batch(&l_o_buf[l]);
            mlp_in[l].add_batch(&l_mlp_buf[l]);
            down_in[l].add_batch(&l_down_buf[l]);
        }
        head_in.add_batch(&head_buf);
    }

    Ok(ModelHessians {
        attn_in,
        o_in,
        mlp_in,
        down_in,
        head_in,
        total_calib_tokens: total_tokens,
    })
}

/// **Layer-by-Layer Streaming Calibration & Hadamard-Block-Aligned GPTQ** (`< 2 GiB` peak RAM on 1.5B,
/// `< 4 GiB` peak RAM on 7B!!):
/// 1. Encodes all 12 calibration passages into compact hidden-state sequences (`~2-5 MiB` total!).
/// 2. Iterates `l = 0..num_hidden_layers`:
///    - Loads & Tied-QuaRot-rotates ONLY layer `l` from safetensors,
///    - Propagates all calibration sequences through layer `l` in-place (updating hidden states),
///    - Accumulates ONLY layer `l`'s 4 `BlockHessianAccum`s (`dim <= 2048` -> full dense; `dim > 2048` -> 256-wide Hadamard blocks!),
///    - Computes `BlockHinv` (`cholesky_hinv(damp_frac)`),
///    - Invokes `on_layer(l, &layer, &attn_u, &o_u, &mlp_u, &down_u, &hds, &down_mean_abs)`,
///    - Immediately drops layer `l` and its Hessians before moving to `l + 1`!
pub fn stream_calibrate_model<F>(
    st: &SafetensorsModel,
    arch: &ModelArchMeta,
    tok: &Tokenizer,
    has_qkv_bias: bool,
    quarot_seed: Option<u64>,
    enable_r4_down: bool,
    max_tokens_per_domain: usize,
    damp_frac: f64,
    mut on_layer: F,
) -> Result<(Option<FastResidualRotation>, usize)>
where
    F: FnMut(
        usize,
        &TransformedLayer,
        &BlockHinv,
        &BlockHinv,
        &BlockHinv,
        &BlockHinv,
        &[Vec<f64>; 7],
        &[f32],
    ) -> Result<()>,
{
    let h_dim = arch.hidden_size;
    let inter = arch.intermediate_size;
    let n_layers = arch.num_hidden_layers;
    let n_heads = arch.num_attention_heads;
    let n_kv = arch.num_key_value_heads;
    let head_dim = h_dim / n_heads;
    let kv_dim = n_kv * head_dim;
    let gqa = n_heads / n_kv;
    let eps = arch.rms_norm_eps as f32;
    let half = head_dim / 2;
    let inv_sqrt_d = 1.0 / (head_dim as f32).sqrt();

    let residual_rot = quarot_seed.map(|seed| FastResidualRotation::new(h_dim, seed));

    // Embed all calibration sequences once, then drop the FP32 embedding matrix immediately!
    let embed = st.load_matrix_2d("model.embed_tokens.weight")?;
    let mut seqs: Vec<Vec<Vec<f32>>> = Vec::new();
    let mut total_tokens = 0usize;
    for (_domain, text) in calibration_texts() {
        let enc = tok.encode(text, true).map_err(|e| anyhow::anyhow!("{e}"))?;
        let ids: Vec<u32> = enc.get_ids().iter().take(max_tokens_per_domain).copied().collect();
        if ids.is_empty() { continue; }
        let mut s_xs = Vec::with_capacity(ids.len());
        for &tid in &ids {
            let row_idx = (tid as usize).min(arch.vocab_size - 1);
            let mut x = embed.data[row_idx * h_dim..(row_idx + 1) * h_dim].to_vec();
            if let Some(ref rot) = residual_rot {
                rot.apply_r(&mut x);
            }
            s_xs.push(x);
            total_tokens += 1;
        }
        seqs.push(s_xs);
    }
    drop(embed);

    let (rope_cos, rope_sin) = precompute_rope(arch, max_tokens_per_domain + 32);
    let r4_seed = quarot_seed.unwrap_or(0) ^ 0x4444_ABCD;

    let mut xn = vec![0.0f32; h_dim];
    let mut q = vec![0.0f32; h_dim];
    let mut k = vec![0.0f32; kv_dim];
    let mut v = vec![0.0f32; kv_dim];
    let mut attn_out = vec![0.0f32; h_dim];
    let mut o_out = vec![0.0f32; h_dim];
    let mut gate = vec![0.0f32; inter];
    let mut up = vec![0.0f32; inter];
    let mut down = vec![0.0f32; h_dim];

    for l in 0..n_layers {
        let layer = TransformedLayer::load_and_quarot_single(
            st,
            l,
            has_qkv_bias,
            residual_rot.as_ref(),
            enable_r4_down,
            r4_seed,
        )?;

        let mut h_attn = BlockHessianAccum::new(h_dim);
        let mut h_o = BlockHessianAccum::new(h_dim);
        let mut h_mlp = BlockHessianAccum::new(h_dim);
        let mut h_down = BlockHessianAccum::new(inter);

        for seq in &mut seqs {
            let slen = seq.len();
            let mut k_cache = Vec::with_capacity(slen * kv_dim);
            let mut v_cache = Vec::with_capacity(slen * kv_dim);
            let mut scores = vec![0.0f32; slen];

            let mut b_attn = Vec::with_capacity(slen);
            let mut b_o = Vec::with_capacity(slen);
            let mut b_mlp = Vec::with_capacity(slen);
            let mut b_down = Vec::with_capacity(slen);

            for (pos, x) in seq.iter_mut().enumerate() {
                rms_norm(x, &layer.input_norm, eps, &mut xn);
                b_attn.push(xn.clone());

                matvec_f32_avx2(&layer.q_proj, &xn, &mut q, true);
                matvec_f32_avx2(&layer.k_proj, &xn, &mut k, true);
                matvec_f32_avx2(&layer.v_proj, &xn, &mut v, true);
                if let Some(ref b) = layer.q_bias { for i in 0..h_dim { q[i] += b[i]; } }
                if let Some(ref b) = layer.k_bias { for i in 0..kv_dim { k[i] += b[i]; } }
                if let Some(ref b) = layer.v_bias { for i in 0..kv_dim { v[i] += b[i]; } }

                let cos_row = &rope_cos[pos * half..(pos + 1) * half];
                let sin_row = &rope_sin[pos * half..(pos + 1) * half];
                apply_rope(&mut q, n_heads, head_dim, cos_row, sin_row);
                apply_rope(&mut k, n_kv, head_dim, cos_row, sin_row);
                k_cache.extend_from_slice(&k);
                v_cache.extend_from_slice(&v);

                let cur_len = pos + 1;
                attn_out.fill(0.0);
                for h in 0..n_heads {
                    let kvh = h / gqa;
                    let qh = &q[h * head_dim..(h + 1) * head_dim];
                    let mut max_s = f32::NEG_INFINITY;
                    for t in 0..cur_len {
                        let kh = &k_cache[t * kv_dim + kvh * head_dim..t * kv_dim + (kvh + 1) * head_dim];
                        let sc = crate::bp_group_exec::dot_f32_avx2(qh, kh) * inv_sqrt_d;
                        scores[t] = sc;
                        if sc > max_s { max_s = sc; }
                    }
                    let mut sum_e = 0.0f32;
                    for t in 0..cur_len {
                        let e = (scores[t] - max_s).exp();
                        scores[t] = e;
                        sum_e += e;
                    }
                    let inv_e = 1.0 / sum_e;
                    let oh = &mut attn_out[h * head_dim..(h + 1) * head_dim];
                    for t in 0..cur_len {
                        let w = scores[t] * inv_e;
                        let vh = &v_cache[t * kv_dim + kvh * head_dim..t * kv_dim + (kvh + 1) * head_dim];
                        crate::bp_group_exec::axpy_f32_avx2(oh, vh, w);
                    }
                }

                b_o.push(attn_out.clone());
                matvec_f32_avx2(&layer.o_proj, &attn_out, &mut o_out, true);
                for i in 0..h_dim { x[i] += o_out[i]; }

                rms_norm(x, &layer.post_norm, eps, &mut xn);
                b_mlp.push(xn.clone());

                matvec_f32_avx2(&layer.gate_proj, &xn, &mut gate, true);
                matvec_f32_avx2(&layer.up_proj, &xn, &mut up, true);
                for i in 0..inter {
                    let g = gate[i];
                    gate[i] = (g / (1.0 + (-g).exp())) * up[i];
                }
                if layer.down_online_hadamard {
                    if let Some(ref s) = layer.down_hadamard_signs {
                        for i in 0..inter { gate[i] *= s[i]; }
                    }
                    let blk = largest_pow2_divisor(inter).min(256);
                    fwht_block_inplace(&mut gate, blk);
                }
                b_down.push(gate.clone());
                matvec_f32_avx2(&layer.down_proj, &gate, &mut down, true);
                for i in 0..h_dim { x[i] += down[i]; }
            }

            h_attn.add_batch(&b_attn);
            h_o.add_batch(&b_o);
            h_mlp.add_batch(&b_mlp);
            h_down.add_batch(&b_down);
        }

        let attn_u = h_attn.cholesky_hinv(damp_frac);
        let o_u = h_o.cholesky_hinv(damp_frac);
        let mlp_u = h_mlp.cholesky_hinv(damp_frac);
        let down_u = h_down.cholesky_hinv(damp_frac);
        let hd_attn = h_attn.diag_h();
        let hd_o = h_o.diag_h();
        let hd_mlp = h_mlp.diag_h();
        let hd_down = h_down.diag_h();
        let hds: [Vec<f64>; 7] = [
            hd_attn.clone(), hd_attn.clone(), hd_attn,
            hd_o, hd_mlp.clone(), hd_mlp, hd_down,
        ];
        let down_ma = h_down.mean_abs();
        on_layer(l, &layer, &attn_u, &o_u, &mlp_u, &down_u, &hds, &down_ma)?;
    }

    Ok((residual_rot, total_tokens))
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let mut ss = 0.0f32;
    for &v in x { ss += v * v; }
    let inv = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() { out[i] = x[i] * inv * w[i]; }
}

fn apply_rope(v: &mut [f32], n_heads: usize, head_dim: usize, cos_row: &[f32], sin_row: &[f32]) {
    let half = head_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let x0 = v[base + i];
            let x1 = v[base + i + half];
            v[base + i] = x0 * cos_row[i] - x1 * sin_row[i];
            v[base + i + half] = x0 * sin_row[i] + x1 * cos_row[i];
        }
    }
}

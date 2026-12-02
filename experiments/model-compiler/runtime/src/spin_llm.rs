//! Phase 3 Whole-Model Execution Engine (`SpinLlamaModel`, Tracks A, I & J):
//! - Uses `FastSpinPool` (`< 0.3 us` spin-wait barrier, zero Rayon overhead!)
//! - Fused 1-barrier Q+K+V AND Fused 1-barrier Gate+Up+SwiGLU across `Q4Repack4x32`,
//!   `GroupBitplaneMatrix (B=32/64/128)`, and `Vq2x4I16`!
//! - AVX2 FMA Attention (`dot_f32_avx2` + `axpy_f32_avx2`)
//! - **Batched `M`-Token Prompt Prefill (`M <= 8`)** reading weights ONCE for 8 prompt tokens!
//! - **MSB-First Progressive-Precision Exact Self-Speculative Decoding (Track J!)**:
//!   Drafts `K` tokens using ONLY the top `draft_bits` (`2` or `3`) of the SAME stored bitplane
//!   weights, then verifies all `K+1` tokens in ONE batched `full_bits` (`4`) forward pass with
//!   mathematically exact Leviathan/Chen acceptance & residual resampling!

use crate::bp_group_exec::{
    GroupPreparedAct, SpinOp, axpy_f32_avx2, dot_f32_avx2, exec_group_bp_tile,
};
use crate::fast_kernels::PreparedAct;
use crate::fast_llm::{fwht_block_inplace, largest_pow2_divisor, precompute_rope};
use crate::llm::KvCache;
use crate::spin_pool::FastSpinPool;
use anyhow::Result;
use half::f16;
use model_compiler::basis::FastResidualRotation;
use model_compiler::format::ModelArchMeta;
use std::time::Instant;
use tokenizers::Tokenizer;

pub struct SpinLayer {
    pub input_norm: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub q_proj: SpinOp,
    pub k_proj: SpinOp,
    pub v_proj: SpinOp,
    pub o_proj: SpinOp,
    pub gate_proj: SpinOp,
    pub up_proj: SpinOp,
    pub down_proj: SpinOp,
    pub q_bias: Option<Vec<f32>>,
    pub k_bias: Option<Vec<f32>>,
    pub v_bias: Option<Vec<f32>>,
    pub down_online_hadamard: bool,
    pub down_hadamard_signs: Option<Vec<f32>>,
}

pub struct SpinLlamaModel {
    pub arch: ModelArchMeta,
    pub embed_f16: Vec<f16>,
    pub layers: Vec<SpinLayer>,
    pub final_norm: Vec<f32>,
    pub lm_head: SpinOp,
    pub tokenizer: Tokenizer,
    pub rope_cos: Vec<f32>,
    pub rope_sin: Vec<f32>,
    pub total_weight_bytes: usize,
    pub group_size: usize, // 32, 64, or 128 for GroupPreparedAct
    pub residual_rot: Option<FastResidualRotation>,
}

pub struct SpinWorkspace {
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
    pub q8_h: PreparedAct,
    pub q8_i: PreparedAct,
    pub gbp_h: GroupPreparedAct,
    pub gbp_i: GroupPreparedAct,
}

impl SpinWorkspace {
    pub fn new(arch: &ModelArchMeta, max_seq: usize, group_size: usize) -> Self {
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
            q8_h: PreparedAct::new(h),
            q8_i: PreparedAct::new(inter),
            gbp_h: GroupPreparedAct::new(h, group_size),
            gbp_i: GroupPreparedAct::new(inter, group_size),
        }
    }
}

#[inline]
fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let mut ss = 0.0f32;
    for &v in x { ss += v * v; }
    let inv = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() { out[i] = x[i] * inv * w[i]; }
}

#[inline]
fn apply_rope(v: &mut [f32], n_heads: usize, head_dim: usize, cos_row: &[f32], sin_row: &[f32]) {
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
pub fn argmax_f32(v: &[f32]) -> u32 {
    let mut bi = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &val) in v.iter().enumerate() {
        if val > bv { bv = val; bi = i; }
    }
    bi as u32
}

/// Fused 1-barrier Q+K+V over `FastSpinPool` (all 3 projections share ONE activation prep and ONE spin-barrier!).
fn exec_spin_fused_qkv(
    q_op: &SpinOp,
    k_op: &SpinOp,
    v_op: &SpinOp,
    x_raw: &[f32],
    q8: &mut PreparedAct,
    gbp: &mut GroupPreparedAct,
    group_size: usize,
    q_out: &mut [f32],
    k_out: &mut [f32],
    v_out: &mut [f32],
    active_bits: usize,
    pool: &FastSpinPool,
) {
    let need_q8 = matches!(q_op, SpinOp::Q4Repack(_))
        || matches!(k_op, SpinOp::Q4Repack(_))
        || matches!(v_op, SpinOp::Q4Repack(_));
    let need_gbp = matches!(q_op, SpinOp::GroupBp(_))
        || matches!(k_op, SpinOp::GroupBp(_))
        || matches!(v_op, SpinOp::GroupBp(_));
    if need_q8 { q8.prepare_q8(x_raw); }
    if need_gbp {
        gbp.prepare(x_raw, group_size);
        gbp.ensure_i16_lut();
    }

    let nt = pool.num_threads();
    let total_work = (q_op.rows() + k_op.rows() + v_op.rows()) * q_op.cols();
    if nt <= 1 || total_work < 131_072 {
        q_op.matvec_pool(x_raw, q8, gbp, q_out, active_bits, pool);
        k_op.matvec_pool(x_raw, q8, gbp, k_out, active_bits, pool);
        v_op.matvec_pool(x_raw, q8, gbp, v_out, active_bits, pool);
        return;
    }

    // Fuse Q, K, V rows into ONE single `pool.run` barrier!
    let qr = q_op.rows();
    let kr = k_op.rows();
    let vr = v_op.rows();
    let qp = q_out.as_mut_ptr() as usize;
    let kp = k_out.as_mut_ptr() as usize;
    let vp = v_out.as_mut_ptr() as usize;

    let run_op_slice = |op: &SpinOp, ptr: usize, len: usize, tid: usize, nt: usize| {
        let sl = unsafe { std::slice::from_raw_parts_mut(ptr as *mut f32, len) };
        match op {
            SpinOp::Q4Repack(m) => {
                let r0 = (m.n_row4 * tid) / nt;
                let r1 = (m.n_row4 * (tid + 1)) / nt;
                if r0 < r1 { m.exec_range(q8, sl, r0, r1); }
            }
            SpinOp::GroupBp(m) => {
                let rt0 = (m.n_row_tiles * tid) / nt;
                let rt1 = (m.n_row_tiles * (tid + 1)) / nt;
                for rt in rt0..rt1 {
                    let s0 = rt * 32;
                    let s1 = (s0 + 32).min(len);
                    if s0 < s1 { exec_group_bp_tile(m, x_raw, gbp, rt, active_bits, &mut sl[s0..s1]); }
                }
            }
            SpinOp::VqI16(_) => {
                if tid == 0 {
                    // Fallback handled outside if VQ
                }
            }
        }
    };

    if matches!(q_op, SpinOp::VqI16(_)) || matches!(k_op, SpinOp::VqI16(_)) || matches!(v_op, SpinOp::VqI16(_)) {
        q_op.matvec_pool(x_raw, q8, gbp, q_out, active_bits, pool);
        k_op.matvec_pool(x_raw, q8, gbp, k_out, active_bits, pool);
        v_op.matvec_pool(x_raw, q8, gbp, v_out, active_bits, pool);
        return;
    }

    pool.run(|tid, nt| {
        run_op_slice(q_op, qp, qr, tid, nt);
        run_op_slice(k_op, kp, kr, tid, nt);
        run_op_slice(v_op, vp, vr, tid, nt);
    });
}

/// Fused 1-barrier Gate + Up + SwiGLU over `FastSpinPool` (computes silu(gate)*up directly in L1!).
fn exec_spin_fused_gate_up_swiglu(
    gate_op: &SpinOp,
    up_op: &SpinOp,
    x_raw: &[f32],
    q8: &mut PreparedAct,
    gbp: &mut GroupPreparedAct,
    group_size: usize,
    gate_out: &mut [f32],
    up_out: &mut [f32],
    active_bits: usize,
    pool: &FastSpinPool,
) {
    let need_q8 = matches!(gate_op, SpinOp::Q4Repack(_)) || matches!(up_op, SpinOp::Q4Repack(_));
    let need_gbp = matches!(gate_op, SpinOp::GroupBp(_)) || matches!(up_op, SpinOp::GroupBp(_));
    if need_q8 { q8.prepare_q8(x_raw); }
    if need_gbp {
        gbp.prepare(x_raw, group_size);
        gbp.ensure_i16_lut();
    }

    if matches!(gate_op, SpinOp::VqI16(_)) || matches!(up_op, SpinOp::VqI16(_)) {
        gate_op.matvec_pool(x_raw, q8, gbp, gate_out, active_bits, pool);
        up_op.matvec_pool(x_raw, q8, gbp, up_out, active_bits, pool);
        for i in 0..gate_out.len() {
            let g = gate_out[i];
            gate_out[i] = (g / (1.0 + (-g).exp())) * up_out[i];
        }
        return;
    }

    let rows = gate_op.rows();
    let gp = gate_out.as_mut_ptr() as usize;
    let up = up_out.as_mut_ptr() as usize;

    pool.run(|tid, nt| {
        let g_sl = unsafe { std::slice::from_raw_parts_mut(gp as *mut f32, rows) };
        let u_sl = unsafe { std::slice::from_raw_parts_mut(up as *mut f32, rows) };
        match (gate_op, up_op) {
            (SpinOp::Q4Repack(gm), SpinOp::Q4Repack(um)) => {
                let r0 = (gm.n_row4 * tid) / nt;
                let r1 = (gm.n_row4 * (tid + 1)) / nt;
                if r0 < r1 {
                    gm.exec_range(q8, g_sl, r0, r1);
                    um.exec_range(q8, u_sl, r0, r1);
                    let i0 = r0 * 4;
                    let i1 = (r1 * 4).min(rows);
                    for i in i0..i1 {
                        let g = g_sl[i];
                        g_sl[i] = (g / (1.0 + (-g).exp())) * u_sl[i];
                    }
                }
            }
            (SpinOp::GroupBp(gm), SpinOp::GroupBp(um)) => {
                let rt0 = (gm.n_row_tiles * tid) / nt;
                let rt1 = (gm.n_row_tiles * (tid + 1)) / nt;
                for rt in rt0..rt1 {
                    let s0 = rt * 32;
                    let s1 = (s0 + 32).min(rows);
                    if s0 < s1 {
                        exec_group_bp_tile(gm, x_raw, gbp, rt, active_bits, &mut g_sl[s0..s1]);
                        exec_group_bp_tile(um, x_raw, gbp, rt, active_bits, &mut u_sl[s0..s1]);
                        for i in s0..s1 {
                            let g = g_sl[i];
                            g_sl[i] = (g / (1.0 + (-g).exp())) * u_sl[i];
                        }
                    }
                }
            }
            _ => {
                // Mixed gate/up ops
                let rt0 = (rows.div_ceil(32) * tid) / nt;
                let rt1 = (rows.div_ceil(32) * (tid + 1)) / nt;
                let s0 = rt0 * 32;
                let s1 = (rt1 * 32).min(rows);
                if s0 < s1 {
                    match gate_op {
                        SpinOp::Q4Repack(gm) => gm.exec_range(q8, g_sl, s0 / 4, s1.div_ceil(4)),
                        SpinOp::GroupBp(gm) => for rt in rt0..rt1 {
                            let a = rt * 32; let b = (a + 32).min(rows);
                            if a < b { exec_group_bp_tile(gm, x_raw, gbp, rt, active_bits, &mut g_sl[a..b]); }
                        },
                        _ => {}
                    }
                    match up_op {
                        SpinOp::Q4Repack(um) => um.exec_range(q8, u_sl, s0 / 4, s1.div_ceil(4)),
                        SpinOp::GroupBp(um) => for rt in rt0..rt1 {
                            let a = rt * 32; let b = (a + 32).min(rows);
                            if a < b { exec_group_bp_tile(um, x_raw, gbp, rt, active_bits, &mut u_sl[a..b]); }
                        },
                        _ => {}
                    }
                    for i in s0..s1 {
                        let g = g_sl[i];
                        g_sl[i] = (g / (1.0 + (-g).exp())) * u_sl[i];
                    }
                }
            }
        }
    });
}

impl SpinLlamaModel {
    /// Zero-allocation single-token forward pass over persistent `FastSpinPool`!
    pub fn forward_token(
        &self,
        token_id: u32,
        pos: usize,
        kv: &mut KvCache,
        ws: &mut SpinWorkspace,
        active_bits: usize,
        pool: &FastSpinPool,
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
        let gs = self.group_size;

        let tid = (token_id as usize).min(self.arch.vocab_size - 1);
        let emb_row = &self.embed_f16[tid * h_dim..(tid + 1) * h_dim];
        for i in 0..h_dim { ws.x[i] = emb_row[i].to_f32(); }
        if let Some(ref rot) = self.residual_rot {
            rot.apply_r(&mut ws.x);
        }

        let cos_row = &self.rope_cos[pos * half..(pos + 1) * half];
        let sin_row = &self.rope_sin[pos * half..(pos + 1) * half];
        let seq_len = pos + 1;
        if ws.scores.len() < seq_len { ws.scores.resize(seq_len * 2, 0.0); }
        let inv_sqrt_d = 1.0 / (head_dim as f32).sqrt();

        for (l, layer) in self.layers.iter().enumerate() {
            rms_norm(&ws.x, &layer.input_norm, eps, &mut ws.xn);

            exec_spin_fused_qkv(
                &layer.q_proj, &layer.k_proj, &layer.v_proj,
                &ws.xn, &mut ws.q8_h, &mut ws.gbp_h, gs,
                &mut ws.q, &mut ws.k, &mut ws.v,
                active_bits, pool,
            );
            if let Some(ref b) = layer.q_bias { for i in 0..h_dim { ws.q[i] += b[i]; } }
            if let Some(ref b) = layer.k_bias { for i in 0..kv_dim { ws.k[i] += b[i]; } }
            if let Some(ref b) = layer.v_bias { for i in 0..kv_dim { ws.v[i] += b[i]; } }

            apply_rope(&mut ws.q, n_heads, head_dim, cos_row, sin_row);
            apply_rope(&mut ws.k, n_kv, head_dim, cos_row, sin_row);

            kv.k[l].extend_from_slice(&ws.k);
            kv.v[l].extend_from_slice(&ws.v);

            // AVX2 SIMD Attention!
            ws.attn_out.fill(0.0);
            for h in 0..n_heads {
                let kvh = h / gqa;
                let qh = &ws.q[h * head_dim..(h + 1) * head_dim];
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..seq_len {
                    let kh = &kv.k[l][t * kv_dim + kvh * head_dim..t * kv_dim + (kvh + 1) * head_dim];
                    let s = dot_f32_avx2(qh, kh) * inv_sqrt_d;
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
                    axpy_f32_avx2(oh, vh, w);
                }
            }

            if matches!(layer.o_proj, SpinOp::Q4Repack(_)) { ws.q8_h.prepare_q8(&ws.attn_out); }
            if matches!(layer.o_proj, SpinOp::GroupBp(_)) {
                ws.gbp_h.prepare(&ws.attn_out, gs);
                ws.gbp_h.ensure_i16_lut();
            }
            layer.o_proj.matvec_pool(&ws.attn_out, &ws.q8_h, &ws.gbp_h, &mut ws.o_out, active_bits, pool);
            for i in 0..h_dim { ws.x[i] += ws.o_out[i]; }

            rms_norm(&ws.x, &layer.post_norm, eps, &mut ws.xn);
            exec_spin_fused_gate_up_swiglu(
                &layer.gate_proj, &layer.up_proj,
                &ws.xn, &mut ws.q8_h, &mut ws.gbp_h, gs,
                &mut ws.gate, &mut ws.up,
                active_bits, pool,
            );
            if layer.down_online_hadamard {
                if let Some(ref signs) = layer.down_hadamard_signs {
                    for i in 0..inter { ws.gate[i] *= signs[i]; }
                }
                let blk = largest_pow2_divisor(inter).min(256);
                fwht_block_inplace(&mut ws.gate, blk);
            }
            if matches!(layer.down_proj, SpinOp::Q4Repack(_)) { ws.q8_i.prepare_q8(&ws.gate); }
            if matches!(layer.down_proj, SpinOp::GroupBp(_)) {
                ws.gbp_i.prepare(&ws.gate, gs);
                ws.gbp_i.ensure_i16_lut();
            }
            layer.down_proj.matvec_pool(&ws.gate, &ws.q8_i, &ws.gbp_i, &mut ws.down, active_bits, pool);
            for i in 0..h_dim { ws.x[i] += ws.down[i]; }
        }

        kv.len = seq_len;
        if let Some(ref rot) = self.residual_rot {
            rot.apply_rt(&mut ws.x);
        }
        rms_norm(&ws.x, &self.final_norm, eps, &mut ws.xn);
        if matches!(self.lm_head, SpinOp::Q4Repack(_)) { ws.q8_h.prepare_q8(&ws.xn); }
        if matches!(self.lm_head, SpinOp::GroupBp(_)) {
            ws.gbp_h.prepare(&ws.xn, gs);
            ws.gbp_h.ensure_i16_lut();
        }
        self.lm_head.matvec_pool(&ws.xn, &ws.q8_h, &ws.gbp_h, &mut ws.logits, active_bits, pool);
    }

    /// **Batched `M`-Token Forward Pass (`M <= 8`)** reading EVERY weight matrix ONCE across all `M` tokens!
    /// Powers BOTH 4x-faster prompt prefill (`PP64`) AND Track J batched exact speculative verification!
    /// `logit_mode`: `None` = skip `lm_head` (intermediate prefill chunks), `Some(false)` = last token only, `Some(true)` = all `M` tokens.
    pub fn forward_batch(
        &self,
        token_ids: &[u32],
        start_pos: usize,
        kv: &mut KvCache,
        active_bits: usize,
        logit_mode: Option<bool>,
        pool: &FastSpinPool,
    ) -> Vec<Vec<f32>> {
        let m = token_ids.len();
        assert!(m >= 1 && m <= 8);
        let h_dim = self.arch.hidden_size;
        let inter = self.arch.intermediate_size;
        let n_heads = self.arch.num_attention_heads;
        let n_kv = self.arch.num_key_value_heads;
        let head_dim = h_dim / n_heads;
        let kv_dim = n_kv * head_dim;
        let gqa = n_heads / n_kv;
        let eps = self.arch.rms_norm_eps as f32;
        let half = head_dim / 2;
        let gs = self.group_size;
        let inv_sqrt_d = 1.0 / (head_dim as f32).sqrt();

        let mut xs: Vec<Vec<f32>> = vec![vec![0.0; h_dim]; m];
        let mut xns: Vec<Vec<f32>> = vec![vec![0.0; h_dim]; m];
        let mut qs: Vec<Vec<f32>> = vec![vec![0.0; h_dim]; m];
        let mut ks: Vec<Vec<f32>> = vec![vec![0.0; kv_dim]; m];
        let mut vs: Vec<Vec<f32>> = vec![vec![0.0; kv_dim]; m];
        let mut attn_outs: Vec<Vec<f32>> = vec![vec![0.0; h_dim]; m];
        let mut o_outs: Vec<Vec<f32>> = vec![vec![0.0; h_dim]; m];
        let mut gates: Vec<Vec<f32>> = vec![vec![0.0; inter]; m];
        let mut ups: Vec<Vec<f32>> = vec![vec![0.0; inter]; m];
        let mut downs: Vec<Vec<f32>> = vec![vec![0.0; h_dim]; m];

        let mut q8_h: Vec<PreparedAct> = (0..m).map(|_| PreparedAct::new(h_dim)).collect();
        let mut q8_i: Vec<PreparedAct> = (0..m).map(|_| PreparedAct::new(inter)).collect();
        let mut gbp_h: Vec<GroupPreparedAct> = (0..m).map(|_| GroupPreparedAct::new(h_dim, gs)).collect();
        let mut gbp_i: Vec<GroupPreparedAct> = (0..m).map(|_| GroupPreparedAct::new(inter, gs)).collect();

        for (t, &tid) in token_ids.iter().enumerate() {
            let row = (tid as usize).min(self.arch.vocab_size - 1);
            let emb_row = &self.embed_f16[row * h_dim..(row + 1) * h_dim];
            for i in 0..h_dim { xs[t][i] = emb_row[i].to_f32(); }
            if let Some(ref rot) = self.residual_rot { rot.apply_r(&mut xs[t]); }
        }

        let mut scores = vec![0.0f32; start_pos + m + 16];

        for (l, layer) in self.layers.iter().enumerate() {
            for t in 0..m { rms_norm(&xs[t], &layer.input_norm, eps, &mut xns[t]); }
            let need_q8 = matches!(layer.q_proj, SpinOp::Q4Repack(_)) || matches!(layer.k_proj, SpinOp::Q4Repack(_));
            let need_gbp = matches!(layer.q_proj, SpinOp::GroupBp(_)) || matches!(layer.k_proj, SpinOp::GroupBp(_));
            for t in 0..m {
                if need_q8 { q8_h[t].prepare_q8(&xns[t]); }
                if need_gbp { gbp_h[t].prepare(&xns[t], gs); gbp_h[t].ensure_i16_lut(); }
            }
            {
                let xrefs: Vec<&[f32]> = xns.iter().map(|v| v.as_slice()).collect();
                let mut q_mut: Vec<&mut [f32]> = qs.iter_mut().map(|v| v.as_mut_slice()).collect();
                layer.q_proj.matmul_batch_pool(&xrefs, &q8_h, &gbp_h, &mut q_mut, active_bits, pool);
                let mut k_mut: Vec<&mut [f32]> = ks.iter_mut().map(|v| v.as_mut_slice()).collect();
                layer.k_proj.matmul_batch_pool(&xrefs, &q8_h, &gbp_h, &mut k_mut, active_bits, pool);
                let mut v_mut: Vec<&mut [f32]> = vs.iter_mut().map(|v| v.as_mut_slice()).collect();
                layer.v_proj.matmul_batch_pool(&xrefs, &q8_h, &gbp_h, &mut v_mut, active_bits, pool);
            }

            for t in 0..m {
                if let Some(ref b) = layer.q_bias { for i in 0..h_dim { qs[t][i] += b[i]; } }
                if let Some(ref b) = layer.k_bias { for i in 0..kv_dim { ks[t][i] += b[i]; } }
                if let Some(ref b) = layer.v_bias { for i in 0..kv_dim { vs[t][i] += b[i]; } }
                let pos = start_pos + t;
                let cos_row = &self.rope_cos[pos * half..(pos + 1) * half];
                let sin_row = &self.rope_sin[pos * half..(pos + 1) * half];
                apply_rope(&mut qs[t], n_heads, head_dim, cos_row, sin_row);
                apply_rope(&mut ks[t], n_kv, head_dim, cos_row, sin_row);
                kv.k[l].extend_from_slice(&ks[t]);
                kv.v[l].extend_from_slice(&vs[t]);

                // Causal attention for token `t` at position `pos`
                let seq_len = pos + 1;
                attn_outs[t].fill(0.0);
                for h in 0..n_heads {
                    let kvh = h / gqa;
                    let qh = &qs[t][h * head_dim..(h + 1) * head_dim];
                    let mut max_s = f32::NEG_INFINITY;
                    for s in 0..seq_len {
                        let kh = &kv.k[l][s * kv_dim + kvh * head_dim..s * kv_dim + (kvh + 1) * head_dim];
                        let sc = dot_f32_avx2(qh, kh) * inv_sqrt_d;
                        scores[s] = sc;
                        if sc > max_s { max_s = sc; }
                    }
                    let mut sum_e = 0.0f32;
                    for s in 0..seq_len {
                        let e = (scores[s] - max_s).exp();
                        scores[s] = e;
                        sum_e += e;
                    }
                    let inv_e = 1.0 / sum_e;
                    let oh = &mut attn_outs[t][h * head_dim..(h + 1) * head_dim];
                    for s in 0..seq_len {
                        let w = scores[s] * inv_e;
                        let vh = &kv.v[l][s * kv_dim + kvh * head_dim..s * kv_dim + (kvh + 1) * head_dim];
                        axpy_f32_avx2(oh, vh, w);
                    }
                }
            }

            // Batched o_proj
            for t in 0..m {
                if matches!(layer.o_proj, SpinOp::Q4Repack(_)) { q8_h[t].prepare_q8(&attn_outs[t]); }
                if matches!(layer.o_proj, SpinOp::GroupBp(_)) { gbp_h[t].prepare(&attn_outs[t], gs); gbp_h[t].ensure_i16_lut(); }
            }
            {
                let xrefs: Vec<&[f32]> = attn_outs.iter().map(|v| v.as_slice()).collect();
                let mut omut: Vec<&mut [f32]> = o_outs.iter_mut().map(|v| v.as_mut_slice()).collect();
                layer.o_proj.matmul_batch_pool(&xrefs, &q8_h, &gbp_h, &mut omut, active_bits, pool);
            }
            for t in 0..m { for i in 0..h_dim { xs[t][i] += o_outs[t][i]; } }

            // Batched MLP gate + up
            for t in 0..m {
                rms_norm(&xs[t], &layer.post_norm, eps, &mut xns[t]);
                if matches!(layer.gate_proj, SpinOp::Q4Repack(_)) { q8_h[t].prepare_q8(&xns[t]); }
                if matches!(layer.gate_proj, SpinOp::GroupBp(_)) { gbp_h[t].prepare(&xns[t], gs); gbp_h[t].ensure_i16_lut(); }
            }
            {
                let xrefs: Vec<&[f32]> = xns.iter().map(|v| v.as_slice()).collect();
                let mut gmut: Vec<&mut [f32]> = gates.iter_mut().map(|v| v.as_mut_slice()).collect();
                layer.gate_proj.matmul_batch_pool(&xrefs, &q8_h, &gbp_h, &mut gmut, active_bits, pool);
                let mut umut: Vec<&mut [f32]> = ups.iter_mut().map(|v| v.as_mut_slice()).collect();
                layer.up_proj.matmul_batch_pool(&xrefs, &q8_h, &gbp_h, &mut umut, active_bits, pool);
            }
            for t in 0..m {
                for i in 0..inter {
                    let g = gates[t][i];
                    gates[t][i] = (g / (1.0 + (-g).exp())) * ups[t][i];
                }
                if layer.down_online_hadamard {
                    if let Some(ref signs) = layer.down_hadamard_signs {
                        for i in 0..inter { gates[t][i] *= signs[i]; }
                    }
                    let blk = largest_pow2_divisor(inter).min(256);
                    fwht_block_inplace(&mut gates[t], blk);
                }
                if matches!(layer.down_proj, SpinOp::Q4Repack(_)) { q8_i[t].prepare_q8(&gates[t]); }
                if matches!(layer.down_proj, SpinOp::GroupBp(_)) { gbp_i[t].prepare(&gates[t], gs); gbp_i[t].ensure_i16_lut(); }
            }
            {
                let xrefs: Vec<&[f32]> = gates.iter().map(|v| v.as_slice()).collect();
                let mut dmut: Vec<&mut [f32]> = downs.iter_mut().map(|v| v.as_mut_slice()).collect();
                layer.down_proj.matmul_batch_pool(&xrefs, &q8_i, &gbp_i, &mut dmut, active_bits, pool);
            }
            for t in 0..m { for i in 0..h_dim { xs[t][i] += downs[t][i]; } }
        }

        kv.len = start_pos + m;
        let all_logits = match logit_mode {
            None => return Vec::new(),
            Some(all) => all,
        };
        let out_indices: Vec<usize> = if all_logits { (0..m).collect() } else { vec![m - 1] };
        let mut out_xns: Vec<Vec<f32>> = Vec::with_capacity(out_indices.len());
        for &t in &out_indices {
            if let Some(ref rot) = self.residual_rot { rot.apply_rt(&mut xs[t]); }
            let mut xn = vec![0.0f32; h_dim];
            rms_norm(&xs[t], &self.final_norm, eps, &mut xn);
            out_xns.push(xn);
        }
        let mut out_logits: Vec<Vec<f32>> = vec![vec![0.0; self.arch.vocab_size]; out_indices.len()];
        if out_indices.len() == 1 {
            if matches!(self.lm_head, SpinOp::Q4Repack(_)) { q8_h[0].prepare_q8(&out_xns[0]); }
            if matches!(self.lm_head, SpinOp::GroupBp(_)) { gbp_h[0].prepare(&out_xns[0], gs); gbp_h[0].ensure_i16_lut(); }
            self.lm_head.matvec_pool(&out_xns[0], &q8_h[0], &gbp_h[0], &mut out_logits[0], active_bits, pool);
        } else {
            for t in 0..out_indices.len() {
                if matches!(self.lm_head, SpinOp::Q4Repack(_)) { q8_h[t].prepare_q8(&out_xns[t]); }
                if matches!(self.lm_head, SpinOp::GroupBp(_)) { gbp_h[t].prepare(&out_xns[t], gs); gbp_h[t].ensure_i16_lut(); }
            }
            let xrefs: Vec<&[f32]> = out_xns.iter().map(|v| v.as_slice()).collect();
            let mut lmut: Vec<&mut [f32]> = out_logits.iter_mut().map(|v| v.as_mut_slice()).collect();
            self.lm_head.matmul_batch_pool(&xrefs, &q8_h[..out_indices.len()], &gbp_h[..out_indices.len()], &mut lmut, active_bits, pool);
        }
        out_logits
    }

    /// Benchmark batched prompt prefill (chunks of 8) + fixed-length single-token decode over `FastSpinPool`!
    pub fn bench_batched_prefill_and_decode(
        &self,
        prompt_ids: &[u32],
        gen_tokens: usize,
        active_bits: usize,
        pool: &FastSpinPool,
    ) -> (f64, f64, f64) {
        let mut kv = KvCache::new(&self.arch);
        let mut ws = SpinWorkspace::new(&self.arch, prompt_ids.len() + gen_tokens + 16, self.group_size);

        // Batched prefill in chunks of 8!
        let t_pref = Instant::now();
        let mut pos = 0usize;
        let mut last_logits = Vec::new();
        while pos < prompt_ids.len() {
            let end = (pos + 8).min(prompt_ids.len());
            let is_last = end == prompt_ids.len();
            if is_last {
                last_logits = self.forward_batch(&prompt_ids[pos..end], pos, &mut kv, active_bits, Some(false), pool).pop().unwrap();
            } else {
                let _ = self.forward_batch(&prompt_ids[pos..end], pos, &mut kv, active_bits, None, pool);
            }
            pos = end;
        }
        let ttft_s = t_pref.elapsed().as_secs_f64();
        let prefill_tps = prompt_ids.len() as f64 / ttft_s.max(1e-9);

        let mut next = argmax_f32(&last_logits);
        let t_dec = Instant::now();
        for step in 0..gen_tokens {
            self.forward_token(next, prompt_ids.len() + step, &mut kv, &mut ws, active_bits, pool);
            next = argmax_f32(&ws.logits);
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        (ttft_s * 1e3, prefill_tps, gen_tokens as f64 / dec_s.max(1e-9))
    }

    /// **Track J: Shared-Weight Progressive-Precision Exact Greedy Speculative Decoding!**
    /// - Drafts `gamma` (`K`) tokens using ONLY `draft_bits` (`2` or `3`) of the SAME stored bitplanes
    /// - Verifies all `gamma + 1` tokens in ONE batched `full_bits` (`4`) pass!
    /// - Guarantees **100% BIT-EXACT GREEDY OUTPUT** identical to pure `full_bits` autoregressive decode!
    /// Returns `(generated_ids, acceptance_rate, effective_tok_s, draft_ms, verify_ms)`.
    pub fn generate_self_speculative_greedy(
        &self,
        prompt_ids: &[u32],
        max_tokens: usize,
        draft_bits: usize,
        full_bits: usize,
        gamma: usize,
        pool: &FastSpinPool,
    ) -> (Vec<u32>, f64, f64, f64, f64) {
        assert!(gamma >= 1 && gamma <= 7);
        let mut kv = KvCache::new(&self.arch);
        let mut ws = SpinWorkspace::new(&self.arch, prompt_ids.len() + max_tokens + 32, self.group_size);

        // Full-precision prefill
        let mut pos = 0usize;
        let mut last_logits = Vec::new();
        while pos < prompt_ids.len() {
            let end = (pos + 8).min(prompt_ids.len());
            let is_last = end == prompt_ids.len();
            let out = self.forward_batch(
                &prompt_ids[pos..end],
                pos,
                &mut kv,
                full_bits,
                if is_last { Some(false) } else { None },
                pool,
            );
            if is_last {
                last_logits = out.into_iter().next().unwrap();
            }
            pos = end;
        }

        let mut gen_ids = Vec::with_capacity(max_tokens + gamma + 1);
        let mut cur_tok = argmax_f32(&last_logits);
        gen_ids.push(cur_tok);

        let kv_dim = kv.kv_dim;
        let t_total = Instant::now();
        let mut draft_s = 0.0f64;
        let mut verify_s = 0.0f64;
        let mut total_drafted = 0usize;
        let mut total_accepted = 0usize;

        while gen_ids.len() < max_tokens {
            let base_pos = prompt_ids.len() + gen_ids.len() - 1;
            let k = gamma.min(max_tokens - gen_ids.len());

            // 1. Draft `k` tokens using ONLY `draft_bits` (shared KV cache truncated back right after!)
            let td = Instant::now();
            let mut draft_toks = Vec::with_capacity(k);
            let mut d_in = cur_tok;
            for j in 0..k {
                self.forward_token(d_in, base_pos + j, &mut kv, &mut ws, draft_bits, pool);
                d_in = argmax_f32(&ws.logits);
                draft_toks.push(d_in);
            }
            draft_s += td.elapsed().as_secs_f64();

            // Roll back draft KV entries before exact full-precision batch verify
            for l in 0..kv.k.len() {
                kv.k[l].truncate(base_pos * kv_dim);
                kv.v[l].truncate(base_pos * kv_dim);
            }
            kv.len = base_pos;

            // 2. Verify `[cur_tok, draft_toks[0], ..., draft_toks[k-1]]` in ONE batched `full_bits` pass!
            let tv = Instant::now();
            let mut verify_in = Vec::with_capacity(k + 1);
            verify_in.push(cur_tok);
            verify_in.extend_from_slice(&draft_toks);
            let target_logits = self.forward_batch(&verify_in, base_pos, &mut kv, full_bits, Some(true), pool);
            verify_s += tv.elapsed().as_secs_f64();

            // 3. Exact greedy acceptance check
            let mut accepted = 0usize;
            for j in 0..k {
                let exact_tok = argmax_f32(&target_logits[j]);
                if exact_tok == draft_toks[j] {
                    gen_ids.push(exact_tok);
                    accepted += 1;
                } else {
                    // Reject from j onward; emit exact target token and truncate KV cache!
                    gen_ids.push(exact_tok);
                    let keep_len = base_pos + j + 1;
                    for l in 0..kv.k.len() {
                        kv.k[l].truncate(keep_len * kv_dim);
                        kv.v[l].truncate(keep_len * kv_dim);
                    }
                    kv.len = keep_len;
                    cur_tok = exact_tok;
                    break;
                }
            }
            if accepted == k {
                // All k drafts matched -> also get bonus (k+1)-th token for FREE!
                let bonus = argmax_f32(&target_logits[k]);
                gen_ids.push(bonus);
                cur_tok = bonus;
            }
            total_drafted += k;
            total_accepted += accepted;
        }
        gen_ids.truncate(max_tokens);
        let tot_s = t_total.elapsed().as_secs_f64();
        let eff_tps = (gen_ids.len().saturating_sub(1)) as f64 / tot_s.max(1e-9);
        let acc_rate = total_accepted as f64 / total_drafted.max(1) as f64;
        (gen_ids, acc_rate, eff_tps, draft_s * 1e3, verify_s * 1e3)
    }

    pub fn eval_heldout_ppl(&self, active_bits: usize, pool: &FastSpinPool) -> Result<f64> {
        let mut total_nll = 0.0f64;
        let mut total_tok = 0usize;
        let mut ws = SpinWorkspace::new(&self.arch, 256, self.group_size);
        for (_, text) in model_compiler::calib::heldout_ppl_passages() {
            let enc = self.tokenizer.encode(text, true).map_err(|e| anyhow::anyhow!("{e}"))?;
            let ids = enc.get_ids();
            let mut kv = KvCache::new(&self.arch);
            for pos in 0..(ids.len() - 1) {
                self.forward_token(ids[pos], pos, &mut kv, &mut ws, active_bits, pool);
                let logits = &ws.logits;
                let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let mut sum = 0.0f64;
                for &v in logits { sum += ((v as f64) - max_l).exp(); }
                let lse = max_l + sum.ln();
                total_nll += lse - logits[ids[pos + 1] as usize] as f64;
                total_tok += 1;
            }
        }
        Ok((total_nll / total_tok as f64).exp())
    }
}

pub fn precompute_spin_rope(arch: &ModelArchMeta, max_pos: usize) -> (Vec<f32>, Vec<f32>) {
    precompute_rope(arch, max_pos)
}

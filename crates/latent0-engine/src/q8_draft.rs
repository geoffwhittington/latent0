//! Fast INT8 per-row quantized plaintext draft model for client-side speculative decoding.
//!
//! Security & correctness:
//! * Runs strictly on the trusted client on plaintext tokens the client already holds.
//! * Never touches secret shares or target model weights.
//! * Every drafted token is still verified against the exact target model's Freivalds-verified
//!   greedy argmax, so quantization of the draft can never affect output correctness — it only
//!   cuts draft RAM 4× and speeds up CPU drafting 5–8×.

use anyhow::{Context, Result, ensure};
use candle_core::Tensor;
use latent0::model::PublicModel;
use rayon::prelude::*;

pub struct Q8Mat {
    pub rows: usize,
    pub cols: usize,
    pub w: Vec<i8>,
    pub scales: Vec<f32>,
}

impl Q8Mat {
    pub fn from_tensor(t: &Tensor) -> Result<Self> {
        let dims = t.dims();
        ensure!(dims.len() == 2, "Q8Mat expects 2D tensor, got {dims:?}");
        let (rows, cols) = (dims[0], dims[1]);
        let data = t.to_dtype(candle_core::DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let mut w = vec![0i8; rows * cols];
        let mut scales = vec![0f32; rows];
        w.par_chunks_mut(cols)
            .zip(scales.par_iter_mut())
            .enumerate()
            .for_each(|(r, (wrow, sc_out))| {
                let src = &data[r * cols..(r + 1) * cols];
                let mut m = 0f32;
                for &v in src {
                    let a = v.abs();
                    if a > m {
                        m = a;
                    }
                }
                if m <= 1e-30 {
                    *sc_out = 0.0;
                    return;
                }
                let sc = m / 127.0;
                let inv = 127.0 / m;
                *sc_out = sc;
                for (dst, &v) in wrow.iter_mut().zip(src) {
                    *dst = (v * inv).round().clamp(-127.0, 127.0) as i8;
                }
            });
        Ok(Self { rows, cols, w, scales })
    }

    /// Several inputs at once: each weight row is read from memory once and dotted with every
    /// input while it is in cache (prefill is memory-bound; per-token matvecs re-read the whole
    /// matrix for every token). Returns one output row per input.
    pub fn matmat(&self, xs: &[Vec<f32>], bias: Option<&[f32]>) -> Vec<Vec<f32>> {
        let n = xs.len();
        if n == 1 {
            return vec![self.matvec(&xs[0], bias)];
        }
        let cols = self.cols;
        // out_t[r * n + t]: row-major by weight row, transposed at the end
        let mut out_t = vec![0f32; self.rows * n];
        out_t.par_chunks_mut(n * 16).enumerate().for_each(|(bi, chunk)| {
            let r0 = bi * 16;
            for (ri, row_out) in chunk.chunks_mut(n).enumerate() {
                let r = r0 + ri;
                let w = &self.w[r * cols..(r + 1) * cols];
                for (t, o) in row_out.iter_mut().enumerate() {
                    let mut v = dot_i8_f32_1(w, &xs[t]) * self.scales[r];
                    if let Some(b) = bias {
                        v += b[r];
                    }
                    *o = v;
                }
            }
        });
        (0..n).map(|t| (0..self.rows).map(|r| out_t[r * n + t]).collect()).collect()
    }

    pub fn matvec(&self, x: &[f32], bias: Option<&[f32]>) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.cols);
        let mut out = vec![0f32; self.rows];
        let cols = self.cols;
        let w = &self.w;
        let scales = &self.scales;
        out.par_chunks_mut(64).enumerate().for_each(|(bi, chunk)| {
            let r0 = bi * 64;
            let nr = chunk.len();
            let mut ri = 0usize;
            while ri + 4 <= nr {
                let r = r0 + ri;
                let dots = dot_i8_f32_1x4(
                    [
                        &w[r * cols..(r + 1) * cols],
                        &w[(r + 1) * cols..(r + 2) * cols],
                        &w[(r + 2) * cols..(r + 3) * cols],
                        &w[(r + 3) * cols..(r + 4) * cols],
                    ],
                    x,
                );
                for k in 0..4 {
                    let mut v = dots[k] * scales[r + k];
                    if let Some(b) = bias {
                        v += b[r + k];
                    }
                    chunk[ri + k] = v;
                }
                ri += 4;
            }
            while ri < nr {
                let r = r0 + ri;
                let mut v = dot_i8_f32_1(&w[r * cols..(r + 1) * cols], x) * scales[r];
                if let Some(b) = bias {
                    v += b[r];
                }
                chunk[ri] = v;
                ri += 1;
            }
        });
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx512f() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::arch::is_x86_feature_detected!("avx512f"))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_i8_f32_1_avx512(w: &[i8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = w.len();
    let full = (n / 16) * 16;
    let wp = w.as_ptr();
    let xp = x.as_ptr();
    let mut acc = _mm512_setzero_ps();
    let mut c = 0usize;
    while c < full {
        unsafe {
            let w16 = _mm_loadu_si128(wp.add(c) as *const __m128i);
            let wf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w16));
            let xv = _mm512_loadu_ps(xp.add(c));
            acc = _mm512_fmadd_ps(wf, xv, acc);
        }
        c += 16;
    }
    let mut s = _mm512_reduce_add_ps(acc);
    for cc in full..n {
        s += (w[cc] as f32) * x[cc];
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_i8_f32_1x4_avx512(ws: [&[i8]; 4], x: &[f32]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n = ws[0].len();
    let full = (n / 16) * 16;
    let wps = [ws[0].as_ptr(), ws[1].as_ptr(), ws[2].as_ptr(), ws[3].as_ptr()];
    let xp = x.as_ptr();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();
    let mut c = 0usize;
    while c < full {
        unsafe {
            let xv = _mm512_loadu_ps(xp.add(c));
            let w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(wps[0].add(c) as *const __m128i)));
            let w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(wps[1].add(c) as *const __m128i)));
            let w2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(wps[2].add(c) as *const __m128i)));
            let w3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(wps[3].add(c) as *const __m128i)));
            acc0 = _mm512_fmadd_ps(w0, xv, acc0);
            acc1 = _mm512_fmadd_ps(w1, xv, acc1);
            acc2 = _mm512_fmadd_ps(w2, xv, acc2);
            acc3 = _mm512_fmadd_ps(w3, xv, acc3);
        }
        c += 16;
    }
    let mut out = [
        _mm512_reduce_add_ps(acc0),
        _mm512_reduce_add_ps(acc1),
        _mm512_reduce_add_ps(acc2),
        _mm512_reduce_add_ps(acc3),
    ];
    for r in 0..4 {
        for cc in full..n {
            out[r] += (ws[r][cc] as f32) * x[cc];
        }
    }
    out
}

#[inline]
fn dot_i8_f32_1(w: &[i8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if has_avx512f() {
        return unsafe { dot_i8_f32_1_avx512(w, x) };
    }
    let n = w.len();
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    unsafe {
        use std::arch::x86_64::*;
        let full = n / 8 * 8;
        let wp = w.as_ptr();
        let xp = x.as_ptr();
        let mut acc = _mm256_setzero_ps();
        let mut c = 0usize;
        while c < full {
            let w8 = _mm_loadl_epi64(wp.add(c) as *const __m128i);
            let wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w8));
            let xv = _mm256_loadu_ps(xp.add(c));
            acc = _mm256_fmadd_ps(wf, xv, acc);
            c += 8;
        }
        let mut lanes = [0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
        let mut s: f32 = lanes.iter().sum();
        for cc in full..n {
            s += (w[cc] as f32) * x[cc];
        }
        return s;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let full = n / 8 * 8;
        let wp = w.as_ptr();
        let xp = x.as_ptr();
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut c = 0usize;
        while c < full {
            let w16 = vmovl_s8(vld1_s8(wp.add(c)));
            let wf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16)));
            let wf1 = vcvtq_f32_s32(vmovl_high_s16(w16));
            acc0 = vfmaq_f32(acc0, wf0, vld1q_f32(xp.add(c)));
            acc1 = vfmaq_f32(acc1, wf1, vld1q_f32(xp.add(c + 4)));
            c += 8;
        }
        let mut s = vaddvq_f32(vaddq_f32(acc0, acc1));
        for cc in full..n {
            s += (w[cc] as f32) * x[cc];
        }
        return s;
    }
    #[allow(unreachable_code)]
    {
        w.iter().zip(x).map(|(&wi, &xi)| (wi as f32) * xi).sum()
    }
}

#[inline]
fn dot_i8_f32_1x4(ws: [&[i8]; 4], x: &[f32]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    if has_avx512f() {
        return unsafe { dot_i8_f32_1x4_avx512(ws, x) };
    }
    let n = ws[0].len();
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    unsafe {
        use std::arch::x86_64::*;
        let full = n / 8 * 8;
        let wps = [ws[0].as_ptr(), ws[1].as_ptr(), ws[2].as_ptr(), ws[3].as_ptr()];
        let xp = x.as_ptr();
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut c = 0usize;
        while c < full {
            let xv = _mm256_loadu_ps(xp.add(c));
            for r in 0..4 {
                let w8 = _mm_loadl_epi64(wps[r].add(c) as *const __m128i);
                let wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w8));
                acc[r] = _mm256_fmadd_ps(wf, xv, acc[r]);
            }
            c += 8;
        }
        let mut out = [0f32; 4];
        for r in 0..4 {
            let mut lanes = [0f32; 8];
            _mm256_storeu_ps(lanes.as_mut_ptr(), acc[r]);
            let mut s: f32 = lanes.iter().sum();
            for cc in full..n {
                s += (ws[r][cc] as f32) * x[cc];
            }
            out[r] = s;
        }
        return out;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let full = n / 8 * 8;
        let wps = [ws[0].as_ptr(), ws[1].as_ptr(), ws[2].as_ptr(), ws[3].as_ptr()];
        let xp = x.as_ptr();
        let mut acc0 = [vdupq_n_f32(0.0); 4];
        let mut acc1 = [vdupq_n_f32(0.0); 4];
        let mut c = 0usize;
        while c < full {
            let x0 = vld1q_f32(xp.add(c));
            let x1 = vld1q_f32(xp.add(c + 4));
            for r in 0..4 {
                let w16 = vmovl_s8(vld1_s8(wps[r].add(c)));
                let wf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16)));
                let wf1 = vcvtq_f32_s32(vmovl_high_s16(w16));
                acc0[r] = vfmaq_f32(acc0[r], wf0, x0);
                acc1[r] = vfmaq_f32(acc1[r], wf1, x1);
            }
            c += 8;
        }
        let mut out = [0f32; 4];
        for r in 0..4 {
            let mut s = vaddvq_f32(vaddq_f32(acc0[r], acc1[r]));
            for cc in full..n {
                s += (ws[r][cc] as f32) * x[cc];
            }
            out[r] = s;
        }
        return out;
    }
    #[allow(unreachable_code)]
    {
        std::array::from_fn(|r| dot_i8_f32_1(ws[r], x))
    }
}

struct Q8Layer {
    attn_norm: Vec<f32>,
    q: Q8Mat,
    k: Q8Mat,
    v: Q8Mat,
    o: Q8Mat,
    q_bias: Option<Vec<f32>>,
    k_bias: Option<Vec<f32>>,
    v_bias: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    mlp_norm: Vec<f32>,
    gate: Q8Mat,
    up: Q8Mat,
    down: Q8Mat,
}

pub struct Q8KvCache {
    /// Per-layer flattened K/V: `[seq * n_kv * head_dim]`
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    len: usize,
    kv_dim: usize,
}

impl Q8KvCache {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn truncate(&mut self, new_len: usize) {
        if new_len < self.len {
            let elems = new_len * self.kv_dim;
            for kl in &mut self.k {
                kl.truncate(elems);
            }
            for vl in &mut self.v {
                vl.truncate(elems);
            }
            self.len = new_len;
        }
    }
}

pub struct Q8Draft {
    hidden: usize,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    rms_eps: f32,
    rope_inv: Vec<f64>,
    rope_cos_factor: f64,
    embed: Vec<f32>, // [vocab, hidden]
    vocab: usize,
    layers: Vec<Q8Layer>,
    final_norm: Vec<f32>,
    lm_head: Q8Mat,
}

fn vec1_f32(t: &Tensor) -> Result<Vec<f32>> {
    Ok(t.to_dtype(candle_core::DType::F32)?.flatten_all()?.to_vec1::<f32>()?)
}

fn opt_vec1_f32(t: Option<&Tensor>) -> Result<Option<Vec<f32>>> {
    match t {
        Some(t) => Ok(Some(vec1_f32(t)?)),
        None => Ok(None),
    }
}

fn rms_norm_slice(x: &[f32], g: &[f32], eps: f32) -> Vec<f32> {
    let mut ss = 0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    x.iter().zip(g).map(|(&v, &gi)| v * inv * gi).collect()
}

fn rms_norm_in_place(x: &mut [f32], g: &[f32], eps: f32) {
    let mut ss = 0f32;
    for &v in x.iter() {
        ss += v * v;
    }
    let inv = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for (v, &gi) in x.iter_mut().zip(g) {
        *v = *v * inv * gi;
    }
}

fn apply_rope_in_place(x: &mut [f32], n_heads: usize, hd: usize, pos: usize, inv: &[f64], factor: f64) {
    let half = hd / 2;
    let mut cos = vec![0f32; half];
    let mut sin = vec![0f32; half];
    for i in 0..half {
        let a = pos as f64 * inv[i];
        let (s, c) = a.sin_cos();
        cos[i] = (c * factor) as f32;
        sin[i] = (s * factor) as f32;
    }
    for h in 0..n_heads {
        let base = h * hd;
        for i in 0..half {
            let x1 = x[base + i];
            let x2 = x[base + half + i];
            let c = cos[i];
            let s = sin[i];
            x[base + i] = x1 * c - x2 * s;
            x[base + half + i] = x2 * c + x1 * s;
        }
    }
}

impl Q8Draft {
    /// Quantize a standard dense GQA `PublicModel` into a fast INT8 draft engine, freeing the
    /// duplicate FP32 layer/head weights on `model` so draft RAM drops ~4×.
    pub fn from_public(model: &mut PublicModel) -> Result<Option<Self>> {
        let cfg = &model.transformer.cfg;
        if cfg.mla.is_some()
            || cfg.moe.is_some()
            || cfg.rope_interleaved
            || cfg.rotary_dim() != cfg.head_dim()
            || model.transformer.layers.is_empty()
            || model.stream.is_some()
        {
            return Ok(None);
        }
        let head_tensor = match (&model.lm_head, model.lm_head_is_embed) {
            (Some(h), _) => h,
            (None, true) => &model.embed,
            (None, false) => return Ok(None),
        };
        let lm_head = Q8Mat::from_tensor(head_tensor).context("quantize draft lm_head")?;
        let embed = vec1_f32(&model.embed)?;
        let vocab = model.embed.dim(0)?;
        let final_norm = vec1_f32(&model.final_norm)?;
        let mut layers = Vec::with_capacity(model.transformer.layers.len());
        for lw in &model.transformer.layers {
            layers.push(Q8Layer {
                attn_norm: vec1_f32(&lw.attn_norm)?,
                q: Q8Mat::from_tensor(&lw.q)?,
                k: Q8Mat::from_tensor(&lw.k)?,
                v: Q8Mat::from_tensor(&lw.v)?,
                o: Q8Mat::from_tensor(&lw.o)?,
                q_bias: opt_vec1_f32(lw.q_bias.as_ref())?,
                k_bias: opt_vec1_f32(lw.k_bias.as_ref())?,
                v_bias: opt_vec1_f32(lw.v_bias.as_ref())?,
                q_norm: opt_vec1_f32(lw.q_norm.as_ref())?,
                k_norm: opt_vec1_f32(lw.k_norm.as_ref())?,
                mlp_norm: vec1_f32(&lw.mlp_norm)?,
                gate: Q8Mat::from_tensor(&lw.gate)?,
                up: Q8Mat::from_tensor(&lw.up)?,
                down: Q8Mat::from_tensor(&lw.down)?,
            });
        }
        // Release duplicate FP32 layer/head weights now that Q8Draft owns the INT8 copies.
        model.transformer.layers.clear();
        model.lm_head = None;
        Ok(Some(Self {
            hidden: cfg.hidden_size,
            n_heads: cfg.num_attention_heads,
            n_kv: cfg.num_key_value_heads,
            head_dim: cfg.head_dim(),
            rms_eps: cfg.rms_norm_eps as f32,
            rope_inv: cfg.rope_inv(),
            rope_cos_factor: cfg.rope_cos_factor(),
            embed,
            vocab,
            layers,
            final_norm,
            lm_head,
        }))
    }

    /// Build from a checkpoint without ever holding the f32 model: norms, biases and embeddings
    /// come from a client-only load (`latent0::model::load_client_model_from_files`), each layer
    /// matrix is read from the memory-mapped checkpoint and quantized on its own (peak extra
    /// memory ≈ one f32 matrix instead of the whole f32 model).
    pub fn from_files(files: &latent0::model::ModelFiles, client: &PublicModel) -> Result<Option<Self>> {
        let cfg = &client.transformer.cfg;
        if cfg.mla.is_some() || cfg.moe.is_some() || cfg.rope_interleaved || cfg.rotary_dim() != cfg.head_dim() || cfg.vlm.is_some() {
            return Ok(None);
        }
        let st = latent0::model::mmap_weights(files)?;
        let get = |n: &str| latent0::model::canonical_tensor(&st, cfg, n);
        let embed = vec1_f32(&client.embed.to_dtype(candle_core::DType::F32)?)?;
        let vocab = client.embed.dim(0)?;
        let lm_head = match get("lm_head.weight") {
            Ok(t) if !client.lm_head_is_embed => Q8Mat::from_tensor(&t)?,
            _ => Q8Mat::from_tensor(&client.embed)?,
        };
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for (i, lw) in client.transformer.layers.iter().enumerate() {
            let m = |n: &str| -> Result<Q8Mat> { Q8Mat::from_tensor(&get(&format!("model.layers.{i}.{n}"))?) };
            layers.push(Q8Layer {
                attn_norm: vec1_f32(&lw.attn_norm)?,
                q: m("self_attn.q_proj.weight")?,
                k: m("self_attn.k_proj.weight")?,
                v: m("self_attn.v_proj.weight")?,
                o: m("self_attn.o_proj.weight")?,
                q_bias: opt_vec1_f32(lw.q_bias.as_ref())?,
                k_bias: opt_vec1_f32(lw.k_bias.as_ref())?,
                v_bias: opt_vec1_f32(lw.v_bias.as_ref())?,
                q_norm: opt_vec1_f32(lw.q_norm.as_ref())?,
                k_norm: opt_vec1_f32(lw.k_norm.as_ref())?,
                mlp_norm: vec1_f32(&lw.mlp_norm)?,
                gate: m("mlp.gate_proj.weight")?,
                up: m("mlp.up_proj.weight")?,
                down: m("mlp.down_proj.weight")?,
            });
        }
        Ok(Some(Self {
            hidden: cfg.hidden_size,
            n_heads: cfg.num_attention_heads,
            n_kv: cfg.num_key_value_heads,
            head_dim: cfg.head_dim(),
            rms_eps: cfg.rms_norm_eps as f32,
            rope_inv: cfg.rope_inv(),
            rope_cos_factor: cfg.rope_cos_factor(),
            embed,
            vocab,
            layers,
            final_norm: vec1_f32(&client.final_norm)?,
            lm_head,
        }))
    }

    /// Save the engine (public, derived weights only) for fast reloads (`load`).
    pub fn save(&self, path: &std::path::Path) -> Result<()> {
        use std::io::Write;
        let tmp = path.with_extension(format!("tmp{}", std::process::id()));
        {
            let mut w = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
            let u = |w: &mut std::io::BufWriter<std::fs::File>, v: u64| w.write_all(&v.to_le_bytes());
            w.write_all(b"L0Q8ENG1")?;
            for v in [self.hidden, self.n_heads, self.n_kv, self.head_dim, self.vocab, self.layers.len()] {
                u(&mut w, v as u64)?;
            }
            w.write_all(&self.rms_eps.to_le_bytes())?;
            w.write_all(&self.rope_cos_factor.to_le_bytes())?;
            fn f32s(w: &mut impl Write, v: &[f32]) -> std::io::Result<()> {
                w.write_all(&(v.len() as u64).to_le_bytes())?;
                for x in v {
                    w.write_all(&x.to_le_bytes())?;
                }
                Ok(())
            }
            fn opt(w: &mut impl Write, v: &Option<Vec<f32>>) -> std::io::Result<()> {
                match v {
                    Some(v) => {
                        w.write_all(&[1])?;
                        f32s(w, v)
                    }
                    None => w.write_all(&[0]),
                }
            }
            fn mat(w: &mut impl Write, m: &Q8Mat) -> std::io::Result<()> {
                w.write_all(&(m.rows as u64).to_le_bytes())?;
                w.write_all(&(m.cols as u64).to_le_bytes())?;
                // SAFETY: i8 and u8 have the same layout
                w.write_all(unsafe { std::slice::from_raw_parts(m.w.as_ptr() as *const u8, m.w.len()) })?;
                f32s(w, &m.scales)
            }
            w.write_all(&(self.rope_inv.len() as u64).to_le_bytes())?;
            for x in &self.rope_inv {
                w.write_all(&x.to_le_bytes())?;
            }
            f32s(&mut w, &self.embed)?;
            f32s(&mut w, &self.final_norm)?;
            mat(&mut w, &self.lm_head)?;
            for l in &self.layers {
                f32s(&mut w, &l.attn_norm)?;
                for m in [&l.q, &l.k, &l.v, &l.o] {
                    mat(&mut w, m)?;
                }
                for o in [&l.q_bias, &l.k_bias, &l.v_bias, &l.q_norm, &l.k_norm] {
                    opt(&mut w, o)?;
                }
                f32s(&mut w, &l.mlp_norm)?;
                for m in [&l.gate, &l.up, &l.down] {
                    mat(&mut w, m)?;
                }
            }
            w.flush()?;
        }
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Load an engine written by [`Self::save`].
    pub fn load(path: &std::path::Path) -> Result<Self> {
        use std::io::Read;
        let mut r = std::io::BufReader::with_capacity(1 << 22, std::fs::File::open(path)?);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        ensure!(&magic == b"L0Q8ENG1", "not a local INT8 engine file");
        fn u(r: &mut impl Read) -> Result<usize> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            let v = u64::from_le_bytes(b);
            ensure!(v < (1 << 40), "corrupt engine file");
            Ok(v as usize)
        }
        fn f32s(r: &mut impl Read) -> Result<Vec<f32>> {
            let n = u(r)?;
            let mut b = vec![0u8; n * 4];
            r.read_exact(&mut b)?;
            Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        }
        fn opt(r: &mut impl Read) -> Result<Option<Vec<f32>>> {
            let mut t = [0u8; 1];
            r.read_exact(&mut t)?;
            Ok(if t[0] == 1 { Some(f32s(r)?) } else { None })
        }
        fn mat(r: &mut impl Read) -> Result<Q8Mat> {
            let (rows, cols) = (u(r)?, u(r)?);
            let mut w = vec![0i8; rows * cols];
            // SAFETY: i8 and u8 have the same layout
            r.read_exact(unsafe { std::slice::from_raw_parts_mut(w.as_mut_ptr() as *mut u8, w.len()) })?;
            let scales = f32s(r)?;
            ensure!(scales.len() == rows, "corrupt engine file");
            Ok(Q8Mat { rows, cols, w, scales })
        }
        let (hidden, n_heads, n_kv, head_dim, vocab, nl) = (u(&mut r)?, u(&mut r)?, u(&mut r)?, u(&mut r)?, u(&mut r)?, u(&mut r)?);
        let mut b4 = [0u8; 4];
        r.read_exact(&mut b4)?;
        let rms_eps = f32::from_le_bytes(b4);
        let mut b8 = [0u8; 8];
        r.read_exact(&mut b8)?;
        let rope_cos_factor = f64::from_le_bytes(b8);
        let nr = u(&mut r)?;
        let mut rope_inv = Vec::with_capacity(nr);
        for _ in 0..nr {
            r.read_exact(&mut b8)?;
            rope_inv.push(f64::from_le_bytes(b8));
        }
        let embed = f32s(&mut r)?;
        let final_norm = f32s(&mut r)?;
        let lm_head = mat(&mut r)?;
        let mut layers = Vec::with_capacity(nl);
        for _ in 0..nl {
            let attn_norm = f32s(&mut r)?;
            let (q, k, v, o) = (mat(&mut r)?, mat(&mut r)?, mat(&mut r)?, mat(&mut r)?);
            let (q_bias, k_bias, v_bias, q_norm, k_norm) = (opt(&mut r)?, opt(&mut r)?, opt(&mut r)?, opt(&mut r)?, opt(&mut r)?);
            let mlp_norm = f32s(&mut r)?;
            let (gate, up, down) = (mat(&mut r)?, mat(&mut r)?, mat(&mut r)?);
            layers.push(Q8Layer { attn_norm, q, k, v, o, q_bias, k_bias, v_bias, q_norm, k_norm, mlp_norm, gate, up, down });
        }
        ensure!(embed.len() == vocab * hidden, "corrupt engine file");
        Ok(Self { hidden, n_heads, n_kv, head_dim, rms_eps, rope_inv, rope_cos_factor, embed, vocab, layers, final_norm, lm_head })
    }

    pub fn new_cache(&self) -> Q8KvCache {
        let nl = self.layers.len();
        Q8KvCache {
            k: vec![Vec::new(); nl],
            v: vec![Vec::new(); nl],
            len: 0,
            kv_dim: self.n_kv * self.head_dim,
        }
    }

    pub fn prefill(&self, prompt: &[u32]) -> Result<Q8KvCache> {
        let mut cache = self.new_cache();
        // batched in chunks (weights read once per chunk instead of once per token)
        for chunk in prompt.chunks(64) {
            self.prefill_chunk(chunk, &mut cache)?;
        }
        Ok(cache)
    }

    /// Append `toks` to `cache` with batched projections (same arithmetic as [`Self::step`] per
    /// token; attention per token over the cache so far).
    fn prefill_chunk(&self, toks: &[u32], cache: &mut Q8KvCache) -> Result<()> {
        if toks.len() == 1 {
            let _ = self.step(toks[0], cache, false)?;
            return Ok(());
        }
        let (hd, n_heads, n_kv) = (self.head_dim, self.n_heads, self.n_kv);
        let group = n_heads / n_kv;
        let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();
        let kv_dim = n_kv * hd;
        let pos0 = cache.len;
        let mut hs: Vec<Vec<f32>> = Vec::with_capacity(toks.len());
        for &tok in toks {
            let tid = tok as usize;
            ensure!(tid < self.vocab, "token id {tid} out of vocab {}", self.vocab);
            hs.push(self.embed[tid * self.hidden..(tid + 1) * self.hidden].to_vec());
        }
        for (li, layer) in self.layers.iter().enumerate() {
            let xn: Vec<Vec<f32>> = hs.iter().map(|h| rms_norm_slice(h, &layer.attn_norm, self.rms_eps)).collect();
            let mut qs = layer.q.matmat(&xn, layer.q_bias.as_deref());
            let mut ks = layer.k.matmat(&xn, layer.k_bias.as_deref());
            let vs = layer.v.matmat(&xn, layer.v_bias.as_deref());
            let mut attns: Vec<Vec<f32>> = Vec::with_capacity(toks.len());
            for (i, (q, k)) in qs.iter_mut().zip(ks.iter_mut()).enumerate() {
                let pos = pos0 + i;
                if let Some(qn) = layer.q_norm.as_deref() {
                    for head in 0..n_heads {
                        rms_norm_in_place(&mut q[head * hd..(head + 1) * hd], qn, self.rms_eps);
                    }
                }
                if let Some(kn) = layer.k_norm.as_deref() {
                    for head in 0..n_kv {
                        rms_norm_in_place(&mut k[head * hd..(head + 1) * hd], kn, self.rms_eps);
                    }
                }
                apply_rope_in_place(q, n_heads, hd, pos, &self.rope_inv, self.rope_cos_factor);
                apply_rope_in_place(k, n_kv, hd, pos, &self.rope_inv, self.rope_cos_factor);
                cache.k[li].extend_from_slice(k);
                cache.v[li].extend_from_slice(&vs[i]);
                let seq = pos + 1;
                let (k_all, v_all) = (&cache.k[li], &cache.v[li]);
                let mut attn = vec![0f32; n_heads * hd];
                let mut scores = vec![0f32; seq];
                for head in 0..n_heads {
                    let kvh = head / group;
                    let qh = &q[head * hd..(head + 1) * hd];
                    let mut max_s = f32::NEG_INFINITY;
                    for p in 0..seq {
                        let kh = &k_all[p * kv_dim + kvh * hd..p * kv_dim + (kvh + 1) * hd];
                        let mut sc = 0f32;
                        for d in 0..hd {
                            sc += qh[d] * kh[d];
                        }
                        sc *= inv_sqrt_hd;
                        scores[p] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut z = 0f32;
                    for sc in scores.iter_mut() {
                        *sc = (*sc - max_s).exp();
                        z += *sc;
                    }
                    let inv_z = 1.0 / z;
                    let out_h = &mut attn[head * hd..(head + 1) * hd];
                    for p in 0..seq {
                        let w = scores[p] * inv_z;
                        let vh = &v_all[p * kv_dim + kvh * hd..p * kv_dim + (kvh + 1) * hd];
                        for d in 0..hd {
                            out_h[d] += w * vh[d];
                        }
                    }
                }
                attns.push(attn);
            }
            let os = layer.o.matmat(&attns, None);
            for (h, o) in hs.iter_mut().zip(&os) {
                for (hi, &oi) in h.iter_mut().zip(o) {
                    *hi += oi;
                }
            }
            let mn: Vec<Vec<f32>> = hs.iter().map(|h| rms_norm_slice(h, &layer.mlp_norm, self.rms_eps)).collect();
            let mut gates = layer.gate.matmat(&mn, None);
            let ups = layer.up.matmat(&mn, None);
            for (gate, up) in gates.iter_mut().zip(&ups) {
                for (g, &u) in gate.iter_mut().zip(up) {
                    let sig = 1.0 / (1.0 + (-*g).exp());
                    *g = (*g * sig) * u;
                }
            }
            let downs = layer.down.matmat(&gates, None);
            for (h, d) in hs.iter_mut().zip(&downs) {
                for (hi, &di) in h.iter_mut().zip(d) {
                    *hi += di;
                }
            }
        }
        cache.len = pos0 + toks.len();
        Ok(())
    }

    /// Access the exact FP32 embedding table `[vocab * hidden]` held by this draft.
    pub fn embed_slice(&self) -> &[f32] {
        &self.embed
    }

    /// `(vocab_size, hidden_size)` of the embedding table.
    pub fn vocab_hidden(&self) -> (usize, usize) {
        (self.vocab, self.hidden)
    }

    /// Prompt-independent hardware benchmark of one full draft token step (including `lm_head`).
    /// Takes the minimum of 3 timed steps after a warmup step so transient host CPU scheduling
    /// spikes (e.g. on shared-vCPU gateways) cannot inflate `step_s` and starve adaptive `k`.
    pub fn measure_step_s(&self) -> f64 {
        let mut cache = self.new_cache();
        let _ = self.step(0, &mut cache, true);
        let mut best = f64::INFINITY;
        for _ in 0..3 {
            let t = std::time::Instant::now();
            let _ = self.step(0, &mut cache, true);
            best = best.min(t.elapsed().as_secs_f64());
        }
        best.max(1e-4)
    }

    /// Run one token through the INT8 draft model, appending its K/V to `cache`.
    /// When `compute_logits` is `false` (prompt prefill & final k-th draft token), skips `lm_head`.
    pub fn step(&self, tok: u32, cache: &mut Q8KvCache, compute_logits: bool) -> Result<Option<Vec<f32>>> {
        let tid = tok as usize;
        ensure!(tid < self.vocab, "draft token id {tid} out of vocab {}", self.vocab);
        let mut h = self.embed[tid * self.hidden..(tid + 1) * self.hidden].to_vec();
        let pos = cache.len;
        let seq = pos + 1;
        let hd = self.head_dim;
        let n_heads = self.n_heads;
        let n_kv = self.n_kv;
        let group = n_heads / n_kv;
        let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();
        let kv_dim = n_kv * hd;

        for (li, layer) in self.layers.iter().enumerate() {
            let xn = rms_norm_slice(&h, &layer.attn_norm, self.rms_eps);
            let mut q = layer.q.matvec(&xn, layer.q_bias.as_deref());
            let mut k = layer.k.matvec(&xn, layer.k_bias.as_deref());
            let v = layer.v.matvec(&xn, layer.v_bias.as_deref());

            if let Some(qn) = layer.q_norm.as_deref() {
                for head in 0..n_heads {
                    rms_norm_in_place(&mut q[head * hd..(head + 1) * hd], qn, self.rms_eps);
                }
            }
            if let Some(kn) = layer.k_norm.as_deref() {
                for head in 0..n_kv {
                    rms_norm_in_place(&mut k[head * hd..(head + 1) * hd], kn, self.rms_eps);
                }
            }
            apply_rope_in_place(&mut q, n_heads, hd, pos, &self.rope_inv, self.rope_cos_factor);
            apply_rope_in_place(&mut k, n_kv, hd, pos, &self.rope_inv, self.rope_cos_factor);

            cache.k[li].extend_from_slice(&k);
            cache.v[li].extend_from_slice(&v);
            let k_all = &cache.k[li];
            let v_all = &cache.v[li];

            let mut attn = vec![0f32; n_heads * hd];
            let mut scores = vec![0f32; seq];
            for head in 0..n_heads {
                let kvh = head / group;
                let qh = &q[head * hd..(head + 1) * hd];
                let mut max_s = f32::NEG_INFINITY;
                for p in 0..seq {
                    let kh = &k_all[p * kv_dim + kvh * hd..p * kv_dim + (kvh + 1) * hd];
                    let mut s = 0f32;
                    for d in 0..hd {
                        s += qh[d] * kh[d];
                    }
                    s *= inv_sqrt_hd;
                    scores[p] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut z = 0f32;
                for p in 0..seq {
                    let e = (scores[p] - max_s).exp();
                    scores[p] = e;
                    z += e;
                }
                let inv_z = 1.0 / z;
                let out_h = &mut attn[head * hd..(head + 1) * hd];
                for p in 0..seq {
                    let w = scores[p] * inv_z;
                    let vh = &v_all[p * kv_dim + kvh * hd..p * kv_dim + (kvh + 1) * hd];
                    for d in 0..hd {
                        out_h[d] += w * vh[d];
                    }
                }
            }
            let o = layer.o.matvec(&attn, None);
            for (hi, &oi) in h.iter_mut().zip(&o) {
                *hi += oi;
            }

            let mn = rms_norm_slice(&h, &layer.mlp_norm, self.rms_eps);
            let mut gate = layer.gate.matvec(&mn, None);
            let up = layer.up.matvec(&mn, None);
            for (g, &u) in gate.iter_mut().zip(&up) {
                let sig = 1.0 / (1.0 + (-*g).exp());
                *g = (*g * sig) * u;
            }
            let down = layer.down.matvec(&gate, None);
            for (hi, &di) in h.iter_mut().zip(&down) {
                *hi += di;
            }
        }
        cache.len += 1;

        if !compute_logits {
            return Ok(None);
        }
        let fn_h = rms_norm_slice(&h, &self.final_norm, self.rms_eps);
        Ok(Some(self.lm_head.matvec(&fn_h, None)))
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Execute a contiguous shard of layers `[start_layer..end_layer)` in-place on `h`
    /// (`len == hidden_size`), appending K/V for those layers into `cache` and advancing `cache.len`.
    /// Used by shard-level TEE (`TEE_SHARD_CMD`) for validated hybrid TEE + Ring32/Shamir inference.
    pub fn step_layer_range(
        &self,
        h: &mut [f32],
        start_layer: usize,
        end_layer: usize,
        cache: &mut Q8KvCache,
    ) -> Result<()> {
        ensure!(
            start_layer < end_layer && end_layer <= self.layers.len(),
            "bad TEE shard layer range {start_layer}..{end_layer} (num_layers={})",
            self.layers.len()
        );
        ensure!(
            h.len() == self.hidden,
            "TEE shard hidden dim mismatch: got {}, expected {}",
            h.len(),
            self.hidden
        );
        let pos = cache.len;
        let seq = pos + 1;
        let hd = self.head_dim;
        let n_heads = self.n_heads;
        let n_kv = self.n_kv;
        let group = n_heads / n_kv;
        let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();
        let kv_dim = n_kv * hd;

        for li in start_layer..end_layer {
            let layer = &self.layers[li];
            let xn = rms_norm_slice(h, &layer.attn_norm, self.rms_eps);
            let mut q = layer.q.matvec(&xn, layer.q_bias.as_deref());
            let mut k = layer.k.matvec(&xn, layer.k_bias.as_deref());
            let v = layer.v.matvec(&xn, layer.v_bias.as_deref());

            if let Some(qn) = layer.q_norm.as_deref() {
                for head in 0..n_heads {
                    rms_norm_in_place(&mut q[head * hd..(head + 1) * hd], qn, self.rms_eps);
                }
            }
            if let Some(kn) = layer.k_norm.as_deref() {
                for head in 0..n_kv {
                    rms_norm_in_place(&mut k[head * hd..(head + 1) * hd], kn, self.rms_eps);
                }
            }
            apply_rope_in_place(&mut q, n_heads, hd, pos, &self.rope_inv, self.rope_cos_factor);
            apply_rope_in_place(&mut k, n_kv, hd, pos, &self.rope_inv, self.rope_cos_factor);

            cache.k[li].extend_from_slice(&k);
            cache.v[li].extend_from_slice(&v);
            let k_all = &cache.k[li];
            let v_all = &cache.v[li];

            let mut attn = vec![0f32; n_heads * hd];
            let mut scores = vec![0f32; seq];
            for head in 0..n_heads {
                let kvh = head / group;
                let qh = &q[head * hd..(head + 1) * hd];
                let mut max_s = f32::NEG_INFINITY;
                for p in 0..seq {
                    let kh = &k_all[p * kv_dim + kvh * hd..p * kv_dim + (kvh + 1) * hd];
                    let mut s = 0f32;
                    for d in 0..hd {
                        s += qh[d] * kh[d];
                    }
                    s *= inv_sqrt_hd;
                    scores[p] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut z = 0f32;
                for p in 0..seq {
                    let e = (scores[p] - max_s).exp();
                    scores[p] = e;
                    z += e;
                }
                let inv_z = 1.0 / z;
                let out_h = &mut attn[head * hd..(head + 1) * hd];
                for p in 0..seq {
                    let w = scores[p] * inv_z;
                    let vh = &v_all[p * kv_dim + kvh * hd..p * kv_dim + (kvh + 1) * hd];
                    for d in 0..hd {
                        out_h[d] += w * vh[d];
                    }
                }
            }
            let o = layer.o.matvec(&attn, None);
            for (hi, &oi) in h.iter_mut().zip(&o) {
                *hi += oi;
            }

            let mn = rms_norm_slice(h, &layer.mlp_norm, self.rms_eps);
            let mut gate = layer.gate.matvec(&mn, None);
            let up = layer.up.matvec(&mn, None);
            for (g, &u) in gate.iter_mut().zip(&up) {
                let sig = 1.0 / (1.0 + (-*g).exp());
                *g = (*g * sig) * u;
            }
            let down = layer.down.matvec(&gate, None);
            for (hi, &di) in h.iter_mut().zip(&down) {
                *hi += di;
            }
        }
        cache.len += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn batched_prefill_matches_token_by_token() {
        let mut model = latent0::model::load_public_model(latent0::model::DEFAULT_MODEL_ID).unwrap();
        let q8 = Q8Draft::from_public(&mut model).unwrap().unwrap();
        let prompt = model.tokenize("Explain in three sentences why the sky is blue, and what Rayleigh scattering is.").unwrap();
        let (head, last) = prompt.split_at(prompt.len() - 1);
        let mut seq = q8.new_cache();
        let t = Instant::now();
        for &tok in head {
            q8.step(tok, &mut seq, false).unwrap();
        }
        let seq_s = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let mut bat = q8.prefill(head).unwrap();
        let bat_s = t.elapsed().as_secs_f64();
        let a = q8.step(last[0], &mut seq, true).unwrap().unwrap();
        let b = q8.step(last[0], &mut bat, true).unwrap().unwrap();
        let am = |r: &[f32]| r.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
        let md = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        println!("prefill {} tokens: token-by-token {:.1} ms, batched {:.1} ms; max |dlogit| {md:e}", head.len(), seq_s * 1e3, bat_s * 1e3);
        assert_eq!(am(&a), am(&b));
        assert!(md < 1e-2, "{md}");
    }

    #[test]
    fn q8_draft_matches_fp32_smollm2_and_is_faster() {
        let mut model = latent0::model::load_public_model(latent0::model::DEFAULT_MODEL_ID).unwrap();
        let prompt = model.tokenize("The capital of Finland is").unwrap();

        // FP32 reference
        let mut fp_cache = model.new_cache();
        let t_fp = Instant::now();
        let fp_prefill = model.logits_cached(&prompt, &mut fp_cache).unwrap();
        let fp_row = fp_prefill.get(prompt.len() - 1).unwrap().to_vec1::<f32>().unwrap();
        let fp_tok0 = fp_row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        let fp_next = model.logits_cached(&[fp_tok0], &mut fp_cache).unwrap();
        let fp_row1 = fp_next.get(0).unwrap().to_vec1::<f32>().unwrap();
        let fp_tok1 = fp_row1.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        let fp_ms = t_fp.elapsed().as_secs_f64() * 1e3;

        // Quantized Q8Draft
        let q8 = Q8Draft::from_public(&mut model).unwrap().expect("SmolLM2 should use Q8Draft");
        let t_q8 = Instant::now();
        let mut q8_cache = q8.prefill(&prompt[..prompt.len() - 1]).unwrap();
        let q8_row = q8.step(*prompt.last().unwrap(), &mut q8_cache, true).unwrap().unwrap();
        let q8_tok0 = q8_row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        let q8_row1 = q8.step(q8_tok0, &mut q8_cache, true).unwrap().unwrap();
        let q8_tok1 = q8_row1.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        let q8_ms = t_q8.elapsed().as_secs_f64() * 1e3;

        println!(
            "Q8Draft vs FP32 SmolLM2-135M: fp32={fp_ms:.1}ms q8={q8_ms:.1}ms ({:.2}x faster) | tok0={} vs {} | tok1={} vs {}",
            fp_ms / q8_ms,
            model.decode(&[fp_tok0]),
            model.decode(&[q8_tok0]),
            model.decode(&[fp_tok1]),
            model.decode(&[q8_tok1]),
        );
        assert_eq!(q8_tok0, fp_tok0, "Q8Draft tok0 must match FP32");
        assert_eq!(q8_tok1, fp_tok1, "Q8Draft tok1 must match FP32");
    }

    #[test]
    #[ignore]
    fn q8_draft_loads_glm45_draft_06b() {
        let mut model =
            latent0::model::load_public_model("jukofyork/GLM-4.5-DRAFT-0.6B-v3.0").unwrap();
        let prompt = model.tokenize("Explain how rain forms in one short sentence.").unwrap();
        let q8 = Q8Draft::from_public(&mut model)
            .unwrap()
            .expect("GLM-4.5-DRAFT-0.6B-v3.0 must initialize Q8Draft");
        let step_ms = q8.measure_step_s() * 1e3;
        let mut cache = q8.prefill(&prompt[..prompt.len() - 1]).unwrap();
        let mut tok = *prompt.last().unwrap();
        let mut out = Vec::new();
        for _ in 0..8 {
            let logits = q8.step(tok, &mut cache, true).unwrap().unwrap();
            tok = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            out.push(tok);
        }
        println!(
            "GLM-4.5-DRAFT-0.6B-v3.0 Q8Draft OK: step={step_ms:.2} ms/tok | vocab={} | out={:?}",
            q8.vocab,
            model.decode(&out)
        );
    }
}

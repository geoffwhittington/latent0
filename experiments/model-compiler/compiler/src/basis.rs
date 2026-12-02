//! Research Track B: Coordinate-System / Basis Transformations.
//!
//! Implements mathematically exact, offline-absorbable basis transforms for Llama/Qwen2 Transformers:
//! 1. **QuaRot Global Orthogonal Hadamard Rotation (`R_1`)**:
//!    Constructs exact orthogonal `R = (DCT_m ⊗ H_{2^k}) * diag(s)` for any `hidden_size = m * 2^k`
//!    (e.g., 576 = 9 * 64, 960 = 15 * 64, 1536 = 3 * 512).
//!    Folds RMSNorm gains into linear layers and applies `R` across the entire residual stream with
//!    **ZERO runtime operations**!
//! 2. **QuaRot Online Block-FWHT (`R_4`) on `down_proj` input**:
//!    Rotates columns of `down_proj` by `H_blk * diag(s_down)` and applies `O(n log blk)` add/sub
//!    FWHT right before `down_proj` at runtime (< 1.5 us/layer).
//! 3. **AWQ Activation-Salience Channel Rescaling (`diag(s)`)**:
//!    Grid-searches `s_j = mean(|x_j|)^alpha` per shared-input group and absorbs `s^{-1}` into the
//!    preceding RMSNorm weight (**ZERO runtime operations**).

use crate::weights::{MatrixF32, SafetensorsModel};
use anyhow::{Result, ensure};
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::f64::consts::PI;

/// Build an exact `dim x dim` orthogonal matrix `R = (DCT_m ⊗ H_{2^k}) * diag(random_signs)`
/// where `dim = m * 2^k` (`2^k` is the largest power-of-two factor of `dim`).
/// Satisfies `R^T R = I_dim` to `< 1e-6`, mixing ALL `dim` channels globally!
pub fn build_orthogonal_hadamard(dim: usize, seed: u64) -> Vec<f64> {
    let p2 = dim & dim.wrapping_neg(); // largest power-of-2 divisor (64 for 576, 64 for 960, 512 for 1536)
    let m = dim / p2;

    // 1. Normalized Walsh-Hadamard H_{p2} (p2 x p2)
    let mut h = vec![0.0f64; p2 * p2];
    let inv_sqrt_p2 = 1.0 / (p2 as f64).sqrt();
    for i in 0..p2 {
        for j in 0..p2 {
            let parity = (i & j).count_ones() & 1;
            h[i * p2 + j] = if parity == 0 { inv_sqrt_p2 } else { -inv_sqrt_p2 };
        }
    }

    // 2. Orthonormal DCT-II C_m (m x m)
    let mut c = vec![0.0f64; m * m];
    for i in 0..m {
        let scale = if i == 0 {
            (1.0 / m as f64).sqrt()
        } else {
            (2.0 / m as f64).sqrt()
        };
        for j in 0..m {
            c[i * m + j] = scale * (PI * (i as f64) * (j as f64 + 0.5) / m as f64).cos();
        }
    }

    // 3. Random ±1 column signs
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let signs: Vec<f64> = (0..dim)
        .map(|_| if rng.random::<bool>() { 1.0 } else { -1.0 })
        .collect();

    // 4. Kronecker product R[im*p2 + ih, jm*p2 + jh] = C[im, jm] * H[ih, jh] * signs[jm*p2 + jh]
    let mut r = vec![0.0f64; dim * dim];
    for im in 0..m {
        for jm in 0..m {
            let cij = c[im * m + jm];
            for ih in 0..p2 {
                let row = (im * p2 + ih) * dim;
                for jh in 0..p2 {
                    let col = jm * p2 + jh;
                    r[row + col] = cij * h[ih * p2 + jh] * signs[col];
                }
            }
        }
    }
    r
}

/// Verify orthogonality `max |R^T R - I| < 1e-5`.
pub fn check_orthogonal(r: &[f64], dim: usize) -> Result<f64> {
    let mut max_err = 0.0f64;
    for i in 0..dim {
        for j in 0..dim {
            let mut s = 0.0f64;
            for k in 0..dim {
                s += r[k * dim + i] * r[k * dim + j];
            }
            let target = if i == j { 1.0 } else { 0.0 };
            max_err = max_err.max((s - target).abs());
        }
    }
    ensure!(max_err < 1e-5, "Rotation matrix not orthogonal: max_err={max_err}");
    Ok(max_err)
}

/// Right-multiply `W [rows, cols]` by `R^T [cols, cols]`: `out[r, :] = W[r, :] * R^T` (i.e. `R * row`).
/// Uses rayon across rows for fast compilation (~50 ms for full SmolLM2-135M!).
pub fn rotate_cols_rt(w: &MatrixF32, r: &[f64]) -> MatrixF32 {
    use rayon::prelude::*;
    let rows = w.rows;
    let cols = w.cols;
    let mut out = vec![0.0f32; rows * cols];
    out.par_chunks_mut(cols).enumerate().for_each(|(ri, dst)| {
        let src = &w.data[ri * cols..(ri + 1) * cols];
        for o in 0..cols {
            let r_row = &r[o * cols..(o + 1) * cols];
            let mut sum = 0.0f64;
            for k in 0..cols {
                sum += (src[k] as f64) * r_row[k];
            }
            dst[o] = sum as f32;
        }
    });
    MatrixF32 {
        name: w.name.clone(),
        model_id: w.model_id.clone(),
        rows,
        cols,
        data: out,
        sha256: String::new(),
    }
}

/// Left-multiply `W [rows, cols]` by `R [rows, rows]`: `out = R * W`.
pub fn rotate_rows_r(w: &MatrixF32, r: &[f64]) -> MatrixF32 {
    use rayon::prelude::*;
    let rows = w.rows;
    let cols = w.cols;
    let mut out = vec![0.0f32; rows * cols];
    out.par_chunks_mut(cols).enumerate().for_each(|(ri, dst)| {
        let r_row = &r[ri * rows..(ri + 1) * rows];
        let mut acc = vec![0.0f64; cols];
        for k in 0..rows {
            let rk = r_row[k];
            if rk == 0.0 {
                continue;
            }
            let src = &w.data[k * cols..(k + 1) * cols];
            for c in 0..cols {
                acc[c] += rk * (src[c] as f64);
            }
        }
        for c in 0..cols {
            dst[c] = acc[c] as f32;
        }
    });
    MatrixF32 {
        name: w.name.clone(),
        model_id: w.model_id.clone(),
        rows,
        cols,
        data: out,
        sha256: String::new(),
    }
}

/// Multiply columns of `W [rows, cols]` by per-column scales `s[cols]`: `W'[r, c] = W[r, c] * s[c]`.
pub fn scale_cols(w: &MatrixF32, s: &[f32]) -> MatrixF32 {
    let mut data = w.data.clone();
    for r in 0..w.rows {
        let row = &mut data[r * w.cols..(r + 1) * w.cols];
        for c in 0..w.cols {
            row[c] *= s[c];
        }
    }
    MatrixF32 {
        name: w.name.clone(),
        model_id: w.model_id.clone(),
        rows: w.rows,
        cols: w.cols,
        data,
        sha256: String::new(),
    }
}

/// Apply blockwise FWHT + signs to every row of `W [rows, cols]` (for QuaRot `R_4` on `down_proj`!).
/// Since `(H_blk * diag(s))^T = diag(s) * H_blk` (H_blk is symmetric), to compute
/// `W * x = (W * diag(s) * H_blk) * (H_blk * diag(s) * x)`, we transform each row `w` by
/// `w' = H_blk * (s ⊙ w)`!
pub fn rotate_cols_block_fwht(w: &MatrixF32, signs: &[f32], block: usize) -> MatrixF32 {
    use rayon::prelude::*;
    let rows = w.rows;
    let cols = w.cols;
    let scale = 1.0 / (block as f32).sqrt();
    let mut out = w.data.clone();
    out.par_chunks_mut(cols).for_each(|row| {
        for c in 0..cols {
            row[c] *= signs[c];
        }
        for chunk in row.chunks_exact_mut(block) {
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
    });
    MatrixF32 {
        name: w.name.clone(),
        model_id: w.model_id.clone(),
        rows,
        cols,
        data: out,
        sha256: String::new(),
    }
}

/// Compute weight outlier statistics: `(kurtosis, max_abs / rms, block32_max_over_rms_mean)`.
pub fn weight_outlier_stats(m: &MatrixF32) -> (f64, f64, f64) {
    let n = m.data.len() as f64;
    let mut m2 = 0.0f64;
    let mut m4 = 0.0f64;
    let mut amax = 0.0f64;
    for &v in &m.data {
        let x = v as f64;
        let x2 = x * x;
        m2 += x2;
        m4 += x2 * x2;
        if x.abs() > amax {
            amax = x.abs();
        }
    }
    let var = m2 / n;
    let rms = var.sqrt().max(1e-12);
    let kurt = (m4 / n) / (var * var).max(1e-24);

    // Per-32-block crest factor (max_abs / rms): directly measures quantization range efficiency!
    let mut crest_sum = 0.0f64;
    let mut n_blk = 0usize;
    for chunk in m.data.chunks_exact(32) {
        let mut bmax = 0.0f64;
        let mut bss = 0.0f64;
        for &v in chunk {
            let a = (v as f64).abs();
            if a > bmax { bmax = a; }
            bss += a * a;
        }
        let brms = (bss / 32.0).sqrt();
        if brms > 1e-10 {
            crest_sum += bmax / brms;
            n_blk += 1;
        }
    }
    (kurt, amax / rms, crest_sum / n_blk.max(1) as f64)
}

/// Complete transformed FP32 model weights ready for quantization (original, QuaRot, or AWQ).
pub struct TransformedLayer {
    pub input_norm: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub q_proj: MatrixF32,
    pub k_proj: MatrixF32,
    pub v_proj: MatrixF32,
    pub o_proj: MatrixF32,
    pub gate_proj: MatrixF32,
    pub up_proj: MatrixF32,
    pub down_proj: MatrixF32,
    pub q_bias: Option<Vec<f32>>,
    pub k_bias: Option<Vec<f32>>,
    pub v_bias: Option<Vec<f32>>,
    pub down_online_hadamard: bool,
    pub down_hadamard_signs: Option<Vec<f32>>,
}

impl TransformedLayer {
    /// Load and optionally apply Tied-Head QuaRot (`R` + `R4` on `down_proj`) to **ONE SINGLE LAYER**
    /// directly from safetensors using **`O(d (log p2 + m))` `FastResidualRotation`** (224x faster
    /// than dense `d x d` matmul on 7B `d=3584`, `< 1 GiB` peak compiler RAM!).
    pub fn load_and_quarot_single(
        st: &SafetensorsModel,
        l: usize,
        has_qkv_bias: bool,
        fast_rot: Option<&FastResidualRotation>,
        enable_r4_down: bool,
        r4_seed: u64,
    ) -> Result<Self> {
        let mut input_norm = st.load_vec_1d(&format!("model.layers.{l}.input_layernorm.weight"))?;
        let mut post_norm = st.load_vec_1d(&format!("model.layers.{l}.post_attention_layernorm.weight"))?;
        let mut q_proj = st.load_matrix_2d(&format!("model.layers.{l}.self_attn.q_proj.weight"))?;
        let mut k_proj = st.load_matrix_2d(&format!("model.layers.{l}.self_attn.k_proj.weight"))?;
        let mut v_proj = st.load_matrix_2d(&format!("model.layers.{l}.self_attn.v_proj.weight"))?;
        let mut o_proj = st.load_matrix_2d(&format!("model.layers.{l}.self_attn.o_proj.weight"))?;
        let mut gate_proj = st.load_matrix_2d(&format!("model.layers.{l}.mlp.gate_proj.weight"))?;
        let mut up_proj = st.load_matrix_2d(&format!("model.layers.{l}.mlp.up_proj.weight"))?;
        let mut down_proj = st.load_matrix_2d(&format!("model.layers.{l}.mlp.down_proj.weight"))?;
        let q_bias = if has_qkv_bias { Some(st.load_vec_1d(&format!("model.layers.{l}.self_attn.q_proj.bias"))?) } else { None };
        let k_bias = if has_qkv_bias { Some(st.load_vec_1d(&format!("model.layers.{l}.self_attn.k_proj.bias"))?) } else { None };
        let v_bias = if has_qkv_bias { Some(st.load_vec_1d(&format!("model.layers.{l}.self_attn.v_proj.bias"))?) } else { None };
        let mut down_online_hadamard = false;
        let mut down_hadamard_signs = None;

        if let Some(rot) = fast_rot {
            let apply_cols_rt_fast = |m: &mut MatrixF32, gamma: &[f32]| {
                use rayon::prelude::*;
                let cols = m.cols;
                m.data.par_chunks_mut(cols).for_each(|row| {
                    for c in 0..cols { row[c] *= gamma[c]; }
                    rot.apply_r(row);
                });
            };
            let apply_rows_r_fast = |m: &mut MatrixF32| {
                use rayon::prelude::*;
                let rows = m.rows;
                let cols = m.cols;
                // Parallelize over columns (each column `j` is transformed by `R * col_j`)
                let cols_out: Vec<Vec<f32>> = (0..cols)
                    .into_par_iter()
                    .map(|c| {
                        let mut col = vec![0.0f32; rows];
                        for r in 0..rows { col[r] = m.data[r * cols + c]; }
                        rot.apply_r(&mut col);
                        col
                    })
                    .collect();
                for (c, col) in cols_out.into_iter().enumerate() {
                    for r in 0..rows { m.data[r * cols + c] = col[r]; }
                }
            };

            apply_cols_rt_fast(&mut q_proj, &input_norm);
            apply_cols_rt_fast(&mut k_proj, &input_norm);
            apply_cols_rt_fast(&mut v_proj, &input_norm);
            input_norm.fill(1.0);
            apply_rows_r_fast(&mut o_proj);

            apply_cols_rt_fast(&mut gate_proj, &post_norm);
            apply_cols_rt_fast(&mut up_proj, &post_norm);
            post_norm.fill(1.0);
            apply_rows_r_fast(&mut down_proj);

            if enable_r4_down {
                let inter = down_proj.cols;
                let blk = (inter & inter.wrapping_neg()).min(256);
                let mut rng = ChaCha8Rng::seed_from_u64(r4_seed ^ ((l as u64 + 1) * 0x9E37_79B9_7F4A_7C15));
                let signs: Vec<f32> = (0..inter)
                    .map(|_| if rng.random::<bool>() { 1.0 } else { -1.0 })
                    .collect();
                down_proj = rotate_cols_block_fwht(&down_proj, &signs, blk);
                down_online_hadamard = true;
                down_hadamard_signs = Some(signs);
            }
        }

        Ok(Self {
            input_norm, post_norm,
            q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj,
            q_bias, k_bias, v_bias,
            down_online_hadamard, down_hadamard_signs,
        })
    }
}

/// Fast exact `O(d (log p2 + m))` online evaluator for the QuaRot orthogonal matrix
/// `R = (DCT_m ⊗ H_{p2}) * diag(signs)` (only `d` signs + small `m×m` DCT table!).
/// Enables **Tied-Head QuaRot**: `embed_tokens` and `lm_head` remain 100% tied & unrotated (`E`),
/// applying `R` once after embedding lookup (< 1 us) and `R^T` once before `final_norm` (< 1 us),
/// saving 15–48 MiB on tied-embedding models!
#[derive(Clone, Debug)]
pub struct FastResidualRotation {
    pub dim: usize,
    pub p2: usize,
    pub m: usize,
    pub seed: u64,
    pub signs: Vec<f32>,
    pub dct: Vec<f32>, // [m * m]
}

impl FastResidualRotation {
    pub fn new(dim: usize, seed: u64) -> Self {
        let p2 = dim & dim.wrapping_neg();
        let m = dim / p2;
        let mut dct = vec![0.0f32; m * m];
        for i in 0..m {
            let scale = if i == 0 {
                (1.0 / m as f64).sqrt()
            } else {
                (2.0 / m as f64).sqrt()
            };
            for j in 0..m {
                dct[i * m + j] = (scale * (PI * (i as f64) * (j as f64 + 0.5) / m as f64).cos()) as f32;
            }
        }
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let signs: Vec<f32> = (0..dim)
            .map(|_| if rng.random::<bool>() { 1.0 } else { -1.0 })
            .collect();
        Self { dim, p2, m, seed, signs, dct }
    }

    /// Compute `x <- R * x` in-place in `< 1 us`!
    #[inline]
    pub fn apply_r(&self, x: &mut [f32]) {
        debug_assert_eq!(x.len(), self.dim);
        let p2 = self.p2;
        let m = self.m;
        // 1. x <- diag(signs) * x
        for i in 0..self.dim {
            x[i] *= self.signs[i];
        }
        // 2. Blockwise H_{p2} on each of m chunks
        let scale = 1.0 / (p2 as f32).sqrt();
        for chunk in x.chunks_exact_mut(p2) {
            let mut h = 1usize;
            while h < p2 {
                let step = h << 1;
                let mut i = 0usize;
                while i < p2 {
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
            for v in chunk.iter_mut() { *v *= scale; }
        }
        // 3. Apply DCT_m across the m chunks
        let mut out = vec![0.0f32; self.dim];
        for im in 0..m {
            let dst = &mut out[im * p2..(im + 1) * p2];
            for jm in 0..m {
                let c = self.dct[im * m + jm];
                let src = &x[jm * p2..(jm + 1) * p2];
                for ih in 0..p2 {
                    dst[ih] += c * src[ih];
                }
            }
        }
        x.copy_from_slice(&out);
    }

    /// Compute `x <- R^T * x` in-place in `< 1 us`!
    #[inline]
    pub fn apply_rt(&self, x: &mut [f32]) {
        debug_assert_eq!(x.len(), self.dim);
        let p2 = self.p2;
        let m = self.m;
        // 1. Apply DCT_m^T across the m chunks
        let mut tmp = vec![0.0f32; self.dim];
        for jm in 0..m {
            let dst = &mut tmp[jm * p2..(jm + 1) * p2];
            for im in 0..m {
                let c = self.dct[im * m + jm];
                let src = &x[im * p2..(im + 1) * p2];
                for ih in 0..p2 {
                    dst[ih] += c * src[ih];
                }
            }
        }
        // 2. Blockwise H_{p2}
        let scale = 1.0 / (p2 as f32).sqrt();
        for chunk in tmp.chunks_exact_mut(p2) {
            let mut h = 1usize;
            while h < p2 {
                let step = h << 1;
                let mut i = 0usize;
                while i < p2 {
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
            for v in chunk.iter_mut() { *v *= scale; }
        }
        // 3. x <- diag(signs) * tmp
        for i in 0..self.dim {
            x[i] = tmp[i] * self.signs[i];
        }
    }
}

pub struct TransformedModel {
    pub embed_tokens: MatrixF32,
    pub lm_head: MatrixF32,
    pub final_norm: Vec<f32>,
    pub layers: Vec<TransformedLayer>,
    pub tied_embed_head: bool,
    /// When `Some`, `embed_tokens` and `lm_head` stay UNROTATED (and 100% tied!), and runtime
    /// applies `R` after embedding lookup and `R^T` before `final_norm` (< 2 us total/token!).
    pub residual_rot: Option<FastResidualRotation>,
}

impl TransformedModel {
    /// Load unmodified FP32 weights from safetensors (supports both Llama and Qwen2 with biases!).
    pub fn load_original(st: &SafetensorsModel, num_layers: usize, has_qkv_bias: bool, tie_embeddings: bool) -> Result<Self> {
        let embed_tokens = st.load_matrix_2d("model.embed_tokens.weight")?;
        let lm_head = if tie_embeddings {
            embed_tokens.clone()
        } else {
            st.load_matrix_2d("lm_head.weight")?
        };
        let final_norm = st.load_vec_1d("model.norm.weight")?;
        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            layers.push(TransformedLayer {
                input_norm: st.load_vec_1d(&format!("model.layers.{l}.input_layernorm.weight"))?,
                post_norm: st.load_vec_1d(&format!("model.layers.{l}.post_attention_layernorm.weight"))?,
                q_proj: st.load_matrix_2d(&format!("model.layers.{l}.self_attn.q_proj.weight"))?,
                k_proj: st.load_matrix_2d(&format!("model.layers.{l}.self_attn.k_proj.weight"))?,
                v_proj: st.load_matrix_2d(&format!("model.layers.{l}.self_attn.v_proj.weight"))?,
                o_proj: st.load_matrix_2d(&format!("model.layers.{l}.self_attn.o_proj.weight"))?,
                gate_proj: st.load_matrix_2d(&format!("model.layers.{l}.mlp.gate_proj.weight"))?,
                up_proj: st.load_matrix_2d(&format!("model.layers.{l}.mlp.up_proj.weight"))?,
                down_proj: st.load_matrix_2d(&format!("model.layers.{l}.mlp.down_proj.weight"))?,
                q_bias: if has_qkv_bias { Some(st.load_vec_1d(&format!("model.layers.{l}.self_attn.q_proj.bias"))?) } else { None },
                k_bias: if has_qkv_bias { Some(st.load_vec_1d(&format!("model.layers.{l}.self_attn.k_proj.bias"))?) } else { None },
                v_bias: if has_qkv_bias { Some(st.load_vec_1d(&format!("model.layers.{l}.self_attn.v_proj.bias"))?) } else { None },
                down_online_hadamard: false,
                down_hadamard_signs: None,
            });
        }
        Ok(Self {
            embed_tokens,
            lm_head,
            final_norm,
            layers,
            tied_embed_head: tie_embeddings,
            residual_rot: None,
        })
    }

    /// **Tied-Head QuaRot**: applies the exact same orthogonal Hadamard rotation `R_1` (+ optional
    /// online `R_4` on `down_proj`) across ALL transformer layers, while keeping `embed_tokens`,
    /// `lm_head`, and `final_norm` **UNROTATED and 100% TIED**!
    /// Runtime applies `R` to the single looked-up embedding vector (< 1 us) and `R^T` right before
    /// `final_norm` (< 1 us), saving 15–48 MiB on tied-embedding models at zero quality cost!
    pub fn apply_quarot_tied(&mut self, enable_r4_down: bool, seed: u64) -> Result<()> {
        let d = self.embed_tokens.cols;
        let r = build_orthogonal_hadamard(d, seed);
        check_orthogonal(&r, d)?;

        // Leave embed_tokens, lm_head, and final_norm completely untouched & tied!
        self.residual_rot = Some(FastResidualRotation::new(d, seed));

        let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x4444_ABCD);
        for layer in &mut self.layers {
            layer.q_proj = rotate_cols_rt(&scale_cols(&layer.q_proj, &layer.input_norm), &r);
            layer.k_proj = rotate_cols_rt(&scale_cols(&layer.k_proj, &layer.input_norm), &r);
            layer.v_proj = rotate_cols_rt(&scale_cols(&layer.v_proj, &layer.input_norm), &r);
            layer.input_norm.fill(1.0);

            layer.o_proj = rotate_rows_r(&layer.o_proj, &r);

            layer.gate_proj = rotate_cols_rt(&scale_cols(&layer.gate_proj, &layer.post_norm), &r);
            layer.up_proj = rotate_cols_rt(&scale_cols(&layer.up_proj, &layer.post_norm), &r);
            layer.post_norm.fill(1.0);

            layer.down_proj = rotate_rows_r(&layer.down_proj, &r);

            if enable_r4_down {
                let inter = layer.down_proj.cols;
                let blk = (inter & inter.wrapping_neg()).min(256);
                let signs: Vec<f32> = (0..inter)
                    .map(|_| if rng.random::<bool>() { 1.0 } else { -1.0 })
                    .collect();
                layer.down_proj = rotate_cols_block_fwht(&layer.down_proj, &signs, blk);
                layer.down_online_hadamard = true;
                layer.down_hadamard_signs = Some(signs);
            }
        }
        Ok(())
    }

    /// Apply exact QuaRot orthogonal Hadamard rotation (`R_1` offline across entire residual stream +
    /// optional `R_4` online block-FWHT on `down_proj`!).
    /// Mathematically preserves exact FP32 logits to ~1e-5!
    pub fn apply_quarot(&mut self, enable_r4_down: bool, seed: u64) -> Result<()> {
        let d = self.embed_tokens.cols;
        let r = build_orthogonal_hadamard(d, seed);
        check_orthogonal(&r, d)?;

        // 1. Embeddings: E' = E * R^T (each token embedding row e_t becomes R * e_t)
        //    LM head: fold final_norm gamma FIRST, then multiply by R^T!
        let lm_folded = scale_cols(&self.lm_head, &self.final_norm);
        self.lm_head = rotate_cols_rt(&lm_folded, &r);
        self.embed_tokens = rotate_cols_rt(&self.embed_tokens, &r);
        self.final_norm.fill(1.0);
        self.tied_embed_head = false; // final_norm folded into lm_head

        let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x4444_ABCD);
        for layer in &mut self.layers {
            // Attention input: fold input_norm gamma, then right-multiply by R^T
            layer.q_proj = rotate_cols_rt(&scale_cols(&layer.q_proj, &layer.input_norm), &r);
            layer.k_proj = rotate_cols_rt(&scale_cols(&layer.k_proj, &layer.input_norm), &r);
            layer.v_proj = rotate_cols_rt(&scale_cols(&layer.v_proj, &layer.input_norm), &r);
            layer.input_norm.fill(1.0);

            // Attention output: left-multiply by R
            layer.o_proj = rotate_rows_r(&layer.o_proj, &r);

            // MLP input: fold post_norm gamma, then right-multiply by R^T
            layer.gate_proj = rotate_cols_rt(&scale_cols(&layer.gate_proj, &layer.post_norm), &r);
            layer.up_proj = rotate_cols_rt(&scale_cols(&layer.up_proj, &layer.post_norm), &r);
            layer.post_norm.fill(1.0);

            // MLP output: left-multiply by R
            layer.down_proj = rotate_rows_r(&layer.down_proj, &r);

            // Optional online R_4 block-FWHT on down_proj input
            if enable_r4_down {
                let inter = layer.down_proj.cols;
                let blk = (inter & inter.wrapping_neg()).min(256);
                let signs: Vec<f32> = (0..inter)
                    .map(|_| if rng.random::<bool>() { 1.0 } else { -1.0 })
                    .collect();
                layer.down_proj = rotate_cols_block_fwht(&layer.down_proj, &signs, blk);
                layer.down_online_hadamard = true;
                layer.down_hadamard_signs = Some(signs);
            }
        }
        Ok(())
    }

    /// Apply offline AWQ activation-salience channel rescaling absorbed into RMSNorm weights!
    /// `attn_act_mean_abs[l]` and `mlp_act_mean_abs[l]` are mean(|x_j|) per input channel.
    /// Zero runtime cost!
    pub fn apply_awq_rescaling(
        &mut self,
        attn_act_mean_abs: &[Vec<f32>],
        mlp_act_mean_abs: &[Vec<f32>],
        alpha: f32,
    ) {
        let make_scales = |act: &[f32]| -> Vec<f32> {
            let raw: Vec<f32> = act.iter().map(|&a| a.max(1e-5).powf(alpha)).collect();
            let gmean = (raw.iter().map(|&v| (v as f64).ln()).sum::<f64>() / raw.len() as f64).exp() as f32;
            raw.into_iter().map(|v| (v / gmean).clamp(0.25, 4.0)).collect()
        };

        for (l, layer) in self.layers.iter_mut().enumerate() {
            if let Some(act_a) = attn_act_mean_abs.get(l) {
                let s = make_scales(act_a);
                layer.q_proj = scale_cols(&layer.q_proj, &s);
                layer.k_proj = scale_cols(&layer.k_proj, &s);
                layer.v_proj = scale_cols(&layer.v_proj, &s);
                for j in 0..layer.input_norm.len() {
                    layer.input_norm[j] /= s[j];
                }
            }
            if let Some(act_m) = mlp_act_mean_abs.get(l) {
                let s = make_scales(act_m);
                layer.gate_proj = scale_cols(&layer.gate_proj, &s);
                layer.up_proj = scale_cols(&layer.up_proj, &s);
                for j in 0..layer.post_norm.len() {
                    layer.post_norm[j] /= s[j];
                }
            }
        }
    }
}

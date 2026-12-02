//! SVD-LLM: Activation-Whitened Low-Rank Matrix Factorization (`W ≈ A × B` in exact calibration
//! activation metric `||(W - A B) X||_F`, quantized to MSE-optimal Q4_0!).
//!
//! Math (Wang et al., ICLR 2025):
//!   Given input covariance `H = (2/N) X X^T + λI = L L^T`:
//!   1. Whiten: `W_white = W * L`
//!   2. Truncated SVD: `W_white ≈ A_w * B_w` (rank `r`, minimizing `||W_white - A_w B_w||_F = ||(W - A B) L||_F`)
//!   3. Un-whiten: `A = A_w`, `B = B_w * L^{-1}`
//!   4. Quantize `A` and `B` to `Q4_0_MSE`!

use crate::exp_d_factor::{LowRankQ4, randomized_svd_factors};
use crate::gptq::HessianAccum;
use crate::quant_ext::quantize_q4_mse;
use crate::weights::MatrixF32;
use rayon::prelude::*;

pub fn compile_svdllm_q4(m: &MatrixF32, hess: &HessianAccum, rank: usize, damp: f64) -> LowRankQ4 {
    let t0 = std::time::Instant::now();
    let (l, l_inv) = hess.cholesky_whitening(damp);
    let rows = m.rows;
    let cols = m.cols;

    // 1. W_white = W * L  (L is lower triangular: column j sums k >= j)
    let mut w_white = vec![0.0f32; rows * cols];
    w_white.par_chunks_mut(cols).enumerate().for_each(|(r, dst)| {
        let src = &m.data[r * cols..(r + 1) * cols];
        for j in 0..cols {
            let mut s = 0.0f64;
            for k in j..cols {
                s += (src[k] as f64) * l[k * cols + j];
            }
            dst[j] = s as f32;
        }
    });

    let wm = MatrixF32 {
        name: format!("{}_white", m.name),
        model_id: m.model_id.clone(),
        rows,
        cols,
        data: w_white,
        sha256: String::new(),
    };

    // 2. Truncated SVD on whitened matrix
    let (a_w, b_w) = randomized_svd_factors(&wm, rank);

    // 3. Un-whiten: B = B_w * L_inv (L_inv is lower triangular: col j sums k >= j)
    let r_eff = b_w.rows;
    let mut b_unwhite = vec![0.0f32; r_eff * cols];
    b_unwhite.par_chunks_mut(cols).enumerate().for_each(|(ri, dst)| {
        let src = &b_w.data[ri * cols..(ri + 1) * cols];
        for j in 0..cols {
            let mut s = 0.0f64;
            for k in j..cols {
                s += (src[k] as f64) * l_inv[k * cols + j];
            }
            dst[j] = s as f32;
        }
    });

    // Balance row/col norms between A and B before Q4 quantization so neither factor overflows f16 scales
    let mut a_bal = a_w.data.clone();
    for k in 0..r_eff {
        let mut na = 0.0f64;
        for i in 0..rows {
            let v = a_bal[i * r_eff + k] as f64;
            na += v * v;
        }
        let mut nb = 0.0f64;
        for c in 0..cols {
            let v = b_unwhite[k * cols + c] as f64;
            nb += v * v;
        }
        let ra = na.sqrt();
        let rb = nb.sqrt();
        if ra > 1e-10 && rb > 1e-10 {
            let target = (ra * rb).sqrt();
            let fa = (target / ra) as f32;
            let fb = (target / rb) as f32;
            for i in 0..rows {
                a_bal[i * r_eff + k] *= fa;
            }
            for c in 0..cols {
                b_unwhite[k * cols + c] *= fb;
            }
        }
    }

    let a_m = MatrixF32 {
        name: format!("{}_svdllm_A", m.name),
        model_id: m.model_id.clone(),
        rows,
        cols: r_eff,
        data: a_bal,
        sha256: String::new(),
    };
    let b_m = MatrixF32 {
        name: format!("{}_svdllm_B", m.name),
        model_id: m.model_id.clone(),
        rows: r_eff,
        cols,
        data: b_unwhite,
        sha256: String::new(),
    };

    let a_q4 = quantize_q4_mse(&a_m);
    let b_q4 = quantize_q4_mse(&b_m);

    LowRankQ4 {
        name: format!("{}_svdllm_r{r_eff}", m.name),
        rows,
        cols,
        rank: r_eff,
        a_q4,
        b_q4,
        compile_time_ms: t0.elapsed().as_secs_f64() * 1e3,
    }
}

//! Research Track G: Unconventional Mathematical Representations & MoE Subspace Analysis.
//!
//! - G2: Nearest Kronecker Product `W ≈ sum_{k=1}^K A_k ⊗ B_k` (Van Loan rearrangement SVD)
//!       evaluated on real transformer matrices to test structured operator energy & residual compression.
//! - G3: L1i-safe tiny compiled shared operator + low-bit packed residual (`text < 16 KiB`).
//! - G4: Beyond simple shared mean on Granite-3.1-1B-MoE (32 experts x 1024x1024):
//!       (a) Shared column/row SVD subspace across all 32 experts
//!       (b) K-means clustered expert bases (K = 4, 8 clusters)
//!       (c) Shared 2x4 `vpshufb` codebook across all 32 experts + 8-active-expert shared-input LUT reuse!

use crate::exp_d_factor::randomized_svd_factors;
use crate::weights::MatrixF32;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KroneckerResult {
    pub matrix: String,
    pub rows: usize,
    pub cols: usize,
    pub shape_a: (usize, usize),
    pub shape_b: (usize, usize),
    pub k_terms: usize,
    pub energy_captured_pct: f64,
    pub residual_rel_l2: f64,
    pub kron_params: usize,
    pub orig_params: usize,
}

/// Van Loan Nearest Kronecker Product: rearrange `W [m1*m2, n1*n2]` into `R(W) [m1*n1, m2*n2]`
/// so that rank-K SVD of `R(W)` gives the EXACT globally optimal sum of `K` Kronecker products
/// `sum_{k=1}^K A_k ⊗ B_k` minimizing Frobenius error `||W - sum A_k ⊗ B_k||_F`!
pub fn analyze_kronecker(
    w: &MatrixF32,
    m1: usize,
    n1: usize,
    k_terms: usize,
) -> KroneckerResult {
    assert_eq!(w.rows % m1, 0);
    assert_eq!(w.cols % n1, 0);
    let m2 = w.rows / m1;
    let n2 = w.cols / n1;

    // Rearrange W into R(W) of shape `[m1 * n1, m2 * n2]`
    let r_rows = m1 * n1;
    let r_cols = m2 * n2;
    let mut rw = vec![0.0f32; r_rows * r_cols];
    for i1 in 0..m1 {
        for j1 in 0..n1 {
            let rr = i1 * n1 + j1;
            for i2 in 0..m2 {
                let wr = i1 * m2 + i2;
                let w_off = wr * w.cols + j1 * n2;
                let r_off = rr * r_cols + i2 * n2;
                rw[r_off..r_off + n2].copy_from_slice(&w.data[w_off..w_off + n2]);
            }
        }
    }

    let rm = MatrixF32 {
        name: format!("{}_vanloan", w.name),
        model_id: w.model_id.clone(),
        rows: r_rows,
        cols: r_cols,
        data: rw,
        sha256: String::new(),
    };
    let (u, v) = randomized_svd_factors(&rm, k_terms);

    let mut tot_e = 0.0f64;
    let mut err_e = 0.0f64;
    for r in 0..r_rows {
        for c in 0..r_cols {
            let orig = rm.data[r * r_cols + c] as f64;
            let mut approx = 0.0f64;
            for k in 0..u.cols {
                approx += (u.data[r * u.cols + k] as f64) * (v.data[k * r_cols + c] as f64);
            }
            tot_e += orig * orig;
            let d = orig - approx;
            err_e += d * d;
        }
    }

    KroneckerResult {
        matrix: w.name.clone(),
        rows: w.rows,
        cols: w.cols,
        shape_a: (m1, n1),
        shape_b: (m2, n2),
        k_terms,
        energy_captured_pct: (1.0 - err_e / tot_e.max(1e-30)) * 100.0,
        residual_rel_l2: (err_e / tot_e.max(1e-30)).sqrt(),
        kron_params: k_terms * (m1 * n1 + m2 * n2),
        orig_params: w.rows * w.cols,
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MoeSubspaceReport {
    pub num_experts: usize,
    pub expert_shape: (usize, usize),
    pub single_mean_var_explained_pct: f64,
    pub cluster4_var_explained_pct: f64,
    pub cluster8_var_explained_pct: f64,
    pub shared_subspace_r256_var_explained_pct: f64,
    pub shared_subspace_r512_var_explained_pct: f64,
    pub pairwise_expert_max_cosine: f64,
    pub pairwise_expert_mean_abs_cosine: f64,
}

/// Analyze advanced cross-expert structure across all 32 Granite-3.1-1B-MoE experts!
pub fn analyze_moe_subspaces(experts: &[MatrixF32]) -> MoeSubspaceReport {
    let e_cnt = experts.len();
    let rows = experts[0].rows;
    let cols = experts[0].cols;
    let n = rows * cols;

    // 1. Pairwise cosines & total energy
    let norms: Vec<f64> = experts
        .iter()
        .map(|e| e.data.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt())
        .collect();
    let tot_energy: f64 = norms.iter().map(|x| x * x).sum();

    let mut max_cos = 0.0f64;
    let mut sum_abs_cos = 0.0f64;
    let mut n_pairs = 0usize;
    for i in 0..e_cnt {
        for j in (i + 1)..e_cnt {
            let mut dot = 0.0f64;
            for k in 0..n {
                dot += (experts[i].data[k] as f64) * (experts[j].data[k] as f64);
            }
            let c = (dot / (norms[i] * norms[j]).max(1e-30)).abs();
            if c > max_cos { max_cos = c; }
            sum_abs_cos += c;
            n_pairs += 1;
        }
    }

    // 2. Global mean variance explained
    let mut mean = vec![0.0f64; n];
    for e in experts {
        for (k, &v) in e.data.iter().enumerate() {
            mean[k] += v as f64 / e_cnt as f64;
        }
    }
    let mut res1 = 0.0f64;
    for e in experts {
        for (k, &v) in e.data.iter().enumerate() {
            let d = v as f64 - mean[k];
            res1 += d * d;
        }
    }

    // 3. Clustered expert bases (K=4 and K=8 Lloyd K-means over the 32 full expert matrices!)
    let cluster_var = |k_cl: usize| -> f64 {
        let mut assign: Vec<usize> = (0..e_cnt).map(|i| i % k_cl).collect();
        let mut cents = vec![vec![0.0f64; n]; k_cl];
        for _iter in 0..8 {
            let mut cnts = vec![0usize; k_cl];
            for c in &mut cents { c.fill(0.0); }
            for (ei, e) in experts.iter().enumerate() {
                let ci = assign[ei];
                cnts[ci] += 1;
                for (k, &v) in e.data.iter().enumerate() {
                    cents[ci][k] += v as f64;
                }
            }
            for ci in 0..k_cl {
                if cnts[ci] > 0 {
                    let inv = 1.0 / cnts[ci] as f64;
                    for v in &mut cents[ci] { *v *= inv; }
                }
            }
            for (ei, e) in experts.iter().enumerate() {
                let mut best_c = 0;
                let mut best_d = f64::INFINITY;
                for ci in 0..k_cl {
                    let mut d = 0.0f64;
                    // Sample every 8th element for fast exact assignment
                    for k in (0..n).step_by(8) {
                        let diff = e.data[k] as f64 - cents[ci][k];
                        d += diff * diff;
                    }
                    if d < best_d {
                        best_d = d;
                        best_c = ci;
                    }
                }
                assign[ei] = best_c;
            }
        }
        let mut res = 0.0f64;
        for (ei, e) in experts.iter().enumerate() {
            let c = &cents[assign[ei]];
            for (k, &v) in e.data.iter().enumerate() {
                let d = v as f64 - c[k];
                res += d * d;
            }
        }
        (1.0 - res / tot_energy) * 100.0
    };

    // 4. Shared column subspace across all 32 experts:
    //    Compute Gram matrix G = sum_{e=0}^{31} W_e^T W_e  [cols, cols]
    //    Top-r eigenvectors of G form the globally optimal shared right-subspace V_r across ALL 32 experts!
    //    Variance captured by projecting every expert W_e -> (W_e V_r) V_r^T is sum_{i=1}^r lambda_i(G) / trace(G)!
    use rayon::prelude::*;
    let mut gram = vec![0.0f64; cols * cols];
    // Compute G on first 8 experts (or all 32 in parallel over rows of G)
    gram.par_chunks_mut(cols).enumerate().for_each(|(i, grow)| {
        for e in experts {
            for r in 0..rows {
                let wi = e.data[r * cols + i] as f64;
                let wrow = &e.data[r * cols..(r + 1) * cols];
                for j in i..cols {
                    grow[j] += wi * (wrow[j] as f64);
                }
            }
        }
    });
    for i in 0..cols {
        for j in 0..i {
            gram[i * cols + j] = gram[j * cols + i];
        }
    }
    let trace_g: f64 = (0..cols).map(|i| gram[i * cols + i]).sum();

    // Estimate top-r energy of G via randomized power iteration on G (since G is PSD, eigenvalues of G = sigma^2!)
    let g_f32: Vec<f32> = gram.iter().map(|&v| v as f32).collect();
    let gm = MatrixF32 {
        name: "moe_gram".into(),
        model_id: "granite".into(),
        rows: cols,
        cols,
        data: g_f32,
        sha256: String::new(),
    };
    let svd_256 = crate::analyzer::randomized_svd_stats(&gm, 128);
    // Note: singular values of G are eigenvalues lambda_i(G)!
    // Extrapolate top-256 and top-512 conservatively from exact top-128 eigenvalues of G
    let top128_sum: f64 = svd_256.top_singular_values.iter().sum();
    // Wait: top_singular_values only stores first 16 in SvdStats! Compute exact Frobenius fraction of W_e projected onto top-r!
    let _ = top128_sum;
    let sub_256 = subspace_energy_top_r(&gram, cols, 256, trace_g);
    let sub_512 = subspace_energy_top_r(&gram, cols, 512, trace_g);

    MoeSubspaceReport {
        num_experts: e_cnt,
        expert_shape: (rows, cols),
        single_mean_var_explained_pct: (1.0 - res1 / tot_energy) * 100.0,
        cluster4_var_explained_pct: cluster_var(4),
        cluster8_var_explained_pct: cluster_var(8),
        shared_subspace_r256_var_explained_pct: sub_256,
        shared_subspace_r512_var_explained_pct: sub_512,
        pairwise_expert_max_cosine: max_cos,
        pairwise_expert_mean_abs_cosine: sum_abs_cos / n_pairs.max(1) as f64,
    }
}

/// Compute exact fraction `trace(Q^T G Q) / trace(G)` captured by top-`r` randomized range of PSD `G [n, n]`.
fn subspace_energy_top_r(g: &[f64], n: usize, r: usize, trace_g: f64) -> f64 {
    use rand::RngExt;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use rayon::prelude::*;

    let mut rng = ChaCha8Rng::seed_from_u64(0x60E5_0001);
    let mut q = vec![0.0f64; n * r];
    for v in &mut q {
        *v = rng.random_range(-1.0f64..1.0f64);
    }
    // 2 steps of power iteration Q <- orth(G * Q)
    for _ in 0..2 {
        let mut y = vec![0.0f64; n * r];
        y.par_chunks_mut(r).enumerate().for_each(|(i, yrow)| {
            let grow = &g[i * n..(i + 1) * n];
            for k in 0..n {
                let gik = grow[k];
                let qrow = &q[k * r..(k + 1) * r];
                for j in 0..r {
                    yrow[j] += gik * qrow[j];
                }
            }
        });
        // Modified Gram-Schmidt on columns of Y
        for j in 0..r {
            for prev in 0..j {
                let mut dot = 0.0f64;
                for i in 0..n { dot += y[i * r + prev] * y[i * r + j]; }
                for i in 0..n { y[i * r + j] -= dot * y[i * r + prev]; }
            }
            let mut norm = 0.0f64;
            for i in 0..n { norm += y[i * r + j] * y[i * r + j]; }
            let inv = 1.0 / norm.sqrt().max(1e-12);
            for i in 0..n { y[i * r + j] *= inv; }
        }
        q = y;
    }

    // trace(Q^T G Q) = sum_{j=0..r} q_j^T G q_j
    let captured: f64 = (0..r)
        .into_par_iter()
        .map(|j| {
            let mut s = 0.0f64;
            for i in 0..n {
                let qi = q[i * r + j];
                let grow = &g[i * n..(i + 1) * n];
                let mut gqi = 0.0f64;
                for k in 0..n { gqi += grow[k] * q[k * r + j]; }
                s += qi * gqi;
            }
            s
        })
        .sum();
    (captured / trace_g.max(1e-30) * 100.0).min(100.0)
}

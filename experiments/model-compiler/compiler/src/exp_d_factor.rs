//! §8 Experiment D: Structural Matrix Factorization.
//!
//! Investigates compositional matrix representations:
//! - D1: Low-rank randomized SVD `W ≈ A [rows, r] × B [r, cols]` with **Q4_0-quantized factors**
//!       (actual serialized bytes compared directly against full-rank Q4_0!).
//! - D2: Sparse + Low-rank `W ≈ S_sparse + A_q4 × B_q4` (CSR f16/u16 top-k% outlier residuals).
//! - D3: MoE Shared Base + Expert Delta `W_e ≈ W_base + Δ_e` on real Granite-3.1-1B-MoE 32 experts.

use crate::weights::{MatrixF32, MatrixQ4};
use half::f16;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Quantized low-rank factorization `W ≈ A × B` where `A: [rows, rank]` and `B: [rank, cols]`
/// are BOTH stored in canonical Q4_0 (and padded to multiple of 32 for AVX2 Q4_0 × Q8_0!).
#[derive(Clone, Debug)]
pub struct LowRankQ4 {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub rank: usize,
    pub a_q4: MatrixQ4,
    pub b_q4: MatrixQ4,
    pub compile_time_ms: f64,
}

impl LowRankQ4 {
    pub fn compile(m: &MatrixF32, rank: usize) -> Self {
        let t0 = std::time::Instant::now();
        let (a_f32, b_f32) = randomized_svd_factors(m, rank);
        let a_q4 = MatrixQ4::quantize_f32(&a_f32);
        let b_q4 = MatrixQ4::quantize_f32(&b_f32);
        Self {
            name: format!("{}_lr_r{rank}", m.name),
            rows: m.rows,
            cols: m.cols,
            rank,
            a_q4,
            b_q4,
            compile_time_ms: t0.elapsed().as_secs_f64() * 1e3,
        }
    }

    pub fn total_bytes(&self) -> usize {
        self.a_q4.packed_bytes() + self.b_q4.packed_bytes()
    }
}

/// Sparse + Low-Rank `W ≈ S_csr + A_q4 × B_q4`.
/// Stores the top `nnz_frac` largest-magnitude entries of `R = W - dequant(A) * dequant(B)` in CSR.
#[derive(Clone, Debug)]
pub struct SparsePlusLowRank {
    pub name: String,
    pub lr: LowRankQ4,
    pub row_ptr: Vec<u32>,
    pub col_idx: Vec<u16>,
    pub vals: Vec<f16>,
    pub compile_time_ms: f64,
}

impl SparsePlusLowRank {
    pub fn compile(m: &MatrixF32, rank: usize, sparse_frac: f64) -> Self {
        let t0 = std::time::Instant::now();
        let lr = LowRankQ4::compile(m, rank);
        let a = lr.a_q4.dequantize();
        let b = lr.b_q4.dequantize();

        // Compute residual R = W - A * B
        let rows = m.rows;
        let cols = m.cols;
        let r = lr.rank;
        let mut resid = vec![0.0f32; rows * cols];
        for i in 0..rows {
            let arow = &a[i * r..(i + 1) * r];
            let wrow = &m.data[i * cols..(i + 1) * cols];
            let rrow = &mut resid[i * cols..(i + 1) * cols];
            for j in 0..cols {
                rrow[j] = wrow[j];
            }
            for k in 0..r {
                let av = arow[k];
                let brow = &b[k * cols..(k + 1) * cols];
                for j in 0..cols {
                    rrow[j] -= av * brow[j];
                }
            }
        }

        // Find magnitude threshold for top `sparse_frac` entries via sampling
        let mut mags: Vec<f32> = resid.iter().step_by(7).map(|v| v.abs()).collect();
        mags.sort_by(|a, b| b.total_cmp(a));
        let keep_idx = ((mags.len() as f64 * sparse_frac) as usize).min(mags.len().saturating_sub(1));
        let thresh = mags.get(keep_idx).copied().unwrap_or(f32::INFINITY);

        let mut row_ptr = Vec::with_capacity(rows + 1);
        let mut col_idx = Vec::new();
        let mut vals = Vec::new();
        row_ptr.push(0u32);
        for i in 0..rows {
            let rrow = &resid[i * cols..(i + 1) * cols];
            for j in 0..cols {
                if rrow[j].abs() >= thresh && thresh > 0.0 {
                    col_idx.push(j as u16);
                    vals.push(f16::from_f32(rrow[j]));
                }
            }
            row_ptr.push(col_idx.len() as u32);
        }

        Self {
            name: format!("{}_slr_r{rank}_s{:.0}p", m.name, sparse_frac * 100.0),
            lr,
            row_ptr,
            col_idx,
            vals,
            compile_time_ms: t0.elapsed().as_secs_f64() * 1e3,
        }
    }

    pub fn total_bytes(&self) -> usize {
        self.lr.total_bytes()
            + self.row_ptr.len() * 4
            + self.col_idx.len() * 2
            + self.vals.len() * 2
    }
}

/// MoE Shared Base + Expert Delta (`W_e = W_base + Δ_e`) across `E` experts.
#[derive(Clone, Debug)]
pub struct MoeBaseDelta {
    pub num_experts: usize,
    pub rows: usize,
    pub cols: usize,
    pub base_q4: MatrixQ4,
    pub delta_q4: Vec<MatrixQ4>,
    pub delta_lr: Vec<LowRankQ4>,
}

impl MoeBaseDelta {
    pub fn compile(experts: &[MatrixF32], delta_rank: usize) -> Self {
        let e_cnt = experts.len();
        let rows = experts[0].rows;
        let cols = experts[0].cols;
        let n = rows * cols;
        let mut mean = vec![0.0f32; n];
        for e in experts {
            for (i, &v) in e.data.iter().enumerate() {
                mean[i] += v / e_cnt as f32;
            }
        }
        let base_f32 = MatrixF32 {
            name: "moe_shared_base".into(),
            model_id: experts[0].model_id.clone(),
            rows,
            cols,
            data: mean,
            sha256: String::new(),
        };
        let base_q4 = MatrixQ4::quantize_f32(&base_f32);
        let base_dq = base_q4.dequantize();

        let mut delta_q4 = Vec::with_capacity(e_cnt);
        let mut delta_lr = Vec::with_capacity(e_cnt);
        for (ei, e) in experts.iter().enumerate() {
            let d_data: Vec<f32> = e
                .data
                .iter()
                .zip(base_dq.iter())
                .map(|(&w, &b)| w - b)
                .collect();
            let dm = MatrixF32 {
                name: format!("moe_delta_e{ei}"),
                model_id: e.model_id.clone(),
                rows,
                cols,
                data: d_data,
                sha256: String::new(),
            };
            delta_q4.push(MatrixQ4::quantize_f32(&dm));
            if ei < 2 && delta_rank > 0 {
                delta_lr.push(LowRankQ4::compile(&dm, delta_rank));
            }
        }
        Self {
            num_experts: e_cnt,
            rows,
            cols,
            base_q4,
            delta_q4,
            delta_lr,
        }
    }
}

/// Randomized SVD returning explicit factors `A [rows, rank]` and `B [rank, cols]` such that `A * B ≈ W`.
pub fn randomized_svd_factors(m: &MatrixF32, rank: usize) -> (MatrixF32, MatrixF32) {
    let rows = m.rows;
    let cols = m.cols;
    let r = rank.min(rows.min(cols));
    let oversample = 8;
    let l = (r + oversample).min(rows.min(cols));

    let mut rng = ChaCha8Rng::seed_from_u64(0xFACE_0001);
    let mut omega = vec![0.0f64; cols * l];
    for v in &mut omega {
        let mut s = 0.0f64;
        for _ in 0..6 {
            s += rng.random::<f64>();
        }
        *v = (s - 3.0) * 1.41421356;
    }

    // Y = W * Omega [rows, l]
    let mut q = matmul_f32_f64(&m.data, rows, cols, &omega, l);
    orthonormalize(&mut q, rows, l);

    // 2 power iterations for accurate subspace recovery
    for _ in 0..2 {
        let mut z = matmul_t_f32_f64(&m.data, rows, cols, &q, l);
        orthonormalize(&mut z, cols, l);
        q = matmul_f32_f64(&m.data, rows, cols, &z, l);
        orthonormalize(&mut q, rows, l);
    }

    // B_full = Q^T * W [l, cols]
    let b_full = matmul_t_f64_f32(&q, rows, l, &m.data, cols);

    // Exact SVD of B_full [l, cols] via eigendecomposition of G = B_full * B_full^T [l, l]
    let mut g = vec![0.0f64; l * l];
    for i in 0..l {
        for j in i..l {
            let mut s = 0.0f64;
            for c in 0..cols {
                s += b_full[i * cols + c] * b_full[j * cols + c];
            }
            g[i * l + j] = s;
            g[j * l + i] = s;
        }
    }
    let (evals, evecs) = jacobi_eigen(&mut g, l);
    let mut order: Vec<usize> = (0..l).collect();
    order.sort_by(|&a, &b| evals[b].total_cmp(&evals[a]));

    // Distribute sqrt(sigma) evenly between A and B so both factors have well-conditioned Q4 scales!
    // U_r = Q * V_g[:, top_r], B_r = V_g[:, top_r]^T * B_full
    // Wait: V_g^T * B_full has rows with norm sigma_k, while U_r has unit norm columns!
    // Scaling col k of A by sqrt(sigma_k) and row k of B by 1/sqrt(sigma_k) balances scales!
    let mut a_data = vec![0.0f32; rows * r];
    let mut b_data = vec![0.0f32; r * cols];

    for (k, &idx) in order.iter().take(r).enumerate() {
        let sigma = evals[idx].max(0.0).sqrt();
        let sqrt_s = sigma.sqrt();
        let inv_sqrt_s = if sqrt_s > 1e-12 { 1.0 / sqrt_s } else { 0.0 };

        // A[:, k] = sqrt(sigma) * (Q * evecs[:, idx])
        for i in 0..rows {
            let mut sum = 0.0f64;
            for j in 0..l {
                sum += q[i * l + j] * evecs[j * l + idx];
            }
            a_data[i * r + k] = (sum * sqrt_s) as f32;
        }
        // B[k, :] = (1/sqrt(sigma)) * (evecs[:, idx]^T * B_full)
        for c in 0..cols {
            let mut sum = 0.0f64;
            for j in 0..l {
                sum += evecs[j * l + idx] * b_full[j * cols + c];
            }
            b_data[k * cols + c] = (sum * inv_sqrt_s) as f32;
        }
    }

    (
        MatrixF32 {
            name: format!("{}_A", m.name),
            model_id: m.model_id.clone(),
            rows,
            cols: r,
            data: a_data,
            sha256: String::new(),
        },
        MatrixF32 {
            name: format!("{}_B", m.name),
            model_id: m.model_id.clone(),
            rows: r,
            cols,
            data: b_data,
            sha256: String::new(),
        },
    )
}

fn matmul_f32_f64(a: &[f32], m: usize, k: usize, b: &[f64], n: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; m * n];
    for i in 0..m {
        let arow = &a[i * k..(i + 1) * k];
        let crow = &mut c[i * n..(i + 1) * n];
        for p in 0..k {
            let av = arow[p] as f64;
            let brow = &b[p * n..(p + 1) * n];
            for j in 0..n {
                crow[j] += av * brow[j];
            }
        }
    }
    c
}

fn matmul_t_f32_f64(a: &[f32], m: usize, k: usize, b: &[f64], n: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; k * n];
    for p in 0..m {
        let arow = &a[p * k..(p + 1) * k];
        let brow = &b[p * n..(p + 1) * n];
        for i in 0..k {
            let av = arow[i] as f64;
            let crow = &mut c[i * n..(i + 1) * n];
            for j in 0..n {
                crow[j] += av * brow[j];
            }
        }
    }
    c
}

fn matmul_t_f64_f32(a: &[f64], m: usize, k: usize, b: &[f32], n: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; k * n];
    for p in 0..m {
        let arow = &a[p * k..(p + 1) * k];
        let brow = &b[p * n..(p + 1) * n];
        for i in 0..k {
            let av = arow[i];
            let crow = &mut c[i * n..(i + 1) * n];
            for j in 0..n {
                crow[j] += av * (brow[j] as f64);
            }
        }
    }
    c
}

fn orthonormalize(a: &mut [f64], rows: usize, cols: usize) {
    for j in 0..cols {
        for prev in 0..j {
            let mut dot = 0.0f64;
            for i in 0..rows {
                dot += a[i * cols + prev] * a[i * cols + j];
            }
            for i in 0..rows {
                a[i * cols + j] -= dot * a[i * cols + prev];
            }
        }
        let mut norm = 0.0f64;
        for i in 0..rows {
            norm += a[i * cols + j] * a[i * cols + j];
        }
        let norm = norm.sqrt();
        if norm > 1e-12 {
            let inv = 1.0 / norm;
            for i in 0..rows {
                a[i * cols + j] *= inv;
            }
        }
    }
}

/// Jacobi eigendecomposition returning `(eigenvalues, eigenvectors[row * n + col])`.
fn jacobi_eigen(a: &mut [f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..50 {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() > max_off {
                    max_off = apq.abs();
                }
                if apq.abs() < 1e-13 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r * n + p];
                        let arq = a[r * n + q];
                        a[r * n + p] = c * arp - s * arq;
                        a[p * n + r] = a[r * n + p];
                        a[r * n + q] = s * arp + c * arq;
                        a[q * n + r] = a[r * n + q];
                    }
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off < 1e-12 {
            break;
        }
    }
    let evals = (0..n).map(|i| a[i * n + i]).collect();
    (evals, v)
}

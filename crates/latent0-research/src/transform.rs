//! Keyed, function-preserving transformations of a Llama-style transformer.
//!
//! Notation: hidden states are column vectors `x ∈ R^d` (rows in code).
//! The secret residual basis change is an orthogonal matrix `Q` (Haar-random,
//! or a signed permutation). The transformed model operates on `x' = Q x`.
//!
//! Why this is exact for SmolLM2 (Llama):
//!
//! * RMSNorm: `n(x) = x / rms(x)`, and `rms(Qx) = rms(x)` for orthogonal `Q`, so
//!   `n(Qx) = Q n(x)`. The learned gain `g` does NOT commute with a general `Q`,
//!   so it is folded into the following linear layer: `W (g ⊙ n(x)) = (W diag(g)) n(x)`
//!   and the transformed norm gain is set to 1.
//! * Readers of the residual stream (q, k, v, gate, up): `W' = W diag(g) Qᵀ`,
//!   since `W' n(Qx) = W diag(g) Qᵀ Q n(x) = W (g ⊙ n(x))`.
//! * Writers to the residual stream (o_proj, down_proj): `W' = Q W`.
//! * Residual additions are linear, so `Q` passes through them.
//! * The embedding is applied by the trusted requester: `x'_t = Q e_t`.
//! * The final norm + tied LM head are applied by the trusted requester after
//!   undoing `Q` (they are never sent to the processor).
//!
//! Optional internal gauge symmetries (they hide nothing about the residual
//! stream, but make naive weight-difference attacks harder):
//!
//! * MLP: `down(silu(gate x) ⊙ up x)` is invariant under a permutation `P` of
//!   the intermediate neurons and a per-neuron scaling `D` of `up` compensated in `down`:
//!   `gate' = P gate`, `up' = D P up`, `down' = down Pᵀ D⁻¹`. (SiLU is elementwise
//!   so permutations commute; scaling only `up` keeps SiLU's argument unchanged.)
//! * Values/outputs: per KV head `j`, any invertible `A_j`: `v'_j = A_j v_j`, and the
//!   o_proj columns of every query head in group `j` are multiplied by `A_j⁻¹`
//!   (attention mixes value vectors linearly).
//! * Queries/keys: RoPE rotates each frequency pair `(i, i+hd/2)` by a
//!   position-dependent angle. Any 2-D rotation `R(θ_i)` in the same plane commutes with
//!   it, and a scalar `α_i` on q with `1/α_i` on k cancels in `q·k`. Applied per KV
//!   group (identically to all query heads sharing that key head because of GQA).
//!
//! What does NOT work: arbitrary invertible (non-orthogonal) maps on the residual
//! stream (RMSNorm is not equivariant), or rotations mixing different RoPE frequency
//! pairs, or anything that would need to commute with SiLU.

use crate::key::{PrivateKey, ResidualKind, TransformSpec};
use crate::model::{LayerWeights, Transformer};
use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use nalgebra::DMatrix;
use rand::Rng;
use zeroize::Zeroize;

pub struct LayerSecrets {
    /// Per KV head: (cos, sin, alpha) for each RoPE pair.
    pub qk_pairs: Vec<Vec<(f32, f32, f32)>>,
    /// Per KV head: A_j and A_j^-1 (row-major hd x hd).
    pub v_maps: Vec<(Vec<f32>, Vec<f32>)>,
    pub mlp_perm: Vec<u32>,
    pub mlp_scale: Vec<f32>,
}

/// All secret material derived from a key. Never sent to the processor.
pub struct Secrets {
    pub spec: TransformSpec,
    pub d: usize,
    /// Row-major `Q` (d x d), `x' = Q x`.
    pub q: Vec<f32>,
    pub layers: Vec<LayerSecrets>,
}

impl Drop for Secrets {
    fn drop(&mut self) {
        self.q.zeroize();
        for l in &mut self.layers {
            for v in &mut l.qk_pairs {
                for p in v.iter_mut() {
                    *p = (0.0, 0.0, 0.0);
                }
            }
            for (a, b) in &mut l.v_maps {
                a.zeroize();
                b.zeroize();
            }
            l.mlp_perm.zeroize();
            l.mlp_scale.zeroize();
        }
    }
}

fn uniform<R: Rng>(r: &mut R) -> f64 {
    (r.next_u64() >> 11) as f64 / (1u64 << 53) as f64
}

fn normal<R: Rng>(r: &mut R) -> f64 {
    let u1 = uniform(r).max(1e-300);
    let u2 = uniform(r);
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

fn sign<R: Rng>(r: &mut R) -> f64 {
    if r.next_u32() & 1 == 0 { 1.0 } else { -1.0 }
}

fn permutation<R: Rng>(r: &mut R, n: usize) -> Vec<u32> {
    let mut p: Vec<u32> = (0..n as u32).collect();
    for i in (1..n).rev() {
        let j = (r.next_u64() % (i as u64 + 1)) as usize;
        p.swap(i, j);
    }
    p
}

/// Haar-random orthogonal matrix (QR of a Gaussian matrix with sign correction).
pub fn haar_orthogonal<R: Rng>(r: &mut R, n: usize) -> DMatrix<f64> {
    let g = DMatrix::<f64>::from_fn(n, n, |_, _| normal(r));
    let qr = g.qr();
    let mut q = qr.q();
    let rm = qr.r();
    for j in 0..n {
        if rm[(j, j)] < 0.0 {
            for i in 0..n {
                q[(i, j)] = -q[(i, j)];
            }
        }
    }
    q
}

fn row_major(m: &DMatrix<f64>) -> Vec<f32> {
    let (r, c) = m.shape();
    let mut v = Vec::with_capacity(r * c);
    for i in 0..r {
        for j in 0..c {
            v.push(m[(i, j)] as f32);
        }
    }
    v
}

impl Secrets {
    pub fn derive(key: &PrivateKey, t: &Transformer) -> Self {
        let cfg = &t.cfg;
        let d = cfg.hidden_size;
        let hd = cfg.head_dim();
        let half = hd / 2;
        let mut rng = key.rng();
        let q = match key.spec.residual {
            ResidualKind::Orthogonal => row_major(&haar_orthogonal(&mut rng, d)),
            ResidualKind::SignedPermutation => {
                let p = permutation(&mut rng, d);
                let mut m = vec![0f32; d * d];
                for i in 0..d {
                    m[i * d + p[i] as usize] = sign(&mut rng) as f32;
                }
                m
            }
        };
        let mut layers = Vec::new();
        if key.spec.inner_gauge {
            for _ in 0..cfg.num_hidden_layers {
                let mut qk_pairs = Vec::new();
                let mut v_maps = Vec::new();
                for _ in 0..cfg.num_key_value_heads {
                    qk_pairs.push(
                        (0..half)
                            .map(|_| {
                                let th = uniform(&mut rng) * 2.0 * std::f64::consts::PI;
                                let a = 2f64.powf(uniform(&mut rng) * 2.0 - 1.0);
                                (th.cos() as f32, th.sin() as f32, a as f32)
                            })
                            .collect(),
                    );
                    let u = haar_orthogonal(&mut rng, hd);
                    let s: Vec<f64> =
                        (0..hd).map(|_| 2f64.powf(uniform(&mut rng) * 2.0 - 1.0) * sign(&mut rng)).collect();
                    // A = U diag(s), A^-1 = diag(1/s) U^T
                    let a = DMatrix::from_fn(hd, hd, |i, j| u[(i, j)] * s[j]);
                    let ainv = DMatrix::from_fn(hd, hd, |i, j| u[(j, i)] / s[i]);
                    v_maps.push((row_major(&a), row_major(&ainv)));
                }
                let mlp_perm = permutation(&mut rng, cfg.intermediate_size);
                let mlp_scale = (0..cfg.intermediate_size)
                    .map(|_| (2f64.powf(uniform(&mut rng) * 2.0 - 1.0) * sign(&mut rng)) as f32)
                    .collect();
                layers.push(LayerSecrets { qk_pairs, v_maps, mlp_perm, mlp_scale });
            }
        }
        Secrets { spec: key.spec, d, q, layers }
    }

    pub fn q_tensor(&self) -> Result<Tensor> {
        Ok(Tensor::from_slice(&self.q, (self.d, self.d), &Device::Cpu)?)
    }

    /// Rows `x` -> rows `x' = x Qᵀ` (i.e. `x' = Q x` per vector).
    pub fn forward_rows(&self, x: &Tensor) -> Result<Tensor> {
        Ok(x.matmul(&self.q_tensor()?.t()?)?)
    }

    /// Rows `x'` -> rows `x = x' Q`.
    pub fn inverse_rows(&self, xp: &Tensor) -> Result<Tensor> {
        Ok(xp.matmul(&self.q_tensor()?)?)
    }
}

fn block_diag(blocks: &[&[f32]], b: usize) -> Result<Tensor> {
    let n = blocks.len() * b;
    let mut m = vec![0f32; n * n];
    for (k, blk) in blocks.iter().enumerate() {
        for i in 0..b {
            for j in 0..b {
                m[(k * b + i) * n + k * b + j] = blk[i * b + j];
            }
        }
    }
    Ok(Tensor::from_vec(m, (n, n), &Device::Cpu)?)
}

fn pair_block(pairs: &[(f32, f32, f32)], hd: usize, invert_scale: bool) -> Vec<f32> {
    let half = hd / 2;
    let mut m = vec![0f32; hd * hd];
    for (i, &(c, s, a)) in pairs.iter().enumerate() {
        let a = if invert_scale { 1.0 / a } else { a };
        let (r0, r1) = (i, i + half);
        m[r0 * hd + r0] = a * c;
        m[r0 * hd + r1] = -a * s;
        m[r1 * hd + r0] = a * s;
        m[r1 * hd + r1] = a * c;
    }
    m
}

/// Build the transformed decoder stack in memory. The original is not modified.
pub fn transform_transformer(t: &Transformer, s: &Secrets) -> Result<Transformer> {
    let cfg = &t.cfg;
    anyhow::ensure!(
        t.layers.iter().all(|l| l.q_bias.is_none() && l.k_bias.is_none() && l.v_bias.is_none()),
        "the experiment-1 keyed transform does not support attention biases"
    );
    let hd = cfg.head_dim();
    let rep = cfg.n_rep();
    let qm = s.q_tensor()?;
    let qt = qm.t()?.contiguous()?;
    let ones = Tensor::ones(cfg.hidden_size, DType::F32, &Device::Cpu)?;
    let fold = |w: &Tensor, g: &Tensor| -> Result<Tensor> {
        Ok(w.broadcast_mul(&g.unsqueeze(0)?)?.matmul(&qt)?)
    };
    let mut layers = Vec::with_capacity(t.layers.len());
    for (li, l) in t.layers.iter().enumerate() {
        let mut q = fold(&l.q, &l.attn_norm)?;
        let mut k = fold(&l.k, &l.attn_norm)?;
        let mut v = fold(&l.v, &l.attn_norm)?;
        let mut o = qm.matmul(&l.o)?;
        let mut gate = fold(&l.gate, &l.mlp_norm)?;
        let mut up = fold(&l.up, &l.mlp_norm)?;
        let mut down = qm.matmul(&l.down)?;
        if let Some(ls) = s.layers.get(li) {
            let kv = cfg.num_key_value_heads;
            let qb: Vec<Vec<f32>> = (0..cfg.num_attention_heads)
                .map(|h| pair_block(&ls.qk_pairs[h / rep], hd, false))
                .collect();
            let kb: Vec<Vec<f32>> = (0..kv).map(|j| pair_block(&ls.qk_pairs[j], hd, true)).collect();
            let vb: Vec<&[f32]> = ls.v_maps.iter().map(|(a, _)| a.as_slice()).collect();
            let ob: Vec<&[f32]> =
                (0..cfg.num_attention_heads).map(|h| ls.v_maps[h / rep].1.as_slice()).collect();
            q = block_diag(&qb.iter().map(|x| x.as_slice()).collect::<Vec<_>>(), hd)?.matmul(&q)?;
            k = block_diag(&kb.iter().map(|x| x.as_slice()).collect::<Vec<_>>(), hd)?.matmul(&k)?;
            v = block_diag(&vb, hd)?.matmul(&v)?;
            o = o.matmul(&block_diag(&ob, hd)?)?;
            let perm = Tensor::from_slice(&ls.mlp_perm, ls.mlp_perm.len(), &Device::Cpu)?;
            let sc = Tensor::from_slice(&ls.mlp_scale, ls.mlp_scale.len(), &Device::Cpu)?;
            gate = gate.index_select(&perm, 0)?;
            up = up.index_select(&perm, 0)?.broadcast_mul(&sc.unsqueeze(1)?)?;
            down = down.index_select(&perm, 1)?.broadcast_div(&sc.unsqueeze(0)?)?;
        }
        layers.push(LayerWeights {
            attn_norm: ones.clone(),
            q: q.contiguous()?,
            k: k.contiguous()?,
            v: v.contiguous()?,
            o: o.contiguous()?,
            mlp_norm: ones.clone(),
            gate: gate.contiguous()?,
            up: up.contiguous()?,
            down: down.contiguous()?,
            q_bias: None,
            k_bias: None,
            v_bias: None,
            // the keyed-transform experiment covers dense models only (no MoE router)
            router: None,
            q_norm: None,
            k_norm: None,
            router_bias: None,
            mla: None,
        });
    }
    Ok(Transformer { cfg: cfg.clone(), layers })
}

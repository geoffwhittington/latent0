//! Privacy attacks run from the processor's point of view.
//!
//! Every attack only receives an [`AttackerView`]: the transformed payload, the
//! transformed decoder weights the processor was given, the *public* Hugging Face
//! model (which anyone can download) and, for the known-plaintext attack, a set
//! of (plaintext token, transformed embedding) pairs. No attack sees the key.
//! Scoring against ground truth is done by the trusted caller.

use crate::model::{PublicModel, Transformer, to_vec2};
use anyhow::Result;
use candle_core::{D, Device, Tensor};
use nalgebra::{DMatrix, SymmetricEigen};
use serde::{Deserialize, Serialize};
use std::time::Instant;

pub struct AttackerView<'a> {
    /// Transformed input embeddings `[seq, hidden]` (the `.latent0` payload).
    pub payload: &'a Tensor,
    /// Transformed decoder weights as received by the processor.
    pub transformed: &'a Transformer,
    /// Public, untransformed model downloaded from Hugging Face.
    pub public: &'a PublicModel,
    /// Optional known/chosen-plaintext pairs: token ids and their transformed embeddings.
    pub known_pairs: Option<(&'a [u32], &'a Tensor)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttackOutcome {
    pub id: String,
    pub name: String,
    pub recovered_tokens: Option<Vec<u32>>,
    /// Attacker's estimate of the secret residual transform `Q` (row-major), if any.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub q_estimate: Option<Vec<f32>>,
    /// Attacker-side confidence signal (no ground truth): mean relative distance
    /// of de-transformed vectors to their nearest vocabulary embedding.
    pub residual: Option<f64>,
    pub note: String,
    pub seconds: f64,
}

/// Public-table helper for nearest-neighbour search.
pub struct Table {
    pub t: Tensor,       // [V, d]
    pub half_sq: Tensor, // [V]
}

impl Table {
    pub fn new(t: Tensor) -> Result<Self> {
        let half_sq = (t.sqr()?.sum(D::Minus1)? * 0.5)?;
        Ok(Self { t, half_sq })
    }
    /// For each row of `x`, the nearest row of the table (L2) and the relative distance.
    pub fn nearest(&self, x: &Tensor) -> Result<Vec<(u32, f64)>> {
        let scores = x.matmul(&self.t.t()?)?.broadcast_sub(&self.half_sq.unsqueeze(0)?)?;
        let idx = scores.argmax(D::Minus1)?.to_vec1::<u32>()?;
        let xs = to_vec2(x)?;
        let mut out = Vec::new();
        for (row, &i) in xs.iter().zip(&idx) {
            let e = self.t.get(i as usize)?.to_vec1::<f32>()?;
            let dist: f64 = row.iter().zip(&e).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>().sqrt();
            let n: f64 = row.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt().max(1e-12);
            out.push((i, dist / n));
        }
        Ok(out)
    }
}

fn mat_from_tensor(t: &Tensor) -> Result<DMatrix<f64>> {
    let (r, c) = t.dims2()?;
    let v = t.flatten_all()?.to_vec1::<f32>()?;
    Ok(DMatrix::from_fn(r, c, |i, j| v[i * c + j] as f64))
}

fn mat_to_tensor(m: &DMatrix<f64>) -> Result<Tensor> {
    let (r, c) = m.shape();
    let v: Vec<f32> = (0..r * c).map(|k| m[(k / c, k % c)] as f32).collect();
    Ok(Tensor::from_vec(v, (r, c), &Device::Cpu)?)
}

fn row_major(m: &DMatrix<f64>) -> Vec<f32> {
    let (r, c) = m.shape();
    (0..r * c).map(|k| m[(k / c, k % c)] as f32).collect()
}

/// Nearest orthogonal matrix (polar factor).
fn orthogonalize(m: &DMatrix<f64>) -> DMatrix<f64> {
    let svd = m.clone().svd(true, true);
    svd.u.unwrap() * svd.v_t.unwrap()
}

/// Given an estimate `q` of `Q`, de-transform the payload and decode tokens by
/// nearest vocabulary embedding.
fn decode_with_q(v: &AttackerView, emb: &Table, q: &DMatrix<f64>) -> Result<(Vec<u32>, f64)> {
    let x = v.payload.matmul(&mat_to_tensor(q)?)?; // rows: x = x' Q
    let nn = emb.nearest(&x)?;
    let resid = nn.iter().map(|(_, d)| d).sum::<f64>() / nn.len() as f64;
    Ok((nn.into_iter().map(|(i, _)| i).collect(), resid))
}

fn outcome(id: &str, name: &str) -> AttackOutcome {
    AttackOutcome {
        id: id.into(),
        name: name.into(),
        recovered_tokens: None,
        q_estimate: None,
        residual: None,
        note: String::new(),
        seconds: 0.0,
    }
}

/// Attack A: direct embedding inversion — nearest public vocabulary embedding,
/// ignoring the transformation entirely.
pub fn attack_a_direct_inversion(v: &AttackerView, emb: &Table) -> Result<AttackOutcome> {
    let t0 = Instant::now();
    let mut o = outcome("A", "Embedding inversion (nearest public embedding, no key)");
    let nn = emb.nearest(v.payload)?;
    o.residual = Some(nn.iter().map(|x| x.1).sum::<f64>() / nn.len() as f64);
    o.recovered_tokens = Some(nn.into_iter().map(|x| x.0).collect());
    o.note = "compares transformed vectors directly against the public vocabulary".into();
    o.seconds = t0.elapsed().as_secs_f64();
    Ok(o)
}

/// Attack B: geometry leakage. Orthogonal transforms preserve norms and all
/// pairwise inner products. B1 matches norms + the Gram matrix against the
/// public vocabulary with a constraint search. B2 matches the sorted multiset of
/// |coordinates| (invariant under signed permutations only).
pub fn attack_b_geometry(v: &AttackerView, emb_flat: &[f32], d: usize) -> Result<Vec<AttackOutcome>> {
    let mut outs = Vec::new();
    let xs = to_vec2(v.payload)?;
    let n = xs.len();
    let vocab = emb_flat.len() / d;
    let dot = |a: &[f32], b: &[f32]| -> f64 { a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum() };
    let erow = |t: usize| &emb_flat[t * d..(t + 1) * d];

    // ---- B1: norm + Gram constraint search -------------------------------------------
    let t0 = Instant::now();
    let mut o = outcome("B1", "Geometry: norm + Gram-matrix matching (no key, no weights)");
    let mut by_norm: Vec<(f64, u32)> = (0..vocab).map(|t| (dot(erow(t), erow(t)).sqrt(), t as u32)).collect();
    by_norm.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let xn: Vec<f64> = xs.iter().map(|r| dot(r, r).sqrt()).collect();
    // de-duplicate identical rows (repeated tokens produce identical transformed rows)
    let mut uniq: Vec<usize> = Vec::new();
    let mut map = vec![0usize; n];
    for i in 0..n {
        match uniq.iter().position(|&u| xs[u] == xs[i]) {
            Some(k) => map[i] = k,
            None => {
                map[i] = uniq.len();
                uniq.push(i)
            }
        }
    }
    let mut cands: Vec<Vec<u32>> = Vec::new();
    for &u in &uniq {
        let target = xn[u];
        let mut rt = 2e-5;
        let c = loop {
            let lo = by_norm.partition_point(|p| p.0 < target * (1.0 - rt));
            let hi = by_norm.partition_point(|p| p.0 <= target * (1.0 + rt));
            if hi > lo || rt > 1e-1 {
                let mut c: Vec<(f64, u32)> = by_norm[lo..hi].to_vec();
                c.sort_by(|a, b| (a.0 - target).abs().partial_cmp(&(b.0 - target).abs()).unwrap());
                c.truncate(4000);
                break c.into_iter().map(|p| p.1).collect::<Vec<u32>>();
            }
            rt *= 4.0;
        };
        cands.push(c);
    }
    let avg_cands = cands.iter().map(|c| c.len()).sum::<usize>() as f64 / cands.len() as f64;
    let mut order: Vec<usize> = (0..uniq.len()).collect();
    order.sort_by_key(|&k| cands[k].len());
    let mut assign: Vec<Option<u32>> = vec![None; uniq.len()];
    let mut budget: u64 = 5_000_000;
    let tol = 5e-5;
    fn dfs(
        pos: usize,
        order: &[usize],
        cands: &[Vec<u32>],
        assign: &mut Vec<Option<u32>>,
        budget: &mut u64,
        ok: &dyn Fn(usize, u32, &[Option<u32>]) -> bool,
    ) -> bool {
        if pos == order.len() {
            return true;
        }
        let k = order[pos];
        for &c in &cands[k] {
            if *budget == 0 {
                return false;
            }
            *budget -= 1;
            if ok(k, c, assign) {
                assign[k] = Some(c);
                if dfs(pos + 1, order, cands, assign, budget, ok) {
                    return true;
                }
                assign[k] = None;
            }
        }
        false
    }
    let ok = |k: usize, c: u32, assign: &[Option<u32>]| -> bool {
        let ec = erow(c as usize);
        for (j, a) in assign.iter().enumerate() {
            if let Some(t) = a {
                let target = dot(&xs[uniq[k]], &xs[uniq[j]]);
                let got = dot(ec, erow(*t as usize));
                if (target - got).abs() > tol * xn[uniq[k]] * xn[uniq[j]] + 1e-6 {
                    return false;
                }
            }
        }
        true
    };
    let found = dfs(0, &order, &cands, &mut assign, &mut budget, &ok);
    let toks: Vec<u32> = (0..n)
        .map(|i| assign[map[i]].unwrap_or_else(|| cands[map[i]].first().copied().unwrap_or(0)))
        .collect();
    o.recovered_tokens = Some(toks);
    o.note = format!(
        "{} unique vectors, avg {:.1} norm-candidates each, consistent assignment found: {}",
        uniq.len(),
        avg_cands,
        found
    );
    o.seconds = t0.elapsed().as_secs_f64();
    outs.push(o);

    // ---- B2: sorted |coordinate| signature (signed-permutation invariant) ---------------
    let t0 = Instant::now();
    let mut o = outcome("B2", "Geometry: sorted |coordinate| signature (no key, no weights)");
    let sig = |r: &[f32]| -> Vec<f32> {
        let mut s: Vec<f32> = r.iter().map(|x| x.abs()).collect();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        s
    };
    let mut tab = Vec::with_capacity(vocab * d);
    for t in 0..vocab {
        tab.extend(sig(erow(t)));
    }
    let table = Table::new(Tensor::from_vec(tab, (vocab, d), &Device::Cpu)?)?;
    let xsig: Vec<f32> = xs.iter().flat_map(|r| sig(r)).collect();
    let nn = table.nearest(&Tensor::from_vec(xsig, (n, d), &Device::Cpu)?)?;
    o.residual = Some(nn.iter().map(|x| x.1).sum::<f64>() / n as f64);
    o.recovered_tokens = Some(nn.into_iter().map(|x| x.0).collect());
    o.note = "exact invariant for permutations / signed permutations; meaningless for rotations".into();
    o.seconds = t0.elapsed().as_secs_f64();
    outs.push(o);
    Ok(outs)
}

/// Attack C: known/chosen-plaintext alignment via orthogonal Procrustes using the
/// first `m` known pairs: `Q ≈ argmin ||X' - X Qᵀ||`, `Q = U Vᵀ` from `X'ᵀ X = U Σ Vᵀ`.
pub fn attack_c_known_plaintext(v: &AttackerView, emb: &Table, m: usize) -> Result<Option<AttackOutcome>> {
    let Some((ids, xp)) = v.known_pairs else { return Ok(None) };
    let m = m.min(ids.len());
    let t0 = Instant::now();
    let mut o = outcome(&format!("C{m}"), &format!("Known-plaintext Procrustes alignment ({m} known tokens)"));
    let x = v.public.embed_ids(&ids[..m])?;
    let a = mat_from_tensor(&xp.narrow(0, 0, m)?)?; // [m, d] transformed
    let b = mat_from_tensor(&x)?; // [m, d] plain
    let q = orthogonalize(&(a.transpose() * b));
    let (toks, resid) = decode_with_q(v, emb, &q)?;
    o.recovered_tokens = Some(toks);
    o.residual = Some(resid);
    o.q_estimate = Some(row_major(&q));
    o.note = "Q = polar(X'ᵀ X)".into();
    o.seconds = t0.elapsed().as_secs_f64();
    Ok(Some(o))
}

/// Attack D1: naive public-weight recovery from a single matrix pair.
/// `W'_q = W_q diag(g) Qᵀ`  =>  `Qᵀ = (W_q diag(g))⁻¹ W'_q`.
/// Defeated by the inner gauge (`W'_q = M W_q diag(g) Qᵀ` with unknown M).
pub fn attack_d1_naive_weights(v: &AttackerView, emb: &Table) -> Result<AttackOutcome> {
    let t0 = Instant::now();
    let mut o = outcome("D1", "Public-weight recovery: naive least squares on layer-0 q_proj");
    let l = &v.public.transformer.layers[0];
    let a = mat_from_tensor(&l.q.broadcast_mul(&l.attn_norm.unsqueeze(0)?)?)?;
    let b = mat_from_tensor(&v.transformed.layers[0].q)?;
    let qt = a.clone().lu().solve(&b).unwrap_or_else(|| a.clone().pseudo_inverse(1e-10).unwrap() * &b);
    let q = orthogonalize(&qt.transpose());
    let (toks, resid) = decode_with_q(v, emb, &q)?;
    o.recovered_tokens = Some(toks);
    o.residual = Some(resid);
    o.q_estimate = Some(row_major(&q));
    o.note = "solves W' = W G Qᵀ directly".into();
    o.seconds = t0.elapsed().as_secs_f64();
    Ok(o)
}

/// Attack D2: gauge-invariant public-weight recovery.
///
/// The MLP "circuit" `C_l = W_down W_up diag(g)` is invariant under the internal
/// neuron permutation/scaling gauge, so the transformed circuit is exactly
/// `C'_l = Q C_l Qᵀ`. Hence `S' = Σ C'_l C'_lᵀ = Q S Qᵀ` with `S` computable from
/// public weights. Eigendecomposition gives `Q = U' D Uᵀ` up to eigenvector
/// signs `D`, which are fixed using a second invariant (`T = Σ C_l`):
/// `U'ᵀ T' U' = D (Uᵀ T U) D`.
pub fn attack_d2_invariant_weights(v: &AttackerView, emb: &Table) -> Result<AttackOutcome> {
    let t0 = Instant::now();
    let mut o = outcome("D2", "Public-weight recovery: gauge-invariant circuit eigen-alignment");
    let pubt = &v.public.transformer;
    let d = pubt.cfg.hidden_size;
    let mut s = DMatrix::<f64>::zeros(d, d);
    let mut sp = DMatrix::<f64>::zeros(d, d);
    let mut t = DMatrix::<f64>::zeros(d, d);
    let mut tp = DMatrix::<f64>::zeros(d, d);
    for (l, lp) in pubt.layers.iter().zip(&v.transformed.layers) {
        let c = mat_from_tensor(&l.down.matmul(&l.up.broadcast_mul(&l.mlp_norm.unsqueeze(0)?)?)?)?;
        let cp = mat_from_tensor(&lp.down.matmul(&lp.up.broadcast_mul(&lp.mlp_norm.unsqueeze(0)?)?)?)?;
        s += &c * c.transpose();
        sp += &cp * cp.transpose();
        t += c;
        tp += cp;
    }
    let sorted_eig = |m: DMatrix<f64>| -> (Vec<f64>, DMatrix<f64>) {
        let e = SymmetricEigen::new(m);
        let mut idx: Vec<usize> = (0..e.eigenvalues.len()).collect();
        idx.sort_by(|&a, &b| e.eigenvalues[b].partial_cmp(&e.eigenvalues[a]).unwrap());
        let vals = idx.iter().map(|&i| e.eigenvalues[i]).collect();
        let vecs = DMatrix::from_fn(e.eigenvectors.nrows(), idx.len(), |r, c| e.eigenvectors[(r, idx[c])]);
        (vals, vecs)
    };
    let (ev, u) = sorted_eig(s);
    let (evp, up) = sorted_eig(sp);
    let b = u.transpose() * &t * &u;
    let bp = up.transpose() * &tp * &up;
    let mut dsign = vec![1.0f64; d];
    for i in 1..d {
        let w = bp[(i, 0)] * b[(i, 0)] + bp[(0, i)] * b[(0, i)];
        dsign[i] = if w >= 0.0 { 1.0 } else { -1.0 };
    }
    for _ in 0..10 {
        for i in 1..d {
            let mut acc = 0.0;
            for j in 0..d {
                if j != i {
                    acc += dsign[j] * (bp[(i, j)] * b[(i, j)] + bp[(j, i)] * b[(j, i)]);
                }
            }
            dsign[i] = if acc >= 0.0 { 1.0 } else { -1.0 };
        }
    }
    let q = &up * DMatrix::from_diagonal(&nalgebra::DVector::from_vec(dsign)) * u.transpose();
    // Quadratic invariants cannot fix the GLOBAL sign (−Q composed with the valid
    // gauge −I on every head gives identical weights). The vocabulary breaks the
    // tie: keep whichever of ±Q maps the payload closer to real token embeddings.
    let (toks_p, resid_p) = decode_with_q(v, emb, &q)?;
    let qn = -&q;
    let (toks_n, resid_n) = decode_with_q(v, emb, &qn)?;
    let (q, toks, resid) = if resid_p <= resid_n { (q, toks_p, resid_p) } else { (qn, toks_n, resid_n) };
    let spec_err = ev.iter().zip(&evp).map(|(a, b)| ((a - b) / a.abs().max(1e-30)).abs()).fold(0.0, f64::max);
    let min_gap = ev.windows(2).map(|w| (w[0] - w[1]) / w[0].abs().max(1e-30)).fold(f64::INFINITY, f64::min);
    o.recovered_tokens = Some(toks);
    o.residual = Some(resid);
    o.q_estimate = Some(row_major(&q));
    o.note = format!(
        "spectra of S and S' agree to {spec_err:.1e} (relative) — confirms an orthogonal residual transform; min relative eigen-gap {min_gap:.1e}"
    );
    o.seconds = t0.elapsed().as_secs_f64();
    Ok(o)
}

/// Run every attack. `known_ms` lists the known-pair counts tried for attack C.
/// Attack E (full prompt reconstruction) picks, without ground truth, the key
/// estimate with the smallest nearest-neighbour residual among the
/// weight-based attacks (D1, D2) and reports its tokens.
pub fn run_all(v: &AttackerView, known_ms: &[usize]) -> Result<Vec<AttackOutcome>> {
    let d = v.public.transformer.cfg.hidden_size;
    let emb = Table::new(v.public.embed.clone())?;
    let emb_flat = v.public.embed.flatten_all()?.to_vec1::<f32>()?;
    let mut outs = vec![attack_a_direct_inversion(v, &emb)?];
    outs.extend(attack_b_geometry(v, &emb_flat, d)?);
    for &m in known_ms {
        if let Some(o) = attack_c_known_plaintext(v, &emb, m)? {
            outs.push(o);
        }
    }
    outs.push(attack_d1_naive_weights(v, &emb)?);
    outs.push(attack_d2_invariant_weights(v, &emb)?);
    let best = outs
        .iter()
        .filter(|o| o.id.starts_with('D'))
        .min_by(|a, b| a.residual.unwrap().partial_cmp(&b.residual.unwrap()).unwrap())
        .cloned();
    if let Some(b) = best {
        let mut e = outcome("E", "Token/prompt reconstruction from best weight-derived key estimate");
        e.recovered_tokens = b.recovered_tokens.clone();
        e.residual = b.residual;
        e.note = format!("attacker-selected (lowest residual, no ground truth): {}", b.id);
        outs.push(e);
    }
    Ok(outs)
}

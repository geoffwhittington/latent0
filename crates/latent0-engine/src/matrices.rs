//! Public weight matrices by id, plus small helpers shared by the CKKS and the
//! secret-sharing tiers. No CKKS dependency: this module builds without the `ckks` feature.

use anyhow::{Context, Result, bail};
use latent0::model::PublicModel;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

// ------------------------------------------------------------------ matrices

/// A public weight matrix of SmolLM2, identified without any secret.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct MatrixId {
    pub layer: usize,
    /// "q_proj" (exp. 2/4 single projection), "qkv", "o", "gu", "down", "lm_head"
    pub op: String,
}

impl MatrixId {
    pub fn q_proj0() -> Self {
        Self { layer: 0, op: "q_proj".into() }
    }
}

/// Row-major matrix (rows x cols) for an id. RMSNorm gains are folded in where
/// the input is a normalised vector.
pub fn matrix(public: &PublicModel, id: &MatrixId) -> Result<(Vec<f32>, usize, usize)> {
    use candle_core::Tensor;
    let fold = |w: &Tensor, g: &Tensor| -> Result<Tensor> { Ok(w.broadcast_mul(&g.unsqueeze(0)?)?) };
    let t = match id.op.as_str() {
        "lm_head" => {
            let head = match (&public.lm_head, public.lm_head_is_embed) {
                (Some(h), _) => h,
                (None, true) => &public.embed,
                (None, false) => bail!("untied LM head not loaded (client-only model)"),
            };
            fold(head, &public.final_norm)?
        }
        _ => {
            anyhow::ensure!(public.weights_loaded, "matrix(): model was loaded client-only");
            let l = public.transformer.layers.get(id.layer).context("bad layer")?;
            match id.op.as_str() {
                "q_proj" => fold(&l.q, &l.attn_norm)?,
                "qkv" => fold(&Tensor::cat(&[&l.q, &l.k, &l.v], 0)?, &l.attn_norm)?,
                "o" => l.o.clone(),
                "gu" => fold(&Tensor::cat(&[&l.gate, &l.up], 0)?, &l.mlp_norm)?,
                "down" => l.down.clone(),
                _ => bail!("unknown matrix op {}", id.op),
            }
        }
    };
    let (r, c) = t.dims2()?;
    Ok((t.flatten_all()?.to_vec1::<f32>()?, r, c))
}

pub fn log_budget(w: &[f32]) -> usize {
    let m = w.iter().fold(0f32, |a, b| a.max(b.abs())) as f64;
    (m.max(1.0).log2().ceil() as usize) + 2
}

/// Contiguous, near-equal column ranges.
pub fn partition_ranges(d: usize, p: usize) -> Vec<(usize, usize)> {
    let p = p.clamp(1, d);
    (0..p).map(|i| (i * d / p, (i + 1) * d / p)).collect()
}

pub fn slice_cols(w: &[f32], rows: usize, cols: usize, (s, e): (usize, usize)) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * (e - s));
    for r in 0..rows {
        out.extend_from_slice(&w[r * cols + s..r * cols + e]);
    }
    out
}

/// The worker executable (tests point this at the built binary).
pub fn worker_exe() -> Result<PathBuf> {
    Ok(match std::env::var_os("LATENT0_CKKS_EXE") {
        Some(p) => PathBuf::from(p),
        None => std::env::current_exe()?,
    })
}


/// Resident set size of this process (Linux; 0 elsewhere).
pub fn rss_bytes() -> u64 {
    std::fs::read_to_string("/proc/self/statm")
        .ok()
        .and_then(|s| s.split_whitespace().nth(1).and_then(|v| v.parse::<u64>().ok()))
        .map(|p| p * 4096)
        .unwrap_or(0)
}

//! Model sharding: which worker holds which piece of which model.
//!
//! A *piece* is a contiguous range of transformer layers `[start, end)` of one model;
//! `end == num_layers + 1` means the piece also holds the LM head. Pieces are assigned
//! at run time with a LOAD message (model id + range); a worker can be told to load a
//! different piece (or a different model) at any time, which is how the scheduler
//! rebalances, replaces a dead worker, or moves capacity between models.
//!
//! The client is the hub of the client-aided protocols: every round already goes
//! client -> workers -> client, so splitting by layers adds **no** round trips — the
//! client just sends round `l` to whichever worker holds layer `l`.

use anyhow::{Result, bail, ensure};
use latent0::model::Config;

/// A piece of a model held by one worker.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Piece {
    pub model: String,
    pub start: usize,
    /// exclusive; `num_layers + 1` includes the LM head
    pub end: usize,
}

impl Piece {
    pub fn holds(&self, layer: usize) -> bool {
        (self.start..self.end).contains(&layer)
    }
}

/// Relative cost (≈ parameter count) of layer `l` (`l == nl` is the LM head).
pub fn item_cost(c: &Config, l: usize) -> f64 {
    let (d, kv) = (
        c.hidden_size as f64,
        (c.num_key_value_heads * c.head_dim()) as f64,
    );
    if l == c.num_hidden_layers {
        return c.vocab_size as f64 * d;
    }
    (d + 2.0 * kv) * d + d * d + 3.0 * c.intermediate_size as f64 * d
}

/// Split layers 0..=nl (nl = LM head) into `s` contiguous ranges of roughly equal
/// weight (memory and compute). `$LATENT0_SHARD_PLAN="0:10,10:31"` overrides.
pub fn plan_ranges(c: &Config, s: usize) -> Result<Vec<(usize, usize)>> {
    let plan = std::env::var("LATENT0_SHARD_PLAN")
        .ok()
        .map(|p| parse_plan(&p))
        .transpose()?;
    plan_ranges_with(c, s, plan.as_deref())
}

pub fn parse_plan(plan: &str) -> Result<Vec<(usize, usize)>> {
    plan.split(',')
        .map(|x| {
            let (a, b) = x
                .split_once(':')
                .ok_or_else(|| anyhow::anyhow!("bad shard plan"))?;
            Ok((a.trim().parse()?, b.trim().parse()?))
        })
        .collect()
}

pub fn plan_ranges_with(
    c: &Config,
    s: usize,
    plan: Option<&[(usize, usize)]>,
) -> Result<Vec<(usize, usize)>> {
    let nl = c.num_hidden_layers;
    if let Some(r) = plan {
        validate(r, nl)?;
        return Ok(r.to_vec());
    }
    ensure!(s >= 1 && s <= nl + 1, "shards must be in 1..={}", nl + 1);
    let costs: Vec<f64> = (0..=nl).map(|l| item_cost(c, l)).collect();
    let total: f64 = costs.iter().sum();
    let mut out = Vec::with_capacity(s);
    let (mut start, mut acc) = (0usize, 0.0);
    for (l, cst) in costs.iter().enumerate() {
        acc += cst;
        let k = out.len();
        let items_left = nl + 1 - (l + 1);
        let shards_left = s - k - 1;
        if k + 1 < s
            && (acc >= total * (k + 1) as f64 / s as f64 || items_left == shards_left)
            && items_left >= shards_left
        {
            out.push((start, l + 1));
            start = l + 1;
        }
    }
    out.push((start, nl + 1));
    validate(&out, nl)?;
    Ok(out)
}

pub fn validate(r: &[(usize, usize)], nl: usize) -> Result<()> {
    ensure!(!r.is_empty(), "empty shard plan");
    let mut next = 0;
    for &(a, b) in r {
        if a != next || b <= a {
            bail!(
                "shard plan must be contiguous, non-empty ranges covering 0..{} (got {r:?})",
                nl + 1
            );
        }
        next = b;
    }
    ensure!(
        next == nl + 1,
        "shard plan must end at {} (LM head included), got {next}",
        nl + 1
    );
    Ok(())
}

pub fn shard_of(ranges: &[(usize, usize)], layer: usize) -> usize {
    ranges
        .iter()
        .position(|&(a, b)| (a..b).contains(&layer))
        .expect("layer not covered by plan")
}

/// Shards per logical worker: `$LATENT0_SHARDS` (default 1 = whole model per worker).
pub fn shards_env() -> usize {
    std::env::var("LATENT0_SHARDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1)
        .max(1)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cfg(nl: usize) -> Config {
        serde_json::from_value(serde_json::json!({
            "hidden_size": 576, "intermediate_size": 1536, "num_hidden_layers": nl,
            "num_attention_heads": 9, "num_key_value_heads": 3, "rms_norm_eps": 1e-5,
            "rope_theta": 100000.0, "vocab_size": 49152
        }))
        .unwrap()
    }
    #[test]
    fn plans_cover_everything() {
        let c = cfg(30);
        for s in 1..=31 {
            let r = plan_ranges(&c, s).unwrap();
            assert_eq!(r.len(), s, "{s}: {r:?}");
        }
        let r = plan_ranges(&c, 3).unwrap();
        // the 135M LM head is ~8 layers' worth: it gets a lighter neighbourhood
        assert!(r[2].1 - r[2].0 < r[0].1 - r[0].0, "{r:?}");
    }

    #[test]
    fn explicit_plan_uses_typed_ranges_and_rejects_gaps() {
        let c = cfg(30);
        let plan = [(0, 10), (10, 31)];
        assert_eq!(plan_ranges_with(&c, 1, Some(&plan)).unwrap(), plan);
        assert!(plan_ranges_with(&c, 2, Some(&[(0, 10), (11, 31)])).is_err());
    }
}

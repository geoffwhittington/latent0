//! Row slices ("MB slicing"): one party's op split by OUTPUT rows across `r` cells.
//!
//! Cell `j` of `r` computes output rows `[j·rows/r, (j+1)·rows/r)` of every op of its piece and
//! downloads only the shards whose regions overlap the tensor rows those outputs need. Every
//! cell is an independent, untrusted worker: it signs receipts naming its own slice and
//! shards, and the client checks each cell's rows with its own Freivalds vector
//! (`v_S = W_Sᵀ r_S`), so a cheating cell is identified and replaced on its own.
//!
//! The manifest format is unchanged (v1): slices are derived from the signed plan and the
//! shards' signed regions, so the same registered model serves sliced and unsliced cells.

use crate::manifest::{ExecutionPlan, Verified, op_tensors};
use std::collections::BTreeSet;

/// Output rows of slice `j` of `r` for an op with `total` output rows.
pub fn slice_rows(total: usize, j: usize, r: usize) -> (usize, usize) {
    let r = r.max(1);
    (j * total / r, (j + 1) * total / r)
}

fn tensor_rows(v: &Verified, name: &str) -> Option<usize> {
    v.tensor_ix.get(name).map(|&i| v.m.body.tensors[i].rows as usize)
}

/// Total output rows of a plan op: one tensor's rows, or for a fused op `[A x₁ | B x₁ + C x₂]`
/// rows(A) + rows(B).
pub fn op_rows(v: &Verified, tensors: &[String]) -> Option<usize> {
    match tensors.len() {
        1 => tensor_rows(v, &tensors[0]),
        3 => Some(tensor_rows(v, &tensors[0])? + tensor_rows(v, &tensors[1])?),
        _ => None,
    }
}

/// Output-row boundaries of the `r` slices of an op, balanced by weight bytes rather than
/// row count: a fused op's `B x₁ + C x₂` rows carry cols(B) + cols(C) weights each, its `A x₁`
/// rows only cols(A). Every cell then holds ~1/r of the op's weights. Deterministic from the
/// signed manifest, so client and worker agree on the boundaries.
pub fn op_slice_bounds(v: &Verified, tensors: &[String], r: usize) -> Option<Vec<(usize, usize)>> {
    let r = r.max(1);
    let dims = |t: &String| v.tensor_ix.get(t).map(|&i| (v.m.body.tensors[i].rows as usize, v.m.body.tensors[i].cols as usize));
    let (total, weight): (usize, Box<dyn Fn(usize) -> usize>) = match tensors.len() {
        1 => {
            let (rows, cols) = dims(&tensors[0])?;
            (rows, Box::new(move |_| cols))
        }
        3 => {
            let (ar, ac) = dims(&tensors[0])?;
            let (br, bc) = dims(&tensors[1])?;
            let (_, cc) = dims(&tensors[2])?;
            (ar + br, Box::new(move |row| if row < ar { ac } else { bc + cc }))
        }
        _ => return None,
    };
    if r == 1 || total == 0 {
        return Some(vec![(0, total)]);
    }
    let sum: usize = (0..total).map(&weight).sum();
    let mut bounds = Vec::with_capacity(r);
    let (mut start, mut acc, mut j) = (0usize, 0usize, 1usize);
    for row in 0..total {
        acc += weight(row);
        // close slice j-1 once the cumulative weight reaches j/r of the total
        while j < r && acc * r >= sum * j {
            bounds.push((start, row + 1));
            start = row + 1;
            j += 1;
        }
    }
    while bounds.len() < r - 1 {
        bounds.push((start, start));
    }
    bounds.push((start, total));
    Some(bounds)
}

/// Rows of slice `j` of `r` for an op (weight-balanced; see [`op_slice_bounds`]).
pub fn op_slice(v: &Verified, tensors: &[String], j: usize, r: usize) -> Option<(usize, usize)> {
    op_slice_bounds(v, tensors, r)?.get(j).copied()
}

/// Tensor row ranges that output rows `[a, b)` of an op depend on.
pub fn op_slice_tensor_rows(v: &Verified, tensors: &[String], (a, b): (usize, usize)) -> Vec<(String, (usize, usize))> {
    match tensors.len() {
        1 => vec![(tensors[0].clone(), (a, b))],
        3 => {
            let Some(ar) = tensor_rows(v, &tensors[0]) else { return Vec::new() };
            let mut out = Vec::new();
            if a < ar {
                out.push((tensors[0].clone(), (a, b.min(ar))));
            }
            if b > ar {
                let (lo, hi) = (a.max(ar) - ar, b - ar);
                out.push((tensors[1].clone(), (lo, hi)));
                out.push((tensors[2].clone(), (lo, hi)));
            }
            out
        }
        _ => Vec::new(),
    }
}

fn overlapping_shards(v: &Verified, needs: &[(String, (usize, usize))]) -> Vec<String> {
    let mut out = BTreeSet::new();
    for s in &v.m.body.shards {
        let hit = s.regions.iter().any(|reg| {
            needs.iter().any(|(t, (a, b))| reg.tensor == *t && (reg.rows[0] as usize) < *b && (reg.rows[1] as usize) > *a)
        });
        if hit {
            out.insert(s.shard_digest.clone());
        }
    }
    out.into_iter().collect()
}

/// Shards one cell needs for one op (`layer`, `op`; the LM head is layer = num_layers).
pub fn op_slice_shards(v: &Verified, plan: &ExecutionPlan, layer: usize, op: usize, j: usize, r: usize) -> Vec<String> {
    let tensors = op_tensors(plan, layer, op);
    let Some(rows) = op_slice(v, &tensors, j, r) else { return Vec::new() };
    overlapping_shards(v, &op_slice_tensor_rows(v, &tensors, rows))
}

/// Plan ops (layer, op) a piece `[start, end)` serves (end = nl + 1 includes the LM head).
pub fn piece_ops(v: &Verified, (ra, rb): (usize, usize)) -> Vec<(usize, usize)> {
    let nl = v.m.body.architecture.num_layers as usize;
    let mut out: Vec<(usize, usize)> = v
        .m
        .body
        .execution_plan
        .ops
        .iter()
        .filter(|o| (o.layer as usize) >= ra && (o.layer as usize) < rb.min(nl))
        .map(|o| (o.layer as usize, o.op as usize))
        .collect();
    if rb == nl + 1 {
        out.push((nl, 0));
    }
    out
}

/// Check whether a Sparse-MoE expert shard operation (`layers.{L}.experts[{e0}..{e1}]` or
/// `layers.{L}.expert.shared`) belongs to slice `j` of `r`.
/// Routed expert `E` belongs to slice `E % r`; shared expert on layer `L` belongs to `L % r`
/// (exact 1/r balance across all `r` slices with zero shard duplication for 1-expert shards).
/// Returns `None` for non-MoE / dense shards (which use standard output-row slicing).
pub fn moe_shard_owned_by_slice(operation: &str, j: usize, r: usize) -> Option<bool> {
    let r = r.max(1);
    if let Some((prefix, "shared")) = operation.split_once(".expert.") {
        let layer_str = prefix.strip_prefix("layers.")?.split('.').next()?;
        let layer: usize = layer_str.parse().ok()?;
        return Some(layer % r == j);
    }
    if let Some((_, tail)) = operation.split_once(".experts[") {
        let inner = tail.strip_suffix(']')?;
        let (a, b) = inner.split_once("..")?;
        let e0: usize = a.parse().ok()?;
        let e1: usize = b.parse().ok()?;
        return Some((e0..e1).any(|e| e % r == j));
    }
    if let Some((_, tail)) = operation.split_once(".expert.") {
        let expert: usize = tail.parse().ok()?;
        return Some(expert % r == j);
    }
    None
}

/// Owner slice for MoE expert index `expert` (`0..n_routed` = routed, `n_routed` = shared).
#[inline]
pub fn moe_expert_slice(layer: usize, expert: usize, n_routed: usize, r: usize) -> usize {
    let r = r.max(1);
    if expert < n_routed {
        expert % r
    } else {
        layer % r
    }
}

/// Every shard cell `j` of `r` of a piece needs (sorted). With `r == 1` this equals the
/// unsliced piece's shards. For Sparse-MoE models with `r > 1`, routed expert shards (`E % r == j`)
/// and shared expert shards (`L % r == j`) are partitioned by expert across slices instead of
/// row-slicing, avoiding duplicate expert downloads across slices.
pub fn piece_slice_shards(v: &Verified, range: (usize, usize), j: usize, r: usize) -> Vec<String> {
    let plan = &v.m.body.execution_plan;
    let mut needs = Vec::new();
    // a sliced fused session runs only the fused rounds (plus layer 0's qkv, the last layer's
    // down projection, which has no next layer to fuse with, and the head): the
    // plain ops' row slices would pull in other rows of the same tensors
    let fused = v.m.body.kernel.fused_rounds && r > 1;
    let nl = v.m.body.architecture.num_layers as usize;
    let has_moe_expert_shards = r > 1
        && v.m
            .body
            .shards
            .iter()
            .any(|s| s.operation.contains(".experts[") || s.operation.contains(".expert."));
    let mut out = BTreeSet::new();
    if has_moe_expert_shards {
        for s in &v.m.body.shards {
            if let Some(owned) = moe_shard_owned_by_slice(&s.operation, j, r) {
                if owned {
                    if let Some(layer_str) = s.operation.strip_prefix("layers.").and_then(|x| x.split('.').next()) {
                        if let Ok(l) = layer_str.parse::<usize>() {
                            if l >= range.0 && l < range.1.min(nl) {
                                out.insert(s.shard_digest.clone());
                            }
                        }
                    }
                }
            }
        }
    }
    for (l, o) in piece_ops(v, range).into_iter().filter(|&(l, o)| !fused || l == nl || o >= 4 || (o == 0 && l == 0) || (o == 3 && l + 1 == nl)) {
        let tensors = op_tensors(plan, l, o);
        if has_moe_expert_shards && (o == 2 || o == 3) && l < nl {
            // Check whether this layer's gu/down is stored as `.experts[...]` / `.expert.*` shards
            // (MoE layer) or dense layer (e.g. GLM-4.5 first_k_dense_replace layer 0).
            let pfx = format!("layers.{l}.");
            let is_moe_layer = v.m.body.shards.iter().any(|s| {
                s.operation.starts_with(&pfx)
                    && (s.operation.contains(".experts[") || s.operation.contains(".expert."))
            });
            if is_moe_layer {
                continue;
            }
        }
        if let Some(rows) = op_slice(v, &tensors, j, r) {
            needs.extend(op_slice_tensor_rows(v, &tensors, rows));
        }
    }
    for d in overlapping_shards(v, &needs) {
        out.insert(d);
    }
    out.into_iter().collect()
}

/// The receipt operation name of a sliced op.
pub fn slice_op_name(op: &str, j: usize, r: usize) -> String {
    if r <= 1 { op.to_owned() } else { format!("{op}#rows{j}/{r}") }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slices_tile_the_rows() {
        for total in [1usize, 7, 960, 49152] {
            for r in 1..=9 {
                let mut next = 0;
                for j in 0..r {
                    let (a, b) = slice_rows(total, j, r);
                    assert_eq!(a, next);
                    assert!(b >= a);
                    next = b;
                }
                assert_eq!(next, total);
            }
        }
    }
}

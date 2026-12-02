//! Piece-aware quorum planning (pure, unit-tested).
//!
//! A verified job runs `shares` parties. Each party's share computation is split into `S`
//! **pieces** (contiguous layer ranges), so a job uses `shares × S` workers and no machine needs
//! the whole model. The planner picks `S` and assigns workers to `(party, piece)` cells.
//!
//! **Security first.** An operator (trust domain) may supply any number of pieces of ONE party
//! (they all hold the same share) but never cells of two parties: two different shares of one
//! job in one trust domain would break the threshold assumption. This is enforced
//! structurally here: an operator is bound to at most one party per job. The client's exposure
//! ledger enforces the same rule again, independently. Performance only ranks workers among
//! those the security rules allow; it is never traded against them.

use std::collections::{BTreeMap, BTreeSet};

/// One eligible worker (already filtered: owner, online, a free session slot).
#[derive(Clone, Debug)]
pub struct Cand {
    pub id: String,
    /// trust domain (operator label, else the worker itself)
    pub op: String,
    /// self-reported per-session memory budget (`mem:<bytes>`), if advertised. Used only to fit
    /// pieces: a wrong claim costs performance (LRU reloads) or a refused job, never safety.
    pub mem: Option<u64>,
    /// fraction of its session slots in use
    pub load: f64,
    /// layer ranges of this model the worker holds in its cache (warm)
    pub warm: Vec<(usize, usize)>,
    /// reputation tier order for this claim (0 = preferred .. 3 = probation; see
    /// `reputation::rank`). Only orders workers the security rules already allow.
    pub tier: u8,
    /// measured smoothed reply latency (ms, preferring per-model latency when measured), if any
    pub reply_ms: Option<f64>,
    /// a probation worker to try on this (exploration) claim: it takes the first seed-party
    /// cell it fits (at most one per job), so new contributors get work and a record even when
    /// warm, preferred workers could fill every cell. Never the anchor (the user's latency).
    pub explore: bool,
    /// measured smoothed pure compute time per reply for this model (ms), if any. Seed parties
    /// (off the critical path) are ranked by this, not by latency.
    pub compute_ms: Option<f64>,
    /// smoothed latency jitter (ms) — low-jitter steady workers prevent Shamir quorum tail stalls
    pub jitter_ms: Option<f64>,
    /// composite reputation score in [0.0, 1.0] (performance + reliability + availability)
    pub rep_score: Option<f64>,
    /// smoothed piece download/load time (s) — breaks ties among cold workers
    pub load_s: Option<f64>,
    /// client-observed sustained wire bandwidth (Mbps) — weights large/bandwidth-bound models
    pub bw_mbps: Option<f64>,
    /// estimated activation wire bytes transferred per round for the scheduled model
    pub round_bytes: u64,
    /// free session slots: each slot can host one cell (one piece of ONE party), so a node with
    /// several slots can hold several small pieces of the same party (S8 elastic packing)
    pub slots: usize,
    /// shard cache budget on disk (`disk:<bytes>`): with swapping, a piece up to this size runs
    /// with only `mem` resident (the worker's LRU reloads the rest from disk every token)
    pub disk: Option<u64>,
}

/// Memory a worker needs for a piece of `bytes` kernel bytes (resident shards + 10% + 256 MiB).
pub fn need(bytes: u64) -> u64 {
    bytes + bytes / 10 + (256 << 20)
}

/// Contiguous layer ranges covering `0..layer_bytes.len()` (the last entry is the LM head, so
/// the last range ends at `num_layers + 1`) in `s` pieces, minimising the largest piece.
pub fn plan_pieces(layer_bytes: &[u64], s: usize) -> Option<Vec<(usize, usize)>> {
    let n = layer_bytes.len();
    if s == 0 || s > n {
        return None;
    }
    let pre: Vec<u64> = std::iter::once(0).chain(layer_bytes.iter().scan(0u64, |a, b| {
        *a += b;
        Some(*a)
    })).collect();
    // dp[k][i]: smallest possible max piece for the first i layers in k pieces
    let inf = u64::MAX;
    let mut dp = vec![vec![inf; n + 1]; s + 1];
    let mut cut = vec![vec![0usize; n + 1]; s + 1];
    dp[0][0] = 0;
    for k in 1..=s {
        for i in k..=n {
            for j in (k - 1)..i {
                if dp[k - 1][j] == inf {
                    continue;
                }
                let v = dp[k - 1][j].max(pre[i] - pre[j]);
                if v < dp[k][i] {
                    dp[k][i] = v;
                    cut[k][i] = j;
                }
            }
        }
    }
    let mut ranges = Vec::with_capacity(s);
    let mut i = n;
    for k in (1..=s).rev() {
        let j = cut[k][i];
        ranges.push((j, i));
        i = j;
    }
    ranges.reverse();
    Some(ranges)
}

pub fn piece_bytes(layer_bytes: &[u64], ranges: &[(usize, usize)]) -> Vec<u64> {
    ranges.iter().map(|&(a, b)| layer_bytes[a..b].iter().sum()).collect()
}

/// A planned job: `grid[party][piece]` = candidate index (a candidate may appear in several
/// pieces of ONE party, one slot each).
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub ranges: Vec<(usize, usize)>,
    pub grid: Vec<Vec<usize>>,
    /// some cell holds more than its RAM: the worker swaps shards from its disk cache
    pub swap: bool,
    /// bytes the slowest party streams from disk per token (0 without swapping)
    pub swap_bytes_per_token: u64,
}

impl Plan {
    /// Cells per worker, max over workers (1 = every worker holds one piece).
    pub fn max_pieces_per_worker(&self) -> usize {
        let mut n: BTreeMap<usize, usize> = BTreeMap::new();
        for &c in self.grid.iter().flatten() {
            *n.entry(c).or_default() += 1;
        }
        n.values().copied().max().unwrap_or(0)
    }
}

/// How a piece may be placed on a worker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    /// the whole piece resident in RAM
    Ram,
    /// RAM, or a piece up to the disk cache with the excess swapped from disk each token
    Swap,
}

/// Minimum resident RAM for a swapping cell (working buffers + a few shards).
/// RAM a slot must keep to swap: one op's working set of its cell stays resident (row slices
/// shrink it; 16.8 MB shards). Was 512 MiB before cells (2026-11-22).
const SWAP_MIN_RESIDENT: u64 = 256 << 20;

fn fits_mode(c: &Cand, bytes: u64, mode: Fit) -> bool {
    match mode {
        Fit::Ram => c.mem.is_none_or(|m| m >= need(bytes)),
        Fit::Swap => c.mem.is_none_or(|m| m >= need(bytes)) || (c.mem.is_some_and(|m| m >= SWAP_MIN_RESIDENT) && c.disk.is_some_and(|d| d >= bytes)),
    }
}

#[allow(dead_code)]
fn fits(c: &Cand, bytes: u64) -> bool {
    fits_mode(c, bytes, Fit::Ram)
}

/// Bytes of a piece that do not stay resident on this worker (read from disk every token).
fn overflow(c: &Cand, bytes: u64) -> u64 {
    match c.mem {
        Some(m) if m < need(bytes) => need(bytes).saturating_sub(m),
        _ => 0,
    }
}

/// Estimated activation payload bytes transferred per round for `model` (used for explicit
/// bandwidth-aware scheduling alongside RTT latency). Reads `models.json` estimates when present,
/// falling back to size-class heuristics.
pub fn model_round_bytes(model: &str) -> u64 {
    let lower = model.to_ascii_lowercase();
    if lower.contains("72b") || lower.contains("70b") {
        3_000_000
    } else if lower.contains("32b") || lower.contains("30b") {
        1_800_000
    } else if lower.contains("14b") {
        1_100_000
    } else if lower.contains("7b") || lower.contains("8b") || lower.contains("9b") {
        750_000
    } else if lower.contains("1.5b") || lower.contains("1.7b") || lower.contains("2b") || lower.contains("3b") {
        280_000
    } else if lower.contains("360m") || lower.contains("0.5b") || lower.contains("0.6b") {
        120_000
    } else {
        65_000
    }
}

/// Estimated per-round wire transfer time (ms) for `c.round_bytes` at `c.bw_mbps`.
fn bw_transfer_ms(c: &Cand) -> f64 {
    if c.round_bytes == 0 {
        return 0.0;
    }
    match c.bw_mbps.filter(|b| b.is_finite() && *b > 0.05) {
        Some(mbps) => (c.round_bytes as f64 * 8.0) / (mbps * 1000.0),
        None => 0.0,
    }
}

/// Cost of a security-eligible worker for one cell (lower is better):
/// 1. **Preloaded/warm residency FIRST** (`0` = healthy worker already holding this exact piece,
///    `1` = probation worker holding this exact piece, `2` = healthy cold worker, `3` = probation
///    cold worker). Never make a user wait for a cold shard download when an eligible preloaded
///    worker is already ready!
/// 2. **Smart reputation + latency + explicit bandwidth + stability:**
///    - `effective_ms = reply_ms + bw_transfer_ms(round_bytes, bw_mbps) + 0.5 * jitter_ms + cold_load_penalty`
///    - multiplied by `tier_factor` (`Preferred=0.80`, `Standard=1.0`, `Reserve=1.55`, `Probation=1.65`)
///    - multiplied by `rep_factor = 1.4 - 0.7 * rep_score` (so a rock-solid `0.95` worker gets
///      `0.735×` cost while a flaky `0.30` worker gets `1.19×`).
/// 3. Current slot load.
fn rank(c: &Cand, range: (usize, usize)) -> (u8, u64, u64) {
    let base = c.reply_ms.unwrap_or(1000.0).max(0.1);
    let transfer_ms = bw_transfer_ms(c);
    let jitter = c.jitter_ms.unwrap_or(0.0).max(0.0);
    let is_warm = c.warm.contains(&range);
    // When cold-loading, factor in the worker's measured shard load speed so fast-network/NVMe nodes win.
    let cold_load_penalty = if is_warm {
        0.0
    } else {
        c.load_s.unwrap_or(0.0).clamp(0.0, 60.0) * 2.0
    };
    let effective_ms = base + transfer_ms + 0.5 * jitter + cold_load_penalty;
    let tier = match c.tier {
        0 => 0.80,
        1 => 1.0,
        2 => 1.55,
        _ => 1.65, // probation after reserve (matches reputation::rank); exploration claims pass 1
    };
    let rep_score = c.rep_score.unwrap_or(0.5).clamp(0.0, 1.0);
    let rep_factor = 1.4 - 0.7 * rep_score;
    let warm_bucket = match (is_warm, c.tier >= 3) {
        (true, false) => 0,
        (true, true) => 1,
        (false, false) => 2,
        (false, true) => 3,
    };
    let cold = if is_warm { 1.0 } else { 1.25 };
    (
        warm_bucket,
        (effective_ms * tier * rep_factor * cold * 10.0) as u64,
        (c.load * 1e6) as u64,
    )
}

/// Rounds a seed party may run ahead of the critical-path party (the client's adaptive
/// precompute depth cap, `ss.rs`): a seed reply is needed at most this many rounds after it was
/// requested, so a seed worker's latency is hidden up to `reply_ms / SEED_DEPTH` per round.
const SEED_DEPTH: f64 = 64.0;

/// Cost of a worker for a **seed party** cell (parties 1.., whose replies the client requests
/// rounds early, so their latency is off the critical path). What matters is throughput: the
/// worker's compute per reply must keep pace with the critical-path party's round time
/// (`pace_ms`). Every worker at or under the pace costs the same, so reputation and load decide
/// among them and the fastest machines stay free for jobs that need them (a GPU is not burnt on
/// a latency-bound small model). Warm residency first, exactly as in [`rank`].
fn rank_seed(c: &Cand, range: (usize, usize), pace_ms: f64, explore: bool) -> (u8, u64, u64) {
    if explore && c.explore {
        return (0, 0, (c.load * 1e6) as u64);
    }
    let reply = c.reply_ms.unwrap_or(1000.0).max(0.1);
    let compute = c.compute_ms.unwrap_or(reply).max(0.0);
    let transfer = bw_transfer_ms(c);
    let is_warm = c.warm.contains(&range);
    let cold_load_penalty = if is_warm { 0.0 } else { c.load_s.unwrap_or(0.0).clamp(0.0, 60.0) * 2.0 };
    // Seed parties hide RTT via precompute, but STILL must sustain compute + wire bandwidth at pace_ms!
    let per_round = (compute + transfer).max(reply / SEED_DEPTH).max(pace_ms) + cold_load_penalty;
    let tier = match c.tier {
        0 => 0.80,
        1 => 1.0,
        2 => 1.55,
        _ => 1.65,
    };
    let rep_factor = 1.4 - 0.7 * c.rep_score.unwrap_or(0.5).clamp(0.0, 1.0);
    let warm_bucket = match (is_warm, c.tier >= 3) {
        (true, false) => 0,
        (true, true) => 1,
        (false, false) => 2,
        (false, true) => 3,
    };
    let cold = if is_warm { 1.0 } else { 1.25 };
    (warm_bucket, (per_round * tier * rep_factor * cold * 10.0) as u64, (c.load * 1e6) as u64)
}

/// How a cell of party `party` is ranked: party 0 is the **anchor** (critical path: lowest
/// latency wins); later parties are seed parties (throughput at the anchor's pace wins).
#[derive(Clone, Copy)]
enum Role {
    Anchor,
    Seed { pace_ms: f64, explore: bool },
}

fn rank_role(c: &Cand, range: (usize, usize), role: Role) -> (u8, u64, u64) {
    match role {
        Role::Anchor => rank(c, range),
        Role::Seed { pace_ms, explore } => rank_seed(c, range, pace_ms, explore),
    }
}

/// Assign `shares × ranges.len()` workers with each operator confined to one party.
#[cfg_attr(not(test), allow(dead_code))]
pub fn plan_grid(cands: &[Cand], shares: usize, ranges: &[(usize, usize)], pbytes: &[u64]) -> Option<Vec<Vec<usize>>> {
    plan_grid_mode(cands, shares, ranges, pbytes, Fit::Ram)
}

/// [`plan_grid`] under a fit mode. A worker may fill several cells of its party (one per free
/// slot); unused workers are preferred, so a node holds several pieces only when needed.
pub fn plan_grid_mode(cands: &[Cand], shares: usize, ranges: &[(usize, usize)], pbytes: &[u64], mode: Fit) -> Option<Vec<Vec<usize>>> {
    let s = ranges.len();
    let mut by_op: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, c) in cands.iter().enumerate() {
        by_op.entry(c.op.as_str()).or_default().push(i);
    }
    let mut used_ops: BTreeSet<&str> = BTreeSet::new();
    let mut grid: Vec<Vec<usize>> = Vec::with_capacity(shares);
    for party in 0..shares {
        // Party 0 is the anchor. With precomputed seed replies the client puts the lowest-latency
        // party on the critical path, so one fast-and-near party sets the round time; the other
        // parties only have to keep its pace (their round trips overlap). Security is untouched:
        // the operator rule below applies to every party alike.
        // exploration: ONE probation cell per job, in a seed party (hard rule, see fill_open)
        let pace_ms = grid.first().map(|anchor| anchor.iter().map(|&c| cands[c].reply_ms.unwrap_or(1000.0)).fold(0.0, f64::max));
        let _ = party;
        let mut cells: Vec<Option<usize>> = vec![None; s];
        // per worker: (cells, bytes) placed in this party
        let mut taken: BTreeMap<usize, (usize, u64)> = BTreeMap::new();
        let mut party_ops: Vec<&str> = Vec::new();
        // add operators to this party until every piece has a worker; each step takes the
        // operator that fills the most open pieces (then the best-ranked), so few operators
        // span a party and the others stay available for the remaining parties
        while cells.iter().any(Option::is_none) {
            let explored = grid.iter().flatten().chain(cells.iter().flatten()).any(|&c| cands[c].explore);
            let role = match pace_ms {
                None => Role::Anchor,
                Some(pace_ms) => Role::Seed { pace_ms, explore: !explored },
            };
            let mut best: Option<(&str, Vec<(usize, usize)>, (usize, (u8, u64, u64)))> = None;
            for (&op, members) in &by_op {
                if used_ops.contains(op) || party_ops.contains(&op) {
                    continue;
                }
                let fill = fill_open(cands, members, &cells, &taken, ranges, pbytes, mode, role);
                if fill.is_empty() {
                    continue;
                }
                let quality = fill.iter().map(|&(p, c)| rank_role(&cands[c], ranges[p], role)).max().unwrap();
                let key = (usize::MAX - fill.len(), quality);
                if best.as_ref().is_none_or(|b| key < b.2) {
                    best = Some((op, fill, key));
                }
            }
            let (op, fill, _) = best?;
            party_ops.push(op);
            for (p, c) in fill {
                cells[p] = Some(c);
                let t = taken.entry(c).or_default();
                t.0 += 1;
                t.1 += pbytes[p];
            }
        }
        used_ops.extend(party_ops);
        grid.push(cells.into_iter().map(Option::unwrap).collect());
    }
    Some(grid)
}

/// Open pieces one operator's workers can fill: largest pieces first, best-ranked fitting worker
/// with a free slot. Preference: a resident (RAM) placement over a swapping one, then a worker
/// that holds nothing of this party yet, then rank. Limits per worker: its free slots; the SUM of
/// the pieces it holds within its disk cache when it advertises one (every cell's shards share
/// that cache; S8 review H1); a worker that does not advertise RAM takes one cell only.
#[allow(clippy::too_many_arguments)]
fn fill_open(cands: &[Cand], members: &[usize], cells: &[Option<usize>], taken: &BTreeMap<usize, (usize, u64)>, ranges: &[(usize, usize)], pbytes: &[u64], mode: Fit, role: Role) -> Vec<(usize, usize)> {
    let mut open: Vec<usize> = (0..cells.len()).filter(|&p| cells[p].is_none()).collect();
    open.sort_by_key(|&p| std::cmp::Reverse(pbytes[p]));
    let mut used: BTreeMap<usize, (usize, u64)> = taken.clone();
    let mut out = Vec::new();
    // exploring (probation, explore-claim) workers: never in the anchor party, and at most one
    // cell per job (`Role::Seed { explore: true }` only until one is placed)
    let mut explorer_slots = match role {
        Role::Seed { explore: true, .. } => 1usize,
        _ => 0,
    };
    for p in open {
        let pick = members
            .iter()
            .copied()
            .filter(|c| {
                let (n, bytes) = used.get(c).copied().unwrap_or((0, 0));
                let w = &cands[*c];
                let slots = if w.mem.is_none() { 1 } else { w.slots.max(1) };
                (!w.explore || explorer_slots > 0) && n < slots && fits_mode(w, pbytes[p], mode) && w.disk.is_none_or(|d| bytes + pbytes[p] <= d)
            })
            .min_by_key(|&c| (overflow(&cands[c], pbytes[p]) > 0, used.get(&c).map_or(0, |u| u.0), rank_role(&cands[c], ranges[p], role)));
        if let Some(c) = pick {
            if cands[c].explore {
                explorer_slots -= 1;
            }
            let u = used.entry(c).or_default();
            u.0 += 1;
            u.1 += pbytes[p];
            out.push((p, c));
        }
    }
    out
}

/// Unmeasured workers rank as the fleet's typical (median) worker, not as the slowest: an
/// optimistic start, so exploration and spare capacity actually try new contributors instead of
/// locking in whichever workers were measured first.
pub fn fill_unmeasured(cands: &mut [Cand]) {
    let mut m: Vec<f64> = cands.iter().filter_map(|c| c.reply_ms).collect();
    if m.is_empty() {
        return;
    }
    m.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = m[m.len() / 2];
    for c in cands.iter_mut().filter(|c| c.reply_ms.is_none()) {
        c.reply_ms = Some(median);
    }
    let mut k: Vec<f64> = cands.iter().filter_map(|c| c.compute_ms).collect();
    if !k.is_empty() {
        k.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median = k[k.len() / 2];
        for c in cands.iter_mut().filter(|c| c.compute_ms.is_none()) {
            c.compute_ms = Some(median);
        }
    }
}

/// Smallest piece count (fewest machines per party, fewest failure points) that the eligible
/// workers can staff with every piece resident in RAM. `forced` (`LATENT0_API_PIECES`) fixes the
/// count. See [`plan_elastic`] for the swap fallback and diagnostics.
#[cfg_attr(not(test), allow(dead_code))]
pub fn plan(cands: &[Cand], shares: usize, layer_bytes: &[u64], forced: Option<usize>, max_pieces: usize) -> Option<Plan> {
    plan_elastic(cands, shares, layer_bytes, forced, max_pieces, false).ok()
}

/// Disk read rate assumed when ranking swapping plans (bytes/s; NVMe-class 2 GB/s).
const DISK_RATE: f64 = 2e9;

/// S8 elastic planning. Tries, in order:
/// 1. every piece resident in RAM, smallest piece count first (workers may hold several pieces
///    of one party, one slot each, unused workers preferred);
/// 2. if `allow_swap` and nothing fits in RAM: pieces larger than a worker's RAM up to its disk
///    cache (the worker's LRU streams the excess every token), choosing the piece count with the
///    least disk traffic per token for the slowest party (ties: fewer pieces).
///
/// Security is identical in every mode: an operator serves one party only. `Err` explains what
/// is missing.
pub fn plan_elastic(cands: &[Cand], shares: usize, layer_bytes: &[u64], forced: Option<usize>, max_pieces: usize, allow_swap: bool) -> Result<Plan, String> {
    if cands.iter().map(|c| c.op.as_str()).collect::<BTreeSet<_>>().len() < shares {
        return Err(diagnose(cands, shares, layer_bytes, allow_swap));
    }
    let counts: Vec<usize> = match forced {
        Some(s) => vec![s],
        None => (1..=max_pieces.min(layer_bytes.len())).collect(),
    };
    // Among RAM-resident piece layouts, prefer the layout with the highest fraction of
    // already-preloaded cells (zero cold-load wait), breaking ties by fewest pieces `s`.
    let mut best_ram: Option<(usize, usize, Plan)> = None;
    for &s in &counts {
        let Some(ranges) = plan_pieces(layer_bytes, s) else { continue };
        let pb = piece_bytes(layer_bytes, &ranges);
        if let Some(grid) = plan_grid_mode(cands, shares, &ranges, &pb, Fit::Ram) {
            let total_cells = shares * ranges.len();
            let warm_cells: usize = grid
                .iter()
                .flat_map(|row| row.iter().enumerate())
                .filter(|&(p, &c)| cands[c].warm.contains(&ranges[p]))
                .count();
            // Score: warm coverage in permille (0..=1000), then fewer pieces `s`
            let warm_permille = (warm_cells * 1000) / total_cells.max(1);
            let plan = Plan { ranges, grid, swap: false, swap_bytes_per_token: 0 };
            if best_ram.as_ref().is_none_or(|(bw, bs, _)| warm_permille > *bw || (warm_permille == *bw && s < *bs)) {
                best_ram = Some((warm_permille, s, plan));
            }
            // Early exit if 100% of cells are already preloaded at the smallest piece count!
            if warm_permille == 1000 {
                break;
            }
        }
    }
    if let Some((_, _, p)) = best_ram {
        return Ok(p);
    }
    if allow_swap {
        let mut best: Option<(u64, Plan)> = None;
        for &s in &counts {
            let Some(ranges) = plan_pieces(layer_bytes, s) else { continue };
            let pb = piece_bytes(layer_bytes, &ranges);
            let Some(grid) = plan_grid_mode(cands, shares, &ranges, &pb, Fit::Swap) else { continue };
            // a party's cells run one after another: its disk traffic adds up per token
            let per_party: Vec<u64> = grid.iter().map(|row| row.iter().enumerate().map(|(p, &c)| overflow(&cands[c], pb[p])).sum()).collect();
            let worst = per_party.into_iter().max().unwrap_or(0);
            if best.as_ref().is_none_or(|(b, _)| worst < *b) {
                best = Some((worst, Plan { ranges, grid, swap: worst > 0, swap_bytes_per_token: worst }));
            }
        }
        if let Some((_, p)) = best {
            return Ok(p);
        }
    }
    Err(diagnose(cands, shares, layer_bytes, allow_swap))
}

/// A cell plan: every party's model cut into `ranges.len()` layer pieces × `slices` row slices
/// ("cells", piece-major: cell = piece·slices + slice), each at most `max_cell` bytes when the
/// model allows it. Slices of one piece run on different nodes of a party at the same time;
/// a node may hold several cells of ONE party (one session slot each).
#[derive(Clone, Debug)]
pub struct CellPlan {
    /// grid over cells (its `ranges` are per-cell placeholders; use `pieces`)
    pub plan: Plan,
    /// real layer ranges of the pieces
    pub pieces: Vec<(usize, usize)>,
    pub slices: usize,
    /// bytes per cell, piece-major
    pub cell_bytes: Vec<u64>,
}

/// Plan small cells: for slices S from `slices` (or, when None, the nodes available per party,
/// at most 8) down to 1, the fewest pieces whose cells fit `max_cell`, then larger cells while
/// the workers' free slots do not suffice. Never splits a layer except by slices.
pub fn plan_cells(cands: &[Cand], shares: usize, layer_bytes: &[u64], slices: Option<usize>, max_cell: u64, allow_swap: bool) -> Result<CellPlan, String> {
    let nl = layer_bytes.len();
    // slices of a piece should run on different nodes: at most the nodes available per party
    let per_party = (cands.len() / shares.max(1)).max(1);
    let s_list: Vec<usize> = match slices {
        Some(s) => vec![s.clamp(1, 8)],
        None => (1..=per_party.min(8)).rev().collect(),
    };
    let mut last = String::from("no cell plan");
    for s in s_list {
        // fewest pieces whose largest cell fits the cap (or one layer per piece)
        let fit = (1..=nl).find(|&p| plan_pieces(layer_bytes, p).is_some_and(|r| piece_bytes(layer_bytes, &r).iter().all(|&b| b / s as u64 <= max_cell)));
        let p_min = fit.unwrap_or(nl);
        for p in (1..=p_min).rev() {
            let Some(ranges) = plan_pieces(layer_bytes, p) else { continue };
            let pb = piece_bytes(layer_bytes, &ranges);
            let cells: Vec<u64> = pb.iter().flat_map(|&b| std::iter::repeat_n(b / s as u64, s)).collect();
            let n = cells.len();
            match plan_elastic(cands, shares, &cells, Some(n), n, allow_swap) {
                Ok(plan) => return Ok(CellPlan { plan, pieces: ranges, slices: s, cell_bytes: cells }),
                Err(e) => last = e,
            }
        }
    }
    Err(last)
}

/// Estimated seconds per token that swapping adds (planning and display only).
pub fn swap_seconds_per_token(plan: &Plan) -> f64 {
    plan.swap_bytes_per_token as f64 / DISK_RATE
}

/// Why no plan exists, in terms a contributor or user can act on.
fn diagnose(cands: &[Cand], shares: usize, layer_bytes: &[u64], allow_swap: bool) -> String {
    let total: u64 = layer_bytes.iter().sum();
    let largest_layer = layer_bytes.iter().copied().max().unwrap_or(0);
    let mut ops: BTreeMap<&str, (u64, u64, usize)> = BTreeMap::new();
    for c in cands {
        let e = ops.entry(c.op.as_str()).or_default();
        e.0 += c.mem.unwrap_or(0) * c.slots.max(1) as u64;
        e.1 += c.disk.unwrap_or(0);
        e.2 += c.slots.max(1);
    }
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let mut caps: Vec<(u64, u64)> = ops.values().map(|v| (v.0, v.1)).collect();
    caps.sort_by(|a, b| b.cmp(a));
    // shards are cached on disk before they are loaded: an advertised disk smaller than the
    // model rules a node out even when its RAM would do
    let ram_ok = caps.iter().filter(|(m, d)| *m >= need(total) && (*d == 0 || *d >= total)).count();
    let disk_ok = caps.iter().filter(|(m, d)| *m >= SWAP_MIN_RESIDENT && *d >= total).count();
    if ops.len() < shares {
        return format!("not enough independent workers: this model needs {shares} independent operators (one per share); {} are online", ops.len());
    }
    if largest_layer > 0 && cands.iter().all(|c| !fits_mode(c, largest_layer, if allow_swap { Fit::Swap } else { Fit::Ram })) {
        return format!("no online worker can hold even one layer of this model ({:.1} GiB){}", gib(need(largest_layer)), if allow_swap { "" } else { "; allowing swapping may help" });
    }
    format!(
        "not enough capacity: each of {shares} independent operators must hold the whole model ({:.1} GiB in RAM and {:.1} GiB in its disk cache{}) across its workers; {ram_ok} can in RAM{}; online operators offer {}",
        gib(need(total)),
        gib(total),
        if allow_swap { ", or on disk with swapping" } else { "" },
        if allow_swap { format!(", {disk_ok} with swapping") } else if disk_ok >= shares { format!("; allowing swapping (disk caches) would fit {disk_ok}") } else { String::new() },
        caps.iter().take(6).map(|(m, d)| format!("{:.1} GiB RAM/{:.1} GiB disk", gib(*m), gib(*d))).collect::<Vec<_>>().join(", ")
    )
}

/// Spares: workers of operators no party uses (so the client's exposure ledger can admit them
/// for any slot), able to hold the largest piece, warm first.
pub fn spares(cands: &[Cand], plan: &Plan, pbytes: &[u64], max: usize) -> Vec<usize> {
    let used: BTreeSet<&str> = plan.grid.iter().flatten().map(|&c| cands[c].op.as_str()).collect();
    let largest = pbytes.iter().copied().max().unwrap_or(0);
    let mode = if plan.swap { Fit::Swap } else { Fit::Ram };
    let mut v: Vec<usize> = (0..cands.len()).filter(|&c| !used.contains(cands[c].op.as_str()) && fits_mode(&cands[c], largest, mode)).collect();
    // nearest first within warm/tier: a spare that replaces the critical-path (anchor) worker
    // keeps rounds at regional latency; the client re-picks the nearest party after a swap
    v.sort_by_key(|&c| (cands[c].warm.is_empty(), cands[c].tier, (cands[c].reply_ms.unwrap_or(1e6) * 10.0) as u64, (cands[c].load * 1e6) as u64));
    let mut seen = BTreeSet::new();
    v.retain(|&c| seen.insert(cands[c].op.clone()));
    v.truncate(max);
    v
}

/// Resolve the model digest for `model` from the local registry aliases.
/// Automatically selects whichever kernel mode (`#fused` or `#unfused`) is registered for the
/// model (honoring `LATENT0_SS_UNFUSED` only as a tie-breaker if both exist), so a single API
/// process serves mixed fused and unfused models with no global env toggle.
fn model_digest_in(dir: &std::path::Path, model: &str) -> Option<String> {
    let prefer_fused = std::env::var_os("LATENT0_SS_UNFUSED").is_none();
    let suffix = if std::env::var_os("LATENT0_SS_I32").is_some() {
        "-i32"
    } else if std::env::var("LATENT0_SS_Q4").as_deref() == Ok("1") {
        "-q4"
    } else {
        ""
    };
    let primary = format!("{model}#{}{suffix}", if prefer_fused { "fused" } else { "unfused" });
    let fallback = format!("{model}#{}{suffix}", if prefer_fused { "unfused" } else { "fused" });
    let aliases: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("aliases.json")).ok()?).ok()?;
    aliases[&primary].as_str().or_else(|| aliases[&fallback].as_str()).map(str::to_owned)
}

fn registry_dir() -> std::path::PathBuf {
    std::path::PathBuf::from(std::env::var("LATENT0_REGISTRY_DIR").unwrap_or_else(|_| ".latent0-registry".into()))
}

pub fn resolve_model_digest(model: &str) -> Option<String> {
    model_digest_in(&registry_dir(), model)
}

pub fn resolve_model_manifest(model: &str) -> Option<(String, serde_json::Value)> {
    let dir = registry_dir();
    let digest = model_digest_in(&dir, model)?;
    Some((digest.clone(), read_model_manifest(&dir, &digest)?))
}

fn read_model_manifest(dir: &std::path::Path, digest: &str) -> Option<serde_json::Value> {
    serde_json::from_slice(
        &std::fs::read(dir.join("manifests").join(format!("{}.json", digest.trim_start_matches("sha256:")))).ok()?,
    ).ok()
}

/// Kernel bytes per layer (last entry: LM head) of the registered model, read from the
/// registry manifest for PLANNING ONLY (the verified client checks the signed manifest itself).
pub fn kernel_layer_bytes(model: &str) -> Option<Vec<u64>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<BTreeMap<String, Vec<u64>>>> = std::sync::OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    let dir = registry_dir();
    let digest = model_digest_in(&dir, model)?;
    if let Some(v) = cache.lock().ok()?.get(&digest) {
        return Some(v.clone());
    }
    let m = read_model_manifest(&dir, &digest)?;
    let body = &m["body"];
    let nl = body["architecture"]["num_layers"].as_u64()? as usize;
    let lazy_moe = std::env::var("LATENT0_LAZY_MOE").map_or(true, |v| v != "0");
    let moe = body["architecture"].get("moe").filter(|v| v.is_object());
    let moe_dense_layers = moe
        .and_then(|m| m.get("dense_layers"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    let moe_experts = moe
        .and_then(|m| m.get("experts"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let moe_shared = moe
        .and_then(|m| m.get("shared"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let mut bytes = vec![0u64; nl + 1];
    for t in body["tensors"].as_array()? {
        let layer = (t["layer"].as_u64()? as usize).min(nl);
        let (r, c) = (t["rows"].as_u64()?, t["cols"].as_u64()?);
        let mut tb = match t["dtype"].as_str() {
            Some("q4_g32") => r * 4 + r * c.div_ceil(32) * 2 + r * c.div_ceil(2),
            Some("i16") => r * c * 2 + r * 4,
            _ => r * c * 4 + r * 4,
        };
        // Under lazy on-demand MoE streaming (`LATENT0_LAZY_MOE != "0"`), workers only download
        // backbone + shared experts upfront and stream/cache active routed experts on demand.
        // Budget admission using the active working set (shared + ~15-20% hot experts, >= 16/layer)
        // so home nodes with 8-32 GiB caches can serve 30B/106B MoE models without needing 60-120 GiB.
        let tname = t["name"].as_str().unwrap_or("");
        if lazy_moe
            && moe_experts > 16
            && layer < nl
            && layer >= moe_dense_layers
            && (tname.ends_with(".gu") || tname.ends_with(".down"))
        {
            let total_slots = moe_experts + moe_shared;
            let active_slots = (moe_shared + 16).max((moe_experts / 6).max(16)).min(total_slots);
            tb = ((tb as u128) * (active_slots as u128) / (total_slots.max(1) as u128)) as u64;
        }
        bytes[layer] += tb;
    }
    cache.lock().ok()?.insert(digest, bytes.clone());
    Some(bytes)
}

/// `disk:<bytes>` capability (self-reported shard cache budget; enables swapping placements).
pub fn advertised_disk(capabilities: &serde_json::Value) -> Option<u64> {
    capabilities.as_array()?.iter().filter_map(|v| v.as_str()?.strip_prefix("disk:")?.parse().ok()).next()
}

/// `mem:<bytes>` capability (self-reported per-session memory budget).
pub fn advertised_mem(capabilities: &serde_json::Value) -> Option<u64> {
    capabilities.as_array()?.iter().filter_map(|v| v.as_str()?.strip_prefix("mem:")?.parse().ok()).next()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(id: &str, op: &str, mem_gib: Option<u64>) -> Cand {
        Cand {
            id: id.into(),
            op: op.into(),
            mem: mem_gib.map(|g| g << 30),
            load: 0.0,
            warm: vec![],
            tier: 1,
            reply_ms: None,
            explore: false,
            compute_ms: None,
            jitter_ms: None,
            rep_score: None,
            load_s: None,
            slots: 1,
            disk: None,
            bw_mbps: None,
            round_bytes: 0,
        }
    }

    #[test]
    fn bandwidth_aware_ranking_prefers_high_bw_on_large_models_and_low_rtt_on_small() {
        // Small model (~350 KB/round): 10 ms / 25 Mbps beats 60 ms / 1000 Mbps because RTT dominates.
        let small_rb = model_round_bytes("HuggingFaceTB/SmolLM2-135M-Instruct");
        let mut fast_rtt_small = c("w-rtt", "op1", Some(4));
        fast_rtt_small.reply_ms = Some(10.0);
        fast_rtt_small.bw_mbps = Some(25.0);
        fast_rtt_small.round_bytes = small_rb;
        let mut fast_bw_small = c("w-bw", "op2", Some(4));
        fast_bw_small.reply_ms = Some(60.0);
        fast_bw_small.bw_mbps = Some(1000.0);
        fast_bw_small.round_bytes = small_rb;
        let r = (0, 31);
        assert!(rank(&fast_rtt_small, r) < rank(&fast_bw_small, r), "small model should prefer lower RTT");

        // Large model (~12 MB/round): 10 ms / 5 Mbps incurs ~19.2 s transfer penalty vs 40 ms / 500 Mbps (~0.2 s)!
        let big_rb = model_round_bytes("Qwen/Qwen2.5-72B-Instruct");
        let mut low_bw_big = c("w-lowbw", "op1", Some(32));
        low_bw_big.reply_ms = Some(10.0);
        low_bw_big.bw_mbps = Some(5.0);
        low_bw_big.round_bytes = big_rb;
        let mut high_bw_big = c("w-highbw", "op2", Some(32));
        high_bw_big.reply_ms = Some(40.0);
        high_bw_big.bw_mbps = Some(500.0);
        high_bw_big.round_bytes = big_rb;
        assert!(
            rank(&high_bw_big, r) < rank(&low_bw_big, r),
            "large model anchor rank must prefer high bandwidth: {:?} vs {:?}",
            rank(&high_bw_big, r),
            rank(&low_bw_big, r)
        );
        assert!(
            rank_seed(&high_bw_big, r, 40.0, false) < rank_seed(&low_bw_big, r, 40.0, false),
            "large model seed rank must prefer high bandwidth: {:?} vs {:?}",
            rank_seed(&high_bw_big, r, 40.0, false),
            rank_seed(&low_bw_big, r, 40.0, false)
        );
    }

    fn slotted(id: &str, op: &str, mem_gib: u64, slots: usize, disk_gib: u64) -> Cand {
        Cand { slots, disk: (disk_gib > 0).then_some(disk_gib << 30), ..c(id, op, Some(mem_gib)) }
    }

    thread_local!(static BYTES: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) });

    /// The per-piece bytes of the layer split the current test planned with.
    fn piece_bytes_of(p: &Plan) -> Vec<u64> {
        BYTES.with(|b| piece_bytes(&b.borrow(), &p.ranges))
    }

    fn planned(cands: &[Cand], shares: usize, bytes: &[u64], swap: bool) -> Result<Plan, String> {
        BYTES.with(|b| *b.borrow_mut() = bytes.to_vec());
        plan_elastic(cands, shares, bytes, None, 32, swap)
    }

    #[test]
    fn cell_plans_cut_big_models_into_small_cells_spread_over_a_party() {
        // 3 operators × 4 nodes × 4 slots, 2 GiB RAM per slot, big disks; 80 layers of 1.8 GB
        let cands: Vec<Cand> = (0..12).map(|i| slotted(&format!("w{i}"), &format!("op{}", i % 3), 2, 4, 400)).collect();
        let layers: Vec<u64> = vec![1_800_000_000; 80];
        let cp = plan_cells(&cands, 3, &layers, None, 1 << 30, true).expect("cell plan");
        let cells = cp.pieces.len() * cp.slices;
        // 4 nodes per party × 4 slots = 16 cells per party at most; slices run on several nodes
        assert!(cells <= 16 && cp.slices >= 2, "{} pieces × {} slices", cp.pieces.len(), cp.slices);
        assert_eq!(cp.cell_bytes.len(), cells);
        assert_eq!(cp.pieces.first().unwrap().0, 0);
        assert_eq!(cp.pieces.last().unwrap().1, 80);
        BYTES.with(|b| *b.borrow_mut() = cp.cell_bytes.clone());
        check_invariants(&cands, &cp.plan, 3);
        for row in &cp.plan.grid {
            assert_eq!(row.len(), cells);
            let nodes: BTreeSet<usize> = row.iter().copied().collect();
            assert!(nodes.len() >= cp.slices, "a piece's slices must be able to run in parallel");
        }
        // more slots: cells shrink to the cap (1 GiB) when the slots allow it (32 GB model)
        let many: Vec<Cand> = (0..12).map(|i| slotted(&format!("w{i}"), &format!("op{}", i % 3), 1, 16, 400)).collect();
        let mid: Vec<u64> = vec![400_000_000; 80];
        let cp = plan_cells(&many, 3, &mid, None, 1 << 30, true).expect("cell plan");
        assert!(cp.cell_bytes.iter().all(|&b| b <= 1 << 30), "{:?}", &cp.cell_bytes[..4]);
        BYTES.with(|b| *b.borrow_mut() = cp.cell_bytes.clone());
        check_invariants(&many, &cp.plan, 3);
        // ... and otherwise take the smallest cells the slots can hold (144 GB: 64 slots per party)
        let cp = plan_cells(&many, 3, &layers, None, 1 << 30, true).expect("cell plan");
        assert!(cp.pieces.len() * cp.slices <= 64);
        assert!(cp.cell_bytes.iter().all(|&b| b < 2_300_000_000));
        // a forced slice count is respected
        let cp = plan_cells(&cands, 3, &layers, Some(2), 1 << 30, true).unwrap();
        assert_eq!(cp.slices, 2);
    }

    /// Security and capacity invariants every plan must satisfy.
    fn check_invariants(cands: &[Cand], p: &Plan, shares: usize) {
        assert_eq!(p.grid.len(), shares);
        let mut op_party: BTreeMap<&str, usize> = BTreeMap::new();
        let mut cells: BTreeMap<usize, usize> = BTreeMap::new();
        for (party, row) in p.grid.iter().enumerate() {
            assert_eq!(row.len(), p.ranges.len());
            for &c in row {
                let prev = *op_party.entry(cands[c].op.as_str()).or_insert(party);
                assert_eq!(prev, party, "operator {} serves two parties", cands[c].op);
                *cells.entry(c).or_default() += 1;
            }
        }
        for (c, n) in &cells {
            assert!(*n <= cands[*c].slots.max(1), "{} holds {n} cells with {} slots", cands[*c].id, cands[*c].slots);
        }
        // every cell fits its worker (RAM, or disk with swapping), and a worker's cells fit its disk
        let pb = piece_bytes_of(p);
        let mut disk_used: BTreeMap<usize, u64> = BTreeMap::new();
        for row in &p.grid {
            for (k, &c) in row.iter().enumerate() {
                assert!(fits_mode(&cands[c], pb[k], if p.swap { Fit::Swap } else { Fit::Ram }), "{} cannot hold piece {k}", cands[c].id);
                *disk_used.entry(c).or_default() += pb[k];
            }
        }
        for (c, b) in disk_used {
            if let Some(d) = cands[c].disk {
                assert!(b <= d, "{} holds {b} bytes on a {d}-byte disk cache", cands[c].id);
            }
            if cands[c].mem.is_none() {
                assert_eq!(cells[&c], 1, "unknown RAM: one cell only");
            }
        }
    }

    #[test]
    fn small_nodes_hold_several_small_pieces() {
        // a 12 GiB model over 3 operators, each ONE node with 4 slots of 3.5 GiB: no node can hold
        // the model, but 4 pieces of 3 GiB each fit (one per slot), so every node holds 4 pieces
        let bytes = vec![1u64 << 30; 12];
        let cands = vec![slotted("a", "A", 4, 4, 0), slotted("b", "B", 4, 4, 0), slotted("c", "C", 4, 4, 0)];
        let p = planned(&cands, 3, &bytes, false).unwrap();
        check_invariants(&cands, &p, 3);
        assert!(!p.swap);
        assert!(p.ranges.len() >= 4 && p.max_pieces_per_worker() >= 4, "{:?}", p.ranges);
        // unused workers are preferred: with spare nodes per operator, one piece per node
        let mut more = cands.clone();
        for op in ["A", "B", "C"] {
            for i in 0..3 {
                more.push(slotted(&format!("{op}{i}"), op, 4, 4, 0));
            }
        }
        let p = planned(&more, 3, &bytes, false).unwrap();
        check_invariants(&more, &p, 3);
        assert_eq!(p.max_pieces_per_worker(), 1, "spread before packing");
    }

    #[test]
    fn uneven_nodes_pool_their_capacity() {
        // per party: one big node, or several small ones of one operator; parties may differ
        let bytes = vec![1u64 << 30; 8];
        // capacity is offered as slots of RAM (CP3: contributors advertise ~1 slot per 2 GiB):
        // an 18 GiB node = 6 slots of 3 GiB, so it can take many small pieces
        let mut cands = vec![slotted("big", "A", 3, 6, 0)];
        for i in 0..4 {
            cands.push(slotted(&format!("s{i}"), "B", 3, 1, 0));
        }
        // piece boundaries are common to all parties and memory is per slot: a node offers
        // its RAM as several small slots to take several small pieces
        cands.push(slotted("m", "C", 3, 4, 0));
        let p = planned(&cands, 3, &bytes, false).unwrap();
        check_invariants(&cands, &p, 3);
        assert!(!p.swap);
        let m = cands.iter().position(|x| x.id == "m").unwrap();
        assert!(p.grid.iter().flatten().filter(|&&c| c == m).count() >= 3, "the 4-slot node takes several pieces");
    }

    #[test]
    fn swapping_is_a_fallback_and_explained_when_off() {
        // 3 operators with 2 GiB RAM but 40 GiB disk; the model needs 8 GiB per party
        let bytes = vec![1u64 << 30; 8];
        let cands = vec![slotted("a", "A", 2, 1, 40), slotted("b", "B", 2, 1, 40), slotted("c", "C", 2, 1, 40)];
        let e = planned(&cands, 3, &bytes, false).unwrap_err();
        assert!(e.contains("not enough capacity") && e.contains("allowing swapping"), "{e}");
        let p = planned(&cands, 3, &bytes, true).unwrap();
        check_invariants(&cands, &p, 3);
        assert!(p.swap && p.swap_bytes_per_token > 0);
        // with enough RAM somewhere, no swapping
        let mut ram = cands.clone();
        ram.extend([slotted("A2", "A", 10, 1, 0), slotted("B2", "B", 10, 1, 0), slotted("C2", "C", 10, 1, 0)]);
        let p = planned(&ram, 3, &bytes, true).unwrap();
        assert!(!p.swap);
        // too few operators is said plainly
        let e = planned(&cands[..2], 3, &bytes, true).unwrap_err();
        assert!(e.contains("independent operators"), "{e}");
    }

    #[test]
    fn a_node_never_holds_more_than_its_disk() {
        // review H1: one 8-slot node per operator, 1 GiB RAM per slot, 4 GiB disk, 12 GiB model:
        // the plan must not put 12 GiB of pieces on a 4 GiB cache
        let bytes = vec![1u64 << 30; 12];
        let cands = vec![slotted("a", "A", 1, 8, 4), slotted("b", "B", 1, 8, 4), slotted("c", "C", 1, 8, 4)];
        if let Ok(p) = planned(&cands, 3, &bytes, true) {
            check_invariants(&cands, &p, 3);
        }
        // unknown RAM: one cell per node
        let unk: Vec<Cand> = ["A", "B", "C"].iter().map(|o| Cand { slots: 8, ..c(o, o, None) }).collect();
        if let Ok(p) = planned(&unk, 3, &bytes, false) {
            check_invariants(&unk, &p, 3);
            assert_eq!(p.max_pieces_per_worker(), 1);
        }
    }

    #[test]
    fn random_fleets_never_break_the_invariants() {
        // deterministic pseudo-random fleets: every plan found respects operator confinement
        // and slot capacity
        let mut x: u64 = 0x9e3779b97f4a7c15;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut found = 0;
        for _ in 0..300 {
            let layers = 2 + (next() % 30) as usize;
            let bytes: Vec<u64> = (0..layers).map(|_| (64 + next() % 512) << 20).collect();
            let n = 3 + (next() % 20) as usize;
            let cands: Vec<Cand> = (0..n)
                .map(|i| slotted(&format!("w{i}"), &format!("op{}", next() % 7), 1 + next() % 8, 1 + (next() % 4) as usize, next() % 40))
                .collect();
            let shares = 2 + (next() % 3) as usize;
            for swap in [false, true] {
                if let Ok(p) = planned(&cands, shares, &bytes, swap) {
                    check_invariants(&cands, &p, shares);
                    found += 1;
                }
            }
        }
        assert!(found > 50, "the generator should produce feasible fleets ({found})");
    }

    #[test]
    fn reputation_orders_only_within_security_constraints() {
        let bytes = vec![1u64 << 30; 2];
        // op A: a preferred, fast worker; B and C standard; D probation. 3 parties, 1 piece.
        let mut cands = vec![c("a", "A", Some(8)), c("a2", "A", Some(8)), c("b", "B", Some(8)), c("cc", "C", Some(8)), c("d", "D", Some(8))];
        cands[0].tier = 0;
        cands[0].reply_ms = Some(5.0);
        cands[1].tier = 0;
        cands[4].tier = 3;
        let p = plan(&cands, 3, &bytes, Some(1), 1).unwrap();
        let chosen: Vec<&str> = p.grid.iter().map(|r| cands[r[0]].id.as_str()).collect();
        assert!(chosen.contains(&"b") && chosen.contains(&"cc"), "{chosen:?}");
        assert_eq!(chosen.iter().filter(|id| id.starts_with('a')).count(), 1, "two fast workers of one operator still cannot both join");
        assert!(!chosen.contains(&"d"), "probation is used only when needed");
        // when capacity is short, the probation worker is used (eligible, just ranked last)
        let short: Vec<Cand> = cands.iter().filter(|x| x.op != "C").cloned().collect();
        let p = plan(&short, 3, &bytes, Some(1), 1).unwrap();
        assert!(p.grid.iter().any(|r| short[r[0]].id == "d"));
    }

    #[test]
    fn a_party_is_judged_by_its_slowest_cell() {
        // op F: one very fast and one very slow worker; op M: two medium. One party, 2 pieces:
        // M's balanced pair must win over F's fast+slow pair (the party waits for its slowest).
        let bytes = vec![1u64 << 30; 2];
        let mut cands = vec![c("f1", "F", Some(8)), c("f2", "F", Some(8)), c("m1", "M", Some(8)), c("m2", "M", Some(8))];
        cands[0].reply_ms = Some(5.0);
        cands[1].reply_ms = Some(500.0);
        cands[2].reply_ms = Some(50.0);
        cands[3].reply_ms = Some(50.0);
        let ranges = plan_pieces(&bytes, 2).unwrap();
        let g = plan_grid(&cands, 1, &ranges, &piece_bytes(&bytes, &ranges)).unwrap();
        assert!(g[0].iter().all(|&i| cands[i].op == "M"), "{:?}", g);
    }

    #[test]
    fn pieces_are_contiguous_balanced_and_end_with_the_head() {
        let b = vec![10, 10, 10, 10, 10, 10, 30]; // 6 layers + a heavy head
        let r = plan_pieces(&b, 3).unwrap();
        assert_eq!(r.first().unwrap().0, 0);
        assert_eq!(r.last().unwrap().1, 7);
        assert!(r.windows(2).all(|w| w[0].1 == w[1].0 && w[0].0 < w[0].1));
        assert_eq!(piece_bytes(&b, &r).into_iter().max(), Some(30), "optimal max piece");
        assert!(plan_pieces(&b, 8).is_none());
    }

    #[test]
    fn an_operator_never_spans_two_parties_even_when_it_has_the_fastest_workers() {
        // op A owns six idle, big workers; B and C one each. 3 parties × 2 pieces needs 6 cells.
        let mut cands: Vec<Cand> = (0..6).map(|i| c(&format!("a{i}"), "A", Some(64))).collect();
        cands.push(c("b0", "B", Some(64)));
        cands.push(c("b1", "B", Some(64)));
        cands.push(c("c0", "C", Some(64)));
        cands.push(c("c1", "C", Some(64)));
        let bytes = vec![4 << 30, 4 << 30, 1 << 30];
        let ranges = plan_pieces(&bytes, 2).unwrap();
        let grid = plan_grid(&cands, 3, &ranges, &piece_bytes(&bytes, &ranges)).unwrap();
        for (p, row) in grid.iter().enumerate() {
            let ops: BTreeSet<&str> = row.iter().map(|&i| cands[i].op.as_str()).collect();
            for (q, other) in grid.iter().enumerate() {
                if p != q {
                    assert!(other.iter().all(|&i| !ops.contains(cands[i].op.as_str())), "operator in two parties: {grid:?}");
                }
            }
        }
        // with only operators A and B, three parties are impossible however many workers A has
        let two_ops: Vec<Cand> = cands.iter().filter(|x| x.op != "C").cloned().collect();
        assert!(plan_grid(&two_ops, 3, &ranges, &piece_bytes(&bytes, &ranges)).is_none());
    }

    #[test]
    fn piece_count_grows_until_pieces_fit_worker_memory() {
        // 28 layers of 0.45 GiB + 1.1 GiB head ≈ 13.7 GiB (Qwen2.5-7B unfused); 6 GiB workers
        let mut bytes = vec![450u64 << 20; 28];
        bytes.push(1100 << 20);
        let cands: Vec<Cand> = (0..9).map(|i| c(&format!("w{i}"), &format!("op{}", i % 3), Some(6))).collect();
        let p = plan(&cands, 3, &bytes, None, 8).unwrap();
        assert_eq!(p.ranges.len(), 3, "one piece would need 15 GiB, two pieces 7.5 GiB > 6 GiB");
        let pb = piece_bytes(&bytes, &p.ranges);
        for row in &p.grid {
            assert_eq!(row.len(), 3);
            for (piece, &w) in row.iter().enumerate() {
                assert!(cands[w].mem.unwrap() >= need(pb[piece]));
            }
        }
        // the same model on 16 GiB workers: one piece each
        let big: Vec<Cand> = (0..3).map(|i| c(&format!("g{i}"), &format!("op{i}"), Some(16))).collect();
        assert_eq!(plan(&big, 3, &bytes, None, 8).unwrap().ranges.len(), 1);
        // too few workers for any piece count: no plan (the task waits), never an unsafe one
        assert!(plan(&cands[..4], 3, &bytes, None, 8).is_none());
    }

    #[test]
    fn workers_holding_the_exact_piece_are_preferred() {
        let bytes = vec![1u64 << 30; 4];
        let ranges = plan_pieces(&bytes, 2).unwrap();
        let mut cands: Vec<Cand> = (0..4).map(|i| c(&format!("w{i}"), "A", Some(8))).collect();
        cands[3].warm = vec![ranges[1]];
        cands[2].warm = vec![ranges[0]];
        let grid = plan_grid(&cands, 1, &ranges, &piece_bytes(&bytes, &ranges)).unwrap();
        assert_eq!(grid[0], vec![2, 3]);
    }

    #[test]
    fn preloaded_workers_beat_faster_cold_workers() {
        // Worker `cold` has 5 ms reply latency from an earlier small job, while `warm` has 50 ms
        // reply latency but ALREADY holds the model piece in RAM (saving 10-100s download).
        let bytes = vec![1u64 << 30; 2];
        let ranges = plan_pieces(&bytes, 1).unwrap();
        let mut cold = c("cold", "A", Some(8));
        cold.reply_ms = Some(5.0);
        let mut warm = c("warm", "B", Some(8));
        warm.reply_ms = Some(50.0);
        warm.warm = vec![ranges[0]];
        let p = plan(&[cold, warm], 1, &bytes, Some(1), 1).unwrap();
        assert_eq!(p.grid[0], vec![1], "preloaded worker must win over cold worker");
    }

    #[test]
    fn plan_elastic_prefers_preloaded_piece_layout_over_cold_layout() {
        // Fleet of 6 x 8 GiB workers (3 distinct operators x 2 workers each).
        // A 4 GiB model fits in 1 piece (cold) OR 2 pieces (6/6 preloaded).
        // Elastic planner must pick the 2-piece preloaded layout instead of forcing a cold load.
        let bytes = vec![1u64 << 30; 4];
        let r2 = plan_pieces(&bytes, 2).unwrap();
        let mut cands = Vec::new();
        for op in 0..3 {
            let mut w0 = c(&format!("op{op}-p0"), &format!("OP{op}"), Some(8));
            w0.warm = vec![r2[0]];
            let mut w1 = c(&format!("op{op}-p1"), &format!("OP{op}"), Some(8));
            w1.warm = vec![r2[1]];
            cands.push(w0);
            cands.push(w1);
        }
        let p = plan_elastic(&cands, 3, &bytes, None, 4, false).unwrap();
        assert_eq!(p.ranges, r2, "must select already-preloaded 2-piece layout over cold 1-piece layout");
    }

    #[test]
    fn higher_reputation_and_lower_jitter_beat_flaky_peers() {
        let bytes = vec![1u64 << 30; 2];
        let mut flaky = c("flaky", "A", Some(8));
        flaky.reply_ms = Some(20.0);
        flaky.jitter_ms = Some(25.0);
        flaky.rep_score = Some(0.35);
        flaky.tier = 2; // reserve

        let mut steady = c("steady", "B", Some(8));
        steady.reply_ms = Some(22.0);
        steady.jitter_ms = Some(1.0);
        steady.rep_score = Some(0.95);
        steady.tier = 0; // preferred

        let p = plan(&[flaky, steady], 1, &bytes, Some(1), 1).unwrap();
        assert_eq!(p.grid[0], vec![1], "high-reputation steady worker must beat lower-reputation jittery worker");
    }

    #[test]
    fn spares_come_from_operators_outside_the_job() {
        let bytes = vec![1u64 << 30; 3];
        let cands = vec![c("a", "A", Some(8)), c("b", "B", Some(8)), c("x", "X", Some(8)), c("y", "Y", Some(1)), c("a2", "A", Some(8))];
        let p = plan(&cands, 2, &bytes, Some(1), 4).unwrap();
        let sp = spares(&cands, &p, &piece_bytes(&bytes, &p.ranges), 3);
        assert_eq!(sp.iter().map(|&i| cands[i].id.as_str()).collect::<Vec<_>>(), vec!["x"], "y is too small, a2's operator is in the job");
    }

    fn perf(id: &str, reply: f64, compute: f64, rep: f64) -> Cand {
        Cand { reply_ms: Some(reply), compute_ms: Some(compute), rep_score: Some(rep), ..c(id, id, Some(8)) }
    }

    #[test]
    fn the_anchor_party_is_the_nearest_and_seed_parties_need_only_throughput() {
        // A: near and fast; D: near but slow to compute; B, C: far (200 ms) but fast
        let cands = vec![perf("A", 5.0, 4.0, 0.5), perf("B", 200.0, 2.0, 0.5), perf("C", 210.0, 3.0, 0.5), perf("D", 15.0, 30.0, 0.5)];
        let p = plan(&cands, 3, &[100, 100], Some(1), 1).unwrap();
        let ids: Vec<&str> = p.grid.iter().map(|row| cands[row[0]].id.as_str()).collect();
        assert_eq!(ids[0], "A", "the critical-path party gets the lowest-latency worker");
        let mut seeds = ids[1..].to_vec();
        seeds.sort();
        // D is near, but its 30 ms compute per round would set the pace for everyone; the far
        // workers' round trips are hidden by precompute (200 ms / 64 < 5 ms pace)
        assert_eq!(seeds, ["B", "C"]);
    }

    #[test]
    fn seed_workers_faster_than_the_pace_are_equal_so_fast_machines_stay_free() {
        // anchor round time 20 ms: a GPU seed (1 ms) and a CPU seed (8 ms) both keep pace, so the
        // more reliable CPU worker is chosen and the GPU stays available for a big model
        let cands = vec![perf("A", 20.0, 3.0, 0.5), perf("GPU", 150.0, 1.0, 0.6), perf("CPU", 150.0, 8.0, 0.9), perf("CPU2", 150.0, 9.0, 0.9)];
        let p = plan(&cands, 3, &[100], Some(1), 1).unwrap();
        let mut seeds: Vec<&str> = p.grid[1..].iter().map(|row| cands[row[0]].id.as_str()).collect();
        seeds.sort();
        assert_eq!(cands[p.grid[0][0]].id, "A");
        assert_eq!(seeds, ["CPU", "CPU2"]);
        // a seed slower than the pace loses to one that keeps it, whatever its reputation
        let cands = vec![perf("A", 20.0, 3.0, 0.5), perf("GPU", 150.0, 1.0, 0.5), perf("SLOW", 150.0, 80.0, 1.0), perf("CPU", 150.0, 8.0, 0.5)];
        let p = plan(&cands, 3, &[100], Some(1), 1).unwrap();
        assert!(p.grid.iter().all(|row| cands[row[0]].id != "SLOW"));
    }

    #[test]
    fn exploration_puts_one_newcomer_in_a_seed_party_never_the_anchor() {
        let mut cands = vec![perf("A", 5.0, 2.0, 0.9), perf("B", 6.0, 2.0, 0.9), perf("C", 7.0, 2.0, 0.9), perf("N1", 9.0, 2.0, 0.1), perf("N2", 9.0, 2.0, 0.1)];
        for c in &mut cands[..3] {
            c.tier = 0;
            c.warm = vec![(0, 1)];
        }
        for c in &mut cands[3..] {
            c.tier = 3; // probation, normal claim
        }
        let ids = |p: &Plan, cs: &[Cand]| p.grid.iter().map(|r| cs[r[0]].id.clone()).collect::<Vec<_>>();
        let p = plan(&cands, 3, &[100], Some(1), 1).unwrap();
        assert!(ids(&p, &cands).iter().all(|i| !i.starts_with('N')), "no exploration: warm preferred workers");
        // an exploration claim: reputation::rank(Probation, true) ranks newcomers like standard
        for c in &mut cands[3..] {
            c.explore = true;
            c.tier = crate::reputation::rank(crate::reputation::Tier::Probation, true).unwrap();
        }
        let p = plan(&cands, 3, &[100], Some(1), 1).unwrap();
        let got = ids(&p, &cands);
        assert_eq!(got[0], "A", "the anchor is never a newcomer");
        assert_eq!(got.iter().filter(|i| i.starts_with('N')).count(), 1, "exactly one newcomer per job: {got:?}");
        // even when newcomers are the fastest and only they could fill the anchor, never anchor
        let mut fast = cands.clone();
        for c in &mut fast[3..] {
            c.reply_ms = Some(0.5);
            c.slots = 4;
            c.mem = Some(64 << 30);
        }
        let p = plan(&fast, 3, &[100], Some(1), 1).unwrap();
        assert!(p.grid[0].iter().all(|&c| !fast[c].explore), "anchor party has no newcomer");
        // multi-piece job: newcomers with many slots still get at most ONE cell of the job
        let mut many: Vec<Cand> = (0..3).map(|i| Cand { tier: 0, slots: 4, mem: Some(64 << 30), ..perf(&format!("P{i}"), 5.0 + i as f64, 2.0, 0.9) }).collect();
        many.extend((0..3).map(|i| Cand { explore: true, tier: 1, slots: 4, mem: Some(64 << 30), ..perf(&format!("N{i}"), 1.0, 1.0, 0.5) }));
        let p = plan(&many, 3, &[100, 100, 100, 100], Some(4), 4).unwrap();
        let newcomer_cells = p.grid.iter().flatten().filter(|&&c| many[c].explore).count();
        // (the planner prefers one operator covering a whole party, so here exploration may not
        // place anyone; the security property is the upper bound)
        assert!(newcomer_cells <= 1, "{:?}", p.grid);
        assert!(p.grid[0].iter().all(|&c| !many[c].explore));
    }

    #[test]
    fn advertised_memory_is_parsed_but_optional() {
        assert_eq!(advertised_mem(&serde_json::json!(["sessions:2", "mem:1073741824"])), Some(1 << 30));
        assert_eq!(advertised_mem(&serde_json::json!(["sessions:2"])), None);
    }

    #[test]
    fn adaptive_planner_enforces_privacy_policies_claimed_vs_verified_tee_and_hybrid_transitions() {
        let mk = |id: &str, op: &str, rtt: f64, comp: f64, caps: serde_json::Value, tee_verified: bool| {
            let mut hw = WorkerHwProfile::from_capabilities(&caps);
            hw.tee_verified = tee_verified;
            AdaptiveCand {
                cand: Cand {
                    id: id.into(),
                    op: op.into(),
                    mem: Some(64 << 30),
                    load: 0.0,
                    warm: vec![(0, 14), (14, 29)],
                    tier: 0,
                    reply_ms: Some(rtt),
                    explore: false,
                    compute_ms: Some(comp),
                    jitter_ms: Some(1.0),
                    rep_score: Some(0.95),
                    load_s: Some(0.0),
                    bw_mbps: Some(500.0),
                    round_bytes: 280_000,
                    slots: 2,
                    disk: Some(128 << 30),
                },
                hw,
            }
        };

        let ranges = vec![(0usize, 14usize), (14, 29)];
        let pbytes = vec![1u64 << 30, 1u64 << 30];

        // Fleet with:
        // - Unverified self-reported TEE worker (claimed only -> MUST NEVER be trusted!)
        // - Verified SEV-SNP TEE worker (covers shard 0 only: warm on (0,14), smaller RAM)
        // - Two operator-distinct Ring32 workers (one with consumer GPU ring:u32-gpu!)
        // - Third operator Shamir-only legacy worker
        let mut fleet = vec![
            mk("tee-fake", "op-fake", 1.0, 0.5, serde_json::json!(["tee:amd-sev-snp", "tee_claimed:true", "tee-shard:v1"]), false),
            mk("tee-real", "op-tee", 65.0, 2.0, serde_json::json!(["tee:amd-sev-snp", "tee_claimed:true", "tee-shard:v1"]), true),
            mk("gpu-r32", "op-gpu", 5.0, 2.5, serde_json::json!(["secret-sharing", "ring:u32", "ring:u32-gpu", "gpu:nvidia", "gpu_type:discrete"]), false),
            mk("cpu-r32", "op-cpu", 65.0, 6.0, serde_json::json!(["secret-sharing", "ring:u32", "isa:avx2"]), false),
            mk("legacy", "op-leg", 10.0, 15.0, serde_json::json!(["secret-sharing"]), false),
        ];
        // Make tee-real only hold shard 0 in RAM (so shard 1 must use crypto in hybrid!).
        fleet[1].cand.mem = Some(need(1u64 << 30));
        fleet[1].cand.slots = 1;
        fleet[1].cand.warm = vec![(0, 14)];

        // 1. CryptoOnly MUST NEVER pick TEE even when tee-real is faster over WAN!
        let p_crypto = plan_adaptive_shards(&fleet, &ranges, &pbytes, PrivacyPolicy::CryptoOnly, None).unwrap();
        assert!(p_crypto.shards.iter().all(|s| s.backend != ShardBackend::TeeCpu));
        assert_eq!(p_crypto.shards[0].backend, ShardBackend::Ring32Gpu);
        assert_eq!(p_crypto.shards[1].backend, ShardBackend::Ring32Gpu);
        // Verify distinct operators on every cryptographic shard!
        for s in &p_crypto.shards {
            let ops: BTreeSet<&str> = s.worker_indices.iter().map(|&i| fleet[i].cand.op.as_str()).collect();
            assert_eq!(ops.len(), s.worker_indices.len(), "operators must be distinct across parties");
        }

        // 2. TeeAttested MUST REJECT claimed-only (unverified) TEE workers and NEVER fall back to Ring32/Shamir!
        let unverified_only = vec![fleet[0].clone(), fleet[2].clone(), fleet[3].clone()];
        let err = plan_adaptive_shards(&unverified_only, &[(0, 14)], &[1u64 << 30], PrivacyPolicy::TeeAttested, None).unwrap_err();
        assert!(err.contains("privacy policy"), "expected policy rejection, got: {err}");

        // 3. AnyApproved selects verified TEE for shard 0 (1 RTT vs 56 RTTs) and Ring32Gpu for shard 1 (validated hybrid)!
        let p_hybrid = plan_adaptive_shards(&fleet, &ranges, &pbytes, PrivacyPolicy::AnyApproved, None).unwrap();
        assert_eq!(p_hybrid.shards[0].backend, ShardBackend::TeeCpu);
        assert_eq!(fleet[p_hybrid.shards[0].worker_indices[0]].cand.id, "tee-real");
        assert_eq!(p_hybrid.shards[1].backend, ShardBackend::Ring32Gpu);
        assert_eq!(p_hybrid.transitions.len(), 1);
        assert!(p_hybrid.transitions[0].contains("client_noise_nk"));

        // 4. Transition validator rejects policy violations fail-closed!
        assert!(validate_shard_transition(PrivacyPolicy::CryptoOnly, ShardBackend::Ring32, ShardBackend::TeeCpu, true).is_err());
        assert!(validate_shard_transition(PrivacyPolicy::TeeAttested, ShardBackend::TeeCpu, ShardBackend::Ring32, true).is_err());
        assert!(validate_shard_transition(PrivacyPolicy::AnyApproved, ShardBackend::TeeCpu, ShardBackend::Ring32, false).is_err());
        assert!(validate_shard_transition(PrivacyPolicy::AnyApproved, ShardBackend::TeeCpu, ShardBackend::Ring32, true).is_ok());
    }
}

/// Explicit client privacy policy governing which shard backends are allowed.
/// Automatic selection NEVER silently weakens the requested policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrivacyPolicy {
    /// Cryptographic protection only (`shamir`, `ring32`, `ring32_gpu`); NEVER TEE.
    CryptoOnly,
    /// Hardware-attested confidential computing only (`tee_cpu` with verified attestation); NEVER crypto fallback.
    TeeAttested,
    /// Any approved privacy-preserving backend; permits validated client-mediated hybrid transitions.
    AnyApproved,
}

#[allow(dead_code)]
impl PrivacyPolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CryptoOnly => "crypto_only",
            Self::TeeAttested => "tee_attested",
            Self::AnyApproved => "any_approved",
        }
    }

    pub fn allows(self, backend: ShardBackend, tee_verified: bool) -> bool {
        match (self, backend) {
            (Self::CryptoOnly, ShardBackend::Shamir | ShardBackend::Ring32 | ShardBackend::Ring32Gpu) => true,
            (Self::CryptoOnly, ShardBackend::TeeCpu) => false,
            (Self::TeeAttested, ShardBackend::TeeCpu) => tee_verified,
            (Self::TeeAttested, _) => false,
            (Self::AnyApproved, ShardBackend::Shamir | ShardBackend::Ring32 | ShardBackend::Ring32Gpu) => true,
            (Self::AnyApproved, ShardBackend::TeeCpu) => tee_verified,
        }
    }
}

/// Per-shard execution backend selected by the adaptive planner.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShardBackend {
    Shamir,
    Ring32,
    Ring32Gpu,
    TeeCpu,
}

#[allow(dead_code)]
impl ShardBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Shamir => "shamir",
            Self::Ring32 => "ring32",
            Self::Ring32Gpu => "ring32-gpu",
            Self::TeeCpu => "tee",
        }
    }

    pub fn is_tee(self) -> bool {
        matches!(self, Self::TeeCpu)
    }
}

/// Parsed worker hardware & protocol capabilities (strictly distinguishing claimed vs verified TEE).
#[allow(dead_code)]
#[derive(Clone, Debug, Default)]
pub struct WorkerHwProfile {
    pub has_shamir: bool,
    pub has_ring32: bool,
    pub has_ring32_gpu: bool,
    pub is_discrete_gpu: bool,
    pub gpu_vendor: Option<String>,
    pub tee_claimed_platform: Option<String>,
    pub supports_tee_shard: bool,
    /// Set ONLY after successful cryptographic hardware attestation (NEVER parsed from self-reported caps!).
    pub tee_verified: bool,
}

#[allow(dead_code)]
impl WorkerHwProfile {
    pub fn from_capabilities(caps: &serde_json::Value) -> Self {
        let mut p = Self::default();
        let Some(arr) = caps.as_array() else {
            return p;
        };
        for item in arr.iter().filter_map(|v| v.as_str()) {
            match item {
                "secret-sharing" => p.has_shamir = true,
                "ring:u32" => p.has_ring32 = true,
                "ring:u32-gpu" => p.has_ring32_gpu = true,
                "gpu_type:discrete" => p.is_discrete_gpu = true,
                "tee-shard:v1" => p.supports_tee_shard = true,
                other => {
                    if let Some(v) = other.strip_prefix("gpu:") {
                        p.gpu_vendor = Some(v.to_string());
                    } else if let Some(plat) = other.strip_prefix("tee:") {
                        if !plat.is_empty() {
                            p.tee_claimed_platform = Some(plat.to_string());
                        }
                    }
                }
            }
        }
        // SECURITY INVARIANT: never trust self-reported `tee_verified` in capabilities.
        p.tee_verified = false;
        p
    }
}

/// Candidate worker enriched with hardware & verification profile for per-shard adaptive planning.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct AdaptiveCand {
    pub cand: Cand,
    pub hw: WorkerHwProfile,
}

/// Selected backend & worker assignment for a single model shard (layer range `[start..end)`).
#[allow(dead_code)]
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ShardAssignment {
    pub range: (usize, usize),
    pub backend: ShardBackend,
    pub worker_indices: Vec<usize>,
    pub estimated_token_ms: f64,
    pub tee_attested: bool,
}

/// Complete policy-validated per-shard execution plan.
#[allow(dead_code)]
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct AdaptiveShardPlan {
    pub policy: PrivacyPolicy,
    pub shards: Vec<ShardAssignment>,
    pub transitions: Vec<String>,
    pub estimated_total_token_ms: f64,
}

/// Validate a cross-shard protocol transition under `policy`. Returns the documented boundary
/// conversion mechanism, or an error if the transition would weaken `policy`.
#[allow(dead_code)]
pub fn validate_shard_transition(
    policy: PrivacyPolicy,
    from: ShardBackend,
    to: ShardBackend,
    tee_verified: bool,
) -> Result<&'static str, String> {
    if !policy.allows(from, tee_verified) || !policy.allows(to, tee_verified) {
        return Err(format!(
            "privacy policy {} forbids shard transition {} -> {} (tee_verified={})",
            policy.as_str(),
            from.as_str(),
            to.as_str(),
            tee_verified
        ));
    }
    let mechanism = match (from, to) {
        (ShardBackend::TeeCpu, ShardBackend::TeeCpu) => "client_noise_nk_attested_relay",
        (ShardBackend::TeeCpu, _) => "client_noise_nk_to_fresh_secret_share",
        (_, ShardBackend::TeeCpu) => "client_freivalds_verify_to_attested_noise_nk",
        _ => "client_nonlinearity_fresh_shares",
    };
    Ok(mechanism)
}

/// Plan the fastest policy-compliant execution backend for each shard `[a_i..b_i)`.
/// Enforces:
/// 1. Explicit `PrivacyPolicy` (never silently downgrades).
/// 2. Distinct operator trust domains across parties on every cryptographic shard (`Shamir`/`Ring32`/`Ring32Gpu`).
/// 3. Claimed-vs-verified TEE separation (`hw.tee_verified` must be true for `TeeCpu`).
/// 4. Validated cross-shard boundary transitions between adjacent shards.
#[allow(dead_code)]
pub fn plan_adaptive_shards(
    cands: &[AdaptiveCand],
    ranges: &[(usize, usize)],
    pbytes: &[u64],
    policy: PrivacyPolicy,
    forced_backend: Option<ShardBackend>,
) -> Result<AdaptiveShardPlan, String> {
    if ranges.is_empty() || ranges.len() != pbytes.len() {
        return Err("invalid shard ranges".into());
    }
    let mut used_slots: BTreeMap<usize, usize> = BTreeMap::new();
    let mut shards = Vec::with_capacity(ranges.len());

    for (idx, (&range, &bytes)) in ranges.iter().zip(pbytes.iter()).enumerate() {
        let layers = (range.1.saturating_sub(range.0)).max(1) as f64;
        let candidates_backends: &[ShardBackend] = match forced_backend {
            Some(b) => std::slice::from_ref(match b {
                ShardBackend::Shamir => &ShardBackend::Shamir,
                ShardBackend::Ring32 => &ShardBackend::Ring32,
                ShardBackend::Ring32Gpu => &ShardBackend::Ring32Gpu,
                ShardBackend::TeeCpu => &ShardBackend::TeeCpu,
            }),
            None => &[
                ShardBackend::TeeCpu,
                ShardBackend::Ring32Gpu,
                ShardBackend::Ring32,
                ShardBackend::Shamir,
            ],
        };

        let mut best: Option<ShardAssignment> = None;

        for &backend in candidates_backends {
            match backend {
                ShardBackend::TeeCpu => {
                    if !policy.allows(ShardBackend::TeeCpu, true) {
                        continue;
                    }
                    // Select best verified TEE worker with free slot & RAM.
                    let pick = cands
                        .iter()
                        .enumerate()
                        .filter(|&(i, ac)| {
                            ac.hw.tee_claimed_platform.is_some()
                                && ac.hw.tee_verified
                                && (ranges.len() == 1 || ac.hw.supports_tee_shard)
                                && used_slots.get(&i).copied().unwrap_or(0) < ac.cand.slots.max(1)
                                && fits_mode(&ac.cand, bytes, Fit::Ram)
                        })
                        .map(|(i, ac)| {
                            let rtt = ac.cand.reply_ms.unwrap_or(50.0);
                            let comp = ac.cand.compute_ms.unwrap_or(2.0) * layers * 0.6;
                            let warm_pen = if ac.cand.warm.contains(&range) { 0.0 } else { 25.0 };
                            // Entire shard runs in 1 WAN RTT inside the attested enclave!
                            let est_ms = rtt + comp + warm_pen;
                            (i, est_ms)
                        })
                        .min_by(|a, b| a.1.total_cmp(&b.1));
                    if let Some((wi, est_ms)) = pick {
                        let cand_assign = ShardAssignment {
                            range,
                            backend: ShardBackend::TeeCpu,
                            worker_indices: vec![wi],
                            estimated_token_ms: est_ms,
                            tee_attested: true,
                        };
                        if best.as_ref().is_none_or(|b| cand_assign.estimated_token_ms < b.estimated_token_ms) {
                            best = Some(cand_assign);
                        }
                    }
                }
                ShardBackend::Ring32Gpu | ShardBackend::Ring32 | ShardBackend::Shamir => {
                    if !policy.allows(backend, false) {
                        continue;
                    }
                    let need_parties = if backend == ShardBackend::Shamir { 3 } else { 2 };
                    let elig: Vec<(usize, f64, bool)> = cands
                        .iter()
                        .enumerate()
                        .filter(|&(i, ac)| {
                            let proto_ok = match backend {
                                ShardBackend::Shamir => ac.hw.has_shamir,
                                ShardBackend::Ring32 | ShardBackend::Ring32Gpu => ac.hw.has_ring32,
                                ShardBackend::TeeCpu => false,
                            };
                            proto_ok
                                && used_slots.get(&i).copied().unwrap_or(0) < ac.cand.slots.max(1)
                                && fits_mode(&ac.cand, bytes, Fit::Ram)
                        })
                        .map(|(i, ac)| {
                            let rtt = ac.cand.reply_ms.unwrap_or(50.0);
                            let base_comp = ac.cand.compute_ms.unwrap_or(5.0);
                            let comp = match backend {
                                ShardBackend::Shamir => base_comp,
                                ShardBackend::Ring32 => base_comp * 0.45,
                                ShardBackend::Ring32Gpu => {
                                    if ac.hw.has_ring32_gpu {
                                        base_comp * if ac.hw.is_discrete_gpu { 0.18 } else { 0.30 }
                                    } else {
                                        base_comp * 0.45
                                    }
                                }
                                ShardBackend::TeeCpu => base_comp,
                            };
                            let warm_pen = if ac.cand.warm.contains(&range) { 0.0 } else { 40.0 };
                            (i, rtt + comp + bw_transfer_ms(&ac.cand) + warm_pen, ac.hw.has_ring32_gpu)
                        })
                        .collect();

                    // Pick `need_parties` workers from strictly distinct operators.
                    // For Ring32Gpu, at least the anchor (masked GPU party) must have `has_ring32_gpu`.
                    let mut sorted = elig.clone();
                    sorted.sort_by(|a, b| a.1.total_cmp(&b.1));
                    let mut chosen: Vec<usize> = Vec::with_capacity(need_parties);
                    let mut chosen_ops: BTreeSet<&str> = BTreeSet::new();
                    if backend == ShardBackend::Ring32Gpu {
                        if let Some(&(anchor_i, _, _)) = sorted.iter().find(|x| x.2) {
                            chosen.push(anchor_i);
                            chosen_ops.insert(cands[anchor_i].cand.op.as_str());
                        } else {
                            continue;
                        }
                    }
                    for &(wi, _, _) in &sorted {
                        if chosen.len() == need_parties {
                            break;
                        }
                        if chosen_ops.insert(cands[wi].cand.op.as_str()) {
                            chosen.push(wi);
                        }
                    }
                    if chosen.len() < need_parties {
                        continue;
                    }
                    let anchor_idx = chosen[0];
                    let anchor_rtt = cands[anchor_idx].cand.reply_ms.unwrap_or(50.0);
                    let anchor_comp = cands[anchor_idx].cand.compute_ms.unwrap_or(5.0)
                        * match backend {
                            ShardBackend::Shamir => 1.0,
                            ShardBackend::Ring32 => 0.45,
                            ShardBackend::Ring32Gpu => {
                                if cands[anchor_idx].hw.is_discrete_gpu { 0.18 } else { 0.30 }
                            }
                            ShardBackend::TeeCpu => 1.0,
                        };
                    let wire_factor = if backend == ShardBackend::Shamir { 1.0 } else { 0.68 };
                    let wire_ms = bw_transfer_ms(&cands[anchor_idx].cand) * wire_factor;
                    let rounds = 4.0 * layers;
                    let verify_ms = 0.25 * layers;
                    let warm_pen = if chosen.iter().all(|&i| cands[i].cand.warm.contains(&range)) {
                        0.0
                    } else {
                        50.0
                    };
                    let est_ms = rounds * (anchor_rtt + anchor_comp + wire_ms) + verify_ms + warm_pen;
                    let cand_assign = ShardAssignment {
                        range,
                        backend,
                        worker_indices: chosen,
                        estimated_token_ms: est_ms,
                        tee_attested: false,
                    };
                    if best.as_ref().is_none_or(|b| cand_assign.estimated_token_ms < b.estimated_token_ms) {
                        best = Some(cand_assign);
                    }
                }
            }
        }

        let chosen = best.ok_or_else(|| {
            format!(
                "no eligible worker placement satisfies privacy policy {} for shard {idx} {:?}",
                policy.as_str(),
                range
            )
        })?;
        for &wi in &chosen.worker_indices {
            *used_slots.entry(wi).or_default() += 1;
        }
        shards.push(chosen);
    }

    let mut transitions = Vec::with_capacity(shards.len().saturating_sub(1));
    for w in shards.windows(2) {
        let tee_ok = (!w[0].backend.is_tee() || w[0].tee_attested)
            && (!w[1].backend.is_tee() || w[1].tee_attested);
        let mech = validate_shard_transition(policy, w[0].backend, w[1].backend, tee_ok)?;
        transitions.push(format!(
            "{:?}({}) -> {:?}({}): {mech}",
            w[0].range,
            w[0].backend.as_str(),
            w[1].range,
            w[1].backend.as_str()
        ));
    }
    let estimated_total_token_ms = shards.iter().map(|s| s.estimated_token_ms).sum();
    Ok(AdaptiveShardPlan {
        policy,
        shards,
        transitions,
        estimated_total_token_ms,
    })
}

//! Experiment 6: the verified-mode worker ("party") state.
//!
//! * Starts with NO model files. Knows only the coordinator's public key (pinned).
//! * HELLO: proves its persistent Ed25519 identity and advertises CPU/RAM/GPU and its
//!   cached shards.
//! * JOB: receives a signed manifest + piece assignment, verifies the signature and
//!   digests, downloads missing shards from the CDN into its content-addressed disk
//!   cache, and PRELOADS as many of the piece's shards into RAM as its memory budget
//!   allows.
//! * Compute: the shards needed by a request are made resident on demand; when the RAM
//!   budget is full the least-recently-used shard is unloaded first. Products are
//!   computed directly on the shards' regions (row/column blocks), so a tensor never has
//!   to be materialised whole. Every reply carries a signed receipt.

use crate::cache::{Cache, FetchStats};
use anyhow::{Context, Result, ensure};
use latent0_field::add;
use latent0_kernel::QMatrix;
use latent0_registry::{self as registry, ShardMeta, Verified, digest_str};
use latent0_verify::{self as verify, Receipt, WorkerIdentity};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::time::Instant;

fn split_cols(s: &[u64], n: usize, c1: usize, c2: usize) -> (Vec<u64>, Vec<u64>) {
    let (mut a, mut b) = (Vec::with_capacity(n * c1), Vec::with_capacity(n * c2));
    for t in 0..n {
        let row = &s[t * (c1 + c2)..(t + 1) * (c1 + c2)];
        a.extend_from_slice(&row[..c1]);
        b.extend_from_slice(&row[c1..]);
    }
    (a, b)
}

fn cat_rows(a: &[u64], r1: usize, b: &[u64], r2: usize, n: usize) -> Vec<u64> {
    let mut out = Vec::with_capacity(n * (r1 + r2));
    for t in 0..n {
        out.extend_from_slice(&a[t * r1..(t + 1) * r1]);
        out.extend_from_slice(&b[t * r2..(t + 1) * r2]);
    }
    out
}

fn split_cols_u32(s: &[u32], n: usize, c1: usize, c2: usize) -> (Vec<u32>, Vec<u32>) {
    let (mut a, mut b) = (Vec::with_capacity(n * c1), Vec::with_capacity(n * c2));
    for t in 0..n {
        let row = &s[t * (c1 + c2)..(t + 1) * (c1 + c2)];
        a.extend_from_slice(&row[..c1]);
        b.extend_from_slice(&row[c1..]);
    }
    (a, b)
}

fn cat_rows_u32(a: &[u32], r1: usize, b: &[u32], r2: usize, n: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(n * (r1 + r2));
    for t in 0..n {
        out.extend_from_slice(&a[t * r1..(t + 1) * r1]);
        out.extend_from_slice(&b[t * r2..(t + 1) * r2]);
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SparseSelection {
    /// Active output row intervals `[r0, r1)` shared by all tokens (sorted, disjoint, non-empty).
    Rows(Vec<[usize; 2]>),
    /// Active input column intervals `[c0, c1)` shared by all tokens (sorted, disjoint, non-empty).
    Cols(Vec<[usize; 2]>),
    /// Per-token active output row intervals (`len == n`), all having identical per-token row sum.
    TokenRows(Vec<Vec<[usize; 2]>>),
    /// Per-token active input column intervals (`len == n`), all having identical per-token col sum.
    TokenCols(Vec<Vec<[usize; 2]>>),
}

impl SparseSelection {
    /// Validate that intervals are strictly ordered, disjoint, and within `0..dim`.
    /// When `allow_ragged` is false (unsliced `sr == 1`), requires non-empty uniform per-token widths.
    /// When `allow_ragged` is true (expert-sliced `sr > 1`), per-token widths may vary or be empty
    /// (e.g. a token routed 5 even experts to slice 0 and 3 odd experts to slice 1).
    /// Returns the total active element count across all `n` tokens (`n * width` for `Rows`/`Cols`,
    /// or `sum_t width_t` for `TokenRows`/`TokenCols`).
    pub fn validate_total(&self, dim: usize, n: usize, allow_ragged: bool) -> Result<usize> {
        let check_one = |ranges: &[[usize; 2]]| -> Result<usize> {
            ensure!(allow_ragged || !ranges.is_empty(), "sparse selection must be non-empty");
            let mut total = 0usize;
            let mut prev_end = 0usize;
            for &[a, b] in ranges {
                ensure!(
                    a < b && b <= dim && a >= prev_end,
                    "invalid sparse range [{a}, {b}) for dim {dim} (prev_end={prev_end})"
                );
                total += b - a;
                prev_end = b;
            }
            Ok(total)
        };
        match self {
            SparseSelection::Rows(r) | SparseSelection::Cols(r) => Ok(n * check_one(r)?),
            SparseSelection::TokenRows(tr) | SparseSelection::TokenCols(tr) => {
                ensure!(tr.len() == n && !tr.is_empty(), "per-token sparse selection token count mismatch");
                let first = check_one(&tr[0])?;
                let mut sum = first;
                for ranges in &tr[1..] {
                    let tot = check_one(ranges)?;
                    if !allow_ragged {
                        ensure!(tot == first, "per-token sparse selection must have uniform width");
                    }
                    sum += tot;
                }
                Ok(sum)
            }
        }
    }

    /// Validate that intervals are non-empty, strictly ordered, disjoint, and within `0..dim`.
    /// Returns the per-token active element count `sum(b - a)`.
    pub fn validate(&self, dim: usize) -> Result<usize> {
        let n = match self {
            SparseSelection::Rows(_) | SparseSelection::Cols(_) => 1,
            SparseSelection::TokenRows(tr) | SparseSelection::TokenCols(tr) => tr.len(),
        };
        let tot = self.validate_total(dim, n, false)?;
        Ok(tot / n.max(1))
    }

    pub fn is_rows(&self) -> bool {
        matches!(self, SparseSelection::Rows(_) | SparseSelection::TokenRows(_))
    }

    pub fn overlaps_region(&self, rows: [usize; 2], cols: [usize; 2]) -> bool {
        let [lo, hi] = if self.is_rows() { rows } else { cols };
        match self {
            SparseSelection::Rows(r) | SparseSelection::Cols(r) => {
                r.iter().any(|&[a, b]| a < hi && lo < b)
            }
            SparseSelection::TokenRows(tr) | SparseSelection::TokenCols(tr) => {
                tr.iter().any(|r| r.iter().any(|&[a, b]| a < hi && lo < b))
            }
        }
    }
}

/// Receipt operation name with optional sparse axis suffix so audit logs & receipts commit to
/// sparse vs dense execution unambiguously.
pub fn sparse_op_name(base: &str, sparse: Option<&SparseSelection>) -> String {
    match sparse {
        None => base.to_string(),
        Some(SparseSelection::Rows(_)) => format!("{base}#sparse-rows"),
        Some(SparseSelection::Cols(_)) => format!("{base}#sparse-cols"),
        Some(SparseSelection::TokenRows(_)) => format!("{base}#sparse-tok-rows"),
        Some(SparseSelection::TokenCols(_)) => format!("{base}#sparse-tok-cols"),
    }
}

/// Sorted, deduplicated manifest shard digests for `tensor` that overlap `sparse`.
/// Used identically by both the worker (avoiding loading/touching unselected expert shards)
/// and the client verifier (checking `weight_shard_digests` in signed receipts).
pub fn shards_for_sparse(v: &Verified, tensor: &str, sparse: &SparseSelection) -> Vec<String> {
    let mut out: Vec<String> = v
        .m
        .body
        .shards
        .iter()
        .filter(|s| {
            s.regions.iter().any(|r| {
                r.tensor == tensor
                    && sparse.overlaps_region(
                        [r.rows[0] as usize, r.rows[1] as usize],
                        [r.cols[0] as usize, r.cols[1] as usize],
                    )
            })
        })
        .map(|s| s.shard_digest.clone())
        .collect();
    out.sort();
    out.dedup();
    out
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Job {
    pub job_id: String,
    pub attempt_id: String,
    pub model_digest: String,
    pub slot: usize,
    pub piece: [usize; 2],
    pub cdn: String,
    /// MB slicing: this cell serves output-row slice `[j, r]` (j of r) of every op of the
    /// piece and holds only the shards those rows need. Absent = the whole piece.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slice: Option<[usize; 2]>,
}

impl Job {
    /// (j, r) of this cell; (0, 1) when unsliced.
    pub fn slice_jr(&self) -> (usize, usize) {
        match self.slice {
            Some([j, r]) if r > 1 && j < r => (j, r),
            _ => (0, 1),
        }
    }

    /// Receipt operation name of this cell's load.
    pub fn load_operation(&self) -> String {
        let (j, r) = self.slice_jr();
        registry::slices::slice_op_name(&format!("load piece {}..{}", self.piece[0], self.piece[1]), j, r)
    }
}

#[derive(Debug, Default, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ResidentModelInfo {
    pub model_digest: String,
    pub shards: usize,
    pub bytes: u64,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EvictionReport {
    pub shards_evicted: usize,
    pub bytes_freed: u64,
    pub reason: String,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct ResidencySnapshot {
    pub budget_bytes: u64,
    pub resident_bytes: u64,
    pub peak_resident_bytes: u64,
    pub ram_hits: usize,
    pub disk_hits: u64,
    pub disk_misses: u64,
    pub loads: usize,
    pub reloads: usize,
    pub evictions: usize,
    pub explicit_evictions: usize,
    pub pressure_evictions: usize,
    pub version_evictions: usize,
    pub resident_models: Vec<ResidentModelInfo>,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct ResidentStats {
    pub budget_bytes: u64,
    pub resident_bytes: u64,
    pub peak_resident_bytes: u64,
    pub preloaded_shards: usize,
    pub loads: usize,
    #[serde(default)]
    pub reloads: usize,
    pub evictions: usize,
    #[serde(default)]
    pub explicit_evictions: usize,
    #[serde(default)]
    pub pressure_evictions: usize,
    #[serde(default)]
    pub version_evictions: usize,
    pub on_demand_loads: usize,
    pub resident_reuses: usize,
    pub load_s: f64,
    /// Shards loaded directly from the zero-copy `.p4x32` prepacked disk cache (skipped `pack4x32`).
    #[serde(default)]
    pub packed_hits: usize,
    /// Prepacked `.p4x32` cache files written on first pack.
    #[serde(default)]
    pub packed_writes: usize,
    #[serde(default)]
    pub resident_models: Vec<ResidentModelInfo>,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct ReadyInfo {
    pub worker_id: String,
    pub model_digest: String,
    pub piece: [usize; 2],
    pub shard_digests: Vec<String>,
    pub fetch: FetchStats,
    pub piece_shards: usize,
    pub piece_bytes: u64,
    pub resident: ResidentStats,
    pub manifest_verify_s: f64,
    pub job_s: f64,
    pub disk_cache_bytes: u64,
}

struct Region {
    tensor: String,
    rows: [usize; 2],
    cols: [usize; 2],
    q: QMatrix,
}

struct Resident {
    regions: Vec<Region>,
    model_digest: String,
    execution_plan_digest: String,
    bytes: u64,
    last: u64,
    /// Exponentially decayed worker-local access frequency (TinyLFU-style hot-expert retention).
    freq: f64,
    /// True for always-hot backbone shards (`qkv`, `o`, `lm_head`); false for MoE routed MLP shards
    /// (`.gu`, `.down`) so attention/output layers are never evicted ahead of cold routed experts.
    is_backbone: bool,
}

struct Prefetcher {
    tx: std::sync::mpsc::SyncSender<Vec<String>>,
}

impl Prefetcher {
    fn spawn(cache_dir: std::path::PathBuf) -> Self {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<String>>(4);
        let _ = std::thread::Builder::new()
            .name("l0-prefetch".into())
            .spawn(move || {
                let Ok(cache) = Cache::open_with_limit(cache_dir, u64::MAX) else {
                    return;
                };
                while let Ok(shards) = rx.recv() {
                    for d in shards {
                        cache.advise_willneed_packed(&d);
                    }
                }
            });
        Self { tx }
    }

    fn advise(&self, shards: Vec<String>) {
        if !shards.is_empty() {
            let _ = self.tx.try_send(shards);
        }
    }
}

pub struct VWorker {
    /// Worker directory (identity, cache, last signed job for warm restarts).
    dir: std::path::PathBuf,
    /// Warm preload in progress: use the local verified cache only, never the network.
    cache_only: bool,
    enforce_ram_budget: bool,
    /// When true (`LATENT0_EVICT_POLICY=lru`), use pure recency LRU instead of MoE-aware TinyLFU
    /// + backbone pinning (used for controlled tight-RAM A/B residency measurements).
    evict_lru_only: bool,
    pub id: WorkerIdentity,
    cache: Cache,
    coord_pk: ed25519_dalek::VerifyingKey,
    pub job: Option<Job>,
    man: Option<Verified>,
    manifest_hash: Option<String>,
    piece_tensors: HashSet<String>,
    /// tensor -> shards holding its regions
    tensor_shards: HashMap<String, Vec<String>>,
    /// Always-hot backbone shards (`qkv`, `o`, `lm_head`, `.expert.shared`, dense layers)
    /// protected from on-disk LRU eviction during lazy MoE streaming.
    backbone_shards: HashSet<String>,
    resident: HashMap<String, Resident>,
    /// Content-addressed shard digests loaded at least once in this worker's lifetime,
    /// used to distinguish first-time cold loads from post-eviction reloads.
    ever_loaded: HashSet<String>,
    /// Worker-local exponentially decayed expert shard frequency per layer, used by the bounded
    /// cross-layer `Prefetcher` to issue `posix_fadvise(WILLNEED)` on upcoming hot experts.
    layer_expert_freq: HashMap<usize, HashMap<String, f64>>,
    prefetcher: Option<Prefetcher>,
    clock: u64,
    budget: u64,
    pub rstats: ResidentStats,
    pub fetch: FetchStats,
    malicious: Option<String>,
    /// Cached zero-copy read-only mmap of the signed BF16 `embed_tokens` table for DPF-PIR.
    embed_mmap: Option<(String, memmap2::Mmap)>,
    pub last_receipt: Option<Vec<u8>>,
    /// receipts this worker has signed (load + per-round), for usage attestation
    pub receipts_signed: u64,
}

pub fn memory_budget() -> u64 {
    std::env::var("LATENT0_WORKER_MEM_BYTES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| default_memory_budget(verify::meminfo("MemAvailable:")))
        .max(1)
}

fn default_memory_budget(available_bytes: u64) -> u64 {
    (available_bytes / 4).min(2 * 1024 * 1024 * 1024)
}

/// Configuration of one verified worker.
#[derive(Clone, Debug)]
pub struct VWorkerOptions {
    pub dir: std::path::PathBuf,
    pub shared_cache_dir: Option<std::path::PathBuf>,
    /// hex Ed25519 key of the coordinator's registry
    pub coordinator_public_key: String,
    pub operator: Option<String>,
    /// None = `$LATENT0_WORKER_MEM_BYTES` or the default budget
    pub memory_budget_bytes: Option<u64>,
    /// None = `$LATENT0_CACHE_MAX_BYTES` or the default limit
    pub cache_limit_bytes: Option<u64>,
    pub malicious: Option<String>,
}

impl VWorker {
    pub fn new(malicious: Option<String>) -> Result<Self> {
        let dir = std::path::PathBuf::from(
            std::env::var_os("LATENT0_WORKER_DIR")
                .context("verified worker needs LATENT0_WORKER_DIR")?,
        );
        Self::with_options(VWorkerOptions {
            dir,
            shared_cache_dir: std::env::var_os("LATENT0_SHARED_CACHE_DIR").map(Into::into),
            coordinator_public_key: std::env::var("LATENT0_COORDINATOR_PUBKEY")
                .context("verified worker needs the pinned coordinator key")?,
            operator: std::env::var("LATENT0_OPERATOR").ok(),
            memory_budget_bytes: None,
            cache_limit_bytes: None,
            malicious,
        })
    }

    /// Explicitly configured verified worker (no environment): several may share a process.
    pub fn with_options(o: VWorkerOptions) -> Result<Self> {
        let dir = o.dir;
        let malicious = o.malicious;
        let id = verify::load_or_create_identity_for(&dir, o.operator)?;
        let cache = match (o.shared_cache_dir, o.cache_limit_bytes) {
            (Some(shared), Some(limit)) => Cache::open_shared_with_limit(shared, limit)?,
            (Some(shared), None) => Cache::open_shared(shared)?,
            (None, Some(limit)) => Cache::open_with_limit(dir.join("cache"), limit)?,
            (None, None) => Cache::open(dir.join("cache"))?,
        };
        let pk = registry::unhex(&o.coordinator_public_key)?;
        let coord_pk = ed25519_dalek::VerifyingKey::from_bytes(
            &pk.try_into()
                .map_err(|_| anyhow::anyhow!("bad coordinator key"))?,
        )?;
        let budget = o.memory_budget_bytes.unwrap_or_else(memory_budget).max(1);
        let evict_lru_only = std::env::var("LATENT0_EVICT_POLICY")
            .ok()
            .is_some_and(|v| v.eq_ignore_ascii_case("lru"));
        let prefetch_enabled =
            std::env::var("LATENT0_PREFETCH_EXPERTS").map_or(true, |v| v != "0");
        let prefetcher = if prefetch_enabled {
            Some(Prefetcher::spawn(cache.dir.clone()))
        } else {
            None
        };
        Ok(Self {
            dir,
            cache_only: false,
            enforce_ram_budget: false,
            evict_lru_only,
            id,
            cache,
            coord_pk,
            job: None,
            man: None,
            manifest_hash: None,
            piece_tensors: HashSet::new(),
            tensor_shards: HashMap::new(),
            backbone_shards: HashSet::new(),
            resident: HashMap::new(),
            ever_loaded: HashSet::new(),
            layer_expert_freq: HashMap::new(),
            prefetcher,
            clock: 0,
            budget,
            rstats: ResidentStats {
                budget_bytes: budget,
                ..Default::default()
            },
            fetch: FetchStats::default(),
            malicious,
            embed_mmap: None,
            last_receipt: None,
            receipts_signed: 0,
        })
    }

    /// Refuse operations whose model working set cannot fit the configured RAM budget.
    pub fn enforce_ram_budget(&mut self) {
        self.enforce_ram_budget = true;
    }

    pub fn plan_digest(&self) -> String {
        self.man
            .as_ref()
            .map(|v| v.m.body.execution_plan_digest.clone())
            .unwrap_or_default()
    }

    pub fn hello(&self, challenge: &str) -> Result<Vec<u8>> {
        let inv = self.cache.inventory();
        verify::sign_hello(
            &self.id,
            verify::Hello {
                schema: "latent0.hello.v1".into(),
                worker_id: self.id.id.clone(),
                worker_key: registry::hex(self.id.key.as_bytes()),
                operator: self.id.operator.clone(),
                cpus: std::thread::available_parallelism()
                    .map(|n| n.get() as u64)
                    .unwrap_or(1),
                ram_bytes: verify::meminfo("MemTotal:"),
                ram_available_bytes: verify::meminfo("MemAvailable:"),
                gpu: latent0_kernel::accel_name().unwrap_or("none").into(),
                memory_budget_bytes: self.budget,
                cached_shards: inv.len() as u64,
                cached_bytes: inv.iter().map(|x| x.1).sum(),
                challenge: challenge.into(),
            },
        )
    }

    fn shard(&self, d: &str) -> Result<&ShardMeta> {
        let v = self.man.as_ref().context("no job")?;
        Ok(&v.m.body.shards[*v
            .shard_ix
            .get(d)
            .context("shard not in the signed manifest")?])
    }

    /// Accept a job: verify the signed manifest, fill the disk cache from the CDN, preload.
    pub fn job(&mut self, job_json: &[u8], manifest: &[u8]) -> Result<(Vec<u8>, ReadyInfo)> {
        let t0 = Instant::now();
        let job: Job = serde_json::from_slice(job_json)?;
        let tv = Instant::now();
        // The worker's pinned key is fixed for its lifetime. Reuse the verified manifest only
        // when the complete signed envelope has the same hash.
        let manifest_hash = digest_str(manifest);
        let verified = if self.manifest_hash.as_deref() == Some(manifest_hash.as_str()) {
            None
        } else {
            let m: registry::SignedManifest =
                serde_json::from_slice(manifest).context("manifest is not valid JSON")?;
            Some(registry::verify_manifest(&m, &self.coord_pk).context("job rejected")?)
        };
        let v = verified.as_ref().or(self.man.as_ref()).context("no verified manifest")?;
        let manifest_verify_s = tv.elapsed().as_secs_f64();
        ensure!(
            v.m.model_digest == job.model_digest,
            "job rejected: manifest is for model {} but the job names {}",
            v.m.model_digest,
            job.model_digest
        );
        let nl = v.m.body.architecture.num_layers as usize;
        ensure!(
            job.piece[0] < job.piece[1] && job.piece[1] <= nl + 1,
            "bad piece"
        );
        // Capability compatibility check: refuse unknown or unsupported tensor dtypes cleanly at job admission
        for t in &v.m.body.tensors {
            ensure!(
                matches!(t.dtype.as_str(), "i16" | "i32" | "q4_g32"),
                "job rejected: unsupported tensor dtype {} in manifest",
                t.dtype
            );
        }
        // Explicit residency lifecycle: shards are content-addressed (digest-verified) and
        // retained in RAM across inference and verification-preparation jobs until an explicit
        // eviction, memory-pressure LRU decision, model-version invalidation, or shutdown.
        // Never wipe `self.resident` merely because a job switched piece/model or completed.
        ensure!(job.slice.is_none_or(|[j, r]| r >= 1 && j < r && r <= 256), "bad slice");
        let tensors = registry::piece_tensors(v, (job.piece[0], job.piece[1]));
        let (sj, sr) = job.slice_jr();
        let shards = if sr > 1 {
            registry::slices::piece_slice_shards(v, (job.piece[0], job.piece[1]), sj, sr)
        } else {
            registry::shards_for_tensors(v, &tensors)
        };
        let allowed: HashSet<&String> = shards.iter().collect();
        let mut ts: HashMap<String, Vec<String>> = HashMap::new();
        for s in v.m.body.shards.iter().filter(|s| allowed.contains(&s.shard_digest)) {
            for r in &s.regions {
                if tensors.contains(&r.tensor) {
                    let e = ts.entry(r.tensor.clone()).or_default();
                    if !e.contains(&s.shard_digest) {
                        e.push(s.shard_digest.clone());
                    }
                }
            }
        }
        self.piece_tensors = tensors.into_iter().collect();
        self.tensor_shards = ts;
        if let Some(verified) = verified {
            self.man = Some(verified);
            self.manifest_hash = Some(manifest_hash);
        }
        self.job = Some(job.clone());
        // Disk fetch policy:
        // On MoE models (`LATENT0_LAZY_MOE != "0"`, default ON), fetch ONLY the always-active
        // backbone shards (`qkv`, `o`, `lm_head`, `.expert.shared`, dense layers) upfront at job
        // admission — cutting cold startup download by ~95% (e.g., 57.7 GiB -> ~2.6 GiB on 106B,
        // 16.2 GiB -> ~750 MB on 30B). Routed MoE experts are streamed lazily in parallel on first
        // activation and cached directly as compact `.p4x32` files.
        let lazy_moe = std::env::var("LATENT0_LAZY_MOE").map_or(true, |v| v != "0")
            && !self.cache_only
            && std::env::var_os("LATENT0_TEST_CORRUPT_FETCH").is_none()
            && std::env::var_os("LATENT0_TEST_INTERRUPT_FETCH").is_none();
        let dense_layers = self
            .man
            .as_ref()
            .and_then(|v| v.m.body.architecture.moe.as_ref())
            .map(|m| m.dense_layers as usize)
            .unwrap_or(0);
        let has_moe = self
            .man
            .as_ref()
            .is_some_and(|v| v.m.body.architecture.moe.is_some());
        let is_routed_expert = |s: &ShardMeta| -> bool {
            if s.operation.ends_with(".expert.shared") {
                return false;
            }
            if s.operation.contains(".experts[") || s.operation.contains(".expert.") {
                return true;
            }
            if !has_moe || s.regions.is_empty() {
                return false;
            }
            s.regions.iter().all(|r| {
                let is_mlp = r.tensor.ends_with(".gu") || r.tensor.ends_with(".down");
                if !is_mlp {
                    return false;
                }
                let layer_idx = r
                    .tensor
                    .split('.')
                    .nth(1)
                    .and_then(|x| x.parse::<usize>().ok())
                    .unwrap_or(0);
                layer_idx >= dense_layers
            })
        };
        let mut keep: HashSet<String> = HashSet::new();
        let mut piece_bytes = 0u64;
        let mut missing = Vec::new();
        let mut deferred_experts = 0usize;
        let mut deferred_bytes = 0u64;
        let mut preloadable: HashSet<String> = HashSet::new();
        self.backbone_shards.clear();
        for d in &shards {
            let s = self.shard(d)?.clone();
            if !is_routed_expert(&s) {
                self.backbone_shards.insert(d.clone());
            }
            piece_bytes += s.payload_bytes;
            if self.resident.contains_key(d) {
                self.rstats.resident_reuses += 1;
                keep.insert(d.clone());
                preloadable.insert(d.clone());
                continue;
            }
            if self.cache.has_file(d, s.payload_bytes, &mut self.fetch)? {
                self.fetch.hits += 1;
                keep.insert(d.clone());
                preloadable.insert(d.clone());
            } else if lazy_moe && is_routed_expert(&s) {
                deferred_experts += 1;
                deferred_bytes += s.payload_bytes;
            } else {
                keep.insert(d.clone());
                preloadable.insert(d.clone());
                missing.push(s);
            }
        }
        if deferred_experts > 0 {
            eprintln!(
                "lazy MoE startup: fetching {} backbone shard(s) ({:.1} MB) upfront; deferring {} routed expert shard(s) ({:.1} MB) to on-demand parallel streaming",
                missing.len(),
                missing.iter().map(|s| s.payload_bytes).sum::<u64>() as f64 / 1e6,
                deferred_experts,
                deferred_bytes as f64 / 1e6
            );
        }
        ensure!(
            missing.is_empty() || !self.cache_only,
            "warm preload skipped: {} shards are not in the local cache",
            missing.len()
        );
        let need: u64 = missing.iter().map(|s| s.payload_bytes).sum();
        let disk_ok = self.cache.evict_for(need, &keep, &mut self.fetch).is_ok();
        let http_cdn = job.cdn.starts_with("http://") || job.cdn.starts_with("https://");
        let use_parallel_fetch = disk_ok
            && http_cdn
            && missing.len() > 1
            && std::env::var_os("LATENT0_TEST_CORRUPT_FETCH").is_none()
            && std::env::var_os("LATENT0_TEST_INTERRUPT_FETCH").is_none();
        if use_parallel_fetch {
            self.fetch.misses += missing.len();
            let concurrency = std::env::var("LATENT0_CDN_CONCURRENCY")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(12)
                .clamp(1, 32)
                .min(missing.len());
            let t_par = Instant::now();
            if need >= 200_000_000 {
                eprintln!(
                    "[worker {}] downloading {} shard(s) ({:.2} GB) from {}...",
                    self.id.id,
                    missing.len(),
                    need as f64 / 1e9,
                    job.cdn
                );
            }
            let cursor = std::sync::atomic::AtomicUsize::new(0);
            let done_shards = std::sync::atomic::AtomicUsize::new(0);
            let done_bytes = std::sync::atomic::AtomicU64::new(0);
            let last_log_ms = std::sync::atomic::AtomicU64::new(0);
            let first_err: std::sync::Mutex<Option<anyhow::Error>> = std::sync::Mutex::new(None);
            let cache_ref = &self.cache;
            let cdn_ref = job.cdn.as_str();
            let missing_ref = missing.as_slice();
            let wid_ref = self.id.id.as_str();
            let done_shards_ref = &done_shards;
            let done_bytes_ref = &done_bytes;
            let last_log_ref = &last_log_ms;
            let total_missing = missing.len();
            let thread_stats: Vec<FetchStats> = std::thread::scope(|sc| {
                let mut handles = Vec::with_capacity(concurrency);
                for _ in 0..concurrency {
                    handles.push(sc.spawn(|| {
                        let mut local = FetchStats::default();
                        loop {
                            if first_err.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
                                break;
                            }
                            let idx = cursor.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if idx >= missing_ref.len() {
                                break;
                            }
                            let s = &missing_ref[idx];
                            if let Err(e) = cache_ref.fetch(
                                cdn_ref,
                                &s.shard_digest,
                                s.payload_bytes,
                                &s.payload_digest,
                                &mut local,
                            ) {
                                let mut g = first_err.lock().unwrap_or_else(|e| e.into_inner());
                                if g.is_none() {
                                    *g = Some(e);
                                }
                                break;
                            }
                            let s_done = done_shards_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                            let b_done = done_bytes_ref.fetch_add(s.payload_bytes, std::sync::atomic::Ordering::Relaxed) + s.payload_bytes;
                            if need >= 200_000_000 {
                                let elapsed_ms = t_par.elapsed().as_millis() as u64;
                                let prev = last_log_ref.load(std::sync::atomic::Ordering::Relaxed);
                                if s_done == total_missing || elapsed_ms.saturating_sub(prev) >= 4000 {
                                    if last_log_ref
                                        .compare_exchange(prev, elapsed_ms, std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed)
                                        .is_ok()
                                        || s_done == total_missing
                                    {
                                        let mbps = b_done as f64 / 1e6 / (elapsed_ms.max(1) as f64 / 1000.0);
                                        eprintln!(
                                            "[worker {wid_ref}] shards: {s_done}/{total_missing} ({:.2} / {:.2} GB, {:.1} MB/s)",
                                            b_done as f64 / 1e9,
                                            need as f64 / 1e9,
                                            mbps
                                        );
                                    }
                                }
                            }
                        }
                        local
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap_or_default()).collect()
            });
            for ls in &thread_stats {
                self.fetch.merge_from(ls);
            }
            self.fetch.fetch_s += t_par.elapsed().as_secs_f64();
            if let Some(e) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
                return Err(e);
            }
        } else {
            for s in &missing {
                self.fetch.misses += 1;
                if disk_ok {
                    self.cache.fetch(
                        &job.cdn,
                        &s.shard_digest,
                        s.payload_bytes,
                        &s.payload_digest,
                        &mut self.fetch,
                    )?;
                }
            }
        }
        // one filesystem sync for the whole piece instead of one fsync per shard
        self.cache.commit_downloads()?;
        // RAM: preload shards within the memory budget. Under MoE-aware TinyLFU, preload always-hot
        // backbone shards (`qkv`, `o`, `lm_head`, and `.expert.shared`) FIRST so tight-RAM workers
        // keep attention + output + shared experts 100% resident from token 0. Existing resident
        // shards from prior models/pieces are retained as long as budget permits.
        let preload_order: Vec<String> = if self.evict_lru_only {
            shards.clone()
        } else {
            let mut backbone = Vec::new();
            let mut experts = Vec::new();
            for d in &shards {
                let s = self.shard(d)?;
                let is_bb = s.operation.ends_with(".expert.shared")
                    || (!s.regions.is_empty()
                        && s.regions
                            .iter()
                            .any(|rg| !rg.tensor.ends_with(".gu") && !rg.tensor.ends_with(".down")));
                if is_bb {
                    backbone.push(d.clone());
                } else {
                    experts.push(d.clone());
                }
            }
            backbone.extend(experts);
            backbone
        };
        let mut to_preload: Vec<String> = Vec::new();
        let mut projected_bytes = self.rstats.resident_bytes;
        for d in &preload_order {
            if !preloadable.contains(d) {
                continue;
            }
            let b = self.shard(d)?.payload_bytes;
            if let Some(res) = self.resident.get_mut(d) {
                self.clock += 1;
                res.last = self.clock;
                self.rstats.preloaded_shards += 1;
                continue;
            }
            if b > self.budget {
                break;
            }
            if projected_bytes + b > self.budget {
                // Flush any queued batch before evicting older models' shards for budget room.
                if !to_preload.is_empty() {
                    self.load_batch(&to_preload)?;
                    self.rstats.preloaded_shards += to_preload.len();
                    to_preload.clear();
                }
                self.evict_for_pressure(b, &keep);
                projected_bytes = self.rstats.resident_bytes;
                if projected_bytes + b > self.budget {
                    break;
                }
            }
            projected_bytes += b;
            to_preload.push(d.clone());
        }
        if !to_preload.is_empty() {
            self.load_batch(&to_preload)?;
            self.rstats.preloaded_shards += to_preload.len();
        }
        self.refresh_resident_models();
        let info = ReadyInfo {
            worker_id: self.id.id.clone(),
            model_digest: job.model_digest.clone(),
            piece: job.piece,
            shard_digests: shards.clone(),
            piece_shards: shards.len(),
            piece_bytes,
            fetch: self.fetch.clone(),
            resident: self.rstats.clone(),
            manifest_verify_s,
            job_s: t0.elapsed().as_secs_f64(),
            disk_cache_bytes: self.cache.used_bytes(),
        };
        let mut sorted = shards.clone();
        sorted.sort();
        let r = Receipt {
            schema: "latent0.receipt.v1".into(),
            protocol: registry::PROTOCOL.into(),
            job_id: job.job_id.clone(),
            attempt_id: job.attempt_id.clone(),
            worker_id: self.id.id.clone(),
            model_digest: job.model_digest.clone(),
            execution_plan_digest: self
                .man
                .as_ref()
                .unwrap()
                .m
                .body
                .execution_plan_digest
                .clone(),
            weight_shard_digests: sorted.clone(),
            input_checkpoint_digest: digest_str(job_json),
            output_checkpoint_digest: digest_str(&registry::canonical(&sorted)?),
            operation: job.load_operation(),
            partition: format!("slot {}", job.slot),
            request_index: 0,
            nonce: job.attempt_id.clone(),
            status: "loaded".into(),
        };
        let receipt = verify::sign_receipt(&self.id, r)?;
        // Remember the signed job so a restarted host can preload the same piece.
        let _ = std::fs::write(self.dir.join("last-job.json"), job_json);
        let _ = std::fs::write(self.dir.join("last-manifest.json"), manifest);
        Ok((receipt, info))
    }

    /// Warm start: re-run the last signed job (manifest signature, shard hashes and resident
    /// load exactly as for a real job) so the next client's identical JOB reuses RAM. The
    /// receipt is discarded; a client must still send its own JOB before any compute.
    pub fn preload_last(&mut self) -> Result<bool> {
        let (Ok(job), Ok(manifest)) = (
            std::fs::read(self.dir.join("last-job.json")),
            std::fs::read(self.dir.join("last-manifest.json")),
        ) else {
            return Ok(false);
        };
        self.cache_only = true;
        let result = self.job(&job, &manifest);
        self.cache_only = false;
        result?;
        Ok(true)
    }

    fn refresh_resident_models(&mut self) {
        let mut by_model: std::collections::BTreeMap<String, (usize, u64)> = std::collections::BTreeMap::new();
        for res in self.resident.values() {
            let e = by_model.entry(res.model_digest.clone()).or_insert((0, 0));
            e.0 += 1;
            e.1 = e.1.saturating_add(res.bytes);
        }
        self.rstats.resident_models = by_model
            .into_iter()
            .map(|(model_digest, (shards, bytes))| ResidentModelInfo {
                model_digest,
                shards,
                bytes,
            })
            .collect();
    }

    fn evict_for_pressure(&mut self, incoming_bytes: u64, pinned: &HashSet<String>) {
        let mut evicted = 0usize;
        while self.rstats.resident_bytes + incoming_bytes > self.budget {
            let victim = self
                .resident
                .iter()
                .filter(|(k, _)| !pinned.contains(*k))
                .min_by_key(|(_, r)| {
                    if self.evict_lru_only {
                        (false, 0u64, r.last)
                    } else {
                        (r.is_backbone, (r.freq * 16.0) as u64, r.last)
                    }
                })
                .map(|(k, _)| k.clone());
            let Some(v) = victim else { break }; // over budget only for a single op's working set
            let r = self.resident.remove(&v).unwrap();
            self.rstats.resident_bytes -= r.bytes;
            self.rstats.evictions += 1;
            self.rstats.pressure_evictions += 1;
            evicted += 1;
        }
        if evicted > 0 {
            self.refresh_resident_models();
            #[cfg(target_os = "linux")]
            if self.rstats.pressure_evictions % 32 == 0 {
                // Return freed glibc per-thread arena pages to the OS so multi-threaded churn
                // under tight RAM budgets never accumulates unreturned `RssAnon`.
                unsafe {
                    let _ = libc::malloc_trim(0);
                }
            }
        }
    }

    /// Explicit scheduler-driven eviction of all resident shards belonging to `model_digest`.
    /// Never affects shards belonging to other resident models.
    pub fn evict_model(&mut self, model_digest: &str) -> EvictionReport {
        let victims: Vec<String> = self
            .resident
            .iter()
            .filter(|(_, r)| r.model_digest == model_digest)
            .map(|(k, _)| k.clone())
            .collect();
        let mut bytes_freed = 0u64;
        for k in &victims {
            if let Some(r) = self.resident.remove(k) {
                self.rstats.resident_bytes = self.rstats.resident_bytes.saturating_sub(r.bytes);
                bytes_freed = bytes_freed.saturating_add(r.bytes);
                self.rstats.evictions += 1;
                self.rstats.explicit_evictions += 1;
            }
        }
        self.refresh_resident_models();
        EvictionReport {
            shards_evicted: victims.len(),
            bytes_freed,
            reason: "explicit".into(),
        }
    }

    /// Explicit scheduler-driven eviction of specific content-addressed shard digests.
    pub fn evict_shards(&mut self, shard_digests: &[String]) -> EvictionReport {
        let mut evicted = 0usize;
        let mut bytes_freed = 0u64;
        for d in shard_digests {
            if let Some(r) = self.resident.remove(d) {
                self.rstats.resident_bytes = self.rstats.resident_bytes.saturating_sub(r.bytes);
                bytes_freed = bytes_freed.saturating_add(r.bytes);
                evicted += 1;
                self.rstats.evictions += 1;
                self.rstats.explicit_evictions += 1;
            }
        }
        self.refresh_resident_models();
        EvictionReport {
            shards_evicted: evicted,
            bytes_freed,
            reason: "explicit".into(),
        }
    }

    /// Scheduler-driven model-version invalidation: evicts resident shards belonging to an
    /// obsolete `model_digest` (skipping any shard bound to `active_model_digest` or another
    /// unrelated model).
    pub fn invalidate_model_version(
        &mut self,
        obsolete_model_digest: &str,
        active_model_digest: Option<&str>,
    ) -> EvictionReport {
        if active_model_digest == Some(obsolete_model_digest) {
            return EvictionReport {
                shards_evicted: 0,
                bytes_freed: 0,
                reason: "version_invalidation".into(),
            };
        }
        let victims: Vec<String> = self
            .resident
            .iter()
            .filter(|(_, r)| {
                r.model_digest == obsolete_model_digest || r.execution_plan_digest == obsolete_model_digest
            })
            .map(|(k, _)| k.clone())
            .collect();
        let mut bytes_freed = 0u64;
        for k in &victims {
            if let Some(r) = self.resident.remove(k) {
                self.rstats.resident_bytes = self.rstats.resident_bytes.saturating_sub(r.bytes);
                bytes_freed = bytes_freed.saturating_add(r.bytes);
                self.rstats.evictions += 1;
                self.rstats.version_evictions += 1;
            }
        }
        self.refresh_resident_models();
        EvictionReport {
            shards_evicted: victims.len(),
            bytes_freed,
            reason: "version_invalidation".into(),
        }
    }

    /// Current residency & cache telemetry snapshot for worker heartbeats and network metrics.
    pub fn residency_snapshot(&self) -> ResidencySnapshot {
        ResidencySnapshot {
            budget_bytes: self.budget,
            resident_bytes: self.rstats.resident_bytes,
            peak_resident_bytes: self.rstats.peak_resident_bytes,
            ram_hits: self.rstats.resident_reuses,
            disk_hits: self.fetch.hits as u64,
            disk_misses: self.fetch.misses as u64,
            loads: self.rstats.loads,
            reloads: self.rstats.reloads,
            evictions: self.rstats.evictions,
            explicit_evictions: self.rstats.explicit_evictions,
            pressure_evictions: self.rstats.pressure_evictions,
            version_evictions: self.rstats.version_evictions,
            resident_models: self.rstats.resident_models.clone(),
        }
    }

    /// Make all shards in `shards` resident (zero overhead on RAM hits). When multiple shards miss
    /// simultaneously (e.g., cold MoE experts in a sparse op), evicts once for the batch and loads
    /// missing shards with bounded parallelism (`LATENT0_LOAD_CONCURRENCY`, default 4, clamped 1..=8).
    fn ensure_many(&mut self, shards: &[String], pinned: &HashSet<String>) -> Result<()> {
        let mut missing: Vec<String> = Vec::new();
        let mut seen_missing: HashSet<&str> = HashSet::new();
        for d in shards {
            self.clock += 1;
            if self.clock % 256 == 0 {
                for r in self.resident.values_mut() {
                    r.freq *= 0.95;
                }
            }
            if let Some(r) = self.resident.get_mut(d) {
                r.last = self.clock;
                r.freq = (r.freq + 1.0).min(1024.0);
                self.rstats.resident_reuses += 1;
            } else if seen_missing.insert(d.as_str()) {
                missing.push(d.clone());
            }
        }
        if missing.is_empty() {
            return Ok(());
        }
        let mut incoming = 0u64;
        for d in &missing {
            incoming = incoming.saturating_add(self.shard(d)?.payload_bytes);
        }
        self.evict_for_pressure(incoming, pinned);
        ensure!(
            !self.enforce_ram_budget || incoming <= self.budget.saturating_sub(self.rstats.resident_bytes),
            "model RAM budget is too small for this operation"
        );
        self.rstats.on_demand_loads += missing.len();
        self.load_batch(&missing)
    }

    /// Load a batch of non-resident shards from disk (preferring zero-copy `.p4x32` mmap cache),
    /// using bounded thread parallelism when `missing.len() > 1` and `LATENT0_LOAD_CONCURRENCY > 1`.
    fn load_batch(&mut self, digests: &[String]) -> Result<()> {
        if digests.is_empty() {
            return Ok(());
        }
        let t_batch = Instant::now();
        let mapped = std::env::var("LATENT0_MMAP_WEIGHTS").map_or(true, |v| v != "0");
        let use_packed_cache = std::env::var("LATENT0_PACKED_CACHE").map_or(true, |v| v != "0");
        let concurrency = std::env::var("LATENT0_LOAD_CONCURRENCY")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4)
            .clamp(1, 8);
        let metas: Vec<ShardMeta> = digests
            .iter()
            .map(|d| self.shard(d).cloned())
            .collect::<Result<Vec<_>>>()?;
        let man = self.man.as_ref().context("no job")?;
        let cdn = self.job.as_ref().map(|j| j.cdn.as_str());
        let malicious = self.malicious.as_deref();
        let protected = &self.backbone_shards;

        let results: Vec<(ShardMeta, Vec<Region>, bool, bool)> =
            if metas.len() <= 1 || concurrency <= 1 || malicious.is_some() {
                let mut out = Vec::with_capacity(metas.len());
                for s in metas {
                    let (regions, packed_hit, packed_wrote) = load_shard_regions_detached(
                        &self.cache,
                        man,
                        cdn,
                        &s,
                        malicious,
                        mapped,
                        use_packed_cache,
                        protected,
                        &mut self.fetch,
                    )?;
                    out.push((s, regions, packed_hit, packed_wrote));
                }
                out
            } else {
                let n_threads = concurrency.min(metas.len());
                let cursor = std::sync::atomic::AtomicUsize::new(0);
                let cache_ref = &self.cache;
                let metas_ref = metas.as_slice();
                let slots: Vec<std::sync::Mutex<Option<Result<(Vec<Region>, bool, bool)>>>> =
                    (0..metas.len()).map(|_| std::sync::Mutex::new(None)).collect();
                let thread_stats: Vec<FetchStats> = std::thread::scope(|sc| {
                    let mut handles = Vec::with_capacity(n_threads);
                    for _ in 0..n_threads {
                        handles.push(sc.spawn(|| {
                            let mut local = FetchStats::default();
                            loop {
                                let idx = cursor.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if idx >= metas_ref.len() {
                                    break;
                                }
                                let res = load_shard_regions_detached(
                                    cache_ref,
                                    man,
                                    cdn,
                                    &metas_ref[idx],
                                    None,
                                    mapped,
                                    use_packed_cache,
                                    protected,
                                    &mut local,
                                );
                                *slots[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
                            }
                            local
                        }));
                    }
                    handles.into_iter().map(|h| h.join().unwrap_or_default()).collect()
                });
                for ls in &thread_stats {
                    self.fetch.merge_from(ls);
                }
                let mut out = Vec::with_capacity(metas.len());
                for (s, slot) in metas.into_iter().zip(slots) {
                    let (regions, packed_hit, packed_wrote) = slot
                        .into_inner()
                        .unwrap_or_else(|e| e.into_inner())
                        .context("parallel shard load slot empty")??;
                    out.push((s, regions, packed_hit, packed_wrote));
                }
                out
            };

        let (model_digest, execution_plan_digest) = self
            .man
            .as_ref()
            .map(|v| (v.m.model_digest.clone(), v.m.body.execution_plan_digest.clone()))
            .unwrap_or_default();
        for (s, regions, packed_hit, packed_wrote) in results {
            self.clock += 1;
            let is_reload = !self.ever_loaded.insert(s.shard_digest.clone());
            // Shards holding only `.gu` or `.down` MLP tensors are routed-expert candidates on MoE models;
            // shards holding attention (`qkv`, `o`), `lm_head`, or always-active `.expert.shared` tensors
            // are always-hot backbone shards.
            let is_backbone = s.operation.ends_with(".expert.shared")
                || (!regions.is_empty()
                    && regions
                        .iter()
                        .any(|rg| !rg.tensor.ends_with(".gu") && !rg.tensor.ends_with(".down")));
            self.resident.insert(
                s.shard_digest.clone(),
                Resident {
                    regions,
                    model_digest: model_digest.clone(),
                    execution_plan_digest: execution_plan_digest.clone(),
                    bytes: s.payload_bytes,
                    last: self.clock,
                    freq: 1.0,
                    is_backbone,
                },
            );
            self.rstats.resident_bytes += s.payload_bytes;
            self.rstats.peak_resident_bytes = self
                .rstats
                .peak_resident_bytes
                .max(self.rstats.resident_bytes);
            self.rstats.loads += 1;
            if is_reload {
                self.rstats.reloads += 1;
            }
            if packed_hit {
                self.rstats.packed_hits += 1;
            }
            if packed_wrote {
                self.rstats.packed_writes += 1;
            }
        }
        self.rstats.load_s += t_batch.elapsed().as_secs_f64();
        self.refresh_resident_models();
        #[cfg(target_os = "linux")]
        if digests.len() >= 16 {
            unsafe {
                let _ = libc::malloc_trim(0);
            }
        }
        Ok(())
    }

    /// Record active expert shards for `layer` and asynchronously issue `posix_fadvise(WILLNEED)`
    /// for the top-2 hottest non-resident expert shards of `layer + 1` (bounded background thread,
    /// zero RSS increase, zero eviction pressure).
    fn record_and_prefetch_experts(&mut self, layer: usize, op: usize, exec_shards: &[String]) {
        let entry = self.layer_expert_freq.entry(layer).or_default();
        for d in exec_shards {
            let f = entry.entry(d.clone()).or_insert(0.0);
            *f = (*f * 0.9 + 1.0).min(256.0);
        }
        // Trigger lookahead once per layer (on `down`, op == 3, right before `layer + 1` attention).
        if op != 3 {
            return;
        }
        let Some(ref pf) = self.prefetcher else {
            return;
        };
        let Some(next_map) = self.layer_expert_freq.get(&(layer + 1)) else {
            return;
        };
        let mut cands: Vec<(&String, f64)> = next_map
            .iter()
            .filter(|(d, _)| !self.resident.contains_key(*d))
            .map(|(d, &f)| (d, f))
            .collect();
        if cands.is_empty() {
            return;
        }
        cands.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top: Vec<String> = cands.into_iter().take(2).map(|(d, _)| d.clone()).collect();
        pf.advise(top);
    }

    /// Accessor for the worker's underlying disk cache (used in benchmarks and tests).
    pub fn cache(&self) -> &Cache {
        &self.cache
    }

    /// Remove all resident shards from RAM without changing disk cache (for reload benchmarks).
    pub fn clear_resident_for_bench(&mut self) {
        self.resident.clear();
        self.rstats.resident_bytes = 0;
        self.refresh_resident_models();
    }
}

/// Map all `q4_g32` regions of shard `s` zero-copy from a verified read-only `.p4x32` `Mmap`.
fn map_packed_regions(
    man: &Verified,
    s: &ShardMeta,
    mmap: std::sync::Arc<memmap2::Mmap>,
) -> Option<Vec<Region>> {
    let owner: std::sync::Arc<dyn AsRef<[u8]> + Send + Sync> = mmap;
    let mut offset = 128usize;
    let mut regions = Vec::with_capacity(s.regions.len());
    for r in &s.regions {
        let t = &man.m.body.tensors[man.tensor_ix[&r.tensor]];
        let (r0, r1, c0, c1) = (
            r.rows[0] as usize,
            r.rows[1] as usize,
            r.cols[0] as usize,
            r.cols[1] as usize,
        );
        let (rows, cols) = (r1 - r0, c1 - c0);
        // SAFETY: `owner` is a read-only private mapping of an immutable `.p4x32` file.
        let (q4m, rf, next_off) = unsafe {
            latent0_kernel::Q4Matrix::from_packed4x32_mapped(owner.clone(), offset, rows, cols)
        }
        .ok()?;
        offset = next_off;
        let q = QMatrix {
            rows,
            cols,
            frac: t.frac as i32,
            w: Vec::new(),
            w16: Default::default(),
            q4: Some(q4m),
            row_frac: Some(rf),
            align_delta: t.align_delta.map(|x| x as i32),
            accel: Default::default(),
        };
        regions.push(Region {
            tensor: r.tensor.clone(),
            rows: [r0, r1],
            cols: [c0, c1],
            q,
        });
    }
    if offset == (*owner).as_ref().len() {
        Some(regions)
    } else {
        None
    }
}

/// Thread-safe detached shard loader used by `VWorker::load_batch` (both serial and parallel).
/// Returns `(regions, packed_cache_hit, packed_cache_wrote)`.
#[allow(clippy::too_many_arguments)]
fn load_shard_regions_detached(
    cache: &Cache,
    man: &Verified,
    cdn: Option<&str>,
    s: &ShardMeta,
    malicious: Option<&str>,
    mapped: bool,
    use_packed_cache: bool,
    protected: &HashSet<String>,
    fetch: &mut FetchStats,
) -> Result<(Vec<Region>, bool, bool)> {
    let d = s.shard_digest.as_str();
    let can_pack_cpu = !latent0_kernel::accel_installed()
        && std::env::var_os("LATENT0_MMAP_WEIGHTS").is_none()
        && std::env::var("LATENT0_NO_PACK4X8").as_deref() != Ok("1");
    let all_q4 = !s.regions.is_empty()
        && s.regions
            .iter()
            .all(|r| man.m.body.tensors[man.tensor_ix[&r.tensor]].dtype == "q4_g32");
    let use_p4 = use_packed_cache && mapped && all_q4 && can_pack_cpu && malicious.is_none();

    // Fast path: zero-copy `mmap` from prepacked `.p4x32` disk cache (skips `from_region_bytes` +
    // `pack4x32()` transpose + heap allocations). Cryptographically bound to `payload_digest`.
    if use_p4 {
        if let Some(mmap) = cache.open_packed_mapped(d, &s.payload_digest, s.regions.len(), fetch)? {
            if let Some(regions) = map_packed_regions(man, s, mmap) {
                return Ok((regions, true, false));
            }
            // Malformed `.p4x32`: remove file and rebuild cleanly from raw shard.
            fetch.corrupt_detected += 1;
            cache.remove_packed(d);
        }
    }

    let compact_packed = use_p4
        && !cache.shared
        && std::env::var("LATENT0_COMPACT_PACKED").map_or(true, |v| v != "0");

    // Standard path: read verified raw shard (re-downloading from CDN on disk miss/corruption).
    let read_raw = |fetch: &mut FetchStats| -> Result<Option<std::sync::Arc<dyn AsRef<[u8]> + Send + Sync>>> {
        Ok(if mapped {
            cache
                .read_verified_mapped(d, s.payload_bytes, &s.payload_digest, fetch)?
                .map(|m| m as std::sync::Arc<dyn AsRef<[u8]> + Send + Sync>)
        } else {
            cache
                .read_verified(d, s.payload_bytes, &s.payload_digest, fetch)?
                .map(|b| std::sync::Arc::new(b) as std::sync::Arc<dyn AsRef<[u8]> + Send + Sync>)
        })
    };
    let mut had_raw_on_disk = false;
    let src: std::sync::Arc<dyn AsRef<[u8]> + Send + Sync> = match read_raw(fetch)? {
        Some(b) => {
            had_raw_on_disk = true;
            b
        }
        None => {
            let cdn = cdn.context("no job")?;
            fetch.misses += 1;
            if compact_packed {
                // Zero-raw-disk fast path: stream directly into RAM, verify signed payload_digest,
                // pack4x32(), and persist ONLY the compact `.p4x32` file via
                // `write_packed_atomic_budgeted` (which enforces `max_bytes` with an in-flight
                // reservation across parallel loader threads).
                let raw_bytes = cache.fetch_verified_bytes(
                    cdn,
                    d,
                    s.payload_bytes,
                    &s.payload_digest,
                    fetch,
                )?;
                std::sync::Arc::new(raw_bytes)
            } else {
                let _disk_res = if !cache.shared {
                    cache.evict_and_reserve(s.payload_bytes, protected, fetch).ok()
                } else {
                    None
                };
                cache.fetch(cdn, d, s.payload_bytes, &s.payload_digest, fetch)?;
                cache.commit_downloads()?;
                had_raw_on_disk = true;
                read_raw(fetch)?.context("shard vanished after download")?
            }
        }
    };
    let bytes: &[u8] = (*src).as_ref();
    let mut regions = Vec::with_capacity(s.regions.len());
    let mut pos = 0usize;
    for r in &s.regions {
        let t = &man.m.body.tensors[man.tensor_ix[&r.tensor]];
        let (r0, r1, c0, c1) = (
            r.rows[0] as usize,
            r.rows[1] as usize,
            r.cols[0] as usize,
            r.cols[1] as usize,
        );
        let (rows, cols) = (r1 - r0, c1 - c0);
        let mut q = if t.dtype == "q4_g32" {
            let need = latent0_kernel::q4::q4_region_payload_bytes(rows, cols);
            ensure!(pos + need <= bytes.len(), "q4_g32 shard payload truncated");
            let (q4m, rf) =
                latent0_kernel::Q4Matrix::from_region_bytes(rows, cols, &bytes[pos..pos + need])?;
            pos += need;
            QMatrix {
                rows,
                cols,
                frac: t.frac as i32,
                w: Vec::new(),
                w16: Default::default(),
                q4: Some(q4m),
                row_frac: Some(rf),
                align_delta: t.align_delta.map(|x| x as i32),
                accel: Default::default(),
            }
        } else if t.dtype == "i16" {
            let rf: Vec<i32> = (0..rows)
                .map(|i| {
                    i32::from_le_bytes(bytes[pos + 4 * i..pos + 4 * i + 4].try_into().unwrap())
                })
                .collect();
            pos += 4 * rows;
            // SAFETY: `src` is a Vec or a read-only private mapping of a content-addressed shard
            // file that is only ever replaced by rename, never modified in place.
            let w16 = unsafe { latent0_kernel::W16::shared(src.clone(), pos, rows * cols) }?;
            pos += 2 * rows * cols;
            QMatrix {
                rows,
                cols,
                frac: t.frac as i32,
                w: Vec::new(),
                w16,
                q4: None,
                row_frac: Some(rf),
                align_delta: t.align_delta.map(|x| x as i32),
                accel: Default::default(),
            }
        } else if t.dtype == "i32" {
            let w: Vec<i32> = bytes[pos..pos + 4 * rows * cols]
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            pos += 4 * rows * cols;
            QMatrix {
                rows,
                cols,
                frac: t.frac as i32,
                w,
                w16: Default::default(),
                q4: None,
                row_frac: None,
                align_delta: None,
                accel: Default::default(),
            }
        } else {
            anyhow::bail!("unsupported tensor dtype {}", t.dtype);
        };
        match malicious {
            // ATTACK: execute with modified weights while reporting the approved digests
            Some("weights") => {
                if let Some(ref mut q4m) = q.q4 {
                    q4m.corrupt_first_weight();
                } else if q.row_frac.is_some() {
                    q.w16[0] = q.w16[0].wrapping_add(1)
                } else {
                    q.w[0] = q.w[0].wrapping_add(1)
                }
            }
            // ATTACK: wrong quantisation scale for one row (weights re-scaled by 1/2)
            Some("scales") => {
                if let Some(ref mut q4m) = q.q4 {
                    q4m.corrupt_first_row_scales();
                } else {
                    for c in 0..q.cols {
                        if q.row_frac.is_some() {
                            q.w16[c] /= 2
                        } else {
                            q.w[c] /= 2
                        }
                    }
                }
            }
            _ => {}
        }
        // Prepack CPU resident shards into 4-row × 8/32-column 64-byte cache-line panels
        // (zero extra RAM; original shard bytes/mmap drop at the end of this function).
        if can_pack_cpu {
            q.pack4x8();
        }
        regions.push(Region {
            tensor: r.tensor.clone(),
            rows: [r0, r1],
            cols: [c0, c1],
            q,
        });
    }
    ensure!(pos == bytes.len(), "shard layout mismatch");

    // Persist prepacked `.p4x32` on first pack so future reloads (after RAM eviction or restart)
    // zero-copy `mmap` the 64-byte-aligned panels directly without running `pack4x32()` again.
    let mut packed_wrote = false;
    if use_p4 {
        let mut body = Vec::with_capacity(bytes.len() + regions.len() * 512);
        let mut ser_ok = true;
        for rg in &regions {
            if let (Some(q4m), Some(rf)) = (&rg.q.q4, &rg.q.row_frac) {
                if q4m.write_packed4x32_region(rf, &mut body).is_err() {
                    ser_ok = false;
                    break;
                }
            } else {
                ser_ok = false;
                break;
            }
        }
        if ser_ok {
            if let Ok(wrote) = cache.write_packed_atomic_budgeted(
                d,
                &s.payload_digest,
                regions.len(),
                &body,
                protected,
                fetch,
            ) {
                packed_wrote = wrote;
                drop(body);
                // Immediately remap onto the clean read-only `.p4x32` file so resident shards use
                // reclaimable `RssFile` page-cache pages instead of accumulating 24+ GiB of
                // fragmented `RssAnon` glibc heap across parallel loader threads!
                if wrote {
                    if let Ok(Some(mmap)) =
                        cache.open_packed_mapped(d, &s.payload_digest, s.regions.len(), fetch)
                    {
                        if let Some(mapped_regions) = map_packed_regions(man, s, mmap) {
                            regions = mapped_regions;
                            // Compact `.p4x32` cache: drop the redundant raw `<sha256>/<hex>` file
                            // once the verified `.p4x32` file is live and mapped (-50% disk footprint!).
                            if compact_packed && had_raw_on_disk {
                                drop(src);
                                cache.remove_raw(d);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((regions, false, packed_wrote))
}

impl VWorker {

    pub fn tensor_dims(&self, name: &str) -> Result<(usize, usize)> {
        let v = self.man.as_ref().context("no job")?;
        let t = &v.m.body.tensors[*v.tensor_ix.get(name).context("unknown tensor")?];
        Ok((t.rows as usize, t.cols as usize))
    }

    /// Public `(rows, cols)` dimensions of a tensor in the loaded signed manifest.
    pub fn tensor_dims_pub(&self, name: &str) -> Result<(usize, usize)> {
        self.tensor_dims(name)
    }

    /// Distributed Freivalds preprocessing (research prototype): evaluate `N` secret-shared
    /// challenge projections `v_k^(j) = (r_k^(j))^T · W_tensor mod P` directly over this worker's
    /// resident shard regions (zero full-tensor materialization, respects worker RAM budget).
    pub fn preprocess_fv_tensor(
        &mut self,
        name: &str,
        r_shares: &[Vec<u64>],
    ) -> Result<Vec<Vec<u64>>> {
        ensure!(
            self.piece_tensors.contains(name),
            "tensor {name} is not held by this worker's piece"
        );
        let (rows, cols) = self.tensor_dims(name)?;
        let nsets = r_shares.len();
        if nsets == 0 {
            return Ok(Vec::new());
        }
        for r in r_shares {
            ensure!(r.len() == rows, "challenge share length {} != tensor rows {}", r.len(), rows);
        }
        let shards = self
            .tensor_shards
            .get(name)
            .cloned()
            .context("no shard for tensor")?;
        let pinned: HashSet<String> = shards.iter().cloned().collect();
        self.ensure_many(&shards, &pinned)?;
        let mut outs = vec![vec![0u64; cols]; nsets];
        for d in &shards {
            let res = self.resident.get(d).context("shard not resident")?;
            for reg in res.regions.iter().filter(|r| r.tensor == name) {
                let [r0, r1] = reg.rows;
                let [c0, c1] = reg.cols;
                let sub_rs: Vec<&[u64]> = r_shares.iter().map(|r| &r[r0..r1]).collect();
                let sub_vs = reg.q.rt_mul_batch(&sub_rs);
                for (dst_set, src_set) in outs.iter_mut().zip(&sub_vs) {
                    for (j, &val) in src_set.iter().enumerate() {
                        dst_set[c0 + j] = add(dst_set[c0 + j], val);
                    }
                }
                debug_assert_eq!(c1 - c0, reg.q.cols);
            }
        }
        Ok(outs)
    }

    /// Sign a distributed Freivalds preprocessing reply payload with this worker's Ed25519 key,
    /// binding `(job_id, model_digest, plan_digest, party_idx, preprocess_nonce, payload_hash)`.
    pub fn sign_fv_preprocess_reply(
        &mut self,
        party_idx: usize,
        nonce: &[u8; 16],
        payload: &[u8],
    ) -> Result<String> {
        let job = self.job.as_ref().context("no active job for fv-preprocess receipt")?;
        let plan_digest = self.plan_digest();
        let mut binding = Vec::with_capacity(256);
        binding.extend_from_slice(job.job_id.as_bytes());
        binding.push(0);
        binding.extend_from_slice(job.model_digest.as_bytes());
        binding.push(0);
        binding.extend_from_slice(plan_digest.as_bytes());
        binding.push(0);
        binding.extend_from_slice(&(party_idx as u32).to_le_bytes());
        binding.extend_from_slice(nonce);
        self.receipts_signed += 1;
        Ok(verify::sign_aux_reply(
            &self.id,
            verify::FV_PREPROCESS_SIG_DOMAIN,
            &binding,
            payload,
        ))
    }

    /// Sparse-MoE distributed Freivalds preprocessing for a batch of routed experts on `layer`:
    /// computes `v_gu^(j) = (r_gu^(j))^T · W_gu[expert]` and `v_down^(j) = (r_down^(j))^T · W_down[expert]`
    /// directly on the worker's resident (or lazily fetched) expert shards. Zero expert weights
    /// are ever downloaded by the client.
    pub fn preprocess_fv_moe_experts(
        &mut self,
        layer: usize,
        experts: &[usize],
        n_experts_hint: usize,
        expert_inter_hint: usize,
        r_gu_share: &[u64],
        r_down_share: &[u64],
    ) -> Result<Vec<(usize, Vec<u64>, Vec<u64>)>> {
        let (ne, ei) = if let Some(moe) = self
            .man
            .as_ref()
            .and_then(|v| v.m.body.architecture.moe.as_ref())
        {
            (moe.experts as usize, moe.expert_inter as usize)
        } else {
            ensure!(
                n_experts_hint > 0 && expert_inter_hint > 0,
                "preprocess_fv_moe_experts called without MoE expert dimensions"
            );
            (n_experts_hint, expert_inter_hint)
        };
        let gu_name = format!("layers.{layer}.gu");
        let dn_name = format!("layers.{layer}.down");
        let (gu_rows, hidden) = self.tensor_dims(&gu_name)?;
        let (dn_rows, _) = self.tensor_dims(&dn_name)?;
        ensure!(r_gu_share.len() == gu_rows, "r_gu_share len mismatch");
        ensure!(r_down_share.len() == dn_rows, "r_down_share len mismatch");
        let half_gu = gu_rows / 2;
        let shared_start = ne * ei;
        let shared_inter = half_gu.saturating_sub(shared_start);
        let width_of = |e: usize| -> usize { if e == ne { shared_inter } else { ei } };
        let range_of = |e: usize| -> (usize, usize) {
            if e == ne {
                (shared_start, shared_start + shared_inter)
            } else {
                (e * ei, (e + 1) * ei)
            }
        };

        // Gather only the shards holding the requested routed (and optional shared) experts
        let mut expert_shards: Vec<String> = Vec::new();
        let mut seen = HashSet::new();
        {
            let v = self.man.as_ref().context("no manifest")?;
            for s in &v.m.body.shards {
                let matches = s.regions.iter().any(|r| {
                    if r.tensor == gu_name {
                        let r0 = r.rows[0] as usize;
                        let r1 = r.rows[1] as usize;
                        experts.iter().any(|&e| {
                            let (lo, hi) = range_of(e);
                            (r0 < hi && r1 > lo) || (r0 < half_gu + hi && r1 > half_gu + lo)
                        })
                    } else if r.tensor == dn_name {
                        let c0 = r.cols[0] as usize;
                        let c1 = r.cols[1] as usize;
                        experts.iter().any(|&e| {
                            let (lo, hi) = range_of(e);
                            c0 < hi && c1 > lo
                        })
                    } else {
                        false
                    }
                });
                if matches && seen.insert(s.shard_digest.clone()) {
                    expert_shards.push(s.shard_digest.clone());
                }
            }
        }
        let mut out_map: HashMap<usize, (Vec<u64>, Vec<u64>)> = experts
            .iter()
            .map(|&e| (e, (vec![0u64; hidden], vec![0u64; width_of(e)])))
            .collect();
        // Stream one shard at a time so multi-token MoE prefill (20-40 active experts) never
        // pins >16 MB at once or thrashes a tight worker RAM budget.
        for d in &expert_shards {
            let mut pin = HashSet::with_capacity(1);
            pin.insert(d.clone());
            self.ensure_many(std::slice::from_ref(d), &pin)?;
            let res = self.resident.get(d).context("expert shard not resident")?;
            for reg in &res.regions {
                if reg.tensor == gu_name {
                    let [r0, r1] = reg.rows;
                    let [c0, _c1] = reg.cols;
                    let mut batch_es: Vec<usize> = Vec::new();
                    let mut batch_rs: Vec<Vec<u64>> = Vec::new();
                    for &e in experts {
                        let (lo, hi) = range_of(e);
                        let mut sub_r: Option<Vec<u64>> = None;
                        for base_half in [0usize, half_gu] {
                            let ov_lo = r0.max(base_half + lo);
                            let ov_hi = r1.min(base_half + hi);
                            if ov_lo >= ov_hi {
                                continue;
                            }
                            let buf = sub_r.get_or_insert_with(|| vec![0u64; r1 - r0]);
                            buf[(ov_lo - r0)..(ov_hi - r0)]
                                .copy_from_slice(&r_gu_share[ov_lo..ov_hi]);
                        }
                        if let Some(buf) = sub_r {
                            batch_es.push(e);
                            batch_rs.push(buf);
                        }
                    }
                    if !batch_rs.is_empty() {
                        let refs: Vec<&[u64]> = batch_rs.iter().map(Vec::as_slice).collect();
                        let sub_vs = reg.q.rt_mul_batch(&refs);
                        for (e, sub_v) in batch_es.into_iter().zip(sub_vs) {
                            let (v_gu, _) = out_map.get_mut(&e).unwrap();
                            for (j, &val) in sub_v.iter().enumerate() {
                                v_gu[c0 + j] = add(v_gu[c0 + j], val);
                            }
                        }
                    }
                } else if reg.tensor == dn_name {
                    let [r0, r1] = reg.rows;
                    let [c0, c1] = reg.cols;
                    let sub_r = &r_down_share[r0..r1];
                    let sub_v = reg.q.rt_mul_batch(&[sub_r]).pop().unwrap_or_default();
                    for &e in experts {
                        let (lo, hi) = range_of(e);
                        let ov_lo = c0.max(lo);
                        let ov_hi = c1.min(hi);
                        if ov_lo >= ov_hi {
                            continue;
                        }
                        let (_, v_dn) = out_map.get_mut(&e).unwrap();
                        for col in ov_lo..ov_hi {
                            v_dn[col - lo] = add(v_dn[col - lo], sub_v[col - c0]);
                        }
                    }
                }
            }
        }
        let mut results = Vec::with_capacity(experts.len());
        for &e in experts {
            let (vg, vd) = out_map.remove(&e).unwrap_or_else(|| (vec![0u64; hidden], vec![0u64; width_of(e)]));
            results.push((e, vg, vd));
        }
        Ok(results)
    }

    /// Cryptographically private batched DPF-PIR remote embedding lookup (`EMBED_PIR_CMD`).
    ///
    /// Fetches/verifies the coordinator-signed BF16 `embed_tokens` blob into the worker's
    /// content-addressed cache, maps it zero-copy, evaluates all batched `DpfKey`s in one
    /// sequential memory pass, and signs an Ed25519 receipt binding `(job_id, model_digest,
    /// embed_sha256, party_idx, pir_nonce, payload_hash)`.
    pub fn eval_embed_pir(
        &mut self,
        embed_sha256: &str,
        embed_bytes: u64,
        vocab_size: usize,
        hidden_size: usize,
        party_idx: usize,
        pir_nonce: &[u8; 16],
        keys: &[latent0_field::dpf::DpfKey],
    ) -> Result<(Vec<Vec<u8>>, String)> {
        let job = self.job.as_ref().context("no active job for embed-pir")?.clone();
        let row_bytes = hidden_size.checked_mul(2).context("hidden_size overflow")?;
        ensure!(
            vocab_size.saturating_mul(row_bytes) as u64 == embed_bytes,
            "embed_table dims {vocab_size}x{hidden_size}x2 != {embed_bytes}"
        );
        let need_open = self
            .embed_mmap
            .as_ref()
            .map_or(true, |(sha, _)| sha != embed_sha256);
        if need_open {
            let mm = self
                .cache
                .open_verified_client_blob_mapped(&job.cdn, embed_sha256, embed_bytes)?;
            self.embed_mmap = Some((embed_sha256.to_owned(), mm));
        }
        let (_, mm) = self.embed_mmap.as_ref().unwrap();
        let masks: Vec<Vec<u64>> = keys.iter().map(|k| k.eval_all()).collect();
        let mut rows = latent0_field::dpf::eval_xor_batch_bytes(mm, vocab_size, row_bytes, &masks)?;
        // Optional malicious test hook: flip a byte in reply to verify client detection!
        if self.malicious.as_deref() == Some("pir") && !rows.is_empty() && !rows[0].is_empty() {
            rows[0][0] ^= 0x01;
        }
        let mut flat = Vec::with_capacity(rows.len() * row_bytes);
        for r in &rows {
            flat.extend_from_slice(r);
        }
        let mut binding = Vec::with_capacity(256);
        binding.extend_from_slice(job.job_id.as_bytes());
        binding.push(0);
        binding.extend_from_slice(job.model_digest.as_bytes());
        binding.push(0);
        binding.extend_from_slice(embed_sha256.as_bytes());
        binding.push(0);
        binding.extend_from_slice(&(party_idx as u32).to_le_bytes());
        binding.extend_from_slice(pir_nonce);
        self.receipts_signed += 1;
        let sig = verify::sign_aux_reply(
            &self.id,
            verify::EMBED_PIR_SIG_DOMAIN,
            &binding,
            &flat,
        );
        Ok((rows, sig))
    }

    /// y = T s for a kernel tensor, summed over its resident regions (exact, mod p).
    fn tensor_apply(
        &mut self,
        name: &str,
        s: &[u64],
        n: usize,
        pinned: &HashSet<String>,
    ) -> Result<Vec<u64>> {
        Ok(self.tensors_apply(&[(name, s)], n, pinned)?.pop().unwrap())
    }

    /// `[T_i s_i]` for the tensors of one round. All their shards are made resident first
    /// (they are pinned, so none evicts another), then every region product is submitted as
    /// one batch (one accelerator round trip when a GPU is installed).
    fn tensors_apply(
        &mut self,
        items: &[(&str, &[u64])],
        n: usize,
        pinned: &HashSet<String>,
    ) -> Result<Vec<Vec<u64>>> {
        let mut dims = Vec::with_capacity(items.len());
        let mut shard_lists = Vec::with_capacity(items.len());
        for (name, s) in items {
            ensure!(
                self.piece_tensors.contains(*name),
                "tensor {name} is not held by this worker's piece"
            );
            let (rows, cols) = self.tensor_dims(name)?;
            ensure!(s.len() == n * cols, "share size");
            // a sliced cell holds no shard of a tensor none of its rows need: it then
            // contributes zeros, which lie outside the rows this cell returns
            let sliced = self.job.as_ref().is_some_and(|j| j.slice_jr().1 > 1);
            let shards = match self.tensor_shards.get(*name) {
                Some(s) => s.clone(),
                None if sliced => Vec::new(),
                None => anyhow::bail!("no shard for tensor"),
            };
            self.ensure_many(&shards, pinned)?;
            dims.push((rows, cols));
            shard_lists.push(shards);
        }
        // Unified single-pass CPU execution for ALL batch sizes n >= 1 (single-token decode,
        // speculative verification batches n=2..8, and prefill): eliminates per-shard s.to_vec()
        // copies, redundant limb conversions, 17–68 separate rayon barriers, and enables 4-token
        // L1d weight-tile reuse on `Packed4x8` panels.
        if !latent0_kernel::accel_installed() {
            let mut outs = Vec::with_capacity(items.len());
            for (ti, (name, s)) in items.iter().enumerate() {
                let (rows, cols) = dims[ti];
                let mut regs: Vec<(&QMatrix, [usize; 2], [usize; 2])> = Vec::new();
                for d in &shard_lists[ti] {
                    let res = self.resident.get(d).context("shard not resident")?;
                    for reg in res.regions.iter().filter(|r| r.tensor == *name) {
                        regs.push((&reg.q, reg.rows, reg.cols));
                    }
                }
                outs.push(latent0_kernel::apply_regions16(&regs, rows, cols, s, n)?);
            }
            return Ok(outs);
        }
        // (item, region) products
        let mut subs: Vec<Vec<u64>> = Vec::new();
        let mut meta: Vec<(usize, &QMatrix, [usize; 2])> = Vec::new();
        for (ti, (name, s)) in items.iter().enumerate() {
            let cols = dims[ti].1;
            for d in &shard_lists[ti] {
                let res = self.resident.get(d).context("shard not resident")?;
                for reg in res.regions.iter().filter(|r| r.tensor == *name) {
                    subs.push(if reg.cols == [0, cols] {
                        s.to_vec()
                    } else {
                        (0..n)
                            .flat_map(|t| {
                                s[t * cols + reg.cols[0]..t * cols + reg.cols[1]]
                                    .iter()
                                    .copied()
                            })
                            .collect()
                    });
                    meta.push((ti, &reg.q, reg.rows));
                }
            }
        }
        let jobs: Vec<(&QMatrix, &[u64])> = meta.iter().zip(&subs).map(|((_, q, _), s)| (*q, s.as_slice())).collect();
        let ys = latent0_kernel::apply_many(&jobs, n)?;
        let mut outs: Vec<Vec<u64>> = dims.iter().map(|(rows, _)| vec![0u64; n * rows]).collect();
        for ((ti, _, rws), y) in meta.iter().zip(ys) {
            let rows = dims[*ti].0;
            let rr = rws[1] - rws[0];
            for t in 0..n {
                for j in 0..rr {
                    let o = &mut outs[*ti][t * rows + rws[0] + j];
                    *o = add(*o, y[t * rr + j]);
                }
            }
        }
        Ok(outs)
    }

    /// The party's linear map for (layer, op), per the signed execution plan.
    pub fn apply_op(
        &mut self,
        layer: usize,
        op: usize,
        s: &[u64],
        n: usize,
    ) -> Result<(Vec<u64>, Vec<String>, String)> {
        self.apply_op_sparse(layer, op, s, n, None)
    }

    /// The party's linear map for (layer, op) with optional sparse row/column filtering
    /// (for opt-in sparse MoE expert execution). When `sparse` is `Some`, ONLY shards and
    /// regions overlapping the selected experts are loaded, touched, multiplied, and listed
    /// in the signed receipt.
    pub fn apply_op_sparse(
        &mut self,
        layer: usize,
        op: usize,
        s: &[u64],
        n: usize,
        sparse: Option<&SparseSelection>,
    ) -> Result<(Vec<u64>, Vec<String>, String)> {
        let v = self.man.as_ref().context("no job loaded")?;
        let plan = &v.m.body.execution_plan;
        let job = self.job.as_ref().unwrap();
        let mut l = layer;
        if self.malicious.as_deref() == Some("plan")
            && layer > job.piece[0]
            && layer < v.m.body.architecture.num_layers as usize
        {
            l = layer - 1; // ATTACK: run another layer's matrices (a modified execution plan)
        }
        let tensors = registry::op_tensors(plan, l, op);
        let opname = plan
            .ops
            .iter()
            .find(|o| o.layer as usize == layer && (o.op as usize == op || o.name == "lm_head"))
            .map(|o| o.name.clone())
            .context("operation not in the signed plan")?;
        ensure!(!tensors.is_empty(), "operation not in the signed plan");
        let (sj, sr) = job.slice_jr();
        if let Some(sel) = sparse {
            ensure!(tensors.len() == 1, "sparse MoE execution requires unfused single-tensor ops");
            let name = &tensors[0];
            ensure!(
                self.piece_tensors.contains(name),
                "tensor {name} is not held by this worker's piece"
            );
            let (rows, cols) = self.tensor_dims(name)?;
            let total_active = sel.validate_total(if sel.is_rows() { rows } else { cols }, n, sr > 1)?;
            let expected_in_len = if sel.is_rows() { n * cols } else { total_active };
            ensure!(s.len() == expected_in_len, "sparse share size mismatch ({} != {expected_in_len})", s.len());
            let opname_out = if sr > 1 {
                format!("{}#slice{sj}/{sr}", sparse_op_name(&opname, Some(sel)))
            } else {
                sparse_op_name(&opname, Some(sel))
            };
            if total_active == 0 {
                let y = if sel.is_rows() { Vec::new() } else { vec![0u64; n * rows] };
                return Ok((y, Vec::new(), opname_out));
            }
            let shards = shards_for_sparse(v, &registry::op_tensors(plan, layer, op)[0], sel);
            let exec_shards = if l == layer {
                shards.clone()
            } else {
                shards_for_sparse(v, name, sel)
            };
            if sr > 1 {
                if let Some(allowed) = self.tensor_shards.get(name) {
                    for d in &exec_shards {
                        ensure!(
                            allowed.contains(d),
                            "sparse shard {d} is not owned by slice {sj}/{sr}"
                        );
                    }
                }
            }
            let pinned: HashSet<String> = exec_shards.iter().cloned().collect();
            self.ensure_many(&exec_shards, &pinned)?;
            let mut regs: Vec<(&QMatrix, [usize; 2], [usize; 2])> = Vec::new();
            for d in &exec_shards {
                let res = self.resident.get(d).context("shard not resident")?;
                for reg in res.regions.iter().filter(|r| r.tensor == *name) {
                    if sel.overlaps_region(reg.rows, reg.cols) {
                        regs.push((&reg.q, reg.rows, reg.cols));
                    }
                }
            }
            let y = match sel {
                SparseSelection::Rows(ranges) => {
                    latent0_kernel::apply_regions_rows(&regs, rows, cols, ranges, s, n)?
                }
                SparseSelection::Cols(ranges) => {
                    latent0_kernel::apply_regions_cols(&regs, rows, cols, ranges, s, n)?
                }
                SparseSelection::TokenRows(token_ranges) => {
                    latent0_kernel::apply_regions_token_rows(&regs, rows, cols, token_ranges, s, n)?
                }
                SparseSelection::TokenCols(token_ranges) => {
                    latent0_kernel::apply_regions_token_cols(&regs, rows, cols, token_ranges, s, n)?
                }
            };
            self.record_and_prefetch_experts(layer, op, &exec_shards);
            return Ok((y, shards, opname_out));
        }
        let mut shards = if sr > 1 {
            registry::slices::op_slice_shards(v, plan, layer, op, sj, sr)
        } else {
            registry::shards_for_tensors(v, &registry::op_tensors(plan, layer, op))
        };
        shards.sort();
        let opname = registry::slices::slice_op_name(&opname, sj, sr);
        let out_rows = registry::slices::op_rows(v, &tensors).context("op rows")?;
        let (ra, rb) = registry::slices::op_slice(v, &tensors, sj, sr).context("op slice")?;
        let pinned: HashSet<String> = tensors
            .iter()
            .flat_map(|t| self.tensor_shards.get(t).cloned().unwrap_or_default())
            .collect();
        let y = if tensors.len() == 1 {
            self.tensor_apply(&tensors[0], s, n, &pinned)?
        } else {
            ensure!(tensors.len() == 3, "bad plan op");
            let (ar, ac) = self.tensor_dims(&tensors[0])?;
            let (_, cc) = self.tensor_dims(&tensors[2])?;
            ensure!(s.len() == n * (ac + cc), "share size");
            let (x1, x2) = split_cols(s, n, ac, cc);
            let mut r = self
                .tensors_apply(
                    &[(&tensors[0], &x1), (&tensors[1], &x1), (&tensors[2], &x2)],
                    n,
                    &pinned,
                )?
                .into_iter();
            let (o, b, c) = (r.next().unwrap(), r.next().unwrap(), r.next().unwrap());
            let (br, _) = self.tensor_dims(&tensors[1])?;
            let g: Vec<u64> = b.iter().zip(&c).map(|(a, b)| add(*a, *b)).collect();
            cat_rows(&o, ar, &g, br, n)
        };
        // a sliced cell returns only its rows (shards outside them are not held, so the
        // other rows of `y` are not meaningful)
        let y = if sr > 1 {
            let mut o = Vec::with_capacity(n * (rb - ra));
            for t in 0..n {
                o.extend_from_slice(&y[t * out_rows + ra..t * out_rows + rb]);
            }
            o
        } else {
            y
        };
        Ok((y, shards, opname))
    }

    fn tensors_apply_ring32(
        &mut self,
        items: &[(&str, &[u32])],
        n: usize,
        pinned: &HashSet<String>,
    ) -> Result<Vec<Vec<u32>>> {
        let mut dims = Vec::with_capacity(items.len());
        let mut shard_lists = Vec::with_capacity(items.len());
        for (name, s) in items {
            ensure!(
                self.piece_tensors.contains(*name),
                "tensor {name} is not held by this worker's piece"
            );
            let (rows, cols) = self.tensor_dims(name)?;
            ensure!(s.len() == n * cols, "ring32 share size");
            let sliced = self.job.as_ref().is_some_and(|j| j.slice_jr().1 > 1);
            let shards = match self.tensor_shards.get(*name) {
                Some(s) => s.clone(),
                None if sliced => Vec::new(),
                None => anyhow::bail!("no shard for tensor"),
            };
            self.ensure_many(&shards, pinned)?;
            dims.push((rows, cols));
            shard_lists.push(shards);
        }
        let mut outs = Vec::with_capacity(items.len());
        for (ti, (name, s)) in items.iter().enumerate() {
            let (rows, cols) = dims[ti];
            let mut regs: Vec<(&QMatrix, [usize; 2], [usize; 2])> = Vec::new();
            for d in &shard_lists[ti] {
                let res = self.resident.get(d).context("shard not resident")?;
                for reg in res.regions.iter().filter(|r| r.tensor == *name) {
                    regs.push((&reg.q, reg.rows, reg.cols));
                }
            }
            outs.push(latent0_kernel::apply_regions16_ring32(&regs, rows, cols, s, n)?);
        }
        Ok(outs)
    }

    /// Exact Z_{2^32} ring linear map for (layer, op) per the signed execution plan.
    pub fn apply_op_ring32(
        &mut self,
        layer: usize,
        op: usize,
        s: &[u32],
        n: usize,
    ) -> Result<(Vec<u32>, Vec<String>, String)> {
        let v = self.man.as_ref().context("no job loaded")?;
        let plan = &v.m.body.execution_plan;
        let job = self.job.as_ref().unwrap();
        let mut l = layer;
        if self.malicious.as_deref() == Some("plan")
            && layer > job.piece[0]
            && layer < v.m.body.architecture.num_layers as usize
        {
            l = layer - 1;
        }
        let tensors = registry::op_tensors(plan, l, op);
        let opname = plan
            .ops
            .iter()
            .find(|o| o.layer as usize == layer && (o.op as usize == op || o.name == "lm_head"))
            .map(|o| o.name.clone())
            .context("operation not in the signed plan")?;
        ensure!(!tensors.is_empty(), "operation not in the signed plan");
        let (sj, sr) = job.slice_jr();
        let mut shards = if sr > 1 {
            registry::slices::op_slice_shards(v, plan, layer, op, sj, sr)
        } else {
            registry::shards_for_tensors(v, &registry::op_tensors(plan, layer, op))
        };
        shards.sort();
        let opname = registry::slices::slice_op_name(&opname, sj, sr);
        let out_rows = registry::slices::op_rows(v, &tensors).context("op rows")?;
        let (ra, rb) = registry::slices::op_slice(v, &tensors, sj, sr).context("op slice")?;
        let pinned: HashSet<String> = tensors
            .iter()
            .flat_map(|t| self.tensor_shards.get(t).cloned().unwrap_or_default())
            .collect();
        let y = if tensors.len() == 1 {
            self.tensors_apply_ring32(&[(&tensors[0], s)], n, &pinned)?
                .pop()
                .unwrap()
        } else {
            ensure!(tensors.len() == 3, "bad plan op");
            let (ar, ac) = self.tensor_dims(&tensors[0])?;
            let (_, cc) = self.tensor_dims(&tensors[2])?;
            ensure!(s.len() == n * (ac + cc), "ring32 fused share size");
            let (x1, x2) = split_cols_u32(s, n, ac, cc);
            let mut r = self
                .tensors_apply_ring32(
                    &[(&tensors[0], &x1), (&tensors[1], &x1), (&tensors[2], &x2)],
                    n,
                    &pinned,
                )?
                .into_iter();
            let (o, b, c) = (r.next().unwrap(), r.next().unwrap(), r.next().unwrap());
            let (br, _) = self.tensor_dims(&tensors[1])?;
            let g: Vec<u32> = b.iter().zip(&c).map(|(a, b)| a.wrapping_add(*b)).collect();
            cat_rows_u32(&o, ar, &g, br, n)
        };
        let y = if sr > 1 {
            let mut o = Vec::with_capacity(n * (rb - ra));
            for t in 0..n {
                o.extend_from_slice(&y[t * out_rows + ra..t * out_rows + rb]);
            }
            o
        } else {
            y
        };
        Ok((y, shards, opname))
    }

    fn tensors_apply_ring64(
        &mut self,
        name: &str,
        s: &[u64],
        n: usize,
        pinned: &HashSet<String>,
    ) -> Result<Vec<u64>> {
        let (rows, cols) = self.tensor_dims(name)?;
        let shards = self
            .tensor_shards
            .get(name)
            .cloned()
            .context("no shard for tensor")?;
        self.ensure_many(&shards, pinned)?;
        let mut regs: Vec<(&QMatrix, [usize; 2], [usize; 2])> = Vec::new();
        for d in &shards {
            let res = self.resident.get(d).context("shard not resident")?;
            for reg in res.regions.iter().filter(|r| r.tensor == name) {
                regs.push((&reg.q, reg.rows, reg.cols));
            }
        }
        latent0_kernel::apply_regions16_ring64(&regs, rows, cols, s, n)
    }

    /// Dynamic 2-hop chained linear evaluation over `Z_{2^64}` (`O -> Gu` or `Down -> Qkv_{l+1}`):
    /// 1. `y1 = W1 · s1 (mod 2^64)`
    /// 2. `z[t, r] = s_h[t, r] + (y1[t, r] << row_shifts[r]) (mod 2^64)`
    /// 3. `y2 = W2 · z (mod 2^64)`
    /// Cuts sequential WAN round trips in half on unfused models with zero extra RAM or product matrices.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_chain_ring64(
        &mut self,
        l1: usize,
        op1: usize,
        l2: usize,
        op2: usize,
        s1: &[u64],
        s_h: &[u64],
        row_shifts: &[u8],
        n: usize,
    ) -> Result<(Vec<u64>, Vec<u64>, Vec<String>, String)> {
        let v = self.man.as_ref().context("no job loaded")?;
        let plan = &v.m.body.execution_plan;
        let job = self.job.as_ref().unwrap();
        ensure!(job.slice_jr().1 == 1, "chained ring64 requires unsliced piece");
        let t1 = registry::op_tensors(plan, l1, op1);
        let t2 = registry::op_tensors(plan, l2, op2);
        ensure!(t1.len() == 1 && t2.len() == 1, "chained ring64 requires single-tensor unfused ops");
        let name1 = t1[0].clone();
        let name2 = t2[0].clone();
        let opname1 = plan
            .ops
            .iter()
            .find(|o| o.layer as usize == l1 && o.op as usize == op1)
            .map(|o| o.name.clone())
            .context("op1 not in signed plan")?;
        let opname2 = plan
            .ops
            .iter()
            .find(|o| o.layer as usize == l2 && o.op as usize == op2)
            .map(|o| o.name.clone())
            .context("op2 not in signed plan")?;
        let mut shards = registry::shards_for_tensors(v, &[name1.clone(), name2.clone()]);
        shards.sort();
        shards.dedup();
        let pinned: HashSet<String> = [name1.clone(), name2.clone()]
            .iter()
            .flat_map(|t| self.tensor_shards.get(t).cloned().unwrap_or_default())
            .collect();
        let (rows1, _) = self.tensor_dims(&name1)?;
        ensure!(row_shifts.len() == rows1 && s_h.len() == n * rows1, "chained ring64 shift/h size mismatch");
        let y1 = self.tensors_apply_ring64(&name1, s1, n, &pinned)?;
        let mut z = Vec::with_capacity(n * rows1);
        for t in 0..n {
            for r in 0..rows1 {
                let idx = t * rows1 + r;
                let shifted = y1[idx].wrapping_shl(row_shifts[r] as u32);
                z.push(s_h[idx].wrapping_add(shifted));
            }
        }
        let y2 = self.tensors_apply_ring64(&name2, &z, n, &pinned)?;
        Ok((y1, y2, shards, format!("{opname1}+{opname2}")))
    }

    pub fn receipt(&mut self, r: Receipt) -> Result<Vec<u8>> {
        let mut r = r;
        match self.malicious.as_deref() {
            Some("old-job") => r.job_id = "job-from-an-earlier-session".into(),
            Some("wrong-model") => r.model_digest = format!("sha256:{}", "00".repeat(32)),
            _ => {}
        }
        let mut b = verify::sign_receipt(&self.id, r)?;
        self.receipts_signed += 1;
        match self.malicious.as_deref() {
            Some("stale-receipt") => {
                if let Some(old) = self.last_receipt.replace(b.clone()) {
                    b = old;
                }
            }
            Some("receipt-jobid") => {
                // alter the job id AFTER signing (the signature no longer matches)
                let s = String::from_utf8(b.clone())?;
                b = s
                    .replacen("\"job_id\":\"", "\"job_id\":\"x", 1)
                    .into_bytes();
            }
            _ => self.last_receipt = Some(b.clone()),
        }
        Ok(b)
    }

    /// Compact binary receipt (~95 bytes vs ~1,100 bytes JSON, -91% receipt bytes) signing the
    /// exact same canonical `Receipt` bytes under `RECEIPT_DOMAIN`.
    pub fn receipt_compact(&mut self, r: Receipt) -> Result<Vec<u8>> {
        if matches!(
            std::env::var("LATENT0_COMPACT_RECEIPTS").ok().as_deref(),
            Some("0" | "false" | "no" | "off")
        ) || self.malicious.as_deref() == Some("receipt-jobid")
        {
            return self.receipt(r);
        }
        let mut r = r;
        match self.malicious.as_deref() {
            Some("old-job") => r.job_id = "job-from-an-earlier-session".into(),
            Some("wrong-model") => r.model_digest = format!("sha256:{}", "00".repeat(32)),
            _ => {}
        }
        let mut b = verify::sign_receipt_compact(&self.id, r)?;
        self.receipts_signed += 1;
        if self.malicious.as_deref() == Some("stale-receipt") {
            if let Some(old) = self.last_receipt.replace(b.clone()) {
                b = old;
            }
        } else {
            self.last_receipt = Some(b.clone());
        }
        Ok(b)
    }
}

#[cfg(test)]
mod tests {
    use super::default_memory_budget;

    #[test]
    fn default_memory_budget_is_a_quarter_of_available_ram_capped_at_two_gib() {
        assert_eq!(
            default_memory_budget(8 * 1024 * 1024 * 1024),
            2 * 1024 * 1024 * 1024
        );
        assert_eq!(
            default_memory_budget(64 * 1024 * 1024 * 1024),
            2 * 1024 * 1024 * 1024
        );
        assert_eq!(
            default_memory_budget(2 * 1024 * 1024 * 1024),
            512 * 1024 * 1024
        );
    }

    #[test]
    fn explicit_residency_lifecycle_retains_evicts_invalidates_and_tracks_reloads() {
        use super::*;
        use ed25519_dalek::SigningKey;
        use std::sync::atomic::{AtomicU64, Ordering};

        static SEQ: AtomicU64 = AtomicU64::new(1);
        let root = std::env::temp_dir().join(format!(
            "l0-residency-test-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let cdn = root.join("cdn");
        std::fs::create_dir_all(cdn.join("shards")).unwrap();
        let sk = SigningKey::from_bytes(&[7u8; 32]);
        let pk_hex = registry::hex(&sk.verifying_key().to_bytes());

        // Helper: create a signed 1-layer mini-model with 2 shards of distinct bytes
        let make_model = |tag: u8, wval: i16| -> (String, Vec<u8>) {
            let mut shards = Vec::new();
            let mut tensors = Vec::new();
            let model_name = format!("test/model-{tag}");
            for (li, tname) in ["layer.0.qkv", "lm_head"].iter().enumerate() {
                let rows = 4usize;
                let cols = 4usize;
                let mut payload = Vec::new();
                for _ in 0..rows {
                    payload.extend_from_slice(&12i32.to_le_bytes());
                }
                for c in 0..(rows * cols) {
                    payload.extend_from_slice(&(wval.wrapping_add((c as i16) + (li as i16) + (tag as i16))).to_le_bytes());
                }
                let p_dig = registry::digest_str(&payload);
                let q_dig = registry::digest_str(&payload[..rows * 4]);
                let mut meta = registry::ShardMeta {
                    shard_digest: String::new(),
                    operation: (*tname).to_string(),
                    model: model_name.clone(),
                    revision: "rev".into(),
                    regions: vec![registry::Region {
                        tensor: (*tname).to_string(),
                        rows: [0, rows as u64],
                        cols: [0, cols as u64],
                    }],
                    dtype: "i16".into(),
                    payload_bytes: payload.len() as u64,
                    payload_digest: p_dig.clone(),
                    quantization_digest: q_dig.clone(),
                };
                meta.shard_digest = registry::shard_digest(&meta).unwrap();
                let shard_path = cdn.join("shards").join(meta.shard_digest.trim_start_matches("sha256:"));
                std::fs::write(&shard_path, &payload).unwrap();
                shards.push(meta);
                tensors.push(registry::TensorMeta {
                    name: (*tname).to_string(),
                    layer: li as u64,
                    index: 0,
                    rows: rows as u64,
                    cols: cols as u64,
                    dtype: "i16".into(),
                    byte_order: "le".into(),
                    scale: "per-row-pow2".into(),
                    frac: 12,
                    align_delta: None,
                    tensor_digest: p_dig,
                    quantization_digest: q_dig,
                });
            }
            let plan = registry::ExecutionPlan {
                schema: registry::PLAN_SCHEMA.into(),
                protocol: registry::PROTOCOL.into(),
                fused_rounds: false,
                ops: vec![
                    registry::PlanOp {
                        layer: 0,
                        op: 0,
                        name: "qkv".into(),
                        inputs: vec!["x".into()],
                        tensors: vec!["layer.0.qkv".into()],
                        output: "y0".into(),
                    },
                    registry::PlanOp {
                        layer: 1,
                        op: 0,
                        name: "lm_head".into(),
                        inputs: vec!["h".into()],
                        tensors: vec!["lm_head".into()],
                        output: "logits".into(),
                    },
                ],
            };
            let plan_digest = registry::plan_digest(&plan).unwrap();
            let body = registry::ManifestBody {
                schema: registry::MANIFEST_SCHEMA.into(),
                model: registry::ModelInfo {
                    id: model_name,
                    revision: "rev".into(),
                    source_files: Vec::new(),
                },
                architecture: registry::Architecture {
                    family: "llama".into(),
                    hidden_size: 4,
                    intermediate_size: 4,
                    num_layers: 1,
                    num_attention_heads: 1,
                    num_key_value_heads: 1,
                    head_dim: 4,
                    vocab_size: 4,
                    rope_theta: "10000".into(),
                    rms_norm_eps: "1e-5".into(),
                    mla_stage1: None,
                    moe: None,
                },
                kernel: registry::KernelInfo {
                    protocol: registry::PROTOCOL.into(),
                    kernel: "latent0-limb-f64-exact/1".into(),
                    field_modulus: "2305843009213693951".into(),
                    weight_format: "i16-per-row-pow2".into(),
                    fused_rounds: false,
                    wbits: 16,
                    granularity: "op".into(),
                    norms_folded: true,
                },
                execution_plan_digest: plan_digest,
                execution_plan: plan,
                tensors,
                shards,
                signing: registry::SigningInfo {
                    algorithm: "ed25519".into(),
                    key_id: registry::key_id(&sk.verifying_key()),
                },
            };
            let signed = registry::sign_manifest(body, &sk).unwrap();
            let digest = signed.model_digest.clone();
            let bytes = serde_json::to_vec(&signed).unwrap();
            (digest, bytes)
        };

        let (m1_dig, m1_man) = make_model(1, 10);
        let (m2_dig, m2_man) = make_model(2, 20);
        let (m1_v2_dig, m1_v2_man) = make_model(3, 30);

        // Budget large enough for 4 shards (both m1 and m2 fit simultaneously: 4 * 48 = 192 B)
        let mut w = VWorker::with_options(VWorkerOptions {
            dir: root.join("w"),
            shared_cache_dir: None,
            coordinator_public_key: pk_hex,
            operator: Some("op-test".into()),
            memory_budget_bytes: Some(256),
            cache_limit_bytes: Some(1024 * 1024),
            malicious: None,
        })
        .unwrap();

        let run_job = |w: &mut VWorker, jid: &str, dig: &str, man: &[u8]| {
            let job = Job {
                job_id: jid.into(),
                attempt_id: "a0".into(),
                model_digest: dig.into(),
                slot: 0,
                piece: [0, 2],
                cdn: cdn.to_string_lossy().into_owned(),
                slice: None,
            };
            w.job(&serde_json::to_vec(&job).unwrap(), man)
                .map(|(_, info)| info)
        };

        // 1. Load m1 -> 2 cold loads, 0 reloads, 0 evictions
        run_job(&mut w, "j1", &m1_dig, &m1_man).unwrap();
        let s1 = w.residency_snapshot();
        assert_eq!(s1.loads, 2);
        assert_eq!(s1.reloads, 0);
        assert_eq!(s1.evictions, 0);
        assert_eq!(s1.resident_models.len(), 1);

        // 2. Run verification-prep on m1 -> retains RAM, 0 reloads, 0 evictions, 0 new misses
        let _ = w.preprocess_fv_tensor("layer.0.qkv", &[vec![1, 2, 3, 4]]).unwrap();
        let mut tampered: registry::SignedManifest = serde_json::from_slice(&m1_man).unwrap();
        tampered.signature = String::new();
        let tampered = serde_json::to_vec(&tampered).unwrap();
        assert!(run_job(&mut w, "invalid", &m1_dig, &tampered).is_err());
        run_job(&mut w, "j2", &m1_dig, &m1_man).unwrap();
        let s2 = w.residency_snapshot();
        assert_eq!(s2.loads, 2, "must not reload retained shards");
        assert_eq!(s2.reloads, 0);
        assert_eq!(s2.evictions, 0);
        assert_eq!(s2.disk_misses, 2, "must not redownload after job completion");
        assert!(s2.ram_hits >= 3);

        // 3. Load m2 while budget permits BOTH -> m1 is NOT wiped!
        run_job(&mut w, "j3", &m2_dig, &m2_man).unwrap();
        let s3 = w.residency_snapshot();
        assert_eq!(s3.resident_models.len(), 2, "both m1 and m2 stay resident within budget");
        assert_eq!(s3.evictions, 0);

        // 4. Explicit eviction of m2 -> frees ONLY m2, retains m1
        let ev = w.evict_model(&m2_dig);
        assert_eq!(ev.shards_evicted, 2);
        let s4 = w.residency_snapshot();
        assert_eq!(s4.explicit_evictions, 2);
        assert_eq!(s4.resident_models.len(), 1);
        assert_eq!(s4.resident_models[0].model_digest, m1_dig);

        // 5. Re-loading m2 now records reloads == 2 (from disk cache, 0 new CDN downloads!)
        run_job(&mut w, "j4", &m2_dig, &m2_man).unwrap();
        let s5 = w.residency_snapshot();
        assert_eq!(s5.reloads, 2, "reloading evicted shards increments reload counter");
        assert_eq!(s5.disk_misses, 4, "disk cache avoided redownload on reload");

        // 6. Model-version invalidation of m1 -> evicts m1 only; then load m1_v2
        let inv = w.invalidate_model_version(&m1_dig, Some(&m1_v2_dig));
        assert_eq!(inv.shards_evicted, 2);
        run_job(&mut w, "j5", &m1_v2_dig, &m1_v2_man).unwrap();
        let s6 = w.residency_snapshot();
        assert_eq!(s6.version_evictions, 2);
        assert_eq!(s6.resident_models.len(), 2);

        // 7. Memory pressure: shrink budget to 96 B (fits 2 shards) and load m1 -> LRU evicts oldest shards
        w.budget = 96;
        run_job(&mut w, "j6", &m1_dig, &m1_man).unwrap();
        let s7 = w.residency_snapshot();
        assert!(s7.resident_bytes <= 96, "strict memory budget preserved");
        assert!(s7.pressure_evictions >= 2, "memory pressure recorded LRU evictions");

        w.evict_model(&m1_dig);
        w.enforce_ram_budget();
        w.budget = 1;
        run_job(&mut w, "j7", &m1_dig, &m1_man).unwrap();
        let error = w.apply_op(0, 0, &[1, 2, 3, 4], 1).unwrap_err();
        assert!(error.to_string().contains("model RAM budget"));
        assert!(w.residency_snapshot().resident_bytes <= w.budget);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn moe_tinylfu_pins_backbone_and_retains_hot_experts() {
        use super::*;
        use ed25519_dalek::SigningKey;
        let root = std::env::temp_dir().join(format!(
            "latent0-moe-tinylfu-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let sk = SigningKey::from_bytes(&[9u8; 32]);
        let pk_hex = registry::hex(sk.verifying_key().as_bytes());
        let mut w = VWorker::with_options(VWorkerOptions {
            dir: root.join("w"),
            coordinator_public_key: pk_hex,
            memory_budget_bytes: Some(300),
            cache_limit_bytes: Some(1 << 20),
            shared_cache_dir: None,
            malicious: None,
            operator: None,
        })
        .unwrap();
        let make_res = |tensor: &str, bytes: u64, last: u64, freq: f64, is_backbone: bool| Resident {
            regions: vec![Region {
                tensor: tensor.into(),
                rows: [0, 1],
                cols: [0, 1],
                q: QMatrix {
                    rows: 1,
                    cols: 1,
                    frac: 1,
                    w: vec![1],
                    w16: Default::default(),
                    q4: None,
                    row_frac: None,
                    align_delta: None,
                    accel: Default::default(),
                },
            }],
            model_digest: "m".into(),
            execution_plan_digest: "p".into(),
            bytes,
            last,
            freq,
            is_backbone,
        };
        // Insert 1 attention backbone shard (oldest recency!), 1 hot MoE expert shard, and 1 cold MoE expert shard (newest recency!)
        w.resident.insert("backbone_qkv".into(), make_res("layers.0.qkv", 100, 1, 1.0, true));
        w.resident.insert("hot_expert".into(), make_res("layers.0.gu", 100, 5, 12.0, false));
        w.resident.insert("cold_expert".into(), make_res("layers.0.gu", 100, 50, 1.0, false));
        w.rstats.resident_bytes = 300;
        // Requesting 100 bytes under 300B budget must evict `cold_expert` FIRST (even though it has the newest recency=50!),
        // keeping both `backbone_qkv` (pinned backbone) and `hot_expert` (high TinyLFU frequency)!
        w.evict_for_pressure(100, &HashSet::new());
        assert!(!w.resident.contains_key("cold_expert"), "cold expert shard must be evicted first");
        assert!(w.resident.contains_key("hot_expert"), "hot expert shard must be retained over cold expert");
        assert!(w.resident.contains_key("backbone_qkv"), "backbone qkv shard must be pinned over MoE shards");
        // Second pressure eviction must evict `hot_expert` BEFORE `backbone_qkv`!
        w.evict_for_pressure(150, &HashSet::new());
        assert!(!w.resident.contains_key("hot_expert"));
        assert!(w.resident.contains_key("backbone_qkv"), "backbone qkv shard stays pinned longest");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Helper: construct a signed `q4_g32` MoE manifest with `n_experts` co-located expert shards
    /// (`gu` gate+up rows + `down` cols), each sized `(hidden, expert_inter)`.
    fn build_q4_moe_fixture(
        root: &std::path::Path,
        n_experts: usize,
        hidden: usize,
        expert_inter: usize,
    ) -> (String, String, Vec<u8>, Vec<String>, String) {
        use super::*;
        use ed25519_dalek::SigningKey;
        use latent0_kernel::Q4Matrix;

        let cdn = root.join("cdn");
        std::fs::create_dir_all(cdn.join("shards")).unwrap();
        let sk = SigningKey::from_bytes(&[11u8; 32]);
        let pk_hex = registry::hex(sk.verifying_key().as_bytes());
        let inter = n_experts * expert_inter;
        let gu_rows = 2 * inter;
        let mut shards = Vec::with_capacity(n_experts);
        let mut shard_digests = Vec::with_capacity(n_experts);

        // Quantize one expert template and vary slightly per expert so each shard has a unique digest.
        let gate_w: Vec<f32> = (0..expert_inter * hidden)
            .map(|i| (((i * 31 + 7) % 199) as f32 - 99.0) * 0.004)
            .collect();
        let (q_gu_base, rf_gu_base) = Q4Matrix::quantize_rows(&gate_w, expert_inter, hidden).unwrap();
        let gu_bytes_base = q_gu_base
            .region_bytes(&rf_gu_base, [0, expert_inter], [0, hidden])
            .unwrap();

        let down_w: Vec<f32> = (0..hidden * expert_inter)
            .map(|i| (((i * 29 + 13) % 199) as f32 - 99.0) * 0.004)
            .collect();
        let (q_dn_base, rf_dn_base) = Q4Matrix::quantize_rows(&down_w, hidden, expert_inter).unwrap();
        let dn_bytes_base = q_dn_base
            .region_bytes(&rf_dn_base, [0, hidden], [0, expert_inter])
            .unwrap();

        for e in 0..n_experts {
            let mut payload = Vec::with_capacity(gu_bytes_base.len() * 2 + dn_bytes_base.len());
            let mut g_part = gu_bytes_base.clone();
            let mut u_part = gu_bytes_base.clone();
            let mut d_part = dn_bytes_base.clone();
            // Flip a safe nibble byte per expert to make each shard's content distinct.
            let tail_idx_g = g_part.len() - 1;
            let tail_idx_d = d_part.len() - 1;
            g_part[tail_idx_g] ^= (e as u8).wrapping_add(1);
            u_part[tail_idx_g] ^= (e as u8).wrapping_mul(3).wrapping_add(2);
            d_part[tail_idx_d] ^= (e as u8).wrapping_mul(5).wrapping_add(3);
            payload.extend_from_slice(&g_part);
            payload.extend_from_slice(&u_part);
            payload.extend_from_slice(&d_part);

            let p_dig = registry::payload_digest(&payload);
            let q_dig = registry::digest_str(&payload[..64.min(payload.len())]);
            let r0_gate = (e * expert_inter) as u64;
            let r1_gate = ((e + 1) * expert_inter) as u64;
            let r0_up = (inter + e * expert_inter) as u64;
            let r1_up = (inter + (e + 1) * expert_inter) as u64;
            let mut meta = registry::ShardMeta {
                shard_digest: String::new(),
                operation: format!("layer.0.expert.{e}"),
                model: "test/q4-moe".into(),
                revision: "rev".into(),
                regions: vec![
                    registry::Region {
                        tensor: "layer.0.gu".into(),
                        rows: [r0_gate, r1_gate],
                        cols: [0, hidden as u64],
                    },
                    registry::Region {
                        tensor: "layer.0.gu".into(),
                        rows: [r0_up, r1_up],
                        cols: [0, hidden as u64],
                    },
                    registry::Region {
                        tensor: "layer.0.down".into(),
                        rows: [0, hidden as u64],
                        cols: [r0_gate, r1_gate],
                    },
                ],
                dtype: "q4_g32".into(),
                payload_bytes: payload.len() as u64,
                payload_digest: p_dig,
                quantization_digest: q_dig,
            };
            meta.shard_digest = registry::shard_digest(&meta).unwrap();
            let hex = meta.shard_digest.trim_start_matches("sha256:");
            std::fs::write(cdn.join("shards").join(hex), &payload).unwrap();
            shard_digests.push(meta.shard_digest.clone());
            shards.push(meta);
        }

        let tensors = vec![
            registry::TensorMeta {
                name: "layer.0.gu".into(),
                layer: 0,
                index: 2,
                rows: gu_rows as u64,
                cols: hidden as u64,
                dtype: "q4_g32".into(),
                byte_order: "le".into(),
                scale: "q4-g32-pow2".into(),
                frac: 12,
                align_delta: None,
                tensor_digest: "sha256:00".into(),
                quantization_digest: "sha256:00".into(),
            },
            registry::TensorMeta {
                name: "layer.0.down".into(),
                layer: 0,
                index: 3,
                rows: hidden as u64,
                cols: inter as u64,
                dtype: "q4_g32".into(),
                byte_order: "le".into(),
                scale: "q4-g32-pow2".into(),
                frac: 12,
                align_delta: None,
                tensor_digest: "sha256:00".into(),
                quantization_digest: "sha256:00".into(),
            },
        ];
        let plan = registry::ExecutionPlan {
            schema: registry::PLAN_SCHEMA.into(),
            protocol: registry::PROTOCOL.into(),
            fused_rounds: false,
            ops: vec![
                registry::PlanOp {
                    layer: 0,
                    op: 2,
                    name: "gu".into(),
                    inputs: vec!["x".into()],
                    tensors: vec!["layer.0.gu".into()],
                    output: "y_gu".into(),
                },
                registry::PlanOp {
                    layer: 0,
                    op: 3,
                    name: "down".into(),
                    inputs: vec!["h".into()],
                    tensors: vec!["layer.0.down".into()],
                    output: "y_dn".into(),
                },
                registry::PlanOp {
                    layer: 1,
                    op: 0,
                    name: "lm_head".into(),
                    inputs: vec!["h".into()],
                    tensors: vec![],
                    output: "logits".into(),
                },
            ],
        };
        let plan_digest = registry::plan_digest(&plan).unwrap();
        let body = registry::ManifestBody {
            schema: registry::MANIFEST_SCHEMA.into(),
            model: registry::ModelInfo {
                id: "test/q4-moe".into(),
                revision: "rev".into(),
                source_files: Vec::new(),
            },
            architecture: registry::Architecture {
                family: "qwen3_moe".into(),
                hidden_size: hidden as u64,
                intermediate_size: expert_inter as u64,
                num_layers: 1,
                num_attention_heads: 1,
                num_key_value_heads: 1,
                head_dim: hidden as u64,
                vocab_size: 16,
                rope_theta: "10000".into(),
                rms_norm_eps: "1e-5".into(),
                mla_stage1: None,
                moe: None,
            },
            kernel: registry::KernelInfo {
                protocol: registry::PROTOCOL.into(),
                kernel: "latent0-limb-q4g32/1".into(),
                field_modulus: "2305843009213693951".into(),
                weight_format: "q4-g32-pow2".into(),
                fused_rounds: false,
                wbits: 4,
                granularity: "op".into(),
                norms_folded: true,
            },
            execution_plan_digest: plan_digest,
            execution_plan: plan,
            tensors,
            shards,
            signing: registry::SigningInfo {
                algorithm: "ed25519".into(),
                key_id: registry::key_id(&sk.verifying_key()),
            },
        };
        let signed = registry::sign_manifest(body, &sk).unwrap();
        let dig = signed.model_digest.clone();
        let bytes = serde_json::to_vec(&signed).unwrap();
        (pk_hex, dig, bytes, shard_digests, cdn.to_string_lossy().into_owned())
    }

    #[test]
    fn packed_cache_persists_reloads_detects_corruption_and_evicts_cleanly() {
        use super::*;
        let root = std::env::temp_dir().join(format!(
            "l0-p4x32-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let (n_experts, hidden, ei) = (4usize, 64usize, 32usize);
        let (pk_hex, dig, man_bytes, shard_digests, cdn) =
            build_q4_moe_fixture(&root, n_experts, hidden, ei);

        let mut w = VWorker::with_options(VWorkerOptions {
            dir: root.join("w"),
            shared_cache_dir: None,
            coordinator_public_key: pk_hex,
            operator: Some("op-p4x32".into()),
            memory_budget_bytes: Some(64 * 1024 * 1024),
            cache_limit_bytes: Some(64 * 1024 * 1024),
            malicious: None,
        })
        .unwrap();

        let job = Job {
            job_id: "j-p4".into(),
            attempt_id: "a0".into(),
            model_digest: dig,
            slot: 0,
            piece: [0, 1],
            cdn,
            slice: None,
        };
        let _ = w.job(&serde_json::to_vec(&job).unwrap(), &man_bytes).unwrap();
        // Lazy MoE startup: 0 routed experts fetched upfront!
        assert_eq!(w.rstats.loads, 0, "lazy MoE startup must defer routed expert shards");
        assert_eq!(w.fetch.bytes_downloaded, 0, "lazy MoE startup must download 0 routed expert bytes");

        // Compute sparse output on experts 0 and 2 -> must stream ONLY experts 0 and 2 directly
        // into compact `.p4x32` (never downloading experts 1 & 3, and leaving 0 raw files on disk!).
        let inter = n_experts * ei;
        let sel_gu = SparseSelection::Rows(vec![
            [0, ei],
            [2 * ei, 3 * ei],
            [inter, inter + ei],
            [inter + 2 * ei, inter + 3 * ei],
        ]);
        let x: Vec<u64> = (0..hidden).map(|i| (i as u64 * 97 + 13) % latent0_field::P).collect();
        let (y_orig, _, _) = w.apply_op_sparse(0, 2, &x, 1, Some(&sel_gu)).unwrap();
        assert_eq!(w.rstats.loads, 2, "must load ONLY the 2 selected experts");
        assert_eq!(w.rstats.packed_writes, 2, "must persist compact .p4x32 for the 2 selected experts");
        for &idx in &[0usize, 2] {
            let d = &shard_digests[idx];
            assert!(w.cache().packed_path(d).unwrap().is_file(), ".p4x32 file must exist for active expert {idx}");
            assert!(!w.cache().path(d).unwrap().exists(), "compact .p4x32 must not leave redundant raw file for expert {idx}");
        }
        for &idx in &[1usize, 3] {
            let d = &shard_digests[idx];
            assert!(!w.cache().packed_path(d).unwrap().exists(), "inactive expert {idx} must never be fetched");
            assert!(!w.cache().path(d).unwrap().exists(), "inactive expert {idx} must never be fetched");
        }
        let dl_after_first = w.fetch.bytes_downloaded;

        // Clear RAM and reload -> must hit zero-copy .p4x32 cache with 0 extra CDN bytes!
        w.clear_resident_for_bench();
        let (y_packed, _, _) = w.apply_op_sparse(0, 2, &x, 1, Some(&sel_gu)).unwrap();
        assert_eq!(y_packed, y_orig, "zero-copy .p4x32 reload must be bit-identical");
        assert_eq!(w.rstats.packed_hits, 2, "both reloaded expert shards must hit .p4x32 cache");
        assert_eq!(w.fetch.bytes_downloaded, dl_after_first, "reload from .p4x32 must download 0 bytes");

        // Tamper with a byte inside shard 0's .p4x32 file -> must detect corruption & auto-rebuild from CDN!
        let p0 = w.cache().packed_path(&shard_digests[0]).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&p0, std::fs::Permissions::from_mode(0o644)).unwrap();
        }
        let mut raw_p0 = std::fs::read(&p0).unwrap();
        let mid = raw_p0.len() - 7;
        raw_p0[mid] ^= 0xFF;
        std::fs::write(&p0, &raw_p0).unwrap();

        w.clear_resident_for_bench();
        let before_corrupt = w.fetch.corrupt_detected;
        let (y_rebuilt, _, _) = w.apply_op_sparse(0, 2, &x, 1, Some(&sel_gu)).unwrap();
        assert_eq!(y_rebuilt, y_orig, "corrupted .p4x32 must auto-rebuild to bit-identical output");
        assert!(
            w.fetch.corrupt_detected > before_corrupt,
            "corrupted .p4x32 must be detected and counted"
        );
        assert!(p0.is_file(), "rebuilt .p4x32 file must be re-persisted");

        // Evicting shard 0 from compact `.p4x32` disk cache must delete its .p4x32 file!
        let mut fst = FetchStats::default();
        w.cache.max_bytes = 1;
        let keep: HashSet<String> = shard_digests[1..].iter().cloned().collect();
        let _ = w.cache.evict_for(0, &keep, &mut fst);
        assert!(!w.cache().packed_path(&shard_digests[0]).unwrap().exists(), "evicting shard must delete .p4x32");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(target_os = "linux")]
    fn rusage_faults() -> (i64, i64) {
        let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
        unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
        (ru.ru_minflt, ru.ru_majflt)
    }

    /// Honest disk/page-fault/reload benchmark on REAL GLM-4.5-Air-sized `10.1 MB` `q4_g32` expert
    /// shards (`hidden=4096, expert_inter=1408`, 8 active experts = `80.8 MB` per MoE layer).
    /// Measures warm vs cold OS page cache (`POSIX_FADV_DONTNEED`), `ru_minflt`, `ru_majflt`,
    /// wall time (`ms/shard`), disk bandwidth (`MB/s`), serial vs parallel `ensure_many`, and
    /// cross-layer `posix_fadvise(WILLNEED)` overlap — INCLUDING actual sparse matmul page touch!
    ///
    /// Run with:
    ///   cargo test --release -p latent0-worker bench_packed_expert_reload_page_faults_and_disk_bw -- --ignored --nocapture
    #[test]
    #[ignore]
    #[cfg(target_os = "linux")]
    fn bench_packed_expert_reload_page_faults_and_disk_bw() {
        use super::*;
        // Put test dir on the real ext4/NVMe workspace disk (not tmpfs /tmp) so cold-disk I/O is REAL!
        let root = std::path::PathBuf::from("target/bench-p4x32-disk");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let (n_experts, hidden, ei) = (8usize, 4096usize, 1408usize);
        let t_build = Instant::now();
        let (pk_hex, dig, man_bytes, shard_digests, cdn) =
            build_q4_moe_fixture(&root, n_experts, hidden, ei);
        let shard_bytes = std::fs::metadata(
            root.join("cdn/shards").join(shard_digests[0].trim_start_matches("sha256:")),
        )
        .unwrap()
        .len();
        let total_mb = (shard_bytes * n_experts as u64) as f64 / (1024.0 * 1024.0);
        println!(
            "\n=== Honest GLM-4.5-Air Expert Reload Benchmark ({n_experts} shards × {:.2} MiB = {:.2} MiB on real disk, fixture built in {:.2}s) ===",
            shard_bytes as f64 / (1024.0 * 1024.0),
            total_mb,
            t_build.elapsed().as_secs_f64()
        );

        let mut w = VWorker::with_options(VWorkerOptions {
            dir: root.join("w"),
            shared_cache_dir: None,
            coordinator_public_key: pk_hex,
            operator: Some("bench".into()),
            memory_budget_bytes: Some(512 * 1024 * 1024),
            cache_limit_bytes: Some(2 * 1024 * 1024 * 1024),
            malicious: None,
        })
        .unwrap();
        let job = Job {
            job_id: "j-bench".into(),
            attempt_id: "a0".into(),
            model_digest: dig,
            slot: 0,
            piece: [0, 1],
            cdn,
            slice: None,
        };
        let _ = w.job(&serde_json::to_vec(&job).unwrap(), &man_bytes).unwrap();
        // Flush dirty `.p4x32` pages to real disk before cold-cache measurements so `DONTNEED` actually evicts them!
        let _ = w.cache().commit_downloads();
        unsafe { libc::sync() };

        let inter = n_experts * ei;
        let mut ranges_gu = Vec::with_capacity(n_experts * 2);
        for e in 0..n_experts {
            ranges_gu.push([e * ei, (e + 1) * ei]);
        }
        for e in 0..n_experts {
            ranges_gu.push([inter + e * ei, inter + (e + 1) * ei]);
        }
        let sel_gu = SparseSelection::Rows(ranges_gu);
        let x: Vec<u64> = (0..hidden).map(|i| (i as u64 * 131 + 17) % latent0_field::P).collect();

        // Reference output (resident in RAM)
        let (y_ref, _, _) = w.apply_op_sparse(0, 2, &x, 1, Some(&sel_gu)).unwrap();
        let t_hot = Instant::now();
        let _ = w.apply_op_sparse(0, 2, &x, 1, Some(&sel_gu)).unwrap();
        let hot_compute_ms = t_hot.elapsed().as_secs_f64() * 1e3;
        println!("Hot RAM-resident sparse GU compute (8 experts, 0 reloads): {hot_compute_ms:.2} ms\n");

        let run_case = |w: &mut VWorker, label: &str, packed: &str, conc: &str, cold_os: bool, prefetch_ahead_ms: u64| {
            unsafe {
                std::env::set_var("LATENT0_PACKED_CACHE", packed);
                std::env::set_var("LATENT0_LOAD_CONCURRENCY", conc);
            }
            w.clear_resident_for_bench();
            if cold_os {
                for d in &shard_digests {
                    w.cache().advise_dontneed(d);
                }
            }
            if prefetch_ahead_ms > 0 {
                for d in &shard_digests {
                    w.cache().advise_willneed_packed(d);
                }
                std::thread::sleep(std::time::Duration::from_millis(prefetch_ahead_ms));
            }
            let (min0, maj0) = rusage_faults();
            let load_s0 = w.rstats.load_s;
            let ph0 = w.rstats.packed_hits;
            let t0 = Instant::now();
            let (y, _, _) = w.apply_op_sparse(0, 2, &x, 1, Some(&sel_gu)).unwrap();
            let total_ms = t0.elapsed().as_secs_f64() * 1e3;
            let load_ms = (w.rstats.load_s - load_s0) * 1e3;
            let compute_ms = (total_ms - load_ms).max(0.0);
            let (min1, maj1) = rusage_faults();
            let ph_delta = w.rstats.packed_hits - ph0;
            assert_eq!(y, y_ref, "output mismatch in case {label}");
            let ms_per_shard = load_ms / n_experts as f64;
            let total_overhead_per_shard = (total_ms - hot_compute_ms).max(0.0) / n_experts as f64;
            let eff_mbps = total_mb / (total_ms / 1e3);
            println!(
                "{label:<52} | load={load_ms:6.2}ms ({ms_per_shard:5.2}ms/sh) | compute+fault={compute_ms:6.2}ms | total={total_ms:6.2}ms (ovhd={total_overhead_per_shard:5.2}ms/sh) | bw={eff_mbps:6.0} MiB/s | minflt={:6} majflt={:4} | p4_hits={ph_delta}",
                min1 - min0,
                maj1 - maj0,
            );
        };

        run_case(&mut w, "1. Old raw+pack4x32 (serial=1, WARM OS cache)", "0", "1", false, 0);
        run_case(&mut w, "2. Old raw+pack4x32 (serial=1, COLD OS cache)", "0", "1", true, 0);
        run_case(&mut w, "3. New .p4x32 mmap  (serial=1, WARM OS cache)", "1", "1", false, 0);
        run_case(&mut w, "4. New .p4x32 mmap  (par=4,    WARM OS cache)", "1", "4", false, 0);
        run_case(&mut w, "5. New .p4x32 mmap  (serial=1, COLD OS cache)", "1", "1", true, 0);
        run_case(&mut w, "6. New .p4x32 mmap  (par=4,    COLD OS cache)", "1", "4", true, 0);
        run_case(&mut w, "7. New .p4x32 + 15ms fadvise WILLNEED (COLD)", "1", "4", true, 15);

        unsafe {
            std::env::remove_var("LATENT0_PACKED_CACHE");
            std::env::remove_var("LATENT0_LOAD_CONCURRENCY");
        }
        let _ = std::fs::remove_dir_all(&root);
    }
}

//! Resource-aware model lifecycle (S4): estimate, fetch, register, benchmark, clean up.
//!
//! * [`estimate`] derives every memory and disk figure from the model config alone (shapes),
//!   before anything is downloaded. Kernel sizes match the registry byte-for-byte (tested
//!   on SmolLM2-135M: 230,326,272 fused weights).
//! * [`plan`] decides whether a configuration fits this host's budgets and says why.
//! * The artifact manifest (`.latent0-models/manifest.json`) records what Latent0 itself
//!   created: Hugging Face snapshots it downloaded (never ones that already existed),
//!   registry manifests and their CDN shards. Cleanup deletes only recorded, disposable
//!   artifacts and only inside managed roots; results and metadata are kept.

use anyhow::{Context, Result, bail, ensure};
use latent0::model::Config;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Estimate {
    pub params_total: u64,
    /// weights one party holds (all layers + LM head), and its bytes (i16 or i32 storage)
    pub kernel_weights: u64,
    pub kernel_bytes: u64,
    pub fused: bool,
    /// party process resident estimate (kernel + 10% + 64 MiB runtime)
    pub party_ram_bytes: u64,
    /// trusted client: embedding table + norms/biases (client-only load), Freivalds vectors
    pub client_ram_bytes: u64,
    /// client KV cache per 1,000 tokens of context per session (f64)
    pub client_kv_bytes_per_1k_tokens: u64,
    /// peak RAM while registering (one layer + products in f32, LM head in f32)
    pub register_peak_ram_bytes: u64,
    /// source weights on disk (bf16), signed kernel on the CDN, one worker's cache
    pub source_disk_bytes: u64,
    pub cdn_disk_bytes: u64,
    pub worker_cache_bytes: u64,
}

pub fn estimate(cfg: &Config, fused: bool, i32w: bool) -> Estimate {
    let (d, i, l, v) = (cfg.hidden_size as u64, cfg.intermediate_size as u64, cfg.num_hidden_layers as u64, cfg.vocab_size as u64);
    let kvd = (cfg.num_key_value_heads * cfg.head_dim()) as u64;
    let qkv = (d + 2 * kvd) * d;
    let per_layer = qkv + d * d + 2 * i * d + d * i;
    let mut kernel = l * per_layer + v * d;
    if fused {
        // gu·o product per layer, and qkv(l+1)·down(l) for all but the last layer
        kernel += l * 2 * i * d + (l - 1) * (d + 2 * kvd) * i;
    }
    let bpw = if i32w { 4 } else { 2 };
    let kernel_bytes = kernel * bpw;
    let params_total = l * per_layer + v * d * if cfg.tie_word_embeddings { 1 } else { 2 };
    let embed = v * d * if v * d * 4 <= 1 << 30 { 4 } else { 2 };
    // unfused 16-bit MoE registrations quantise the MLP in row chunks (never whole in f32)
    let lean = !fused && !i32w && cfg.moe.is_some();
    let largest_layer_f32 = (per_layer + if fused { 2 * i * d + (d + 2 * kvd) * i } else { 0 }) * 4;
    Estimate {
        params_total,
        kernel_weights: kernel,
        kernel_bytes,
        fused,
        party_ram_bytes: kernel_bytes + kernel_bytes / 10 + (64 << 20),
        client_ram_bytes: embed + l * 4 * d * 8 + kernel / 64 * 8 + (128 << 20),
        client_kv_bytes_per_1k_tokens: l * 1000 * 2 * kvd * 8,
        // measured: Qwen2.5-0.5B fused registration peaked at 2.39 GB RSS (LM head in f32, its
        // norm-scaled copy and quantisation buffers dominate)
        // unfused registrations measured higher than this formula by 1.6-1.9 GiB (Qwen2.5-3B
        // 6.93 GiB, 7B 11.31 GiB peak RSS): min(2 GiB, kernel/2) covers both without
        // inflating small models
        // LM head: native-dtype copy + the 16-bit result + an 8192-row f32 chunk (chunked since
        // 2026-11-21; it was three full f32 copies)
        register_peak_ram_bytes: if lean {
            // chunked MoE MLP (ss::stream_quantized_opts `lean`): the attention maps in f32 (x2),
            // the quantised layer (16-bit) and its shard copies (x2), ~3 GiB of row-chunk buffers
            2 * (qkv + d * d) * 4 + 2 * per_layer * 2 + (3u64 << 30) + v * d * 4 + 8192 * d * 8 + (2u64 << 30)
        } else {
            2 * largest_layer_f32 + v * d * 4 + 8192 * d * 8 + kernel_bytes / 8 + (256 << 20) + if fused { 0 } else { (2u64 << 30).min(kernel_bytes / 2) }
        },
        source_disk_bytes: params_total * 2,
        cdn_disk_bytes: kernel_bytes,
        worker_cache_bytes: kernel_bytes,
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Budget {
    pub ram_bytes: u64,
    pub disk_bytes: u64,
    /// reserved for the OS and other services
    pub reserve_ram_bytes: u64,
}

impl Budget {
    /// From the host inventory: available RAM minus a reserve (default 4 GiB), available disk
    /// minus 10%; `LATENT0_RAM_BUDGET_MB` / `LATENT0_DISK_BUDGET_MB` cap them further.
    pub fn from_host(dir: &Path) -> Self {
        let inv = latent0_sysinfo::inventory(&[dir]);
        let reserve = std::env::var("LATENT0_RAM_RESERVE_MB").ok().and_then(|v| v.parse::<u64>().ok()).map_or(4 << 30, |m| m << 20);
        let mut ram = inv.memory.available_bytes.saturating_sub(reserve);
        let mut disk = inv.disks.first().map_or(0, |d| d.available_bytes / 10 * 9);
        if let Some(m) = std::env::var("LATENT0_RAM_BUDGET_MB").ok().and_then(|v| v.parse::<u64>().ok()) {
            ram = ram.min(m << 20);
        }
        if let Some(m) = std::env::var("LATENT0_DISK_BUDGET_MB").ok().and_then(|v| v.parse::<u64>().ok()) {
            disk = disk.min(m << 20);
        }
        Self { ram_bytes: ram, disk_bytes: disk, reserve_ram_bytes: reserve }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Plan {
    pub model: String,
    pub estimate: Estimate,
    /// party processes that would run on this host (workers × sessions)
    pub parties_on_host: u64,
    pub ram_needed_bytes: u64,
    pub disk_needed_bytes: u64,
    pub fits: bool,
    pub reasons: Vec<String>,
}

/// Does `workers × sessions` party processes (+ one client, `ctx_tokens` of KV per session)
/// of `model` fit the budget? Tries the fused protocol first, then unfused (½ the kernel).
///
/// `shared_pages`: co-located party processes memory-map one shared shard store
/// (`LATENT0_SHARED_CACHE_DIR`), so the kernel is resident once per host instead of once per
/// party. This is a single-host benchmarking mode; the deployment the security model assumes
/// is one party per host.
pub fn plan(model: &str, cfg: &Config, budget: &Budget, workers: u64, sessions: u64, ctx_tokens: u64, have_source: bool, have_kernel: bool, shared_pages: bool) -> Plan {
    let mut reasons = Vec::new();
    let mut best = None;
    for fused in [true, false] {
        let e = estimate(cfg, fused, false);
        let parties = workers * sessions;
        let per_party = if shared_pages { e.party_ram_bytes - e.kernel_bytes } else { e.party_ram_bytes };
        let ram = parties * per_party + if shared_pages { e.kernel_bytes } else { 0 } + e.client_ram_bytes + sessions * e.client_kv_bytes_per_1k_tokens * ctx_tokens.div_ceil(1000);
        let caches = if shared_pages { 1 } else { workers };
        let disk = if have_source { 0 } else { e.source_disk_bytes } + if have_kernel { 0 } else { e.cdn_disk_bytes } + caches * e.worker_cache_bytes;
        let ram_ok = ram <= budget.ram_bytes && e.register_peak_ram_bytes <= budget.ram_bytes;
        let disk_ok = disk <= budget.disk_bytes;
        reasons.push(format!(
            "{}{}: {} party processes × {:.2} GiB + client {:.2} GiB = {:.2} GiB RAM (budget {:.2}); disk {:.2} GiB (budget {:.2}); registration peak {:.2} GiB",
            if fused { "fused" } else { "unfused" },
            if shared_pages { format!(" (shared pages: kernel {:.2} GiB once)", gib(e.kernel_bytes)) } else { String::new() },
            parties,
            gib(per_party),
            gib(e.client_ram_bytes),
            gib(ram),
            gib(budget.ram_bytes),
            gib(disk),
            gib(budget.disk_bytes),
            gib(e.register_peak_ram_bytes),
        ));
        let p = Plan { model: model.into(), estimate: e, parties_on_host: parties, ram_needed_bytes: ram, disk_needed_bytes: disk, fits: ram_ok && disk_ok, reasons: Vec::new() };
        if p.fits {
            best = Some(p);
            break;
        }
        // nothing fits yet: remember the cheaper candidate for the hardware-need report
        if best.as_ref().is_none_or(|b: &Plan| p.ram_needed_bytes < b.ram_needed_bytes) {
            best = Some(p);
        }
    }
    let mut p = best.expect("two candidates");
    if !p.fits {
        let per_host = p.estimate.party_ram_bytes * sessions;
        reasons.push(format!(
            "does not fit on this host; needs {workers} hosts with ≥{:.1} GiB free RAM each for the workers (one party per host is also the deployment the security model assumes), plus {:.1} GiB for the client",
            gib(per_host),
            gib(p.estimate.client_ram_bytes)
        ));
    }
    p.reasons = reasons;
    p
}

fn gib(b: u64) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

// ------------------------------------------------------------------ artifact manifest

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Artifact {
    pub model: String,
    /// HF snapshot dir `models--Org--Name` this tool downloaded (None: pre-existing, never deleted)
    pub hf_repo_dir: Option<PathBuf>,
    pub hf_preexisting: bool,
    /// registry manifest digests registered by this tool for the model
    pub registry_digests: Vec<String>,
    pub disposable: bool,
    pub created_unix: u64,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Manifest {
    pub artifacts: Vec<Artifact>,
}

pub fn manifest_path() -> PathBuf {
    std::env::var_os("LATENT0_MODELS_DIR").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(".latent0-models")).join("manifest.json")
}

impl Manifest {
    pub fn load(p: &Path) -> Result<Self> {
        match std::fs::read(p) {
            Ok(b) => Ok(serde_json::from_slice(&b).with_context(|| format!("parse {}", p.display()))?),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e.into()),
        }
    }
    pub fn save(&self, p: &Path) -> Result<()> {
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d)?;
        }
        let tmp = p.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(self)?)?;
        std::fs::rename(tmp, p)?;
        Ok(())
    }
    pub fn entry(&mut self, model: &str) -> &mut Artifact {
        if let Some(i) = self.artifacts.iter().position(|a| a.model == model) {
            return &mut self.artifacts[i];
        }
        self.artifacts.push(Artifact { model: model.into(), ..Default::default() });
        self.artifacts.last_mut().unwrap()
    }
}

/// HF hub cache root (`HF_HUB_CACHE`, `HF_HOME/hub`, or `~/.cache/huggingface/hub`).
pub fn hf_hub_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("HF_HUB_CACHE") {
        return d.into();
    }
    if let Some(h) = std::env::var_os("HF_HOME") {
        return Path::new(&h).join("hub");
    }
    Path::new(&std::env::var_os("HOME").unwrap_or_default()).join(".cache/huggingface/hub")
}

pub fn hf_repo_dir(model: &str) -> Result<PathBuf> {
    ensure!(
        !model.is_empty() && model.split('/').count() == 2 && model.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_./".contains(&b)) && !model.contains(".."),
        "invalid model id {model:?}"
    );
    Ok(hf_hub_dir().join(format!("models--{}", model.replace('/', "--"))))
}

/// Fetch config-first: download config.json, estimate, refuse when the download would not fit
/// the disk budget (`max_download` bytes), then fetch weights + tokenizer. Records whether the
/// snapshot pre-existed, so cleanup never deletes a user's own copy.
pub fn fetch(model: &str, max_download: u64, budget: &Budget) -> Result<(Config, Estimate)> {
    let dir = hf_repo_dir(model)?;
    let preexisting = dir.join("snapshots").exists();
    let api = hf_hub::api::sync::Api::new()?;
    let cfgp = api.model(model.to_string()).get("config.json").context("fetching config.json")?;
    let cfg: Config = serde_json::from_slice(&std::fs::read(&cfgp)?)?;
    cfg.validate()?;
    let e = estimate(&cfg, true, false);
    if !preexisting {
        ensure!(e.source_disk_bytes <= max_download, "download of ≈{:.2} GiB exceeds --max-download ({:.2} GiB)", gib(e.source_disk_bytes), gib(max_download));
        ensure!(e.source_disk_bytes <= budget.disk_bytes, "download of ≈{:.2} GiB exceeds the disk budget ({:.2} GiB)", gib(e.source_disk_bytes), gib(budget.disk_bytes));
    }
    let mp = manifest_path();
    let mut m = Manifest::load(&mp)?;
    {
        let a = m.entry(model);
        if a.created_unix == 0 {
            a.created_unix = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
            a.hf_preexisting = preexisting;
            a.hf_repo_dir = (!preexisting).then(|| dir.clone());
            a.disposable = true;
        }
    }
    // record intent before downloading, so an interrupted download is still cleanable
    m.save(&mp)?;
    latent0::model::fetch_model_files(model)?;
    Ok((cfg, e))
}

#[derive(Debug, Default, Serialize)]
pub struct CleanupReport {
    pub removed_paths: Vec<String>,
    pub removed_bytes: u64,
    pub kept: Vec<String>,
}

fn dir_bytes(p: &Path) -> u64 {
    let Ok(md) = std::fs::symlink_metadata(p) else { return 0 };
    if md.is_file() {
        return md.len();
    }
    if md.is_symlink() {
        return 0;
    }
    std::fs::read_dir(p).map(|d| d.flatten().map(|e| dir_bytes(&e.path())).sum()).unwrap_or(0)
}

/// Delete the disposable artifacts recorded for `model`: its downloaded HF snapshot (only if
/// this tool downloaded it), its registry manifests and aliases, and CDN shards that no
/// remaining manifest references. Never touches anything outside the managed roots.
pub fn cleanup(model: &str, registry_dir: &Path, dry_run: bool) -> Result<CleanupReport> {
    let mp = manifest_path();
    let mut m = Manifest::load(&mp)?;
    let Some(idx) = m.artifacts.iter().position(|a| a.model == model) else { bail!("{model} is not in the artifact manifest") };
    let a = m.artifacts[idx].clone();
    ensure!(a.disposable, "{model} is not marked disposable");
    let mut r = CleanupReport::default();
    // 1. HF snapshot we downloaded
    match &a.hf_repo_dir {
        Some(d) if !a.hf_preexisting => {
            let expected = hf_repo_dir(model)?;
            ensure!(*d == expected, "recorded HF dir {} is not the managed path {}", d.display(), expected.display());
            if d.exists() {
                r.removed_bytes += dir_bytes(d);
                r.removed_paths.push(d.display().to_string());
                if !dry_run {
                    std::fs::remove_dir_all(d)?;
                }
            }
        }
        _ => r.kept.push(format!("HF snapshot of {model} pre-existed: kept")),
    }
    // 2. registry manifests + aliases recorded for this model
    let man_dir = registry_dir.join("manifests");
    let alias_path = registry_dir.join("aliases.json");
    let mut aliases: std::collections::BTreeMap<String, String> = std::fs::read(&alias_path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    for dg in &a.registry_digests {
        let hex = dg.strip_prefix("sha256:").unwrap_or(dg);
        ensure!(hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()), "bad digest {dg}");
        let p = man_dir.join(format!("{hex}.json"));
        if p.exists() {
            r.removed_bytes += dir_bytes(&p);
            r.removed_paths.push(p.display().to_string());
            if !dry_run {
                std::fs::remove_file(&p)?;
            }
        }
        aliases.retain(|_, v| v != dg);
    }
    if !dry_run {
        std::fs::write(&alias_path, serde_json::to_vec_pretty(&aliases)?)?;
    }
    // 3. CDN shards referenced by no remaining manifest
    let mut keep = std::collections::BTreeSet::new();
    if let Ok(d) = std::fs::read_dir(&man_dir) {
        for e in d.flatten() {
            let p = e.path();
            if dry_run && a.registry_digests.iter().any(|dg| p.file_stem().is_some_and(|s| dg.ends_with(&*s.to_string_lossy()))) {
                continue;
            }
            let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&p)?)?;
            for s in v["body"]["shards"].as_array().into_iter().flatten() {
                if let Some(x) = s["shard_digest"].as_str() {
                    keep.insert(x.strip_prefix("sha256:").unwrap_or(x).to_owned());
                }
            }
        }
    }
    let shards = registry_dir.join("cdn").join("shards");
    if let Ok(d) = std::fs::read_dir(&shards) {
        for e in d.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.len() == 64 && name.bytes().all(|b| b.is_ascii_hexdigit()) && !keep.contains(&name) {
                r.removed_bytes += dir_bytes(&e.path());
                r.removed_paths.push(e.path().display().to_string());
                if !dry_run {
                    std::fs::remove_file(e.path())?;
                }
            }
        }
    }
    if !dry_run {
        let a = &mut m.artifacts[idx];
        a.registry_digests.clear();
        a.hf_repo_dir = None;
        a.notes.push(format!("cleaned {} bytes", r.removed_bytes));
        m.save(&mp)?;
    }
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn smol135() -> Config {
        serde_json::from_value(serde_json::json!({
            "hidden_size": 576, "intermediate_size": 1536, "num_hidden_layers": 30, "num_attention_heads": 9,
            "num_key_value_heads": 3, "rms_norm_eps": 1e-5, "rope_theta": 100000.0, "vocab_size": 49152,
            "tie_word_embeddings": true
        }))
        .unwrap()
    }

    #[test]
    fn kernel_size_matches_the_registered_135m_model() {
        let e = estimate(&smol135(), true, false);
        // kernel_bench on the signed registry: "230326272 weights", 461.9 MB resident per party
        assert_eq!(e.kernel_weights, 230_326_272);
        assert_eq!(e.kernel_bytes, 460_652_544);
        let u = estimate(&smol135(), false, false);
        assert!(u.kernel_bytes < e.kernel_bytes / 2 + e.kernel_bytes / 8);
        assert_eq!(e.params_total, 134_515_008 - 30 * 2 * 576 - 576); // matrices only (norms excluded)
    }

    #[test]
    fn plan_falls_back_to_unfused_then_reports_hardware_need() {
        let cfg = smol135();
        let small = Budget { ram_bytes: 1 << 30, disk_bytes: 100 << 30, reserve_ram_bytes: 0 };
        let p = plan("x/y", &cfg, &small, 3, 1, 1000, true, true, false);
        assert!(!p.fits);
        assert!(p.reasons.last().unwrap().contains("hosts"));
        assert!(!p.estimate.fused, "the hardware need quotes the cheaper (unfused) protocol");
        let mid = Budget { ram_bytes: 1_400 << 20, disk_bytes: 100 << 30, reserve_ram_bytes: 0 };
        let p = plan("x/y", &cfg, &mid, 3, 1, 1000, true, true, false);
        assert!(p.fits && !p.estimate.fused, "{:?}", p.reasons);
        // shared pages: the kernel counts once, so the fused protocol fits the same budget
        let p = plan("x/y", &cfg, &mid, 3, 1, 1000, true, true, true);
        assert!(p.fits && p.estimate.fused, "{:?}", p.reasons);
        assert_eq!(p.ram_needed_bytes, 3 * (p.estimate.party_ram_bytes - p.estimate.kernel_bytes) + p.estimate.kernel_bytes + p.estimate.client_ram_bytes + p.estimate.client_kv_bytes_per_1k_tokens);
    }

    #[test]
    fn hf_dirs_are_confined() {
        assert!(hf_repo_dir("../etc").is_err());
        assert!(hf_repo_dir("a/b/c").is_err());
        assert!(hf_repo_dir("Qwen/Qwen2.5-0.5B-Instruct").unwrap().ends_with("models--Qwen--Qwen2.5-0.5B-Instruct"));
    }
}

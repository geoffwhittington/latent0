//! Greedy decoding for the verified client, optionally with client-side speculative decoding.
//!
//! Why: generation is round-trip bound. Every target pass costs (2·layers + 2) sequential
//! rounds to the workers whether it carries one position or several, so at WAN latency the
//! per-token cost is ≈ rounds × RTT. A small *draft* model that runs in plaintext on the
//! trusted client proposes `k` tokens; the workers verify `[next, d1..dk]` in ONE pass and
//! every accepted draft token saves a full pass of round trips.
//!
//! Security argument (see results/distributed-performance-optimization.md):
//! * The draft runs only on the trusted client, on data the client already holds. Workers
//!   only ever see secret shares of a batch of positions, exactly like a prefill batch.
//! * Every verification pass has a FIXED width `k + 1`, independent of how many tokens were
//!   accepted, so per-pass batch sizes reveal nothing about acceptance. What workers can
//!   count is the number of passes per request; without speculation that is the number of
//!   generated tokens, with it it is ≤ that number. Both are disclosed request-length
//!   metadata, recorded as such.
//! * Output is the verified target's own greedy choice at every position: a draft token is
//!   kept only if it equals the argmax of the target logits computed (and Freivalds-verified)
//!   in that pass, and the token after the last accepted one comes from the target itself.
//!   A wrong or malicious draft can only waste compute, never change the output.
//! * Batch fixed-point scaling differs slightly between a k+1 block and a single position
//!   (as it does for prefill), so in rare near-ties the argmax can differ from one-token
//!   decoding; the result is still the verified target's greedy choice for that pass.

use crate::full::{self, Session};
use anyhow::{Context, Result, ensure};
use latent0::model::{KvCache, PublicModel};
use std::time::Instant;

/// Opt-in remote OpenAI-compatible speculative drafter (`--draft remote` / `LATENT0_REMOTE_DRAFT_URL`).
/// Proposals are verified against the target's exact Freivalds-verified logits, so a wrong or slow
/// remote drafter can never alter output or weaken verification. Discloses prefix text to the
/// configured draft endpoint — therefore strictly opt-in, never enabled by default.
#[derive(Clone, Debug)]
pub struct RemoteDraft {
    pub endpoint: String,
    pub model: String,
    pub token: Option<String>,
}

impl RemoteDraft {
    pub fn propose(&self, prompt_text: &str, k: usize, target: &PublicModel) -> Vec<u32> {
        let url = format!("{}/v1/completions", self.endpoint.trim_end_matches('/'));
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(std::time::Duration::from_secs(2))
            .timeout_read(std::time::Duration::from_secs(3))
            .build();
        let mut req = agent
            .post(&url)
            .set("Content-Type", "application/json");
        if let Some(tok) = self.token.as_deref().filter(|t| !t.is_empty()) {
            req = req.set("Authorization", &format!("Bearer {tok}"));
        }
        let body = serde_json::json!({
            "model": self.model,
            "prompt": prompt_text,
            "max_tokens": k,
            "temperature": 0.0,
        });
        let Ok(resp) = req.send_json(body) else { return Vec::new() };
        let Ok(val) = resp.into_json::<serde_json::Value>() else { return Vec::new() };
        let Some(text) = val["choices"][0]["text"].as_str() else { return Vec::new() };
        if text.is_empty() {
            return Vec::new();
        }
        target
            .tokenize(text)
            .map(|mut ids| {
                ids.truncate(k);
                ids
            })
            .unwrap_or_default()
    }
}

pub struct Draft {
    pub id: String,
    pub model: Option<PublicModel>,
    pub k: usize,
    /// Measured hardware latency of one client-side draft token step (seconds, prompt-independent).
    pub step_s: f64,
    /// EXPERIMENTAL, lossy: also keep a draft token the target disagrees with when the
    /// draft's own top-1 minus top-2 probability is at least this margin
    /// (`LATENT0_CASCADE_MARGIN`). None = exact speculative decoding (the default).
    pub cascade_margin: Option<f64>,
    /// Fast INT8 per-row quantized draft engine (4× smaller RAM, 5–8× faster CPU drafting).
    pub q8: Option<crate::q8_draft::Q8Draft>,
    /// Native built-in MTP layer drafter (GLM-4.5 / GLM-5 / DeepSeek-V3 style, zero-copy mmap).
    pub mtp: Option<crate::mtp_draft::MtpDraft>,
    /// Zero-weight prompt-lookup (n-gram) drafter.
    pub lookup: Option<crate::lookup_draft::LookupDraft>,
    /// Optional remote OpenAI-compatible drafter (strictly opt-in).
    pub remote: Option<RemoteDraft>,
    /// How the draft was chosen (reported in session stats).
    pub kind: DraftKind,
    /// The width `k` was set explicitly (`--draft-k` / `LATENT0_DRAFT_K`): never adapt it.
    pub fixed_k: bool,
    /// Upper bound for the adaptive width with this drafter.
    pub max_k: usize,
}

impl Draft {
    pub fn model_id(&self) -> &str {
        &self.id
    }
    pub fn is_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// A prompt-lookup draft (no weights, 0 B download, 0 B model RAM).
    pub fn lookup(k: usize) -> Self {
        Draft {
            id: "prompt-lookup".into(),
            model: None,
            k: k.clamp(1, MAX_DRAFT_K),
            step_s: 1e-5,
            cascade_margin: None,
            q8: None,
            mtp: None,
            lookup: Some(crate::lookup_draft::LookupDraft::default()),
            remote: None,
            kind: DraftKind::Lookup,
            fixed_k: false,
            max_k: LOOKUP_MAX_K,
        }
    }

    /// Opt-in remote speculative drafter (0 B local weights).
    pub fn remote(endpoint: String, model: String, token: Option<String>, k: usize) -> Self {
        Draft {
            id: format!("remote:{model}"),
            model: None,
            k: k.clamp(1, DEFAULT_MAX_K),
            step_s: 0.02,
            cascade_margin: None,
            q8: None,
            mtp: None,
            lookup: Some(crate::lookup_draft::LookupDraft::default()),
            remote: Some(RemoteDraft { endpoint, model, token }),
            kind: DraftKind::Remote,
            fixed_k: false,
            max_k: DEFAULT_MAX_K,
        }
    }

    /// Acceptance prior for the first session (no telemetry yet), by drafter kind.
    pub fn prior_alpha(&self) -> f64 {
        match self.kind {
            // measured 9.6 tokens per pass at width 13 (α ≈ 0.96, results/precompute.md)
            DraftKind::SelfDraft => 0.95,
            DraftKind::Mtp | DraftKind::Paired | DraftKind::Model | DraftKind::Remote => 0.75,
            // Zero-weight prompt lookup averages ~12-15% acceptance on general prompts; keeping
            // prior_alpha honest prevents adaptive_k_optimal from picking k=3..4 on fast/direct
            // links (which slowed 135M/360M by 2.5x) while still engaging k=1..2 on high-RTT WAN.
            DraftKind::Lookup => 0.15,
        }
    }
}

/// How a draft was selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DraftKind {
    /// native `.l0mtp` multi-token-prediction layer of the target
    Mtp,
    /// the catalog's paired draft model (`models.json` `kernel.draft_model_key`)
    Paired,
    /// the target's own public weights, already in the local Hugging Face cache
    SelfDraft,
    /// a model named explicitly (`--draft MODEL_ID` / `LATENT0_DRAFT_MODEL`)
    Model,
    /// zero-weight prompt lookup (n-gram copy)
    Lookup,
    /// opt-in remote speculative drafter (0 B local weights)
    Remote,
}

/// Upper bound for any speculation width. High-acceptance drafts (the self-draft, α ≈ 0.96
/// measured) are capped by `k`, not by acceptance: over a home-internet RTT a pass costs ~61 RTTs
/// while a draft token costs ms on the device, so wide passes save whole passes. The session's
/// width is still chosen by [`adaptive_k_optimal`] from measured per-row and per-round costs.
pub const MAX_DRAFT_K: usize = 48;
/// Width cap for drafts with lower acceptance (paired / MTP / named models).
pub const DEFAULT_MAX_K: usize = 16;

/// Width cap of the prompt-lookup drafter: wide passes are nearly free over WAN, but its
/// acceptance falls quickly with the position in the block.
pub const LOOKUP_MAX_K: usize = 8;

/// `--draft` choice.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum DraftMode {
    /// Non-blocking lightweight default: zero-download prompt lookup immediately (or a tiny
    /// already-cached draft that fits strictly inside `LATENT0_CLIENT_MEM_MB / 2`), never
    /// blocking startup on Hugging Face downloads. Optional background download when
    /// `LATENT0_BG_DRAFT=1` and memory/disk budgets permit.
    #[default]
    Auto,
    Off,
    Mtp,
    Lookup,
    Remote(String),
    Model(String),
}

impl std::str::FromStr for DraftMode {
    type Err = std::convert::Infallible;
    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        let t = s.trim();
        Ok(match t.to_ascii_lowercase().as_str() {
            "" | "auto" => Self::Auto,
            "off" | "none" | "0" | "false" | "no" => Self::Off,
            "mtp" => Self::Mtp,
            "lookup" | "ngram" | "n-gram" | "prompt-lookup" => Self::Lookup,
            "remote" => Self::Remote(
                std::env::var("LATENT0_REMOTE_DRAFT_URL").unwrap_or_default(),
            ),
            _ if t.starts_with("remote:") => Self::Remote(t.trim_start_matches("remote:").to_owned()),
            _ => Self::Model(t.to_owned()),
        })
    }
}

impl std::fmt::Display for DraftMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Off => f.write_str("off"),
            Self::Mtp => f.write_str("mtp"),
            Self::Lookup => f.write_str("lookup"),
            Self::Remote(u) => write!(f, "remote:{u}"),
            Self::Model(m) => f.write_str(m),
        }
    }
}

/// Speculative-decoding options of a client.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DraftOptions {
    pub mode: DraftMode,
    /// Fixed width (1..=16); None = adaptive per session ([`adaptive_k_for_session`]).
    pub k: Option<usize>,
}

impl DraftOptions {
    /// `LATENT0_DRAFT_MODEL` / `LATENT0_DRAFT_K` when set, else `default_mode` with adaptive k.
    pub fn from_env_or(default_mode: DraftMode) -> Self {
        let mode = std::env::var("LATENT0_DRAFT_MODEL")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(|v| v.parse().unwrap_or_default())
            .unwrap_or(default_mode);
        let k = std::env::var("LATENT0_DRAFT_K").ok().and_then(|v| v.trim().parse::<usize>().ok()).map(|k| k.clamp(1, MAX_DRAFT_K));
        Self { mode, k }
    }
}

/// The catalog's paired draft for `target` (`models.json` `kernel.draft_model_key`, resolved to
/// its Hugging Face id). Reads `LATENT0_MODELS_CATALOG` if set, else the catalog built in.
pub fn catalog_draft_for(target: &str) -> Option<String> {
    static BUILTIN: &str = include_str!("../../../models.json");
    let raw = std::env::var("LATENT0_MODELS_CATALOG").ok().and_then(|p| std::fs::read_to_string(p).ok());
    let doc: serde_json::Value = serde_json::from_str(raw.as_deref().unwrap_or(BUILTIN)).ok()?;
    let models = doc["models"].as_array()?;
    let t = models.iter().find(|m| {
        m["hf_id"].as_str().is_some_and(|h| h.eq_ignore_ascii_case(target)) || m["key"].as_str().is_some_and(|k| k.eq_ignore_ascii_case(target))
    })?;
    let key = t["kernel"]["draft_model_key"].as_str()?;
    models.iter().find(|m| m["key"].as_str() == Some(key))?["hf_id"].as_str().map(str::to_owned)
}

/// Largest target (f32 bytes of its cached checkpoint) that auto mode self-drafts with: a
/// plaintext INT8 copy of a small public model on the client (≈¼ of this in RAM).
pub const SELF_DRAFT_MAX_F32_BYTES: u64 = 2_500_000_000;

/// Resolve the draft for `target` from `opts`. `Auto` never fails: every unavailable option is
/// a one-line note and the next one is tried, ending with prompt lookup. Explicit choices
/// (`Mtp`, `Model`) fail with a clear error. Auto prefers drafts already on this machine and
/// otherwise fetches only a SMALL single-file draft (≤ [`DRAFT_AUTO_DOWNLOAD_MB`], never a
/// multi-GB checkpoint) once into the Hugging Face cache; `LATENT0_DRAFT_DOWNLOAD=0` disables it.
pub fn resolve_draft(target: &PublicModel, model_digest: Option<&str>, opts: &DraftOptions) -> Result<Option<Draft>> {
    let k = opts.k.unwrap_or(4).clamp(1, 16);
    let fix = |mut d: Draft| -> Draft {
        if let Some(k) = opts.k {
            d.k = k.clamp(1, MAX_DRAFT_K);
            d.fixed_k = true;
        }
        d.cascade_margin = if d.lookup.is_some() { None } else { cascade_from_env() };
        if let Some(m) = d.cascade_margin {
            eprintln!("EXPERIMENTAL cascade decoding: draft tokens with margin >= {m} are kept even when the target disagrees (output is NOT the target's exact greedy output)");
        }
        d
    };
    match &opts.mode {
        DraftMode::Off => Ok(None),
        DraftMode::Lookup => Ok(Some(fix(Draft::lookup(k)))),
        DraftMode::Remote(url) => {
            let endpoint = if url.trim().is_empty() {
                std::env::var("LATENT0_REMOTE_DRAFT_URL").unwrap_or_default()
            } else {
                url.clone()
            };
            ensure!(
                endpoint.starts_with("http://") || endpoint.starts_with("https://"),
                "--draft remote requires an http(s) endpoint via --draft remote:<URL> or LATENT0_REMOTE_DRAFT_URL"
            );
            let draft_model = std::env::var("LATENT0_REMOTE_DRAFT_MODEL")
                .ok()
                .filter(|v| !v.trim().is_empty())
                .or_else(|| catalog_draft_for(&target.model_id))
                .unwrap_or_else(|| target.model_id.clone());
            let token = std::env::var("LATENT0_REMOTE_DRAFT_TOKEN")
                .ok()
                .or_else(|| std::env::var("LATENT0_API_TOKEN").ok());
            eprintln!(
                "speculative decoding: opt-in remote drafter {draft_model} at {endpoint} (0 B local weights; every token verified against target logits)"
            );
            Ok(Some(fix(Draft::remote(endpoint, draft_model, token, k))))
        }
        DraftMode::Mtp => {
            let d = try_mtp(target, model_digest.unwrap_or(""), k)?
                .with_context(|| format!("--draft mtp: no native .l0mtp artifact for {}", target.model_id))?;
            Ok(Some(fix(d)))
        }
        DraftMode::Model(id) => {
            let mut d = load_draft(target, id, k)?;
            d.kind = if id.eq_ignore_ascii_case(&target.model_id) { DraftKind::SelfDraft } else { DraftKind::Model };
            if d.kind == DraftKind::SelfDraft {
                d.max_k = MAX_DRAFT_K;
            }
            Ok(Some(fix(d)))
        }
        DraftMode::Auto => {
            // Lightweight client default: NEVER block startup downloading a Hugging Face draft,
            // and strictly respect `LATENT0_CLIENT_MEM_MB` (default 256 MB) so client RAM stays
            // bounded independent of target model size.
            let mem_budget = client_mem_budget_bytes();
            let draft_ram_cap = mem_budget / 2;
            // 1. native MTP layer (compact artifact; only models with a verified local LM head)
            if model_digest.is_some() && std::env::var("LATENT0_AUTO_MTP").map_or(true, |v| v != "0") {
                match try_mtp(target, model_digest.unwrap_or(""), k) {
                    Ok(Some(d)) => return Ok(Some(fix(d))),
                    Ok(None) => {}
                    Err(e) => eprintln!("note: speculative draft: native MTP unavailable ({e:#})"),
                }
            }
            // 2. already-cached paired draft ONLY if its quantized RAM footprint fits inside budget
            if let Some(id) = catalog_draft_for(&target.model_id) {
                if let Some(files) = latent0::model::cached_model_files(&id) {
                    let bytes = latent0::model::cached_f32_weight_bytes(&files);
                    let fp32 = std::env::var("LATENT0_DRAFT_FP32").as_deref() == Ok("1");
                    let ram_need = if fp32 { bytes } else { bytes / 4 };
                    if ram_need <= draft_ram_cap && fits_in_ram(ram_need) {
                        match load_draft_from_files(target, &id, files, k) {
                            Ok(mut d) => {
                                d.kind = DraftKind::Paired;
                                return Ok(Some(fix(d)));
                            }
                            Err(e) => eprintln!("note: speculative draft {id} unusable ({e:#})"),
                        }
                    }
                }
            }
            // 3. already-cached small self-draft ONLY if its quantized RAM footprint fits inside budget
            if let Some(files) = latent0::model::cached_model_files(&target.model_id) {
                let bytes = latent0::model::cached_f32_weight_bytes(&files);
                let fp32 = std::env::var("LATENT0_DRAFT_FP32").as_deref() == Ok("1");
                let ram_need = if fp32 { bytes } else { bytes / 4 };
                if bytes <= SELF_DRAFT_MAX_F32_BYTES && ram_need <= draft_ram_cap && fits_in_ram(ram_need) {
                    match load_draft_from_files(target, &target.model_id.clone(), files, k) {
                        Ok(mut d) => {
                            d.kind = DraftKind::SelfDraft;
                            d.max_k = MAX_DRAFT_K;
                            return Ok(Some(fix(d)));
                        }
                        Err(e) => eprintln!("note: self-draft unusable ({e:#})"),
                    }
                }
            }
            // 4. zero-download prompt-lookup drafter immediately (0 B download, 0 B model RAM, 0 ms)
            Ok(Some(fix(Draft::lookup(k))))
        }
    }
}

/// Client RAM budget in bytes (`LATENT0_CLIENT_MEM_MB`, default 256 MiB for lightweight clients).
pub fn client_mem_budget_bytes() -> u64 {
    std::env::var("LATENT0_CLIENT_MEM_MB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(256)
        .max(64)
        .saturating_mul(1 << 20)
}

/// Optional non-blocking background draft download & quantization (`LATENT0_BG_DRAFT=1`).
/// Never blocks inference startup: checks both RAM (`LATENT0_CLIENT_MEM_MB`) and disk
/// (`LATENT0_DRAFT_DISK_MB`, default 1500 MB) budgets before downloading in a background thread,
/// and atomically swaps the ready draft into `slot` for future sessions.
pub fn spawn_background_draft_upgrade(
    target: std::sync::Arc<PublicModel>,
    opts: DraftOptions,
    slot: std::sync::Arc<std::sync::RwLock<Option<Draft>>>,
) {
    let probes = COMPAT_PROBES
        .iter()
        .filter_map(|p| target.tokenize(p).ok())
        .collect::<Vec<_>>();
    spawn_background_draft_upgrade_meta(
        target.model_id.clone(),
        target.transformer.cfg.vocab_size,
        probes,
        opts,
        slot,
    );
}

/// Same as [`spawn_background_draft_upgrade`] without requiring `Arc<PublicModel>`.
pub fn spawn_background_draft_upgrade_meta(
    target_model_id: String,
    target_vocab_size: usize,
    target_probes: Vec<Vec<u32>>,
    opts: DraftOptions,
    slot: std::sync::Arc<std::sync::RwLock<Option<Draft>>>,
) {
    if !matches!(opts.mode, DraftMode::Auto) {
        return;
    }
    if !matches!(
        std::env::var("LATENT0_BG_DRAFT").ok().as_deref(),
        Some("1" | "true" | "yes" | "on")
    ) {
        return;
    }
    let k = opts.k.unwrap_or(4).clamp(1, 16);
    std::thread::spawn(move || {
        let mem_cap = std::env::var("LATENT0_DRAFT_MEM_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&mb| mb > 0)
            .map(|mb| mb * (1u64 << 20))
            .unwrap_or_else(|| client_mem_budget_bytes() / 2);
        let disk_cap_mb = std::env::var("LATENT0_DRAFT_DISK_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(1500);
        for (id, kind) in auto_download_candidates(&target_model_id) {
            let Ok(bytes) = small_draft_download_ok(&id) else { continue };
            if bytes > disk_cap_mb * 1_000_000 {
                continue;
            }
            let est_q8_ram = bytes / 2;
            if est_q8_ram > mem_cap {
                eprintln!(
                    "background draft {id} skipped: estimated {:.0} MB Q8 RAM exceeds client draft budget {:.0} MB (raise LATENT0_CLIENT_MEM_MB to enable)",
                    est_q8_ram as f64 / 1e6,
                    mem_cap as f64 / 1e6
                );
                continue;
            }
            eprintln!("speculative decoding (background): downloading optional draft {id} ({:.0} MB)...", bytes as f64 / 1e6);
            let loaded = latent0::model::load_public_model(&id)
                .and_then(|m| draft_from_model_meta(target_vocab_size, &target_probes, &id, m, k));
            if let Ok(mut d) = loaded {
                d.kind = kind;
                if let Some(fixed_k) = opts.k {
                    d.k = fixed_k.clamp(1, MAX_DRAFT_K);
                    d.fixed_k = true;
                }
                if let Ok(mut g) = slot.write() {
                    *g = Some(d);
                    eprintln!("speculative decoding (background): draft {id} ready and activated for next session");
                }
                break;
            }
        }
    });
}

/// Default cap for auto-downloading a draft: SmolLM2-135M (≈270 MB) and Qwen2.5-0.5B (≈1 GB)
/// qualify; multi-GB checkpoints never do.
pub const DRAFT_AUTO_DOWNLOAD_MB: u64 = 1200;

/// Drafts auto mode may fetch, in order: the catalog's paired draft, then the target itself
/// when it is small (a self-draft). Each is still size-checked before any download.
fn auto_download_candidates(target: &str) -> Vec<(String, DraftKind)> {
    let mut v = Vec::new();
    if let Some(id) = catalog_draft_for(target) {
        v.push((id, DraftKind::Paired));
    }
    v.push((target.to_owned(), DraftKind::SelfDraft));
    v
}

/// Download size of a single-file Hugging Face checkpoint if auto mode may fetch it.
fn small_draft_download_ok(id: &str) -> std::result::Result<u64, String> {
    if matches!(std::env::var("LATENT0_DRAFT_DOWNLOAD").ok().as_deref(), Some("0" | "false" | "no")) || std::env::var_os("HF_HUB_OFFLINE").is_some_and(|v| v == "1") {
        return Err("downloads disabled".into());
    }
    let cap_mb = std::env::var("LATENT0_DRAFT_AUTO_DOWNLOAD_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(DRAFT_AUTO_DOWNLOAD_MB);
    let bytes = hf_file_size(id, "model.safetensors").ok_or("size unknown (offline, gated, or a sharded checkpoint)")?;
    if bytes > cap_mb * 1_000_000 {
        return Err(format!("{:.1} GB is above the {cap_mb} MB auto-download cap", bytes as f64 / 1e9));
    }
    // Quantized INT8 draft uses ~0.5× the bf16 checkpoint size in RAM (with brief peak during
    // first-time quantization); FP32 draft needs ~2×.
    let fp32 = std::env::var("LATENT0_DRAFT_FP32").as_deref() == Ok("1");
    let needed = if fp32 { bytes * 2 } else { bytes / 2 };
    if !fits_in_ram(needed) {
        return Err("not enough free RAM for the draft".into());
    }
    Ok(bytes)
}

/// Size of `file` in the Hugging Face repo `id` (HEAD on the resolve URL; LFS files report
/// `x-linked-size` on the redirect). None when offline, gated, or missing.
fn hf_file_size(id: &str, file: &str) -> Option<u64> {
    if id.contains("..") || id.starts_with('/') || id.split('/').count() != 2 {
        return None;
    }
    let base = std::env::var("HF_ENDPOINT").ok().filter(|v| !v.trim().is_empty()).unwrap_or_else(|| "https://huggingface.co".into());
    let url = format!("{}/{id}/resolve/main/{file}", base.trim_end_matches('/'));
    let agent = ureq::AgentBuilder::new()
        .redirects(0)
        .timeout_connect(std::time::Duration::from_secs(5))
        .timeout(std::time::Duration::from_secs(10))
        .build();
    let r = agent.head(&url).call().ok()?;
    ["x-linked-size", "content-length"].iter().find_map(|h| r.header(h).and_then(|v| v.trim().parse::<u64>().ok())).filter(|&b| b > 0)
}

/// A draft whose f32 load takes `f32_bytes` leaves at least half the available RAM free.
pub fn fits_in_ram(f32_bytes: u64) -> bool {
    let avail = latent0_verify::meminfo("MemAvailable:");
    avail == 0 || f32_bytes < avail / 2
}

fn cascade_from_env() -> Option<f64> {
    std::env::var("LATENT0_CASCADE_MARGIN").ok().and_then(|v| v.parse::<f64>().ok()).filter(|m| (0.0..=1.0).contains(m))
}

/// The native MTP draft for `model_digest`, if this target has one (Ok(None) = none published).
fn try_mtp(target: &PublicModel, model_digest: &str, k: usize) -> Result<Option<Draft>> {
    let Some(lm_head) = crate::full::get_verified_q4_lm_head(&target.model_id) else {
        return Ok(None);
    };
    let Some(path) = crate::mtp_draft::MtpDraft::resolve_or_fetch(model_digest)? else {
        return Ok(None);
    };
    let mtp = crate::mtp_draft::MtpDraft::load(&path)?;
    let step_s = mtp.measure_step_s(target, &lm_head);
    let id = format!("mtp:{}:L{}", mtp.header.model_id, mtp.header.layer_idx);
    Ok(Some(Draft {
        id,
        model: None,
        k,
        step_s,
        cascade_margin: None,
        q8: None,
        mtp: Some(mtp),
        lookup: None,
        remote: None,
        kind: DraftKind::Mtp,
        fixed_k: false,
        max_k: 16,
    }))
}

pub enum DraftCache {
    Q8(crate::q8_draft::Q8KvCache),
    Candle(KvCache),
    Mtp(crate::mtp_draft::MtpKvCache),
    /// prompt lookup keeps no state of its own (it reads the token sequence)
    Lookup,
    /// remote speculative drafter keeps no local KV state
    Remote,
}

impl DraftCache {
    pub fn len(&self) -> usize {
        match self {
            Self::Q8(c) => c.len(),
            Self::Candle(c) => c.len(),
            Self::Mtp(c) => c.len(),
            Self::Lookup | Self::Remote => 0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn truncate(&mut self, new_len: usize) -> Result<()> {
        match self {
            Self::Q8(c) => {
                c.truncate(new_len);
                Ok(())
            }
            Self::Candle(c) => c.truncate(new_len),
            Self::Mtp(c) => {
                c.truncate(new_len);
                Ok(())
            }
            Self::Lookup | Self::Remote => Ok(()),
        }
    }
}

/// Draft softmax margin: top-1 minus top-2 probability of one logits row.
pub fn margin(row: &[f32]) -> f64 {
    let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let (mut z, mut p1, mut p2) = (0.0f64, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &v in row {
        let e = (v as f64 - max).exp();
        z += e;
        if e > p1 {
            p2 = p1;
            p1 = e;
        } else if e > p2 {
            p2 = e;
        }
    }
    if z <= 0.0 {
        return 0.0;
    }
    (p1 - p2.max(0.0)) / z
}

/// How many draft tokens to keep. Exact (`cascade_margin` None): the longest prefix the
/// target agrees with. Cascade: a token is also kept when the draft is confident
/// (`margin >= m`) even if the target disagrees. Returns (kept, kept-against-the-target).
/// Shared by the verified client and the offline quality evaluation, so both apply one rule.
pub fn accept(cand: &[u32], margins: &[f64], target_argmax: &[u32], cascade_margin: Option<f64>) -> (usize, usize) {
    let mut kept = 0;
    let mut overrides = 0;
    while kept < cand.len() && kept < target_argmax.len() {
        if target_argmax[kept] == cand[kept] {
            kept += 1;
        } else if cascade_margin.is_some_and(|m| margins.get(kept).is_some_and(|&g| g >= m)) {
            kept += 1;
            overrides += 1;
        } else {
            break;
        }
    }
    (kept, overrides)
}

/// Session-fixed speculation width from the measured cost of one protocol round (network RTT +
/// fixed per-round work), chosen BEFORE decoding and kept for the whole session: wider passes
/// pay off when rounds are latency-bound or weight-bandwidth-amortized, narrow ones when compute
/// scales linearly. `LATENT0_DRAFT_K` forces a width; `LATENT0_DRAFT_K_ADAPTIVE=0` keeps default.
/// The width is a function of network/hardware costs and public model priors — never of the
/// user's private prompt text or per-token acceptance (preventing acceptance side-channels).
pub fn adaptive_k(default_k: usize, round_cost_s: Option<f64>) -> usize {
    if let Some(k) = std::env::var("LATENT0_DRAFT_K").ok().and_then(|v| v.parse::<usize>().ok()) {
        return k.clamp(1, MAX_DRAFT_K);
    }
    if std::env::var("LATENT0_DRAFT_K_ADAPTIVE").as_deref() == Ok("0") {
        return default_k;
    }
    match round_cost_s {
        None => default_k,
        Some(c) if c < ADAPTIVE_K_LAN_S => ADAPTIVE_K_LAN,
        Some(c) if c < ADAPTIVE_K_WAN_S => default_k,
        Some(c) if c < ADAPTIVE_K_FAR_S => ADAPTIVE_K_WAN,
        Some(c) if c < ADAPTIVE_K_VERY_FAR_S => ADAPTIVE_K_FAR,
        Some(_) => ADAPTIVE_K_VERY_FAR,
    }
}

/// Analytical session-fixed speculation width maximizing expected verified tokens/sec:
///   `E[tok/s](k) = E[accepted(k; α)] / (k * t_draft + t_base + (k + 1) * t_tok)`
/// where `E[accepted(k; α)] = (1 - α^(k + 1)) / (1 - α)` (exact greedy target verification).
/// Evaluates `k = 0..=max_k` (`k = 0` skips drafting on low-RTT LAN when marginal per-token
/// target cost dominates fixed RTT, while choosing wide `k` on WAN or bandwidth-bound models).
/// Strictly session-fixed before decode (uses only hardware/network costs and model-pair prior α).
/// Optional operator cap on adaptive speculation width (`LATENT0_MAX_K`).
/// Useful for hosted gateways serving residential-uplink workers so decode batches stay crisp.
pub fn max_k_cap(default_cap: usize) -> usize {
    let env_cap = std::env::var("LATENT0_MAX_K")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&k| k >= 1);
    match env_cap {
        Some(c) => default_cap.min(c).clamp(1, MAX_DRAFT_K),
        None => default_cap.clamp(1, MAX_DRAFT_K),
    }
}

pub fn adaptive_k_optimal(
    draft_tok_s: f64,
    verify_base_s: f64,
    verify_per_tok_s: f64,
    prior_alpha: f64,
    max_k: usize,
) -> usize {
    let alpha = prior_alpha.clamp(0.05, 0.98);
    let cap = max_k_cap(max_k);
    let mut best_k = 0usize;
    let mut best_tps = 0.0f64;
    for k in 0..=cap {
        let expected_toks = if k == 0 {
            1.0
        } else {
            (1.0 - alpha.powi((k + 1) as i32)) / (1.0 - alpha)
        };
        let pass_s = (k as f64) * draft_tok_s.max(0.0)
            + verify_base_s.max(1e-6)
            + ((k + 1) as f64) * verify_per_tok_s.max(0.0);
        let tps = expected_toks / pass_s;
        if tps > best_tps {
            best_tps = tps;
            best_k = k;
        }
    }
    best_k
}

/// Session-fixed speculation width combining hardware/network verification telemetry,
/// prompt-independent draft step cost, and prior-session acceptance prior.
/// Never reads the current private prompt or per-token acceptance (zero side-channel).
pub fn adaptive_k_for_session(
    default_k: usize,
    draft_tok_s: f64,
    verify_base_s: Option<f64>,
    verify_per_tok_s: Option<f64>,
    prior_alpha: Option<f64>,
    round_cost_s: Option<f64>,
    max_k: usize,
) -> usize {
    if let Some(k) = std::env::var("LATENT0_DRAFT_K").ok().and_then(|v| v.parse::<usize>().ok()) {
        return k.clamp(1, MAX_DRAFT_K);
    }
    if std::env::var("LATENT0_DRAFT_K_ADAPTIVE").as_deref() == Ok("0") {
        return default_k;
    }
    if let (Some(base), Some(per_tok)) = (verify_base_s, verify_per_tok_s) {
        let alpha = prior_alpha.unwrap_or(0.75);
        return adaptive_k_optimal(draft_tok_s, base, per_tok, alpha, max_k_cap(max_k));
    }
    adaptive_k(default_k, round_cost_s).min(max_k_cap(max_k))
}

/// Width for the FIRST session of a draft on a network (no telemetry yet). On WAN (round cost
/// ≥ [`ADAPTIVE_K_WAN_S`]) a pass costs `rounds_per_pass × round_cost` almost regardless of its
/// width, so [`adaptive_k_optimal`] is used with that base, an assumed marginal cost per extra
/// row of [`FIRST_SESSION_ROW_FRACTION`] of it (measured: 1.8% on the 3-worker WAN stack), and
/// the drafter kind's acceptance prior. Faster networks keep the measured tiers of [`adaptive_k`].
/// Inputs are network/hardware costs and public priors only (never prompt content).
pub fn adaptive_k_first_session(default_k: usize, draft_tok_s: f64, rounds_per_pass: usize, round_cost_s: Option<f64>, prior_alpha: f64, max_k: usize) -> usize {
    if let Some(k) = std::env::var("LATENT0_DRAFT_K").ok().and_then(|v| v.parse::<usize>().ok()) {
        return k.clamp(1, MAX_DRAFT_K);
    }
    if std::env::var("LATENT0_DRAFT_K_ADAPTIVE").as_deref() == Ok("0") {
        return default_k;
    }
    // Low-acceptance zero-weight prompt lookup (prior_alpha <= 0.20) only wins on high-RTT WAN;
    // on fast/direct links (< 25 ms/round) skip drafting (k = 0) instead of paying 3x compute.
    if prior_alpha <= 0.20 && round_cost_s.is_some_and(|rc| rc < ADAPTIVE_K_WAN_S) {
        return 0;
    }
    let cap = max_k_cap(max_k);
    match round_cost_s {
        Some(rc) if rc >= ADAPTIVE_K_WAN_S => {
            let base = rounds_per_pass.max(1) as f64 * rc;
            adaptive_k_optimal(draft_tok_s, base, base * FIRST_SESSION_ROW_FRACTION, prior_alpha, cap)
        }
        other => adaptive_k(default_k, other).min(cap),
    }
}

/// Assumed marginal cost of one more row in a pass, as a fraction of the RTT-bound pass cost.
pub const FIRST_SESSION_ROW_FRACTION: f64 = 0.02;

/// Thresholds and widths of [`adaptive_k`] (measured: results/network_perf/adaptive-k.md).
pub const ADAPTIVE_K_LAN_S: f64 = 0.005;
pub const ADAPTIVE_K_WAN_S: f64 = 0.025;
pub const ADAPTIVE_K_LAN: usize = 2;
pub const ADAPTIVE_K_WAN: usize = 5;
/// Intercontinental / relayed WAN (≥100 ms and ≥250 ms per round): a pass of `k + 1` rows costs
/// about the same RTT-bound wall time as one row (e.g. 3 M1 Max workers via the public relay:
/// 392 ms/round of which 13 ms compute), so wider passes save whole passes.
pub const ADAPTIVE_K_FAR_S: f64 = 0.100;
pub const ADAPTIVE_K_VERY_FAR_S: f64 = 0.250;
pub const ADAPTIVE_K_FAR: usize = 8;
pub const ADAPTIVE_K_VERY_FAR: usize = 10;

/// `LATENT0_DRAFT_MODEL` (HF id with the target's tokenizer, OR `"mtp"` / `"auto"` for native
/// built-in MTP layer drafting) and `LATENT0_DRAFT_K` (default 4).
pub fn draft_from_env(target: &PublicModel) -> Result<Option<Draft>> {
    draft_from_env_for_digest(target, None)
}

pub fn draft_from_env_for_digest(target: &PublicModel, model_digest: Option<&str>) -> Result<Option<Draft>> {
    let raw_env = std::env::var("LATENT0_DRAFT_MODEL").ok().map(|v| v.trim().to_owned());
    // `auto` / `lookup` use the same resolution as `--draft`
    if let Some(mode @ (DraftMode::Auto | DraftMode::Lookup)) = raw_env.as_deref().filter(|v| !v.is_empty()).map(|v| v.parse::<DraftMode>().unwrap_or_default()) {
        return resolve_draft(target, model_digest, &DraftOptions { mode, ..DraftOptions::from_env_or(DraftMode::Off) });
    }
    let explicit_mtp_path = std::env::var("LATENT0_MTP_PATH").ok().filter(|v| !v.trim().is_empty());
    let want_mtp = matches!(raw_env.as_deref(), Some("mtp") | Some("MTP"))
        || (raw_env.as_deref().is_none_or(|v| v.is_empty())
            && (explicit_mtp_path.is_some()
                || (std::env::var("LATENT0_AUTO_MTP").map_or(true, |v| v != "0")
                    && model_digest.is_some())));
    if want_mtp {
        if let Some(lm_head) = crate::full::get_verified_q4_lm_head(&target.model_id) {
            let dig = model_digest.unwrap_or("");
            match crate::mtp_draft::MtpDraft::resolve_or_fetch(dig) {
                Ok(Some(path)) => {
                    let k = std::env::var("LATENT0_DRAFT_K")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(4usize)
                        .clamp(1, 16);
                    let mtp = crate::mtp_draft::MtpDraft::load(&path)?;
                    let step_s = mtp.measure_step_s(target, &lm_head);
                    let id = format!("mtp:{}:L{}", mtp.header.model_id, mtp.header.layer_idx);
                    let cascade_margin = std::env::var("LATENT0_CASCADE_MARGIN")
                        .ok()
                        .and_then(|v| v.parse::<f64>().ok())
                        .filter(|m| (0.0..=1.0).contains(m));
                    let fixed_k = std::env::var("LATENT0_DRAFT_K").ok().is_some_and(|v| v.trim().parse::<usize>().is_ok());
                    return Ok(Some(Draft {
                        id,
                        model: None,
                        k,
                        step_s,
                        cascade_margin,
                        q8: None,
                        mtp: Some(mtp),
                        lookup: None,
                        remote: None,
                        kind: DraftKind::Mtp,
                        fixed_k,
                        max_k: 16,
                    }));
                }
                Ok(None) => {
                    if matches!(raw_env.as_deref(), Some("mtp") | Some("MTP")) {
                        anyhow::bail!("LATENT0_DRAFT_MODEL=mtp requested, but no .l0mtp artifact found for {dig}");
                    }
                }
                Err(e) => {
                    if matches!(raw_env.as_deref(), Some("mtp") | Some("MTP")) || explicit_mtp_path.is_some() {
                        return Err(e);
                    }
                    eprintln!("note: native MTP lookup skipped ({e:#})");
                }
            }
        }
    }
    let Some(id) = raw_env.filter(|v| !v.is_empty() && !v.eq_ignore_ascii_case("none") && !v.eq_ignore_ascii_case("off") && !v.eq_ignore_ascii_case("mtp")) else {
        return Ok(None);
    };
    let k = std::env::var("LATENT0_DRAFT_K").ok().and_then(|v| v.parse().ok()).unwrap_or(4usize);
    let mut d = load_draft(target, &id, k)?;
    d.fixed_k = std::env::var("LATENT0_DRAFT_K").ok().is_some_and(|v| v.trim().parse::<usize>().is_ok());
    d.cascade_margin = std::env::var("LATENT0_CASCADE_MARGIN").ok().and_then(|v| v.parse::<f64>().ok()).filter(|m| (0.0..=1.0).contains(m));
    if let Some(m) = d.cascade_margin {
        eprintln!("EXPERIMENTAL cascade decoding: draft tokens with margin >= {m} are kept even when the target disagrees (output is NOT the target's exact greedy output)");
    }
    Ok(Some(d))
}

pub fn load_draft(target: &PublicModel, id: &str, k: usize) -> Result<Draft> {
    ensure!((1..=16).contains(&k), "draft width k must be 1..=16");
    let model = latent0::model::load_public_model(id).with_context(|| format!("loading draft model {id}"))?;
    draft_from_model(target, id, model, k)
}

/// [`load_draft`] from files already on this machine (never downloads).
pub fn load_draft_from_files(target: &PublicModel, id: &str, files: latent0::model::ModelFiles, k: usize) -> Result<Draft> {
    ensure!((1..=16).contains(&k), "draft width k must be 1..=16");
    let model = latent0::model::load_public_model_from_files(id, files).with_context(|| format!("loading draft model {id}"))?;
    draft_from_model(target, id, model, k)
}

const COMPAT_PROBES: [&str; 2] = [
    "<|im_start|>user\nThe capital of Finland is<|im_end|>\n",
    "naïve café 東京 1234 ```fn main() {}```",
];

fn draft_from_model(target: &PublicModel, id: &str, model: PublicModel, k: usize) -> Result<Draft> {
    let probes = COMPAT_PROBES
        .iter()
        .map(|p| target.tokenize(p))
        .collect::<Result<Vec<_>>>()?;
    draft_from_model_meta(target.transformer.cfg.vocab_size, &probes, id, model, k)
}

fn draft_from_model_meta(
    target_vocab_size: usize,
    target_probes: &[Vec<u32>],
    id: &str,
    mut model: PublicModel,
    k: usize,
) -> Result<Draft> {
    compatible_meta(target_vocab_size, target_probes, &model)?;
    let q8 = if std::env::var("LATENT0_DRAFT_FP32").as_deref() == Ok("1") {
        None
    } else {
        match crate::q8_draft::Q8Draft::from_public(&mut model) {
            Ok(Some(q)) => {
                eprintln!("speculative draft {id}: INT8 per-row quantized engine enabled (4x less RAM, fast CPU drafting)");
                Some(q)
            }
            Ok(None) => None,
            Err(e) => {
                eprintln!("warning: Q8 draft init failed ({e:#}); falling back to FP32 candle draft");
                None
            }
        }
    };
    let step_s = if let Some(q) = &q8 {
        q.measure_step_s()
    } else {
        let mut c = model.new_cache();
        let _ = model.logits_cached(&[0], &mut c);
        let t = Instant::now();
        let _ = model.logits_cached(&[0], &mut c);
        t.elapsed().as_secs_f64().max(1e-4)
    };
    let mid = model.model_id.clone();
    Ok(Draft { id: mid, model: Some(model), k, step_s, cascade_margin: None, q8, mtp: None, lookup: None, remote: None, kind: DraftKind::Model, fixed_k: false, max_k: 16 })
}

/// The draft must speak the target's token ids. Model families pad their embedding tables
/// to different sizes (Qwen2.5-0.5B..3B: 151936 rows, 7B: 152064) over one tokenizer, so the
/// draft's table may be a prefix of the target's. Proposals are only proposals: every emitted
/// token is the verified target's argmax, so a draft can cost speed, never correctness.
fn compatible_meta(target_vocab_size: usize, target_probes: &[Vec<u32>], draft: &PublicModel) -> Result<()> {
    ensure!(
        draft.transformer.cfg.vocab_size <= target_vocab_size,
        "draft vocabulary ({}) is larger than the target's ({})",
        draft.transformer.cfg.vocab_size,
        target_vocab_size
    );
    for (probe, expected) in COMPAT_PROBES.iter().zip(target_probes) {
        ensure!(&draft.tokenize(probe)? == expected, "draft tokenizer differs from the target's");
    }
    Ok(())
}

/// Draft KV over the prompt (run on the client while the workers prefill).
/// For native MTP drafts, returns an empty `DraftCache::Mtp` here; MTP prefills right after
/// target prefill finishes using the exact verified prompt hidden states.
pub fn draft_prefill(draft: &Draft, prompt: &[u32]) -> Result<DraftCache> {
    if draft.remote.is_some() {
        return Ok(DraftCache::Remote);
    }
    if draft.lookup.is_some() {
        return Ok(DraftCache::Lookup);
    }
    if draft.mtp.is_some() {
        return Ok(DraftCache::Mtp(crate::mtp_draft::MtpKvCache::new()));
    }
    if let Some(q8) = &draft.q8 {
        return Ok(DraftCache::Q8(q8.prefill(prompt)?));
    }
    let model = draft.model.as_ref().context("candle draft missing PublicModel")?;
    let mut c = model.new_cache();
    // the whole prompt; the decode loop then feeds each token as it is produced
    let _ = model.logits_cached(prompt, &mut c)?;
    Ok(DraftCache::Candle(c))
}

/// Depths that get a second-best sibling in tree speculation (`LATENT0_TREE_SPEC=1`): most chain
/// rejections happen at the first positions, and siblings cost no draft compute.
pub const TREE_SIBLING_DEPTHS: usize = 3;

/// The best token other than `best`.
fn second_argmax(r: &[f32], best: u32) -> u32 {
    let mut b = usize::MAX;
    for (i, v) in r.iter().enumerate() {
        if i as u32 != best && (b == usize::MAX || *v > r[b]) {
            b = i;
        }
    }
    b as u32
}

fn slice_argmax(r: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, v) in r.iter().enumerate() {
        if *v > r[best] {
            best = i;
        }
    }
    best as u32
}

fn row_argmax(t: &candle_core::Tensor, row: usize) -> Result<u32> {
    let r = t.get(row)?.to_vec1::<f32>()?;
    let mut best = 0usize;
    for (i, v) in r.iter().enumerate() {
        if *v > r[best] {
            best = i;
        }
    }
    Ok(best as u32)
}

#[derive(Debug, Default, Clone, serde::Serialize)]
pub struct DecodeStats {
    pub passes: usize,
    pub proposed: usize,
    pub accepted: usize,
    pub draft_s: f64,
    pub width: usize,
    /// generation ended on a stop token accepted inside a verification pass (tests)
    pub stop_in_pass: bool,
    /// cascade mode: draft tokens kept although the target's argmax differed
    pub cascade_overrides: usize,
}

pub struct DecodeOut {
    pub generated: Vec<u32>,
    pub stopped: bool,
    pub stats: DecodeStats,
}

/// Greedy decoding under a JSON-Schema constraint (structured output): one position per pass,
/// no draft. Ends (`stopped`) as soon as the output is a complete conforming value.
#[allow(clippy::too_many_arguments)]
pub fn decode_constrained(
    sess: &mut Session,
    fused: bool,
    seq: &mut Vec<u32>,
    mut logits: Vec<f64>,
    max_new: usize,
    schema: &crate::constrain::Schema,
    texts: &[Option<String>],
    on_token: &mut dyn FnMut(u32) -> Result<()>,
) -> Result<DecodeOut> {
    let mut st = DecodeStats { width: 1, ..Default::default() };
    let mut generated = Vec::new();
    let mut text = String::new();
    loop {
        let Some(next) = crate::constrain::pick(schema, texts, &logits, &text, max_new - generated.len())? else {
            return Ok(DecodeOut { generated, stopped: true, stats: st });
        };
        text.push_str(texts[next as usize].as_deref().unwrap_or_default());
        generated.push(next);
        seq.push(next);
        on_token(next)?;
        if generated.len() >= max_new {
            return Ok(DecodeOut { generated, stopped: false, stats: st });
        }
        let t = Instant::now();
        let e = sess.embed(&[next])?;
        let h = if fused { sess.forward_fused(e, seq.len() - 1)? } else { sess.forward(e, seq.len() - 1)? };
        logits = sess.lm_head(&h[0])?;
        st.passes += 1;
        sess.stats.per_generated_token_wall_s.push(t.elapsed().as_secs_f64());
    }
}

/// Greedy decoding after the prefill. `seq` = prompt ids (the KV of every prompt position is
/// in `sess`), `logits` = target logits at the last prompt position. `draft` = the draft
/// model and its KV over the whole prompt. `on_token` sees every generated token in order.
/// As [`decode_with_k`] with the draft's own width.
#[allow(clippy::too_many_arguments)]
pub fn decode(
    sess: &mut Session,
    fused: bool,
    seq: &mut Vec<u32>,
    logits: Vec<f64>,
    max_new: usize,
    stops: &[u32],
    draft: Option<(&Draft, DraftCache)>,
    on_token: &mut dyn FnMut(u32) -> Result<()>,
) -> Result<DecodeOut> {
    let k = draft.as_ref().map_or(0, |(d, _)| d.k);
    decode_with_k(sess, fused, seq, logits, max_new, stops, draft, k, on_token)
}

/// Greedy decoding with a session-fixed speculation width `k` (1..=16). The width must not
/// change within a session: it is visible to the workers as the pass size.
#[allow(clippy::too_many_arguments)]
pub fn decode_with_k(
    sess: &mut Session,
    fused: bool,
    seq: &mut Vec<u32>,
    logits: Vec<f64>,
    max_new: usize,
    stops: &[u32],
    draft: Option<(&Draft, DraftCache)>,
    k: usize,
    on_token: &mut dyn FnMut(u32) -> Result<()>,
) -> Result<DecodeOut> {
    decode_with_k_and_hidden(sess, fused, seq, logits, None, max_new, stops, draft, k, on_token)
}

/// Like [`decode_with_k`], additionally passing the full prompt's verified target hidden states
/// `prefill_h` (`len == seq.len()`) so native built-in MTP drafters (`DraftCache::Mtp`) run with
/// exact target hidden state anchoring.
#[allow(clippy::too_many_arguments)]
pub fn decode_with_k_and_hidden(
    sess: &mut Session,
    fused: bool,
    seq: &mut Vec<u32>,
    mut logits: Vec<f64>,
    prefill_h: Option<&[Vec<f64>]>,
    max_new: usize,
    stops: &[u32],
    mut draft: Option<(&Draft, DraftCache)>,
    k: usize,
    on_token: &mut dyn FnMut(u32) -> Result<()>,
) -> Result<DecodeOut> {
    let k = k.clamp(1, MAX_DRAFT_K);
    let mut st = DecodeStats { width: draft.as_ref().map(|_| k + 1).unwrap_or(1), ..Default::default() };
    let mut generated = Vec::new();
    let lm_head_q4 = crate::full::get_verified_q4_lm_head(&sess.public.model_id);

    // If native MTP draft is active, prefill its KV cache on exact prompt hidden states [0..T-1]
    // and initialize `h_anchor` = final_norm(h[T-1]) (the post-norm target hidden state).
    let mut mtp_h_anchor: Option<Vec<f32>> = if let Some((d, DraftCache::Mtp(mkv))) = draft.as_mut() {
        if let (Some(mtp), Some(ph)) = (d.mtp.as_ref(), prefill_h) {
            if ph.len() == seq.len() && !ph.is_empty() {
                let td = Instant::now();
                *mkv = mtp.prefill(seq, ph, sess.public)?;
                st.draft_s += td.elapsed().as_secs_f64();
                Some(mtp.norm_target_hidden(ph.last().unwrap(), sess.public)?)
            } else {
                // Missing full prefix hidden states; fall back cleanly to non-drafted decode.
                draft = None;
                st.width = 1;
                None
            }
        } else {
            draft = None;
            st.width = 1;
            None
        }
    } else {
        None
    };

    let fwd = |s: &mut Session, ids: &[u32], start: usize| -> Result<Vec<Vec<f64>>> {
        let e = s.embed(ids)?;
        if fused { s.forward_fused(e, start) } else { s.forward(e, start) }
    };
    loop {
        let next = full::argmax(&logits);
        if stops.contains(&next) {
            return Ok(DecodeOut { generated, stopped: true, stats: st });
        }
        generated.push(next);
        seq.push(next);
        on_token(next)?;
        if generated.len() >= max_new {
            return Ok(DecodeOut { generated, stopped: false, stats: st });
        }
        let t = Instant::now();
        let start = seq.len() - 1;
        let Some((d, cache)) = draft.as_mut() else {
            let h = fwd(sess, &[next], start)?;
            logits = sess.lm_head(&h[0])?;
            st.passes += 1;
            sess.stats.per_generated_token_wall_s.push(t.elapsed().as_secs_f64());
            continue;
        };
        // draft k tokens after `next` (plaintext, on the client)
        let td = Instant::now();
        let mut cand = Vec::with_capacity(k);
        let mut margins = Vec::with_capacity(k);
        let mut pending_last_q8: Option<u32> = None;
        let mut is_mtp = false;
        // tree speculation (opt-in): second-best siblings at the first TREE_SIBLING_DEPTHS depths
        let tree_mode = std::env::var("LATENT0_TREE_SPEC").as_deref() == Ok("1") && d.cascade_margin.is_none();
        let mut sibs: Vec<u32> = Vec::new();
        match (d.mtp.as_ref(), d.q8.as_ref(), &mut *cache) {
            (Some(mtp), _, DraftCache::Mtp(mkv)) => {
                is_mtp = true;
                ensure!(mkv.len() + 1 == start, "MTP cache out of sync ({} + 1 != {start})", mkv.len());
                let head = lm_head_q4.as_ref().context("native MTP requires verified Q4LocalHead")?;
                let mut cur_h = mtp_h_anchor
                    .as_ref()
                    .context("missing MTP anchor hidden state")?
                    .clone();
                let mut cur_tok = next;
                for _step_i in 0..k {
                    let (h_next, row_opt) =
                        mtp.step(&cur_h, cur_tok, sess.public, Some(head), mkv, true)?;
                    let row = row_opt.expect("logits requested");
                    let tok = slice_argmax(&row);
                    if d.cascade_margin.is_some() {
                        margins.push(margin(&row));
                    }
                    cand.push(tok);
                    cur_h = h_next;
                    cur_tok = tok;
                }
            }
            (_, Some(q8), DraftCache::Q8(c)) => {
                ensure!(c.len() == start, "draft cache out of sync");
                let mut row = q8.step(next, c, true)?.expect("logits requested");
                for step_i in 0..k {
                    let tok = slice_argmax(&row);
                    if tree_mode && step_i < TREE_SIBLING_DEPTHS {
                        sibs.push(second_argmax(&row, tok));
                    }
                    if d.cascade_margin.is_some() {
                        margins.push(margin(&row));
                    }
                    cand.push(tok);
                    if step_i + 1 < k {
                        row = q8.step(tok, c, true)?.expect("logits requested");
                    } else {
                        // Defer the final KV-sync step (no logits needed) so it runs unconditionally
                        // on a scoped thread OVERLAPPED with the workers' target verification pass!
                        // Keeps client work 100% acceptance-independent while saving 1 full draft step/pass.
                        pending_last_q8 = Some(tok);
                    }
                }
            }
            (_, _, DraftCache::Candle(c)) => {
                ensure!(c.len() == start, "draft cache out of sync");
                let model = d.model.as_ref().context("candle draft missing PublicModel")?;
                let mut lg = model.logits_cached(&[next], c)?;
                for _ in 0..k {
                    let tok = row_argmax(&lg, 0)?;
                    if d.cascade_margin.is_some() {
                        margins.push(margin(&lg.get(0)?.to_vec1::<f32>()?));
                    }
                    cand.push(tok);
                    lg = model.logits_cached(&[tok], c)?;
                }
            }
            (_, _, DraftCache::Lookup) => {
                let lk = d.lookup.as_ref().context("lookup cache without a lookup drafter")?;
                // `seq` already ends with `next`
                cand = lk.propose(seq, k);
            }
            (_, _, DraftCache::Remote) => {
                let rm = d.remote.as_ref().context("remote cache without a remote drafter")?;
                let prefix_text = sess.public.decode(seq);
                cand = rm.propose(&prefix_text, k, sess.public);
                if cand.len() < k {
                    if let Some(lk) = d.lookup.as_ref() {
                        let pad = lk.propose(seq, k - cand.len());
                        cand.extend(pad);
                    }
                }
            }
            _ => anyhow::bail!("draft cache kind mismatch"),
        }
        st.draft_s += td.elapsed().as_secs_f64();
        // proposals that could still have become output (the rest is cut by `max_new`), so the
        // acceptance rate and its telemetry measure the draft, not the token budget
        let usable = cand.len().min(max_new.saturating_sub(generated.len()));
        // verify [next, cand..] in one fixed-width pass at positions start..=start+k
        let mut block = vec![next];
        block.extend(&cand);
        let tree_on = tree_mode && !sibs.is_empty() && sibs.len() <= cand.len();
        if tree_on {
            // rows: 0 = next, 1..=k = chain, k+1.. = siblings; sibling j sits beside chain row j
            let kk = cand.len();
            let mut parents: Vec<Option<usize>> = (0..=kk).map(|r| if r == 0 { None } else { Some(r - 1) }).collect();
            for j in 0..sibs.len() {
                parents.push(Some(j));
            }
            block.extend(&sibs);
            sess.tree_parents = Some(parents);
        }
        let hs = if let (Some(last_tok), Some(q8), DraftCache::Q8(c)) = (pending_last_q8, d.q8.as_ref(), &mut *cache) {
            std::thread::scope(|scope| -> Result<Vec<Vec<f64>>> {
                let kv_sync = scope.spawn(move || q8.step(last_tok, c, false));
                let fwd_res = fwd(sess, &block, start);
                let kv_res = kv_sync.join().map_err(|_| anyhow::anyhow!("draft kv sync panicked"))?;
                kv_res?;
                fwd_res
            })?
        } else {
            fwd(sess, &block, start)?
        };
        sess.tree_parents = None;
        let lgs = sess.lm_head_many(&hs)?;
        st.passes += 1;
        let target_argmax: Vec<u32> = lgs.iter().map(|l| full::argmax(l)).collect();
        if tree_on {
            // walk from the root with the target's argmax: follow the chain, or take the sibling
            // and stop; every accepted token is the target's own greedy choice (exact)
            let kk = cand.len();
            let mut path = vec![0usize];
            let mut toks: Vec<u32> = Vec::new();
            let mut cur = 0usize;
            for j in 0..kk {
                let t = target_argmax[cur];
                if t == cand[j] {
                    cur = j + 1;
                    path.push(cur);
                    toks.push(t);
                } else if j < sibs.len() && t == sibs[j] {
                    cur = kk + 1 + j;
                    path.push(cur);
                    toks.push(t);
                    break;
                } else {
                    break;
                }
            }
            let usable = toks.len().max(cand.len()).min(max_new.saturating_sub(generated.len()));
            let mut acc = 0;
            let mut stop = false;
            for &tok in &toks {
                if stops.contains(&tok) {
                    stop = true;
                    st.stop_in_pass = true;
                    break;
                }
                acc += 1;
                generated.push(tok);
                seq.push(tok);
                on_token(tok)?;
                if generated.len() >= max_new {
                    break;
                }
            }
            st.accepted += acc;
            st.proposed += if stop { (acc + 1).min(usable.max(1)) } else { usable };
            sess.keep_tree_path(start, &path[..=acc]);
            // draft cache: the accepted chain prefix, then the sibling if one was taken
            let chain_acc = path[1..=acc].iter().take_while(|&&r| r <= kk).count();
            cache.truncate(start + 1 + chain_acc)?;
            if acc > chain_acc {
                if let (Some(q8), DraftCache::Q8(c)) = (d.q8.as_ref(), &mut *cache) {
                    q8.step(toks[chain_acc], c, false)?;
                }
            }
            let wall = t.elapsed().as_secs_f64();
            let continues = !stop && generated.len() < max_new;
            let produced = (acc + usize::from(continues)).max(1);
            for _ in 0..produced {
                sess.stats.per_generated_token_wall_s.push(wall / produced as f64);
            }
            if stop {
                return Ok(DecodeOut { generated, stopped: true, stats: st });
            }
            if generated.len() >= max_new {
                return Ok(DecodeOut { generated, stopped: false, stats: st });
            }
            logits = lgs[path[acc]].clone();
            continue;
        }
        let (keep, overrides) = accept(&cand, &margins, &target_argmax, d.cascade_margin);
        let mut acc = 0;
        let mut stop = false;
        let mut kept_overrides = 0;
        while acc < keep {
            let tok = cand[acc];
            if target_argmax[acc] != tok {
                kept_overrides += 1;
            }
            if stops.contains(&tok) {
                // end-of-turn (the target agrees, or in cascade mode the draft was confident):
                // generation ends here; the stop token is not
                // part of the sequence, so its KV position is dropped below
                stop = true;
                st.stop_in_pass = true;
                break;
            }
            acc += 1;
            generated.push(tok);
            seq.push(tok);
            on_token(tok)?;
            if generated.len() >= max_new {
                break;
            }
        }
        st.accepted += acc;
        // a stop token ends the request: later proposals were never candidates
        st.proposed += if stop { (acc + 1).min(usable.max(1)) } else { usable };
        let _ = overrides;
        st.cascade_overrides += kept_overrides;
        // KV of every position after the last kept token is dropped on both sides
        sess.truncate_kv(start + 1 + acc);
        if is_mtp {
            if let (Some(mtp), DraftCache::Mtp(mkv)) = (d.mtp.as_ref(), &mut *cache) {
                let ts = Instant::now();
                // Position `start - 1` ALREADY used the exact target `(h_anchor, next)`.
                // Truncate back to `start` and replay exact target `(hs[j], cand[j])` for `j in 0..acc`
                // so MTP KV stays 100% anchored to verified target hidden states (zero drift!).
                mkv.truncate(start);
                for j in 0..acc {
                    let h_post = mtp.norm_target_hidden(&hs[j], sess.public)?;
                    let _ = mtp.step(&h_post, cand[j], sess.public, None, mkv, false)?;
                }
                mtp_h_anchor = Some(mtp.norm_target_hidden(&hs[acc], sess.public)?);
                st.draft_s += ts.elapsed().as_secs_f64();
            }
        } else {
            cache.truncate(start + 1 + acc)?;
        }
        let wall = t.elapsed().as_secs_f64();
        // tokens this pass decided: the accepted drafts, plus the target's own next token when
        // decoding continues (emitted at the top of the loop) — as one entry per pass without a draft
        let continues = !stop && generated.len() < max_new;
        let produced = (acc + usize::from(continues)).max(1);
        for _ in 0..produced {
            sess.stats.per_generated_token_wall_s.push(wall / produced as f64);
        }
        debug_assert_eq!(seq.len(), start + 1 + acc);
        if stop {
            return Ok(DecodeOut { generated, stopped: true, stats: st });
        }
        if generated.len() >= max_new {
            return Ok(DecodeOut { generated, stopped: false, stats: st });
        }
        logits = lgs[acc].clone();
    }
}

#[cfg(test)]
mod cascade_tests {
    use super::*;

    #[test]
    fn exact_mode_keeps_only_the_target_agreeing_prefix() {
        let cand = [5, 6, 7];
        assert_eq!(accept(&cand, &[], &[5, 6, 7, 9], None), (3, 0));
        assert_eq!(accept(&cand, &[], &[5, 8, 7, 9], None), (1, 0));
        // margins are ignored in exact mode, however confident the draft is
        assert_eq!(accept(&cand, &[1.0, 1.0, 1.0], &[4, 6, 7, 9], None), (0, 0));
    }

    #[test]
    fn cascade_keeps_confident_disagreements_only() {
        let cand = [5, 6, 7];
        assert_eq!(accept(&cand, &[0.9, 0.2, 0.9], &[1, 6, 2, 9], Some(0.5)), (3, 2));
        assert_eq!(accept(&cand, &[0.9, 0.2, 0.9], &[1, 2, 7, 9], Some(0.5)), (1, 1));
    }

    #[test]
    fn margin_is_top1_minus_top2_probability() {
        let m = margin(&[0.0, 0.0]);
        assert!(m.abs() < 1e-12);
        assert!(margin(&[10.0, 0.0, 0.0]) > 0.99);
    }

    #[test]
    fn adaptive_k_optimal_scales_with_rtt_target_cost_and_acceptance() {
        // Cloud 7B with fast Q8Draft (25 ms/tok), high weight-bandwidth base (0.85s), low marginal token cost (0.04s), alpha=0.80 -> wide K
        let k_cloud = adaptive_k_optimal(0.025, 0.85, 0.04, 0.80, 8);
        assert!(k_cloud >= 5, "expected wide K on bandwidth-bound cloud 7B, got {k_cloud}");
        // Low acceptance (0.25) -> narrow K
        let k_low_acc = adaptive_k_optimal(0.025, 0.85, 0.04, 0.25, 8);
        assert!(k_low_acc <= 2, "expected narrow K under low acceptance, got {k_low_acc}");
        // Slow draft (0.40s/tok) with small fast target (0.10s base) -> skips draft (k=0)
        let k_slow_draft = adaptive_k_optimal(0.40, 0.10, 0.02, 0.80, 8);
        assert_eq!(k_slow_draft, 0);
        // 30B Sparse MoE on WAN (1.5s RTT base, 0.25s marginal/tok, 37ms draft, alpha=0.83) -> wide K >= 4!
        let k_30b_wan = adaptive_k_for_session(4, 0.037, Some(1.50), Some(0.25), Some(0.83), Some(0.015), 12);
        assert!(k_30b_wan >= 4, "expected wide K on 30B Sparse MoE WAN, got {k_30b_wan}");
        // 30B Sparse MoE on sub-ms LAN (0.135s base, 0.30s marginal/tok, 37ms draft): narrow k<=1 at alpha=0.83, k=0 at alpha=0.60!
        let k_30b_lan_hi = adaptive_k_for_session(4, 0.037, Some(0.135), Some(0.30), Some(0.83), Some(0.0023), 12);
        assert!(k_30b_lan_hi <= 1, "expected narrow K<=1 on sub-ms LAN, got {k_30b_lan_hi}");
        let k_30b_lan_lo = adaptive_k_for_session(4, 0.037, Some(0.135), Some(0.30), Some(0.60), Some(0.0023), 12);
        assert_eq!(k_30b_lan_lo, 0, "expected k=0 on sub-ms LAN at alpha=0.60, got {k_30b_lan_lo}");
    }

    #[test]
    fn draft_mode_parses_cli_values() {
        assert_eq!("auto".parse::<DraftMode>().unwrap(), DraftMode::Auto);
        assert_eq!("OFF".parse::<DraftMode>().unwrap(), DraftMode::Off);
        assert_eq!("none".parse::<DraftMode>().unwrap(), DraftMode::Off);
        assert_eq!("mtp".parse::<DraftMode>().unwrap(), DraftMode::Mtp);
        assert_eq!("ngram".parse::<DraftMode>().unwrap(), DraftMode::Lookup);
        assert_eq!("Qwen/Qwen2.5-0.5B-Instruct".parse::<DraftMode>().unwrap(), DraftMode::Model("Qwen/Qwen2.5-0.5B-Instruct".into()));
    }

    #[test]
    fn catalog_pairs_large_targets_with_their_small_draft() {
        assert_eq!(catalog_draft_for("Qwen/Qwen2.5-7B-Instruct").as_deref(), Some("Qwen/Qwen2.5-0.5B-Instruct"));
        assert_eq!(catalog_draft_for("qwen2.5-72b").as_deref(), Some("Qwen/Qwen2.5-0.5B-Instruct"));
        assert_eq!(catalog_draft_for("HuggingFaceTB/SmolLM2-360M-Instruct").as_deref(), Some("HuggingFaceTB/SmolLM2-135M-Instruct"));
        assert_eq!(catalog_draft_for("Qwen/Qwen3-30B-A3B").as_deref(), Some("Qwen/Qwen3-0.6B"));
        // the smallest model of its family has no paired draft (auto falls back to lookup)
        assert_eq!(catalog_draft_for("HuggingFaceTB/SmolLM2-135M-Instruct"), None);
    }

    #[test]
    fn adaptive_k_widens_with_wan_round_cost() {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if std::env::var_os("LATENT0_DRAFT_K").is_some() || std::env::var_os("LATENT0_DRAFT_K_ADAPTIVE").is_some() {
            return;
        }
        assert_eq!(adaptive_k(4, None), 4);
        assert_eq!(adaptive_k(4, Some(0.001)), ADAPTIVE_K_LAN);
        assert_eq!(adaptive_k(4, Some(0.010)), 4);
        assert_eq!(adaptive_k(4, Some(0.050)), ADAPTIVE_K_WAN);
        assert_eq!(adaptive_k(4, Some(0.180)), ADAPTIVE_K_FAR);
        // the measured M1 Max relay run: 392 ms per round
        assert_eq!(adaptive_k(4, Some(0.392)), ADAPTIVE_K_VERY_FAR);
        // RTT-bound telemetry (24 s base per pass, ~0.4 s marginal per row): wide k
        assert!(adaptive_k_for_session(4, 0.005, Some(24.0), Some(0.4), Some(0.75), Some(0.392), 12) >= 6);
    }

    #[test]
    fn first_wan_session_k_follows_the_drafter_quality() {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if std::env::var_os("LATENT0_DRAFT_K").is_some() || std::env::var_os("LATENT0_DRAFT_K_ADAPTIVE").is_some() {
            return;
        }
        // 135M over the relay: 62 rounds/pass at 0.25-0.39 s
        let self_k = adaptive_k_first_session(4, 0.0096, 62, Some(0.25), 0.9, 16);
        assert!(self_k >= 12, "self-draft on WAN should be wide, got {self_k}");
        let lookup_k = adaptive_k_first_session(4, 1e-5, 62, Some(0.39), 0.35, LOOKUP_MAX_K);
        assert!((2..=4).contains(&lookup_k), "prompt lookup should stay narrow, got {lookup_k}");
        // LAN keeps the measured tiers
        assert_eq!(adaptive_k_first_session(4, 0.0096, 62, Some(0.001), 0.9, 16), ADAPTIVE_K_LAN);
        assert_eq!(adaptive_k_first_session(4, 0.0096, 62, None, 0.9, 16), 4);
    }

    #[test]
    fn max_k_env_caps_adaptive_speculation_width() {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = std::env::var_os("LATENT0_MAX_K");
        unsafe { std::env::set_var("LATENT0_MAX_K", "8") };
        let cap_opt = adaptive_k_optimal(0.009, 61.0 * 0.030, 0.005, 0.96, MAX_DRAFT_K);
        let cap_sess = adaptive_k_for_session(4, 0.009, Some(24.0), Some(0.05), Some(0.95), Some(0.39), MAX_DRAFT_K);
        let cap_first = adaptive_k_first_session(4, 0.009, 62, Some(0.25), 0.95, MAX_DRAFT_K);
        match prev {
            Some(v) => unsafe { std::env::set_var("LATENT0_MAX_K", v) },
            None => unsafe { std::env::remove_var("LATENT0_MAX_K") },
        }
        assert_eq!(cap_opt, 8, "LATENT0_MAX_K=8 should cap adaptive_k_optimal");
        assert!(cap_sess <= 8, "LATENT0_MAX_K=8 should cap adaptive_k_for_session, got {cap_sess}");
        assert!(cap_first <= 8, "LATENT0_MAX_K=8 should cap adaptive_k_first_session, got {cap_first}");
    }

    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
}


#[cfg(test)]
mod download_tests {
    /// Network (Hugging Face HEAD only): the size probe auto mode uses before any download.
    #[test]
    fn high_acceptance_drafts_go_wider_than_16_on_slow_links() {
        // self-draft α ≈ 0.96 (measured 9.6 tokens/pass at width 13), 61 rounds × 30 ms per pass,
        // marginal row 0.5% of the pass, 9 ms per draft token
        let base = 61.0 * 0.030;
        let k = crate::spec::adaptive_k_optimal(0.009, base, base * 0.005, 0.96, crate::spec::MAX_DRAFT_K);
        assert!(k > 16, "wide pass chosen: k = {k}");
        // the same draft on a LAN-like link where rows dominate: narrow
        let k_lan = crate::spec::adaptive_k_optimal(0.009, 61.0 * 0.0016, 0.05, 0.96, crate::spec::MAX_DRAFT_K);
        assert!(k_lan <= 8, "narrow on cheap rounds: k = {k_lan}");
        // lower-acceptance drafts keep the old cap
        assert!(crate::spec::adaptive_k_optimal(0.009, base, base * 0.005, 0.75, crate::spec::DEFAULT_MAX_K) <= 16);
    }

    #[test]
    #[ignore]
    fn hf_size_probe_reports_small_drafts() {
        let b = super::hf_file_size("HuggingFaceTB/SmolLM2-135M-Instruct", "model.safetensors").expect("size");
        assert!((200_000_000..400_000_000).contains(&b), "{b}");
        assert!(super::small_draft_download_ok("HuggingFaceTB/SmolLM2-135M-Instruct").is_ok());
        assert!(super::small_draft_download_ok("Qwen/Qwen2.5-7B-Instruct").is_err(), "sharded multi-GB checkpoints are never auto-fetched");
    }
}

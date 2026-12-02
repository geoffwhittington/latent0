//! Long-lived verified inference client (`latent0-ckks serve-client`).
//!
//! The API used to start one `latent0-ckks generate` process per request, so every request
//! re-read, re-hashed and re-assembled the signed model kernel (≈11 s for 135M) before the
//! first round. This process does that once and then serves many sessions:
//!
//! * The public model (tokenizer, embeddings, norms) and the verified kernel matrices stay
//!   in memory. The kernel is built from the coordinator's signed registry exactly as the
//!   per-process path builds it; workers never supply reference matrices.
//! * Every session still draws its own secret Freivalds vectors, never reused across
//!   sessions; one spare set is precomputed in the background.
//! * Every session is a normal verified secret-sharing session: fresh job id, exposure
//!   ledger admission, signed load receipts, per-round receipts, checkpoints, Freivalds
//!   on every outsourced linear map, worker replacement.
//!
//! Protocol on a Unix socket (owner-only, inside an owner-only directory): the caller writes
//! one JSON request line; the daemon answers with JSONL events `{"type":"token","text"}`,
//! then exactly one `{"type":"result","report":{...}}` or `{"type":"error","error"}`.
//! The daemon exits when its stdin closes, so it never outlives the service that owns it.

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::io::{BufRead, BufReader, Write};
#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

#[derive(Deserialize)]
pub struct ClientRequest {
    /// Optional model id for multi-model verifier servers (`serve-client --listen`).
    #[serde(default)]
    pub model: Option<String>,
    /// Optional shared bearer token (`LATENT0_VERIFIER_TOKEN`) authenticating callers of a
    /// standalone remote verifier (`serve-client --listen`).
    #[serde(default)]
    pub auth_token: Option<String>,
    pub prompt: String,
    pub max_new_tokens: usize,
    pub shares: usize,
    pub threshold: Option<usize>,
    pub worker_endpoints: Vec<String>,
    #[serde(default)]
    pub replacement_endpoints: Vec<String>,
    /// Optional coordinator relay tickets keyed by worker endpoint URL.
    #[serde(default)]
    pub relay_tickets: Option<std::collections::HashMap<String, String>>,
    /// Direct worker addresses keyed by relay session URL (see `ss::set_direct_endpoints`).
    #[serde(default)]
    pub direct_endpoints: Option<std::collections::HashMap<String, String>>,
    /// Stop at the model's end-of-turn / end-of-text token (default true).
    #[serde(default = "default_true")]
    pub stop_at_eos: bool,
    /// Prefix-cache scope (e.g. an account id): KV is reused only within one scope, so
    /// time-to-first-token cannot reveal another scope's prompts. None = no reuse.
    #[serde(default)]
    pub cache_scope: Option<String>,
    /// A public prompt prefix (the default system turn) whose KV may be shared by all scopes.
    #[serde(default)]
    pub public_prefix: Option<String>,
    /// The owner answers `{"type":"need_spare","slot":i}` events with
    /// `{"type":"spare","endpoint":"<url>=<key>"|null}` (S5: a replacement chosen at failure
    /// time). Off by default so an owner that does not know the event never receives it.
    #[serde(default)]
    pub spare_on_demand: bool,
    /// Pieces per party (layer ranges on different workers); `worker_endpoints` is then
    /// party-major, `shares × pieces` entries. Default 1 (each worker holds the whole model).
    #[serde(default = "one")]
    pub pieces: usize,
    /// Explicit contiguous layer ranges for the pieces (the scheduler's plan); default balanced.
    #[serde(default)]
    pub piece_plan: Option<Vec<(usize, usize)>>,
    /// Number of assigned workers that are cold for this model (will download shards on start).
    #[serde(default)]
    pub cold_workers: usize,
    /// Approximate total model shard size per party in bytes (for plain-language status updates).
    #[serde(default)]
    pub model_bytes: u64,
    /// MB slicing: cells per piece (`worker_endpoints` = shares × pieces × slices, party-major)
    #[serde(default = "one")]
    pub slices: usize,
    /// VLM: the image (PNG/JPEG bytes). Its vision tower runs here on the client; the prompt
    /// must contain the model's `<image>` placeholder block. Never serialised.
    #[serde(skip)]
    pub image: Option<Vec<u8>>,
    /// VLM over IPC/TCP (hosted API -> verifier): base64-encoded PNG/JPEG image bytes.
    #[serde(default)]
    pub image_b64: Option<String>,
    /// VLM over IPC/TCP: `(role, text)` messages formatted using this model's vision token layout.
    #[serde(default)]
    pub vlm_messages: Option<Vec<(String, String)>>,
    /// Structured output: a JSON Schema the generated text must conform to (constrained
    /// decoding on this client; see `constrain.rs`). The result is validated before release.
    #[serde(default)]
    pub json_schema: Option<serde_json::Value>,
    /// Skip speculative decoding for this request (`--draft off` on a hosted run; baselines).
    /// The output is identical either way; only the number of verification passes changes.
    #[serde(default)]
    pub no_draft: bool,
    /// Execution security tier: `"shamir"` (default, F_P Shamir + Freivalds), `"ring32"`
    /// (2-party additive Z_{2^32} + AVX2 + exact F_P Freivalds), or `"tee"` (1-RTT attested TEE).
    #[serde(default)]
    pub security_mode: Option<String>,
}

/// One client-side vision tower per VLM per process.
fn vision_for(public: &latent0::model::PublicModel) -> Result<Arc<latent0::vision::VisionEncoder>> {
    static VISION: std::sync::Mutex<Vec<(String, Arc<latent0::vision::VisionEncoder>)>> = std::sync::Mutex::new(Vec::new());
    let mut v = VISION.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, e)) = v.iter().find(|(m, _)| *m == public.model_id) {
        return Ok(e.clone());
    }
    let e = Arc::new(public.load_vision()?);
    v.push((public.model_id.clone(), e.clone()));
    Ok(e)
}

fn one() -> usize {
    1
}

type Kv = Vec<Vec<(Vec<f64>, Vec<f64>)>>;

/// Client-side prefix (KV) cache. The KV cache is the trusted client's own plaintext
/// attention state; reusing it changes nothing workers see except that they receive fewer
/// tokens. Bounded by `LATENT0_PREFIX_CACHE_MB` (default 256, 0 disables), LRU eviction.
struct PrefixEntry {
    scope: String,
    /// model digest | execution plan digest the KV was computed under
    kernel: String,
    tokens: Vec<u32>,
    kv: Arc<Kv>,
    /// Verified final hidden states (`[tokens.len()][d]`) for native MTP prefix anchoring.
    hidden: Arc<Vec<Vec<f64>>>,
    bytes: usize,
    used: u64,
    created: Instant,
    /// verified job whose receipts and checkpoints cover these positions
    source_job: String,
}

/// Where a session's reused prefix positions were verified.
pub struct PrefixHit {
    kv: Arc<Kv>,
    hidden: Arc<Vec<Vec<f64>>>,
    tokens: usize,
    source_job: String,
}

/// Plaintext KV is prompt-derived user data: bound its lifetime
/// (`LATENT0_PREFIX_CACHE_TTL_S`, default 900 s) as well as its size.
fn prefix_ttl() -> std::time::Duration {
    std::time::Duration::from_secs(std::env::var("LATENT0_PREFIX_CACHE_TTL_S").ok().and_then(|v| v.parse().ok()).unwrap_or(900))
}

static PREFIX_CACHE: std::sync::Mutex<(u64, Vec<PrefixEntry>)> = std::sync::Mutex::new((0, Vec::new()));
const PUBLIC_SCOPE: &str = "\u{0}public";

fn prefix_budget() -> usize {
    std::env::var("LATENT0_PREFIX_CACHE_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(256usize) << 20
}

fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Longest reusable prefix for `ids` in `scope` or the public scope, computed under the
/// same verified model and plan; leaves at least one token to run so the session still
/// produces logits.
fn prefix_lookup(scope: Option<&str>, kernel: &str, ids: &[u32]) -> Option<PrefixHit> {
    if prefix_budget() == 0 || ids.len() < 2 {
        return None;
    }
    let ttl = prefix_ttl();
    let mut cache = PREFIX_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    cache.1.retain(|e| e.created.elapsed() < ttl);
    cache.0 += 1;
    let tick = cache.0;
    let mut best: Option<(usize, usize)> = None;
    for (i, e) in cache.1.iter().enumerate() {
        if e.kernel != kernel || (e.scope != PUBLIC_SCOPE && Some(e.scope.as_str()) != scope) {
            continue;
        }
        let n = common_prefix(&e.tokens, ids).min(ids.len() - 1);
        if n > 0 && best.is_none_or(|(_, b)| n > b) {
            best = Some((i, n));
        }
    }
    let (i, n) = best?;
    cache.1[i].used = tick;
    Some(PrefixHit {
        kv: cache.1[i].kv.clone(),
        hidden: cache.1[i].hidden.clone(),
        tokens: n,
        source_job: cache.1[i].source_job.clone(),
    })
}

fn prefix_store(scope: &str, kernel: &str, source_job: &str, tokens: Vec<u32>, kv: Kv, hidden: Vec<Vec<f64>>) {
    let budget = prefix_budget();
    let kv_bytes: usize = kv.iter().flatten().map(|(k, v)| (k.len() + v.len()) * 8).sum();
    let h_bytes: usize = hidden.iter().map(|v| v.len() * 8).sum();
    let bytes = kv_bytes + h_bytes;
    if budget == 0 || bytes > budget || tokens.is_empty() {
        return;
    }
    let mut cache = PREFIX_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    cache.0 += 1;
    let tick = cache.0;
    // an entry that is a prefix of the new one (same scope) is superseded
    let ttl = prefix_ttl();
    cache.1.retain(|e| e.created.elapsed() < ttl);
    cache.1.retain(|e| !(e.scope == scope && e.kernel == kernel && e.tokens.len() <= tokens.len() && tokens.starts_with(&e.tokens)));
    if cache.1.iter().any(|e| e.scope == scope && e.kernel == kernel && e.tokens.starts_with(&tokens)) {
        return;
    }
    cache.1.push(PrefixEntry {
        scope: scope.to_owned(),
        kernel: kernel.to_owned(),
        tokens,
        kv: Arc::new(kv),
        hidden: Arc::new(hidden),
        bytes,
        used: tick,
        created: Instant::now(),
        source_job: source_job.to_owned(),
    });
    while cache.1.iter().map(|e| e.bytes).sum::<usize>() > budget {
        let oldest = cache.1.iter().enumerate().min_by_key(|(_, e)| e.used).map(|(i, _)| i).unwrap();
        cache.1.swap_remove(oldest);
    }
}

/// Plaintext draft per target model for speculative decoding (`--draft`, `LATENT0_DRAFT_MODEL`),
/// resolved once per target when the model is prepared (`None`: that target runs without).
/// Per target so a multi-model verifier (the API's `serve-client --listen`) drafts for each.
static DRAFTS: std::sync::Mutex<Vec<(String, Option<Arc<crate::spec::Draft>>)>> = std::sync::Mutex::new(Vec::new());

fn draft_for(model_id: &str) -> Option<Arc<crate::spec::Draft>> {
    DRAFTS.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(m, _)| m == model_id).and_then(|(_, d)| d.clone())
}

/// Plaintext attention projections per target model (see [`crate::full::LocalAttention`]):
/// this trusted client runs QKV / O itself and the workers only the MLP / experts, so an
/// unfused (MoE) kernel costs 2 rounds per layer instead of 4. `LATENT0_LOCAL_ATTENTION`:
/// unset/`auto` = from the cached checkpoint, else range-fetch just the attention tensors up to
/// `LATENT0_LOCAL_ATTENTION_FETCH_MB` (default 4096); `1` = fetch whatever the size; `0` = off.
/// Always RAM-checked. Never used with fused kernels (already 2 rounds per layer).
static LOCAL_ATTN: std::sync::Mutex<Vec<(String, Option<Arc<crate::full::LocalAttention>>)>> = std::sync::Mutex::new(Vec::new());

/// Whole layers on this trusted client per model (see [`crate::full::LocalLayers`]).
static LOCAL_LAYERS: std::sync::Mutex<Vec<(String, Option<Arc<crate::full::LocalLayers>>)>> = std::sync::Mutex::new(Vec::new());

fn local_layers_for(model_id: &str) -> Option<Arc<crate::full::LocalLayers>> {
    LOCAL_LAYERS.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(m, _)| m == model_id).and_then(|(_, a)| a.clone())
}

/// Hold the first K dense layers on this trusted client, K = what fits the memory budget
/// `LATENT0_LOCAL_LAYERS_MB` (default: a quarter of available RAM, at most 8 GiB). Whether
/// they run locally is decided per pass from measured costs (`full::Session::choose_local_k`).
/// Weights: the cached checkpoint, else range requests up to `LATENT0_LOCAL_LAYERS_FETCH_MB`
/// (default 4096). Opt-in: `LATENT0_LOCAL_LAYERS=auto` (or N). Dense, non-MLA models only.
fn prepare_local_layers(public: &latent0::model::PublicModel) -> Option<Arc<crate::full::LocalLayers>> {
    // opt-in (`LATENT0_LOCAL_LAYERS=auto` or a layer count): by default every layer runs on the
    // network, as the product does; local layers trade network use for device compute
    let mode = std::env::var("LATENT0_LOCAL_LAYERS").unwrap_or_default().trim().to_ascii_lowercase();
    let cfg = &public.transformer.cfg;
    let on = mode == "auto" || mode == "1" || mode.parse::<usize>().is_ok_and(|n| n > 0);
    if !on || cfg.moe.is_some() || cfg.mla.is_some() || cfg.vlm.is_some() {
        return None;
    }
    let avail = latent0_verify::meminfo("MemAvailable:");
    let default_mb = if avail == 0 { 2048 } else { (avail / 4 / 1_000_000).min(8192) };
    let budget = std::env::var("LATENT0_LOCAL_LAYERS_MB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(default_mb) * 1_000_000;
    let per_layer = latent0::model::layer_f32_bytes(cfg).max(1);
    let k = ((budget / per_layer) as usize).min(cfg.num_hidden_layers);
    if k == 0 {
        return None;
    }
    let t = Instant::now();
    let loaded = match latent0::model::cached_model_files(&public.model_id) {
        Some(files) => latent0::model::load_attention_projections_k(&files, cfg, k).and_then(|a| Ok((a, latent0::model::load_mlp_projections(&files, cfg, k)?))),
        None => {
            let mb = crate::attn_fetch::layer_fetch_bytes(cfg, k) / 1_000_000;
            let cap: u64 = std::env::var("LATENT0_LOCAL_LAYERS_FETCH_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(4096);
            if mb > cap {
                eprintln!("local layers: {k} layers need {mb} MB of downloads (> LATENT0_LOCAL_LAYERS_FETCH_MB={cap}); off");
                return None;
            }
            eprintln!("local layers: fetching {mb} MB ({k} layers) of {} by range requests", public.model_id);
            crate::attn_fetch::fetch_layer_projections(&public.model_id, cfg, k)
        }
    };
    match loaded.and_then(|(a, m)| crate::full::LocalLayers::new(public, a, m)) {
        Ok(ll) => {
            eprintln!(
                "local layers: {} of {} layers held on this client ({:.2} GB, loaded in {:.1}s); each runs here when cheaper than its worker rounds",
                ll.k,
                cfg.num_hidden_layers,
                (ll.k as u64 * per_layer) as f64 / 1e9,
                t.elapsed().as_secs_f64()
            );
            Some(Arc::new(ll))
        }
        Err(e) => {
            eprintln!("local layers unavailable ({e:#})");
            None
        }
    }
}

fn local_attention_for(model_id: &str) -> Option<Arc<crate::full::LocalAttention>> {
    LOCAL_ATTN.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(m, _)| m == model_id).and_then(|(_, a)| a.clone())
}

fn prepare_local_attention(public: &latent0::model::PublicModel, fused: bool) -> Option<Arc<crate::full::LocalAttention>> {
    // Opt-in (`LATENT0_LOCAL_ATTENTION=1|auto`): lightweight clients default to 100% remote
    // worker execution so they never range-fetch gigabytes of attention weights on startup.
    let mode = std::env::var("LATENT0_LOCAL_ATTENTION").unwrap_or_default().trim().to_ascii_lowercase();
    let on = matches!(mode.as_str(), "1" | "auto" | "true" | "on" | "yes");
    if fused || !on {
        return None;
    }
    let bytes = latent0::model::attention_projection_f32_bytes(&public.transformer.cfg);
    if !crate::spec::fits_in_ram(bytes) {
        eprintln!("local attention: {:.1} GB of projections do not fit in RAM; workers run attention", bytes as f64 / 1e9);
        return None;
    }
    let t = Instant::now();
    let cfg = &public.transformer.cfg;
    let projections = match latent0::model::cached_model_files(&public.model_id) {
        Some(files) => latent0::model::load_attention_projections(&files, cfg),
        None => {
            // not cached: range-fetch only the attention tensors (bf16/f16 checkpoints), up to
            // LATENT0_LOCAL_ATTENTION_FETCH_MB (default 4096) unless LATENT0_LOCAL_ATTENTION=1
            let fetch_mb = crate::attn_fetch::attention_fetch_bytes(cfg) / 1_000_000;
            let cap: u64 = std::env::var("LATENT0_LOCAL_ATTENTION_FETCH_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(4096);
            if cfg.mla.is_some() {
                if mode != "1" {
                    return None;
                }
                latent0::model::fetch_model_files(&public.model_id).and_then(|f| latent0::model::load_attention_projections(&f, cfg))
            } else if mode == "1" || fetch_mb <= cap {
                eprintln!("local attention: fetching {fetch_mb} MB of attention tensors for {} (range requests)", public.model_id);
                crate::attn_fetch::fetch_attention_projections(&public.model_id, cfg)
            } else {
                eprintln!("local attention: {fetch_mb} MB of attention tensors exceed LATENT0_LOCAL_ATTENTION_FETCH_MB={cap}; workers run attention (set LATENT0_LOCAL_ATTENTION=1 to fetch)");
                return None;
            }
        }
    };
    match projections.and_then(|p| crate::full::LocalAttention::new(public, p)) {
        Ok(la) => {
            eprintln!("local attention: QKV/O run on this client ({:.2} GB, loaded in {:.1}s); workers compute the MLP only (2 rounds/layer)", bytes as f64 / 1e9, t.elapsed().as_secs_f64());
            Some(Arc::new(la))
        }
        Err(e) => {
            eprintln!("local attention unavailable ({e:#}); workers run attention");
            None
        }
    }
}

fn forget_draft(model_id: &str) {
    DRAFTS.lock().unwrap_or_else(|e| e.into_inner()).retain(|(m, _)| m != model_id);
}

/// Draft options of a verifier service (`serve-client`): `auto` unless `LATENT0_DRAFT_MODEL` /
/// `LATENT0_DRAFT_K` say otherwise. The service holds the plaintext anyway, so drafting there
/// costs end users nothing (no download, no client CPU).
pub fn service_draft_options() -> crate::spec::DraftOptions {
    crate::spec::DraftOptions::from_env_or(crate::spec::DraftMode::Auto)
}

/// Client seconds per row for the local LM head, keyed by model id (measured at startup; None = not possible).
static LOCAL_HEAD_ROW_S: std::sync::Mutex<Vec<(String, Option<f64>)>> = std::sync::Mutex::new(Vec::new());

fn set_local_head(model_id: &str, row_s: Option<f64>) {
    let mut g = LOCAL_HEAD_ROW_S.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, v)) = g.iter_mut().find(|(m, _)| m == model_id) {
        *v = row_s;
    } else {
        g.push((model_id.to_owned(), row_s));
    }
}

fn measure_local_head(public: &latent0::model::PublicModel) -> Option<f64> {
    if !crate::full::local_lm_head_possible(public) {
        return None;
    }
    let row = vec![vec![0.01f64; public.transformer.cfg.hidden_size]; 2];
    let _ = crate::full::local_logits(public, &row).ok()?;
    let t = Instant::now();
    for _ in 0..3 {
        let _ = crate::full::local_logits(public, &row).ok()?;
    }
    Some(t.elapsed().as_secs_f64() / 6.0)
}

/// Run the LM head remotely by default (`false`). Local execution is an explicit opt-in
/// (`LATENT0_CLIENT_LM_HEAD=1` or `--local-lm-head`; `"auto"` restores cost-based switching).
fn use_local_head(public: &latent0::model::PublicModel, width: usize, round_cost: Option<f64>) -> bool {
    if !crate::full::local_lm_head_possible(public) {
        return false;
    }
    match std::env::var("LATENT0_CLIENT_LM_HEAD").ok().as_deref() {
        Some("1" | "true" | "on" | "yes") => true,
        Some("auto") => {
            let row_s = {
                let g = LOCAL_HEAD_ROW_S.lock().unwrap_or_else(|e| e.into_inner());
                g.iter().find(|(m, _)| m == &public.model_id).and_then(|(_, v)| *v)
            };
            let Some(row_s) = row_s else { return false };
            match round_cost {
                Some(rc) => rc > row_s * width as f64,
                None => crate::full::get_verified_q4_lm_head(&public.model_id).is_some() && row_s < 0.10,
            }
        }
        _ => false,
    }
}

/// Measured cost of one extra protocol round (network RTT + per-round fixed work), per
/// worker set, as an EWMA over finished sessions. Used to pick the prefill protocol.
static ROUND_COST: std::sync::Mutex<Vec<(String, f64)>> = std::sync::Mutex::new(Vec::new());

/// Prior-session hardware/network speculative decoding telemetry per `(worker_set, model, draft)`.
/// Strictly updated only from completed prior sessions — never from the current private prompt or
/// per-token acceptance — so `session_k` stays fixed across the whole session (zero side-channel).
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
struct SpecTelemetry {
    verify_base_s: f64,
    verify_per_tok_s: f64,
    prior_alpha: f64,
    samples: usize,
}

static SPEC_TELEMETRY: std::sync::Mutex<Vec<(String, SpecTelemetry)>> = std::sync::Mutex::new(Vec::new());

/// Extract a stable network-origin key from a `cost_key` or `spec_key` prefix so telemetry
/// from one network (e.g. `direct:...` or `ws://127.0.0.1:...`) never contaminates another
/// (e.g. `relay:wss://coord.latent0.com`). Legacy keys without a scheme return `""`.
fn network_origin_of(key: &str) -> String {
    let prefix = key.split('|').next().unwrap_or(key);
    let (mode, rest) = if let Some(r) = prefix.strip_prefix("direct:") {
        ("direct:", r)
    } else if let Some(r) = prefix.strip_prefix("relay:") {
        ("relay:", r)
    } else {
        ("", prefix)
    };
    let mut origins: Vec<&str> = rest
        .split(',')
        .filter_map(|ep| {
            let (scheme, after) = ep.split_once("://")?;
            let host = after.split('/').next().unwrap_or_default();
            if host.is_empty() { None } else { Some(&ep[..scheme.len() + 3 + host.len()]) }
        })
        .collect();
    origins.sort_unstable();
    origins.dedup();
    format!("{mode}{}", origins.join(","))
}

fn spec_telemetry(key: &str) -> Option<SpecTelemetry> {
    let m = SPEC_TELEMETRY.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, v)) = m.iter().find(|(k, _)| k == key) {
        return Some(*v);
    }
    // a new quorum for the same model and draft on the SAME network origin (grants pick workers
    // per request): never reuse loopback/direct telemetry for a WAN relay or vice versa
    let suffix = key.split_once('|').map(|(_, rest)| format!("|{rest}"))?;
    let origin = network_origin_of(key);
    m.iter()
        .rev()
        .find(|(k, _)| k.ends_with(&suffix) && network_origin_of(k) == origin)
        .map(|(_, v)| *v)
}

/// Product clients (`latent0 run`/`chat`, the desktop app) keep the measured round cost and
/// speculation telemetry across processes in this file, so the next run already chooses the
/// right prefill protocol and draft width. Timing and acceptance averages only (no prompt
/// text or tokens), on the user's own machine. `LATENT0_CLIENT_TELEMETRY=0` disables it.
static PERSIST_PATH: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// Round cost assumed by product clients before anything was measured (used only to pick the
/// prefill protocol): the public network runs through relays, so plan for WAN, not loopback.
static UNMEASURED_ROUND_S: std::sync::OnceLock<f64> = std::sync::OnceLock::new();

#[derive(serde::Serialize, serde::Deserialize, Default)]
struct PersistedNet {
    round_cost: Vec<(String, f64)>,
    spec: Vec<(String, SpecTelemetry)>,
}

fn client_persist_path() -> Option<PathBuf> {
    if matches!(std::env::var("LATENT0_CLIENT_TELEMETRY").ok().as_deref(), Some("0" | "false" | "no")) {
        return None;
    }
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))?;
    Some(base.join("latent0").join("client-net.json"))
}

fn load_persisted_net(path: &Path) {
    let Ok(bytes) = std::fs::read(path) else { return };
    let Ok(p) = serde_json::from_slice::<PersistedNet>(&bytes) else {
        eprintln!("note: ignoring unreadable client network cache {}", path.display());
        return;
    };
    {
        let mut m = ROUND_COST.lock().unwrap_or_else(|e| e.into_inner());
        if m.is_empty() {
            let mut v: Vec<(String, f64)> = p.round_cost.into_iter().filter(|(_, v)| v.is_finite() && *v > 0.0).collect();
            v.drain(..v.len().saturating_sub(64));
            *m = v;
        }
    }
    let mut m = SPEC_TELEMETRY.lock().unwrap_or_else(|e| e.into_inner());
    if m.is_empty() {
        let mut v = p.spec;
        v.drain(..v.len().saturating_sub(64));
        *m = v;
    }
}

fn save_persisted_net() {
    let Some(path) = PERSIST_PATH.get() else { return };
    let p = PersistedNet {
        round_cost: ROUND_COST.lock().unwrap_or_else(|e| e.into_inner()).clone(),
        spec: SPEC_TELEMETRY.lock().unwrap_or_else(|e| e.into_inner()).clone(),
    };
    let write = || -> Result<()> {
        let dir = path.parent().context("cache path has no parent")?;
        std::fs::create_dir_all(dir)?;
        let tmp = path.with_extension(format!("json.{}.tmp", std::process::id()));
        std::fs::write(&tmp, serde_json::to_vec(&p)?)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    };
    if let Err(e) = write() {
        eprintln!("note: could not save the client network cache {} ({e:#})", path.display());
    }
}

#[cfg(test)]
fn record_spec_telemetry(key: &str, base_s: f64, per_tok_s: f64, alpha_sample: Option<f64>) {
    record_spec_telemetry_seeded(key, base_s, per_tok_s, alpha_sample, 0.78)
}

/// As [`record_spec_telemetry`]; `seed_alpha` (the drafter kind's prior) starts a new entry
/// Decompose a finished decode pass into fixed per-pass cost (`base_s`, mostly RTT + fixed
/// dispatch/receipt overhead) and marginal per-token cost (`per_tok_s`, compute + wire-bandwidth
/// transfer time that scales linearly with batch `width`).
///
/// Uses per-operation telemetry (`db.by_op`) to separate fixed RTT from bytes-proportional
/// transfer time: small-payload rounds (e.g. `o+down`) vs large-payload rounds (`qkv+gu`,
/// `lm_head`) satisfy `t_round ≈ rtt + bytes / bandwidth`. This prevents bandwidth-saturated
/// uplinks from being misclassified as fixed RTT (which previously caused a runaway wide-`k`
/// feedback loop on residential connections).
fn decompose_pass_fixed_and_marginal(
    db: &crate::ss::CriticalPathBreakdown,
    pass_verify_s: f64,
    passes: f64,
    width: usize,
) -> (f64, f64) {
    let total_net_s = db.net_rtt_transfer_s;
    let fixed_rtt_s = if width > 1 && db.rounds > 0 && total_net_s > 0.0 {
        let mut pts: Vec<(f64, f64)> = db
            .by_op
            .values()
            .filter(|op| op.rounds >= 4 && (op.bytes_up + op.bytes_down) > 0)
            .map(|op| {
                let r = op.rounds as f64;
                (((op.bytes_up + op.bytes_down) as f64) / r, op.net_rtt_transfer_s / r)
            })
            .collect();
        if pts.len() < 2 {
            pts = db
                .by_op
                .values()
                .filter(|op| op.rounds > 0 && (op.bytes_up + op.bytes_down) > 0)
                .map(|op| {
                    let r = op.rounds as f64;
                    (((op.bytes_up + op.bytes_down) as f64) / r, op.net_rtt_transfer_s / r)
                })
                .collect();
        }
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        if pts.len() >= 2 {
            let (b_lo, t_lo) = pts[0];
            let (b_hi, t_hi) = pts[pts.len() - 1];
            if b_hi > b_lo * 1.5 && t_hi > t_lo {
                let sec_per_byte = ((t_hi - t_lo) / (b_hi - b_lo)).max(0.0);
                let rtt_per_round = (t_lo - sec_per_byte * b_lo).max(0.0);
                (rtt_per_round * (db.rounds as f64)).min(total_net_s)
            } else {
                total_net_s
            }
        } else {
            total_net_s
        }
    } else {
        total_net_s
    };

    let fixed_s = (fixed_rtt_s
        + db.sched_straggler_sync_s
        + db.sched_dispatch_s
        + db.verify_receipt_s
        + db.worker_sign_critical_s)
        / passes;
    let base = fixed_s.min(pass_verify_s * 0.96).max(pass_verify_s * 0.25);
    let marginal = ((pass_verify_s - base) / (width.max(1) as f64)).max(0.0);
    (base, marginal)
}

/// Record measured speculation telemetry for a finished session.
/// `seed_alpha` is used only when this is the first sample for `key` and `alpha_sample` is None
/// (e.g. a 1-token reply); it prevents a short first reply from pinning a poor acceptance prior
/// that has no acceptance sample yet.
fn record_spec_telemetry_seeded(key: &str, base_s: f64, per_tok_s: f64, alpha_sample: Option<f64>, seed_alpha: f64) {
    if !base_s.is_finite() || !per_tok_s.is_finite() || base_s <= 0.0 || per_tok_s < 0.0 {
        return;
    }
    let mut m = SPEC_TELEMETRY.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = m.iter().position(|(k, _)| k == key) {
        let (_, mut old) = m.remove(i);
        // Regime shift (>3x change in pass latency): snap immediately instead of dragging stale EWMA
        let shifted = base_s > old.verify_base_s * 3.0 || base_s * 3.0 < old.verify_base_s;
        if shifted {
            old.verify_base_s = base_s;
            old.verify_per_tok_s = per_tok_s;
        } else {
            old.verify_base_s = 0.7 * old.verify_base_s + 0.3 * base_s;
            old.verify_per_tok_s = 0.7 * old.verify_per_tok_s + 0.3 * per_tok_s;
        }
        if let Some(a) = alpha_sample.filter(|a| a.is_finite()) {
            old.prior_alpha = 0.7 * old.prior_alpha + 0.3 * a.clamp(0.05, 0.98);
        }
        old.samples += 1;
        m.push((key.to_owned(), old));
    } else {
        let st = SpecTelemetry {
            verify_base_s: base_s,
            verify_per_tok_s: per_tok_s,
            prior_alpha: alpha_sample
                .filter(|a| a.is_finite())
                .map_or(seed_alpha.clamp(0.05, 0.98), |a| a.clamp(0.05, 0.98)),
            samples: 1,
        };
        m.push((key.to_owned(), st));
        if m.len() > 64 {
            m.remove(0);
        }
    }
}

fn round_cost(key: &str) -> Option<f64> {
    let m = ROUND_COST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, v)) = m.iter().find(|(k, _)| k == key) {
        return Some(*v);
    }
    let origin = network_origin_of(key);
    m.iter()
        .rev()
        .find(|(k, _)| network_origin_of(k) == origin)
        .map(|(_, v)| *v)
}

fn record_round_cost(key: &str, sample: f64) {
    if !sample.is_finite() || sample <= 0.0 {
        return;
    }
    let mut m = ROUND_COST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = m.iter().position(|(k, _)| k == key) {
        let (_, old) = m.remove(i);
        let next = if sample > old * 3.0 || sample * 3.0 < old { sample } else { 0.7 * old + 0.3 * sample };
        m.push((key.to_owned(), next));
    } else {
        m.push((key.to_owned(), sample));
        if m.len() > 64 {
            m.remove(0);
        }
    }
}

/// Plain-op prefill does ≈45% less worker arithmetic per prompt token but needs 2·layers
/// more sequential rounds than the fused protocol. Choose it only when the saved compute
/// exceeds the cost of those rounds at the measured round cost:
///   plain  ⇔  tokens × saving_per_token > 2·layers × round_cost.
/// `LATENT0_PREFILL_PLAIN_MIN=n` forces the old fixed threshold (0 = never plain).
/// `LATENT0_PREFILL_SAVING_S` = worker seconds saved per prompt token (default 0.03 s,
/// measured on the real stack with one-thread workers: 172-token prompt, 148 new tokens,
/// fused 15.4 s vs plain 10.7 s; see results/distributed-performance-optimization.md).
fn choose_plain_prefill(tokens: usize, layers: usize, round_cost: Option<f64>) -> bool {
    if std::env::var_os("LATENT0_PREFILL_PLAIN_MIN").is_some() {
        return tokens >= prefill_plain_min();
    }
    let saving: f64 = std::env::var("LATENT0_PREFILL_SAVING_S").ok().and_then(|v| v.parse().ok()).unwrap_or(0.03);
    match round_cost {
        Some(rc) => tokens as f64 * saving > (2 * layers) as f64 * rc,
        None => tokens >= prefill_plain_min(),
    }
}

fn default_true() -> bool {
    true
}

/// Prepare an in-process verified client for `model`: client-only model load (embeddings,
/// norms, tokenizer; layer matrices stay with workers), the signed kernel verified once from
/// the registry (`LATENT0_REGISTRY_DIR`, `LATENT0_CDN_DIR`), the local LM-head cost, and the
/// optional local draft model (`LATENT0_DRAFT_MODEL`). Process-wide client settings
/// (`LATENT0_VERIFIED`, kernel cache) are set here, before sessions start.
pub fn prepare_client(model: &str) -> Result<latent0::model::PublicModel> {
    prepare_client_with(model, None)
}

/// As [`prepare_client`] with explicit speculative-decoding options (`latent0 run --draft`).
/// `None` keeps the environment-driven behaviour of services (`LATENT0_DRAFT_MODEL`).
/// Whole-model INT8 engines for local-first inference, per model.
static LOCAL_ENGINES: std::sync::Mutex<Vec<(String, Arc<crate::q8_draft::Q8Draft>)>> = std::sync::Mutex::new(Vec::new());
/// Models whose network client (registry, verified kernel, draft) is prepared.
static NETWORK_READY: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

fn local_engine_for(model_id: &str) -> Option<Arc<crate::q8_draft::Q8Draft>> {
    LOCAL_ENGINES.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(m, _)| m == model_id).map(|(_, e)| e.clone())
}

/// Local-first is opt-in (`LATENT0_LOCAL_FIRST=1`): the product runs inference on the network.
fn local_first_off() -> bool {
    !matches!(std::env::var("LATENT0_LOCAL_FIRST").ok().as_deref(), Some("1" | "true" | "yes" | "on"))
        || matches!(std::env::var("LATENT0_LOCAL_LAYERS").ok().as_deref(), Some("0" | "off" | "false" | "no"))
}

/// Build a whole-model INT8 engine on this device when the model fits: INT8 weights within
/// `LATENT0_LOCAL_FIRST_MB` (default half the available RAM), the f32 load transient within RAM,
/// and the checkpoint cached or a download of at most `LATENT0_LOCAL_FIRST_DOWNLOAD_MB` (4096).
/// Returns the public model (tokenizer etc.) when the engine is ready.
fn try_local_engine(model: &str) -> Option<latent0::model::PublicModel> {
    if local_first_off() {
        return None;
    }
    let avail = latent0_verify::meminfo("MemAvailable:");
    let budget = std::env::var("LATENT0_LOCAL_FIRST_MB").ok().and_then(|v| v.parse::<u64>().ok()).map(|mb| mb * 1_000_000).unwrap_or(if avail == 0 { 2_000_000_000 } else { avail / 2 });
    let files = match latent0::model::cached_model_files(model) {
        Some(f) => f,
        None => {
            let cap = std::env::var("LATENT0_LOCAL_FIRST_DOWNLOAD_MB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(4096);
            // the checkpoint size is unknown before fetching its index: rely on the INT8 size check below
            if cap == 0 {
                return None;
            }
            match latent0::model::fetch_model_files(model) {
                Ok(f) => {
                    let bytes: u64 = f.weight_files.iter().map(|p| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0)).sum();
                    if bytes / 1_000_000 > cap {
                        return None;
                    }
                    f
                }
                Err(_) => return None,
            }
        }
    };
    let stored: u64 = files.weight_files.iter().map(|p| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0)).sum();
    // bf16 checkpoint: INT8 ≈ stored / 2 (quantized matrix by matrix: no f32 model in RAM)
    if stored / 2 > budget {
        return None;
    }
    let t = Instant::now();
    // client-only load + per-matrix quantization from the mmapped checkpoint (no f32 model);
    // the INT8 engine is cached on disk keyed by the checkpoint files (public weights only)
    let public = latent0::model::load_client_model_from_files(model, files.clone()).ok()?;
    let key: String = {
        use sha2::Digest;
        let mut h = sha2::Sha256::new();
        h.update(model.as_bytes());
        for f in &files.weight_files {
            let m = std::fs::metadata(f).ok();
            h.update(f.to_string_lossy().as_bytes());
            h.update(m.as_ref().map_or(0, |m| m.len()).to_le_bytes());
            h.update(m.and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs()).to_le_bytes());
        }
        h.finalize().iter().take(12).map(|b| format!("{b:02x}")).collect()
    };
    let cache_path = client_persist_path().and_then(|p| p.parent().map(|d| d.join("local-int8").join(format!("{key}.bin"))));
    let cached = cache_path.as_ref().and_then(|p| crate::q8_draft::Q8Draft::load(p).ok());
    let engine = match cached {
        Some(e) => e,
        None => match crate::q8_draft::Q8Draft::from_files(&files, &public) {
            Ok(Some(e)) => {
                if let Some(p) = &cache_path {
                    if std::fs::create_dir_all(p.parent().unwrap()).is_ok() {
                        if let Err(err) = e.save(p) {
                            eprintln!("note: local engine cache not written ({err:#})");
                        }
                    }
                }
                e
            }
            Ok(None) => return None,
            Err(e) => {
                eprintln!("local-first unavailable ({e:#})");
                return None;
            }
        },
    };
    eprintln!("local-first: {model} runs entirely on this device (INT8, {:.2} GB, ready in {:.1}s); nothing is sent", stored as f64 / 2e9, t.elapsed().as_secs_f64());
    LOCAL_ENGINES.lock().unwrap_or_else(|e| e.into_inner()).push((model.to_owned(), Arc::new(engine)));
    Some(public)
}

/// Prepare the network client for `model` if a local-first prepare skipped it (an image or a
/// schema request, or `LATENT0_LOCAL_FIRST=0` later).
pub fn ensure_network_ready(model: &str, draft: Option<&crate::spec::DraftOptions>) -> Result<Option<latent0::model::PublicModel>> {
    if NETWORK_READY.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|m| m == model) {
        return Ok(None);
    }
    prepare_network_client(model, draft).map(Some)
}

/// Hydrate `public.embed` from an already-loaded self-draft (`DraftKind::SelfDraft`) when the
/// client started from a lightweight DPF-PIR bundle (`0 B embed_tokens`). Eliminates remote
/// DPF-PIR `embed` and remote 49k-vocab `lm_head` round-trips with zero extra downloads.
fn hydrate_public_embed_from_self_draft(
    public: &mut latent0::model::PublicModel,
    draft: Option<&crate::spec::Draft>,
) {
    if public.has_local_embeddings() {
        return;
    }
    let Some(d) = draft else { return };
    if !matches!(d.kind, crate::spec::DraftKind::SelfDraft) {
        return;
    }
    let Some(q8) = d.q8.as_ref() else { return };
    let (vocab, hidden) = q8.vocab_hidden();
    if vocab == public.transformer.cfg.vocab_size && hidden == public.transformer.cfg.hidden_size {
        if let Ok(t) = candle_core::Tensor::from_slice(
            q8.embed_slice(),
            (vocab, hidden),
            &candle_core::Device::Cpu,
        ) {
            public.embed = t;
            if public.transformer.cfg.tie_word_embeddings && public.lm_head.is_none() {
                public.lm_head_is_embed = true;
            }
            eprintln!(
                "local embeddings & LM head: hydrated {vocab}x{hidden} from loaded self-draft (tied={}, 0 extra download)",
                public.lm_head_is_embed
            );
        }
    }
}

pub fn prepare_client_with(model: &str, draft: Option<&crate::spec::DraftOptions>) -> Result<latent0::model::PublicModel> {
    // local-first: a model that fits runs on this device; no registry, kernel or workers needed
    if let Some(public) = try_local_engine(model) {
        return Ok(public);
    }
    prepare_network_client(model, draft)
}

fn prepare_network_client(model: &str, draft: Option<&crate::spec::DraftOptions>) -> Result<latent0::model::PublicModel> {
    // SAFETY: called before session threads of this client start.
    unsafe {
        std::env::set_var("LATENT0_CLIENT_KERNEL_CACHE", "1");
        std::env::set_var("LATENT0_VERIFIED", "1");
    }
    let registry_dir = std::env::var_os("LATENT0_REGISTRY_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(latent0_registry::default_dir);
    let cdn_dir = std::env::var_os("LATENT0_CDN_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| registry_dir.join("cdn"));
    crate::registry::sync_registry_index(&registry_dir, model)?;
    let i32_weights = std::env::var_os("LATENT0_SS_I32").is_some();
    let fused = crate::ss::fused_for_model(model, i32_weights, &registry_dir);
    let store = crate::registry::Store::open_with_cdn(registry_dir.clone(), cdn_dir.clone())?;
    let digest = store.resolve(&crate::registry::alias(model, fused, i32_weights))?;
    crate::registry::ensure_manifest_cached(&store, &digest)?;
    let mut public = crate::registry::load_or_fetch_client_model(model, &store, &digest)?;
    crate::ss::warm_client_kernel(model, fused, i32_weights, &registry_dir, &cdn_dir, public.transformer.cfg.moe)?;
    if draft.is_some() && PERSIST_PATH.get().is_none() {
        if let Some(p) = client_persist_path() {
            load_persisted_net(&p);
            let _ = PERSIST_PATH.set(p);
        }
        let assumed = std::env::var("LATENT0_ASSUMED_ROUND_S").ok().and_then(|v| v.trim().parse::<f64>().ok()).filter(|v| v.is_finite() && *v >= 0.0).unwrap_or(0.1);
        let _ = UNMEASURED_ROUND_S.set(assumed);
    }
    let known = DRAFTS.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|(m, _)| *m == public.model_id);
    if !known {
        let resolved = match draft {
            Some(opts) => crate::spec::resolve_draft(&public, Some(&digest), opts)?,
            None => crate::spec::draft_from_env_for_digest(&public, Some(&digest))?,
        };
        let is_prompt_lookup = resolved
            .as_ref()
            .is_some_and(|d| matches!(d.kind, crate::spec::DraftKind::Lookup));
        if let Some(d) = &resolved {
            eprintln!(
                "speculative decoding: {} draft {} ({}, measured step = {:.2} ms/tok)",
                serde_json::to_value(d.kind).ok().and_then(|v| v.as_str().map(str::to_owned)).unwrap_or_default(),
                d.model_id(),
                if d.fixed_k { format!("k = {}", d.k) } else { "k adapts to the measured round cost".to_owned() },
                d.step_s * 1e3
            );
        }
        hydrate_public_embed_from_self_draft(&mut public, resolved.as_ref());
        {
            let mut g = DRAFTS.lock().unwrap_or_else(|e| e.into_inner());
            if !g.iter().any(|(m, _)| *m == public.model_id) {
                g.push((public.model_id.clone(), resolved.map(Arc::new)));
            }
        }
        // Optional non-blocking background Q8 neural draft upgrade (`LATENT0_BG_DRAFT=1`):
        // never blocks cold startup (which starts immediately with prompt-lookup); once ready,
        // swaps the neural Q8 draft into `DRAFTS` for all subsequent sessions of this model.
        if is_prompt_lookup
            && matches!(
                std::env::var("LATENT0_BG_DRAFT").ok().as_deref(),
                Some("1" | "true" | "yes" | "on")
            )
        {
            let bg_opts = draft.cloned().unwrap_or_else(service_draft_options);
            let bg_mid = public.model_id.clone();
            let bg_vocab = public.transformer.cfg.vocab_size;
            let bg_probes = [
                "<|im_start|>user\nThe capital of Finland is<|im_end|>\n",
                "naïve café 東京 1234 ```fn main() {}```",
            ]
            .iter()
            .filter_map(|p| public.tokenize(p).ok())
            .collect::<Vec<_>>();
            let slot = Arc::new(std::sync::RwLock::new(None));
            crate::spec::spawn_background_draft_upgrade_meta(
                bg_mid.clone(),
                bg_vocab,
                bg_probes,
                bg_opts,
                Arc::clone(&slot),
            );
            std::thread::spawn(move || {
                // Poll quietly for up to 10 minutes until the background download/quantize completes.
                for _ in 0..600 {
                    std::thread::sleep(std::time::Duration::from_secs(1));
                    let ready = slot.write().ok().and_then(|mut s| s.take());
                    if let Some(d) = ready {
                        let mut g = DRAFTS.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some((_, entry)) = g.iter_mut().find(|(m, _)| *m == bg_mid) {
                            *entry = Some(Arc::new(d));
                        } else {
                            g.push((bg_mid, Some(Arc::new(d))));
                        }
                        break;
                    }
                }
            });
        }
    } else {
        let existing_draft = DRAFTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|(m, _)| *m == public.model_id)
            .and_then(|(_, d)| d.clone());
        hydrate_public_embed_from_self_draft(&mut public, existing_draft.as_deref());
    }
    let head = measure_local_head(&public);
    eprintln!("local LM head: {}", head.map_or("not possible (untied or bf16 table)".into(), |s| format!("{:.2} ms/row", s * 1e3)));
    set_local_head(&public.model_id, head);
    let known_la = LOCAL_ATTN.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|(m, _)| *m == public.model_id);
    if !known_la {
        let la = prepare_local_attention(&public, fused);
        LOCAL_ATTN.lock().unwrap_or_else(|e| e.into_inner()).push((public.model_id.clone(), la));
    }
    let known_ll = LOCAL_LAYERS.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|(m, _)| *m == public.model_id);
    if !known_ll {
        let ll = prepare_local_layers(&public);
        LOCAL_LAYERS.lock().unwrap_or_else(|e| e.into_inner()).push((public.model_id.clone(), ll));
    }
    NETWORK_READY.lock().unwrap_or_else(|e| e.into_inner()).push(model.to_owned());
    Ok(public)
}

#[cfg(unix)]
pub fn serve(socket: &Path) -> Result<()> {
    // SAFETY: set before any session thread starts.
    unsafe {
        std::env::set_var("LATENT0_CLIENT_KERNEL_CACHE", "1");
        std::env::set_var("LATENT0_VERIFIED", "1");
    }
    let t = Instant::now();
    // exit when the owning service goes away, including during the (minutes-long, kernel-sized)
    // warm-up below: a killed API must not leave an orphan holding the verified kernel in RAM
    std::thread::spawn(|| {
        let mut sink = Vec::new();
        let _ = std::io::Read::read_to_end(&mut std::io::stdin(), &mut sink);
        std::process::exit(0);
    });
    let model = crate::model_id();
    let public = Arc::new(prepare_client_with(&model, Some(&service_draft_options()))?);
    let _ = std::fs::remove_file(socket);
    let listener = UnixListener::bind(socket).with_context(|| format!("bind {}", socket.display()))?;
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(socket, std::fs::Permissions::from_mode(0o600))?;
    }
    eprintln!(
        "latent0 verified client ready for {model} in {:.1}s on {}",
        t.elapsed().as_secs_f64(),
        socket.display()
    );
    // readiness line for the owner, then exit with it
    println!("READY");
    std::io::stdout().flush()?;
    for connection in listener.incoming() {
        let connection = match connection {
            Ok(c) => c,
            Err(e) => {
                eprintln!("verified client accept failed: {e}");
                continue;
            }
        };
        let public = public.clone();
        std::thread::spawn(move || {
            if let Err(e) = handle_unix(connection, &public) {
                eprintln!("verified client session failed: {e:#}");
            }
        });
    }
    Ok(())
}

/// Constant-time string comparison for bearer-token authentication on remote verifiers.
fn ct_eq_str(a: &str, b: &str) -> bool {
    let (ab, bb) = (a.as_bytes(), b.as_bytes());
    let mut diff = ab.len() ^ bb.len();
    for (&x, &y) in ab.iter().zip(bb.iter()) {
        diff |= usize::from(x ^ y);
    }
    diff == 0
}

fn validate_verifier_bind(addr: std::net::SocketAddr, token: Option<&str>) -> Result<()> {
    if !addr.ip().is_loopback() && token.is_none_or(str::is_empty) {
        anyhow::bail!(
            "refusing to bind standalone verifier on non-loopback address {addr} without LATENT0_VERIFIER_TOKEN"
        );
    }
    Ok(())
}

/// Multi-model standalone verifier server (`latent0 engine serve-client --listen HOST:PORT`).
/// Decouples the public HTTP API gateway from verifier compute/memory: models are prepared
/// lazily on first request using signed thin client bundles + zero-disk HTTP shard streaming
/// and evicted LRU (`LATENT0_VERIFIER_MAX_MODELS`, default 2).
///
/// Security: binds loopback by default; binding any non-loopback address requires
/// `LATENT0_VERIFIER_TOKEN` to authenticate incoming requests in constant time.
pub fn serve_tcp(bind: &str) -> Result<()> {
    // SAFETY: set before any session thread starts.
    unsafe {
        std::env::set_var("LATENT0_CLIENT_KERNEL_CACHE", "1");
        std::env::set_var("LATENT0_VERIFIED", "1");
    }
    let required_token: Option<Arc<str>> = std::env::var("LATENT0_VERIFIER_TOKEN")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .map(Arc::from);
    let listener = std::net::TcpListener::bind(bind).with_context(|| format!("bind verifier TCP {bind}"))?;
    let local_addr = listener.local_addr()?;
    validate_verifier_bind(local_addr, required_token.as_deref())?;
    let max_models: usize = std::env::var("LATENT0_VERIFIER_MAX_MODELS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2)
        .max(1);
    let cache: Arc<std::sync::Mutex<(u64, Vec<(String, Arc<latent0::model::PublicModel>, u64)>)>> =
        Arc::new(std::sync::Mutex::new((0, Vec::new())));
    eprintln!(
        "latent0 standalone verifier listening on {} (LRU capacity {} model(s), auth={})",
        local_addr,
        max_models,
        if required_token.is_some() { "token" } else { "loopback-only" }
    );
    println!("READY");
    std::io::stdout().flush()?;
    for conn in listener.incoming() {
        let Ok(stream) = conn else { continue };
        let _ = stream.set_nodelay(true);
        let cache = cache.clone();
        let tok = required_token.clone();
        std::thread::spawn(move || {
            if let Err(e) = handle_tcp(stream, &cache, max_models, tok.as_deref()) {
                eprintln!("verifier TCP session failed: {e:#}");
            }
        });
    }
    Ok(())
}

fn get_or_prepare_model(
    cache: &std::sync::Mutex<(u64, Vec<(String, Arc<latent0::model::PublicModel>, u64)>)>,
    model: &str,
    max_models: usize,
) -> Result<Arc<latent0::model::PublicModel>> {
    {
        let mut g = cache.lock().unwrap_or_else(|e| e.into_inner());
        g.0 += 1;
        let tick = g.0;
        if let Some(entry) = g.1.iter_mut().find(|(m, _, _)| m == model) {
            entry.2 = tick;
            return Ok(entry.1.clone());
        }
    }
    let prepared = Arc::new(prepare_client_with(model, Some(&service_draft_options()))?);
    let mut g = cache.lock().unwrap_or_else(|e| e.into_inner());
    g.0 += 1;
    let tick = g.0;
    if let Some(entry) = g.1.iter_mut().find(|(m, _, _)| m == model) {
        entry.2 = tick;
        return Ok(entry.1.clone());
    }
    while g.1.len() >= max_models {
        if let Some((idx, _)) = g.1.iter().enumerate().min_by_key(|(_, (_, _, t))| *t) {
            let evicted = g.1.swap_remove(idx);
            forget_draft(&evicted.0);
            LOCAL_ATTN.lock().unwrap_or_else(|e| e.into_inner()).retain(|(m, _)| *m != evicted.0);
            LOCAL_LAYERS.lock().unwrap_or_else(|e| e.into_inner()).retain(|(m, _)| *m != evicted.0);
            eprintln!("verifier LRU: evicted model {}", evicted.0);
        } else {
            break;
        }
    }
    g.1.push((model.to_owned(), prepared.clone(), tick));
    Ok(prepared)
}

fn handle_tcp(
    stream: std::net::TcpStream,
    cache: &std::sync::Mutex<(u64, Vec<(String, Arc<latent0::model::PublicModel>, u64)>)>,
    max_models: usize,
    required_token: Option<&str>,
) -> Result<()> {
    let reader = BufReader::new(stream.try_clone()?);
    let writer = std::io::BufWriter::new(stream);
    handle_stream(reader, writer, |req| {
        if let Some(expected) = required_token {
            let ok = req.auth_token.as_deref().is_some_and(|got| ct_eq_str(got, expected));
            ensure!(ok, "unauthorized verifier request");
        }
        let model = req.model.clone().unwrap_or_else(crate::model_id);
        get_or_prepare_model(cache, &model, max_models)
    })
}

#[cfg(unix)]
fn handle_unix(connection: UnixStream, public: &Arc<latent0::model::PublicModel>) -> Result<()> {
    let reader = BufReader::new(connection.try_clone()?);
    let writer = std::io::BufWriter::new(connection);
    let p = public.clone();
    handle_stream(reader, writer, move |_| Ok(p.clone()))
}

fn handle_stream<R, W>(
    mut reader: BufReader<R>,
    writer: std::io::BufWriter<W>,
    resolve_model: impl FnOnce(&ClientRequest) -> Result<Arc<latent0::model::PublicModel>>,
) -> Result<()>
where
    R: std::io::Read + Send + 'static,
    W: std::io::Write + Send + 'static,
{
    let mut line = String::new();
    reader.read_line(&mut line)?;
    ensure!(line.len() < 16 << 20, "request too large");
    let request: ClientRequest = serde_json::from_str(&line).context("invalid request")?;
    let out = Arc::new(std::sync::Mutex::new(writer));
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let emit = {
        let out = out.clone();
        let cancel = cancel.clone();
        move |event: serde_json::Value| -> Result<()> {
            let mut out = out.lock().unwrap_or_else(|e| e.into_inner());
            let res: Result<()> = (|| {
                serde_json::to_writer(&mut *out, &event)?;
                out.write_all(b"\n")?;
                out.flush()?;
                Ok(())
            })();
            if res.is_err() {
                cancel.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            res
        }
    };
    let public = match resolve_model(&request) {
        Ok(p) => p,
        Err(e) => return emit(serde_json::json!({"type":"error","error":format!("{e:#}")})),
    };
    // Dedicated reader thread watches for client disconnect (EOF) or explicit `{"type":"cancel"}`
    // while forwarding `{"type":"spare",...}` replies when on-demand spares are requested.
    let (spare_tx, spare_rx) = std::sync::mpsc::channel::<serde_json::Value>();
    {
        let cancel_rd = cancel.clone();
        std::thread::spawn(move || {
            let mut buf = String::new();
            loop {
                buf.clear();
                match reader.read_line(&mut buf) {
                    Ok(0) | Err(_) => {
                        cancel_rd.store(true, std::sync::atomic::Ordering::Relaxed);
                        break;
                    }
                    Ok(_) => {
                        let trimmed = buf.trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        if let Ok(msg) = serde_json::from_str::<serde_json::Value>(trimmed) {
                            match msg["type"].as_str() {
                                Some("cancel") => {
                                    cancel_rd.store(true, std::sync::atomic::Ordering::Relaxed);
                                    break;
                                }
                                Some("spare") => {
                                    let _ = spare_tx.send(msg);
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        });
    }
    let spare = request.spare_on_demand.then(|| {
        let emit = emit.clone();
        let spare_rx = Arc::new(std::sync::Mutex::new(spare_rx));
        latent0_client::SpareProvider(Arc::new(move |slot: usize, piece: usize| {
            emit(serde_json::json!({"type":"need_spare","slot":slot,"piece":piece})).map_err(|e| format!("{e:#}"))?;
            let reply = spare_rx
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .recv()
                .map_err(|_| "client closed connection while waiting for spare".to_string())?;
            if reply["type"] != "spare" {
                return Err("unexpected reply to need_spare".into());
            }
            match reply["endpoint"].as_str() {
                Some(e) => parse_worker_endpoint(e).map(Some).map_err(|e| format!("{e:#}")),
                None => Ok(None),
            }
        }))
    });
    let _ = crate::ss::take_failed_session_facts(); // nothing stale from an earlier session
    match run_with_hooks(
        &public,
        &request,
        spare,
        Some(cancel),
        &mut |text| emit(serde_json::json!({"type":"token","text":text})),
        &mut |phase, detail| emit(serde_json::json!({"type":"status","phase":phase,"detail":detail})),
        &mut |verified| emit(serde_json::json!({"type":"ready","verified":verified})),
    ) {
        Ok(report) => emit(serde_json::json!({"type":"result","report":report})),
        // the per-worker verification facts of the failed session (who failed checks, who
        // departed) go with the error, so a cheater that made the job fail is still recorded
        Err(e) => emit(serde_json::json!({"type":"error","error":format!("{e:#}"),"worker_facts":crate::ss::take_failed_session_facts()})),
    }
}

/// Local-first (`docs/LOCAL_FIRST.md`): this trusted device holds the whole model (the INT8
/// self-draft engine): the request never leaves the device (no workers, no credits). Opt-in with
/// `LATENT0_LOCAL_FIRST=1`; the default runs on the network. Never on the hosted API.
pub fn local_first_available(model_id: &str) -> bool {
    if local_first_off() {
        return false;
    }
    local_engine_for(model_id).is_some() || draft_for(model_id).is_some_and(|d| d.kind == crate::spec::DraftKind::SelfDraft && d.q8.is_some() && d.id == model_id)
}

/// Generate entirely on this device with the INT8 engine (greedy, same stop tokens and text
/// streaming as the network path). Returns a report shaped like [`run`]'s.
pub fn run_local(public: &latent0::model::PublicModel, prompt: &str, max_new_tokens: usize, on_text: &mut dyn FnMut(&str) -> Result<()>) -> Result<serde_json::Value> {
    let engine = local_engine_for(&public.model_id);
    let draft = draft_for(&public.model_id);
    let q8: &crate::q8_draft::Q8Draft = match (&engine, &draft) {
        (Some(e), _) => e,
        (None, Some(d)) => d.q8.as_ref().context("no local engine for this model")?,
        _ => anyhow::bail!("no local engine for this model"),
    };
    ensure!((1..=4096).contains(&max_new_tokens), "max_new_tokens out of range");
    let t_all = Instant::now();
    let ids = public.tokenize(prompt)?;
    ensure!(!ids.is_empty(), "empty prompt");
    let stops = stop_ids(public);
    let mut cache = q8.prefill(&ids[..ids.len() - 1])?;
    let prefill_s = t_all.elapsed().as_secs_f64();
    let mut tok = *ids.last().unwrap();
    let (mut generated, mut streamed) = (Vec::new(), String::new());
    let mut finish = "length";
    let t_dec = Instant::now();
    while generated.len() < max_new_tokens {
        let logits = q8.step(tok, &mut cache, true)?.context("local engine returned no logits")?;
        tok = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap_or(0);
        if stops.contains(&tok) {
            finish = "stop";
            break;
        }
        generated.push(tok);
        let decoded = public.decode(&generated);
        let stable = stream_boundary(&decoded);
        if decoded.starts_with(&streamed) && stable > streamed.len() {
            on_text(&decoded[streamed.len()..stable])?;
            streamed = decoded[..stable].to_owned();
        }
    }
    let decoded = public.decode(&generated);
    if let Some(tail) = decoded.strip_prefix(&streamed).filter(|t| !t.is_empty()) {
        on_text(tail)?;
    }
    let decode_s = t_dec.elapsed().as_secs_f64();
    Ok(serde_json::json!({
        "generated": decoded,
        "finish_reason": finish,
        "local": true,
        "stats": {
            "prompt_tokens": ids.len(),
            "generated_tokens": generated.len(),
            "wall_s": t_all.elapsed().as_secs_f64(),
            "prefill_wall_s": prefill_s,
            "decode_tok_s": if decode_s > 0.0 { generated.len() as f64 / decode_s } else { 0.0 },
            "engine": "local-int8",
        },
    }))
}

/// End-of-generation token ids of the loaded tokenizer.
fn stop_ids(public: &latent0::model::PublicModel) -> Vec<u32> {
    // ChatML, Llama 3, GLM (end of turn = the next role marker), DeepSeek, SmolVLM/Idefics3
    [
        "<|im_end|>",
        "<|endoftext|>",
        "<|eot_id|>",
        "</s>",
        "<|user|>",
        "<|observation|>",
        "<｜end▁of▁sentence｜>",
        "<end_of_utterance>",
    ]
        .iter()
        .filter_map(|t| public.tokenizer.token_to_id(t))
        .collect()
}

/// Plaintext reference: greedy generation with the public model on this machine (research and
/// tests compare the verified tier's output against it). With a schema, tokens are chosen
/// under the same constraint as the private client. Returns (text, generated ids, stopped).
pub fn reference_generate(public: &latent0::model::PublicModel, prompt: &str, max_new: usize, schema: Option<&crate::constrain::Schema>) -> Result<(String, Vec<u32>, bool)> {
    let ids = public.tokenize(prompt)?;
    ensure!(!ids.is_empty(), "empty prompt");
    let stops = stop_ids(public);
    let mut cache = public.new_cache();
    let row = |t: candle_core::Tensor| -> Result<Vec<f64>> {
        let n = t.dim(0)?;
        Ok(t.get(n - 1)?.to_vec1::<f32>()?.into_iter().map(f64::from).collect())
    };
    let mut logits = row(public.logits_cached(&ids, &mut cache)?)?;
    let texts = schema.map(|_| crate::constrain::token_texts(public, logits.len()));
    let mut out = Vec::new();
    let mut text = String::new();
    let mut stopped = false;
    while out.len() < max_new {
        let next = match (schema, &texts) {
            (Some(s), Some(t)) => match crate::constrain::pick(s, t, &logits, &text, max_new - out.len())? {
                Some(id) => {
                    text.push_str(t[id as usize].as_deref().unwrap_or_default());
                    id
                }
                None => {
                    stopped = true;
                    break;
                }
            },
            _ => {
                let id = crate::full::argmax(&logits);
                if stops.contains(&id) {
                    stopped = true;
                    break;
                }
                id
            }
        };
        out.push(next);
        if out.len() >= max_new {
            break;
        }
        logits = row(public.logits_cached(&[next], &mut cache)?)?;
    }
    Ok((public.decode(&out), out, stopped))
}

/// The verified job a failed generation belonged to (attached as error context once the
/// session has started), so the caller can still settle what was delivered under that job.
#[derive(Debug, Clone)]
pub struct FailedJob(pub String);

impl std::fmt::Display for FailedJob {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "verified job {} ended early", self.0)
    }
}

/// One verified generation. `on_text` receives stable streamed text deltas. An error after the
/// session started carries [`FailedJob`] (`err.downcast_ref::<FailedJob>()`).
pub fn run(
    public: &latent0::model::PublicModel,
    request: &ClientRequest,
    spare_provider: Option<latent0_client::SpareProvider>,
    on_text: &mut dyn FnMut(&str) -> Result<()>,
) -> Result<serde_json::Value> {
    let mut noop_status = |_phase: &str, _detail: &str| Ok(());
    run_with_status(public, request, spare_provider, on_text, &mut noop_status)
}

pub fn run_with_status(
    public: &latent0::model::PublicModel,
    request: &ClientRequest,
    spare_provider: Option<latent0_client::SpareProvider>,
    on_text: &mut dyn FnMut(&str) -> Result<()>,
    on_status: &mut dyn FnMut(&str, &str) -> Result<()>,
) -> Result<serde_json::Value> {
    let mut noop_ready = |_v: &serde_json::Value| Ok(());
    run_with_hooks(public, request, spare_provider, None, on_text, on_status, &mut noop_ready)
}

#[allow(clippy::too_many_arguments)]
fn run_with_hooks(
    public: &latent0::model::PublicModel,
    request: &ClientRequest,
    spare_provider: Option<latent0_client::SpareProvider>,
    cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
    on_text: &mut dyn FnMut(&str) -> Result<()>,
    on_status: &mut dyn FnMut(&str, &str) -> Result<()>,
    on_ready: &mut dyn FnMut(&serde_json::Value) -> Result<()>,
) -> Result<serde_json::Value> {
    let mut job = None;
    run_job(public, request, spare_provider, cancel, on_text, on_status, on_ready, &mut job).map_err(|e| match job {
        Some(j) => e.context(FailedJob(j)),
        None => e,
    })
}

fn decode_b64_image(s: &str) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u8;
    for b in s.bytes() {
        if b.is_ascii_whitespace() || b == b'=' {
            continue;
        }
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => anyhow::bail!("invalid base64 byte in image"),
        };
        buf = (buf << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
            buf &= (1 << bits) - 1;
        }
    }
    ensure!(!out.is_empty() && out.len() <= (8 << 20), "decoded image size out of range");
    Ok(out)
}

fn format_vlm_prompt(vision: &latent0::vision::VisionCfg, messages: &[(String, String)]) -> String {
    let clean = |s: &str| {
        let mut s = s.to_owned();
        loop {
            let t = s
                .replace("<image>", "")
                .replace("<end_of_utterance>", "")
                .replace("<|im_start|>", "")
                .replace("<fake_token_around_image>", "")
                .replace("<global-img>", "");
            if t == s {
                return t;
            }
            s = t;
        }
    };
    let mut p = String::from("<|im_start|>");
    let mut first_user = true;
    for (role, content) in messages.iter().filter(|(r, _)| r != "system") {
        let who = if role == "assistant" { "Assistant" } else { "User" };
        let img = if who == "User" && first_user {
            latent0::vision::image_prompt_tokens(vision)
        } else {
            String::new()
        };
        if who == "User" {
            first_user = false;
        }
        p.push_str(&format!("{who}:{img}{}<end_of_utterance>\n", clean(content)));
    }
    p.push_str("Assistant:");
    p
}

#[allow(clippy::too_many_arguments)]
fn run_job(
    public: &latent0::model::PublicModel,
    request: &ClientRequest,
    spare_provider: Option<latent0_client::SpareProvider>,
    cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
    on_text: &mut dyn FnMut(&str) -> Result<()>,
    on_status: &mut dyn FnMut(&str, &str) -> Result<()>,
    on_ready: &mut dyn FnMut(&serde_json::Value) -> Result<()>,
    job: &mut Option<String>,
) -> Result<serde_json::Value> {
    use crate::full::Session;
    // a bad schema fails before any worker is contacted
    let constraint = request.json_schema.clone().map(crate::constrain::Schema::new).transpose().context("invalid JSON schema")?;
    ensure!(request.shares >= 1, "at least one share is required");
    ensure!(request.shares > 1 || request.threshold.is_none(), "single-worker mode cannot use a Shamir threshold");
    ensure!((1..=64).contains(&request.pieces), "pieces out of range");
    ensure!(
        request.worker_endpoints.len() == request.shares * request.pieces * request.slices.max(1),
        "one worker endpoint per share, piece and slice is required"
    );
    ensure!((1..=4096).contains(&request.max_new_tokens), "max_new_tokens out of range");
    let decoded_image: Option<Vec<u8>> = match (&request.image, &request.image_b64) {
        (Some(bytes), _) => Some(bytes.clone()),
        (None, Some(b64)) => Some(decode_b64_image(b64)?),
        (None, None) => None,
    };
    let effective_prompt: String = match (&decoded_image, &request.vlm_messages, public.transformer.cfg.vlm.as_ref()) {
        (Some(_), Some(msgs), Some(vcfg)) => format_vlm_prompt(vcfg, msgs),
        (Some(_), _, None) => anyhow::bail!("{} is not a vision-language model", public.model_id),
        _ => request.prompt.clone(),
    };
    if let Some(d) = &request.direct_endpoints {
        crate::ss::set_direct_endpoints(d.iter().map(|(u, t)| (u.clone(), t.clone())));
    }
    if let Some(tickets) = &request.relay_tickets {
        crate::ss::set_relay_tickets(tickets.iter().map(|(u, t)| (u.clone(), t.clone())));
    }
    if request.security_mode.as_deref() == Some("tee") {
        ensure!(
            request.worker_endpoints.len() == 1,
            "TEE mode expects exactly one worker endpoint"
        );
        ensure!(
            constraint.is_none() && decoded_image.is_none(),
            "TEE mode currently supports text completions without JSON schema constraints or images"
        );
        let endpoint = parse_worker_endpoint(&request.worker_endpoints[0])?;
        let _ = on_status(
            "attesting_tee",
            "Verifying TEE attestation bound to worker Noise key & starting 1-RTT inference…",
        );
        let policy = crate::tee::TeePolicy::from_env();
        return crate::tee::run_tee_session(
            &endpoint,
            &public.model_id,
            &effective_prompt,
            request.max_new_tokens,
            request.stop_at_eos,
            &policy,
            on_text,
        );
    }
    let t_all = Instant::now();
    let ids = public.tokenize(&effective_prompt)?;
    let mut config = latent0_client::SessionConfig::new(request.shares);
    config.threshold = request.threshold;
    config.ring32 = matches!(
        request.security_mode.as_deref(),
        Some("ring32" | "ring32-gpu")
    );
    config.verify_freivalds = true;
    config.verified_workers = true;
    config.worker_threads = 1;
    let registry_dir = std::env::var_os("LATENT0_REGISTRY_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(latent0_registry::default_dir);
    let i32_weights = std::env::var_os("LATENT0_SS_I32").is_some();
    config.model_id = Some(public.model_id.clone());
    config.fused_rounds = crate::ss::fused_for_model(&public.model_id, i32_weights, &registry_dir);
    config.i32_weights = i32_weights;
    config.activation_bits = crate::ss::act_bits();
    config.compact_replies = std::env::var("LATENT0_SS_COMPACT")
        .ok()
        .map(|v| !matches!(v.as_str(), "0" | "false" | "no" | "off"))
        .unwrap_or(true);
    config.lease_timeout = std::time::Duration::from_millis(
        std::env::var("LATENT0_LEASE_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(30_000),
    );
    config.hedge_deadline = std::time::Duration::from_millis(
        std::env::var("LATENT0_SS_HEDGE_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(250),
    );
    config.max_replacements = std::env::var("LATENT0_MAX_REPLACEMENTS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    config.cancel = cancel;
    config.worker_transport = latent0_client::WorkerTransportMode::WebSocket;
    config.worker_endpoints = request
        .worker_endpoints
        .iter()
        .map(|v| parse_worker_endpoint(v))
        .collect::<Result<_>>()?;
    config.replacement_endpoints = request
        .replacement_endpoints
        .iter()
        .map(|v| parse_worker_endpoint(v))
        .collect::<Result<_>>()?;
    config.spare_provider = spare_provider;
    config.shards = request.pieces;
    config.shard_plan = request.piece_plan.clone();
    config.slices = request.slices.max(1);
    config.moe_routing = crate::ss::moe_routing_from_env();
    let ring32_mode = config.ring32;
    let fused = config.fused_rounds;
    let direct_before = crate::ss::direct_links_used();
    let udp_direct_before = crate::ss::udp_direct_links_used();
    let size_hint = if request.model_bytes >= 1_000_000_000 {
        format!(" (~{:.2} GB)", request.model_bytes as f64 / 1e9)
    } else if request.model_bytes >= 1_000_000 {
        format!(" (~{:.0} MB)", request.model_bytes as f64 / 1e6)
    } else {
        String::new()
    };
    if request.cold_workers > 0 {
        let _ = on_status(
            "downloading_shards",
            &format!(
                "Workers are downloading model weights{size_hint} from registry.latent0.com & loading them into memory — this happens once per model, then stays cached…"
            ),
        );
    } else {
        let _ = on_status(
            "connecting_workers",
            &format!(
                "Connecting to {} warm workers (model already loaded) & preparing verification checks…",
                request.worker_endpoints.len(),
            ),
        );
    }
    let mut sess = Session::start_shares_configured(public, config)?;
    if let Some(snap) = sess.verified_ready_snapshot() {
        let _ = on_ready(&snap);
    }
    let used_direct = crate::ss::direct_links_used() > direct_before;
    let udp_direct_links = crate::ss::udp_direct_links_used().saturating_sub(udp_direct_before);
    if !fused {
        if let Some(la) = local_attention_for(&public.model_id) {
            sess.set_local_attention(la)?;
        }
    }
    if let Some(ll) = local_layers_for(&public.model_id) {
        sess.set_local_layers(ll)?;
    }
    let local_attn = sess.local_attention();
    let setup_s = t_all.elapsed().as_secs_f64();
    let t = Instant::now();
    let (job_id, model_digest, plan_digest) = sess.verified_identity().context("session is not verified")?;
    *job = Some(job_id.clone());
    let kernel = format!("{model_digest}|{plan_digest}");
    // an image is private input outside the token ids: its KV is never cached or reused
    let image = match &decoded_image {
        Some(bytes) => Some(vision_for(public)?.embed_image_bytes(bytes)?),
        None => None,
    };
    let hit = if image.is_some() { None } else { prefix_lookup(request.cache_scope.as_deref(), &kernel, &ids) };
    let reused = match &hit {
        Some(h) => {
            sess.restore_kv(&h.kv, h.tokens)?;
            h.tokens
        }
        None => 0,
    };
    let rest = &ids[reused..];
    let layers = public.transformer.cfg.num_hidden_layers;
    let cost_key = {
        let mut k: Vec<&str> = request.worker_endpoints.iter().map(String::as_str).collect();
        k.sort_unstable();
        format!("{}{}", if used_direct { "direct:" } else { "relay:" }, k.join(","))
    };
    let measured_round = round_cost(&cost_key);
    let default_unmeasured = if used_direct {
        None
    } else {
        UNMEASURED_ROUND_S.get().copied().or_else(|| {
            request
                .worker_endpoints
                .iter()
                .any(|e| e.starts_with("wss://"))
                .then_some(0.1)
        })
    };
    let plain_prefill = !fused || (sess.plain_ops_available() && choose_plain_prefill(rest.len(), layers, measured_round.or(default_unmeasured)));
    // the draft was checked for tokenizer compatibility with one target only
    // (no draft under a structured-output constraint: tokens are chosen by the constraint)
    let draft_arc = draft_for(&public.model_id).filter(|_| constraint.is_none() && !request.no_draft);
    let draft = draft_arc.as_deref();
    let rounds_before_prefill = sess.stats.round_trips;
    let _ = on_status(
        "prefilling",
        &format!(
            "{} in {setup_s:.1}s — reading your prompt ({} token{}, {} cached) across encrypted shares…",
            if request.cold_workers > 0 || setup_s >= 5.0 {
                "Workers finished downloading & loading model"
            } else {
                "Workers ready"
            },
            rest.len(),
            if rest.len() == 1 { "" } else { "s" },
            reused,
        ),
    );
    let (h, draft_cache) = std::thread::scope(|scope| -> Result<_> {
        // the local draft reads the prompt while the workers prefill
        let prompt = &ids;
        let dc = draft.map(|d| scope.spawn(move || crate::spec::draft_prefill(d, prompt)));
        let x = match &image {
            // image rows replace the `<image>` placeholders (computed on this client)
            Some(img) => {
                let e = public.embed_ids_with_image(rest, Some(img))?.to_vec2::<f32>()?;
                e.into_iter().map(|r| r.into_iter().map(f64::from).collect()).collect()
            }
            None => sess.embed(rest)?,
        };
        let mut last_progress = Instant::now();
        let rest_len = rest.len();
        let mut on_prefill_layer = |done: usize, total: usize| {
            if done < total && last_progress.elapsed() >= std::time::Duration::from_millis(2500) {
                last_progress = Instant::now();
                let _ = on_status(
                    "prefilling",
                    &format!(
                        "Reading your prompt ({rest_len} token{}, {reused} cached) — layer {done}/{total} ({:.1}s)…",
                        if rest_len == 1 { "" } else { "s" },
                        t.elapsed().as_secs_f64(),
                    ),
                );
            }
        };
        let h = if plain_prefill {
            sess.forward_with_progress(x, reused, &mut on_prefill_layer)?
        } else {
            sess.forward_fused_with_progress(x, reused, &mut on_prefill_layer)?
        };
        let dc = match dc {
            Some(j) => Some(j.join().map_err(|_| anyhow::anyhow!("draft prefill panicked"))??),
            None => None,
        };
        Ok((h, dc))
    })?;
    // Reconstruct full prompt hidden states (`0..ids.len()`) for native MTP anchoring + prefix cache.
    let full_prompt_h: Option<Vec<Vec<f64>>> = if reused == 0 {
        Some(h.clone())
    } else if let Some(ph) = hit.as_ref().map(|x| &x.hidden) {
        if ph.len() >= reused {
            let mut v = Vec::with_capacity(ids.len());
            v.extend_from_slice(&ph[..reused]);
            v.extend_from_slice(&h);
            Some(v)
        } else {
            None
        }
    } else {
        None
    };
    // Cache the verified prompt KV immediately after prefill (every prefill round already
    // passed Freivalds + Ed25519 receipt checks) so an interrupted decode never forces the
    // next request to re-prefill the entire prompt from scratch.
    if let (Some(scope), None) = (&request.cache_scope, &image) {
        let prompt_kv_len = sess.kv_len().min(ids.len());
        if prompt_kv_len > reused {
            let kv = sess.kv_prefix(prompt_kv_len);
            let prompt_h = full_prompt_h.clone().unwrap_or_default();
            if let Some(prefix) = &request.public_prefix {
                if let Ok(p) = public.tokenize(prefix) {
                    if p.len() <= prompt_kv_len && ids.starts_with(&p) {
                        let public_kv: Kv = kv.iter().map(|l| l[..p.len()].to_vec()).collect();
                        let public_h = if prompt_h.len() >= p.len() {
                            prompt_h[..p.len()].to_vec()
                        } else {
                            Vec::new()
                        };
                        prefix_store(PUBLIC_SCOPE, &kernel, &job_id, p, public_kv, public_h);
                    }
                }
            }
            prefix_store(scope, &kernel, &job_id, ids[..prompt_kv_len].to_vec(), kv, prompt_h);
        }
    }
    // Session-fixed speculation width from EARLIER sessions' decode telemetry (RTT/fixed base
    // cost, marginal per-token target verify cost, prior acceptance rate, and startup hardware
    // draft latency). Never depends on this session's private prompt or per-token acceptance.
    // The first session of a process (every `latent0 run`) has no earlier round cost: use this
    // prefill's wall time per round (network + its compute, an upper bound). It depends on the
    // prompt LENGTH (already visible to the workers) and the network, never on prompt content.
    let prefill_rounds = sess.stats.round_trips.saturating_sub(rounds_before_prefill);
    let prefill_round_s = (prefill_rounds > 0).then(|| t.elapsed().as_secs_f64() / prefill_rounds as f64);
    let k_round_cost = measured_round.or(prefill_round_s);
    let spec_key = draft.map(|d| format!("{cost_key}|{}|{}", public.model_id, d.model_id()));
    let rounds_per_pass = if fused { 2 * layers + 2 } else if local_attn { 2 * layers } else { 4 * layers + 2 };
    let prior_spec = spec_key.as_deref().and_then(spec_telemetry).filter(|s| {
        // Guard against stale cross-network telemetry: if this session's measured prefill round
        // time implies a pass latency >3.5x larger or <0.2x smaller than the cached prior,
        // re-estimate cleanly from this session's actual network round time.
        if let Some(pr) = prefill_round_s {
            let est_pass = rounds_per_pass as f64 * pr;
            if est_pass > s.verify_base_s * 3.5 || est_pass < s.verify_base_s * 0.2 {
                return false;
            }
        }
        true
    });
    let session_k = draft.map(|d| {
        if d.fixed_k {
            return d.k;
        }
        let k_raw = if prior_spec.is_none() {
            // First session with this draft on this network (or regime shift): on multi-token
            // prefills over bandwidth-limited WAN relays, `prefill_round_s` includes N-token
            // wire transfer + compute, not pure per-round RTT. Cap the first-session round cost
            // estimate and initial width (<= 12) so decode keeps seed precomputation active
            // (`n <= 16`) and avoids 40s+ single-pass stalls before real decode telemetry arrives.
            let rc = prefill_round_s
                .map(|pr| if rest.len() >= 8 { pr.min(0.25) } else { pr })
                .or(measured_round);
            let first_cap = d.max_k.min(12);
            crate::spec::adaptive_k_first_session(d.k, d.step_s, rounds_per_pass, rc, d.prior_alpha(), first_cap)
        } else {
            crate::spec::adaptive_k_for_session(
                d.k,
                d.step_s,
                prior_spec.map(|s| s.verify_base_s),
                prior_spec.map(|s| s.verify_per_tok_s),
                prior_spec.map(|s| s.prior_alpha),
                k_round_cost,
                d.max_k,
            )
            .min(d.max_k)
        };
        // Never plan a wider draft window than the remaining tokens requested in this call.
        let max_needed = request.max_new_tokens.saturating_sub(1);
        if max_needed == 0 { 0 } else { k_raw.min(max_needed) }
    });
    let width = session_k.map_or(1, |k| if k == 0 { 1 } else { k + 1 });
    let active_draft = match session_k {
        Some(0) => None,
        _ => draft.zip(draft_cache),
    };
    sess.local_lm_head = use_local_head(public, width, measured_round);
    let logits = sess.lm_head(h.last().context("empty prompt")?)?;
    sess.stats.prefill_wall_s = t.elapsed().as_secs_f64();
    sess.mark_decode_start();
    let _ = on_status(
        "generating",
        &format!(
            "Finished reading your prompt in {:.1}s — generating & verifying reply…",
            sess.stats.prefill_wall_s,
        ),
    );
    let rounds_after_prefill = sess.stats.round_trips;
    let stops = if request.stop_at_eos { stop_ids(public) } else { Vec::new() };
    let mut seq = ids.clone();
    let mut streamed = String::new();
    let mut so_far: Vec<u32> = Vec::new();
    let t_decode = Instant::now();
    let mut on_token = |tok: u32| -> Result<()> {
        so_far.push(tok);
        let decoded = public.decode(&so_far);
        ensure!(decoded.starts_with(&streamed), "incremental tokenizer output changed already-streamed text");
        let stable = stream_boundary(&decoded);
        if stable > streamed.len() {
            on_text(&decoded[streamed.len()..stable])?;
            streamed = decoded[..stable].to_owned();
        }
        Ok(())
    };
    let out = match &constraint {
        Some(schema) => {
            let texts = crate::constrain::token_texts(public, logits.len());
            crate::spec::decode_constrained(&mut sess, fused, &mut seq, logits, request.max_new_tokens, schema, &texts, &mut on_token)?
        }
        None => crate::spec::decode_with_k_and_hidden(
            &mut sess,
            fused,
            &mut seq,
            logits,
            full_prompt_h.as_deref(),
            request.max_new_tokens,
            &stops,
            active_draft,
            session_k.unwrap_or(1).max(1),
            &mut on_token,
        )?,
    };
    if let Some(schema) = &constraint {
        let text = public.decode(&out.generated);
        ensure!(out.stopped, "structured output did not complete within max_tokens ({}); raise max_tokens", request.max_new_tokens);
        schema.validate(&text).context("structured output failed validation")?;
    }
    let decode_wall = t_decode.elapsed().as_secs_f64();
    let decode_rounds = sess.stats.round_trips - rounds_after_prefill;
    if decode_rounds >= 2 * layers {
        record_round_cost(&cost_key, decode_wall / decode_rounds as f64);
    }
    let local_head = sess.local_lm_head;
    let generated = out.generated;
    let finish_reason = if out.stopped { "stop" } else { "length" };
    // snapshot the KV now (finish consumes the session) but cache it only once the whole
    // session has finished successfully
    let kv_len = sess.kv_len();
    let snapshot = request.cache_scope.as_ref().map(|_| sess.kv_prefix(kv_len));
    let mut stats = sess.finish()?;
    if let Some(sk) = spec_key.as_deref() {
        if out.stats.passes >= 1 {
            let pass_verify_s = ((decode_wall - out.stats.draft_s).max(1e-4)) / (out.stats.passes as f64);
            let (base_s, per_tok_s) = if let Some(db) = stats
                .secret_sharing
                .as_ref()
                .map(|s| &s.decode_breakdown)
                .filter(|db| db.rounds > 0)
            {
                decompose_pass_fixed_and_marginal(db, pass_verify_s, out.stats.passes as f64, width)
            } else {
                let base = pass_verify_s * 0.65;
                (base, ((pass_verify_s - base) / (width as f64)).max(0.0))
            };
            let alpha_sample = if out.stats.proposed >= 2 {
                Some((out.stats.accepted as f64) / (out.stats.proposed as f64))
            } else {
                None
            };
            record_spec_telemetry_seeded(sk, base_s, per_tok_s, alpha_sample, draft.map_or(0.78, |d| d.prior_alpha()));
        }
    }
    save_persisted_net();
    if let (Some(scope), Some(kv), None) = (&request.cache_scope, snapshot, &image) {
        let prompt_h = full_prompt_h.unwrap_or_default();
        if let Some(prefix) = &request.public_prefix {
            let p = public.tokenize(prefix)?;
            if p.len() <= kv_len && seq.starts_with(&p) {
                let public_kv: Kv = kv.iter().map(|l| l[..p.len()].to_vec()).collect();
                let public_h = if prompt_h.len() >= p.len() {
                    prompt_h[..p.len()].to_vec()
                } else {
                    Vec::new()
                };
                prefix_store(PUBLIC_SCOPE, &kernel, &job_id, p.clone(), public_kv, public_h);
            }
        }
        prefix_store(scope, &kernel, &job_id, seq[..kv_len].to_vec(), kv, prompt_h);
    }
    stats.prompt_tokens = ids.len();
    stats.generated_tokens = generated.len();
    stats.wall_s = t_all.elapsed().as_secs_f64();
    let decoded = public.decode(&generated);
    let tail = decoded
        .strip_prefix(&streamed)
        .context("incremental tokenizer output changed already-streamed text")?;
    if !tail.is_empty() {
        on_text(tail)?;
    }
    Ok(serde_json::json!({
        "stats": stats,
        "generated": decoded,
        "finish_reason": finish_reason,
        "session_setup_s": setup_s,
        "prefix_tokens_reused": reused,
        "prefill_protocol": if plain_prefill { "plain" } else { "fused" },
        "round_cost_estimate_s": measured_round,
        "local_lm_head": local_head,
        "local_attention": local_attn,
        "used_direct": used_direct,
        "udp_direct_links_used": udp_direct_links,
        "decode": out.stats,
        "draft_model": draft.map(|d| d.model_id().to_owned()),
        "draft_kind": draft.map(|d| d.kind),
        // effective: a draft can fall back to width 1 inside decode (e.g. MTP without hidden states)
        "draft_active": out.stats.width > 1,
        "draft_k": session_k,
        "draft_k_fixed": draft.map(|d| d.fixed_k),
        "draft_step_s": draft.map(|d| d.step_s),
        "draft_round_cost_s": k_round_cost,
        "acceptance_rate": (out.stats.proposed > 0).then(|| out.stats.accepted as f64 / out.stats.proposed as f64),
        // generated tokens per verified target pass, the prefill's pass included (1.0 without a draft)
        "avg_tokens_per_pass": (!generated.is_empty()).then(|| generated.len() as f64 / (out.stats.passes + 1) as f64),
        "adaptive_k_telemetry": prior_spec,
        // positions 0..prefix_tokens_reused were verified (receipts, checkpoints) in this job
        "prefix_source_job": hit.as_ref().map(|h| h.source_job.clone()),
        "job_id": job_id,
        "security_mode": if ring32_mode { "ring32" } else { "shamir" },
    }))
}

/// Prefill is compute-bound: from this many new prompt tokens on, run it with the plain
/// 4-round maps (≈half the worker arithmetic of the fused products) when the signed plan
/// lists them; decode stays fused. Same verified tensors and Freivalds checks either way.
/// `LATENT0_PREFILL_PLAIN_MIN` (0 = never).
fn prefill_plain_min() -> usize {
    match std::env::var("LATENT0_PREFILL_PLAIN_MIN").ok().and_then(|v| v.parse().ok()) {
        Some(0) => usize::MAX,
        Some(n) => n,
        None => 8,
    }
}

/// Streamed text ends at the last whitespace/punctuation so later tokens cannot change it.
pub fn stream_boundary(decoded: &str) -> usize {
    decoded
        .char_indices()
        .filter(|(_, ch)| {
            ch.is_whitespace()
                || ch.is_ascii_punctuation()
                || matches!(ch, '。' | '，' | '！' | '？' | '；' | '：')
        })
        .map(|(index, ch)| index + ch.len_utf8())
        .last()
        .unwrap_or(0)
}

pub fn parse_worker_endpoint(value: &str) -> Result<latent0_client::WorkerEndpoint> {
    let (url, key) = value
        .rsplit_once('=')
        .context("worker endpoint must be URL=64-hex-character-key")?;
    ensure!(
        url.starts_with("ws://") || url.starts_with("wss://"),
        "worker endpoint must use ws:// or wss://"
    );
    ensure!(
        key.len() == 64 && key.bytes().all(|byte| byte.is_ascii_hexdigit()),
        "worker identity key must be 32-byte hex"
    );
    let mut identity_key = [0u8; 32];
    for (index, byte) in identity_key.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&key[index * 2..index * 2 + 2], 16)?;
    }
    Ok(latent0_client::WorkerEndpoint { url: url.to_owned(), identity_key })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kv(len: usize, tag: f64) -> Kv {
        vec![(0..len).map(|i| (vec![tag, i as f64], vec![tag])).collect(); 2]
    }

    #[test]
    fn spec_telemetry_carries_over_to_a_new_quorum_of_the_same_model_and_draft() {
        record_spec_telemetry("wA,wB,wC|tm-x|draft-x", 15.0, 0.3, Some(0.9));
        let t = spec_telemetry("wD,wE,wF|tm-x|draft-x").expect("same model+draft on a new quorum");
        assert!((t.verify_base_s - 15.0).abs() < 1e-9);
        assert!(spec_telemetry("wA,wB,wC|tm-x|other-draft").is_none());
        // Cross-origin isolation: loopback/direct telemetry never contaminates remote WAN relays
        record_spec_telemetry("direct:ws://127.0.0.1:8787/v1/workers/a/session|tm-iso|draft-iso", 0.05, 0.01, Some(0.95));
        assert!(spec_telemetry("relay:wss://coord.latent0.com/v1/workers/b/session|tm-iso|draft-iso").is_none());
        record_round_cost("direct:ws://127.0.0.1:8787/v1/workers/a/session", 0.004);
        assert!(round_cost("relay:wss://coord.latent0.com/v1/workers/b/session").is_none());
    }

    #[test]
    fn persisted_network_costs_round_trip() {
        let p = PersistedNet { round_cost: vec![("w1,w2".into(), 0.25)], spec: vec![("w1,w2|m|d".into(), SpecTelemetry { verify_base_s: 15.0, verify_per_tok_s: 0.3, prior_alpha: 0.9, samples: 1 })] };
        let back: PersistedNet = serde_json::from_slice(&serde_json::to_vec(&p).unwrap()).unwrap();
        assert_eq!(back.round_cost, p.round_cost);
        assert_eq!(back.spec.len(), 1);
    }

    #[test]
    fn prefix_reuse_is_scoped_to_account_and_verified_kernel() {
        let kernel = "test-model|test-plan-scope";
        prefix_store("account-a", kernel, "job-a", vec![1, 2, 3, 4, 5], kv(5, 1.0), Vec::new());
        // same account, same kernel: longest common prefix, leaving one token to run
        let hit = prefix_lookup(Some("account-a"), kernel, &[1, 2, 3, 9]).unwrap();
        assert_eq!((hit.tokens, hit.source_job.as_str()), (3, "job-a"));
        let hit = prefix_lookup(Some("account-a"), kernel, &[1, 2, 3, 4, 5]).unwrap();
        assert_eq!(hit.tokens, 4, "at least one prompt token must still run");
        // another account never sees it, even for an identical prompt
        assert!(prefix_lookup(Some("account-b"), kernel, &[1, 2, 3, 4, 5]).is_none());
        assert!(prefix_lookup(None, kernel, &[1, 2, 3, 4, 5]).is_none());
        // a different verified model/plan never reuses it
        assert!(prefix_lookup(Some("account-a"), "other-model|test-plan-scope", &[1, 2, 3, 4, 5]).is_none());
    }

    #[test]
    fn public_prefix_is_shared_across_accounts() {
        let kernel = "test-model|test-plan-public";
        prefix_store(PUBLIC_SCOPE, kernel, "job-p", vec![7, 8, 9], kv(3, 2.0), Vec::new());
        let hit = prefix_lookup(Some("account-c"), kernel, &[7, 8, 9, 10]).unwrap();
        assert_eq!((hit.tokens, hit.source_job.as_str()), (3, "job-p"));
        assert_eq!(hit.kv[0][2].0, vec![2.0, 2.0]);
    }

    #[test]
    fn prefill_protocol_follows_the_measured_round_cost() {
        // 30 layers: plain costs 60 extra rounds; at 0.03 s/token saved
        assert!(choose_plain_prefill(40, 30, Some(0.004))); // LAN: 1.2 > 0.24
        assert!(!choose_plain_prefill(40, 30, Some(0.11))); // 100 ms: 1.2 < 6.6
        assert!(choose_plain_prefill(300, 30, Some(0.11))); // long prompt: 9 > 6.6
        assert!(!choose_plain_prefill(5, 30, None)); // no measurement: fixed threshold 8
        assert!(choose_plain_prefill(8, 30, None));
    }

    #[test]
    fn round_cost_is_tracked_per_worker_set() {
        record_round_cost("a-test,b-test", 0.1);
        record_round_cost("a-test,b-test", 0.2);
        let v = round_cost("a-test,b-test").unwrap();
        assert!((v - 0.13).abs() < 1e-9, "{v}");
        record_round_cost("bogus-test", f64::NAN);
        assert!(ROUND_COST.lock().unwrap().iter().all(|(k, _)| k != "bogus-test"));
    }

    #[test]
    fn expired_entries_are_dropped() {
        let kernel = "test-model|test-plan-ttl";
        prefix_store("account-d", kernel, "job-d", vec![4, 5, 6], kv(3, 3.0), Vec::new());
        {
            let mut cache = PREFIX_CACHE.lock().unwrap();
            for e in cache.1.iter_mut().filter(|e| e.kernel == kernel) {
                e.created = Instant::now() - prefix_ttl() - std::time::Duration::from_secs(1);
            }
        }
        assert!(prefix_lookup(Some("account-d"), kernel, &[4, 5, 6, 7]).is_none());
    }

    #[test]
    fn base64_image_decoder_roundtrips_and_rejects_bad_input() {
        assert_eq!(decode_b64_image("iVBORw0KGgo=").unwrap(), b"\x89PNG\r\n\x1a\n");
        assert!(decode_b64_image("").is_err());
        assert!(decode_b64_image("not!valid@base64").is_err());
    }

    #[test]
    fn decompose_pass_separates_fixed_rtt_from_bandwidth_saturation() {
        use crate::ss::{CriticalPathBreakdown, OpBreakdown};
        // Case 1: Residential uplink saturation (100 ms RTT, ~3.75 MB/s aggregate uplink across 3 workers).
        // 30 fused layers (60 rounds) at width = 21: ~78 MB total transfer (~27s pass).
        let mut residential = CriticalPathBreakdown {
            rounds: 60,
            net_rtt_transfer_s: 26.4,
            sched_straggler_sync_s: 0.3,
            sched_dispatch_s: 0.1,
            verify_receipt_s: 0.05,
            worker_sign_critical_s: 0.05,
            bytes_up: 14_000_000,
            bytes_down: 64_000_000,
            ..Default::default()
        };
        // round_b: 0.4 MB/round -> 0.10s RTT + 0.107s transfer = 0.207s/round (6.2s total)
        residential.by_op.insert(
            "round_b".into(),
            OpBreakdown {
                rounds: 30,
                wall_s: 6.5,
                worker_compute_critical_s: 0.15,
                net_rtt_transfer_s: 6.2,
                bytes_up: 6_000_000,
                bytes_down: 6_000_000,
            },
        );
        // round_a: 2.2 MB/round -> 0.10s RTT + 0.573s transfer = 0.673s/round (20.2s total)
        residential.by_op.insert(
            "round_a".into(),
            OpBreakdown {
                rounds: 30,
                wall_s: 20.7,
                worker_compute_critical_s: 0.25,
                net_rtt_transfer_s: 20.2,
                bytes_up: 8_000_000,
                bytes_down: 58_000_000,
            },
        );
        let (base_res, marg_res) = decompose_pass_fixed_and_marginal(&residential, 27.2, 1.0, 21);
        assert!(
            base_res > 4.5 && base_res < 7.5,
            "expected ~6s RTT base on residential uplink, got {base_res:.2}s"
        );
        assert!(
            marg_res > 0.8 && marg_res < 1.3,
            "expected ~1.0s/tok marginal transfer cost, got {marg_res:.3}s/tok"
        );
        let k_res = crate::spec::adaptive_k_optimal(0.035, base_res, marg_res, 0.80, 24);
        assert!(
            (3..=8).contains(&k_res),
            "expected bandwidth-aware k in 3..=8 (not runaway 21), got {k_res}"
        );

        // Case 2: Gigabit WAN (50 ms RTT, ~100 MB/s). Bytes add tiny marginal cost -> keeps wide k.
        let mut gigabit = CriticalPathBreakdown {
            rounds: 60,
            net_rtt_transfer_s: 3.78,
            sched_straggler_sync_s: 0.15,
            sched_dispatch_s: 0.05,
            verify_receipt_s: 0.04,
            worker_sign_critical_s: 0.04,
            bytes_up: 14_000_000,
            bytes_down: 64_000_000,
            ..Default::default()
        };
        gigabit.by_op.insert(
            "round_b".into(),
            OpBreakdown {
                rounds: 30,
                wall_s: 1.8,
                worker_compute_critical_s: 0.12,
                net_rtt_transfer_s: 1.62, // 50ms RTT + 4ms transfer
                bytes_up: 6_000_000,
                bytes_down: 6_000_000,
            },
        );
        gigabit.by_op.insert(
            "round_a".into(),
            OpBreakdown {
                rounds: 30,
                wall_s: 2.4,
                worker_compute_critical_s: 0.18,
                net_rtt_transfer_s: 2.16, // 50ms RTT + 22ms transfer
                bytes_up: 8_000_000,
                bytes_down: 58_000_000,
            },
        );
        let (base_gb, marg_gb) = decompose_pass_fixed_and_marginal(&gigabit, 4.3, 1.0, 21);
        assert!(
            base_gb > 2.8 && base_gb < 3.6,
            "expected ~3.3s RTT base on gigabit WAN, got {base_gb:.2}s"
        );
        assert!(
            marg_gb < 0.08,
            "expected low marginal cost on gigabit WAN, got {marg_gb:.3}s/tok"
        );
        let k_gb = crate::spec::adaptive_k_optimal(0.009, base_gb, marg_gb, 0.90, 24);
        assert!(k_gb >= 12, "expected wide k >= 12 on gigabit WAN, got {k_gb}");

        // Case 3: Noisy 1-round lm_head outlier must not corrupt multi-round RTT decomposition.
        let mut with_lm_head = residential.clone();
        with_lm_head.by_op.insert(
            "lm_head".into(),
            OpBreakdown {
                rounds: 1,
                wall_s: 3.5,
                worker_compute_critical_s: 0.05,
                net_rtt_transfer_s: 3.4,
                bytes_up: 50_000,
                bytes_down: 5_300_000,
            },
        );
        let (base_lm, marg_lm) = decompose_pass_fixed_and_marginal(&with_lm_head, 27.2, 1.0, 21);
        assert!(
            (base_lm - base_res).abs() < 1e-6 && (marg_lm - marg_res).abs() < 1e-6,
            "1-round lm_head outlier should be ignored when multi-round ops exist"
        );
    }

    #[test]
    fn verifier_auth_token_and_non_loopback_policy() {
        assert!(ct_eq_str("secret-token-123", "secret-token-123"));
        assert!(!ct_eq_str("secret-token-123", "secret-token-124"));
        assert!(!ct_eq_str("secret-token-123", "secret-token-12"));
        let loopback: std::net::SocketAddr = "127.0.0.1:9090".parse().unwrap();
        let any: std::net::SocketAddr = "0.0.0.0:9090".parse().unwrap();
        assert!(validate_verifier_bind(loopback, None).is_ok());
        assert!(validate_verifier_bind(any, None).is_err());
        assert!(validate_verifier_bind(any, Some("")).is_err());
        assert!(validate_verifier_bind(any, Some("tok")).is_ok());
    }
}

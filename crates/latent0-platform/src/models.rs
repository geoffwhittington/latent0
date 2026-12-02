//! Unified model catalog, durable registration jobs, enable/disable/remove lifecycle,
//! active-job artifact protection, and registry Range-request streaming helpers (Sections 12–15).

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use uuid::Uuid;

/// Lifecycle state of a model in a registry / pool (Section 12).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelLifecycleState {
    Listed,
    NotPrepared,
    Preparing,
    Registered,
    Enabled,
    Disabled,
    Available,
    Failed,
}

/// Complete catalog entry exposed to hosted website, local UI, CLI, and desktop (Section 12).
/// Single source of truth built from `models.json` + local/hosted registry state.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelCatalogEntry {
    pub model_id: String,
    pub key: String,
    pub display_name: String,
    pub architecture: String,
    pub parameter_count: String,
    pub quantization: String,
    pub context_length: u64,
    pub capabilities: Vec<String>,
    pub download_size_bytes: u64,
    pub storage_required_bytes: u64,
    pub min_worker_memory_bytes: u64,
    pub recommended_parties: u32,
    pub recommended_pieces: u32,
    pub public_available: bool,
    pub pool_available: bool,
    pub local_available: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pricing_milli_credits: Option<ModelPricing>,
    pub state: ModelLifecycleState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_digest: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
    /// Separate publication flag: registering/enabling locally NEVER auto-publishes to public!
    #[serde(default)]
    pub published_public: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelPricing {
    pub prompt_milli_credits_per_token: i64,
    pub completion_milli_credits_per_token: i64,
    /// Own-worker inference always costs 0 network credits.
    pub own_worker_credits: i64,
}

/// Durable model preparation / registration job (Section 13 & 15).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelRegistrationJob {
    pub id: Uuid,
    pub model_id: String,
    pub pool_id: Option<Uuid>,
    pub registry_dir: String,
    pub state: ModelJobState,
    pub progress_percent: u8,
    pub stage: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_digest: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub enable_after_register: bool,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelJobState {
    Queued,
    Downloading,
    Converting,
    Validating,
    Publishing,
    Completed,
    Failed,
}

/// Default registry directory respecting `LATENT0_REGISTRY_DIR`, then OS defaults.
pub fn resolve_registry_dir(explicit: Option<&Path>) -> PathBuf {
    if let Some(p) = explicit {
        return p.to_path_buf();
    }
    if let Ok(env_dir) = std::env::var("LATENT0_REGISTRY_DIR") {
        if !env_dir.trim().is_empty() {
            return PathBuf::from(env_dir);
        }
    }
    let cwd_reg = PathBuf::from(".latent0-registry");
    if cwd_reg.join("aliases.json").is_file() {
        return cwd_reg;
    }
    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME") {
        return PathBuf::from(xdg).join("latent0").join("models");
    }
    if let Some(home) = std::env::var_os("HOME") {
        return PathBuf::from(home).join(".local").join("share").join("latent0").join("models");
    }
    cwd_reg
}

/// Inspect `aliases.json` in `registry_dir` to find registered model digests.
/// Only completed atomic publications appear in `aliases.json` (incomplete artifacts are never exposed).
pub fn registered_aliases(registry_dir: &Path) -> BTreeMap<String, String> {
    let Ok(bytes) = std::fs::read(registry_dir.join("aliases.json")) else {
        return BTreeMap::new();
    };
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return BTreeMap::new();
    };
    let mut out = BTreeMap::new();
    if let Some(obj) = val.as_object() {
        for (k, v) in obj {
            if let Some(dig) = v.as_str() {
                let model = k.split('#').next().unwrap_or(k).to_owned();
                out.entry(model).or_insert_with(|| dig.to_owned());
            }
        }
    }
    out
}

/// Infer human-readable parameter count string from key/hf_id.
fn infer_param_count(key: &str, hf_id: &str) -> String {
    let s = format!("{key} {hf_id}").to_ascii_lowercase();
    if s.contains("glm-4.5-air") {
        return "106B (12B active)".into();
    }
    if s.contains("qwen3-30b-a3b") {
        return "30B (3B active)".into();
    }
    for tag in ["106b", "72b", "32b", "30b", "14b", "8b", "7b", "3b", "1.7b", "1.5b", "0.5b", "360m", "256m", "135m"] {
        if s.contains(tag) {
            return tag.to_ascii_uppercase();
        }
    }
    "Unknown".into()
}

/// Load the shared catalog from `models.json` and overlay local/pool/public availability & jobs.
pub fn build_catalog(
    models_json_path: Option<&Path>,
    registry_dir: &Path,
    enabled_models: &BTreeSet<String>,
    disabled_models: &BTreeSet<String>,
    published_public_models: &BTreeSet<String>,
    jobs: &[ModelRegistrationJob],
) -> Vec<ModelCatalogEntry> {
    let aliases = registered_aliases(registry_dir);
    let raw_bytes = models_json_path
        .and_then(|p| std::fs::read(p).ok())
        .or_else(|| std::fs::read("models.json").ok())
        .or_else(|| {
            std::env::var("LATENT0_MODELS_CATALOG")
                .ok()
                .and_then(|p| std::fs::read(p).ok())
        });

    let mut entries: Vec<ModelCatalogEntry> = Vec::new();
    let mut seen_ids: BTreeSet<String> = BTreeSet::new();

    if let Some(bytes) = raw_bytes {
        if let Ok(doc) = serde_json::from_slice::<serde_json::Value>(&bytes) {
            if let Some(arr) = doc["models"].as_array() {
                for m in arr {
                    let hf_id = m["hf_id"].as_str().unwrap_or_default().to_owned();
                    let key = m["key"].as_str().unwrap_or_default().to_owned();
                    if hf_id.is_empty() {
                        continue;
                    }
                    seen_ids.insert(hf_id.clone());
                    let display_name = m["friendly_name"].as_str().unwrap_or(&hf_id).to_owned();
                    let architecture = m["architecture"].as_str().unwrap_or("llama").to_owned();
                    let ctx = m["kernel"]["context_length"].as_u64().unwrap_or(8192);
                    let quant = if m["kernel"]["mode"].as_str().is_some_and(|mode| mode.contains("q4")) {
                        "int4-q4".to_owned()
                    } else if m["kernel"]["i32_weights"].as_bool().unwrap_or(false) {
                        "int20-exact".to_owned()
                    } else {
                        "int16-exact".to_owned()
                    };
                    let mut caps = Vec::new();
                    if m["capabilities"]["text"].as_bool().unwrap_or(true) {
                        caps.push("text".into());
                    }
                    if m["capabilities"]["vision"].as_bool().unwrap_or(false) {
                        caps.push("vision".into());
                    }
                    if m["capabilities"]["moe"].as_bool().unwrap_or(false) {
                        caps.push("moe".into());
                    }
                    if m["capabilities"]["verified"].as_bool().unwrap_or(true) {
                        caps.push("verified".into());
                    }
                    let est = &m["scheduler_estimates"];
                    let min_mem_mib = est["min_worker_mem_mib"].as_u64().unwrap_or(1024);
                    let per_layer_mib = est["weight_bytes_per_layer_mib"].as_f64().unwrap_or(16.0);
                    let rec_pieces = est["recommended_pieces"].as_u64().unwrap_or(1) as u32;
                    let rec_parties = est["recommended_parties"].as_u64().unwrap_or(3) as u32;
                    let est_bytes = (per_layer_mib * 32.0 * 1024.0 * 1024.0) as u64;

                    let digest = aliases.get(&hf_id).cloned();
                    let local_registered = digest.is_some();
                    let active_job = jobs.iter().rev().find(|j| j.model_id == hf_id);
                    let is_enabled = enabled_models.contains(&hf_id) || enabled_models.contains(&key);
                    let is_disabled = disabled_models.contains(&hf_id) || disabled_models.contains(&key);
                    // Only advertise models that are actually registered in `aliases.json` (when a
                    // registry index is present), or explicitly enabled/preparing by the user.
                    if !aliases.is_empty() && !local_registered && !is_enabled && active_job.is_none() {
                        continue;
                    }
                    let is_pub = local_registered
                        && (published_public_models.contains(&hf_id)
                            || matches!(m["status"].as_str(), Some("stable" | "beta")));

                    let state = if let Some(job) = active_job {
                        match job.state {
                            ModelJobState::Queued
                            | ModelJobState::Downloading
                            | ModelJobState::Converting
                            | ModelJobState::Validating
                            | ModelJobState::Publishing => ModelLifecycleState::Preparing,
                            ModelJobState::Failed if !local_registered => ModelLifecycleState::Failed,
                            _ => derive_state(local_registered, is_enabled, is_disabled),
                        }
                    } else {
                        derive_state(local_registered, is_enabled, is_disabled)
                    };

                    let (pm, cm) = model_price_milli(&hf_id);
                    entries.push(ModelCatalogEntry {
                        model_id: hf_id.clone(),
                        key: key.clone(),
                        display_name,
                        architecture,
                        parameter_count: infer_param_count(&key, &hf_id),
                        quantization: quant,
                        context_length: ctx,
                        capabilities: caps,
                        download_size_bytes: est_bytes,
                        storage_required_bytes: est_bytes.saturating_mul(2),
                        min_worker_memory_bytes: min_mem_mib << 20,
                        recommended_parties: rec_parties,
                        recommended_pieces: rec_pieces,
                        public_available: is_pub,
                        pool_available: is_enabled && local_registered,
                        local_available: local_registered,
                        pricing_milli_credits: Some(ModelPricing {
                            prompt_milli_credits_per_token: pm,
                            completion_milli_credits_per_token: cm,
                            own_worker_credits: 0,
                        }),
                        state,
                        manifest_digest: digest,
                        last_error: active_job.and_then(|j| j.error.clone()),
                        published_public: published_public_models.contains(&hf_id),
                    });
                }
            }
        }
    }

    // Include any custom locally-registered models not in models.json
    for (model_id, digest) in &aliases {
        if seen_ids.contains(model_id) {
            continue;
        }
        let is_enabled = enabled_models.contains(model_id);
        let is_disabled = disabled_models.contains(model_id);
        let (pm, cm) = model_price_milli(model_id);
        entries.push(ModelCatalogEntry {
            model_id: model_id.clone(),
            key: model_id.to_ascii_lowercase().replace('/', "-"),
            display_name: model_id.clone(),
            architecture: "custom".into(),
            parameter_count: infer_param_count(model_id, model_id),
            quantization: "int16-exact".into(),
            context_length: 8192,
            capabilities: vec!["text".into(), "verified".into()],
            download_size_bytes: 0,
            storage_required_bytes: 0,
            min_worker_memory_bytes: 1024 << 20,
            recommended_parties: 3,
            recommended_pieces: 1,
            public_available: published_public_models.contains(model_id),
            pool_available: is_enabled,
            local_available: true,
            pricing_milli_credits: Some(ModelPricing {
                prompt_milli_credits_per_token: pm,
                completion_milli_credits_per_token: cm,
                own_worker_credits: 0,
            }),
            state: derive_state(true, is_enabled, is_disabled),
            manifest_digest: Some(digest.clone()),
            last_error: None,
            published_public: published_public_models.contains(model_id),
        });
    }

    entries
}

fn derive_state(registered: bool, enabled: bool, disabled: bool) -> ModelLifecycleState {
    if registered && enabled && !disabled {
        ModelLifecycleState::Available
    } else if registered && disabled {
        ModelLifecycleState::Disabled
    } else if registered {
        ModelLifecycleState::Registered
    } else if enabled {
        ModelLifecycleState::Enabled
    } else {
        ModelLifecycleState::NotPrepared
    }
}

pub fn model_price_milli(model: &str) -> (i64, i64) {
    let m = model.to_ascii_lowercase();
    let has = |tags: &[&str]| tags.iter().any(|t| m.contains(t));
    if has(&["135m", "360m"]) {
        (50, 200)
    } else if has(&["0.5b", "500m", "256m"]) {
        (100, 400)
    } else if has(&["1.5b", "1.7b"]) {
        (250, 1000)
    } else if has(&["3b"]) {
        (500, 2000)
    } else {
        (1000, 4000)
    }
}

/// Check if a model artifact may safely be removed (refuses if active jobs reference it).
pub fn ensure_removable(model_id: &str, active_job_models: &BTreeSet<String>) -> Result<(), String> {
    if active_job_models.contains(model_id) {
        return Err(format!(
            "cannot remove model '{model_id}': artifacts are in use by an active inference or preparation job"
        ));
    }
    Ok(())
}

/// Safe path resolution for serving registry artifacts (prevents path traversal).
pub fn safe_registry_artifact_path(registry_dir: &Path, rel_path: &str) -> Option<PathBuf> {
    let clean = rel_path.trim_start_matches('/');
    if clean.is_empty() || clean.contains("..") || clean.contains('\\') || clean.starts_with('/') {
        return None;
    }
    let mut candidate = registry_dir.to_path_buf();
    for seg in clean.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return None;
        }
        candidate.push(seg);
    }
    Some(candidate)
}

/// Parse an HTTP `Range: bytes=START-END` header against `file_len` (inclusive bounds).
pub fn parse_byte_range(header: &str, file_len: u64) -> Option<(u64, u64)> {
    if file_len == 0 {
        return None;
    }
    let spec = header.trim().strip_prefix("bytes=")?;
    if spec.contains(',') {
        return None; // multi-range not needed
    }
    let (start_s, end_s) = spec.split_once('-')?;
    if start_s.is_empty() {
        let suffix: u64 = end_s.parse().ok()?;
        if suffix == 0 {
            return None;
        }
        let start = file_len.saturating_sub(suffix);
        Some((start, file_len - 1))
    } else {
        let start: u64 = start_s.parse().ok()?;
        if start >= file_len {
            return None;
        }
        let end = if end_s.is_empty() {
            file_len - 1
        } else {
            end_s.parse::<u64>().ok()?.min(file_len - 1)
        };
        if end < start {
            return None;
        }
        Some((start, end))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_range_parsing_and_path_traversal_guard() {
        assert_eq!(parse_byte_range("bytes=0-99", 1000), Some((0, 99)));
        assert_eq!(parse_byte_range("bytes=500-", 1000), Some((500, 999)));
        assert_eq!(parse_byte_range("bytes=-100", 1000), Some((900, 999)));
        assert_eq!(parse_byte_range("bytes=1000-1005", 1000), None);
        assert_eq!(parse_byte_range("bytes=50-10", 1000), None);

        let reg = Path::new("/srv/models");
        assert_eq!(
            safe_registry_artifact_path(reg, "manifests/abc.json"),
            Some(PathBuf::from("/srv/models/manifests/abc.json"))
        );
        assert_eq!(safe_registry_artifact_path(reg, "../etc/passwd"), None);
        assert_eq!(safe_registry_artifact_path(reg, "shards/../../secret"), None);
    }

    #[test]
    fn active_job_protects_artifacts_from_removal() {
        let active = BTreeSet::from(["HuggingFaceTB/SmolLM2-135M-Instruct".into()]);
        assert!(ensure_removable("HuggingFaceTB/SmolLM2-135M-Instruct", &active).is_err());
        assert!(ensure_removable("Qwen/Qwen2.5-7B-Instruct", &active).is_ok());
    }
}

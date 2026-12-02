//! Latent0 Phases 6–8: Universal Compiled AI Execution Platform.
//!
//! Unifies:
//! - Versioned `ExecutionGraph` IR (`ir`) with HF/ONNX import and strict security non-downgrade
//! - Signed `UniversalArtifactV3` (`L0ART003`) format (`artifact_v3`)
//! - Encrypted API-boundary media storage & async jobs (`media_jobs`)
//! - Real multimodal compiled executors (`embeddings`, `vlm`, `image_gen`, `audio`, `video`)
//! - Real Laya System One decision models & TypeSafe-compatible API
//! - Virtual models, progressive adaptive inference, and unified HTTP gateway

pub mod artifact_v3;
pub mod audio;
pub mod embeddings;
pub mod http_platform;
pub mod image_gen;
pub mod ir;
pub mod laya;
pub mod media_jobs;
pub mod phase11_compiler_discovery;
pub mod phase12_commercial;
pub mod phase13_hw_adaptive_sim;
pub mod phase16_complete_fhe;
pub mod phase19_network_scheduler;
pub mod phase9_crypto_friendly;
pub mod scheduler;
pub mod video;
pub mod virtual_models;
pub mod vlm;

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

/// Locate a cached model directory under `~/.cache/latent0-models/<org>--<model>`
/// or HuggingFace cache `~/.cache/huggingface/hub/models--<org>--<model>/snapshots/<rev>`.
pub fn resolve_model_dir(hf_id: &str) -> Result<PathBuf> {
    let home = std::env::var("HOME").context("HOME env var not set")?;
    let slug = hf_id.replace('/', "--");
    let direct = Path::new(&home).join(".cache/latent0-models").join(&slug);
    if direct.exists() {
        return Ok(direct);
    }
    let hf_snaps = Path::new(&home)
        .join(".cache/huggingface/hub")
        .join(format!("models--{slug}"))
        .join("snapshots");
    if hf_snaps.exists() {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(&hf_snaps)?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.is_dir())
            .collect();
        entries.sort();
        if let Some(p) = entries.pop() {
            return Ok(p);
        }
    }
    anyhow::bail!(
        "model '{}' not found in ~/.cache/latent0-models/{} or ~/.cache/huggingface/hub",
        hf_id,
        slug
    )
}

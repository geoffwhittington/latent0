//! §15 Content-Addressed Persistent Compilation & Experiment Cache (`artifacts/compile_cache.json`).
//!
//! Keys compiled artifacts by `(model_sha256, hw_isa, calib_hash, profile)` so repeated
//! compilations avoid redundant Hessian/GPTQ passes and track compile-time vs runtime-gain metrics.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompileCacheEntry {
    pub cache_key: String,
    pub model_id: String,
    pub model_sha256: String,
    pub hw_isa: String,
    pub calib_hash: String,
    pub profile: String,
    pub output_path: String,
    pub package_sha256: String,
    pub package_bytes: usize,
    pub compile_time_s: f64,
    pub backend_counts: BTreeMap<String, usize>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CompileCache {
    pub entries: BTreeMap<String, CompileCacheEntry>,
}

impl CompileCache {
    pub fn make_key(model_sha256: &str, hw_isa: &str, calib_hash: &str, profile: &str) -> String {
        let mut h = Sha256::new();
        h.update(model_sha256.as_bytes());
        h.update(b"|");
        h.update(hw_isa.as_bytes());
        h.update(b"|");
        h.update(calib_hash.as_bytes());
        h.update(b"|");
        h.update(profile.as_bytes());
        crate::weights::hex_digest(h.finalize())
    }

    pub fn load(path: &Path) -> Self {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p)?;
        }
        std::fs::write(path, serde_json::to_string_pretty(self)?)?;
        Ok(())
    }

    pub fn lookup(&self, key: &str) -> Option<&CompileCacheEntry> {
        self.entries.get(key)
    }

    pub fn insert(&mut self, entry: CompileCacheEntry) {
        self.entries.insert(entry.cache_key.clone(), entry);
    }
}

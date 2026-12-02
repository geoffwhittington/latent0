//! Pluggable persistence for the coordinator's worker registry.
//!
//! The registry is small (one record per worker) and every instance owns a deterministic
//! subset of worker ids, so a per-instance store is enough for correctness: the cluster
//! layer replicates registrations to peers and pulls a missing record on demand
//! (`cluster.rs`). The default store is an atomically replaced JSON file.

use crate::WorkerRecord;
use anyhow::Context;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub type Registry = BTreeMap<String, WorkerRecord>;

/// Loads and saves the full registry snapshot. Implementations must make `save` atomic:
/// after a crash, `load` returns either the old or the new snapshot, never a mix.
pub trait RegistryStore: Send + Sync {
    fn load(&self) -> anyhow::Result<Registry>;
    fn save(&self, workers: &Registry) -> anyhow::Result<()>;
}

/// Default store: one JSON file, written to a temporary file, fsynced, then renamed.
pub struct JsonFileStore {
    path: PathBuf,
}

impl JsonFileStore {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }
}

impl RegistryStore for JsonFileStore {
    fn load(&self) -> anyhow::Result<Registry> {
        load_workers(&self.path)
    }

    fn save(&self, workers: &Registry) -> anyhow::Result<()> {
        persist_workers(&self.path, workers)
    }
}

/// In-memory store (tests, or deployments that accept losing the registry on restart).
#[derive(Default)]
#[cfg_attr(not(test), allow(dead_code))]
pub struct MemoryStore {
    snapshot: std::sync::Mutex<Registry>,
}

impl RegistryStore for MemoryStore {
    fn load(&self) -> anyhow::Result<Registry> {
        Ok(self.snapshot.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }

    fn save(&self, workers: &Registry) -> anyhow::Result<()> {
        *self.snapshot.lock().unwrap_or_else(|e| e.into_inner()) = workers.clone();
        Ok(())
    }
}

pub fn load_workers(path: &Path) -> anyhow::Result<Registry> {
    if !path.exists() {
        return Ok(BTreeMap::new());
    }
    let bytes = std::fs::read(path)?;
    let mut workers: Registry = serde_json::from_slice(&bytes)
        .with_context(|| format!("parse coordinator state {}", path.display()))?;
    // A persisted process/relay state is stale after a coordinator restart.
    for worker in workers.values_mut() {
        crate::reset_transient(worker);
    }
    Ok(workers)
}

pub fn persist_workers(path: &Path, workers: &Registry) -> anyhow::Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    let temporary = path.with_extension(format!("json.{}.tmp", std::process::id()));
    let bytes = serde_json::to_vec_pretty(workers)?;
    {
        use std::io::Write;
        let mut file = std::fs::File::create(&temporary)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
    }
    std::fs::rename(&temporary, path)?;
    Ok(())
}

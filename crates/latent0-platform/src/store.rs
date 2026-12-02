//! Persistent local/standalone store for `latent0` / `latent0 serve` and desktop mode.
//!
//! Uses the exact same domain models (`pools`, `routing`, `enrollment`, `credits`, `models`,
//! `stats`) as the hosted PostgreSQL API, with atomic JSON persistence on disk.

use crate::credits::{CreditLedgerEngine, LedgerKind, PoolLedgerEntry};
use crate::enrollment::{ContributionPolicy, WorkerResourceLedger};
use crate::models::{ModelJobState, ModelRegistrationJob, resolve_registry_dir};
use crate::pools::{
    AuditEntry, AuthSubject, Permission, PermissionGrant, Pool, PoolKind, PoolMember, PoolRole,
    WorkerDisclosurePolicy, WorkerPoolAuthorization, normalize_slug, personal_pool_for,
};
use crate::stats::{CoarseWorkerState, PhysicalWorkerTelemetry, ScopeActivityCounters, TelemetryHistoryPoint};
use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use uuid::Uuid;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LocalUser {
    pub id: Uuid,
    pub display_name: String,
    pub email: Option<String>,
    pub personal_pool_id: Uuid,
    pub created_at: DateTime<Utc>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LocalApiToken {
    pub id: Uuid,
    pub user_id: Uuid,
    pub pool_id: Uuid,
    pub label: String,
    pub token_sha256: String,
    pub scopes: BTreeSet<String>,
    #[serde(default)]
    pub allowed_models: BTreeSet<String>,
    pub created_at: DateTime<Utc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revoked_at: Option<DateTime<Utc>>,
}

/// Scoped contribution token for authorizing external workers to join a private pool
/// (where `allow_public_contributions` is false). Never grants inference or credit spending.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PoolContributionToken {
    pub id: Uuid,
    pub pool_id: Uuid,
    pub label: String,
    pub token_sha256: String,
    pub created_by: Uuid,
    pub created_at: DateTime<Utc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revoked_at: Option<DateTime<Utc>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EnrolledWorkerRecord {
    pub worker_id: String,
    pub display_name: String,
    pub owner_user_id: Uuid,
    pub home_pool_id: Uuid,
    pub public_key: String,
    pub credential_sha256: String,
    pub endpoint_url: String,
    pub operator_domain: String,
    pub region: Option<String>,
    pub max_threads: u32,
    pub max_memory_bytes: u64,
    pub max_disk_bytes: u64,
    pub gpu_name: Option<String>,
    pub gpu_memory_bytes: u64,
    pub contribution_policy: ContributionPolicy,
    pub pool_authorizations: Vec<WorkerPoolAuthorization>,
    pub online: bool,
    pub state: CoarseWorkerState,
    pub models_ready: Vec<String>,
    pub active_jobs: u32,
    pub completed_jobs: u64,
    pub credits_earned: i64,
    pub last_heartbeat_at: DateTime<Utc>,
    pub created_at: DateTime<Utc>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlatformSnapshot {
    pub schema_version: u32,
    pub setup_completed: bool,
    pub registry_dir: String,
    pub users: BTreeMap<Uuid, LocalUser>,
    pub pools: BTreeMap<Uuid, Pool>,
    pub memberships: Vec<PoolMember>,
    pub grants: Vec<PermissionGrant>,
    pub tokens: Vec<LocalApiToken>,
    #[serde(default)]
    pub pool_contribution_tokens: Vec<PoolContributionToken>,
    #[serde(default)]
    pub pool_contribution_keys: BTreeMap<Uuid, String>,
    pub workers: BTreeMap<String, EnrolledWorkerRecord>,
    pub worker_ledgers: BTreeMap<String, WorkerResourceLedger>,
    pub credits: CreditLedgerEngine,
    pub model_jobs: Vec<ModelRegistrationJob>,
    pub enabled_models: BTreeSet<String>,
    pub disabled_models: BTreeSet<String>,
    pub published_public_models: BTreeSet<String>,
    pub active_job_models: BTreeSet<String>,
    pub audit_log: Vec<AuditEntry>,
    pub pool_activity: BTreeMap<Uuid, ScopeActivityCounters>,
    pub public_activity: ScopeActivityCounters,
    pub pool_history: BTreeMap<Uuid, Vec<TelemetryHistoryPoint>>,
    pub public_history: Vec<TelemetryHistoryPoint>,
}

impl Default for PlatformSnapshot {
    fn default() -> Self {
        Self {
            schema_version: 1,
            setup_completed: false,
            registry_dir: resolve_registry_dir(None).display().to_string(),
            users: BTreeMap::new(),
            pools: BTreeMap::new(),
            memberships: Vec::new(),
            grants: Vec::new(),
            tokens: Vec::new(),
            pool_contribution_tokens: Vec::new(),
            pool_contribution_keys: BTreeMap::new(),
            workers: BTreeMap::new(),
            worker_ledgers: BTreeMap::new(),
            credits: CreditLedgerEngine::default(),
            model_jobs: Vec::new(),
            enabled_models: BTreeSet::new(),
            disabled_models: BTreeSet::new(),
            published_public_models: BTreeSet::new(),
            active_job_models: BTreeSet::new(),
            audit_log: Vec::new(),
            pool_activity: BTreeMap::new(),
            public_activity: ScopeActivityCounters::default(),
            pool_history: BTreeMap::new(),
            public_history: Vec::new(),
        }
    }
}

pub fn sha256_hex(secret: &str) -> String {
    let d = Sha256::digest(secret.as_bytes());
    d.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn generate_token(prefix: &str) -> String {
    use rand::RngCore;
    let mut b = [0u8; 24];
    rand::thread_rng().fill_bytes(&mut b);
    let hex: String = b.iter().map(|x| format!("{x:02x}")).collect();
    format!("l0_{prefix}_{hex}")
}

/// Persistent local store wrapper with atomic save.
pub struct PlatformStore {
    pub path: PathBuf,
    pub state: PlatformSnapshot,
}

impl PlatformStore {
    pub fn open(path: PathBuf, registry_dir_override: Option<&Path>) -> Result<Self> {
        let mut state = match std::fs::read(&path) {
            Ok(bytes) => serde_json::from_slice::<PlatformSnapshot>(&bytes)
                .with_context(|| format!("parse platform state {}", path.display()))?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => PlatformSnapshot::default(),
            Err(e) => return Err(e).with_context(|| format!("read {}", path.display())),
        };
        if let Some(reg) = registry_dir_override {
            state.registry_dir = reg.display().to_string();
        }
        let mut store = Self { path, state };
        // Ensure a default local owner & personal pool exist idempotently
        store.ensure_local_owner("Local Owner", None)?;
        Ok(store)
    }

    pub fn save(&self) -> Result<()> {
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
            }
        }
        let tmp = self.path.with_extension("json.tmp");
        let bytes = serde_json::to_vec_pretty(&self.state)?;
        std::fs::write(&tmp, &bytes)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
        }
        std::fs::rename(&tmp, &self.path)?;
        Ok(())
    }

    /// Idempotently ensure the local user and their personal pool exist.
    pub fn ensure_local_owner(&mut self, name: &str, email: Option<String>) -> Result<(Uuid, Uuid)> {
        if let Some(u) = self.state.users.values().next() {
            return Ok((u.id, u.personal_pool_id));
        }
        let user_id = Uuid::new_v4();
        let existing_slugs: BTreeSet<String> = self.state.pools.values().map(|p| p.slug.clone()).collect();
        let pool = personal_pool_for(user_id, Some("personal"), &existing_slugs);
        let pool_id = pool.id;
        let now = Utc::now();
        self.state.pools.insert(pool_id, pool);
        self.state.memberships.push(PoolMember {
            pool_id,
            user_id,
            role: PoolRole::Owner,
            extra_permissions: BTreeSet::new(),
            denied_permissions: BTreeSet::new(),
            joined_at: now,
            invited_by: None,
        });
        self.state.users.insert(
            user_id,
            LocalUser {
                id: user_id,
                display_name: name.to_owned(),
                email,
                personal_pool_id: pool_id,
                created_at: now,
            },
        );
        self.state.setup_completed = true;
        self.save()?;
        Ok((user_id, pool_id))
    }

    pub fn default_owner(&self) -> (Uuid, Uuid) {
        let u = self.state.users.values().next().expect("local owner initialized");
        (u.id, u.personal_pool_id)
    }

    pub fn subject_for(&self, user_id: Uuid) -> AuthSubject {
        let mut member_pools = BTreeMap::new();
        let mut member_pool_slugs = BTreeSet::new();
        for m in self.state.memberships.iter().filter(|m| m.user_id == user_id) {
            member_pools.insert(m.pool_id, m.role);
            if let Some(p) = self.state.pools.get(&m.pool_id) {
                member_pool_slugs.insert(p.slug.clone());
            }
        }
        AuthSubject {
            user_id,
            service_account_id: None,
            member_pools,
            member_pool_slugs,
        }
    }

    pub fn pool_by_slug(&self, slug: &str) -> Option<&Pool> {
        self.state.pools.values().find(|p| p.slug == slug)
    }

    pub fn create_pool(
        &mut self,
        owner_user_id: Uuid,
        name: &str,
        slug: Option<&str>,
        description: &str,
        kind: PoolKind,
        allow_public_contributions: bool,
    ) -> Result<Pool> {
        let desired_slug = normalize_slug(slug.unwrap_or(name))?;
        anyhow::ensure!(
            !self.state.pools.values().any(|p| p.slug == desired_slug),
            "pool slug '{desired_slug}' is already in use"
        );
        let now = Utc::now();
        let mut pool = Pool {
            id: Uuid::new_v4(),
            slug: desired_slug,
            name: name.trim().to_owned(),
            description: description.trim().to_owned(),
            kind,
            owner_user_id,
            contribution_policy: Default::default(),
            model_policy: Default::default(),
            security_policy: Default::default(),
            routing_policy: Default::default(),
            network_restrictions: Default::default(),
            created_at: now,
            updated_at: now,
        };
        pool.contribution_policy.allow_public_contributions = allow_public_contributions;
        let pool_id = pool.id;
        self.state.pools.insert(pool_id, pool.clone());
        self.state.memberships.push(PoolMember {
            pool_id,
            user_id: owner_user_id,
            role: PoolRole::Owner,
            extra_permissions: BTreeSet::new(),
            denied_permissions: BTreeSet::new(),
            joined_at: now,
            invited_by: None,
        });
        self.record_audit(pool_id, Some(owner_user_id), "pool.created", serde_json::json!({"slug": pool.slug, "kind": pool.kind}));
        let _ = self.ensure_pool_contribution_key(pool_id, owner_user_id)?;
        Ok(pool)
    }

    pub fn ensure_pool_contribution_key(&mut self, pool_id: Uuid, actor: Uuid) -> Result<String> {
        if let Some(existing) = self.state.pool_contribution_keys.get(&pool_id) {
            if !existing.trim().is_empty() {
                return Ok(existing.clone());
            }
        }
        let (_, raw) = self.create_pool_contribution_token(pool_id, actor, "Pool contribution key", None)?;
        self.state.pool_contribution_keys.insert(pool_id, raw.clone());
        self.save()?;
        Ok(raw)
    }

    pub fn rotate_pool_contribution_key(&mut self, pool_id: Uuid, actor: Uuid) -> Result<String> {
        let now = Utc::now();
        for t in self.state.pool_contribution_tokens.iter_mut() {
            if t.pool_id == pool_id && t.revoked_at.is_none() {
                t.revoked_at = Some(now);
            }
        }
        let (_, raw) = self.create_pool_contribution_token(pool_id, actor, "Pool contribution key", None)?;
        self.state.pool_contribution_keys.insert(pool_id, raw.clone());
        self.record_audit(pool_id, Some(actor), "pool.contribution_key_rotated", serde_json::json!({}));
        self.save()?;
        Ok(raw)
    }

    pub fn create_token(
        &mut self,
        user_id: Uuid,
        pool_id: Uuid,
        label: &str,
        scopes: BTreeSet<String>,
        allowed_models: BTreeSet<String>,
    ) -> Result<(LocalApiToken, String)> {
        let raw = generate_token("api");
        let tok = LocalApiToken {
            id: Uuid::new_v4(),
            user_id,
            pool_id,
            label: label.trim().to_owned(),
            token_sha256: sha256_hex(&raw),
            scopes,
            allowed_models,
            created_at: Utc::now(),
            revoked_at: None,
        };
        self.state.tokens.push(tok.clone());
        self.record_audit(pool_id, Some(user_id), "token.created", serde_json::json!({"token_id": tok.id, "label": tok.label}));
        self.save()?;
        Ok((tok, raw))
    }

    pub fn authenticate_token(&self, raw_token: &str) -> Option<&LocalApiToken> {
        let h = sha256_hex(raw_token);
        self.state
            .tokens
            .iter()
            .find(|t| t.revoked_at.is_none() && t.token_sha256 == h)
    }

    pub fn create_pool_contribution_token(
        &mut self,
        pool_id: Uuid,
        created_by: Uuid,
        label: &str,
        expires_at: Option<DateTime<Utc>>,
    ) -> Result<(PoolContributionToken, String)> {
        let raw = generate_token("pcontrib");
        let tok = PoolContributionToken {
            id: Uuid::new_v4(),
            pool_id,
            label: label.trim().to_owned(),
            token_sha256: sha256_hex(&raw),
            created_by,
            created_at: Utc::now(),
            expires_at,
            revoked_at: None,
        };
        self.state.pool_contribution_tokens.push(tok.clone());
        self.record_audit(
            pool_id,
            Some(created_by),
            "pool.contribution_token_created",
            serde_json::json!({"token_id": tok.id, "label": tok.label}),
        );
        self.save()?;
        Ok((tok, raw))
    }

    pub fn revoke_pool_contribution_token(
        &mut self,
        pool_id: Uuid,
        actor: Uuid,
        token_id: Uuid,
    ) -> Result<bool> {
        if let Some(t) = self
            .state
            .pool_contribution_tokens
            .iter_mut()
            .find(|t| t.id == token_id && t.pool_id == pool_id && t.revoked_at.is_none())
        {
            t.revoked_at = Some(Utc::now());
            self.record_audit(
                pool_id,
                Some(actor),
                "pool.contribution_token_revoked",
                serde_json::json!({"token_id": token_id}),
            );
            self.save()?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Strictly validate that `raw_token` is an active, non-revoked, non-expired contribution
    /// token belonging specifically to `pool_id`.
    pub fn verify_pool_contribution_token(
        &self,
        pool_id: Uuid,
        raw_token: &str,
        now: DateTime<Utc>,
    ) -> bool {
        let h = sha256_hex(raw_token.trim());
        self.state.pool_contribution_tokens.iter().any(|t| {
            t.pool_id == pool_id
                && t.revoked_at.is_none()
                && t.expires_at.is_none_or(|exp| exp > now)
                && t.token_sha256 == h
        })
    }

    /// Resolve a pool directly from an active contribution key (`l0_pcontrib_*`) without needing
    /// the caller to repeat the pool slug.
    pub fn find_pool_by_contribution_token(
        &self,
        raw_token: &str,
        now: DateTime<Utc>,
    ) -> Option<&Pool> {
        let h = sha256_hex(raw_token.trim());
        let tok = self.state.pool_contribution_tokens.iter().find(|t| {
            t.revoked_at.is_none()
                && t.expires_at.is_none_or(|exp| exp > now)
                && t.token_sha256 == h
        })?;
        self.state.pools.get(&tok.pool_id)
    }

    pub fn record_audit(&mut self, pool_id: Uuid, actor: Option<Uuid>, action: &str, detail: serde_json::Value) {
        self.state.audit_log.push(AuditEntry {
            id: Uuid::new_v4(),
            pool_id,
            actor_user_id: actor,
            action: action.to_owned(),
            detail,
            created_at: Utc::now(),
        });
        if self.state.audit_log.len() > 2000 {
            let drain = self.state.audit_log.len() - 2000;
            self.state.audit_log.drain(0..drain);
        }
    }

    /// Build `PhysicalWorkerTelemetry` snapshots from all enrolled workers for the shared stats engine.
    pub fn worker_telemetry(&self) -> Vec<PhysicalWorkerTelemetry> {
        self.state
            .workers
            .values()
            .map(|w| {
                let home_slug = self
                    .state
                    .pools
                    .get(&w.home_pool_id)
                    .map(|p| p.slug.clone())
                    .unwrap_or_else(|| "personal".into());
                let mut assigned: BTreeSet<Uuid> = BTreeSet::from([w.home_pool_id]);
                let mut disc: BTreeMap<Uuid, WorkerDisclosurePolicy> = BTreeMap::new();
                for a in &w.pool_authorizations {
                    if a.enabled {
                        assigned.insert(a.target_pool_id);
                        disc.insert(a.target_pool_id, a.disclosure.clone());
                    }
                }
                let ledger = self.state.worker_ledgers.get(&w.worker_id);
                let total_slots = ledger.map_or(1, |l| l.total_slots as u32);
                let reserved_slots = ledger.map_or(w.active_jobs, |l| l.reserved_slots() as u32);
                let ram_used = ledger.map_or(0, |l| l.reserved_ram_bytes());
                PhysicalWorkerTelemetry {
                    worker_id: w.worker_id.clone(),
                    display_name: w.display_name.clone(),
                    owner_user_id: w.owner_user_id,
                    home_pool_id: w.home_pool_id,
                    home_pool_slug: home_slug,
                    assigned_pool_ids: assigned,
                    public_opted_in: w.contribution_policy.public_enabled,
                    online: w.online,
                    state: if !w.online {
                        CoarseWorkerState::Other
                    } else if w.active_jobs > 0 {
                        CoarseWorkerState::Busy
                    } else {
                        w.state
                    },
                    cpu_cores: w.max_threads,
                    cpu_utilization_pct: if w.active_jobs > 0 { 65.0 } else { 4.0 },
                    ram_used_bytes: ram_used,
                    ram_total_bytes: w.max_memory_bytes,
                    gpu_name: w.gpu_name.clone(),
                    gpu_memory_bytes: w.gpu_memory_bytes,
                    gpu_count: if w.gpu_name.is_some() { 1 } else { 0 },
                    gpu_unified: w
                        .gpu_name
                        .as_deref()
                        .is_some_and(|n| n.to_ascii_lowercase().contains("unified") || n.to_ascii_lowercase().contains("apple")),
                    disk_used_bytes: 0,
                    disk_total_bytes: w.max_disk_bytes,
                    models_ready: w.models_ready.clone(),
                    active_jobs: w.active_jobs,
                    total_slots,
                    reserved_slots,
                    current_work_summary: if w.active_jobs > 0 {
                        "Inference".into()
                    } else {
                        "Idle".into()
                    },
                    contribution_enabled: w.contribution_policy.enabled,
                    only_when_idle: w.contribution_policy.only_when_idle,
                    connection_health: if w.online { "healthy".into() } else { "offline".into() },
                    last_heartbeat_at: w.last_heartbeat_at,
                    avg_latency_ms: Some(1.2),
                    completed_jobs: w.completed_jobs,
                    credits_earned: w.credits_earned,
                    disclosure_by_pool: disc,
                }
            })
            .collect()
    }

    /// Create a durable model preparation job.
    pub fn queue_model_job(&mut self, model_id: &str, pool_id: Option<Uuid>, enable_after: bool) -> Result<ModelRegistrationJob> {
        let now = Utc::now();
        let job = ModelRegistrationJob {
            id: Uuid::new_v4(),
            model_id: model_id.to_owned(),
            pool_id,
            registry_dir: self.state.registry_dir.clone(),
            state: ModelJobState::Queued,
            progress_percent: 0,
            stage: "queued".into(),
            manifest_digest: None,
            error: None,
            enable_after_register: enable_after,
            created_at: now,
            updated_at: now,
        };
        self.state.model_jobs.push(job.clone());
        self.save()?;
        Ok(job)
    }

    pub fn grant_credits_idempotent(
        &mut self,
        pool_id: Uuid,
        amount: i64,
        kind: LedgerKind,
        idempotency_key: String,
        note: String,
    ) -> Result<bool> {
        let added = self
            .state
            .credits
            .append(PoolLedgerEntry {
                id: Uuid::new_v4(),
                pool_id,
                idempotency_key,
                kind,
                amount,
                actor_user_id: None,
                session_id: None,
                worker_id: None,
                note,
                created_at: Utc::now(),
            })
            .map_err(|e| anyhow::anyhow!(e))?;
        self.save()?;
        Ok(added)
    }

    pub fn add_permission_grant(&mut self, grant: PermissionGrant) -> Result<()> {
        let pool_id = grant.pool_id;
        let actor = Some(grant.granted_by);
        let detail = serde_json::json!({
            "grant_id": grant.id,
            "permissions": grant.permissions.iter().copied().collect::<Vec<Permission>>(),
        });
        self.state.grants.push(grant);
        self.record_audit(pool_id, actor, "pool.grant_created", detail);
        self.save()?;
        Ok(())
    }
}

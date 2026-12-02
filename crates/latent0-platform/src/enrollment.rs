//! Tokenless worker enrollment, idle-first contribution policy, and multi-pool
//! resource reservation accounting (prevents double-booking across pools).

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use uuid::Uuid;

/// Idle-first contribution policy configured by the worker owner (Section 10).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContributionPolicy {
    pub enabled: bool,
    /// Opt-in public network contribution (ALWAYS defaults to false!).
    pub public_enabled: bool,
    /// Only accept external work when local demand is idle.
    pub only_when_idle: bool,
    /// Maximum CPU percentage offered for external work (1..=100).
    pub max_cpu_percent: u8,
    /// Maximum RAM bytes offered for external work.
    pub max_ram_bytes: u64,
    /// Maximum disk cache bytes offered.
    pub max_disk_bytes: u64,
    /// Whether GPU contribution is enabled.
    pub gpu_enabled: bool,
    /// Action when local demand rises while external work is running.
    #[serde(default)]
    pub local_demand_action: LocalDemandAction,
    /// Target pool slugs the worker explicitly contributes to.
    #[serde(default)]
    pub target_pool_slugs: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LocalDemandAction {
    /// Stop accepting new external work and let active external rounds drain cleanly.
    Drain,
    /// Immediately preempt external work in favor of local demand.
    Preempt,
}

impl Default for LocalDemandAction {
    fn default() -> Self {
        Self::Drain
    }
}

impl Default for ContributionPolicy {
    fn default() -> Self {
        Self {
            enabled: false,
            public_enabled: false, // explicit opt-in required!
            only_when_idle: true,
            max_cpu_percent: 50,
            max_ram_bytes: 8 << 30,
            max_disk_bytes: 20 << 30,
            gpu_enabled: true,
            local_demand_action: LocalDemandAction::Drain,
            target_pool_slugs: Vec::new(),
        }
    }
}

/// Tokenless cryptographic worker enrollment request (Section 3 & 10).
/// Workers NEVER require an inference API token to enroll or contribute.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WorkerEnrollmentRequest {
    pub worker_id: String,
    pub display_name: String,
    /// Persistent Noise/Ed25519 public key (64 hex chars).
    pub public_key: String,
    /// Target pool slug (e.g. "open-source-project" or "public").
    pub target_pool_slug: String,
    /// Optional scoped enrollment token (required for private pools; NOT needed for open contribution pools).
    /// May be a single key or comma-separated list of `l0_pcontrib_*` pool contribution keys.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enrollment_token: Option<String>,
    /// Additional scoped pool contribution keys (`l0_pcontrib_*`) when enrolling one worker across multiple pools.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_enrollment_tokens: Vec<String>,
    /// Challenge-response signature proving possession of `public_key`.
    pub challenge_nonce: String,
    pub signature_hex: String,
    /// Advertised hardware limits.
    pub max_threads: u32,
    pub max_memory_bytes: u64,
    pub max_disk_bytes: u64,
    pub gpu_name: Option<String>,
    pub gpu_memory_bytes: u64,
    pub region: Option<String>,
    pub contribution_policy: ContributionPolicy,
}

/// Scoped worker credential returned after enrollment (separate from inference API tokens!).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WorkerEnrollmentReceipt {
    pub worker_id: String,
    pub pool_id: Uuid,
    pub pool_slug: String,
    /// Scoped worker credential prefix `l0_wrk_...` — ONLY permits worker heartbeats,
    /// relay tickets, and usage attestation; NEVER permits inference or credit spending.
    pub worker_credential: String,
    pub approved: bool,
    pub enrolled_at: DateTime<Utc>,
}

/// Deterministic proof binding `(worker_id, public_key, target_pool_slug, nonce)` for
/// local/test verification and enrollment challenge checks.
pub fn enrollment_proof_digest(worker_id: &str, public_key: &str, target_pool_slug: &str, nonce: &str) -> String {
    let mut h = Sha256::new();
    h.update(b"latent0-worker-enroll-v1:");
    h.update(worker_id.as_bytes());
    h.update(b":");
    h.update(public_key.as_bytes());
    h.update(b":");
    h.update(target_pool_slug.as_bytes());
    h.update(b":");
    h.update(nonce.as_bytes());
    let d = h.finalize();
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// Physical worker capacity tracker that prevents double-booking when one physical worker
/// contributes to multiple pools simultaneously (Section 10 & 22).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct WorkerResourceLedger {
    pub worker_id: String,
    pub total_slots: usize,
    pub total_ram_bytes: u64,
    pub local_active_slots: usize,
    /// Active reservations keyed by `reservation_id` (session/task ID).
    pub reservations: BTreeMap<Uuid, ResourceReservation>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceReservation {
    pub reservation_id: Uuid,
    pub pool_id: Uuid,
    pub slots: usize,
    pub ram_bytes: u64,
    pub is_local: bool,
    pub created_at: DateTime<Utc>,
}

impl WorkerResourceLedger {
    pub fn new(worker_id: impl Into<String>, total_slots: usize, total_ram_bytes: u64) -> Self {
        Self {
            worker_id: worker_id.into(),
            total_slots: total_slots.max(1),
            total_ram_bytes,
            local_active_slots: 0,
            reservations: BTreeMap::new(),
        }
    }

    pub fn reserved_slots(&self) -> usize {
        self.reservations.values().map(|r| r.slots).sum()
    }

    pub fn reserved_ram_bytes(&self) -> u64 {
        self.reservations.values().map(|r| r.ram_bytes).sum()
    }

    pub fn free_slots(&self) -> usize {
        self.total_slots.saturating_sub(self.reserved_slots())
    }

    pub fn free_ram_bytes(&self) -> u64 {
        self.total_ram_bytes.saturating_sub(self.reserved_ram_bytes())
    }

    /// Whether external work may be admitted right now under the worker's idle-first policy.
    pub fn can_accept_external(&self, policy: &ContributionPolicy, slots: usize, ram_bytes: u64) -> bool {
        if !policy.enabled {
            return false;
        }
        if policy.only_when_idle && self.local_active_slots > 0 {
            return false;
        }
        let external_ram_used: u64 = self.reservations.values().filter(|r| !r.is_local).map(|r| r.ram_bytes).sum();
        slots <= self.free_slots()
            && ram_bytes <= self.free_ram_bytes()
            && external_ram_used.saturating_add(ram_bytes) <= policy.max_ram_bytes
    }

    /// Atomically reserve capacity on this physical worker (prevents cross-pool double-booking).
    pub fn reserve(
        &mut self,
        policy: &ContributionPolicy,
        res: ResourceReservation,
    ) -> Result<(), String> {
        if self.reservations.contains_key(&res.reservation_id) {
            return Ok(()); // idempotent
        }
        if res.is_local {
            if res.slots > self.free_slots() || res.ram_bytes > self.free_ram_bytes() {
                return Err("insufficient physical worker capacity for local reservation".into());
            }
            self.local_active_slots += res.slots;
        } else if !self.can_accept_external(policy, res.slots, res.ram_bytes) {
            return Err("worker cannot accept external reservation (idle-first or resource limit)".into());
        }
        self.reservations.insert(res.reservation_id, res);
        Ok(())
    }

    /// Release a reservation (on completion, cancellation, or preemption).
    pub fn release(&mut self, reservation_id: Uuid) -> Option<ResourceReservation> {
        let removed = self.reservations.remove(&reservation_id)?;
        if removed.is_local {
            self.local_active_slots = self.local_active_slots.saturating_sub(removed.slots);
        }
        Some(removed)
    }

    /// When local demand arrives, return external reservations to preempt (if `Preempt`)
    /// or empty list (if `Drain`, where `can_accept_external` stops new external work).
    pub fn on_local_demand(&mut self, policy: &ContributionPolicy) -> Vec<ResourceReservation> {
        if policy.local_demand_action != LocalDemandAction::Preempt {
            return Vec::new();
        }
        let ext_ids: Vec<Uuid> = self
            .reservations
            .values()
            .filter(|r| !r.is_local)
            .map(|r| r.reservation_id)
            .collect();
        ext_ids.into_iter().filter_map(|id| self.reservations.remove(&id)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_first_and_no_double_booking_across_pools() {
        let mut ledger = WorkerResourceLedger::new("w-1", 2, 16 << 30);
        let policy = ContributionPolicy {
            enabled: true,
            public_enabled: false,
            only_when_idle: true,
            max_cpu_percent: 50,
            max_ram_bytes: 8 << 30,
            max_disk_bytes: 20 << 30,
            gpu_enabled: true,
            local_demand_action: LocalDemandAction::Preempt,
            target_pool_slugs: vec!["pool-a".into(), "pool-b".into()],
        };
        let pool_a = Uuid::new_v4();
        let pool_b = Uuid::new_v4();
        let now = Utc::now();

        // Pool A reserves 1 slot & 6 GiB
        let r1 = ResourceReservation {
            reservation_id: Uuid::new_v4(),
            pool_id: pool_a,
            slots: 1,
            ram_bytes: 6 << 30,
            is_local: false,
            created_at: now,
        };
        assert!(ledger.reserve(&policy, r1.clone()).is_ok());

        // Pool B tries to reserve 4 GiB -> exceeds external max_ram_bytes (6 + 4 > 8 GiB): no double-booking!
        let r2 = ResourceReservation {
            reservation_id: Uuid::new_v4(),
            pool_id: pool_b,
            slots: 1,
            ram_bytes: 4 << 30,
            is_local: false,
            created_at: now,
        };
        assert!(ledger.reserve(&policy, r2).is_err());

        // Local demand arrives -> preempts external work and admits local job
        let preempted = ledger.on_local_demand(&policy);
        assert_eq!(preempted.len(), 1);
        assert_eq!(preempted[0].reservation_id, r1.reservation_id);

        let local_job = ResourceReservation {
            reservation_id: Uuid::new_v4(),
            pool_id: Uuid::new_v4(),
            slots: 1,
            ram_bytes: 4 << 30,
            is_local: true,
            created_at: now,
        };
        assert!(ledger.reserve(&policy, local_job).is_ok());
        // While local work is active, idle-first rejects new external work
        assert!(!ledger.can_accept_external(&policy, 1, 1 << 30));
    }

    #[test]
    fn public_contribution_is_opt_in_by_default() {
        let p = ContributionPolicy::default();
        assert!(!p.enabled);
        assert!(!p.public_enabled);
        assert!(p.only_when_idle);
    }
}

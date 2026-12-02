//! Pools, roles, explicit permissions, cross-pool authorization, bilateral authorization,
//! non-transitive federation, and audit logging.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use uuid::Uuid;

/// Pool kind: personal (one auto-created per user), team, community, or public network.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoolKind {
    Personal,
    Team,
    Community,
    Public,
}

/// Standard team pool roles. Permissions are always checked explicitly server-side —
/// membership alone never implicitly grants credit spending or worker administration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoolRole {
    Owner,
    Administrator,
    Operator,
    Developer,
    Viewer,
}

/// Independent, composable permissions enforced server-side.
/// Notice that `ContributeCompute`, `UseCompute`, and `SpendCredits` are strictly independent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Permission {
    ContributeCompute,
    UseCompute,
    SpendCredits,
    ViewStats,
    ViewWorkers,
    ViewWorkerHardware,
    ViewWorkerOps,
    ManageContributedWorkers,
    ManageWorkers,
    ManageModels,
    ManageMembers,
    ManagePoolConfig,
    ViewFinancials,
}

impl PoolRole {
    /// Explicit default permission matrix for a role within a pool.
    /// Note: Developer can `UseCompute` and `ViewStats`, NOT `SpendCredits` or `ManageWorkers`
    /// unless explicitly granted. Viewer only sees aggregate stats.
    pub fn default_permissions(self) -> BTreeSet<Permission> {
        use Permission::*;
        match self {
            PoolRole::Owner => BTreeSet::from([
                ContributeCompute,
                UseCompute,
                SpendCredits,
                ViewStats,
                ViewWorkers,
                ViewWorkerHardware,
                ViewWorkerOps,
                ManageContributedWorkers,
                ManageWorkers,
                ManageModels,
                ManageMembers,
                ManagePoolConfig,
                ViewFinancials,
            ]),
            PoolRole::Administrator => BTreeSet::from([
                ContributeCompute,
                UseCompute,
                SpendCredits,
                ViewStats,
                ViewWorkers,
                ViewWorkerHardware,
                ViewWorkerOps,
                ManageContributedWorkers,
                ManageWorkers,
                ManageModels,
                ManageMembers,
                ManagePoolConfig,
                ViewFinancials,
            ]),
            PoolRole::Operator => BTreeSet::from([
                ContributeCompute,
                ViewStats,
                ViewWorkers,
                ViewWorkerHardware,
                ViewWorkerOps,
                ManageContributedWorkers,
                ManageWorkers,
                ManageModels,
            ]),
            PoolRole::Developer => BTreeSet::from([
                UseCompute,
                ViewStats,
                ViewWorkers,
            ]),
            PoolRole::Viewer => BTreeSet::from([
                ViewStats,
            ]),
        }
    }
}

/// Who a cross-pool permission grant targets.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum PermissionTarget {
    User { user_id: Uuid },
    UserFromPool { user_id: Uuid, source_pool_id: Uuid },
    PoolMembers { pool_id: Uuid },
    PoolRole { pool_id: Uuid, role: PoolRole },
    ServiceAccount { service_account_id: Uuid },
    NamedPool { pool_slug: String },
    /// Only honored when the pool explicitly enables public access / public contributions.
    Everyone,
}

/// Quota constraints attached to a permission grant (e.g., credit spending or compute limits).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrantQuotas {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_request_credit_limit: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub daily_credit_limit: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub monthly_credit_limit: Option<i64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_models: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_execution_pool_ids: Vec<Uuid>,
    #[serde(default)]
    pub allow_public_network: bool,
}

/// Explicit cross-pool or fine-grained permission grant on a target pool.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermissionGrant {
    pub id: Uuid,
    pub pool_id: Uuid,
    pub target: PermissionTarget,
    pub permissions: BTreeSet<Permission>,
    #[serde(default)]
    pub quotas: GrantQuotas,
    pub granted_by: Uuid,
    pub created_at: DateTime<Utc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revoked_at: Option<DateTime<Utc>>,
    #[serde(default)]
    pub note: String,
}

impl PermissionGrant {
    pub fn is_active(&self, now: DateTime<Utc>) -> bool {
        self.revoked_at.is_none() && self.expires_at.is_none_or(|exp| exp > now)
    }
}

/// Membership record inside a pool.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolMember {
    pub pool_id: Uuid,
    pub user_id: Uuid,
    pub role: PoolRole,
    /// Optional explicit extra permissions (beyond the role defaults).
    #[serde(default)]
    pub extra_permissions: BTreeSet<Permission>,
    /// Optional explicit denied permissions (overrides role defaults).
    #[serde(default)]
    pub denied_permissions: BTreeSet<Permission>,
    pub joined_at: DateTime<Utc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub invited_by: Option<Uuid>,
}

impl PoolMember {
    pub fn effective_permissions(&self) -> BTreeSet<Permission> {
        let mut perms = self.role.default_permissions();
        perms.extend(self.extra_permissions.iter().copied());
        for denied in &self.denied_permissions {
            perms.remove(denied);
        }
        perms
    }
}

/// Security requirement for jobs running in a pool. Never silently weakened.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolSecurityPolicy {
    /// Require Shamir secret sharing + Freivalds verification on untrusted/external workers.
    pub require_verified_execution: bool,
    /// Minimum Shamir shares for untrusted/multi-party execution (default 3, t=2).
    pub min_shares: usize,
    /// Shamir reconstruction threshold (default 2).
    pub threshold: usize,
    /// Require pairwise independent operators (trust domains) across share parties.
    pub require_independent_operators: bool,
    /// For single-owner local execution (e.g. personal machine), allow local verified execution
    /// with 1+ owned workers without leaking anything off-device.
    pub allow_single_owner_local: bool,
}

impl Default for PoolSecurityPolicy {
    fn default() -> Self {
        Self {
            require_verified_execution: true,
            min_shares: 3,
            threshold: 2,
            require_independent_operators: true,
            allow_single_owner_local: true,
        }
    }
}

/// Network boundary restrictions for a pool.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NetworkRestrictions {
    #[serde(default)]
    pub allowed_cidrs: Vec<String>,
    #[serde(default)]
    pub allowed_regions: Vec<String>,
    #[serde(default)]
    pub require_direct_lan_or_vpn: bool,
}

/// Model policy for a pool.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolModelPolicy {
    /// Explicitly enabled model IDs for this pool.
    #[serde(default)]
    pub enabled_models: BTreeSet<String>,
    /// Optional allowlist; if non-empty, only listed models may be enabled/run.
    #[serde(default)]
    pub allowed_models: BTreeSet<String>,
}

/// Worker contribution policy on a pool.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolContributionPolicy {
    /// Open contribution pool: anyone may offer compute using the pool's slug.
    /// Grants `ContributeCompute` only — never credits, API tokens, or private resources.
    #[serde(default)]
    pub allow_public_contributions: bool,
    /// Pool-level switch: whether workers enrolled in this pool may also serve Public Latent0
    /// Network inference requests (earning credits for the pool/owner). Controlled strictly by
    /// the pool, never overridden by CLI or Desktop flags. Default: `false` (except `PoolKind::Public`).
    #[serde(default)]
    pub allow_public_serving: bool,
    /// Require explicit approval before a new external worker receives work.
    #[serde(default)]
    pub require_approval: bool,
    /// Optional list of pool IDs explicitly permitted to contribute workers.
    #[serde(default)]
    pub allowed_contributor_pool_ids: BTreeSet<Uuid>,
}

/// Append-only audit entry for pool governance, permissions, routing, and worker events.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditEntry {
    pub id: Uuid,
    pub pool_id: Uuid,
    pub actor_user_id: Option<Uuid>,
    pub action: String,
    pub detail: serde_json::Value,
    pub created_at: DateTime<Utc>,
}

/// Core Pool entity — the fundamental resource, permission, and accounting boundary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pool {
    /// Immutable primary identifier used for authorization and relationships.
    pub id: Uuid,
    /// Human-readable unique slug (not a primary key).
    pub slug: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub kind: PoolKind,
    pub owner_user_id: Uuid,
    #[serde(default)]
    pub contribution_policy: PoolContributionPolicy,
    #[serde(default)]
    pub model_policy: PoolModelPolicy,
    #[serde(default)]
    pub security_policy: PoolSecurityPolicy,
    #[serde(default)]
    pub routing_policy: crate::routing::ComputeRoutingPolicy,
    #[serde(default)]
    pub network_restrictions: NetworkRestrictions,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// Validate and normalize a pool slug (`a-z0-9-`, 2..=64 chars).
pub fn normalize_slug(raw: &str) -> anyhow::Result<String> {
    let s: String = raw
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect::<String>()
        .split('-')
        .filter(|p| !p.is_empty())
        .collect::<Vec<_>>()
        .join("-");
    anyhow::ensure!(s.len() >= 2 && s.len() <= 64, "pool slug must be 2..=64 characters");
    anyhow::ensure!(
        !matches!(s.as_str(), "new" | "create" | "admin" | "api" | "stats" | "public-internal"),
        "pool slug {s:?} is reserved"
    );
    Ok(s)
}

/// Deterministic, idempotent personal pool creation helper.
pub fn personal_pool_for(user_id: Uuid, base_slug: Option<&str>, existing_slugs: &BTreeSet<String>) -> Pool {
    let desired = base_slug
        .and_then(|s| normalize_slug(s).ok())
        .unwrap_or_else(|| "personal".to_owned());
    let slug = if !existing_slugs.contains(&desired) {
        desired
    } else {
        let short = &user_id.simple().to_string()[..8];
        format!("{desired}-{short}")
    };
    let now = Utc::now();
    Pool {
        id: Uuid::new_v4(),
        slug,
        name: "Personal".into(),
        description: "Personal compute pool".into(),
        kind: PoolKind::Personal,
        owner_user_id: user_id,
        contribution_policy: PoolContributionPolicy::default(),
        model_policy: PoolModelPolicy::default(),
        security_policy: PoolSecurityPolicy::default(),
        routing_policy: crate::routing::ComputeRoutingPolicy::local_only(),
        network_restrictions: NetworkRestrictions::default(),
        created_at: now,
        updated_at: now,
    }
}

/// Subject context used to evaluate effective permissions against a pool.
#[derive(Clone, Debug)]
pub struct AuthSubject {
    pub user_id: Uuid,
    pub service_account_id: Option<Uuid>,
    /// Pools the subject directly belongs to, mapped to their role in each pool.
    /// Used ONLY for direct cross-pool grant matching (`UserFromPool`, `PoolMembers`, `PoolRole`, `NamedPool`).
    /// Never walked transitively!
    pub member_pools: BTreeMap<Uuid, PoolRole>,
    /// Slug -> Pool ID lookup for `NamedPool` targets.
    pub member_pool_slugs: BTreeSet<String>,
}

/// Effective permissions + merged active quotas for a subject on a specific pool.
#[derive(Clone, Debug, Default)]
pub struct EffectivePoolAccess {
    pub pool_id: Uuid,
    pub permissions: BTreeSet<Permission>,
    pub matched_grants: Vec<PermissionGrant>,
}

impl EffectivePoolAccess {
    pub fn has(&self, p: Permission) -> bool {
        self.permissions.contains(&p)
    }
}

/// Evaluate a subject's effective permissions on `pool` directly (NO transitive federation!).
///
/// Rules enforced:
/// 1. Direct membership in `pool` grants the member's role permissions (with extra/denied overrides).
/// 2. Direct active `PermissionGrant`s on `pool` matching `subject` add ONLY the explicitly granted permissions.
/// 3. If `pool.contribution_policy.allow_public_contributions` is true, `ContributeCompute` is granted
///    to any subject (and NEVER `UseCompute`, `SpendCredits`, or admin rights).
/// 4. If Pool A grants Pool B, and Pool B grants Pool C, a member of Pool C has NO direct membership
///    in Pool B and NO direct grant from Pool A — therefore Pool C gets ZERO access to Pool A.
pub fn evaluate_pool_access(
    pool: &Pool,
    subject: &AuthSubject,
    memberships: &[PoolMember],
    grants: &[PermissionGrant],
    now: DateTime<Utc>,
) -> EffectivePoolAccess {
    let mut access = EffectivePoolAccess {
        pool_id: pool.id,
        permissions: BTreeSet::new(),
        matched_grants: Vec::new(),
    };

    // 1. Pool owner always has Owner role unless overridden by explicit membership record
    if pool.owner_user_id == subject.user_id {
        access.permissions.extend(PoolRole::Owner.default_permissions());
    }

    // 2. Direct membership in this pool
    for m in memberships.iter().filter(|m| m.pool_id == pool.id && m.user_id == subject.user_id) {
        access.permissions.extend(m.effective_permissions());
    }

    // 3. Direct explicit grants on this pool (non-transitive: checks subject's direct memberships only)
    for g in grants.iter().filter(|g| g.pool_id == pool.id && g.is_active(now)) {
        let matches = match &g.target {
            PermissionTarget::User { user_id } => *user_id == subject.user_id,
            PermissionTarget::UserFromPool { user_id, source_pool_id } => {
                *user_id == subject.user_id && subject.member_pools.contains_key(source_pool_id)
            }
            PermissionTarget::PoolMembers { pool_id } => subject.member_pools.contains_key(pool_id),
            PermissionTarget::PoolRole { pool_id, role } => {
                subject.member_pools.get(pool_id) == Some(role)
            }
            PermissionTarget::ServiceAccount { service_account_id } => {
                subject.service_account_id == Some(*service_account_id)
            }
            PermissionTarget::NamedPool { pool_slug } => subject.member_pool_slugs.contains(pool_slug),
            PermissionTarget::Everyone => {
                pool.kind == PoolKind::Public || pool.contribution_policy.allow_public_contributions
            }
        };
        if matches {
            access.permissions.extend(g.permissions.iter().copied());
            access.matched_grants.push(g.clone());
        }
    }

    // 4. Open contribution pools: allow anyone to offer compute by slug, and NOTHING else.
    if pool.contribution_policy.allow_public_contributions {
        access.permissions.insert(Permission::ContributeCompute);
    }

    access
}

/// Worker owner's bilateral disclosure & contribution authorization policy for a target pool.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerPoolAuthorization {
    pub worker_id: String,
    pub worker_owner_user_id: Uuid,
    pub target_pool_id: Uuid,
    /// Worker owner explicitly permits this worker to serve work for `target_pool_id`.
    pub enabled: bool,
    /// Disclosure policy controlling what a cross-pool viewer may inspect about this worker.
    #[serde(default)]
    pub disclosure: WorkerDisclosurePolicy,
}

/// Contributor-controlled disclosure policy for cross-pool workers (Section 19).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerDisclosurePolicy {
    /// Reveal display name to authorized pool viewers.
    pub show_name: bool,
    /// Reveal coarse online/availability status.
    pub show_status: bool,
    /// Reveal CPU/RAM/GPU hardware specs.
    pub show_hardware: bool,
    /// Reveal active jobs, heartbeat, model cache, performance metrics.
    pub show_operational: bool,
    /// Reveal credit earnings for this worker.
    pub show_earnings: bool,
    /// Allow pool operators to drain / adjust limits on this contributed worker.
    pub allow_remote_management: bool,
}

impl Default for WorkerDisclosurePolicy {
    fn default() -> Self {
        Self {
            show_name: true,
            show_status: true,
            show_hardware: false,
            show_operational: false,
            show_earnings: false,
            allow_remote_management: false,
        }
    }
}

impl WorkerDisclosurePolicy {
    /// Full disclosure (used for workers owned by the same pool/owner).
    pub fn full() -> Self {
        Self {
            show_name: true,
            show_status: true,
            show_hardware: true,
            show_operational: true,
            show_earnings: true,
            allow_remote_management: true,
        }
    }
}

/// Bilateral authorization check: BOTH the pool must permit the worker's owner to contribute,
/// AND the worker owner must explicitly permit this worker to contribute to the target pool.
/// Neither side can unilaterally override the other.
pub fn evaluate_bilateral_contribution(
    target_pool: &Pool,
    worker_owner_subject: &AuthSubject,
    worker_auth: Option<&WorkerPoolAuthorization>,
    memberships: &[PoolMember],
    grants: &[PermissionGrant],
    now: DateTime<Utc>,
) -> Result<(), String> {
    let pool_access = evaluate_pool_access(target_pool, worker_owner_subject, memberships, grants, now);
    if !pool_access.has(Permission::ContributeCompute) {
        return Err(format!(
            "pool '{}' does not authorize user {} to contribute compute",
            target_pool.slug, worker_owner_subject.user_id
        ));
    }
    match worker_auth {
        Some(auth) if auth.enabled && auth.target_pool_id == target_pool.id => Ok(()),
        _ => Err(format!(
            "worker owner has not authorized contribution to pool '{}'",
            target_pool.slug
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_pool(slug: &str, owner: Uuid, kind: PoolKind) -> Pool {
        let now = Utc::now();
        Pool {
            id: Uuid::new_v4(),
            slug: slug.into(),
            name: slug.into(),
            description: String::new(),
            kind,
            owner_user_id: owner,
            contribution_policy: PoolContributionPolicy::default(),
            model_policy: PoolModelPolicy::default(),
            security_policy: PoolSecurityPolicy::default(),
            routing_policy: crate::routing::ComputeRoutingPolicy::local_only(),
            network_restrictions: NetworkRestrictions::default(),
            created_at: now,
            updated_at: now,
        }
    }

    #[test]
    fn no_transitive_federation() {
        let owner_a = Uuid::new_v4();
        let owner_b = Uuid::new_v4();
        let owner_c = Uuid::new_v4();
        let alice_c = Uuid::new_v4();

        let pool_a = mk_pool("pool-a", owner_a, PoolKind::Team);
        let pool_b = mk_pool("pool-b", owner_b, PoolKind::Team);
        let pool_c = mk_pool("pool-c", owner_c, PoolKind::Team);

        // Pool A grants Pool B members UseCompute.
        // Pool B grants Pool C members UseCompute.
        let now = Utc::now();
        let grants = vec![
            PermissionGrant {
                id: Uuid::new_v4(),
                pool_id: pool_a.id,
                target: PermissionTarget::PoolMembers { pool_id: pool_b.id },
                permissions: BTreeSet::from([Permission::UseCompute]),
                quotas: GrantQuotas::default(),
                granted_by: owner_a,
                created_at: now,
                expires_at: None,
                revoked_at: None,
                note: "A -> B".into(),
            },
            PermissionGrant {
                id: Uuid::new_v4(),
                pool_id: pool_b.id,
                target: PermissionTarget::PoolMembers { pool_id: pool_c.id },
                permissions: BTreeSet::from([Permission::UseCompute]),
                quotas: GrantQuotas::default(),
                granted_by: owner_b,
                created_at: now,
                expires_at: None,
                revoked_at: None,
                note: "B -> C".into(),
            },
        ];

        // Alice is a member of Pool C only
        let alice = AuthSubject {
            user_id: alice_c,
            service_account_id: None,
            member_pools: BTreeMap::from([(pool_c.id, PoolRole::Developer)]),
            member_pool_slugs: BTreeSet::from(["pool-c".into()]),
        };

        // Alice CAN use Pool B (direct grant B -> C)
        let access_b = evaluate_pool_access(&pool_b, &alice, &[], &grants, now);
        assert!(access_b.has(Permission::UseCompute));
        assert!(!access_b.has(Permission::SpendCredits));

        // Alice CANNOT use Pool A (no transitive federation A -> B -> C!)
        let access_a = evaluate_pool_access(&pool_a, &alice, &[], &grants, now);
        assert!(!access_a.has(Permission::UseCompute));
        assert!(access_a.permissions.is_empty());
    }

    #[test]
    fn independent_permissions_and_revocation() {
        let owner = Uuid::new_v4();
        let bob = Uuid::new_v4();
        let pool_a = mk_pool("company-a", owner, PoolKind::Team);
        let pool_b = mk_pool("company-b", Uuid::new_v4(), PoolKind::Team);
        let now = Utc::now();

        let mut grant = PermissionGrant {
            id: Uuid::new_v4(),
            pool_id: pool_a.id,
            target: PermissionTarget::UserFromPool { user_id: bob, source_pool_id: pool_b.id },
            permissions: BTreeSet::from([Permission::ContributeCompute]),
            quotas: GrantQuotas::default(),
            granted_by: owner,
            created_at: now,
            expires_at: None,
            revoked_at: None,
            note: "Bob contributes only".into(),
        };

        let bob_subj = AuthSubject {
            user_id: bob,
            service_account_id: None,
            member_pools: BTreeMap::from([(pool_b.id, PoolRole::Developer)]),
            member_pool_slugs: BTreeSet::from(["company-b".into()]),
        };

        let acc = evaluate_pool_access(&pool_a, &bob_subj, &[], std::slice::from_ref(&grant), now);
        assert!(acc.has(Permission::ContributeCompute));
        assert!(!acc.has(Permission::UseCompute));
        assert!(!acc.has(Permission::SpendCredits));

        // Revoking removes access immediately
        grant.revoked_at = Some(now);
        let acc2 = evaluate_pool_access(&pool_a, &bob_subj, &[], &[grant], now);
        assert!(!acc2.has(Permission::ContributeCompute));
    }

    #[test]
    fn bilateral_authorization_requires_both_sides() {
        let owner = Uuid::new_v4();
        let contributor = Uuid::new_v4();
        let mut pool = mk_pool("oss-project", owner, PoolKind::Community);
        pool.contribution_policy.allow_public_contributions = true;
        let now = Utc::now();

        let subj = AuthSubject {
            user_id: contributor,
            service_account_id: None,
            member_pools: BTreeMap::new(),
            member_pool_slugs: BTreeSet::new(),
        };

        // Pool allows public contributions, but worker owner has NOT authorized -> rejected
        assert!(evaluate_bilateral_contribution(&pool, &subj, None, &[], &[], now).is_err());

        // Worker owner enables it -> authorized
        let wauth = WorkerPoolAuthorization {
            worker_id: "w-1".into(),
            worker_owner_user_id: contributor,
            target_pool_id: pool.id,
            enabled: true,
            disclosure: WorkerDisclosurePolicy::default(),
        };
        assert!(evaluate_bilateral_contribution(&pool, &subj, Some(&wauth), &[], &[], now).is_ok());

        // Pool disables public contributions -> rejected even though worker enabled it
        pool.contribution_policy.allow_public_contributions = false;
        assert!(evaluate_bilateral_contribution(&pool, &subj, Some(&wauth), &[], &[], now).is_err());
    }
}

//! Flexible compute routing policies and 19-point policy-aware scheduler evaluation.
//!
//! Shared by API, scheduler, local server, and UI dry-run inspection.
//! Never silently weakens Shamir/Freivalds security or violates local-only/allowlist restrictions.

use crate::pools::{
    AuthSubject, Permission, PermissionGrant, Pool, PoolMember, WorkerPoolAuthorization,
    evaluate_bilateral_contribution, evaluate_pool_access,
};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use uuid::Uuid;

/// High-level routing mode presets (all configurable via `ComputeRoutingPolicy`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoutingMode {
    LocalOnly,
    SpecificPoolsOnly,
    OwnFirst,
    OwnThenPublic,
    PartnerThenPublic,
    PublicOnly,
    CostOptimized,
    LatencyOptimized,
}

/// Ordered routing preference step.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "target", rename_all = "snake_case")]
pub enum RoutingTarget {
    OwnWorkers,
    Pool { pool_id: Uuid, #[serde(default)] slug: String },
    PublicNetwork,
}

/// Fallback behavior when preferred capacity is insufficient.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum FallbackBehavior {
    Wait { timeout_s: u64 },
    Queue,
    TryNextPool,
    UsePublicIfAllowed,
    Reject,
}

impl Default for FallbackBehavior {
    fn default() -> Self {
        Self::Reject
    }
}

/// In-flight revocation handling policy (Section 9).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InFlightRevocationPolicy {
    /// Cancel in-flight work immediately; settle only verified rounds already completed.
    CancelAndSettleCompleted,
    /// Allow current token/step to drain up to a short grace window, then stop and settle.
    DrainCurrentStepAndSettle,
}

impl Default for InFlightRevocationPolicy {
    fn default() -> Self {
        Self::CancelAndSettleCompleted
    }
}

/// Configurable per-pool compute routing policy (Section 8).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComputeRoutingPolicy {
    pub mode: RoutingMode,
    /// Ordered preference list evaluated top-to-bottom.
    #[serde(default)]
    pub priority: Vec<RoutingTarget>,
    /// Explicit pool allowlist (mandatory for `SpecificPoolsOnly` and partner overflow).
    #[serde(default)]
    pub allowed_pool_ids: Vec<Uuid>,
    /// Explicit opt-in for public network execution (default false!).
    #[serde(default)]
    pub public_network_enabled: bool,
    /// Allow hybrid distributed execution combining owned + authorized external workers.
    #[serde(default = "default_true")]
    pub allow_hybrid: bool,
    #[serde(default)]
    pub fallback: FallbackBehavior,
    /// Optional cap on daily external credit spend for this pool.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_external_spend_daily: Option<i64>,
    #[serde(default)]
    pub revocation_policy: InFlightRevocationPolicy,
}

fn default_true() -> bool {
    true
}

impl Default for ComputeRoutingPolicy {
    fn default() -> Self {
        Self::local_only()
    }
}

impl ComputeRoutingPolicy {
    pub fn local_only() -> Self {
        Self {
            mode: RoutingMode::LocalOnly,
            priority: vec![RoutingTarget::OwnWorkers],
            allowed_pool_ids: Vec::new(),
            public_network_enabled: false,
            allow_hybrid: false,
            fallback: FallbackBehavior::Reject,
            max_external_spend_daily: Some(0),
            revocation_policy: InFlightRevocationPolicy::CancelAndSettleCompleted,
        }
    }

    pub fn own_first(partner_pools: Vec<Uuid>, allow_public: bool, max_external_daily: Option<i64>) -> Self {
        let mut priority = vec![RoutingTarget::OwnWorkers];
        for pid in &partner_pools {
            priority.push(RoutingTarget::Pool { pool_id: *pid, slug: String::new() });
        }
        if allow_public {
            priority.push(RoutingTarget::PublicNetwork);
        }
        Self {
            mode: if allow_public && partner_pools.is_empty() {
                RoutingMode::OwnThenPublic
            } else {
                RoutingMode::OwnFirst
            },
            priority,
            allowed_pool_ids: partner_pools,
            public_network_enabled: allow_public,
            allow_hybrid: true,
            fallback: FallbackBehavior::TryNextPool,
            max_external_spend_daily: max_external_daily,
            revocation_policy: InFlightRevocationPolicy::CancelAndSettleCompleted,
        }
    }
}

/// Candidate worker presented to the policy-aware scheduler.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SchedulerWorkerCandidate {
    pub worker_id: String,
    pub owner_user_id: Uuid,
    /// Pool that owns this worker (its home pool).
    pub home_pool_id: Uuid,
    /// Trust domain / operator label (independent security parties MUST have distinct operators).
    pub operator_domain: String,
    pub online: bool,
    pub available_slots: usize,
    pub memory_bytes: u64,
    pub disk_bytes: u64,
    pub models_ready: BTreeSet<String>,
    pub region: Option<String>,
    pub latency_ms: f64,
    /// Milli-credits per token when serving externally (0 for own workers).
    pub external_cost_milli_per_token: i64,
    /// Whether this worker supports Shamir+Freivalds verified execution.
    pub supports_verified: bool,
    /// Whether the worker is currently accepting external work (false if busy with local work / idle-only).
    pub accepting_external: bool,
    /// Pools this worker's owner explicitly authorized it to contribute to.
    pub pool_authorizations: Vec<WorkerPoolAuthorization>,
    /// Whether this worker is enrolled in the public network.
    pub public_opted_in: bool,
}

/// Request context for the 19-point scheduler policy evaluation.
#[derive(Clone, Debug)]
pub struct PlacementRequest {
    pub subject: AuthSubject,
    pub requesting_pool: Pool,
    /// Scopes carried by the API token (must include `"inference"`).
    pub token_scopes: BTreeSet<String>,
    /// Optional model restriction on the API token itself.
    pub token_allowed_models: BTreeSet<String>,
    pub model_id: String,
    pub required_memory_bytes: u64,
    pub estimated_tokens: i64,
    /// Pool paying for any external compute (defaults to `requesting_pool.id`).
    pub payer_pool_id: Uuid,
    /// Available credits in the payer pool (after active reservations).
    pub payer_available_credits: i64,
    /// Daily external spend already incurred by the payer pool today.
    pub payer_external_spent_today: i64,
    /// Whether the subject has valid credit spending permission + remaining budget on `payer_pool_id`.
    pub credit_spend_authorized: bool,
    /// Optional remaining credit budget from a spending grant.
    pub credit_spend_remaining_limit: Option<i64>,
    /// Whether the spending grant permits public network execution.
    pub credit_spend_allows_public: bool,
    /// Allowed execution pools under the credit spending grant (empty = unrestricted by grant).
    pub credit_spend_allowed_pools: BTreeSet<Uuid>,
    pub now: DateTime<Utc>,
}

/// Rejection explanation for a single candidate worker (used by dry-run & audit).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RejectedCandidate {
    pub worker_id: String,
    pub reason_code: String,
    pub detail: String,
}

/// Selected worker assignment in a planned placement.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SelectedWorker {
    pub worker_id: String,
    pub pool_id: Uuid,
    pub operator_domain: String,
    pub is_own: bool,
    pub is_public: bool,
    pub billable_external: bool,
    pub estimated_credits: i64,
    pub latency_ms: f64,
}

/// Result of the 19-point policy evaluation (both for live scheduling and dry-run explanation).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlacementEvaluation {
    pub authorized: bool,
    pub summary: String,
    pub hybrid: bool,
    pub uses_external_compute: bool,
    pub uses_public_network: bool,
    pub required_parties: usize,
    pub distinct_trust_domains: usize,
    pub estimated_external_credits: i64,
    pub selected: Vec<SelectedWorker>,
    pub rejected: Vec<RejectedCandidate>,
    pub policy_checks: Vec<String>,
}

/// Evaluate all 19 scheduler policy checks (Section 9) without mutating state.
/// Used identically for live placement and dry-run explanations (`POST /v1/pools/{slug}/routing/dry-run`).
pub fn evaluate_placement(
    req: &PlacementRequest,
    pools_by_id: &BTreeMap<Uuid, Pool>,
    memberships: &[PoolMember],
    grants: &[PermissionGrant],
    candidates: &[SchedulerWorkerCandidate],
) -> PlacementEvaluation {
    let mut checks = Vec::new();
    let mut rejected = Vec::new();

    let deny = |summary: String, checks: Vec<String>, rejected: Vec<RejectedCandidate>| PlacementEvaluation {
        authorized: false,
        summary,
        hybrid: false,
        uses_external_compute: false,
        uses_public_network: false,
        required_parties: req.requesting_pool.security_policy.min_shares,
        distinct_trust_domains: 0,
        estimated_external_credits: 0,
        selected: Vec::new(),
        rejected,
        policy_checks: checks,
    };

    // Check 1 & 2: Request identity & requesting pool access (UseCompute)
    let req_access = evaluate_pool_access(&req.requesting_pool, &req.subject, memberships, grants, req.now);
    if !req_access.has(Permission::UseCompute) {
        checks.push("FAIL[1-2]: subject lacks UseCompute permission on requesting pool".into());
        return deny("subject is not authorized to use compute in requesting pool".into(), checks, rejected);
    }
    checks.push("OK[1-2]: subject authorized for UseCompute on requesting pool".into());

    // Check 3: API token permissions
    if !req.token_scopes.contains("inference") {
        checks.push("FAIL[3]: API token lacks 'inference' scope".into());
        return deny("API token lacks inference permission".into(), checks, rejected);
    }
    checks.push("OK[3]: API token carries inference scope".into());

    // Check 4: Allowed models (pool policy + token restriction)
    if !req.token_allowed_models.is_empty() && !req.token_allowed_models.contains(&req.model_id) {
        checks.push(format!("FAIL[4]: model '{}' disallowed by token policy", req.model_id));
        return deny(format!("model '{}' is not permitted for this API token", req.model_id), checks, rejected);
    }
    let mp = &req.requesting_pool.model_policy;
    if !mp.allowed_models.is_empty() && !mp.allowed_models.contains(&req.model_id) {
        checks.push(format!("FAIL[4]: model '{}' not in pool allowed_models", req.model_id));
        return deny(format!("model '{}' is not allowed in pool '{}'", req.model_id, req.requesting_pool.slug), checks, rejected);
    }
    if !mp.enabled_models.is_empty() && !mp.enabled_models.contains(&req.model_id) {
        checks.push(format!("FAIL[4]: model '{}' not enabled in pool", req.model_id));
        return deny(format!("model '{}' is not enabled in pool '{}'", req.model_id, req.requesting_pool.slug), checks, rejected);
    }
    checks.push(format!("OK[4]: model '{}' permitted", req.model_id));

    let routing = &req.requesting_pool.routing_policy;
    let allowed_set: BTreeSet<Uuid> = routing.allowed_pool_ids.iter().copied().collect();

    // Determine effective priority tiers
    let tiers: Vec<RoutingTarget> = if !routing.priority.is_empty() {
        routing.priority.clone()
    } else {
        match routing.mode {
            RoutingMode::LocalOnly => vec![RoutingTarget::OwnWorkers],
            RoutingMode::SpecificPoolsOnly => routing
                .allowed_pool_ids
                .iter()
                .map(|id| RoutingTarget::Pool { pool_id: *id, slug: String::new() })
                .collect(),
            RoutingMode::OwnFirst => {
                let mut v = vec![RoutingTarget::OwnWorkers];
                v.extend(routing.allowed_pool_ids.iter().map(|id| RoutingTarget::Pool { pool_id: *id, slug: String::new() }));
                v
            }
            RoutingMode::OwnThenPublic => vec![RoutingTarget::OwnWorkers, RoutingTarget::PublicNetwork],
            RoutingMode::PartnerThenPublic => {
                let mut v: Vec<RoutingTarget> = routing
                    .allowed_pool_ids
                    .iter()
                    .map(|id| RoutingTarget::Pool { pool_id: *id, slug: String::new() })
                    .collect();
                if routing.public_network_enabled {
                    v.push(RoutingTarget::PublicNetwork);
                }
                v
            }
            RoutingMode::PublicOnly => vec![RoutingTarget::PublicNetwork],
            RoutingMode::CostOptimized | RoutingMode::LatencyOptimized => {
                let mut v = vec![RoutingTarget::OwnWorkers];
                v.extend(routing.allowed_pool_ids.iter().map(|id| RoutingTarget::Pool { pool_id: *id, slug: String::new() }));
                if routing.public_network_enabled {
                    v.push(RoutingTarget::PublicNetwork);
                }
                v
            }
        }
    };

    // Checks 5-14: Filter every candidate worker strictly
    let mut eligible: Vec<(usize, SelectedWorker)> = Vec::new();
    for cand in candidates {
        // Check 11: Compute availability
        if !cand.online || cand.available_slots == 0 {
            rejected.push(RejectedCandidate {
                worker_id: cand.worker_id.clone(),
                reason_code: "unavailable".into(),
                detail: "worker offline or has no free slots".into(),
            });
            continue;
        }
        // Check 8: Resource limits
        if cand.memory_bytes < req.required_memory_bytes {
            rejected.push(RejectedCandidate {
                worker_id: cand.worker_id.clone(),
                reason_code: "insufficient_memory".into(),
                detail: format!("needs {} bytes, worker has {}", req.required_memory_bytes, cand.memory_bytes),
            });
            continue;
        }
        // Check 12: Model availability
        if !cand.models_ready.is_empty() && !cand.models_ready.contains(&req.model_id) {
            rejected.push(RejectedCandidate {
                worker_id: cand.worker_id.clone(),
                reason_code: "model_not_ready".into(),
                detail: format!("model '{}' not available on worker", req.model_id),
            });
            continue;
        }
        // Check 9: Required security mode
        if req.requesting_pool.security_policy.require_verified_execution && !cand.supports_verified {
            rejected.push(RejectedCandidate {
                worker_id: cand.worker_id.clone(),
                reason_code: "security_unsupported".into(),
                detail: "worker does not support Shamir+Freivalds verified execution".into(),
            });
            continue;
        }
        // Check 13: Network topology / region restrictions
        let nr = &req.requesting_pool.network_restrictions;
        if !nr.allowed_regions.is_empty() {
            if cand.region.as_ref().is_none_or(|r| !nr.allowed_regions.contains(r)) {
                rejected.push(RejectedCandidate {
                    worker_id: cand.worker_id.clone(),
                    reason_code: "region_disallowed".into(),
                    detail: "worker outside pool allowed_regions".into(),
                });
                continue;
            }
        }

        // Check 5, 6, 7: Ownership, allowed execution pools, bilateral contribution permissions
        let is_own = cand.home_pool_id == req.requesting_pool.id || cand.owner_user_id == req.subject.user_id;

        if routing.mode == RoutingMode::LocalOnly && !is_own {
            rejected.push(RejectedCandidate {
                worker_id: cand.worker_id.clone(),
                reason_code: "local_only_violation".into(),
                detail: "pool routing policy is local_only; external workers are forbidden".into(),
            });
            continue;
        }

        // Find highest-priority tier matching this candidate
        let mut matched_tier: Option<(usize, bool, bool)> = None; // (tier_idx, is_public, billable)
        for (idx, step) in tiers.iter().enumerate() {
            match step {
                RoutingTarget::OwnWorkers if is_own => {
                    matched_tier = Some((idx, false, false));
                    break;
                }
                RoutingTarget::Pool { pool_id, .. } if !is_own => {
                    if routing.mode == RoutingMode::SpecificPoolsOnly && !allowed_set.contains(pool_id) {
                        continue;
                    }
                    let worker_contributes_to_req = cand
                        .pool_authorizations
                        .iter()
                        .find(|a| a.target_pool_id == req.requesting_pool.id && a.enabled);
                    let worker_in_target_pool = cand.home_pool_id == *pool_id
                        || cand.pool_authorizations.iter().any(|a| a.target_pool_id == *pool_id && a.enabled);
                    if !worker_in_target_pool {
                        continue;
                    }
                    // Verify bilateral auth or requester access to partner pool
                    let partner_ok = if let Some(partner_pool) = pools_by_id.get(pool_id) {
                        let partner_access = evaluate_pool_access(partner_pool, &req.subject, memberships, grants, req.now);
                        partner_access.has(Permission::UseCompute)
                    } else {
                        false
                    };
                    let contrib_ok = if let Some(wauth) = worker_contributes_to_req {
                        let owner_subj = AuthSubject {
                            user_id: cand.owner_user_id,
                            service_account_id: None,
                            member_pools: BTreeMap::from([(cand.home_pool_id, crate::pools::PoolRole::Owner)]),
                            member_pool_slugs: BTreeSet::new(),
                        };
                        evaluate_bilateral_contribution(
                            &req.requesting_pool,
                            &owner_subj,
                            Some(wauth),
                            memberships,
                            grants,
                            req.now,
                        )
                        .is_ok()
                    } else {
                        false
                    };
                    if (partner_ok || contrib_ok) && cand.accepting_external {
                        matched_tier = Some((idx, false, true));
                        break;
                    }
                }
                RoutingTarget::PublicNetwork if !is_own => {
                    if !routing.public_network_enabled {
                        continue;
                    }
                    if !cand.public_opted_in || !cand.accepting_external {
                        continue;
                    }
                    matched_tier = Some((idx, true, true));
                    break;
                }
                _ => {}
            }
        }

        let Some((tier_idx, is_public, billable_external)) = matched_tier else {
            rejected.push(RejectedCandidate {
                worker_id: cand.worker_id.clone(),
                reason_code: "not_in_allowed_pools".into(),
                detail: "worker not authorized by routing policy, bilateral contribution, or pool allowlist".into(),
            });
            continue;
        };

        // Credit grant pool restriction for external workers
        if billable_external {
            if is_public && !req.credit_spend_allows_public {
                rejected.push(RejectedCandidate {
                    worker_id: cand.worker_id.clone(),
                    reason_code: "public_spend_forbidden".into(),
                    detail: "spending grant forbids public network execution".into(),
                });
                continue;
            }
            if !req.credit_spend_allowed_pools.is_empty()
                && !req.credit_spend_allowed_pools.contains(&cand.home_pool_id)
                && !is_public
            {
                rejected.push(RejectedCandidate {
                    worker_id: cand.worker_id.clone(),
                    reason_code: "pool_spend_forbidden".into(),
                    detail: "worker pool not in spending grant allowed_execution_pools".into(),
                });
                continue;
            }
        }

        let est_credits = if billable_external {
            ((req.estimated_tokens.max(1) * cand.external_cost_milli_per_token.max(1) + 999) / 1000).max(1)
        } else {
            0
        };

        eligible.push((
            tier_idx,
            SelectedWorker {
                worker_id: cand.worker_id.clone(),
                pool_id: cand.home_pool_id,
                operator_domain: cand.operator_domain.clone(),
                is_own,
                is_public,
                billable_external,
                estimated_credits: est_credits,
                latency_ms: cand.latency_ms,
            },
        ));
    }

    // Check 14 & 18: Sort by routing priority / cost / latency
    eligible.sort_by(|(t_a, a), (t_b, b)| match routing.mode {
        RoutingMode::CostOptimized => a
            .estimated_credits
            .cmp(&b.estimated_credits)
            .then_with(|| t_a.cmp(t_b))
            .then_with(|| a.latency_ms.total_cmp(&b.latency_ms)),
        RoutingMode::LatencyOptimized => a
            .latency_ms
            .total_cmp(&b.latency_ms)
            .then_with(|| t_a.cmp(t_b)),
        _ => t_a
            .cmp(t_b)
            .then_with(|| a.latency_ms.total_cmp(&b.latency_ms))
            .then_with(|| a.estimated_credits.cmp(&b.estimated_credits)),
    });

    // Check 10: Independent trust domains (Shamir security requirement)
    // Own-only single-machine execution is permitted when `allow_single_owner_local` is true
    // and ALL selected workers are owned; any execution involving external workers MUST satisfy
    // `min_shares` pairwise-distinct trust domains.
    let own_candidates: Vec<&SelectedWorker> = eligible.iter().filter(|(_, w)| w.is_own).map(|(_, w)| w).collect();
    let min_shares = req.requesting_pool.security_policy.min_shares.max(1);

    let mut selected: Vec<SelectedWorker> = Vec::new();
    let mut seen_domains: BTreeSet<String> = BTreeSet::new();

    // First try pure-own selection when own workers are first priority and suffice
    let own_first_tier = tiers.first().is_some_and(|t| matches!(t, RoutingTarget::OwnWorkers));
    if own_first_tier && !own_candidates.is_empty() {
        let mut own_distinct = Vec::new();
        let mut own_domains = BTreeSet::new();
        for w in &own_candidates {
            if own_domains.insert(w.operator_domain.clone()) {
                own_distinct.push((*w).clone());
                if own_distinct.len() == min_shares {
                    break;
                }
            }
        }
        if own_distinct.len() >= min_shares
            || (req.requesting_pool.security_policy.allow_single_owner_local
                && !own_distinct.is_empty()
                && routing.mode == RoutingMode::LocalOnly)
        {
            selected = own_distinct;
            seen_domains = own_domains;
        }
    }

    // Otherwise assemble across eligible tiers (supporting hybrid execution if allowed)
    if selected.is_empty() {
        for (_, w) in &eligible {
            if !routing.allow_hybrid && !selected.is_empty() {
                let first_own = selected[0].is_own;
                if w.is_own != first_own {
                    continue;
                }
            }
            if req.requesting_pool.security_policy.require_independent_operators {
                if !seen_domains.insert(w.operator_domain.clone()) {
                    rejected.push(RejectedCandidate {
                        worker_id: w.worker_id.clone(),
                        reason_code: "duplicate_trust_domain".into(),
                        detail: format!("operator '{}' already holds a share party in this quorum", w.operator_domain),
                    });
                    continue;
                }
            }
            selected.push(w.clone());
            if selected.len() == min_shares {
                break;
            }
        }
    }

    let uses_external = selected.iter().any(|w| w.billable_external);
    let uses_public = selected.iter().any(|w| w.is_public);
    let has_own = selected.iter().any(|w| w.is_own);
    let hybrid = has_own && uses_external;

    // Security threshold enforcement: never weaken Shamir quorum for external workers!
    let required_parties = if uses_external {
        req.requesting_pool.security_policy.min_shares.max(2)
    } else if req.requesting_pool.security_policy.allow_single_owner_local {
        1
    } else {
        req.requesting_pool.security_policy.min_shares.max(2)
    };

    if selected.len() < required_parties {
        checks.push(format!(
            "FAIL[10-19]: found {} eligible distinct-domain workers, need {} (fallback: {:?})",
            selected.len(),
            required_parties,
            routing.fallback
        ));
        return PlacementEvaluation {
            authorized: false,
            summary: format!(
                "insufficient authorized capacity: found {} of {} required independent workers",
                selected.len(),
                required_parties
            ),
            hybrid,
            uses_external_compute: uses_external,
            uses_public_network: uses_public,
            required_parties,
            distinct_trust_domains: seen_domains.len(),
            estimated_external_credits: 0,
            selected: Vec::new(),
            rejected,
            policy_checks: checks,
        };
    }

    // Checks 15, 16, 17: Credit ownership, spending permissions, and spending limits (ONLY for external compute!)
    // Own-worker inference costs 0 network credits!
    let external_workers: Vec<&SelectedWorker> = selected.iter().filter(|w| w.billable_external).collect();
    let estimated_external_credits: i64 = if external_workers.is_empty() {
        0
    } else {
        // Pro-rate cost across the external fraction of the quorum
        let avg: i64 = external_workers.iter().map(|w| w.estimated_credits).sum::<i64>()
            / (selected.len().max(1) as i64);
        avg.max(1)
    };

    if uses_external && estimated_external_credits > 0 {
        if !req.credit_spend_authorized {
            checks.push("FAIL[16]: subject lacks credit spending authorization for external compute".into());
            return deny("external compute requires credit spending permission".into(), checks, rejected);
        }
        if req.payer_available_credits < estimated_external_credits {
            checks.push(format!(
                "FAIL[15]: insufficient pool credits ({} available < {} required)",
                req.payer_available_credits, estimated_external_credits
            ));
            return deny("insufficient credits in payer pool".into(), checks, rejected);
        }
        if let Some(limit) = req.credit_spend_remaining_limit {
            if estimated_external_credits > limit {
                checks.push(format!(
                    "FAIL[17]: exceeds spending grant limit ({estimated_external_credits} > {limit})"
                ));
                return deny("request exceeds credit spending grant limit".into(), checks, rejected);
            }
        }
        if let Some(max_daily) = routing.max_external_spend_daily {
            if req.payer_external_spent_today + estimated_external_credits > max_daily {
                checks.push(format!(
                    "FAIL[17]: exceeds pool daily external spend cap ({} + {} > {})",
                    req.payer_external_spent_today, estimated_external_credits, max_daily
                ));
                return deny("request exceeds pool maximum external daily spend".into(), checks, rejected);
            }
        }
        checks.push(format!("OK[15-17]: external spend of {estimated_external_credits} credits authorized"));
    } else {
        checks.push("OK[15-17]: own-worker execution consumes 0 network credits".into());
    }

    checks.push(format!(
        "OK[10-19]: selected {} workers across {} trust domains (hybrid={hybrid}, external={uses_external}, public={uses_public})",
        selected.len(),
        seen_domains.len()
    ));

    PlacementEvaluation {
        authorized: true,
        summary: if uses_external {
            if hybrid {
                format!("Hybrid placement across {} workers (estimated {} external credits)", selected.len(), estimated_external_credits)
            } else {
                format!("External placement across {} workers (estimated {} credits)", selected.len(), estimated_external_credits)
            }
        } else {
            format!("Own-worker placement across {} workers (0 credits)", selected.len())
        },
        hybrid,
        uses_external_compute: uses_external,
        uses_public_network: uses_public,
        required_parties,
        distinct_trust_domains: seen_domains.len(),
        estimated_external_credits,
        selected,
        rejected,
        policy_checks: checks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pools::{PermissionTarget, PoolKind, PoolRole, personal_pool_for};

    fn mk_cand(id: &str, owner: Uuid, pool: Uuid, op: &str, public: bool) -> SchedulerWorkerCandidate {
        SchedulerWorkerCandidate {
            worker_id: id.into(),
            owner_user_id: owner,
            home_pool_id: pool,
            operator_domain: op.into(),
            online: true,
            available_slots: 2,
            memory_bytes: 8 << 30,
            disk_bytes: 32 << 30,
            models_ready: BTreeSet::from(["smollm2-135m".into()]),
            region: Some("eu-west".into()),
            latency_ms: 12.0,
            external_cost_milli_per_token: 200,
            supports_verified: true,
            accepting_external: true,
            pool_authorizations: Vec::new(),
            public_opted_in: public,
        }
    }

    #[test]
    fn local_only_rejects_external_workers_and_charges_zero_for_own() {
        let user = Uuid::new_v4();
        let ext_owner = Uuid::new_v4();
        let pool = personal_pool_for(user, Some("personal"), &BTreeSet::new());
        let ext_pool = personal_pool_for(ext_owner, Some("ext"), &BTreeSet::new());

        let req = PlacementRequest {
            subject: AuthSubject {
                user_id: user,
                service_account_id: None,
                member_pools: BTreeMap::from([(pool.id, PoolRole::Owner)]),
                member_pool_slugs: BTreeSet::from([pool.slug.clone()]),
            },
            requesting_pool: pool.clone(),
            token_scopes: BTreeSet::from(["inference".into()]),
            token_allowed_models: BTreeSet::new(),
            model_id: "smollm2-135m".into(),
            required_memory_bytes: 1 << 30,
            estimated_tokens: 100,
            payer_pool_id: pool.id,
            payer_available_credits: 0,
            payer_external_spent_today: 0,
            credit_spend_authorized: false,
            credit_spend_remaining_limit: None,
            credit_spend_allows_public: false,
            credit_spend_allowed_pools: BTreeSet::new(),
            now: Utc::now(),
        };

        // Only external workers online -> must REJECT under local_only
        let ext_cands = vec![
            mk_cand("w-ext-1", ext_owner, ext_pool.id, "op-1", true),
            mk_cand("w-ext-2", Uuid::new_v4(), ext_pool.id, "op-2", true),
            mk_cand("w-ext-3", Uuid::new_v4(), ext_pool.id, "op-3", true),
        ];
        let res = evaluate_placement(&req, &BTreeMap::new(), &[], &[], &ext_cands);
        assert!(!res.authorized);
        assert!(res.rejected.iter().all(|r| r.reason_code == "local_only_violation"));

        // Add own worker -> succeeds with 0 credits!
        let mut all = ext_cands;
        all.push(mk_cand("w-own-1", user, pool.id, "op-own", false));
        let res2 = evaluate_placement(&req, &BTreeMap::new(), &[], &[], &all);
        assert!(res2.authorized);
        assert_eq!(res2.estimated_external_credits, 0);
        assert!(!res2.uses_external_compute);
    }

    #[test]
    fn own_first_overflows_to_approved_partner_and_enforces_credit_spend_auth() {
        let user = Uuid::new_v4();
        let partner_owner = Uuid::new_v4();
        let mut pool = personal_pool_for(user, Some("company"), &BTreeSet::new());
        pool.kind = PoolKind::Team;
        let partner = personal_pool_for(partner_owner, Some("partner"), &BTreeSet::new());
        pool.routing_policy = ComputeRoutingPolicy::own_first(vec![partner.id], false, Some(500));

        let now = Utc::now();
        let grant = PermissionGrant {
            id: Uuid::new_v4(),
            pool_id: partner.id,
            target: PermissionTarget::User { user_id: user },
            permissions: BTreeSet::from([Permission::UseCompute]),
            quotas: Default::default(),
            granted_by: partner_owner,
            created_at: now,
            expires_at: None,
            revoked_at: None,
            note: "partner compute".into(),
        };

        let cands = vec![
            mk_cand("own-1", user, pool.id, "op-own", false),
            mk_cand("p-1", partner_owner, partner.id, "op-p1", false),
            mk_cand("p-2", Uuid::new_v4(), partner.id, "op-p2", false),
        ];
        let pools_map = BTreeMap::from([(pool.id, pool.clone()), (partner.id, partner.clone())]);

        let mut req = PlacementRequest {
            subject: AuthSubject {
                user_id: user,
                service_account_id: None,
                member_pools: BTreeMap::from([(pool.id, PoolRole::Owner)]),
                member_pool_slugs: BTreeSet::from([pool.slug.clone()]),
            },
            requesting_pool: pool.clone(),
            token_scopes: BTreeSet::from(["inference".into()]),
            token_allowed_models: BTreeSet::new(),
            model_id: "smollm2-135m".into(),
            required_memory_bytes: 1 << 30,
            estimated_tokens: 100,
            payer_pool_id: pool.id,
            payer_available_credits: 1000,
            payer_external_spent_today: 0,
            credit_spend_authorized: false, // NOT authorized to spend credits!
            credit_spend_remaining_limit: None,
            credit_spend_allows_public: false,
            credit_spend_allowed_pools: BTreeSet::new(),
            now,
        };

        // Without credit_spend_authorized -> rejected!
        let r1 = evaluate_placement(&req, &pools_map, &[], std::slice::from_ref(&grant), &cands);
        assert!(!r1.authorized);

        // With credit_spend_authorized -> hybrid placement succeeds across 3 distinct domains!
        req.credit_spend_authorized = true;
        let r2 = evaluate_placement(&req, &pools_map, &[], &[grant], &cands);
        assert!(r2.authorized);
        assert!(r2.hybrid);
        assert!(r2.uses_external_compute);
        assert!(!r2.uses_public_network);
        assert_eq!(r2.distinct_trust_domains, 3);
        assert!(r2.estimated_external_credits > 0);
    }
}

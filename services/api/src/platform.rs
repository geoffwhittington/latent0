//! Unified platform endpoints for `services/api` (hosted mode):
//! - Deployment context (`/v1/context`)
//! - Pools, personal pool auto-creation, team membership, cross-pool grants, routing & dry-run
//! - Tokenless cryptographic worker enrollment (`/v1/workers/enroll`)
//! - Pool-scoped stats with permission & disclosure filtering (`/v1/pools/{slug}/stats`, `/summary`)
//! - Public privacy-strict stats (`/v1/stats/public`, anonymous blocks only)
//! - Shared model catalog & management (`/v1/catalog/models`, `/v1/models/manage/*`)

use crate::{ApiError, AppState, authenticate};
use axum::Json;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use chrono::Utc;
use latent0_platform::enrollment::WorkerEnrollmentRequest;
use latent0_platform::models::{build_catalog, resolve_registry_dir};
use latent0_platform::pools::{
    AuthSubject, GrantQuotas, Permission, PermissionGrant, PermissionTarget, Pool, PoolContributionPolicy,
    PoolKind, PoolMember, PoolRole, WorkerDisclosurePolicy,
    evaluate_pool_access, normalize_slug,
};
use latent0_platform::routing::{ComputeRoutingPolicy, PlacementRequest, SchedulerWorkerCandidate, evaluate_placement};
use latent0_platform::stats::{
    CoarseWorkerState, PhysicalWorkerTelemetry, PoolDashboardSummary, PoolWorkerQuery, ScopeActivityCounters,
    project_pool_stats, project_public_stats,
};
use serde::Deserialize;
use serde_json::{Value, json};
use sqlx::Row;
use std::collections::{BTreeMap, BTreeSet};
use uuid::Uuid;

/// `GET /v1/context`: trusted backend-provided deployment context for the shared frontend.
pub async fn get_context() -> Json<Value> {
    let mode = std::env::var("LATENT0_DEPLOYMENT_MODE")
        .ok()
        .filter(|m| matches!(m.as_str(), "hosted" | "local" | "desktop"))
        .unwrap_or_else(|| "hosted".into());
    Json(json!({
        "mode": mode,
        "local_setup_required": false,
        "default_pool_slug": if mode == "hosted" { Value::Null } else { json!("personal") },
        "version": env!("CARGO_PKG_VERSION"),
        "features": {
            "marketing": mode == "hosted",
            "docs": mode == "hosted",
            "pricing": mode == "hosted",
            "local_runtime_controls": mode != "hosted",
            "public_stats": true,
            "pool_stats": true,
            "model_management": true,
        }
    }))
}

#[allow(dead_code)]
/// Ensure a user has a personal pool (idempotent).
pub async fn ensure_personal_pool(db: &sqlx::PgPool, user_id: Uuid) -> Result<Uuid, ApiError> {
    if let Some(id) = sqlx::query_scalar::<_, Uuid>(
        "SELECT id FROM pools WHERE owner_user_id=$1 AND kind='personal' LIMIT 1",
    )
    .bind(user_id)
    .fetch_optional(db)
    .await
    .map_err(ApiError::internal)?
    {
        return Ok(id);
    }
    let short = &user_id.simple().to_string()[..8];
    let slug = format!("personal-{short}");
    let pool_id = Uuid::new_v4();
    let contrib_policy_json = json!({
        "allow_public_contributions": false,
        "allow_public_serving": true,
    });
    let routing_policy = ComputeRoutingPolicy {
        mode: latent0_platform::routing::RoutingMode::OwnThenPublic,
        public_network_enabled: true,
        allow_hybrid: true,
        ..ComputeRoutingPolicy::default()
    };
    let routing_json = serde_json::to_value(&routing_policy).map_err(ApiError::internal)?;
    let mut tx = db.begin().await.map_err(ApiError::internal)?;
    sqlx::query(
        "INSERT INTO pools (id, slug, name, description, kind, owner_user_id, contribution_policy, routing_policy)
         VALUES ($1, $2, 'Personal', 'Personal compute pool', 'personal', $3, $4, $5)
         ON CONFLICT (slug) DO NOTHING",
    )
    .bind(pool_id)
    .bind(&slug)
    .bind(user_id)
    .bind(&contrib_policy_json)
    .bind(&routing_json)
    .execute(&mut *tx)
    .await
    .map_err(ApiError::internal)?;
    let actual_id: Uuid = sqlx::query_scalar(
        "SELECT id FROM pools WHERE owner_user_id=$1 AND kind='personal' LIMIT 1",
    )
    .bind(user_id)
    .fetch_one(&mut *tx)
    .await
    .map_err(ApiError::internal)?;
    sqlx::query(
        "INSERT INTO pool_members (pool_id, user_id, role) VALUES ($1, $2, 'owner') ON CONFLICT DO NOTHING",
    )
    .bind(actual_id)
    .bind(user_id)
    .execute(&mut *tx)
    .await
    .map_err(ApiError::internal)?;
    tx.commit().await.map_err(ApiError::internal)?;
    Ok(actual_id)
}

fn parse_role(s: &str) -> PoolRole {
    match s {
        "owner" => PoolRole::Owner,
        "administrator" => PoolRole::Administrator,
        "operator" => PoolRole::Operator,
        "developer" => PoolRole::Developer,
        _ => PoolRole::Viewer,
    }
}

fn parse_kind(s: &str) -> PoolKind {
    match s {
        "personal" => PoolKind::Personal,
        "team" => PoolKind::Team,
        "community" => PoolKind::Community,
        _ => PoolKind::Public,
    }
}

fn parse_perm(s: &str) -> Option<Permission> {
    serde_json::from_value(Value::String(s.to_owned())).ok()
}

/// Deterministic system account that owns anonymous `--public` volunteer workers (uncredited).
pub const PUBLIC_VOLUNTEER_USER_ID: Uuid = Uuid::from_u128(1);
/// Deterministic system pool for the Public Latent0 Network (`slug = "public"`).
pub const PUBLIC_POOL_ID: Uuid = Uuid::from_u128(2);

/// Ensure the well-known `"public"` pool (and anonymous volunteer system account) exist.
pub async fn ensure_public_pool(db: &sqlx::PgPool) -> Result<Pool, ApiError> {
    if let Some(p) = load_pool_by_slug(db, "public").await? {
        return Ok(p);
    }
    sqlx::query(
        "INSERT INTO users (id, email) VALUES ($1, 'public-volunteers@latent0.internal')
         ON CONFLICT DO NOTHING",
    )
    .bind(PUBLIC_VOLUNTEER_USER_ID)
    .execute(db)
    .await
    .map_err(ApiError::internal)?;
    let contrib_json = json!({
        "allow_public_contributions": true,
        "allow_public_serving": true,
        "require_approval": false,
        "allowed_contributor_pool_ids": []
    });
    let routing_json = json!({
        "mode": "public_only",
        "priority": [{"target": "public_network"}],
        "allowed_pool_ids": [],
        "public_network_enabled": true,
        "allow_hybrid": true,
        "fallback": {"action": "reject"},
        "max_external_spend_daily": 0,
        "revocation_policy": "cancel_and_settle_completed"
    });
    sqlx::query(
        "INSERT INTO pools (id, slug, name, description, kind, owner_user_id, allow_public_contributions, contribution_policy, routing_policy)
         VALUES ($1, 'public', 'Public Latent0 Network', 'Open public private-inference network', 'public', $2, true, $3, $4)
         ON CONFLICT (slug) DO NOTHING",
    )
    .bind(PUBLIC_POOL_ID)
    .bind(PUBLIC_VOLUNTEER_USER_ID)
    .bind(&contrib_json)
    .bind(&routing_json)
    .execute(db)
    .await
    .map_err(ApiError::internal)?;
    load_pool_by_slug(db, "public")
        .await?
        .ok_or_else(|| ApiError::internal(anyhow::anyhow!("public pool missing after ensure")))
}

fn row_to_pool(r: sqlx::postgres::PgRow) -> Pool {
    let kind = parse_kind(r.get::<String, _>("kind").as_str());
    let mut contribution_policy: PoolContributionPolicy = r
        .try_get::<Value, _>("contribution_policy")
        .ok()
        .and_then(|v| serde_json::from_value(v).ok())
        .unwrap_or_default();
    contribution_policy.allow_public_contributions = r.get("allow_public_contributions");
    contribution_policy.require_approval = r.get("require_worker_approval");
    if kind == PoolKind::Public {
        contribution_policy.allow_public_serving = true;
    }
    Pool {
        id: r.get("id"),
        slug: r.get("slug"),
        name: r.get("name"),
        description: r.get("description"),
        kind,
        owner_user_id: r.get("owner_user_id"),
        contribution_policy,
        model_policy: serde_json::from_value(r.get("model_policy")).unwrap_or_default(),
        security_policy: serde_json::from_value(r.get("security_policy")).unwrap_or_default(),
        routing_policy: serde_json::from_value(r.get("routing_policy")).unwrap_or_default(),
        network_restrictions: serde_json::from_value(r.get("network_restrictions")).unwrap_or_default(),
        created_at: r.get("created_at"),
        updated_at: r.get("updated_at"),
    }
}

async fn load_pool_by_id(db: &sqlx::PgPool, pool_id: Uuid) -> Result<Option<Pool>, ApiError> {
    let row = sqlx::query(
        "SELECT id, slug, name, description, kind, owner_user_id, allow_public_contributions,
                require_worker_approval, contribution_policy, model_policy, security_policy, routing_policy,
                network_restrictions, created_at, updated_at
         FROM pools WHERE id=$1",
    )
    .bind(pool_id)
    .fetch_optional(db)
    .await
    .map_err(ApiError::internal)?;
    Ok(row.map(row_to_pool))
}

async fn load_pool_by_slug(db: &sqlx::PgPool, slug: &str) -> Result<Option<Pool>, ApiError> {
    let row = sqlx::query(
        "SELECT id, slug, name, description, kind, owner_user_id, allow_public_contributions,
                require_worker_approval, contribution_policy, model_policy, security_policy, routing_policy,
                network_restrictions, created_at, updated_at
         FROM pools WHERE slug=$1",
    )
    .bind(slug)
    .fetch_optional(db)
    .await
    .map_err(ApiError::internal)?;
    Ok(row.map(row_to_pool))
}

/// Resolve a pool slug for an authenticated user.
/// Users explicitly create pools on hosted; `"personal"` resolves only if the user already has one.
async fn load_pool_for_user(db: &sqlx::PgPool, user_id: Uuid, slug: &str) -> Result<Option<Pool>, ApiError> {
    if slug == "personal" {
        if let Some(id) = sqlx::query_scalar::<_, Uuid>(
            "SELECT id FROM pools WHERE owner_user_id=$1 AND kind='personal' LIMIT 1",
        )
        .bind(user_id)
        .fetch_optional(db)
        .await
        .map_err(ApiError::internal)?
        {
            return load_pool_by_id(db, id).await;
        }
    }
    load_pool_by_slug(db, slug).await
}

async fn load_subject(db: &sqlx::PgPool, user_id: Uuid) -> Result<AuthSubject, ApiError> {
    let rows = sqlx::query(
        "SELECT m.pool_id, m.role, p.slug
         FROM pool_members m JOIN pools p ON p.id = m.pool_id
         WHERE m.user_id=$1",
    )
    .bind(user_id)
    .fetch_all(db)
    .await
    .map_err(ApiError::internal)?;
    let mut member_pools = BTreeMap::new();
    let mut member_pool_slugs = BTreeSet::new();
    for r in rows {
        member_pools.insert(r.get("pool_id"), parse_role(r.get::<String, _>("role").as_str()));
        member_pool_slugs.insert(r.get("slug"));
    }
    Ok(AuthSubject {
        user_id,
        service_account_id: None,
        member_pools,
        member_pool_slugs,
    })
}

async fn load_pool_members_and_grants(
    db: &sqlx::PgPool,
    pool_id: Uuid,
) -> Result<(Vec<PoolMember>, Vec<PermissionGrant>), ApiError> {
    let m_rows = sqlx::query(
        "SELECT pool_id, user_id, role, extra_permissions, denied_permissions, invited_by, joined_at
         FROM pool_members WHERE pool_id=$1",
    )
    .bind(pool_id)
    .fetch_all(db)
    .await
    .map_err(ApiError::internal)?;
    let members = m_rows
        .into_iter()
        .map(|r| PoolMember {
            pool_id: r.get("pool_id"),
            user_id: r.get("user_id"),
            role: parse_role(r.get::<String, _>("role").as_str()),
            extra_permissions: r
                .get::<Vec<String>, _>("extra_permissions")
                .iter()
                .filter_map(|s| parse_perm(s))
                .collect(),
            denied_permissions: r
                .get::<Vec<String>, _>("denied_permissions")
                .iter()
                .filter_map(|s| parse_perm(s))
                .collect(),
            invited_by: r.get("invited_by"),
            joined_at: r.get("joined_at"),
        })
        .collect();

    let g_rows = sqlx::query(
        "SELECT id, pool_id, target, permissions, quotas, granted_by, note, created_at, expires_at, revoked_at
         FROM pool_permission_grants WHERE pool_id=$1",
    )
    .bind(pool_id)
    .fetch_all(db)
    .await
    .map_err(ApiError::internal)?;
    let mut grants = Vec::new();
    for r in g_rows {
        let Ok(target) = serde_json::from_value::<PermissionTarget>(r.get("target")) else { continue };
        let quotas = serde_json::from_value::<GrantQuotas>(r.get("quotas")).unwrap_or_default();
        let perms = r
            .get::<Vec<String>, _>("permissions")
            .iter()
            .filter_map(|s| parse_perm(s))
            .collect();
        grants.push(PermissionGrant {
            id: r.get("id"),
            pool_id: r.get("pool_id"),
            target,
            permissions: perms,
            quotas,
            granted_by: r.get("granted_by"),
            created_at: r.get("created_at"),
            expires_at: r.get("expires_at"),
            revoked_at: r.get("revoked_at"),
            note: r.get("note"),
        });
    }
    Ok((members, grants))
}

/// `GET /v1/pools`: list pools visible to the authenticated user (explicit pool creation — never auto-creates a default pool).
pub async fn list_pools(State(state): State<AppState>, headers: HeaderMap) -> Result<Json<Value>, ApiError> {
    let p = authenticate(&state, &headers, &["user", "api"]).await?;
    let rows = sqlx::query(
        "SELECT p.id, p.slug, p.name, p.description, p.kind, p.owner_user_id,
                p.allow_public_contributions, p.contribution_policy, p.routing_policy, p.model_policy, p.created_at
         FROM pools p
         WHERE p.owner_user_id = $1
            OR EXISTS (SELECT 1 FROM pool_members m WHERE m.pool_id = p.id AND m.user_id = $1)
         ORDER BY (p.kind = 'personal') DESC, p.created_at ASC",
    )
    .bind(p.user_id)
    .fetch_all(&state.db)
    .await
    .map_err(ApiError::internal)?;
    let data: Vec<Value> = rows
        .into_iter()
        .map(|r| {
            let kind = r.get::<String, _>("kind");
            let cpol = r.get::<Value, _>("contribution_policy");
            let allow_public_serving = kind == "public"
                || cpol
                    .get("allow_public_serving")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
            let rpol = r.get::<Value, _>("routing_policy");
            let allow_public_outbound = kind == "public"
                || rpol
                    .get("public_network_enabled")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
            json!({
                "id": r.get::<Uuid, _>("id"),
                "slug": r.get::<String, _>("slug"),
                "name": r.get::<String, _>("name"),
                "description": r.get::<String, _>("description"),
                "kind": kind,
                "owner_user_id": r.get::<Uuid, _>("owner_user_id"),
                "allow_public_contributions": r.get::<bool, _>("allow_public_contributions"),
                "allow_public_serving": allow_public_serving,
                "allow_public_outbound": allow_public_outbound,
                "contribution_policy": cpol,
                "routing_policy": rpol,
                "model_policy": r.get::<Value, _>("model_policy"),
                "created_at": r.get::<chrono::DateTime<Utc>, _>("created_at"),
            })
        })
        .collect();
    Ok(Json(json!({ "data": data })))
}

#[derive(Deserialize)]
pub struct CreatePoolBody {
    pub name: String,
    pub slug: Option<String>,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_team")]
    pub kind: String,
    #[serde(default)]
    pub allow_public_contributions: bool,
    /// Optional pool-dictated toggle controlling whether idle workers in this pool may also serve
    /// public network requests (and earn credits). Defaults to false (private pool workers).
    #[serde(default)]
    pub allow_public_serving: Option<bool>,
    /// Optional initial routing policy. Defaults to `own_first` (own pool first, then approved
    /// partner pools; private, $0 cost, no public overflow unless explicitly enabled).
    #[serde(default)]
    pub routing_policy: Option<ComputeRoutingPolicy>,
}

fn default_team() -> String {
    "team".into()
}

/// Ensure a pool has its single built-in contribution key (`l0_pcontrib_*`),
/// backfilling lazily for any existing pools created before migration 0025.
async fn ensure_pool_contribution_key(
    db: &sqlx::PgPool,
    pool_id: Uuid,
    actor_user_id: Uuid,
) -> Result<String, ApiError> {
    let existing: Option<Option<String>> =
        sqlx::query_scalar("SELECT contribution_key FROM pools WHERE id=$1")
            .bind(pool_id)
            .fetch_optional(db)
            .await
            .map_err(ApiError::internal)?;
    if let Some(Some(key)) = existing {
        if !key.trim().is_empty() {
            return Ok(key);
        }
    }
    let raw = latent0_platform::store::generate_token("pcontrib");
    let mut tx = db.begin().await.map_err(ApiError::internal)?;
    sqlx::query(
        "INSERT INTO pool_contribution_tokens (id, pool_id, label, token_hash, created_by)
         VALUES ($1, $2, 'Pool contribution key', $3, $4)",
    )
    .bind(Uuid::new_v4())
    .bind(pool_id)
    .bind(crate::hash_token(&raw).to_vec())
    .bind(actor_user_id)
    .execute(&mut *tx)
    .await
    .map_err(ApiError::internal)?;
    sqlx::query("UPDATE pools SET contribution_key=$2, updated_at=now() WHERE id=$1")
        .bind(pool_id)
        .bind(&raw)
        .execute(&mut *tx)
        .await
        .map_err(ApiError::internal)?;
    tx.commit().await.map_err(ApiError::internal)?;
    Ok(raw)
}

/// `POST /v1/pools`: create a team or community pool with its built-in contribution key.
pub async fn create_pool(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<CreatePoolBody>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let p = authenticate(&state, &headers, &["user"]).await?;
    let slug = normalize_slug(body.slug.as_deref().unwrap_or(&body.name))
        .map_err(|e| ApiError::bad(&e.to_string()))?;
    let kind = match body.kind.as_str() {
        "personal" | "team" | "community" => body.kind.as_str(),
        _ => return Err(ApiError::bad("kind must be 'personal', 'team', or 'community'")),
    };
    let pool_id = Uuid::new_v4();
    let contrib_key = latent0_platform::store::generate_token("pcontrib");
    let is_personal = kind == "personal";
    let routing_policy = body.routing_policy.unwrap_or_else(|| ComputeRoutingPolicy {
        mode: if is_personal {
            latent0_platform::routing::RoutingMode::OwnThenPublic
        } else {
            latent0_platform::routing::RoutingMode::OwnFirst
        },
        public_network_enabled: is_personal,
        allow_hybrid: is_personal,
        ..ComputeRoutingPolicy::default()
    });
    let routing_json = serde_json::to_value(&routing_policy).map_err(ApiError::internal)?;
    let allow_public_serving = body.allow_public_serving.unwrap_or(is_personal);
    let contrib_policy_json = json!({
        "allow_public_contributions": body.allow_public_contributions,
        "allow_public_serving": allow_public_serving,
    });
    let mut tx = state.db.begin().await.map_err(ApiError::internal)?;
    let res = sqlx::query(
        "INSERT INTO pools (id, slug, name, description, kind, owner_user_id, allow_public_contributions, contribution_policy, routing_policy, contribution_key)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)",
    )
    .bind(pool_id)
    .bind(&slug)
    .bind(body.name.trim())
    .bind(body.description.trim())
    .bind(kind)
    .bind(p.user_id)
    .bind(body.allow_public_contributions)
    .bind(&contrib_policy_json)
    .bind(&routing_json)
    .bind(&contrib_key)
    .execute(&mut *tx)
    .await;
    if let Err(err) = res {
        if err.as_database_error().and_then(|d| d.code()).is_some_and(|c| c == "23505") {
            return Err(ApiError::conflict("a pool with that slug already exists"));
        }
        return Err(ApiError::internal(err));
    }
    sqlx::query("INSERT INTO pool_members (pool_id, user_id, role) VALUES ($1, $2, 'owner')")
        .bind(pool_id)
        .bind(p.user_id)
        .execute(&mut *tx)
        .await
        .map_err(ApiError::internal)?;
    sqlx::query(
        "INSERT INTO pool_contribution_tokens (id, pool_id, label, token_hash, created_by)
         VALUES ($1, $2, 'Pool contribution key', $3, $4)",
    )
    .bind(Uuid::new_v4())
    .bind(pool_id)
    .bind(crate::hash_token(&contrib_key).to_vec())
    .bind(p.user_id)
    .execute(&mut *tx)
    .await
    .map_err(ApiError::internal)?;
    sqlx::query("INSERT INTO pool_audit_log (id, pool_id, actor_user_id, action, detail) VALUES ($1,$2,$3,'pool.created',$4)")
        .bind(Uuid::new_v4())
        .bind(pool_id)
        .bind(p.user_id)
        .bind(json!({"slug": slug, "kind": kind}))
        .execute(&mut *tx)
        .await
        .map_err(ApiError::internal)?;
    tx.commit().await.map_err(ApiError::internal)?;
    Ok((
        StatusCode::CREATED,
        Json(json!({
            "id": pool_id,
            "slug": slug,
            "name": body.name.trim(),
            "description": body.description.trim(),
            "kind": kind,
            "owner_user_id": p.user_id,
            "allow_public_contributions": body.allow_public_contributions,
            "allow_public_serving": allow_public_serving,
            "routing_policy": routing_json,
            "contribution_key": contrib_key,
        })),
    ))
}

/// `GET /v1/pools/{slug}`: pool detail + viewer's effective permissions + pool contribution key (for managers).
pub async fn get_pool(
    State(state): State<AppState>,
    Path(slug): Path<String>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let p = authenticate(&state, &headers, &["user", "api"]).await?;
    let pool = load_pool_for_user(&state.db, p.user_id, &slug).await?.ok_or_else(ApiError::not_found)?;
    let subj = load_subject(&state.db, p.user_id).await?;
    let (members, grants) = load_pool_members_and_grants(&state.db, pool.id).await?;
    let access = evaluate_pool_access(&pool, &subj, &members, &grants, Utc::now());
    if access.permissions.is_empty() {
        return Err(ApiError(StatusCode::FORBIDDEN, "no access to pool".into()));
    }
    let contribution_key = if access.has(Permission::ManageWorkers) || access.has(Permission::ManagePoolConfig) {
        Some(ensure_pool_contribution_key(&state.db, pool.id, p.user_id).await?)
    } else {
        None
    };
    Ok(Json(json!({
        "pool": pool,
        "contribution_key": contribution_key,
        "effective_permissions": access.permissions,
        "member_count": members.len(),
        "grant_count": grants.iter().filter(|g| g.is_active(Utc::now())).count(),
    })))
}

/// `POST /v1/pools/{slug}/contribution-key/rotate`: revoke old contribution key(s) and issue one fresh key.
pub async fn rotate_pool_contribution_key(
    State(state): State<AppState>,
    Path(slug): Path<String>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let p = authenticate(&state, &headers, &["user"]).await?;
    let pool = load_pool_for_user(&state.db, p.user_id, &slug).await?.ok_or_else(ApiError::not_found)?;
    let subj = load_subject(&state.db, p.user_id).await?;
    let (members, grants) = load_pool_members_and_grants(&state.db, pool.id).await?;
    let access = evaluate_pool_access(&pool, &subj, &members, &grants, Utc::now());
    if !access.has(Permission::ManageWorkers) && !access.has(Permission::ManagePoolConfig) {
        return Err(ApiError(StatusCode::FORBIDDEN, "ManageWorkers or ManagePoolConfig permission required".into()));
    }
    let raw = latent0_platform::store::generate_token("pcontrib");
    let mut tx = state.db.begin().await.map_err(ApiError::internal)?;
    sqlx::query("UPDATE pool_contribution_tokens SET revoked_at=now() WHERE pool_id=$1 AND revoked_at IS NULL")
        .bind(pool.id)
        .execute(&mut *tx)
        .await
        .map_err(ApiError::internal)?;
    sqlx::query(
        "INSERT INTO pool_contribution_tokens (id, pool_id, label, token_hash, created_by)
         VALUES ($1, $2, 'Pool contribution key', $3, $4)",
    )
    .bind(Uuid::new_v4())
    .bind(pool.id)
    .bind(crate::hash_token(&raw).to_vec())
    .bind(p.user_id)
    .execute(&mut *tx)
    .await
    .map_err(ApiError::internal)?;
    sqlx::query("UPDATE pools SET contribution_key=$2, updated_at=now() WHERE id=$1")
        .bind(pool.id)
        .bind(&raw)
        .execute(&mut *tx)
        .await
        .map_err(ApiError::internal)?;
    sqlx::query("INSERT INTO pool_audit_log (id, pool_id, actor_user_id, action, detail) VALUES ($1,$2,$3,'pool.contribution_key_rotated',$4)")
        .bind(Uuid::new_v4())
        .bind(pool.id)
        .bind(p.user_id)
        .bind(json!({"slug": pool.slug}))
        .execute(&mut *tx)
        .await
        .map_err(ApiError::internal)?;
    tx.commit().await.map_err(ApiError::internal)?;
    Ok(Json(json!({
        "pool_id": pool.id,
        "pool_slug": pool.slug,
        "contribution_key": raw,
    })))
}

#[derive(Deserialize, Default)]
pub struct CreatePoolApiKeyBody {
    #[serde(default)]
    pub label: String,
}

/// `GET /v1/pools/{slug}/api-keys`: list active API keys scoped to this pool.
pub async fn list_pool_api_keys(
    State(state): State<AppState>,
    Path(slug): Path<String>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let p = authenticate(&state, &headers, &["user"]).await?;
    let pool = load_pool_for_user(&state.db, p.user_id, &slug).await?.ok_or_else(ApiError::not_found)?;
    let subj = load_subject(&state.db, p.user_id).await?;
    let (members, grants) = load_pool_members_and_grants(&state.db, pool.id).await?;
    let access = evaluate_pool_access(&pool, &subj, &members, &grants, Utc::now());
    if !access.has(Permission::UseCompute) && !access.has(Permission::ManagePoolConfig) {
        return Err(ApiError(StatusCode::FORBIDDEN, "UseCompute or ManagePoolConfig permission required".into()));
    }
    let rows = sqlx::query(
        "SELECT id, label, scopes, created_at
         FROM tokens
         WHERE pool_id=$1 AND kind='api' AND revoked_at IS NULL
         ORDER BY created_at DESC",
    )
    .bind(pool.id)
    .fetch_all(&state.db)
    .await
    .map_err(ApiError::internal)?;
    let data: Vec<Value> = rows
        .into_iter()
        .map(|r| {
            json!({
                "id": r.get::<Uuid, _>("id"),
                "token_id": r.get::<Uuid, _>("id"),
                "pool_id": pool.id,
                "pool_slug": pool.slug,
                "label": r.get::<String, _>("label"),
                "scopes": r.get::<Vec<String>, _>("scopes"),
                "created_at": r.get::<chrono::DateTime<Utc>, _>("created_at"),
            })
        })
        .collect();
    Ok(Json(json!({ "object": "list", "pool_id": pool.id, "pool_slug": pool.slug, "data": data })))
}

/// `POST /v1/pools/{slug}/api-keys`: create an inference API key scoped to this pool.
pub async fn create_pool_api_key(
    State(state): State<AppState>,
    Path(slug): Path<String>,
    headers: HeaderMap,
    Json(body): Json<CreatePoolApiKeyBody>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let p = authenticate(&state, &headers, &["user"]).await?;
    let pool = load_pool_for_user(&state.db, p.user_id, &slug).await?.ok_or_else(ApiError::not_found)?;
    let subj = load_subject(&state.db, p.user_id).await?;
    let (members, grants) = load_pool_members_and_grants(&state.db, pool.id).await?;
    let access = evaluate_pool_access(&pool, &subj, &members, &grants, Utc::now());
    if !access.has(Permission::UseCompute) && !access.has(Permission::ManagePoolConfig) {
        return Err(ApiError(StatusCode::FORBIDDEN, "UseCompute or ManagePoolConfig permission required".into()));
    }
    let label = if body.label.trim().is_empty() {
        format!("{} API key", pool.name)
    } else {
        crate::checked_label(body.label)?
    };
    let token_id = Uuid::new_v4();
    let raw = crate::random_token("api");
    sqlx::query(
        "INSERT INTO tokens (id, user_id, kind, label, token_hash, scopes, pool_id)
         VALUES ($1, $2, 'api', $3, $4, ARRAY['inference']::text[], $5)",
    )
    .bind(token_id)
    .bind(p.user_id)
    .bind(&label)
    .bind(crate::hash_token(&raw).to_vec())
    .bind(pool.id)
    .execute(&state.db)
    .await
    .map_err(ApiError::internal)?;
    Ok((
        StatusCode::CREATED,
        Json(json!({
            "id": token_id,
            "token_id": token_id,
            "token": raw,
            "label": label,
            "pool_id": pool.id,
            "pool_slug": pool.slug,
        })),
    ))
}

/// `DELETE /v1/pools/{slug}/api-keys/{token_id}`: revoke a pool-scoped API key.
pub async fn revoke_pool_api_key(
    State(state): State<AppState>,
    Path((slug, token_id)): Path<(String, Uuid)>,
    headers: HeaderMap,
) -> Result<StatusCode, ApiError> {
    let p = authenticate(&state, &headers, &["user"]).await?;
    let pool = load_pool_for_user(&state.db, p.user_id, &slug).await?.ok_or_else(ApiError::not_found)?;
    let subj = load_subject(&state.db, p.user_id).await?;
    let (members, grants) = load_pool_members_and_grants(&state.db, pool.id).await?;
    let access = evaluate_pool_access(&pool, &subj, &members, &grants, Utc::now());
    if !access.has(Permission::UseCompute) && !access.has(Permission::ManagePoolConfig) {
        return Err(ApiError(StatusCode::FORBIDDEN, "UseCompute or ManagePoolConfig permission required".into()));
    }
    let updated = sqlx::query(
        "UPDATE tokens SET revoked_at=now() WHERE id=$1 AND pool_id=$2 AND kind='api' AND revoked_at IS NULL",
    )
    .bind(token_id)
    .bind(pool.id)
    .execute(&state.db)
    .await
    .map_err(ApiError::internal)?;
    if updated.rows_affected() == 0 {
        return Err(ApiError::not_found());
    }
    Ok(StatusCode::NO_CONTENT)
}

#[derive(Deserialize)]
pub struct UpdatePoolRoutingBody {
    #[serde(flatten)]
    pub policy: ComputeRoutingPolicy,
    /// Optional pool-dictated toggle controlling whether workers enrolled in this pool may also
    /// serve public network requests (earning credits). Controlled strictly by the pool.
    #[serde(default)]
    pub allow_public_serving: Option<bool>,
}

/// `PUT /v1/pools/{slug}/routing`: update pool routing policy (and optional public-serving policy).
pub async fn update_pool_routing(
    State(state): State<AppState>,
    Path(slug): Path<String>,
    headers: HeaderMap,
    Json(body): Json<UpdatePoolRoutingBody>,
) -> Result<Json<Value>, ApiError> {
    let p = authenticate(&state, &headers, &["user"]).await?;
    let mut pool = load_pool_for_user(&state.db, p.user_id, &slug).await?.ok_or_else(ApiError::not_found)?;
    let subj = load_subject(&state.db, p.user_id).await?;
    let (members, grants) = load_pool_members_and_grants(&state.db, pool.id).await?;
    let access = evaluate_pool_access(&pool, &subj, &members, &grants, Utc::now());
    if !access.has(Permission::ManagePoolConfig) {
        return Err(ApiError(StatusCode::FORBIDDEN, "ManagePoolConfig permission required".into()));
    }
    let val = serde_json::to_value(&body.policy).map_err(ApiError::internal)?;
    if let Some(allow_serving) = body.allow_public_serving {
        pool.contribution_policy.allow_public_serving = allow_serving || pool.kind == PoolKind::Public;
        let cpol = serde_json::to_value(&pool.contribution_policy).map_err(ApiError::internal)?;
        sqlx::query("UPDATE pools SET routing_policy=$2, contribution_policy=$3, updated_at=now() WHERE id=$1")
            .bind(pool.id)
            .bind(&val)
            .bind(&cpol)
            .execute(&state.db)
            .await
            .map_err(ApiError::internal)?;
        // Immediately synchronize connected pool workers' public_opted_in & `pool:network` capability
        // so the pool's policy takes effect right away without restarting CLI or desktop workers.
        if pool.contribution_policy.allow_public_serving {
            sqlx::query(
                "UPDATE workers
                 SET public_opted_in = true,
                     capabilities = CASE
                         WHEN capabilities ? 'pool:network' THEN capabilities
                         ELSE capabilities || '[\"pool:network\"]'::jsonb
                     END
                 WHERE home_pool_id = $1",
            )
            .bind(pool.id)
            .execute(&state.db)
            .await
            .map_err(ApiError::internal)?;
        } else {
            sqlx::query(
                "UPDATE workers
                 SET public_opted_in = false,
                     capabilities = COALESCE(
                         (SELECT jsonb_agg(e) FROM jsonb_array_elements(capabilities) AS e WHERE e <> '\"pool:network\"'::jsonb),
                         '[]'::jsonb
                     )
                 WHERE home_pool_id = $1",
            )
            .bind(pool.id)
            .execute(&state.db)
            .await
            .map_err(ApiError::internal)?;
        }
    } else {
        sqlx::query("UPDATE pools SET routing_policy=$2, updated_at=now() WHERE id=$1")
            .bind(pool.id)
            .bind(&val)
            .execute(&state.db)
            .await
            .map_err(ApiError::internal)?;
    }
    Ok(Json(json!({
        "pool_id": pool.id,
        "slug": pool.slug,
        "routing_policy": body.policy,
        "allow_public_serving": pool.contribution_policy.allow_public_serving,
    })))
}

#[derive(Deserialize)]
pub struct CreateGrantBody {
    pub target: PermissionTarget,
    pub permissions: BTreeSet<Permission>,
    #[serde(default)]
    pub quotas: GrantQuotas,
    #[serde(default)]
    pub expires_at: Option<chrono::DateTime<Utc>>,
    #[serde(default)]
    pub note: String,
}

/// `POST /v1/pools/{slug}/grants`: create an explicit cross-pool permission grant.
pub async fn create_pool_grant(
    State(state): State<AppState>,
    Path(slug): Path<String>,
    headers: HeaderMap,
    Json(body): Json<CreateGrantBody>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let p = authenticate(&state, &headers, &["user"]).await?;
    let pool = load_pool_for_user(&state.db, p.user_id, &slug).await?.ok_or_else(ApiError::not_found)?;
    let subj = load_subject(&state.db, p.user_id).await?;
    let (members, grants) = load_pool_members_and_grants(&state.db, pool.id).await?;
    let access = evaluate_pool_access(&pool, &subj, &members, &grants, Utc::now());
    if !access.has(Permission::ManageMembers) && !access.has(Permission::ManagePoolConfig) {
        return Err(ApiError(StatusCode::FORBIDDEN, "ManageMembers permission required".into()));
    }
    if body.permissions.is_empty() {
        return Err(ApiError::bad("at least one permission is required"));
    }
    let id = Uuid::new_v4();
    let perm_strs: Vec<String> = body
        .permissions
        .iter()
        .filter_map(|perm| serde_json::to_value(perm).ok().and_then(|v| v.as_str().map(str::to_owned)))
        .collect();
    sqlx::query(
        "INSERT INTO pool_permission_grants (id, pool_id, target, permissions, quotas, granted_by, note, expires_at)
         VALUES ($1,$2,$3,$4,$5,$6,$7,$8)",
    )
    .bind(id)
    .bind(pool.id)
    .bind(serde_json::to_value(&body.target).map_err(ApiError::internal)?)
    .bind(&perm_strs)
    .bind(serde_json::to_value(&body.quotas).map_err(ApiError::internal)?)
    .bind(p.user_id)
    .bind(&body.note)
    .bind(body.expires_at)
    .execute(&state.db)
    .await
    .map_err(ApiError::internal)?;
    Ok((StatusCode::CREATED, Json(json!({"id": id, "pool_id": pool.id, "permissions": perm_strs}))))
}

/// `DELETE /v1/pools/{slug}/grants/{grant_id}`: revoke a grant immediately.
pub async fn revoke_pool_grant(
    State(state): State<AppState>,
    Path((slug, grant_id)): Path<(String, Uuid)>,
    headers: HeaderMap,
) -> Result<StatusCode, ApiError> {
    let p = authenticate(&state, &headers, &["user"]).await?;
    let pool = load_pool_for_user(&state.db, p.user_id, &slug).await?.ok_or_else(ApiError::not_found)?;
    let subj = load_subject(&state.db, p.user_id).await?;
    let (members, grants) = load_pool_members_and_grants(&state.db, pool.id).await?;
    let access = evaluate_pool_access(&pool, &subj, &members, &grants, Utc::now());
    if !access.has(Permission::ManageMembers) && !access.has(Permission::ManagePoolConfig) {
        return Err(ApiError(StatusCode::FORBIDDEN, "ManageMembers permission required".into()));
    }
    sqlx::query("UPDATE pool_permission_grants SET revoked_at=now() WHERE id=$1 AND pool_id=$2")
        .bind(grant_id)
        .bind(pool.id)
        .execute(&state.db)
        .await
        .map_err(ApiError::internal)?;
    Ok(StatusCode::NO_CONTENT)
}

fn validate_assignable_role(raw: &str) -> Result<&'static str, ApiError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "administrator" | "admin" => Ok("administrator"),
        "operator" => Ok("operator"),
        "developer" | "dev" | "member" => Ok("developer"),
        "viewer" => Ok("viewer"),
        "owner" => Err(ApiError::bad("owner role cannot be assigned directly")),
        other => Err(ApiError(
            StatusCode::BAD_REQUEST,
            format!(
                "invalid role '{other}'; expected administrator, operator, developer, or viewer"
            ),
        )),
    }
}

/// `GET /v1/pools/{slug}/members`: list members of a pool along with whether the caller can manage them.
pub async fn list_pool_members(
    State(state): State<AppState>,
    Path(slug): Path<String>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let p = authenticate(&state, &headers, &["user"]).await?;
    let pool = load_pool_for_user(&state.db, p.user_id, &slug)
        .await?
        .ok_or_else(ApiError::not_found)?;
    let subj = load_subject(&state.db, p.user_id).await?;
    let (members, grants) = load_pool_members_and_grants(&state.db, pool.id).await?;
    let access = evaluate_pool_access(&pool, &subj, &members, &grants, Utc::now());
    if !access.has(Permission::ViewStats)
        && !access.has(Permission::ManageMembers)
        && !access.has(Permission::ManagePoolConfig)
    {
        return Err(ApiError(
            StatusCode::FORBIDDEN,
            "Pool membership permission required".into(),
        ));
    }
    let can_manage = access.has(Permission::ManageMembers) || access.has(Permission::ManagePoolConfig);

    let rows = sqlx::query(
        "SELECT m.user_id, u.email, m.role, m.joined_at
         FROM pool_members m
         JOIN users u ON u.id = m.user_id
         WHERE m.pool_id = $1
         ORDER BY CASE m.role
             WHEN 'owner' THEN 0
             WHEN 'administrator' THEN 1
             WHEN 'operator' THEN 2
             WHEN 'developer' THEN 3
             ELSE 4
         END, m.joined_at ASC",
    )
    .bind(pool.id)
    .fetch_all(&state.db)
    .await
    .map_err(ApiError::internal)?;

    let mut out: Vec<Value> = Vec::with_capacity(rows.len() + 1);
    let mut saw_owner = false;
    for r in rows {
        let uid: Uuid = r.get("user_id");
        let email: Option<String> = r.get("email");
        let role: String = r.get("role");
        let joined_at: chrono::DateTime<Utc> = r.get("joined_at");
        let is_owner = uid == pool.owner_user_id;
        if is_owner {
            saw_owner = true;
        }
        out.push(json!({
            "user_id": uid,
            "email": email,
            "role": if is_owner { "owner" } else { role.as_str() },
            "is_owner": is_owner,
            "is_self": uid == p.user_id,
            "joined_at": joined_at,
        }));
    }
    if !saw_owner {
        let owner_email: Option<String> = sqlx::query_scalar("SELECT email FROM users WHERE id=$1")
            .bind(pool.owner_user_id)
            .fetch_optional(&state.db)
            .await
            .map_err(ApiError::internal)?
            .flatten();
        out.insert(
            0,
            json!({
                "user_id": pool.owner_user_id,
                "email": owner_email,
                "role": "owner",
                "is_owner": true,
                "is_self": pool.owner_user_id == p.user_id,
                "joined_at": pool.created_at,
            }),
        );
    }

    Ok(Json(json!({
        "pool_id": pool.id,
        "pool_slug": pool.slug,
        "can_manage": can_manage,
        "members": out,
    })))
}

#[derive(Deserialize)]
pub struct AddPoolMemberBody {
    /// Email address or user UUID (accepts `identifier`, `email`, or `user_id`).
    #[serde(default)]
    pub identifier: Option<String>,
    #[serde(default)]
    pub email: Option<String>,
    #[serde(default)]
    pub user_id: Option<String>,
    #[serde(default = "default_member_role")]
    pub role: String,
}

fn default_member_role() -> String {
    "developer".into()
}

/// `POST /v1/pools/{slug}/members`: add a user (by email or UUID) to a pool with a role.
pub async fn add_pool_member(
    State(state): State<AppState>,
    Path(slug): Path<String>,
    headers: HeaderMap,
    Json(body): Json<AddPoolMemberBody>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let p = authenticate(&state, &headers, &["user"]).await?;
    let pool = load_pool_for_user(&state.db, p.user_id, &slug)
        .await?
        .ok_or_else(ApiError::not_found)?;
    let subj = load_subject(&state.db, p.user_id).await?;
    let (members, grants) = load_pool_members_and_grants(&state.db, pool.id).await?;
    let access = evaluate_pool_access(&pool, &subj, &members, &grants, Utc::now());
    if !access.has(Permission::ManageMembers) && !access.has(Permission::ManagePoolConfig) {
        return Err(ApiError(
            StatusCode::FORBIDDEN,
            "ManageMembers permission required".into(),
        ));
    }

    let role = validate_assignable_role(&body.role)?;
    let raw_ident = body
        .identifier
        .as_deref()
        .or(body.email.as_deref())
        .or(body.user_id.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ApiError::bad("Provide a user email address or user UUID"))?;

    let target_row = if let Ok(uid) = Uuid::parse_str(raw_ident) {
        sqlx::query("SELECT id, email FROM users WHERE id = $1")
            .bind(uid)
            .fetch_optional(&state.db)
            .await
            .map_err(ApiError::internal)?
    } else {
        sqlx::query("SELECT id, email FROM users WHERE lower(email) = lower($1)")
            .bind(raw_ident)
            .fetch_optional(&state.db)
            .await
            .map_err(ApiError::internal)?
    };

    let Some(target) = target_row else {
        return Err(ApiError(
            StatusCode::NOT_FOUND,
            format!("No Latent0 user found for '{raw_ident}'. Ask them to create an account first, then add them here."),
        ));
    };
    let target_uid: Uuid = target.get("id");
    let target_email: Option<String> = target.get("email");
    if target_uid == pool.owner_user_id {
        return Err(ApiError::bad("The pool owner is already a member with owner permissions"));
    }

    let row = sqlx::query(
        "INSERT INTO pool_members (pool_id, user_id, role, invited_by)
         VALUES ($1, $2, $3, $4)
         ON CONFLICT (pool_id, user_id)
         DO UPDATE SET role = EXCLUDED.role, invited_by = EXCLUDED.invited_by
         RETURNING joined_at",
    )
    .bind(pool.id)
    .bind(target_uid)
    .bind(role)
    .bind(p.user_id)
    .fetch_one(&state.db)
    .await
    .map_err(ApiError::internal)?;
    let joined_at: chrono::DateTime<Utc> = row.get("joined_at");

    Ok((
        StatusCode::CREATED,
        Json(json!({
            "user_id": target_uid,
            "email": target_email,
            "role": role,
            "is_owner": false,
            "is_self": target_uid == p.user_id,
            "joined_at": joined_at,
        })),
    ))
}

#[derive(Deserialize)]
pub struct UpdatePoolMemberBody {
    pub role: String,
}

/// `PATCH /v1/pools/{slug}/members/{user_id}`: update an existing pool member's role.
pub async fn update_pool_member(
    State(state): State<AppState>,
    Path((slug, target_uid)): Path<(String, Uuid)>,
    headers: HeaderMap,
    Json(body): Json<UpdatePoolMemberBody>,
) -> Result<Json<Value>, ApiError> {
    let p = authenticate(&state, &headers, &["user"]).await?;
    let pool = load_pool_for_user(&state.db, p.user_id, &slug)
        .await?
        .ok_or_else(ApiError::not_found)?;
    let subj = load_subject(&state.db, p.user_id).await?;
    let (members, grants) = load_pool_members_and_grants(&state.db, pool.id).await?;
    let access = evaluate_pool_access(&pool, &subj, &members, &grants, Utc::now());
    if !access.has(Permission::ManageMembers) && !access.has(Permission::ManagePoolConfig) {
        return Err(ApiError(
            StatusCode::FORBIDDEN,
            "ManageMembers permission required".into(),
        ));
    }
    if target_uid == pool.owner_user_id {
        return Err(ApiError::bad("Cannot change the pool owner's role"));
    }
    let role = validate_assignable_role(&body.role)?;
    let updated = sqlx::query(
        "UPDATE pool_members SET role = $3 WHERE pool_id = $1 AND user_id = $2 RETURNING joined_at",
    )
    .bind(pool.id)
    .bind(target_uid)
    .bind(role)
    .fetch_optional(&state.db)
    .await
    .map_err(ApiError::internal)?
    .ok_or_else(ApiError::not_found)?;
    let joined_at: chrono::DateTime<Utc> = updated.get("joined_at");
    let email: Option<String> = sqlx::query_scalar("SELECT email FROM users WHERE id=$1")
        .bind(target_uid)
        .fetch_optional(&state.db)
        .await
        .map_err(ApiError::internal)?
        .flatten();
    Ok(Json(json!({
        "user_id": target_uid,
        "email": email,
        "role": role,
        "is_owner": false,
        "is_self": target_uid == p.user_id,
        "joined_at": joined_at,
    })))
}

/// `DELETE /v1/pools/{slug}/members/{user_id}`: remove a member from a pool (or leave as non-owner).
pub async fn remove_pool_member(
    State(state): State<AppState>,
    Path((slug, target_uid)): Path<(String, Uuid)>,
    headers: HeaderMap,
) -> Result<StatusCode, ApiError> {
    let p = authenticate(&state, &headers, &["user"]).await?;
    let pool = load_pool_for_user(&state.db, p.user_id, &slug)
        .await?
        .ok_or_else(ApiError::not_found)?;
    let subj = load_subject(&state.db, p.user_id).await?;
    let (members, grants) = load_pool_members_and_grants(&state.db, pool.id).await?;
    let access = evaluate_pool_access(&pool, &subj, &members, &grants, Utc::now());
    let is_self_leave = p.user_id == target_uid;
    if !is_self_leave
        && !access.has(Permission::ManageMembers)
        && !access.has(Permission::ManagePoolConfig)
    {
        return Err(ApiError(
            StatusCode::FORBIDDEN,
            "ManageMembers permission required".into(),
        ));
    }
    if target_uid == pool.owner_user_id {
        return Err(ApiError::bad("Cannot remove the pool owner"));
    }
    let res = sqlx::query("DELETE FROM pool_members WHERE pool_id = $1 AND user_id = $2")
        .bind(pool.id)
        .bind(target_uid)
        .execute(&state.db)
        .await
        .map_err(ApiError::internal)?;
    if res.rows_affected() == 0 {
        return Err(ApiError::not_found());
    }
    Ok(StatusCode::NO_CONTENT)
}

#[derive(Deserialize)]
pub struct DryRunBody {
    pub model_id: String,
    #[serde(default = "default_tokens")]
    pub estimated_tokens: i64,
}
fn default_tokens() -> i64 {
    256
}

/// Compute a pool's isolated credit `(balance, held)` strictly per pool silo:
/// - Team / Community / Public pools use ONLY their own `pool_credit_ledger` (starts at 0).
/// - Personal pools combine their `pool_credit_ledger` with the owner's legacy `credit_ledger`
///   so existing user balances are preserved without bleeding into other pools.
async fn pool_balance_of(db: &sqlx::PgPool, pool: &Pool) -> Result<(i64, i64), ApiError> {
    let pool_sum: i64 = sqlx::query_scalar(
        "SELECT COALESCE(SUM(amount), 0)::bigint FROM pool_credit_ledger WHERE pool_id=$1",
    )
    .bind(pool.id)
    .fetch_one(db)
    .await
    .map_err(ApiError::internal)?;
    if pool.kind == PoolKind::Personal {
        let (legacy_bal, legacy_held) = crate::credits::balance_of(db, pool.owner_user_id).await?;
        Ok((legacy_bal + pool_sum, legacy_held))
    } else {
        Ok((pool_sum, 0))
    }
}

/// Load explicitly disabled model IDs scoped to `pool_id`.
async fn pool_disabled_models(db: &sqlx::PgPool, pool_id: Uuid) -> Result<BTreeSet<String>, ApiError> {
    let rows = sqlx::query("SELECT model_id FROM pool_models WHERE pool_id=$1 AND enabled=false")
        .bind(pool_id)
        .fetch_all(db)
        .await
        .map_err(ApiError::internal)?;
    Ok(rows.into_iter().map(|r| r.get::<String, _>("model_id")).collect())
}

/// On hosted, every registered model is enabled for a pool by default unless explicitly disabled.
async fn pool_enabled_models(db: &sqlx::PgPool, pool_id: Uuid) -> Result<Vec<String>, ApiError> {
    let disabled = pool_disabled_models(db, pool_id).await?;
    let reg = resolve_registry_dir(None);
    let aliases = latent0_platform::models::registered_aliases(&reg);
    let base: Vec<String> = if !aliases.is_empty() {
        aliases.into_keys().collect()
    } else {
        crate::api_models()
    };
    Ok(base.into_iter().filter(|m| !disabled.contains(m)).collect())
}

/// `POST /v1/pools/{slug}/routing/dry-run`: evaluate the 19-point scheduler policy without executing inference.
pub async fn dry_run_routing(
    State(state): State<AppState>,
    Path(slug): Path<String>,
    headers: HeaderMap,
    Json(body): Json<DryRunBody>,
) -> Result<Json<Value>, ApiError> {
    let p = authenticate(&state, &headers, &["user", "api"]).await?;
    let pool = load_pool_for_user(&state.db, p.user_id, &slug).await?.ok_or_else(ApiError::not_found)?;
    let subj = load_subject(&state.db, p.user_id).await?;
    let (members, grants) = load_pool_members_and_grants(&state.db, pool.id).await?;
    let access = evaluate_pool_access(&pool, &subj, &members, &grants, Utc::now());
    let (balance, held) = pool_balance_of(&state.db, &pool).await?;
    let req = PlacementRequest {
        subject: subj,
        requesting_pool: pool.clone(),
        token_scopes: BTreeSet::from(["inference".into()]),
        token_allowed_models: BTreeSet::new(),
        model_id: body.model_id,
        required_memory_bytes: 0,
        estimated_tokens: body.estimated_tokens,
        payer_pool_id: pool.id,
        payer_available_credits: balance - held,
        payer_external_spent_today: 0,
        credit_spend_authorized: access.has(Permission::SpendCredits),
        credit_spend_remaining_limit: None,
        credit_spend_allows_public: pool.routing_policy.public_network_enabled,
        credit_spend_allowed_pools: pool.routing_policy.allowed_pool_ids.iter().copied().collect(),
        now: Utc::now(),
    };
    let rows = sqlx::query(
        "SELECT id, user_id, home_pool_id, state, public_opted_in, capabilities, session_slots,
                (SELECT count(*) FROM task_workers tw WHERE tw.worker_id=workers.id) AS active_slots
         FROM workers WHERE state IN ('online','available') AND last_seen_at > now() - interval '20 seconds' LIMIT 256",
    )
    .fetch_all(&state.db)
    .await
    .map_err(ApiError::internal)?;
    let cands: Vec<SchedulerWorkerCandidate> = rows
        .into_iter()
        .map(|r| {
            let wid: String = r.get("id");
            let uid: Uuid = r.get("user_id");
            let caps: Value = r.get("capabilities");
            let slots: i32 = r.get("session_slots");
            let active: i64 = r.get("active_slots");
            SchedulerWorkerCandidate {
                worker_id: wid.clone(),
                owner_user_id: uid,
                home_pool_id: r.get::<Option<Uuid>, _>("home_pool_id").unwrap_or(pool.id),
                operator_domain: crate::operator_label(&caps, &wid),
                online: matches!(r.get::<String, _>("state").as_str(), "online" | "available"),
                available_slots: (slots as i64 - active).max(0) as usize,
                memory_bytes: crate::scheduler::advertised_mem(&caps).unwrap_or(4 << 30),
                disk_bytes: crate::scheduler::advertised_disk(&caps).unwrap_or(16 << 30),
                models_ready: BTreeSet::new(),
                region: None,
                latency_ms: 15.0,
                external_cost_milli_per_token: 200,
                supports_verified: true,
                accepting_external: true,
                pool_authorizations: Vec::new(),
                public_opted_in: r.get("public_opted_in")
                    || caps.as_array().is_some_and(|a| a.iter().any(|v| v.as_str() == Some("pool:network"))),
            }
        })
        .collect();
    let pools_map = BTreeMap::from([(pool.id, pool)]);
    let eval = evaluate_placement(&req, &pools_map, &members, &grants, &cands);
    Ok(Json(serde_json::to_value(eval).map_err(ApiError::internal)?))
}

/// Helper: load physical worker telemetry from PostgreSQL for shared stats projections.
async fn load_physical_telemetry(db: &sqlx::PgPool) -> Result<Vec<PhysicalWorkerTelemetry>, ApiError> {
    let rows = sqlx::query(
        "SELECT w.id, COALESCE(w.display_name, w.id) AS display_name, w.user_id, w.home_pool_id,
                COALESCE(p.slug, 'personal') AS home_pool_slug, w.state, w.public_opted_in,
                w.capabilities, w.session_slots, w.last_seen_at,
                (w.state <> 'offline' AND w.last_seen_at IS NOT NULL AND w.last_seen_at > now() - interval '20 seconds') AS online,
                (SELECT count(*) FROM task_workers tw WHERE tw.worker_id=w.id)::int4 AS active_jobs
         FROM workers w
         LEFT JOIN pools p ON p.id = w.home_pool_id
         LIMIT 2048",
    )
    .fetch_all(db)
    .await
    .map_err(ApiError::internal)?;

    let auth_rows = sqlx::query(
        "SELECT worker_id, target_pool_id, disclosure_policy
         FROM worker_pool_authorizations
         WHERE enabled = true",
    )
    .fetch_all(db)
    .await
    .map_err(ApiError::internal)?;
    let mut auth_pools: BTreeMap<String, BTreeSet<Uuid>> = BTreeMap::new();
    let mut auth_disc: BTreeMap<String, BTreeMap<Uuid, WorkerDisclosurePolicy>> = BTreeMap::new();
    for ar in auth_rows {
        let wid: String = ar.get("worker_id");
        let pid: Uuid = ar.get("target_pool_id");
        let disc: WorkerDisclosurePolicy = serde_json::from_value(ar.get("disclosure_policy")).unwrap_or_default();
        auth_pools.entry(wid.clone()).or_default().insert(pid);
        auth_disc.entry(wid).or_default().insert(pid, disc);
    }

    let mut out = Vec::with_capacity(rows.len());
    for r in rows {
        let wid: String = r.get("id");
        let caps: Value = r.get("capabilities");
        let online: bool = r.get("online");
        let active_jobs: i32 = r.get("active_jobs");
        let wstate: String = r.get("state");
        let state = if !online || wstate == "offline" || wstate == "paused" || wstate == "outdated" {
            CoarseWorkerState::Other
        } else if active_jobs > 0 || wstate == "busy" {
            CoarseWorkerState::Busy
        } else {
            CoarseWorkerState::Available
        };
        let home_pool_id = r.get::<Option<Uuid>, _>("home_pool_id").unwrap_or_else(Uuid::nil);
        let public_opted = r.get::<bool, _>("public_opted_in")
            || caps.as_array().is_some_and(|a| a.iter().any(|v| v.as_str() == Some("pool:network")));
        let mem = crate::scheduler::advertised_mem(&caps).unwrap_or(0);
        let disk = crate::scheduler::advertised_disk(&caps).unwrap_or(0);
        let slots = r.get::<i32, _>("session_slots").max(1) as u32;
        let mut threads = 0u32;
        let mut gpu_name = None;
        let mut gpu_count = 0u32;
        let mut gpu_vram = 0u64;
        let mut gpu_unified = false;
        if let Some(arr) = caps.as_array() {
            for item in arr.iter().filter_map(Value::as_str) {
                if let Some(t) = item.strip_prefix("threads:").and_then(|v| v.parse().ok()) {
                    threads = t;
                }
                if item == "accel:gpu" {
                    gpu_name = Some("GPU".into());
                }
                if let Some(g) = item.strip_prefix("gpus:").and_then(|v| v.parse().ok()) {
                    gpu_count = g;
                }
                if let Some(v) = item.strip_prefix("vram:").and_then(|v| v.parse().ok()) {
                    gpu_vram = v;
                }
                if item == "gpu_unified:1" {
                    gpu_unified = true;
                }
            }
        }
        if gpu_count == 0 && gpu_name.is_some() {
            gpu_count = 1;
        }
        if gpu_unified && gpu_name.is_none() {
            gpu_name = Some("Apple Silicon (Unified)".into());
        } else if gpu_count > 0 && gpu_name.is_none() {
            gpu_name = Some("GPU".into());
        }
        let mut assigned_pool_ids = auth_pools.remove(&wid).unwrap_or_default();
        if home_pool_id != Uuid::nil() {
            assigned_pool_ids.insert(home_pool_id);
        }
        let disclosure_by_pool = auth_disc.remove(&wid).unwrap_or_default();
        out.push(PhysicalWorkerTelemetry {
            worker_id: wid,
            display_name: r.get("display_name"),
            owner_user_id: r.get("user_id"),
            home_pool_id,
            home_pool_slug: r.get("home_pool_slug"),
            assigned_pool_ids,
            public_opted_in: public_opted,
            online,
            state,
            cpu_cores: threads,
            cpu_utilization_pct: if active_jobs > 0 { 60.0 } else { 5.0 },
            ram_used_bytes: 0,
            ram_total_bytes: mem.saturating_mul(slots as u64),
            gpu_name,
            gpu_memory_bytes: gpu_vram,
            gpu_count,
            gpu_unified,
            disk_used_bytes: 0,
            disk_total_bytes: disk,
            models_ready: Vec::new(),
            active_jobs: active_jobs.max(0) as u32,
            total_slots: slots,
            reserved_slots: active_jobs.max(0) as u32,
            current_work_summary: if active_jobs > 0 { "Inference".into() } else { "Idle".into() },
            contribution_enabled: public_opted,
            only_when_idle: true,
            connection_health: if online { "healthy".into() } else { "offline".into() },
            last_heartbeat_at: r.get::<Option<chrono::DateTime<Utc>>, _>("last_seen_at").unwrap_or_else(Utc::now),
            avg_latency_ms: None,
            completed_jobs: 0,
            credits_earned: 0,
            disclosure_by_pool,
        });
    }
    Ok(out)
}

/// `GET /v1/stats/public`: strictly anonymous worker blocks + safe aggregates ONLY (Section 18).
pub async fn public_stats(State(state): State<AppState>) -> Result<Json<Value>, ApiError> {
    let workers = load_physical_telemetry(&state.db).await?;
    let summary = crate::network::cached();
    let metrics = crate::network::metrics_snapshot();
    let activity = ScopeActivityCounters {
        active_requests: summary["activity"]["sessions_active"].as_u64().unwrap_or(0),
        queued_requests: 0,
        completed_requests: summary["activity"]["tasks_24h"].as_u64().unwrap_or(0),
        failed_requests: 0,
        tokens_per_second: metrics["total"]["tokens_per_s"].as_f64().unwrap_or(0.0),
        avg_latency_ms: None,
        available_models: crate::api_models(),
    };
    let proj = project_public_stats(&workers, &activity, Utc::now());
    Ok(Json(serde_json::to_value(proj).map_err(ApiError::internal)?))
}

/// `GET /v1/pools/{slug}/stats`: permission-filtered detailed pool worker stats (Section 19).
pub async fn pool_stats(
    State(state): State<AppState>,
    Path(slug): Path<String>,
    Query(query): Query<PoolWorkerQuery>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let p = authenticate(&state, &headers, &["user", "api"]).await?;
    let pool = load_pool_for_user(&state.db, p.user_id, &slug).await?.ok_or_else(ApiError::not_found)?;
    let subj = load_subject(&state.db, p.user_id).await?;
    let (members, grants) = load_pool_members_and_grants(&state.db, pool.id).await?;
    let access = evaluate_pool_access(&pool, &subj, &members, &grants, Utc::now());
    if !access.has(Permission::ViewStats) {
        return Err(ApiError(StatusCode::FORBIDDEN, "ViewStats permission required".into()));
    }
    let workers = load_physical_telemetry(&state.db).await?;
    let (bal, held) = pool_balance_of(&state.db, &pool).await?;
    let enabled_models = pool_enabled_models(&state.db, pool.id).await?;
    let activity = ScopeActivityCounters {
        available_models: enabled_models,
        ..Default::default()
    };
    let proj = project_pool_stats(
        pool.id,
        &pool.slug,
        &pool.name,
        &access,
        &workers,
        &activity,
        Some(bal - held),
        &[],
        &query,
        Utc::now(),
    )
    .map_err(|e| ApiError(StatusCode::FORBIDDEN, e))?;
    Ok(Json(serde_json::to_value(proj).map_err(ApiError::internal)?))
}

/// `GET /v1/pools/{slug}/summary`: compact dashboard statistics summary (Section 20).
pub async fn pool_summary(
    State(state): State<AppState>,
    Path(slug): Path<String>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let p = authenticate(&state, &headers, &["user", "api"]).await?;
    let pool = load_pool_for_user(&state.db, p.user_id, &slug).await?.ok_or_else(ApiError::not_found)?;
    let subj = load_subject(&state.db, p.user_id).await?;
    let (members, grants) = load_pool_members_and_grants(&state.db, pool.id).await?;
    let access = evaluate_pool_access(&pool, &subj, &members, &grants, Utc::now());
    if !access.has(Permission::ViewStats) {
        return Err(ApiError(StatusCode::FORBIDDEN, "ViewStats permission required".into()));
    }
    let workers = load_physical_telemetry(&state.db).await?;
    let (bal, held) = pool_balance_of(&state.db, &pool).await?;
    let enabled_models = pool_enabled_models(&state.db, pool.id).await?;
    let pool_workers: Vec<&PhysicalWorkerTelemetry> = workers
        .iter()
        .filter(|w| w.home_pool_id == pool.id || w.assigned_pool_ids.contains(&pool.id))
        .collect();
    let online = pool_workers.iter().filter(|w| w.online).count();
    let avail = pool_workers
        .iter()
        .filter(|w| w.online && w.state == CoarseWorkerState::Available)
        .count();
    let active_jobs: u64 = pool_workers.iter().map(|w| w.active_jobs as u64).sum();
    let mut hardware = latent0_platform::stats::HardwareCapacity::default();
    for w in pool_workers.iter().filter(|w| w.online) {
        hardware.add_worker(w);
    }
    let summary = PoolDashboardSummary {
        pool_id: pool.id,
        pool_slug: pool.slug.clone(),
        pool_name: pool.name.clone(),
        workers_total: pool_workers.len(),
        workers_online: online,
        workers_available: avail,
        active_jobs,
        enabled_models: enabled_models.len(),
        credits_available: access.has(Permission::ViewFinancials).then_some(bal - held),
        hardware,
        status: if online == 0 {
            "offline".into()
        } else if avail > 0 {
            "healthy".into()
        } else {
            "busy".into()
        },
        stats_path: format!("/pools/{}/stats", pool.slug),
    };
    Ok(Json(serde_json::to_value(summary).map_err(ApiError::internal)?))
}

/// `GET /v1/pools/{slug}/credits`: strictly pool-scoped credit balance and recent ledger entries.
pub async fn pool_credits(
    State(state): State<AppState>,
    Path(slug): Path<String>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let p = authenticate(&state, &headers, &["user", "api"]).await?;
    let pool = load_pool_for_user(&state.db, p.user_id, &slug).await?.ok_or_else(ApiError::not_found)?;
    let subj = load_subject(&state.db, p.user_id).await?;
    let (members, grants) = load_pool_members_and_grants(&state.db, pool.id).await?;
    let access = evaluate_pool_access(&pool, &subj, &members, &grants, Utc::now());
    if !access.has(Permission::ViewFinancials) {
        return Err(ApiError(StatusCode::FORBIDDEN, "ViewFinancials permission required".into()));
    }
    let (balance, held) = pool_balance_of(&state.db, &pool).await?;
    let rows = sqlx::query(
        "SELECT id, idempotency_key, kind, amount, note, created_at
         FROM pool_credit_ledger
         WHERE pool_id=$1
         ORDER BY created_at DESC
         LIMIT 50",
    )
    .bind(pool.id)
    .fetch_all(&state.db)
    .await
    .map_err(ApiError::internal)?;
    let ledger: Vec<Value> = rows
        .into_iter()
        .map(|r| {
            json!({
                "id": r.get::<Uuid, _>("id"),
                "idempotency_key": r.get::<String, _>("idempotency_key"),
                "kind": r.get::<String, _>("kind"),
                "amount": r.get::<i64, _>("amount"),
                "note": r.get::<String, _>("note"),
                "created_at": r.get::<chrono::DateTime<Utc>, _>("created_at"),
            })
        })
        .collect();
    Ok(Json(json!({
        "pool_id": pool.id,
        "pool_slug": pool.slug,
        "balance": balance,
        "held": held,
        "available": balance - held,
        "ledger": ledger,
    })))
}

#[derive(Deserialize)]
pub struct TransferCreditsBody {
    pub target_pool_slug: String,
    pub amount: i64,
    #[serde(default)]
    pub note: String,
}

/// `POST /v1/pools/{slug}/credits/transfer`: atomically transfer credits from one pool silo to another.
pub async fn transfer_pool_credits(
    State(state): State<AppState>,
    Path(slug): Path<String>,
    headers: HeaderMap,
    Json(body): Json<TransferCreditsBody>,
) -> Result<Json<Value>, ApiError> {
    let p = authenticate(&state, &headers, &["user"]).await?;
    if body.amount <= 0 {
        return Err(ApiError::bad("transfer amount must be positive"));
    }
    let src = load_pool_for_user(&state.db, p.user_id, &slug).await?.ok_or_else(ApiError::not_found)?;
    let dst = load_pool_for_user(&state.db, p.user_id, body.target_pool_slug.trim())
        .await?
        .ok_or_else(|| ApiError::bad("target pool not found"))?;
    if src.id == dst.id {
        return Err(ApiError::bad("source and destination pools must be different"));
    }
    let subj = load_subject(&state.db, p.user_id).await?;
    let (members, grants) = load_pool_members_and_grants(&state.db, src.id).await?;
    let access = evaluate_pool_access(&src, &subj, &members, &grants, Utc::now());
    if !access.has(Permission::SpendCredits) && !access.has(Permission::ManagePoolConfig) {
        return Err(ApiError(StatusCode::FORBIDDEN, "SpendCredits permission required on source pool".into()));
    }
    let (bal, held) = pool_balance_of(&state.db, &src).await?;
    if bal - held < body.amount {
        return Err(ApiError(StatusCode::PAYMENT_REQUIRED, format!("insufficient credits in pool '{}' ({} available)", src.slug, bal - held)));
    }
    let transfer_id = Uuid::new_v4();
    let note_out = if body.note.trim().is_empty() {
        format!("Transfer to {}", dst.slug)
    } else {
        body.note.trim().to_owned()
    };
    let note_in = if body.note.trim().is_empty() {
        format!("Transfer from {}", src.slug)
    } else {
        body.note.trim().to_owned()
    };
    let mut tx = state.db.begin().await.map_err(ApiError::internal)?;
    sqlx::query(
        "INSERT INTO pool_credit_ledger (id, pool_id, idempotency_key, kind, amount, actor_user_id, note)
         VALUES ($1, $2, $3, 'transfer_out', $4, $5, $6)",
    )
    .bind(Uuid::new_v4())
    .bind(src.id)
    .bind(format!("xfer:{transfer_id}:out"))
    .bind(-body.amount)
    .bind(p.user_id)
    .bind(&note_out)
    .execute(&mut *tx)
    .await
    .map_err(ApiError::internal)?;
    sqlx::query(
        "INSERT INTO pool_credit_ledger (id, pool_id, idempotency_key, kind, amount, actor_user_id, note)
         VALUES ($1, $2, $3, 'transfer_in', $4, $5, $6)",
    )
    .bind(Uuid::new_v4())
    .bind(dst.id)
    .bind(format!("xfer:{transfer_id}:in"))
    .bind(body.amount)
    .bind(p.user_id)
    .bind(&note_in)
    .execute(&mut *tx)
    .await
    .map_err(ApiError::internal)?;
    tx.commit().await.map_err(ApiError::internal)?;
    let (src_bal, src_held) = pool_balance_of(&state.db, &src).await?;
    let (dst_bal, dst_held) = pool_balance_of(&state.db, &dst).await?;
    Ok(Json(json!({
        "transfer_id": transfer_id,
        "amount": body.amount,
        "source_pool": src.slug,
        "source_available": src_bal - src_held,
        "target_pool": dst.slug,
        "target_available": dst_bal - dst_held,
    })))
}

#[derive(Deserialize, Default)]
pub struct CatalogQuery {
    #[serde(default)]
    pub pool: Option<String>,
}

/// `GET /v1/catalog/models`: single-source-of-truth public/authenticated model catalog (optionally scoped to `?pool=<slug>`).
/// On hosted, all registered models are enabled by default for a pool unless explicitly disabled in `pool_models`.
pub async fn catalog_models(
    State(state): State<AppState>,
    Query(query): Query<CatalogQuery>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let reg = resolve_registry_dir(None);
    let aliases = latent0_platform::models::registered_aliases(&reg);
    let mut enabled_models: BTreeSet<String> = aliases.keys().cloned().collect();
    let mut disabled_models = BTreeSet::new();
    let mut active_jobs = Vec::new();
    if headers.contains_key(axum::http::header::AUTHORIZATION) {
        if let Ok(p) = authenticate(&state, &headers, &["user", "api"]).await {
            if let Some(target_slug) = query.pool.as_deref().filter(|s| !s.trim().is_empty()) {
                if let Some(pool) = load_pool_for_user(&state.db, p.user_id, target_slug).await? {
                    disabled_models = pool_disabled_models(&state.db, pool.id).await?;
                    for d in &disabled_models {
                        enabled_models.remove(d);
                    }
                    let j_rows = sqlx::query(
                        "SELECT id, model_id, pool_id, registry_dir, state, progress_percent, stage, manifest_digest, error, enable_after_register, created_at, updated_at
                         FROM model_registration_jobs
                         WHERE pool_id=$1
                         ORDER BY created_at DESC
                         LIMIT 25",
                    )
                    .bind(pool.id)
                    .fetch_all(&state.db)
                    .await
                    .map_err(ApiError::internal)?;
                    for r in j_rows {
                        let st_str: String = r.get("state");
                        let st = serde_json::from_value(Value::String(st_str)).unwrap_or(latent0_platform::models::ModelJobState::Queued);
                        active_jobs.push(latent0_platform::models::ModelRegistrationJob {
                            id: r.get("id"),
                            model_id: r.get("model_id"),
                            pool_id: r.get("pool_id"),
                            registry_dir: r.get("registry_dir"),
                            state: st,
                            progress_percent: r.get::<i16, _>("progress_percent").clamp(0, 100) as u8,
                            stage: r.get("stage"),
                            manifest_digest: r.get("manifest_digest"),
                            error: r.get("error"),
                            enable_after_register: r.get("enable_after_register"),
                            created_at: r.get("created_at"),
                            updated_at: r.get("updated_at"),
                        });
                    }
                }
            }
        }
    }
    let entries = build_catalog(
        None,
        &reg,
        &enabled_models,
        &disabled_models,
        &BTreeSet::new(),
        &active_jobs,
    );
    Ok(Json(json!({ "data": entries })))
}

/// `GET /v1/models/manage/jobs`: list durable model registration/preparation jobs.
pub async fn list_model_jobs(State(state): State<AppState>, headers: HeaderMap) -> Result<Json<Value>, ApiError> {
    let p = authenticate(&state, &headers, &["user", "api"]).await?;
    let rows = sqlx::query(
        "SELECT id, model_id, pool_id, state, progress_percent, stage, manifest_digest, error, created_at, updated_at
         FROM model_registration_jobs
         WHERE pool_id IS NULL
            OR pool_id IN (SELECT pool_id FROM pool_members WHERE user_id=$1)
         ORDER BY created_at DESC
         LIMIT 50",
    )
    .bind(p.user_id)
    .fetch_all(&state.db)
    .await
    .map_err(ApiError::internal)?;
    let data: Vec<Value> = rows
        .into_iter()
        .map(|r| {
            json!({
                "id": r.get::<Uuid, _>("id"),
                "model_id": r.get::<String, _>("model_id"),
                "pool_id": r.get::<Option<Uuid>, _>("pool_id"),
                "state": r.get::<String, _>("state"),
                "progress_percent": r.get::<i16, _>("progress_percent"),
                "stage": r.get::<String, _>("stage"),
                "manifest_digest": r.get::<Option<String>, _>("manifest_digest"),
                "error": r.get::<Option<String>, _>("error"),
                "created_at": r.get::<chrono::DateTime<Utc>, _>("created_at"),
                "updated_at": r.get::<chrono::DateTime<Utc>, _>("updated_at"),
            })
        })
        .collect();
    Ok(Json(json!({ "data": data })))
}

#[derive(Deserialize)]
pub struct ModelManageBody {
    pub model_id: String,
    #[serde(default)]
    pub pool_slug: Option<String>,
}

/// `POST /v1/models/manage/enable`: enable a model for a pool.
pub async fn enable_model(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<ModelManageBody>,
) -> Result<Json<Value>, ApiError> {
    let p = authenticate(&state, &headers, &["user"]).await?;
    let slug = body.pool_slug.as_deref().ok_or_else(|| ApiError::bad("pool_slug is required"))?;
    let pool = load_pool_for_user(&state.db, p.user_id, slug).await?.ok_or_else(ApiError::not_found)?;
    let subj = load_subject(&state.db, p.user_id).await?;
    let (members, grants) = load_pool_members_and_grants(&state.db, pool.id).await?;
    let access = evaluate_pool_access(&pool, &subj, &members, &grants, Utc::now());
    if !access.has(Permission::ManageModels) {
        return Err(ApiError(StatusCode::FORBIDDEN, "ManageModels permission required".into()));
    }
    let model_id = body.model_id.trim();
    if model_id.is_empty() {
        return Err(ApiError::bad("model_id is required"));
    }
    sqlx::query(
        "INSERT INTO pool_models (pool_id, model_id, enabled, updated_at)
         VALUES ($1, $2, true, now())
         ON CONFLICT (pool_id, model_id) DO UPDATE SET enabled = true, updated_at = now()",
    )
    .bind(pool.id)
    .bind(model_id)
    .execute(&state.db)
    .await
    .map_err(ApiError::internal)?;

    Ok(Json(json!({
        "model_id": model_id,
        "pool_slug": pool.slug,
        "enabled": true,
    })))
}

/// `POST /v1/models/manage/disable`: disable a model on a pool (upsert so default-enabled hosted models toggle cleanly).
pub async fn disable_model(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<ModelManageBody>,
) -> Result<Json<Value>, ApiError> {
    let p = authenticate(&state, &headers, &["user"]).await?;
    let slug = body.pool_slug.as_deref().ok_or_else(|| ApiError::bad("pool_slug is required"))?;
    let pool = load_pool_for_user(&state.db, p.user_id, slug).await?.ok_or_else(ApiError::not_found)?;
    let subj = load_subject(&state.db, p.user_id).await?;
    let (members, grants) = load_pool_members_and_grants(&state.db, pool.id).await?;
    let access = evaluate_pool_access(&pool, &subj, &members, &grants, Utc::now());
    if !access.has(Permission::ManageModels) {
        return Err(ApiError(StatusCode::FORBIDDEN, "ManageModels permission required".into()));
    }
    sqlx::query(
        "INSERT INTO pool_models (pool_id, model_id, enabled, updated_at)
         VALUES ($1, $2, false, now())
         ON CONFLICT (pool_id, model_id) DO UPDATE SET enabled=false, updated_at=now()",
    )
    .bind(pool.id)
    .bind(body.model_id.trim())
    .execute(&state.db)
    .await
    .map_err(ApiError::internal)?;
    Ok(Json(json!({ "model_id": body.model_id.trim(), "pool_slug": pool.slug, "enabled": false })))
}

/// `POST /v1/models/manage/remove`: remove a model from a pool if no active preparation job references it.
pub async fn remove_model(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<ModelManageBody>,
) -> Result<Json<Value>, ApiError> {
    let p = authenticate(&state, &headers, &["user"]).await?;
    let slug = body.pool_slug.as_deref().unwrap_or("personal");
    let pool = load_pool_for_user(&state.db, p.user_id, slug).await?.ok_or_else(ApiError::not_found)?;
    let subj = load_subject(&state.db, p.user_id).await?;
    let (members, grants) = load_pool_members_and_grants(&state.db, pool.id).await?;
    let access = evaluate_pool_access(&pool, &subj, &members, &grants, Utc::now());
    if !access.has(Permission::ManageModels) {
        return Err(ApiError(StatusCode::FORBIDDEN, "ManageModels permission required".into()));
    }
    let active_jobs: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM model_registration_jobs
         WHERE pool_id=$1 AND model_id=$2
           AND state IN ('queued','downloading','converting','validating','publishing')",
    )
    .bind(pool.id)
    .bind(body.model_id.trim())
    .fetch_one(&state.db)
    .await
    .map_err(ApiError::internal)?;
    if active_jobs > 0 {
        return Err(ApiError::conflict("cannot remove model while a preparation job is active"));
    }
    sqlx::query("DELETE FROM pool_models WHERE pool_id=$1 AND model_id=$2")
        .bind(pool.id)
        .bind(body.model_id.trim())
        .execute(&state.db)
        .await
        .map_err(ApiError::internal)?;
    Ok(Json(json!({ "model_id": body.model_id.trim(), "pool_slug": pool.slug, "removed": true })))
}

#[derive(Deserialize)]
pub struct CreatePoolContributionTokenBody {
    pub label: String,
    #[serde(default)]
    pub expires_at: Option<chrono::DateTime<Utc>>,
}

/// `GET /v1/pools/{slug}/contribution-tokens`: list active contribution tokens for a pool (never secrets).
pub async fn list_pool_contribution_tokens(
    State(state): State<AppState>,
    Path(slug): Path<String>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let p = authenticate(&state, &headers, &["user"]).await?;
    let pool = load_pool_for_user(&state.db, p.user_id, &slug).await?.ok_or_else(ApiError::not_found)?;
    let subj = load_subject(&state.db, p.user_id).await?;
    let (members, grants) = load_pool_members_and_grants(&state.db, pool.id).await?;
    let access = evaluate_pool_access(&pool, &subj, &members, &grants, Utc::now());
    if !access.has(Permission::ManageWorkers) && !access.has(Permission::ManagePoolConfig) {
        return Err(ApiError(StatusCode::FORBIDDEN, "ManageWorkers or ManagePoolConfig permission required".into()));
    }
    let rows = sqlx::query(
        "SELECT id, label, created_by, created_at, expires_at
         FROM pool_contribution_tokens
         WHERE pool_id=$1 AND revoked_at IS NULL
         ORDER BY created_at DESC",
    )
    .bind(pool.id)
    .fetch_all(&state.db)
    .await
    .map_err(ApiError::internal)?;
    let data: Vec<Value> = rows
        .into_iter()
        .map(|r| {
            json!({
                "token_id": r.get::<Uuid, _>("id"),
                "pool_id": pool.id,
                "label": r.get::<String, _>("label"),
                "created_by": r.get::<Uuid, _>("created_by"),
                "created_at": r.get::<chrono::DateTime<Utc>, _>("created_at"),
                "expires_at": r.get::<Option<chrono::DateTime<Utc>>, _>("expires_at"),
            })
        })
        .collect();
    Ok(Json(json!({ "data": data })))
}

/// `POST /v1/pools/{slug}/contribution-tokens`: mint a pool-scoped contribution token for private pools.
pub async fn create_pool_contribution_token(
    State(state): State<AppState>,
    Path(slug): Path<String>,
    headers: HeaderMap,
    Json(body): Json<CreatePoolContributionTokenBody>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let p = authenticate(&state, &headers, &["user"]).await?;
    let pool = load_pool_for_user(&state.db, p.user_id, &slug).await?.ok_or_else(ApiError::not_found)?;
    let subj = load_subject(&state.db, p.user_id).await?;
    let (members, grants) = load_pool_members_and_grants(&state.db, pool.id).await?;
    let access = evaluate_pool_access(&pool, &subj, &members, &grants, Utc::now());
    if !access.has(Permission::ManageWorkers) && !access.has(Permission::ManagePoolConfig) {
        return Err(ApiError(StatusCode::FORBIDDEN, "ManageWorkers or ManagePoolConfig permission required".into()));
    }
    let label = crate::checked_label(body.label)?;
    let id = Uuid::new_v4();
    let raw = latent0_platform::store::generate_token("pcontrib");
    sqlx::query(
        "INSERT INTO pool_contribution_tokens (id, pool_id, label, token_hash, created_by, expires_at)
         VALUES ($1,$2,$3,$4,$5,$6)",
    )
    .bind(id)
    .bind(pool.id)
    .bind(&label)
    .bind(crate::hash_token(&raw).to_vec())
    .bind(p.user_id)
    .bind(body.expires_at)
    .execute(&state.db)
    .await
    .map_err(ApiError::internal)?;
    Ok((
        StatusCode::CREATED,
        Json(json!({
            "token_id": id,
            "pool_id": pool.id,
            "pool_slug": pool.slug,
            "label": label,
            "token": raw,
            "expires_at": body.expires_at,
        })),
    ))
}

/// `DELETE /v1/pools/{slug}/contribution-tokens/{token_id}`: revoke a pool contribution token.
pub async fn revoke_pool_contribution_token(
    State(state): State<AppState>,
    Path((slug, token_id)): Path<(String, Uuid)>,
    headers: HeaderMap,
) -> Result<StatusCode, ApiError> {
    let p = authenticate(&state, &headers, &["user"]).await?;
    let pool = load_pool_for_user(&state.db, p.user_id, &slug).await?.ok_or_else(ApiError::not_found)?;
    let subj = load_subject(&state.db, p.user_id).await?;
    let (members, grants) = load_pool_members_and_grants(&state.db, pool.id).await?;
    let access = evaluate_pool_access(&pool, &subj, &members, &grants, Utc::now());
    if !access.has(Permission::ManageWorkers) && !access.has(Permission::ManagePoolConfig) {
        return Err(ApiError(StatusCode::FORBIDDEN, "ManageWorkers or ManagePoolConfig permission required".into()));
    }
    sqlx::query("UPDATE pool_contribution_tokens SET revoked_at=now() WHERE id=$1 AND pool_id=$2 AND revoked_at IS NULL")
        .bind(token_id)
        .bind(pool.id)
        .execute(&state.db)
        .await
        .map_err(ApiError::internal)?;
    Ok(StatusCode::NO_CONTENT)
}

/// Resolve an optional account/contributor token (either from `Authorization: Bearer ...` or
/// `enrollment_token` when it is not a `l0_pcontrib_*` pool key) to its `(user_id, email_or_id)`.
async fn try_resolve_contributor_user(
    state: &AppState,
    headers: &HeaderMap,
    enrollment_token: Option<&str>,
) -> Result<Option<(Uuid, String)>, ApiError> {
    let bearer = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer ").or_else(|| v.strip_prefix("bearer ")))
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let candidate = bearer.or_else(|| {
        enrollment_token
            .map(str::trim)
            .filter(|t| !t.is_empty() && !t.starts_with("l0_pcontrib_"))
    });
    let Some(raw) = candidate else {
        return Ok(None);
    };
    let row = sqlx::query(
        "SELECT t.user_id, COALESCE(u.email, t.user_id::text) AS label
         FROM tokens t JOIN users u ON u.id = t.user_id
         WHERE t.token_hash = $1
           AND t.revoked_at IS NULL
           AND (t.kind IN ('user', 'contributor') OR 'contribute' = ANY(t.scopes) OR 'account' = ANY(t.scopes))
         LIMIT 1",
    )
    .bind(crate::hash_token(raw).to_vec())
    .fetch_optional(&state.db)
    .await
    .map_err(ApiError::internal)?;
    Ok(row.map(|r| (r.get::<Uuid, _>("user_id"), r.get::<String, _>("label"))))
}

/// `POST /v1/workers/enroll`: cryptographic worker enrollment by pool slug (Section 10).
/// - Public network (`target_pool_slug = "public"`): open to everyone. Authenticated callers
///   earn credits to their own account; unauthenticated callers are allowed in anonymous
///   volunteer mode with an explicit warning that work cannot be credited without a token.
/// - Named/private pools: require a valid pool contribution key (`l0_pcontrib_*`) unless the
///   pool allows open contributions. **The pool itself dictates** whether its workers may also
///   serve public network traffic (`allow_public_serving`), never the CLI or Desktop client.
pub async fn enroll_worker(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(mut req): Json<WorkerEnrollmentRequest>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    if req.worker_id.is_empty() || req.public_key.len() != 64 || !req.public_key.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(ApiError::bad("valid worker_id and 64-hex public_key are required"));
    }
    let expected_sig = latent0_platform::enrollment::enrollment_proof_digest(
        &req.worker_id,
        &req.public_key,
        &req.target_pool_slug,
        &req.challenge_nonce,
    );
    if req.signature_hex != expected_sig {
        return Err(ApiError(StatusCode::UNAUTHORIZED, "invalid worker enrollment proof".into()));
    }
    let caller_account = try_resolve_contributor_user(&state, &headers, req.enrollment_token.as_deref()).await?;

    // Collect all provided `l0_pcontrib_*` pool contribution keys (comma-separated or in `extra_enrollment_tokens`).
    let mut pool_keys: Vec<String> = Vec::new();
    for raw in req
        .enrollment_token
        .iter()
        .chain(req.extra_enrollment_tokens.iter())
    {
        for part in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            if part.starts_with("l0_pcontrib_") && !pool_keys.iter().any(|k| k == part) {
                pool_keys.push(part.to_owned());
            }
        }
    }

    // Collect all requested pool slugs (comma-separated in `target_pool_slug` or `target_pool_slugs`).
    let mut requested_slugs: Vec<String> = Vec::new();
    for raw in std::iter::once(&req.target_pool_slug).chain(req.contribution_policy.target_pool_slugs.iter()) {
        for part in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            if !requested_slugs.iter().any(|s| s.eq_ignore_ascii_case(part)) {
                requested_slugs.push(part.to_owned());
            }
        }
    }

    // Resolve pools in priority order: first pool = Primary Home Pool (tier 0), rest = Connected Pools (tier 1).
    let mut resolved_pools: Vec<Pool> = Vec::new();
    let mut key_authorized_pool_ids: BTreeSet<Uuid> = BTreeSet::new();

    for key in &pool_keys {
        let pool_id: Option<Uuid> = sqlx::query_scalar(
            "SELECT pool_id FROM pool_contribution_tokens
             WHERE token_hash=$1 AND revoked_at IS NULL
               AND (expires_at IS NULL OR expires_at > now())
             LIMIT 1",
        )
        .bind(crate::hash_token(key).to_vec())
        .fetch_optional(&state.db)
        .await
        .map_err(ApiError::internal)?;
        let Some(pid) = pool_id else {
            return Err(ApiError(
                StatusCode::FORBIDDEN,
                "invalid, expired, or revoked contribution key".into(),
            ));
        };
        let p = load_pool_by_id(&state.db, pid).await?.ok_or_else(ApiError::not_found)?;
        key_authorized_pool_ids.insert(p.id);
        if !resolved_pools.iter().any(|existing| existing.id == p.id) {
            resolved_pools.push(p);
        }
    }

    let caller_subj = if let Some((uid, _)) = &caller_account {
        Some(load_subject(&state.db, *uid).await?)
    } else {
        None
    };

    for slug in &requested_slugs {
        if slug.eq_ignore_ascii_case("public") {
            let p = ensure_public_pool(&state.db).await?;
            if !resolved_pools.iter().any(|existing| existing.id == p.id) {
                resolved_pools.push(p);
            }
            continue;
        }
        let p = load_pool_by_slug(&state.db, slug)
            .await?
            .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("pool '{slug}' not found")))?;
        if !p.contribution_policy.allow_public_contributions && !key_authorized_pool_ids.contains(&p.id) {
            let mut authorized_by_account = false;
            if let Some(subj) = &caller_subj {
                let (members, grants) = load_pool_members_and_grants(&state.db, p.id).await?;
                let access = evaluate_pool_access(&p, subj, &members, &grants, Utc::now());
                authorized_by_account = access.has(Permission::ContributeCompute)
                    || access.has(Permission::ManageWorkers)
                    || access.has(Permission::ManagePoolConfig);
            }
            if !authorized_by_account {
                return Err(ApiError(
                    StatusCode::FORBIDDEN,
                    format!("pool '{}' is private; pass its contribution key with --key <key>", p.slug),
                ));
            }
        }
        if !resolved_pools.iter().any(|existing| existing.id == p.id) {
            resolved_pools.push(p);
        }
    }

    if resolved_pools.is_empty() {
        return Err(ApiError::bad(
            "provide one or more contribution keys (--key k1,k2), pool slugs (--pool p1,p2), or --public",
        ));
    }

    // Prefer the first non-public pool as the worker's Primary Home Pool when mixing private + public
    // so the private pool's policy governs public serving and gets tier-0 priority!
    let primary_idx = resolved_pools
        .iter()
        .position(|p| p.kind != PoolKind::Public)
        .unwrap_or(0);
    if primary_idx > 0 {
        let primary = resolved_pools.remove(primary_idx);
        resolved_pools.insert(0, primary);
    }
    let pool = resolved_pools[0].clone();
    let requested_public_explicit = req.contribution_policy.public_enabled
        || resolved_pools.iter().any(|p| p.kind == PoolKind::Public);

    // Determine the worker's credit-receiving owner account:
    // - Authenticated caller -> caller's own account earns credits (unless joining via private pool key only)
    // - Public pool + no token -> anonymous volunteer account (allowed, but uncredited with warning!)
    // - Private/team pool -> pool owner account (credits from public serving accrue to pool/owner)
    let (worker_owner_id, credited, credit_account, warning) = if pool.kind == PoolKind::Public {
        if let Some((uid, label)) = caller_account {
            (uid, true, Some(label), None)
        } else {
            (
                PUBLIC_VOLUNTEER_USER_ID,
                false,
                None,
                Some(
                    "Running in anonymous public mode without an account or contribution token: anyone on the public network can call this worker, and verified work cannot be credited to your account. Sign in (`latent0 login`) or pass `--key <token>` to earn credits."
                        .to_string(),
                ),
            )
        }
    } else if let Some((uid, label)) = caller_account {
        if key_authorized_pool_ids.is_empty() {
            (uid, true, Some(label), None)
        } else {
            (pool.owner_user_id, true, None, None)
        }
    } else {
        (pool.owner_user_id, true, None, None)
    };

    // Pool-dictated public serving policy: CLI/Desktop cannot override a private pool's policy!
    let public_serving_allowed =
        pool.kind == PoolKind::Public || pool.contribution_policy.allow_public_serving;
    let public_overflow_allowed =
        pool.kind == PoolKind::Public || pool.routing_policy.public_network_enabled;
    let policy_note = if pool.kind != PoolKind::Public && requested_public_explicit && !public_serving_allowed {
        Some(format!(
            "Pool '{}' does not allow public network serving (controlled by Pool Settings, not CLI/Desktop flags). This worker will only serve its authorized pool(s).",
            pool.slug
        ))
    } else {
        None
    };
    if !public_serving_allowed {
        resolved_pools.retain(|p| p.kind != PoolKind::Public);
    }
    req.contribution_policy.public_enabled = public_serving_allowed;
    req.contribution_policy.target_pool_slugs = resolved_pools.iter().map(|p| p.slug.clone()).collect();

    let raw_cred = latent0_platform::store::generate_token("wrk");
    let cred_hash = crate::hash_token(&raw_cred).to_vec();
    let token_id = Uuid::new_v4();
    let token_label = format!("enrolled:{}:{}", pool.slug, req.worker_id);
    sqlx::query(
        "INSERT INTO tokens (id, user_id, kind, label, token_hash, scopes)
         VALUES ($1, $2, 'contributor', $3, $4, ARRAY['contribute']::text[])",
    )
    .bind(token_id)
    .bind(worker_owner_id)
    .bind(&token_label)
    .bind(&cred_hash)
    .execute(&state.db)
    .await
    .map_err(ApiError::internal)?;

    let policy_json = serde_json::to_value(&req.contribution_policy).map_err(ApiError::internal)?;
    let init_caps = if public_serving_allowed {
        json!(["secret-sharing", "verified-shards", "pool:network"])
    } else {
        json!(["secret-sharing", "verified-shards"])
    };
    sqlx::query(
        "INSERT INTO workers (id, user_id, contributor_token_id, public_key, endpoint_url, state, capabilities, home_pool_id, display_name, public_opted_in, contribution_policy, credential_hash, last_seen_at)
         VALUES ($1, $2, $3, $4, '', 'available', $10, $5, $6, $7, $8, $9, now())
         ON CONFLICT (id) DO UPDATE
         SET user_id = EXCLUDED.user_id,
             contributor_token_id = EXCLUDED.contributor_token_id,
             home_pool_id = EXCLUDED.home_pool_id,
             display_name = EXCLUDED.display_name,
             public_opted_in = EXCLUDED.public_opted_in,
             contribution_policy = EXCLUDED.contribution_policy,
             credential_hash = EXCLUDED.credential_hash,
             last_seen_at = now()
         WHERE workers.public_key = EXCLUDED.public_key",
    )
    .bind(&req.worker_id)
    .bind(worker_owner_id)
    .bind(token_id)
    .bind(&req.public_key)
    .bind(pool.id)
    .bind(&req.display_name)
    .bind(public_serving_allowed)
    .bind(&policy_json)
    .bind(&cred_hash)
    .bind(&init_caps)
    .execute(&state.db)
    .await
    .map_err(ApiError::internal)?;

    // Synchronize all authorized pools for this worker: disable removed pools, enable all resolved pools!
    let resolved_ids: Vec<Uuid> = resolved_pools.iter().map(|p| p.id).collect();
    sqlx::query(
        "UPDATE worker_pool_authorizations
         SET enabled = false, updated_at = now()
         WHERE worker_id = $1 AND NOT (target_pool_id = ANY($2))",
    )
    .bind(&req.worker_id)
    .bind(&resolved_ids)
    .execute(&state.db)
    .await
    .map_err(ApiError::internal)?;

    let disc_json = serde_json::to_value(WorkerDisclosurePolicy::default()).map_err(ApiError::internal)?;
    for target in &resolved_pools {
        sqlx::query(
            "INSERT INTO worker_pool_authorizations (worker_id, worker_owner_user_id, target_pool_id, enabled, disclosure_policy)
             VALUES ($1, $2, $3, true, $4)
             ON CONFLICT (worker_id, target_pool_id) DO UPDATE SET worker_owner_user_id = EXCLUDED.worker_owner_user_id, enabled = true, updated_at = now()",
        )
        .bind(&req.worker_id)
        .bind(worker_owner_id)
        .bind(target.id)
        .bind(&disc_json)
        .execute(&state.db)
        .await
        .map_err(ApiError::internal)?;
    }

    let pool_slugs: Vec<String> = resolved_pools.iter().map(|p| p.slug.clone()).collect();
    let connected_pool_slugs: Vec<String> = resolved_pools
        .iter()
        .skip(1)
        .filter(|p| p.kind != PoolKind::Public)
        .map(|p| p.slug.clone())
        .collect();
    let all_approved = resolved_pools
        .iter()
        .all(|p| !p.contribution_policy.require_approval);

    Ok((
        StatusCode::CREATED,
        Json(json!({
            "worker_id": req.worker_id,
            "pool_id": pool.id,
            "pool_slug": pool.slug,
            "primary_pool_slug": pool.slug,
            "pool_slugs": pool_slugs,
            "connected_pool_slugs": connected_pool_slugs,
            "pool_kind": format!("{:?}", pool.kind).to_lowercase(),
            "worker_credential": raw_cred,
            "approved": all_approved,
            "public_serving_allowed": public_serving_allowed,
            "public_overflow_allowed": public_overflow_allowed,
            "credited": credited,
            "credit_account": credit_account,
            "warning": warning,
            "policy_note": policy_note,
            "enrolled_at": Utc::now(),
        })),
    ))
}

fn escape_xml(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(c),
        }
    }
    out
}

/// `GET /v1/public/pools`: list all user/community pools marked for public contribution
/// (`allow_public_contributions = true`), excluding the built-in `public` network setting.
/// Never leaks worker IDs, keys, or member emails.
pub async fn list_public_contribution_pools(
    State(state): State<AppState>,
) -> Result<Json<Value>, ApiError> {
    let rows = sqlx::query(
        "SELECT p.id, p.slug, p.name, p.description, p.kind,
                (SELECT count(DISTINCT w.id) FROM workers w
                 WHERE (w.home_pool_id = p.id
                    OR EXISTS (SELECT 1 FROM worker_pool_authorizations a WHERE a.worker_id=w.id AND a.target_pool_id=p.id AND a.enabled=true))
                   AND w.state IN ('online','available','busy')
                   AND w.last_seen_at > now() - interval '30 seconds')::bigint AS online_workers
         FROM pools p
         WHERE p.kind <> 'public'
           AND (p.allow_public_contributions = true
                OR COALESCE((p.contribution_policy->>'allow_public_contributions')::boolean, false) = true)
         ORDER BY online_workers DESC, p.created_at DESC
         LIMIT 100",
    )
    .fetch_all(&state.db)
    .await
    .map_err(ApiError::internal)?;

    let pools: Vec<Value> = rows
        .into_iter()
        .map(|r| {
            json!({
                "id": r.get::<Uuid, _>("id"),
                "slug": r.get::<String, _>("slug"),
                "name": r.get::<String, _>("name"),
                "description": r.get::<Option<String>, _>("description").unwrap_or_default(),
                "kind": r.get::<String, _>("kind"),
                "allow_public_contributions": true,
                "online_workers": r.get::<i64, _>("online_workers"),
            })
        })
        .collect();

    Ok(Json(json!({ "pools": pools })))
}

/// `GET /v1/public/pools/{slug}`: safe public metadata for the OAuth-style Community Compute
/// consent screen (`/pools/:slug`). Never leaks worker IDs, keys, or member emails.
pub async fn get_public_pool_info(
    State(state): State<AppState>,
    Path(slug): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let clean_slug = slug.trim().trim_end_matches(".json");
    let pool = if clean_slug.eq_ignore_ascii_case("public") {
        ensure_public_pool(&state.db).await?
    } else {
        load_pool_by_slug(&state.db, clean_slug)
            .await?
            .ok_or_else(ApiError::not_found)?
    };
    let online_workers: i64 = sqlx::query_scalar(
        "SELECT count(DISTINCT w.id) FROM workers w
         WHERE (w.home_pool_id = $1
            OR EXISTS (SELECT 1 FROM worker_pool_authorizations a WHERE a.worker_id=w.id AND a.target_pool_id=$1 AND a.enabled=true))
           AND w.state IN ('online','available','busy')
           AND w.last_seen_at > now() - interval '30 seconds'",
    )
    .bind(pool.id)
    .fetch_one(&state.db)
    .await
    .unwrap_or(0);

    Ok(Json(json!({
        "id": pool.id,
        "slug": pool.slug,
        "name": pool.name,
        "description": pool.description,
        "kind": format!("{:?}", pool.kind).to_lowercase(),
        "allow_public_contributions": pool.kind == PoolKind::Public || pool.contribution_policy.allow_public_contributions,
        "allow_public_serving": pool.kind == PoolKind::Public || pool.contribution_policy.allow_public_serving,
        "allow_public_outbound": pool.kind == PoolKind::Public || pool.routing_policy.public_network_enabled,
        "online_workers": online_workers,
    })))
}

#[derive(Deserialize)]
pub struct BadgeQuery {
    #[serde(default)]
    pub style: Option<String>,
    #[serde(default)]
    pub label: Option<String>,
}

/// `GET /v1/badges/pool/{slug}` (also accepts `{slug}.svg`): live shields-style SVG badge
/// for GitHub READMEs and websites linking directly to `https://latent0.com/contribute/{slug}`.
pub async fn pool_badge_svg(
    State(state): State<AppState>,
    Path(raw_slug): Path<String>,
    axum::extract::Query(q): axum::extract::Query<BadgeQuery>,
) -> impl axum::response::IntoResponse {
    let clean_slug = raw_slug.trim().trim_end_matches(".svg");
    let (pool_name, online_workers) = if clean_slug.eq_ignore_ascii_case("public") {
        let n: i64 = sqlx::query_scalar(
            "SELECT count(*) FROM workers WHERE state IN ('online','available','busy') AND last_seen_at > now() - interval '30 seconds'",
        )
        .fetch_one(&state.db)
        .await
        .unwrap_or(0);
        ("Public Network".to_string(), n)
    } else if let Ok(Some(pool)) = load_pool_by_slug(&state.db, clean_slug).await {
        let n: i64 = sqlx::query_scalar(
            "SELECT count(DISTINCT w.id) FROM workers w
             WHERE (w.home_pool_id = $1
                OR EXISTS (SELECT 1 FROM worker_pool_authorizations a WHERE a.worker_id=w.id AND a.target_pool_id=$1 AND a.enabled=true))
               AND w.state IN ('online','available','busy')
               AND w.last_seen_at > now() - interval '30 seconds'",
        )
        .bind(pool.id)
        .fetch_one(&state.db)
        .await
        .unwrap_or(0);
        (pool.name, n)
    } else {
        (clean_slug.to_string(), 0)
    };

    let style = q.style.as_deref().unwrap_or("violet");
    let left = q
        .label
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.chars().take(32).collect::<String>())
        .unwrap_or_else(|| match style {
            "dark" => "Latent0".into(),
            "compact" => "Community AI".into(),
            _ => "Latent0 · Community AI".into(),
        });
    let right = match style {
        "dark" => {
            if online_workers > 0 {
                format!("Don't just donate. Compute · {online_workers} live")
            } else {
                "Don't just donate. Compute".into()
            }
        }
        "compact" => {
            if online_workers > 0 {
                format!("Contribute · {online_workers} live")
            } else {
                "Contribute Compute".into()
            }
        }
        _ => {
            if online_workers > 0 {
                format!("Contribute to {} · {} live", pool_name.chars().take(22).collect::<String>(), online_workers)
            } else {
                "Contribute AI Compute".into()
            }
        }
    };

    let left_w = ((left.len() as u32) * 7 + 22).max(76);
    let right_w = ((right.len() as u32) * 7 + 22).max(116);
    let total_w = left_w + right_w;
    let left_x = left_w / 2;
    let right_x = left_w + right_w / 2;
    let (left_bg, right_bg) = match style {
        "dark" => ("#0b071f", "#4f00d7"),
        "compact" => ("#1e1b4b", "#7628f5"),
        _ => ("#15102b", "#7628f5"),
    };
    let left_esc = escape_xml(&left);
    let right_esc = escape_xml(&right);

    let svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="28" role="img" aria-label="{left_esc}: {right_esc}">
  <title>{left_esc}: {right_esc}</title>
  <clipPath id="r"><rect width="{total_w}" height="28" rx="6" fill="#fff"/></clipPath>
  <g clip-path="url(#r)">
    <rect width="{left_w}" height="28" fill="{left_bg}"/>
    <rect x="{left_w}" width="{right_w}" height="28" fill="{right_bg}"/>
  </g>
  <g fill="#fff" text-anchor="middle" font-family="Inter,system-ui,-apple-system,Segoe UI,Roboto,sans-serif" font-size="11.5" font-weight="600">
    <text x="{left_x}" y="18">{left_esc}</text>
    <text x="{right_x}" y="18">{right_esc}</text>
  </g>
</svg>"##
    );

    (
        StatusCode::OK,
        [
            (axum::http::header::CONTENT_TYPE, "image/svg+xml; charset=utf-8"),
            (axum::http::header::CACHE_CONTROL, "public, max-age=60"),
        ],
        svg,
    )
}

#[derive(Deserialize)]
pub struct AuthorizeContributorBody {
    /// Slug of the user's own source pool whose idle workers will contribute to the target pool.
    /// If omitted, returns CLI/Desktop onboarding details for this device.
    #[serde(default)]
    pub source_pool_slug: Option<String>,
}

/// `POST /v1/pools/{slug}/authorize-contributor`: OAuth-style consent endpoint allowing an
/// authenticated user to authorize one of their own pools to contribute idle compute to a
/// community or open pool (own-pool priority always preserved; revocable anytime).
pub async fn authorize_pool_contributor(
    State(state): State<AppState>,
    Path(target_slug): Path<String>,
    headers: HeaderMap,
    Json(body): Json<AuthorizeContributorBody>,
) -> Result<Json<Value>, ApiError> {
    let p = authenticate(&state, &headers, &["user", "api"]).await?;
    let target_pool = if target_slug.eq_ignore_ascii_case("public") {
        ensure_public_pool(&state.db).await?
    } else {
        load_pool_by_slug(&state.db, &target_slug)
            .await?
            .ok_or_else(ApiError::not_found)?
    };
    let subj = load_subject(&state.db, p.user_id).await?;
    let (members, grants) = load_pool_members_and_grants(&state.db, target_pool.id).await?;
    let access = evaluate_pool_access(&target_pool, &subj, &members, &grants, Utc::now());
    let can_contribute = target_pool.kind == PoolKind::Public
        || target_pool.contribution_policy.allow_public_contributions
        || access.has(Permission::ContributeCompute);
    if !can_contribute {
        return Err(ApiError(
            StatusCode::FORBIDDEN,
            format!(
                "pool '{}' does not accept open community contributions; ask its admin for a contribution key",
                target_pool.slug
            ),
        ));
    }

    let mut workers_linked: i64 = 0;
    let mut resolved_source: Option<String> = None;

    if let Some(src_slug) = body.source_pool_slug.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        let src_pool = load_pool_for_user(&state.db, p.user_id, src_slug)
            .await?
            .ok_or_else(|| ApiError::bad("source pool not found"))?;
        let (src_members, src_grants) = load_pool_members_and_grants(&state.db, src_pool.id).await?;
        let src_access = evaluate_pool_access(&src_pool, &subj, &src_members, &src_grants, Utc::now());
        if !src_access.has(Permission::ManageWorkers) && !src_access.has(Permission::ManagePoolConfig) {
            return Err(ApiError(
                StatusCode::FORBIDDEN,
                format!("you do not have permission to authorize workers from pool '{}'", src_pool.slug),
            ));
        }
        // Link all workers in the user's source pool to contribute idle compute to target_pool.
        // Own-pool priority is strictly preserved by the planner and scheduler!
        let res = sqlx::query(
            "INSERT INTO worker_pool_authorizations (worker_id, worker_owner_user_id, target_pool_id, enabled, disclosure_policy)
             SELECT w.id, w.user_id, $2, true, $3
             FROM workers w
             WHERE w.home_pool_id = $1 AND w.user_id = $4
             ON CONFLICT (worker_id, target_pool_id) DO UPDATE SET enabled = true, updated_at = now()",
        )
        .bind(src_pool.id)
        .bind(target_pool.id)
        .bind(serde_json::to_value(WorkerDisclosurePolicy::default()).map_err(ApiError::internal)?)
        .bind(p.user_id)
        .execute(&state.db)
        .await
        .map_err(ApiError::internal)?;
        workers_linked = res.rows_affected() as i64;

        // If target is the public network, also enable allow_public_serving on the source pool!
        if target_pool.kind == PoolKind::Public {
            let mut next_cp = src_pool.contribution_policy.clone();
            next_cp.allow_public_serving = true;
            let cp_json = serde_json::to_value(&next_cp).map_err(ApiError::internal)?;
            sqlx::query("UPDATE pools SET contribution_policy = $2, updated_at = now() WHERE id = $1")
                .bind(src_pool.id)
                .bind(&cp_json)
                .execute(&state.db)
                .await
                .map_err(ApiError::internal)?;
            sqlx::query(
                "UPDATE workers SET public_opted_in = true,
                    capabilities = CASE WHEN capabilities ? 'pool:network' THEN capabilities ELSE capabilities || '[\"pool:network\"]'::jsonb END
                 WHERE home_pool_id = $1",
            )
            .bind(src_pool.id)
            .execute(&state.db)
            .await
            .map_err(ApiError::internal)?;
        }
        resolved_source = Some(src_pool.slug);
    }

    let cli_command = if target_pool.kind == PoolKind::Public {
        "latent0 contribute --public".to_string()
    } else {
        format!("latent0 contribute --pool {}", target_pool.slug)
    };

    Ok(Json(json!({
        "authorized": true,
        "target_pool_slug": target_pool.slug,
        "target_pool_name": target_pool.name,
        "source_pool_slug": resolved_source,
        "workers_linked": workers_linked,
        "priority": "own_pool_first",
        "cli_command": cli_command,
    })))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_network_workers_snapshot_exposes_only_anonymous_coarse_blocks() {
        crate::network::record_worker_event(
            "secret-node-hostname-42",
            "process",
            Some("Qwen/Qwen2.5-7B-Instruct"),
            Some("L0..15"),
            Some(128),
            Some(&json!(["accel:gpu", "threads:24", "mem:68719476736"])),
        );
        let snap = crate::network::workers_snapshot();
        let serialized = snap.to_string();
        assert!(snap["blocks"].is_array());
        assert!(snap.get("workers").is_none(), "legacy per-worker tile list must not be exposed publicly");
        assert!(snap.get("recent").is_none(), "per-worker transition history must not be exposed publicly");
        for forbidden in ["slot_id", "secret-node", "Qwen", "L0..15", "gpu", "threads", "mem_gib", "transitions"] {
            assert!(!serialized.contains(forbidden), "public workers snapshot leaked {forbidden:?}: {serialized}");
        }
        // Clean up global state
        crate::network::record_worker_event("secret-node-hostname-42", "offline", None, None, None, None);
    }
}

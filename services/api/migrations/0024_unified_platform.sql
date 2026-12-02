-- Unified Latent0 Platform schema (non-destructive, preserves all existing users, tokens,
-- workers, worker_groups, earnings, payout_accounts, credits, and telemetry).

-- 1. Pools: fundamental resource, permission, and accounting boundary.
CREATE TABLE IF NOT EXISTS pools (
    id UUID PRIMARY KEY,
    slug TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL CHECK (kind IN ('personal', 'team', 'community', 'public')),
    owner_user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    allow_public_contributions BOOLEAN NOT NULL DEFAULT false,
    require_worker_approval BOOLEAN NOT NULL DEFAULT false,
    contribution_policy JSONB NOT NULL DEFAULT '{}'::jsonb,
    model_policy JSONB NOT NULL DEFAULT '{}'::jsonb,
    security_policy JSONB NOT NULL DEFAULT '{"require_verified_execution":true,"min_shares":3,"threshold":2,"require_independent_operators":true,"allow_single_owner_local":true}'::jsonb,
    routing_policy JSONB NOT NULL DEFAULT '{"mode":"local_only","priority":[{"target":"own_workers"}],"allowed_pool_ids":[],"public_network_enabled":false,"allow_hybrid":false,"fallback":{"action":"reject"},"max_external_spend_daily":0,"revocation_policy":"cancel_and_settle_completed"}'::jsonb,
    network_restrictions JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS pools_owner_idx ON pools(owner_user_id);

-- 2. Pool memberships and explicit roles.
CREATE TABLE IF NOT EXISTS pool_members (
    pool_id UUID NOT NULL REFERENCES pools(id) ON DELETE CASCADE,
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('owner', 'administrator', 'operator', 'developer', 'viewer')),
    extra_permissions TEXT[] NOT NULL DEFAULT '{}',
    denied_permissions TEXT[] NOT NULL DEFAULT '{}',
    invited_by UUID REFERENCES users(id) ON DELETE SET NULL,
    joined_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (pool_id, user_id)
);
CREATE INDEX IF NOT EXISTS pool_members_user_idx ON pool_members(user_id);

-- 3. Cross-pool explicit permission grants (independent permissions, expiry, revocation, quotas).
CREATE TABLE IF NOT EXISTS pool_permission_grants (
    id UUID PRIMARY KEY,
    pool_id UUID NOT NULL REFERENCES pools(id) ON DELETE CASCADE,
    target JSONB NOT NULL,
    permissions TEXT[] NOT NULL,
    quotas JSONB NOT NULL DEFAULT '{}'::jsonb,
    granted_by UUID NOT NULL REFERENCES users(id),
    note TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at TIMESTAMPTZ,
    revoked_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS pool_permission_grants_pool_idx ON pool_permission_grants(pool_id) WHERE revoked_at IS NULL;

-- 4. Bilateral worker-to-pool authorizations & contributor-controlled disclosure policies.
CREATE TABLE IF NOT EXISTS worker_pool_authorizations (
    worker_id TEXT NOT NULL REFERENCES workers(id) ON DELETE CASCADE,
    worker_owner_user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    target_pool_id UUID NOT NULL REFERENCES pools(id) ON DELETE CASCADE,
    enabled BOOLEAN NOT NULL DEFAULT true,
    disclosure_policy JSONB NOT NULL DEFAULT '{"show_name":true,"show_status":true,"show_hardware":false,"show_operational":false,"show_earnings":false,"allow_remote_management":false}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (worker_id, target_pool_id)
);
CREATE INDEX IF NOT EXISTS worker_pool_auth_pool_idx ON worker_pool_authorizations(target_pool_id) WHERE enabled;

-- 4b. Pool contribution tokens (required to enroll workers into private pools where allow_public_contributions = false).
CREATE TABLE IF NOT EXISTS pool_contribution_tokens (
    id UUID PRIMARY KEY,
    pool_id UUID NOT NULL REFERENCES pools(id) ON DELETE CASCADE,
    label TEXT NOT NULL,
    token_hash BYTEA NOT NULL UNIQUE,
    created_by UUID NOT NULL REFERENCES users(id),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at TIMESTAMPTZ,
    revoked_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS pool_contribution_tokens_pool_idx
    ON pool_contribution_tokens(pool_id) WHERE revoked_at IS NULL;

-- 5. Tokenless worker enrollment & idle-first contribution policy columns on existing workers table.
ALTER TABLE workers ADD COLUMN IF NOT EXISTS home_pool_id UUID REFERENCES pools(id) ON DELETE SET NULL;
ALTER TABLE workers ADD COLUMN IF NOT EXISTS public_opted_in BOOLEAN NOT NULL DEFAULT false;
ALTER TABLE workers ADD COLUMN IF NOT EXISTS contribution_policy JSONB NOT NULL DEFAULT '{"enabled":false,"public_enabled":false,"only_when_idle":true,"max_cpu_percent":50,"max_ram_bytes":8589934592,"max_disk_bytes":21474836480,"gpu_enabled":true,"local_demand_action":"drain","target_pool_slugs":[]}'::jsonb;
ALTER TABLE workers ADD COLUMN IF NOT EXISTS credential_hash BYTEA;
CREATE UNIQUE INDEX IF NOT EXISTS workers_credential_hash_idx ON workers(credential_hash) WHERE credential_hash IS NOT NULL;

-- 6. Pool-scoped append-only idempotent credit ledger & credit spending grants.
CREATE TABLE IF NOT EXISTS pool_credit_ledger (
    id UUID PRIMARY KEY,
    pool_id UUID NOT NULL REFERENCES pools(id) ON DELETE CASCADE,
    idempotency_key TEXT NOT NULL UNIQUE,
    kind TEXT NOT NULL CHECK (kind IN ('purchase', 'earn', 'charge', 'transfer_in', 'transfer_out', 'grant', 'fee', 'adjust')),
    amount BIGINT NOT NULL,
    actor_user_id UUID REFERENCES users(id) ON DELETE SET NULL,
    session_id UUID,
    worker_id TEXT,
    note TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS pool_credit_ledger_pool_idx ON pool_credit_ledger(pool_id, created_at DESC);

CREATE TABLE IF NOT EXISTS credit_spending_grants (
    id UUID PRIMARY KEY,
    credit_owner_pool_id UUID NOT NULL REFERENCES pools(id) ON DELETE CASCADE,
    authorized_user_id UUID REFERENCES users(id) ON DELETE CASCADE,
    authorized_source_pool_id UUID REFERENCES pools(id) ON DELETE CASCADE,
    authorized_service_account_id UUID,
    per_request_limit BIGINT,
    daily_limit BIGINT,
    monthly_limit BIGINT,
    allowed_models TEXT[] NOT NULL DEFAULT '{}',
    allowed_execution_pool_ids UUID[] NOT NULL DEFAULT '{}',
    allow_public_network BOOLEAN NOT NULL DEFAULT false,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at TIMESTAMPTZ,
    revoked_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS credit_spending_grants_owner_idx ON credit_spending_grants(credit_owner_pool_id) WHERE revoked_at IS NULL;

-- 7. Durable model registration jobs & per-pool model enablement.
CREATE TABLE IF NOT EXISTS model_registration_jobs (
    id UUID PRIMARY KEY,
    model_id TEXT NOT NULL,
    pool_id UUID REFERENCES pools(id) ON DELETE SET NULL,
    registry_dir TEXT NOT NULL DEFAULT '',
    state TEXT NOT NULL CHECK (state IN ('queued', 'downloading', 'converting', 'validating', 'publishing', 'completed', 'failed')),
    progress_percent SMALLINT NOT NULL DEFAULT 0,
    stage TEXT NOT NULL DEFAULT 'queued',
    manifest_digest TEXT,
    error TEXT,
    enable_after_register BOOLEAN NOT NULL DEFAULT true,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS model_registration_jobs_model_idx ON model_registration_jobs(model_id, created_at DESC);

CREATE TABLE IF NOT EXISTS pool_models (
    pool_id UUID NOT NULL REFERENCES pools(id) ON DELETE CASCADE,
    model_id TEXT NOT NULL,
    enabled BOOLEAN NOT NULL DEFAULT true,
    published_public BOOLEAN NOT NULL DEFAULT false,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (pool_id, model_id)
);

-- 8. Append-only pool audit history.
CREATE TABLE IF NOT EXISTS pool_audit_log (
    id UUID PRIMARY KEY,
    pool_id UUID NOT NULL REFERENCES pools(id) ON DELETE CASCADE,
    actor_user_id UUID REFERENCES users(id) ON DELETE SET NULL,
    action TEXT NOT NULL,
    detail JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS pool_audit_log_pool_idx ON pool_audit_log(pool_id, created_at DESC);

-- 9. Idempotent migration of all existing users into personal pools (preserving accounts, credits, workers).
INSERT INTO pools (id, slug, name, description, kind, owner_user_id)
SELECT u.id,
       'personal-' || substring(replace(u.id::text, '-', ''), 1, 8),
       'Personal',
       'Personal compute pool',
       'personal',
       u.id
FROM users u
WHERE NOT EXISTS (
    SELECT 1 FROM pools p WHERE p.owner_user_id = u.id AND p.kind = 'personal'
)
ON CONFLICT (slug) DO NOTHING;

INSERT INTO pool_members (pool_id, user_id, role)
SELECT p.id, p.owner_user_id, 'owner'
FROM pools p
WHERE p.kind = 'personal'
ON CONFLICT (pool_id, user_id) DO NOTHING;

UPDATE workers w
SET home_pool_id = p.id
FROM pools p
WHERE w.home_pool_id IS NULL
  AND p.owner_user_id = w.user_id
  AND p.kind = 'personal';

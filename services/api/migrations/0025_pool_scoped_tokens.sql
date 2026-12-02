-- Pool-scoped API keys and single built-in contribution key per pool.
-- Non-destructive & idempotent: preserves all existing tokens and pools.

ALTER TABLE tokens ADD COLUMN IF NOT EXISTS pool_id UUID REFERENCES pools(id) ON DELETE CASCADE;
CREATE INDEX IF NOT EXISTS tokens_pool_idx ON tokens(pool_id) WHERE revoked_at IS NULL;

ALTER TABLE pools ADD COLUMN IF NOT EXISTS contribution_key TEXT;

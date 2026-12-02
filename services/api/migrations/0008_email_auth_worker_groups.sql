ALTER TABLE users
    ADD COLUMN IF NOT EXISTS email TEXT;

CREATE UNIQUE INDEX IF NOT EXISTS users_email_lower_idx
    ON users (lower(email))
    WHERE email IS NOT NULL;

CREATE TABLE IF NOT EXISTS login_challenges (
    id UUID PRIMARY KEY,
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    email TEXT NOT NULL,
    token_hash BYTEA NOT NULL UNIQUE,
    expires_at TIMESTAMPTZ NOT NULL,
    consumed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS login_challenges_user_idx ON login_challenges(user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS worker_groups (
    id UUID PRIMARY KEY,
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX IF NOT EXISTS worker_groups_user_name_idx
    ON worker_groups(user_id, lower(name));

ALTER TABLE workers
    ALTER COLUMN contributor_token_id DROP NOT NULL;

ALTER TABLE workers
    ADD COLUMN IF NOT EXISTS group_id UUID REFERENCES worker_groups(id) ON DELETE SET NULL;

ALTER TABLE workers
    ADD COLUMN IF NOT EXISTS display_name TEXT;

CREATE INDEX IF NOT EXISTS workers_group_idx ON workers(group_id);

-- Dedicated short-lived single-use challenge table for password -> 2FA (TOTP) sign-in.
-- Separate from legacy magic-link `login_challenges`.

CREATE TABLE IF NOT EXISTS two_factor_challenges (
    id UUID PRIMARY KEY,
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    expires_at TIMESTAMPTZ NOT NULL,
    consumed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS two_factor_challenges_user_idx
    ON two_factor_challenges (user_id, expires_at);

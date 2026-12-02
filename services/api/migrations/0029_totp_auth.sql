-- Mandatory TOTP 2FA registration & sign-in (no outbound email confirmation required).

ALTER TABLE users
    ADD COLUMN IF NOT EXISTS totp_secret_b32 TEXT,
    ADD COLUMN IF NOT EXISTS totp_enabled_at TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS totp_last_step BIGINT;

CREATE TABLE IF NOT EXISTS pending_registrations (
    id UUID PRIMARY KEY,
    email TEXT NOT NULL,
    totp_secret_b32 TEXT NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    consumed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS pending_registrations_email_idx
    ON pending_registrations (lower(email));

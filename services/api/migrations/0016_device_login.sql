-- Device-code login (RFC 8628 style) for the CLI, desktop and headless machines: the device
-- shows a short user code, a signed-in user approves it (website or another signed-in CLI),
-- and the device polls once with its secret device code to receive a user token.
CREATE TABLE IF NOT EXISTS device_logins (
    id UUID PRIMARY KEY,
    device_code_hash BYTEA NOT NULL UNIQUE,
    user_code TEXT NOT NULL,
    client_name TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at TIMESTAMPTZ NOT NULL,
    -- polling interval in seconds (raised on slow_down) and the last poll time
    interval_s INTEGER NOT NULL DEFAULT 5,
    last_poll_at TIMESTAMPTZ,
    state TEXT NOT NULL DEFAULT 'pending' CHECK (state IN ('pending', 'approved', 'denied', 'consumed')),
    user_id UUID REFERENCES users(id) ON DELETE CASCADE,
    decided_at TIMESTAMPTZ,
    consumed_at TIMESTAMPTZ
);
-- a user code is unique among live (pending) requests
CREATE UNIQUE INDEX IF NOT EXISTS device_logins_pending_code_idx ON device_logins(user_code) WHERE state = 'pending';
CREATE INDEX IF NOT EXISTS device_logins_expiry_idx ON device_logins(expires_at);

-- failed approval attempts per user (wrong or expired code): bounded to stop code guessing
CREATE TABLE IF NOT EXISTS device_approval_failures (
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS device_approval_failures_idx ON device_approval_failures(user_id, at DESC);

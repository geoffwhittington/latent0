-- Each user's own client-measured network round trip to workers it used (private sessions run
-- the client on the user's device, so "near" is per user). Only ever used to schedule that same
-- user's sessions: a client misreporting can only mislead its own placement.
CREATE TABLE IF NOT EXISTS user_worker_rtt (
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    worker_id TEXT NOT NULL,
    rtt_ms DOUBLE PRECISION NOT NULL,
    samples BIGINT NOT NULL DEFAULT 1,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, worker_id)
);

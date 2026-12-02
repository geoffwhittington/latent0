-- Append-only audit of tier overrides (an override can lift a quarantine). No foreign key
-- cascade and no retention pruning: records outlive the worker row and the event retention.
CREATE TABLE IF NOT EXISTS tier_override_audit (
    id BIGSERIAL PRIMARY KEY,
    at TIMESTAMPTZ NOT NULL DEFAULT now(),
    worker_id TEXT NOT NULL,
    actor TEXT NOT NULL,
    tier TEXT,
    reason TEXT NOT NULL,
    hours INTEGER NOT NULL
);

-- Worker performance profiles, measured from real verified jobs (see docs/WORKER_REPUTATION.md),
-- and aggregated public network samples (see docs/NETWORK_TELEMETRY.md).

CREATE TABLE IF NOT EXISTS worker_perf (
    worker_id TEXT PRIMARY KEY REFERENCES workers(id) ON DELETE CASCADE,
    -- reputation::Profile, as JSON (counters, decayed outcomes, smoothed latencies)
    profile JSONB NOT NULL DEFAULT '{}'::jsonb,
    -- last computed classification (scheduling only, never a security decision)
    tier TEXT NOT NULL DEFAULT 'probation',
    score DOUBLE PRECISION,
    -- audited administrator override of the tier (never bypasses security checks)
    tier_override TEXT,
    override_reason TEXT,
    override_actor TEXT,
    override_until TIMESTAMPTZ,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- bounded per-worker history (outcomes, tier changes, overrides); pruned by retention
CREATE TABLE IF NOT EXISTS worker_perf_events (
    id BIGSERIAL PRIMARY KEY,
    worker_id TEXT NOT NULL REFERENCES workers(id) ON DELETE CASCADE,
    at TIMESTAMPTZ NOT NULL DEFAULT now(),
    kind TEXT NOT NULL,
    detail JSONB NOT NULL DEFAULT '{}'::jsonb
);
CREATE INDEX IF NOT EXISTS worker_perf_events_worker_idx ON worker_perf_events(worker_id, at DESC);

-- one row per minute: aggregate counts only (no worker identifiers, no per-operator data)
CREATE TABLE IF NOT EXISTS network_samples (
    at TIMESTAMPTZ PRIMARY KEY,
    workers_connected INTEGER NOT NULL,
    workers_available INTEGER NOT NULL,
    workers_busy INTEGER NOT NULL,
    workers_gpu INTEGER NOT NULL,
    cpu_threads_advertised BIGINT NOT NULL,
    cpu_threads_available BIGINT NOT NULL,
    mem_advertised_bytes BIGINT NOT NULL,
    mem_available_bytes BIGINT NOT NULL,
    sessions_active INTEGER NOT NULL,
    tasks_completed INTEGER NOT NULL,
    tasks_failed INTEGER NOT NULL,
    tokens_verified BIGINT NOT NULL,
    models_ready INTEGER NOT NULL
);

-- Verified-task counters per minute, incremented when a task finishes. Independent of task
-- rows, which may be deleted (retention, benchmark cleanup) without losing network history.
CREATE TABLE IF NOT EXISTS network_counters (
    at TIMESTAMPTZ PRIMARY KEY,
    tasks_verified INTEGER NOT NULL DEFAULT 0,
    tasks_failed INTEGER NOT NULL DEFAULT 0,
    tokens_verified BIGINT NOT NULL DEFAULT 0
);

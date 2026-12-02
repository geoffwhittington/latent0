-- Real-time and historical per-model token telemetry (input tokens, output tokens, tokens/s)
-- for the public /stats dashboard. Contains aggregate counts per model only (no user or prompt data).

ALTER TABLE network_counters
    ADD COLUMN IF NOT EXISTS input_tokens BIGINT NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS output_tokens BIGINT NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS decode_wall_ms BIGINT NOT NULL DEFAULT 0;

CREATE TABLE IF NOT EXISTS network_model_counters (
    at TIMESTAMPTZ NOT NULL,
    model TEXT NOT NULL,
    tasks_verified INTEGER NOT NULL DEFAULT 0,
    tasks_failed INTEGER NOT NULL DEFAULT 0,
    input_tokens BIGINT NOT NULL DEFAULT 0,
    output_tokens BIGINT NOT NULL DEFAULT 0,
    decode_wall_ms BIGINT NOT NULL DEFAULT 0,
    PRIMARY KEY (at, model)
);

CREATE INDEX IF NOT EXISTS idx_network_model_counters_model_at
    ON network_model_counters (model, at DESC);

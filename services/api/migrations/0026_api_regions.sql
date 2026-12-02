-- Live API instances and their regions (LATENT0_API_REGION). A hosted task is claimed by the
-- region whose nearest eligible worker is fastest (regions.rs); this table tells an instance
-- which other regions are alive to defer to.
CREATE TABLE IF NOT EXISTS api_instances (
    instance_id TEXT PRIMARY KEY,
    region TEXT NOT NULL,
    last_seen TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS api_instances_last_seen ON api_instances(last_seen);

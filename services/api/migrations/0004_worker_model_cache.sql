CREATE TABLE worker_model_cache (
    worker_id TEXT NOT NULL REFERENCES workers(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    model_digest TEXT NOT NULL,
    piece_start INTEGER NOT NULL,
    piece_end INTEGER NOT NULL,
    shard_digests JSONB NOT NULL,
    fetch_stats JSONB NOT NULL,
    piece_bytes BIGINT NOT NULL,
    ready_s DOUBLE PRECISION NOT NULL,
    loaded_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_task_id UUID NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    PRIMARY KEY (worker_id, model, model_digest, piece_start, piece_end),
    CHECK (piece_start >= 0 AND piece_end > piece_start),
    CHECK (piece_bytes >= 0 AND ready_s >= 0)
);
CREATE INDEX worker_model_cache_affinity_idx
    ON worker_model_cache(model, loaded_at DESC, worker_id);

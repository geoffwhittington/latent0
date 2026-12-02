-- S8 coordinator warmer: pieces pushed to workers ahead of demand (cooldown + warm ranking).
CREATE TABLE IF NOT EXISTS worker_prefetch (
    worker_id TEXT NOT NULL REFERENCES workers(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    piece_start INTEGER NOT NULL,
    piece_end INTEGER NOT NULL,
    at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (worker_id, model, piece_start, piece_end)
);

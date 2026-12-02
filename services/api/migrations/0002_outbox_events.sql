CREATE TABLE outbox_events (
    id BIGSERIAL PRIMARY KEY,
    channel TEXT NOT NULL,
    event JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    delivered_at TIMESTAMPTZ,
    attempts INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX outbox_pending_idx ON outbox_events(id) WHERE delivered_at IS NULL;

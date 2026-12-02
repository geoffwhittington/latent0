-- Credits: pay for private inference with credits bought/granted or earned by verified work.
--
-- * credit_ledger is append-only. A user's balance is SUM(amount).
-- * Inference reserves credits first (a held amount on an inference_sessions row); settlement
--   charges the actual cost (never more than the reservation) and releases the rest.
-- * Workers earn only from a requester's settled charge, split by client-verified replies
--   (Freivalds-checked rounds). Nothing is minted for being online.

-- Scoped tokens: an `api` token may carry scopes {inference, contribute}; legacy kinds keep
-- their meaning (api = inference, contributor = contribute, user = everything).
ALTER TABLE tokens ADD COLUMN IF NOT EXISTS scopes TEXT[] NOT NULL DEFAULT '{}';

CREATE TABLE IF NOT EXISTS credit_ledger (
    id BIGSERIAL PRIMARY KEY,
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    kind TEXT NOT NULL CHECK (kind IN ('grant', 'purchase', 'charge', 'earn', 'fee', 'adjust')),
    amount BIGINT NOT NULL,
    session_id UUID,
    worker_id TEXT,
    note TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS credit_ledger_user_idx ON credit_ledger(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS credit_ledger_session_idx ON credit_ledger(session_id);

-- One client-run private inference session (the client runs on the user's device). The
-- session's worker reservations are task_workers rows of a `client.session` task with the same
-- id, so capacity accounting and lease recovery are shared with cloud tasks.
CREATE TABLE IF NOT EXISTS inference_sessions (
    id UUID PRIMARY KEY,
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    token_id UUID,
    model TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('reserved', 'settled', 'released', 'expired')),
    reserved BIGINT NOT NULL CHECK (reserved >= 0),
    charged BIGINT NOT NULL DEFAULT 0,
    prompt_tokens INT NOT NULL DEFAULT 0,
    completion_tokens INT NOT NULL DEFAULT 0,
    max_tokens INT NOT NULL,
    workers JSONB NOT NULL DEFAULT '[]'::jsonb,
    outcome JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at TIMESTAMPTZ NOT NULL,
    settled_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS inference_sessions_user_idx ON inference_sessions(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS inference_sessions_held_idx ON inference_sessions(user_id) WHERE state = 'reserved';

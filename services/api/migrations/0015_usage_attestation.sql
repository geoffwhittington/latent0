-- Worker-attested usage (review 2026-11-20, finding 1): the client alone must not decide what
-- it pays. Workers report the receipts they signed per verified job; settlement is final only
-- after a short grace period, charging max(client claim, attested floor) capped by the
-- reservation, and paying workers for replies both sides agree on.
CREATE TABLE IF NOT EXISTS worker_job_reports (
    worker_id TEXT NOT NULL REFERENCES workers(id) ON DELETE CASCADE,
    job_id TEXT NOT NULL,
    replies BIGINT NOT NULL CHECK (replies >= 0),
    reported_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (worker_id, job_id)
);
CREATE INDEX IF NOT EXISTS worker_job_reports_job_idx ON worker_job_reports(job_id);

ALTER TABLE inference_sessions DROP CONSTRAINT IF EXISTS inference_sessions_state_check;
ALTER TABLE inference_sessions ADD CONSTRAINT inference_sessions_state_check
    CHECK (state IN ('reserved', 'settling', 'settled', 'released', 'expired'));
ALTER TABLE inference_sessions ADD COLUMN IF NOT EXISTS job_id TEXT;
ALTER TABLE inference_sessions ADD COLUMN IF NOT EXISTS claim JSONB;
ALTER TABLE inference_sessions ADD COLUMN IF NOT EXISTS settle_after TIMESTAMPTZ;
CREATE INDEX IF NOT EXISTS inference_sessions_settling_idx ON inference_sessions(settle_after) WHERE state = 'settling';

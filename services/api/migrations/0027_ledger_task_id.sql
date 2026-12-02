-- Hosted-task settlements carry their own key: `session_id` is reserved for client sessions, so a
-- client-chosen task id can never collide with (and look "already settled" as) a session.
ALTER TABLE credit_ledger ADD COLUMN IF NOT EXISTS task_id UUID;
CREATE INDEX IF NOT EXISTS credit_ledger_task_idx ON credit_ledger(task_id) WHERE task_id IS NOT NULL;

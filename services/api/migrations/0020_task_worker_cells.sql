-- S8 elastic packing: one worker may hold several cells (pieces of ONE party) of a session,
-- one session slot each. A reservation row per cell keeps every capacity query
-- (count(*) of task_workers per worker vs session_slots) correct without change.
ALTER TABLE task_workers ADD COLUMN IF NOT EXISTS cell INTEGER NOT NULL DEFAULT 0;
ALTER TABLE task_workers DROP CONSTRAINT IF EXISTS task_workers_pkey;
ALTER TABLE task_workers ADD CONSTRAINT task_workers_pkey PRIMARY KEY (task_id, worker_id, cell);

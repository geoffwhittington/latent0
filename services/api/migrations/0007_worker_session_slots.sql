-- S2: a worker may serve several independent sessions (jobs) at once. Assignments move from
-- the single workers.active_task_id pointer to task_workers rows; capacity = session_slots.
ALTER TABLE workers ADD COLUMN session_slots INT NOT NULL DEFAULT 1 CHECK (session_slots BETWEEN 1 AND 16);

CREATE TABLE task_workers (
    task_id UUID NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    worker_id TEXT NOT NULL REFERENCES workers(id) ON DELETE CASCADE,
    assigned_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (task_id, worker_id)
);
CREATE INDEX task_workers_worker_idx ON task_workers(worker_id);

INSERT INTO task_workers(task_id, worker_id)
SELECT active_task_id, id FROM workers WHERE active_task_id IS NOT NULL
ON CONFLICT DO NOTHING;

ALTER TABLE tasks ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0;
ALTER TABLE tasks ADD COLUMN lease_until TIMESTAMPTZ;
ALTER TABLE workers ADD COLUMN active_task_id UUID REFERENCES tasks(id) ON DELETE SET NULL;
CREATE INDEX tasks_dispatch_idx ON tasks(status, kind, created_at);

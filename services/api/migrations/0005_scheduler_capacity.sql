CREATE INDEX workers_available_by_user_idx
    ON workers(user_id, last_seen_at, id)
    WHERE active_task_id IS NULL AND state IN ('online', 'available');

CREATE INDEX tasks_cloud_fifo_idx
    ON tasks(created_at, id, user_id)
    WHERE status = 'queued' AND kind = 'chat.completion';

CREATE INDEX tasks_cloud_active_user_idx
    ON tasks(user_id)
    WHERE status = 'processing' AND kind = 'chat.completion';

CREATE INDEX tasks_cloud_queue_user_idx
    ON tasks(user_id, created_at)
    WHERE status = 'queued' AND kind = 'chat.completion';

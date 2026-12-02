ALTER TABLE worker_model_cache
    ALTER COLUMN last_task_id DROP NOT NULL;

ALTER TABLE worker_model_cache
    DROP CONSTRAINT worker_model_cache_last_task_id_fkey;

ALTER TABLE worker_model_cache
    ADD CONSTRAINT worker_model_cache_last_task_id_fkey
    FOREIGN KEY (last_task_id) REFERENCES tasks(id) ON DELETE SET NULL;

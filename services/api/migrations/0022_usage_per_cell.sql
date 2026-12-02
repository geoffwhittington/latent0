-- S8 review (H2): a worker holding several cells (pieces) of a job attests each cell; settlement
-- sums them. Before, one row per (worker, job) kept only the largest cell's count.
ALTER TABLE worker_job_reports ADD COLUMN IF NOT EXISTS part TEXT NOT NULL DEFAULT '';
ALTER TABLE worker_job_reports DROP CONSTRAINT IF EXISTS worker_job_reports_pkey;
ALTER TABLE worker_job_reports ADD CONSTRAINT worker_job_reports_pkey PRIMARY KEY (worker_id, job_id, part);

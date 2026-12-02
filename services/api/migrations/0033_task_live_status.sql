-- Persist real prompt execution status phases and timeline on tasks so both
-- SSE streams and GET /v1/tasks/:id report truthful live status (no client-side fakes).
ALTER TABLE tasks
  ADD COLUMN IF NOT EXISTS status_phase TEXT NOT NULL DEFAULT 'queued',
  ADD COLUMN IF NOT EXISTS status_detail TEXT NOT NULL DEFAULT '',
  ADD COLUMN IF NOT EXISTS status_updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  ADD COLUMN IF NOT EXISTS status_history JSONB NOT NULL DEFAULT '[]'::jsonb;

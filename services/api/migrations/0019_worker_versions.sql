-- Worker versions (see services/api/src/versions.rs): the release and wire protocol a worker
-- advertises. Workers the version policy refuses get state 'outdated' and are never scheduled.
ALTER TABLE workers ADD COLUMN IF NOT EXISTS version TEXT NOT NULL DEFAULT '';
ALTER TABLE workers ADD COLUMN IF NOT EXISTS protocol TEXT NOT NULL DEFAULT '';

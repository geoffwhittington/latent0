-- Device login hardening (independent review 2026-11-21): the approving user sees where a
-- request came from before approving; failed approvals are counted in Redis (atomically, per
-- user and per IP, including in-flight attempts) instead of this table.
ALTER TABLE device_logins ADD COLUMN IF NOT EXISTS requester_ip TEXT NOT NULL DEFAULT '';
DROP TABLE IF EXISTS device_approval_failures;

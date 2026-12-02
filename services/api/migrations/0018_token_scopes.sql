-- Token permissions: a token carries any combination of the scopes account, inference and
-- contribute. New scoped tokens use kind 'scoped' (permissions from scopes only); login tokens
-- (kind 'user') have all three; legacy 'api'/'contributor' tokens keep their implied scope.
ALTER TABLE tokens DROP CONSTRAINT IF EXISTS tokens_kind_check;
ALTER TABLE tokens ADD CONSTRAINT tokens_kind_check CHECK (kind IN ('user', 'contributor', 'api', 'scoped'));

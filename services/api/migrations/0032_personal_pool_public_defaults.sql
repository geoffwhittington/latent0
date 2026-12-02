-- Enable public serving and outbound public overflow by default on personal pools
-- that still carry the unconfigured empty JSON defaults (never overriding pools
-- where a user explicitly saved custom contribution_policy or routing_policy).

UPDATE pools
SET contribution_policy = jsonb_set(
        COALESCE(contribution_policy, '{}'::jsonb),
        '{allow_public_serving}',
        'true'::jsonb,
        true
    ),
    updated_at = now()
WHERE kind = 'personal'
  AND NOT (COALESCE(contribution_policy, '{}'::jsonb) ? 'allow_public_serving');

UPDATE pools
SET routing_policy = COALESCE(routing_policy, '{}'::jsonb) || jsonb_build_object(
        'mode', 'own_then_public',
        'public_network_enabled', true,
        'allow_hybrid', true
    ),
    updated_at = now()
WHERE kind = 'personal'
  AND (
      routing_policy IS NULL
      OR routing_policy = '{}'::jsonb
      OR NOT (routing_policy ? 'mode')
  );

# Worker versions

Every contributor build (`latent0 contribute`, `latent0 worker run`, the SDK `Contributor`)
advertises two capabilities when it registers:

- `version:<semver>`: the `latent0` release (`latent0_sdk::VERSION`; `apps/cli` and
  `crates/latent0-sdk` carry the same version, which a unit test checks).
- `protocol:<name>`: the secret-sharing wire protocol (`latent0_registry::PROTOCOL`, now `latent0-ss/3`).

The account API stores both on the worker (`workers.version`, `workers.protocol`) and applies a policy
(`services/api/src/versions.rs`):

| Setting | Default | Effect |
|---|---|---|
| `LATENT0_MIN_WORKER_VERSION` | `0.0.0` | Older workers are refused at registration (HTTP 426) and marked `outdated` |
| `LATENT0_WORKER_PROTOCOLS` | `latent0-ss/3` | Workers speaking another protocol are refused the same way |
| `LATENT0_LATEST_WORKER_VERSION` | the API's version | Returned by heartbeats; contributors print "latent0 X is available" once per run |

A build that reports no protocol (from before versioning) is accepted only while the minimum is `0.0.0`.

`outdated` workers are never scheduled, because every scheduler query only selects `online`/`available`
workers. The policy is re-applied to all known workers when the API starts, so raising the minimum
takes effect immediately. An outdated worker's heartbeats get 426 and keep it `outdated`, and the
contributor tells its user to upgrade. Once the policy accepts it again (after an upgrade or a
lowered minimum), its next heartbeat or registration makes it available.

Rolling out a protocol change:
1. Release a build that speaks the new protocol.
2. Set `LATENT0_WORKER_PROTOCOLS=old,new` while clients migrate.
3. Drop the old protocol and raise the minimum version.

Evidence: `scripts/e2e-worker-versions.sh` (`results/e2e_2026-11-21/worker-versions.json`).

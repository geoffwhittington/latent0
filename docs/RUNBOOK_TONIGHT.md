# Tonight's end-to-end run (private network inference)

Date: 2026-11-25. What changed since the last run, how to deploy it, what to run, what to send back.

## What is new (all on `main`)
- `latent0 run` / `chat` run the **private client on your machine** by default (the API only schedules, settles
  and relays; it never sees the prompt). `--hosted` uses the API's client as before (for comparison).
- Scheduler: the critical-path ("anchor") worker is the one with the lowest latency **to you** (your own measured
  RTTs are remembered per user after the first session; before that, relay RTT measured by the coordinator).
  Seed workers only need throughput (precompute hides their latency).
- Precompute recovers after a worker failure (it used to stay off for the rest of the session).
- Wider speculative passes for high-acceptance drafts (self-draft up to k = 48 on slow links, chosen by the cost
  model from measured costs).
- Direct links: a worker with a reachable address can serve clients without the relay detour; clients
  present their session ticket, confirmed by the coordinator (deploy the new coordinator too).
- Tree speculation is available but opt-in (`LATENT0_TREE_SPEC=1`, not in the ad7e927 bundle).
- Hosted requests now charge/pay credits (users with a balance are charged for hosted runs, capped by
  their balance; zero-balance users stay free); a newcomer worker gets explored into seed slots.
- Repeat `latent0 run` reuses a per-user background client (no client preparation per run; prefix
  KV reuse): locally 10.9 s → 4.3 s for a 32-token run. `LATENT0_CLIENT_DAEMON=0` disables.

## Deploy (API host)
GitHub Actions is blocked by billing, so use the locally built Ubuntu 24.04 bundle:
```bash
/tmp/l0-release/latent0-ad7e9279ca91.tar.gz           # built from main @ ad7e927 (all suites green on that tree)
# copy it to the API host and run deploy/deploy-on-vm.sh as for previous releases
# (backs up the DB, applies migrations 0026-0028 on API start, restarts coordinator + API, checks health)
```
Workers do not need an update to work; update them to get direct links (`--direct-listen`).

## Workers
```bash
latent0 contribute --public                         # as before
# optional, only if the machine is reachable from the internet (cloud VM / port forward):
latent0 contribute --public --direct-listen 0.0.0.0:7443 --direct-url ws://<public-ip>:7443
```
For the best speed, put **one worker close to the machine you run the client on** (same city / same cloud
region). With precompute, that one worker sets the round time; the others can be anywhere.

**Same LAN as the client?** Then give that worker a direct link on its LAN address; your client reaches it in
~1 ms instead of going through the relay in europe-west1 and back:
```bash
latent0 contribute --public --direct-listen 0.0.0.0:7443 --direct-url ws://<worker-LAN-IP>:7443
```
Clients that cannot reach that address fall back to the relay (at most 1.5 s extra at session start).
The link is encrypted end to end with the worker's pinned Noise key either way.
Known gap: a direct listener accepts sessions from anyone who can reach the port (the relay path is gated by
API-minted tickets). That is a compute-abuse risk, not a privacy one (every reply is still verified, a stranger
only ever sees their own data). Fine on a LAN; before advertising public direct addresses widely, the API should
sign tickets with a key workers can verify (planned).

## Run
```bash
latent0 run "Explain in three sentences why the sky is blue." --model <id> --max-tokens 64 --stats --report run-1.json
latent0 run "Explain in three sentences why the sky is blue." --model <id> --max-tokens 64 --stats --report run-2.json   # warm repeat
latent0 run "..." --model <id> --hosted --stats --report run-hosted.json                                               # comparison
```

## What to send back
The `--report` JSON files. Fields that matter:
- `report.stats.per_generated_token_wall_s`, `prefill_wall_s`, `session_setup_s`
- `report.stats.secret_sharing.precomputed_rounds` / `rounds`, `precompute_pauses`, `precompute_mispredicts`
- `report.stats.secret_sharing.verified.receipts_rejected` (should be 0)
- `report.decode`: passes, accepted, width (speculation)

## Expected (estimates, `docs/LATENCY_FLOOR.md`)
Private speed ≈ accepted tokens per pass / (rounds per pass × RTT to the nearest worker). SmolLM2 (61 rounds):
~1.5 tok/s with every worker 30 ms away, ~5–6 tok/s at 5 ms, ~8 tok/s at ~0 ms (local simulation,
`results/latency_runs/`). Larger models scale with their round count (7B ≈ 56–114 rounds).

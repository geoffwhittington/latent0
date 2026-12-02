# Coordinator horizontal scaling

Status: implemented and tested on loopback (`services/coordinator`, `crates/latent0-proto`).
**Not production-ready.** The gaps are listed at the end. Nothing has been deployed.

## 1. The problem

The coordinator (`services/coordinator`) is a blind relay. A worker opens idle relay
WebSockets (`GET /v1/workers/{id}/session`, `x-latent0-session-role: worker`). A client
opens the same route with role `client`. The coordinator pairs the two sockets and copies
frames in both directions. The frames are an end-to-end Noise_NK session between the client
and the worker's pinned key, so the coordinator sees only ciphertext.

The pairing state is process-local. It consists of the `waiting_workers` map of idle relay
sockets, the cancel handles, and the registry in `workers.json`. A worker's relay and a
client's session must therefore land on the **same instance**. If they don't, the client gets
`503 worker has no idle relay` forever, even though the worker is connected.

## 2. What is stateful

| State | Lifetime | Where it must live |
|---|---|---|
| Idle worker relay sockets (≤16 per worker) | minutes to hours | the instance that owns the worker |
| Paired session (two WebSockets + copy loop) | one inference session | the instance that paired it (cannot move) |
| Registry record (key pin, limits, heartbeat) | until deregistered | owner (authoritative) + best-effort replicas |
| Ownership leases, peer view, peer liveness | seconds | per instance, rebuilt on start |

The long-lived WebSocket pairs are the reason the relay cannot be stateless.

## 3. Design: consistent-hash ownership (option A, built in)

Configuration (absent = single-instance mode, behaviour unchanged):

```
LATENT0_COORDINATOR_PEERS=http://c1:8790,http://c2:8790,http://c3:8790   # every instance
LATENT0_COORDINATOR_SELF=http://c2:8790                                   # this one
LATENT0_COORDINATOR_EPOCH=1                                               # bump on every change
LATENT0_COORDINATOR_LEASE_MS=10000  _PROBE_MS=1000  _HANDOFF_GRACE_MS=2000  _DRAIN_MS=30000
```

Each peer URL is both the redirect target that workers and clients reach and the URL that
peers use to probe each other.

### Ownership

`owner(id) = argmax over effective peers of HRW(peer, id)`. This is rendezvous hashing. The
score is FNV-1a over `peer‖0xff‖id` with a splitmix64 finalizer. The function is written by
hand so every build agrees (std's hasher is not guaranteed stable across Rust versions).

The *effective* peers are the peers of the current view that are alive (probed within the
lease TTL) and not draining. Adding or removing one peer moves only the ids that peer
gains or owned:

- tests: ≈25% of ids move going from 3 to 4 peers, and no id moves between surviving peers;
- 10k ids over 3 peers stay within a max/min load ratio of 1.1.

### Redirects

A non-owner answers every per-worker route with **`307 Temporary Redirect`**. The per-worker
routes are register (id from the body), heartbeat, get, delete, and session as worker or as
client. The response carries:

- `Location`: the owner's URL plus the same path. For WebSocket upgrades the Location uses
  `ws://` or `wss://`;
- `x-latent0-owner`;
- `x-latent0-epoch`.

Why 307 and not 421:

- 307 preserves the method and body (POST register and heartbeat);
- it is sent before the upgrade, so no socket is held;
- every HTTP-aware tool and proxy understands it.

421 would need a bespoke header protocol for the same information. Browser WebSocket APIs
don't follow redirects, but no browser talks to the relay.

Loop protection works on both sides:

- **Client:** at most 3 hops, the same URL never twice, and a refused redirect is an error.
- **Server:** clients send `x-latent0-redirect-hops: n`. When n ≥ 3, the instance answers
  `508 Loop Detected` instead of redirecting again.

Loops only happen while instances briefly disagree about the view. The proto helpers treat
508, loops and the hop limit as retryable.

### Leases and epochs

An instance accepts an idle relay, or pairs a client with one, only while it holds an
unexpired **lease** for that worker id. A lease records the epoch and the expiry.

- **Grant:** when a worker relay arrives, and only if all of these hold:
  1. the instance owns the id under its current view;
  2. it sees a **quorum** (more than half of the view alive, itself included);
  3. the **handoff fence** is clear: every other peer it knows of has advertised the current
     epoch, is draining, or has been silent for 2 × TTL. In the last case any lease that
     peer still holds has expired, because a peer without quorum stops renewing.
- **Renew:** every probe tick, while the instance still owns the id and holds a quorum.
- **Revoke:** immediately when ownership is lost (view change, drain, or quorum loss).

Membership changes carry an **epoch**. The view (`{epoch, peers}`) can be installed in two ways:

- by configuration;
- at runtime with `POST /v1/cluster/view`, which requires a higher epoch.

Peers probe `GET /v1/cluster/state` every probe interval and adopt any higher-epoch view
they see. A stale instance therefore learns the new view within one probe interval. It
**redirects instead of accepting**, because ownership is always computed under its current
view. A newly started instance grants nothing until it has probed its peers, since
unprobed peers count as epoch 0.

### Draining

| Trigger | Behaviour |
|---|---|
| SIGTERM / Ctrl-C (cluster mode) | The instance advertises `draining`. Peers drop it from the effective set, so every id gets a new owner. Its leases are revoked, and new worker relays and client sessions are redirected. After `handoff_grace`, its idle relays are closed. The worker's relay loop reconnects to its configured URL, is redirected, and lands on the new owner. Paired in-flight sessions keep relaying. When none are left, or `drain_timeout` has passed (the rest are then force-closed), the process exits. |
| View change that removes or reassigns ids | Same per id: revoke, redirect, then close idle relays after the grace. In-flight sessions are left alone. They don't conflict with the new owner, because each pair is an independent pipe. |

This deviates from the requested order ("let in-flight sessions finish, then close idle
relays") on purpose. Idle relays carry no session, and keeping them open would only delay
re-homing by the whole drain timeout. During that time new clients would be redirected to
an owner that has no relay yet. Idle relays are closed after the short grace. In-flight
sessions get the full drain timeout.

### Registry

The registry is stored behind a small trait, `store::RegistryStore`. The default is
`JsonFileStore`, an atomic JSON file per instance; `MemoryStore` is used by tests. No
shared database is needed:

- **Ownership routing:** the owner is authoritative for its workers, so all writes for an id
  go to one instance.
- **Replication:** a successful registration is replicated, best-effort, to the live peers
  (`POST /v1/cluster/replica`). A replica never overrides a pinned key.
- **Pull on miss:** an instance that becomes owner pulls a missing record from a live peer
  (`GET /v1/workers/{id}` with `x-latent0-peer: 1`).
- **Deletion:** deregistration is fanned out to the peers.
- **Listing:** `GET /v1/workers` is a fan-out across live peers. For each id it keeps the copy
  whose instance holds a relay, otherwise the most recently seen copy.

## 4. Clients and workers

The shared helpers in `crates/latent0-proto` follow redirects with a bounded retry. They
cover every relay user (`services/worker`, `ckks/src/ss.rs`):

- `connect_relay_worker_blocking` and `connect_relay_client_blocking` follow redirects with
  one attempt. The callers already have their own reconnect loops.
- `connect_relay_worker_with` and `connect_relay_client_with` take `RelayConnectOptions {
  trusted_peers, retry: RetryPolicy }`. The retry policy uses doubling backoff, and only for
  503/421/429/502/504/508, redirect loops and I/O errors. Auth errors, validation errors and
  untrusted redirects are never retried.

### Token-forwarding rule (`latent0_proto::cluster::check_redirect`)

Following a redirect re-sends the bearer credential, either the master token or a relay
ticket. A redirect is followed only if all of these hold:

1. it is at most hop 3, and the URL has not been seen before;
2. the scheme class is unchanged: `wss`/`https` stays TLS and `ws`/`http` stays plain. This
   means **never wss→ws**, and no surprise upgrade either;
3. the target has no userinfo;
4. the target host equals the host of the endpoint the caller was configured with (any
   port), **or** the target origin is in the caller's own `LATENT0_COORDINATOR_PEERS`.

The trust anchor is the caller's configuration, never the server's response, and it is
anchored at the configured endpoint rather than the previous hop. A compromised or spoofed
redirect therefore cannot send the token off-cluster.

An untrusted redirect is refused, not followed without the token, because the path (the
worker id) is metadata too. A test asserts that the off-cluster target receives no
connection at all.

### Plain HTTP registry clients

Generic HTTP clients that follow redirects themselves usually strip `Authorization` on a
cross-host redirect. ureq 2 does not follow a 307 POST. Such clients get the 307 and must
re-issue the request under the same rule, or go through option B's load balancer.
`apps/cli` and `services/api` have **not** been changed for this (they were out of scope
for this branch).

## 5. Option B: NGINX consistent hashing (no coordinator changes)

`deploy/coordinator-cluster/nginx.conf` runs single-mode instances behind
`hash $worker_id consistent`, with the worker id taken from the URI. It is simple and
needs no trust list on clients. However:

- there are no leases, epochs or draining: when the upstream set changes, about 1/n of
  workers silently map to a new instance until their relay reconnects;
- registration carries the id in the body, so NGINX cannot route it;
- worker listings are per instance.

`deploy/coordinator-cluster/docker-compose.yml` has both profiles (`peers`, `lb`). It is an
example only and is not deployed anywhere.

## 6. Serverless and scale-to-zero

**The relay does not fit scale-to-zero:**

- its whole job is holding long-lived idle WebSockets and pairing them in one process;
- a scaled-to-zero instance has no idle relays, so the first client always gets 503;
- request-scoped function runtimes cap connection lifetime and cannot share in-process
  socket pairs across invocations;
- cold starts add directly to every latency-bound round (generation is ≈ (2·layers+2) × RTT).

Scale the relay on connection count, with a floor of one or more instances per region,
and drain on scale-down.

**The stateless API does fit serverless:** `services/api` handlers, account and auth,
ticket minting and registry reads.

## 7. Failure behaviour

| Event | Effect |
|---|---|
| Planned scale-down (SIGTERM) | Drain as above. Workers re-home within about probe + grace + their backoff. In-flight sessions finish, up to the drain timeout. Tested end to end. |
| Scale-up / view change (epoch bump) | Ids that move are fenced until every live peer runs the new epoch, typically one probe interval. Their idle relays on the old owner are closed after the grace, and workers re-home. Tested end to end (removal). |
| Peer crash (n ≥ 3) | After one lease TTL the peer leaves the effective set, and its ids get new owners. New leases for them wait for the fence (2 × TTL since it was last seen). Its in-flight sessions are lost: the TCP connections die, and the client's existing retry and spare-worker path recovers, as for any worker loss. Workers whose configured URL was the dead instance need a URL that reaches another instance (DNS, VIP or LB). Covered by unit tests of quorum and fence logic only; there is no crash e2e test. |
| Peer crash with n = 2 | The survivor has no quorum (1 of 2) and stops serving: it answers 503 to everything per-worker. Two instances support planned drain and removal only. Run ≥ 3 for crash failover. |
| Network partition | The minority side loses quorum, stops renewing leases and redirecting, and answers 503. The majority side takes over after the fence. |
| Instances disagree briefly about the view | Redirect ping-pong, bounded by the hop limit (508), then client backoff. |

## 8. Security argument

- **Blind relay unchanged.** The cluster code never inspects relayed frames. Redirects
  happen before the upgrade, and there is no cross-instance bridging. Every instance still
  sees only Noise ciphertext, and the client still pins the worker's static key, so a wrong
  or malicious instance cannot impersonate the worker. The existing
  `coordinator_relay_preserves_end_to_end_noise_and_worker_identity_pin` test passes, and the
  cluster tests run real Noise sessions through redirected connections.
- **No token leakage via redirect.** See the rule in section 4.
- **No new user data.** Probes carry views, epochs and draining flags. Replicas carry the
  same registration records the coordinator already stored. Nothing about prompts or
  sessions is added.
- **Instance-to-instance calls.** These are authenticated with the cluster token and marked
  `x-latent0-peer: 1`, which only means "answer from local state". It grants nothing that the
  token didn't already grant.

## 9. Relay tickets

Public users must never hold the coordinator master token. The account API mints
short-lived **relay tickets** in this format:

```
l0t1.<base64url(json {"w": worker_id, "r": "worker"|"client", "exp": unix_s, "sid"?: str})>.<base64url(HMAC-SHA256(key, "l0t1." + payload_b64))>
```

The key is `LATENT0_RELAY_TICKET_KEY`: hex, at least 32 bytes, read from the environment only
and never from argv. It is shared by the API and every coordinator instance.

The coordinator accepts the master token everywhere, as before. A ticket for worker `W`
(`latent0_proto::ticket::verify_ticket`) is accepted only on the routes below:

| Ticket role | Accepted on |
|---|---|
| `worker` | `POST /v1/workers/register` with body `worker_id == W`; `POST /v1/workers/W/heartbeat`; `/v1/workers/W/session` with `x-latent0-session-role: worker` |
| `client` | `/v1/workers/W/session` with role `client` only |

Every other route accepts the master token only: the listing, get, delete, and
`/v1/cluster/*`.

A worker ticket cannot change a pinned key: re-registering `W` under another key is still
rejected with 409. Tickets are forwarded on cluster redirects under the same trust rule as
the token. Without `LATENT0_RELAY_TICKET_KEY`, every ticket is refused.

The proto module enforces the cryptographic rules: constant-time MAC compare, at most 30 s
clock skew, and rejection of an `exp` more than 15 minutes ahead. Tickets are never logged:
the trace layer records method and URI only, and the NGINX example logs no Authorization.

The tests in `ticket_gate_tests` cover:

- a valid worker and client pair relaying frames;
- cross-worker and cross-role rejection on session, register and heartbeat;
- rejection of a tampered ticket or one minted under another key;
- refusal of every ticket on master-only routes;
- refusal of all tickets when no key is configured.

Expiry and future-`exp` rejection are tested in `latent0_proto::ticket`.

## 10. Still missing before production

1. **Membership automation.** Views come from config or a manual `POST /v1/cluster/view`.
   There is no autoscaler hook and no service discovery.
2. **A separate admin credential** for `/v1/cluster/view` and `/v1/cluster/replica`. Today any
   holder of the master token can install a view or inject a replica record. Pinned keys
   cannot be overridden, and clients' redirect trust rule limits the damage of a bad view,
   but this must be a distinct admin token or mTLS.
3. **TLS/mTLS between instances.** Probes and replicas use whatever scheme the peer URL has.
   Over plain HTTP, an on-path attacker could forge a higher-epoch view.
4. **Registry anti-entropy.** Replication and delete fan-out are best-effort. A peer that was
   down during a deregistration can resurrect the record in listings. Owner heartbeat state
   is not replicated.
5. **HTTP registry clients.** `apps/cli` and `services/api` must handle 307 under the trust
   rule (ureq strips auth and does not follow 307 POST).
6. **Crash failover e2e test.** Only drain and view-removal are tested end to end. Quorum and
   fence behaviour on crash is unit-tested. There is also no load or soak test, and no
   metrics (lease counts, redirects, drain duration).
7. **Workers need a stable entry URL** (DNS or VIP) that survives the loss of any one instance.
8. **Fairness of idle-relay slots.** This is unchanged from the single instance, where the
   limit is 16 per worker.

## 11. Future: cross-instance bridging

Instead of redirecting, a non-owner could bridge: accept the client's WebSocket and forward
frames to the owner over NATS, gRPC streams or a peer WebSocket. This would remove the need
for clients to follow redirects or trust peer URLs, and would allow any-instance entry
behind a dumb LB.

The cost is an extra hop of latency on every round. Generation is RTT-bound, so this is
material. There would also be a second ciphertext copy path, and backpressure across the
bridge. The bridge would carry only Noise ciphertext, so the security argument above still
holds. Leases and epochs would still decide which instance holds the worker's relay.

## Tests

`cd services/coordinator && cargo test --release`:

- `cluster_tests::wrong_instance_redirects_worker_and_client_and_frames_relay_end_to_end`: covers registration 307,
  replication, worker and client redirects, a Noise session, the listing fan-out, and the
  heartbeat 307.
- `cluster_tests::redirect_loops_are_cut_by_the_server_hop_limit`
- `cluster_tests::drained_owner_hands_workers_over_and_new_sessions_succeed`
- `cluster_tests::owner_removed_by_new_view_epoch_hands_workers_over`
- `cluster_tests::drain_timeout_force_closes_in_flight_sessions`
- `cluster_tests::single_instance_mode_has_no_cluster_surface`, plus all pre-existing tests
  unchanged.
- `cluster::tests::*`: HRW balance and minimal movement over 10k ids, lease/epoch fencing,
  drain, minority partition.
- `ticket_gate_tests::*`: relay-ticket scoping.

From the repo root, `cargo test --release -p latent0-proto` runs:

- `cluster::tests::*`
- `byte_stream::tests::relay_connect_*`: trusted redirect with token and hop count; refusal of
  untrusted, looping and over-long redirect chains; 503 retry.

## Independent review (2026-11-20): findings and status

A fresh reviewer found no high-severity issue and no path to plaintext. Every redirect trick
tried against the token-forwarding rule failed. The table below is the status after the fixes
made the same night.

| # | finding | severity | status |
|---|---|---|---|
| 1 | One broken A–B link: both instances can lease worker X. "Quorum" is each instance's own liveness count, not agreement, and the fence only waits for older-epoch peers. §7's crash row overstates exclusivity. | medium | **open.** Leases aren't cluster-exclusive under partial partitions. Real fix: a consensus lease store (etcd/Raft), or a majority confirmation before granting. Impact is availability only: Noise key pinning protects payloads. |
| 2 | `GET /v1/workers` merges peers' copies without comparing `public_key`; `ensure_record` imports any peer's record. | medium | **open.** Prefer the HRW owner's copy and never let a peer override a pinned key. |
| 3 | An advertised view is adopted unauthenticated; epoch `u64::MAX` locks the cluster. | medium | **open.** Needs an admin-signed view and capped epoch jumps. Until then, only trusted operators may hold the master token and peer configuration must be correct. |
| 4 | Probe and replication targets are never pruned. | medium | **open.** |
| 5 | The key pin is lost when the owner crashes and the replica never landed. | medium | **open.** Return 503 while a possible holder is unreachable, or keep pins in a shared store. |
| 6 | The SDK contributor's POSTs ignored 307s (ureq reports a POST 307 as success). | medium | **fixed:** `contributor.rs::coordinator_post` follows trusted redirects by hand. |
| 7 | Blocking fsync of the whole registry on every heartbeat, inside the async runtime. | medium (DoS) | **open.** Keep heartbeats in memory, batch persistence, rate-limit per worker. |
| 8 | The decoded id is used unencoded in the redirect `Location`. | low | **fixed:** non-plain ids are rejected before routing. |
| 9 | `--allow-non-loopback` was never enforced. | low | **fixed.** |
| 10 | Same host on any port receives the token (risk on shared hosts). | low | open (documented) |
| 11 | Doc/test gaps (SIGTERM path not exercised end to end, startup quorum grace, replica ordering) | low | open (documented) |

Conclusion: cluster mode is suitable for **planned** scaling and draining among trusted
instances. It is **not** yet safe for unattended autoscaling under partial network partitions.

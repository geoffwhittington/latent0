# Wire protocol flow and per-round costs (hosted secret-sharing tier)

Review of commit 75e9180 (2026-11-25). Status of each item is tracked at the end (Status).

Scope: read-only review at commit 75e9180. Data: `results/speed_ceiling_runs/lan-off.json` (width 1, 3904 rounds,
64 tokens) and `lan-auto.json` (self-draft, 1098 rounds, ~3.6 tok/pass). Hosted: API `serve-client` -> coordinator
relay -> 3 `latent0 contribute` workers on one box, Shamir t=2/n=3, Freivalds + receipts, fused (2L+1 = 61
rounds/token: qkv(L0) + 30x round_a + 29x round_b + down(L29); LM head local).
Labels: **[code]** = verified by reading the code; **[data]** = derived from the JSON; **[guess]** = estimate.

## 1. One decode pass (fused, verified, compact replies)

```mermaid
sequenceDiagram
    autonumber
    participant C as Client (API serve-client, ss.rs SsBackend)
    participant WT as per-party writer/reader threads + tokio(2 thr)
    participant R as Coordinator relay (WS, per-pair select loop)
    participant P1 as Worker slot 1 (seed)
    participant P2 as Worker slot 2 (seed)
    participant P3 as Worker slot 3 (full share)
    Note over C,P3: Per request, before the pass (all serial, per party, in parallel across parties):<br/>TCP+TLS+WS upgrade (ticket checked once, main.rs:907) -> worker Control::Hello -> Noise NK (1 RTT, channel.rs:116)<br/>-> HELLO_CMD challenge (1 RTT, ss.rs:3027) -> JOB + 118 KB signed manifest -> READY (1 RTT)
    loop 61 rounds per token (2L+1), strictly serial: round r+1 input depends on round r output
        C->>C: encode f64->fixed point, act scales, round_bits k (Cauchy-Schwarz, ss.rs:5913)<br/>Shamir t=2/n=3: 2 ChaCha seeds + 1 full share (field lib.rs:257)
        C->>C: per party: blake3(input section) for receipt binding (ss.rs:6595), attempt id + 16 B nonce (ss.rs:6633)
        C->>WT: mpsc send (seed parties first, ss.rs:6512) -> Noise encrypt (1 msg per flush, channel.rs SecureWriter)
        WT->>R: WS binary frame (client-role masked), TCP_NODELAY
        R->>P1: re-framed WS msg: hdr 16 B [layer,op,n,nvec] | 0x01 seed32 len4 | mode 0x01 lambda8 k1 c1 | ext 0x01 attempt8 nonce16  (~87 B)
        R->>P2: same (~87 B)
        R->>P3: hdr 16 | 0x02 len4 + 61-bit packed share (cols*61/8) | mode 11 | ext 25  (4.6-16.3 KB)
        par worker side, each party (serial inside a party)
            P1->>P1: Noise decrypt, streaming blake3 of input, expand_seed (ss.rs:1576)<br/>W*share exact limb kernel (ss.rs:1671) ~0.9 ms<br/>compact-encode lambda*y (k+c bits), blake3(out), receipt JSON + Ed25519 sign (ss.rs:1835-1856)
        and
            P2->>P2: same
        and
            P3->>P3: same (input-dependent share)
        end
        P1-->>R: [tag1|len4] secs8 nout4 | 0x03 len4 k c packed(k+c)*rows | rl4 receipt(~0.9 KB JSON) | tail 72 B
        P2-->>R: same
        P3-->>R: same
        R-->>WT: forwarded per message (no inspection)
        WT->>WT: reader thread: decrypt, parse_compute_owned, verify_receipt (JSON parse + canonical re-encode + Ed25519) BEFORE hand-off (ss.rs:3065-3101)
        WT->>C: mpsc Frame
        Note over C: waits for ALL 3 (need = t+1 = 3 = n, ss.rs:6225). Hedge: after first reply,<br/>deadline max(4x first, 250 ms) (ss.rs:6861); on expiry -> FETCH escalation to all parties (+1 RTT, ss.rs:6971)<br/>but still needs all 3.
        C->>C: compact decode sum lambda_i*y_i, Freivalds r^T y == v^T x (ss.rs:6955)<br/>checkpoint JSON -> async HMAC-chain thread (ss.rs:7390, no fsync per round)<br/>decode to f64, client nonlinear (attention / SiLU / RMSNorm)
    end
    Note over C: local LM head, sample / accept drafts
```

Serial hops per round: client -> relay -> worker -> relay -> client (2 WS hops each way); 3 parties in parallel;
the round ends at the slowest party. No per-round acks, ticket checks, flushes-to-disk or handshakes [code]:
ticket only at upgrade (`services/coordinator/src/main.rs:907`), relay loop forwards messages blindly
(`main.rs:1114-1143`), ledger is a BufWriter on a background thread, flushed only at end of pass / fail
(`crates/latent0-verify/src/lib.rs:644-743`). TCP_NODELAY is set on every hop [code]: coordinator listener
`main.rs:200-202`, client WS `crates/latent0-proto/src/lib.rs:189` and `byte_stream.rs:453`
(`connect_async_with_config(.., true)`), accept paths `byte_stream.rs:735,764`. Noise writes one AEAD message
per flush (`crates/latent0-engine/src/channel.rs` SecureWriter::flush), so a request or reply is one
Noise record + one WS frame (<= 65519 B plaintext per record).

## 2. Bytes and CPU per round

### Bytes per round, decode width 1 (lan-off) [data, reconciled exactly with code]

Request size = 16 hdr + full share (5 + ceil(61*cols/8)) + 2 x 37 B seeds + 3 x (11 mode + 25 ext) = measured
value to the byte. Reply per party = 5 frame + 8 secs + 4 nout + 7 compact hdr + rows*(k+c)/8 + 4 + receipt +
72 tail; mean k+c = 41.4 bits (`compact_bits_sum/compact_rounds`), c = 4 (`compact_high_bits(3)`,
`crates/latent0-field/src/lib.rs:808`); the residual is about 0.9-1.0 KB of receipt per reply.

| Round (count/token) | in cols / out rows | Up to seed P1, P2 | Up to full P3 | Up total | Down per party | Down total | receipt+tail share of down |
|---|---|---|---|---|---|---|---|
| qkv (1) | 576 / 960 | 87 B each | 4.45 KB | 4,627 B | ~6.1 KB | 18,310 B | ~17% |
| round_a (30) | 1152 / 3648 | 87 B each | 8.85 KB | 9,019 B | ~19.9 KB | 59,709 B | ~5% |
| round_b (29) | 2112 / 1536 | 87 B each | 16.17 KB | 16,339 B | ~9.0 KB | 26,962 B | ~11% |
| down (1) | 1536 / 576 | 87 B each | 11.77 KB | 11,947 B | ~4.1 KB | 12,317 B | ~24% |
| per token | | ~5.3 KB | ~765 KB | ~0.77 MB | ~0.87 MB | ~2.6 MB | ~7% (~180 KB) |

Below the app layer, add per message: 4 B Noise length + 16 B tag per 65519 B, WS header 2-14 B + 4 B mask on
client-role frames (both API and worker are WS clients of the relay), TLS record overhead on `wss://`.
Width ~4 (lan-auto) scales linearly: round_a 33.9 KB up / 220 KB down (~73 KB per party), round_b 62 KB up /
94 KB down. Down traffic is 3.4x up; up is ~all one 61-bit share to one party.

### CPU per round (lan-off, totals / 3904) [data] and where it is spent [code]

| Item | ms/round | On critical path? | Where |
|---|---|---|---|
| Round wall | 1.625 | | `ss.rs:6085` `apply_split_once_ex` |
| Worker compute (slowest / fastest) | 0.981 / 0.823 | yes (slowest) | `ss.rs:1671` -> limb kernel |
| Straggler sync (last - first reply) | 0.148 | yes | n=3=t+1, all needed |
| Network + 2 relay hops each way (loopback) | 0.220 | yes | writer thr -> tokio -> WS -> relay -> WS -> worker, and back |
| Client receipt verify (max over parties) | 0.073 | yes (reader thread, before hand-off) | `ss.rs:3068-3093`, `verify/lib.rs:343` |
| Worker receipt build + sign (max) | 0.057 | yes (before send) | `ss.rs:1835-1856`, `verify/lib.rs:319` |
| Client fixed-point encode/decode | 0.045 | yes | `ss.rs:6181-6203`, `7259-7361` |
| Client Shamir sharing (ChaCha) | 0.029 | yes | `ss.rs:6326`, `field/lib.rs:257` |
| Client serialize up / parse down | 0.024 / 0.011 | yes / parallel | `ss.rs:6531-6588`, `ss.rs:574` |
| Compact reconstruct | 0.020 | yes | `ss.rs:6910-6952` |
| Noise enc / dec (summed over threads) | 0.012 / 0.030 | partly | `channel.rs` |
| Input blake3 (client) | 0.009 | yes | `ss.rs:6595` |
| Checkpoint record (JSON build; HMAC async) | 0.009 | yes (JSON only) | `ss.rs:7366-7390` |
| Freivalds | 0.007 | yes | `ss.rs:6955` |
| Dispatch planning | 0.004 | yes | |

Local floor: ~1.0 ms compute + ~0.37 ms network/straggler + ~0.25 ms client/worker protocol CPU. Over a 250 ms
RTT WAN the whole non-RTT part is <1% of a round; only RTT count/size, tail latency and bytes on slow links matter.

## 3. Ranked improvement opportunities

**1. Precompute the seed parties' replies; only the full-share party is on the round's critical path.**
[code for the premise; design is a proposal]. With t=2/n=3 two of the three shares are pure PRF output
(`make_seeded_shamir`, `field/lib.rs:257-290`; worker `expand_seed`, `ss.rs:1576`): their input, and so W·s_i,
does not depend on the user's activations. The op sequence of a pass is fixed and public. The client can send
seeds (or a per-session master seed + round counter) for a whole pass in advance, the seed workers compute and
return `W·PRF(seed)` off the critical path (full 61-bit, or compact against a per-op worst-case k), and at round
time the client sends one message to one party (P3, chosen as the lowest-RTT worker, which `smart_seed_slots`
at `ss.rs:6283` already moves toward) and waits for one reply.
- Impact: WAN round latency goes from max of 3 RTTs to the best worker's RTT. With RTTs of 50/150/250 ms that is
  up to 5x per round; with equal RTTs it removes the max-of-3 tail and jitter. Localhost: removes the 0.148 ms
  straggler and two of three workers' compute contention, about 10-25% [guess].
- Cost: seed replies grow from ~41 to 61 bits/elem unless a worst-case k is used, about +30% down bytes, but off
  the critical path. Worker total compute is unchanged.
- Privacy: unchanged. Each worker still sees exactly one slot, and any 2 of them still learn nothing.
- Verification: unchanged. Freivalds still checks the reconstruction every round, and receipts are still signed
  per reply (a seed worker's receipt binds its seed and attempt).

**2. Hedging is harmful with n = t+1 (the default hosted quorum).** [code] `need = t+1 = 3 = n`
(`ss.rs:6225`), so every reply is needed. After the first reply the deadline is `max(4x first, 250 ms)`
(`ss.rs:6861`, floor from `LATENT0_SS_HEDGE_MS`, `ss.rs:4546-4550`). When it expires the client sends FETCH to all
parties (`ss.rs:6971-6996`), which costs one more RTT, and it still waits for the same missing party.
- Over a WAN with spread-out RTTs (fastest 50 ms, slowest over 250 ms), every round pays 2 RTTs instead of 1.
- Fix: skip the hedge break when `active.len() == np - banned.len()` (wait up to the lease), or use n=4/t=2 to keep
  a real spare.
- Impact: up to 2x on affected WAN rounds, 0 on localhost (no escalations in either run).

**3. Relay topology and placement.** [code] Every relay endpoint goes API -> coordinator -> worker
(`ss.rs:2843-2915`). Cluster mode can 307-redirect the client to the coordinator that owns the worker
(`main.rs:910-918`), which may sit in another region.
- Round RTT = RTT(API, coord) + RTT(coord, worker), compared with RTT(API, worker) over a direct path.
- Fix: co-locate API and coordinator, and make cluster ownership prefer the coordinator nearest the API. Use the
  existing direct `connect_noise_websocket_blocking` path (`ss.rs:2902`) when a worker is reachable.
- Impact on a WAN: removes a whole leg when the coordinator is not co-located (up to ~2x) [guess]. Localhost:
  saves 2 of 4 loopback WS hops, about 0.1 ms/round (~6%) [guess from net 0.22 ms].
- The relay loop is also half-duplex per pair: one `select!` awaits `send` for either direction
  (`main.rs:1124-1141`). That is harmless for strict request/response. Split it into two tasks before any
  pipelining (item 1).

**4. Per-request session setup costs several RTTs (TTFT, not per round).** [code for the steps, guess for the
RTT count] Each request opens new relay links: TCP, then TLS, then the WS upgrade, then the worker `Control::Hello`.
Then come Noise NK (1 RTT, `channel.rs:116-131`), the verified HELLO challenge (1 RTT, `ss.rs:3027-3036`) and
JOB plus a 118 KB manifest -> READY (1 RTT, `manifest_bytes`), and the worker re-opens its relay after every
session (`ss.rs:2880-2884`).
- That is ~5-6 RTTs ≈ 1.2-1.5 s at 250 ms before the first round, and each new TCP connection restarts slow start.
- Fix: keep authenticated, Noise-keyed links and the JOB state warm across requests of the same model and plan.
  Each session still uses fresh Freivalds vectors, nonces and attempt ids.
- Also send the manifest by digest when the worker already caches it.

**5. Receipts on the wire: send only the signature; verify off the hand-off path.** [code]
- Today each reply carries a ~0.9-1.0 KB JSON receipt with hex digests (`verify/lib.rs:277-330`).
- The client already knows every field: job, attempt, nonce, model, plan, shards and input digest (`ss.rs:6648-6664`),
  and it computes the output digest from the received bytes (`ss.rs:599-603`, `687`).
- The worker could send just the 64-byte Ed25519 signature over the canonical receipt. The client rebuilds the
  canonical body and verifies it, and can store the full receipt for evidence.
- Saves ~0.95 KB per reply: ~7% of down bytes per token (11% of round_b, 17-24% of qkv/down). It also removes the
  JSON parse and re-canonicalisation (most of the 73 µs/round).
- Also run receipt checks in parallel with reconstruction and Freivalds instead of before the reader hands the frame
  over (`ss.rs:3065-3101`; `recv_at` is even stamped after verification, `ss.rs:3101`, which inflates the RTT EMA).
  Acceptance and checkpointing stay gated on a valid receipt.
- Use ed25519 batch verification for the 3 replies.
- Localhost gain: ~0.07-0.1 ms/round (5-6%). WAN: bytes only.
- Allowed because receipts are still signed and checked per reply.
- **Not allowed** without explicit approval: batching one signature per pass (it weakens per-reply receipts and
  delays attribution).

**6. Fewer compact-reply bits.** [code for the current rule, guess for the gain] `round_bits` (`ss.rs:5913-5931`)
uses one k for all tokens (max over t) and all output rows (max row norm across both fused blocks).
- Per-token k, and per output block for fused round_a (o-proj residual vs gate/up) and round_b, would cut a few
  bits whenever norms differ. Typical cases are prefill with a BOS outlier (the encode side already scales per
  token for this reason, `ss.rs:6160-6167`) and wide speculative passes.
- Estimated 5-15% of down bytes in prefill and wide passes, ~0-5% at width 1.
- Keep the rigorous bound (no probabilistic k): a wrong k forces a FETCH escalation, a full extra RTT.

**7. Move the first and last outsourced ops onto the client.** [code that the client holds the verified kernel
and already runs the LM head locally, `full.rs:1808`; the gain is a guess]
- Layer-0 qkv (input = embeddings) and last-layer down (output feeds the local final norm and LM head) need no
  worker for privacy. The client is the trust boundary and already sees plaintext.
- Computing them with the exact integer kernel saves 2 of 61 rounds per pass: 3.3%, ≈0.5 s per pass at 250 ms.
- This is worth it whenever local compute of those matrices is below the RTT. Neither privacy nor verification is
  affected (nothing is outsourced).

**8. TCP behaviour for 20-75 KB replies on a WAN.** [guess, not measured]
- Replies per party are ~20 KB (width 1) and ~73 KB (width 4), above a ~14.5 KB initial cwnd. After an idle gap
  longer than the RTO, Linux `tcp_slow_start_after_idle=1` collapses cwnd, so a reply can take 2-3 RTTs.
- Inside a busy pass this should not trigger. It does hit fresh connections (item 4) and gaps between requests.
- Fix: set `net.ipv4.tcp_slow_start_after_idle=0` on API, coordinator and worker hosts, and consider BBR on long
  links.
- Bandwidth: 73 KB per round on a 10 Mbit/s home uplink is ~58 ms (~23% of a 250 ms RTT), so items 5 and 6 matter
  more for wide speculative passes on consumer workers.

**9. Thread hops and copies on the client (localhost only).** [code]
- Send path: main -> mpsc -> writer thread -> SecureWriter -> `block_on` on a shared 2-thread tokio runtime
  (`byte_stream.rs:257-268`) -> `Frame::Data(bytes.to_vec())` (`byte_stream.rs:49`) -> WS.
- Receive path: VecDeque extend/drain (`byte_stream.rs:78-102`) -> BufReader -> decrypt -> reader thread -> mpsc ->
  main.
- That is about 4 thread wake-ups and ~4 copies per direction per party. Collapsing writer/reader into async tasks,
  or using one I/O thread with direct buffers, could save tens of µs per round [guess]. This is irrelevant on a WAN.

**10. Small items.** [code]
- Seeds: 2 x 37 B per round could be derived from a per-session seed + round index (bytes trivial).
- Checkpoint `serde_json::json!` record built on the main thread with string clones (`ss.rs:7375-7389`, 9 µs):
  pass the raw fields to the background thread.
- Unsigned 72 B telemetry tail per reply (`ss.rs:1866-1882`): 0.3-1%.
- Worker encodes, hashes and signs strictly after compute (`ss.rs:1789-1856`). Hashing and compact-encoding could
  overlap chunked compute for large outputs.

### Explicitly not allowed (flagged only)
- t=1 (2-of-3 reconstruction) to gain a hedge spare: it weakens collusion privacy (one colluding pair suffices).
  This is a product decision, not an optimisation.
- Any scheme where one worker receives two slots (for example merging seed parties onto one host), or where the
  relay or coordinator sees shares in the clear.
- Skipping Freivalds on some rounds, sampling receipts, or batching receipts per pass instead of per reply.
- Probabilistic or unchecked compact k without Freivalds on the reconstruction.

### Already good (no action)
- TCP_NODELAY on all hops.
- One Noise record per message.
- Seed-compressed shares (2 of 3 parties get 37 B).
- Seed parties are dispatched first (`ss.rs:6512`).
- Compact t+1 replies at ~41 bits/elem instead of 61-64.
- 61-bit packing of the full share.
- No per-round fsync, ticket check or ack.
- Receipts are verified in parallel per party.
- Checkpoint HMAC chain runs on a background thread.

## Design: precomputed seed-party replies ("one worker on the critical path")

Built (see `results/precompute.md`). As built, no PRECOMPUTE message was needed: the seed requests are
ordinary requests sent ahead (full 61-bit replies), so existing workers work unchanged. With Shamir t=2/n=3 the client sends parties 1 and 2 only ChaCha seeds
(`f(1)`, `f(2)`), and party 3 gets `f(3) = x + 3(f(2) − f(1))`. So `W·f(1)` and `W·f(2)` do not depend on the
prompt.

1. **Seed batch.** At the start of a pass (or of the previous one) the client sends each seed party one PRECOMPUTE
   message. It lists `(layer, op, width, seed, λ)` for every dense round of the pass. The op order is fixed and
   public. MoE expert rounds are excluded because their row selection depends on routing.
2. **Precompute.** The seed parties return full 61-bit `λ_i·W·f(i)` with one receipt per round (binding seed,
   attempt and nonce). This all happens off the critical path.
3. **Online round.** At round time the client sends only to party 3, the lowest-latency worker, and waits for one
   reply. It reconstructs `y = Σ λ_i y_i` from the cached seed replies and checks Freivalds on `y` as today. A
   failure falls back to per-party checks (`per_party_checks`) to attribute the cheater.
4. **Privacy.** Unchanged: one share slot per worker, and any two workers learn nothing.
5. **Verification.** Unchanged: Freivalds on every reconstructed map, and a signed receipt for every reply.
6. **Effect.** Round latency becomes `RTT(API, nearest worker)` instead of the slowest of three. A worker in the API's
   region, plus two distant volunteers, gives regional-latency rounds without trusting the nearby worker.
7. **Costs.**
   - Seed parties reply with full-width values: about +50% of their down bytes, all off the critical path.
   - A worker protocol change: old workers keep the current path, negotiated in HELLO.

## Status (2026-11-25)

| Item | Status |
|---|---|
| Attention on the API (not in the original list; 4 → 2 rounds/layer for unfused/MoE) | **done**, `results/local-attention.md` (1.9× without draft, 11.4× with) |
| 1. Precomputed seed-party replies | **done, on by default** (no worker change after all: seed requests are ordinary requests sent early); `results/precompute.md`: nearest worker on the critical path, adaptive depth, 2 distant + 1 near worker → 8.2 tok/s end to end (19×) |
| 2. No hedge/FETCH when every party is needed (n = t+1) | **done** (`ss.rs`, `has_spare`); straggler and lease tests pass |
| 3. Relay placement | deployment: co-locate API + coordinator, regional instances |
| 4. Warm links across requests | partly: worker cells now connect in parallel (setup 2.37 → 0.94 s at ~0.25 s/round); keeping links warm needs a worker change |
| 5. Receipt = signature only | open (wire change). Timing bug fixed: `recv_at` is now stamped before receipt verification |
| 6. Per-token compact bits | open |
| 7. First/last op on the client | covered for unfused models by local attention |
| 8. `tcp_slow_start_after_idle=0` | deployment |

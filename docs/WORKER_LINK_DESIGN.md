# End-to-end worker link over typed transports

The current `ss-party` adapter applies Noise NK to a byte stream, then reads a private
tag/length framing protocol. `latent0-proto` instead transports typed control frames and
opaque binary frames. This note defines the migration boundary without changing the existing
worker wire path.

## Message-level adapter

- A `SecureTransport<T: Transport>` owns one underlying transport and one Noise NK session.
- The client pins the worker's static X25519 public key before starting the handshake. The
  worker uses its persistent static identity. The coordinator is only a relay and never
  receives the Noise keys.
- Handshake records travel as binary data frames. After the handshake, controls are encoded
  with the versioned JSON envelope and data stays opaque; both are encrypted into binary
  records before they reach the underlying transport. The relay therefore sees ciphertext for
  both kinds, with no prompt, share, or control metadata in plaintext.
- Plaintext frames larger than one Noise message are fragmented with an explicit bounded
  length and ordered chunk index, encrypted with a fresh monotonically increasing nonce per
  record, and reassembled only after authentication. Reject gaps, duplicates, reordering,
  oversized frames, wrong frame kinds, and unsupported control versions.
- This adapter does not provide reconnect or retry semantics. Those remain session/coordinator
  responsibilities and must preserve job leases and replacement rules.

The existing stream-based channel remains the worker's inner application protocol. Its bytes
travel through a typed transport pair in the native process adapter; the session can select
in-process channels or WebSocket framing over an in-memory duplex stream.

## Native process lifecycle boundary

`ckks::ss` now holds a `WorkerLink` interface for framed sends, connection closure, and
completion observation. `StdioWorkerLink` owns the child process and writer queue; `spawn_party` still
performs the current startup banner, identity pinning, and Noise handshake before transferring
ownership to the link. This first step changes no wire bytes or scheduling behavior. It keeps
OS process ownership behind a native adapter while a later implementation can provide the
same session-facing operations over the typed async transport. The process id is optional and
used only to collect native RSS; remote workers report memory through verified telemetry.

## Legacy byte-stream mapping

`latent0-proto::byte_stream::ByteStream<T>` adapts legacy stream protocols to ordered opaque
data frames. It fragments outgoing writes at 1 MiB and reassembles partial reads; controls in
the data stream and oversized incoming records are rejected. The adapter composes as
`ByteStream<NoiseTransport<T>>`, so the Noise layer authenticates each transport record before
the legacy reader sees bytes. Tests cover multi-megabyte stream order over real WebSocket
framing and pinned Noise. The adapter now connects the native `StdioWorkerLink` to `ss-party`
through a bounded transport pair selected in `SessionConfig`: in-process channels or actual
WebSocket framing over an in-memory duplex stream. The worker protocol bytes remain unchanged,
and the existing stream Noise layer still encrypts shares end to end. WebSocket mode exercises
framing in full local sessions. Remote worker sessions use a real WebSocket wrapped in the pinned
typed `NoiseTransport`; the established stream Noise remains nested around worker application bytes
while the protocol migration proceeds.

`Transport::send` and `Transport::recv` use shared references and the implementation supports
one concurrent sender and receiver. WebSocket send and receive halves are independently
synchronized, while `NoiseTransport` uses separate nonce/frame state per direction. This is
required for a blocking worker pump: a pending receive must not prevent the session writer
from sending another share or control frame.

Native `connect_websocket` and `accept_websocket` helpers now build the same transport over a
real TCP WebSocket connection. A loopback integration test performs the pinned Noise handshake
and exchanges a protected frame. This is a transport primitive; session worker endpoints, worker
enrollment/key distribution, TLS termination, and remote lifecycle/reconnect behavior remain
unimplemented.

## Remote endpoint assignment

`SessionConfig` assigns one remote `ws://` URL and one pinned Noise static public key to each
`party * shards + shard` slot. The client completes typed Noise NK using its configured pin. The
worker host consumes the child process's legacy startup marker and identity locally, checks that
they match its persistent identity, and sends a typed HELLO control. The client validates HELLO
before completing the nested stream Noise handshake. The startup marker is no longer sent over
the network. Application bytes are protected by the typed Noise transport and nested stream Noise;
a WebSocket relay can observe frame sizes and timing. Remote slots do not launch local child processes. TLS termination, service
admission, and reconnect policy remain service/runtime work.

The initial host adapter lives in `services/worker`, outside the research crates. It authenticates the
WebSocket with the pinned typed `NoiseTransport`, starts one `ss-party` child with a cleared environment,
and copies the bounded byte stream between the encrypted transport and child pipes. The established
stream Noise channel remains nested for the worker application protocol during migration. `latent0-worker keygen` writes the shared
64-byte legacy Noise identity format as an owner-only file; the service passes only its path to
the child, which announces the persistent public key. The service defaults to loopback and a
single active session. Exposing it outside a trusted network requires a TLS terminator and
service-level admission controls; Noise protects the stream payload and authenticates the worker
to clients that already have its key pin.

For verified sessions that need remote recovery, `SessionConfig::replacement_endpoints` supplies fresh
worker endpoints in replacement order. Each endpoint has its own pinned Noise identity. A remote slot
is not silently reconnected to its failed endpoint: if the configured fresh endpoint pool is exhausted,
replacement fails closed. This is a static client-side pool for the current experiment; P1's coordinator
will need to assign and authorize workers dynamically.

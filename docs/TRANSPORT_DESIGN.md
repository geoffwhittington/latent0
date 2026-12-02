# Latent0 transport boundary

`latent0-proto` owns transport-neutral, versioned protocol messages and a minimal asynchronous transport API.
The transport carries control messages and opaque binary data frames; it never interprets shares, keys, prompts,
or Noise ciphertext. Encryption and verification remain end-to-end responsibilities of the client and worker.

## First slice

- `Frame::Control` contains a versioned typed control message. `Frame::Data` contains opaque bytes.
- `Transport::send` and `Transport::recv` are async and preserve frame order for each endpoint.
- The in-process pair uses bounded Tokio channels, with explicit closure and backpressure.
- A later WebSocket adapter maps text frames to validated control messages and binary frames to data. It must reject
  unsupported protocol versions and malformed control JSON, and must not convert binary data into JSON/base64.

The transport API deliberately does not promise delivery across disconnects. Job leases, retries, identity
authentication, and worker selection belong to the coordinator protocol. This boundary can be tested without model
weights and later exercised by the same client/worker code over WebSockets.

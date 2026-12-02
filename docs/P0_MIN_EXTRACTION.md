# P0-min extraction design

P0-min will establish reusable crate boundaries without changing inference behavior or the experiment's threat model.
The first vertical slice needs the secret-sharing arithmetic and protocol, registry/worker verification, and a client API;
model conversion, CKKS, and the original transformed-latent experiment can remain separate research components.

## Boundary order

1. Create a Cargo workspace and move the existing root experiment package to `crates/latent0-research` unchanged. Keep its binary name and update the shell scripts to invoke the new manifest path.
2. Keep the CKKS implementation isolated in `ckks/` because its nightly toolchain and AVX2 configuration must not leak into stable core crates.
3. Extract cohesive modules from `ckks/src` into `latent0-field`, `latent0-kernel`, `latent0-registry`, `latent0-verify`, `latent0-proto`, `latent0-worker`, and `latent0-client`, preserving compatibility through re-exports until callers migrate.
4. Introduce typed configuration and a transport boundary only after module dependencies are explicit. Keep the current process transport as an adapter; add in-process and WebSocket transports without changing verification requirements.

The first module extraction is `latent0-field`: Mersenne-prime arithmetic, additive and Shamir sharing, and compact packing/replies. `ckks::ss` re-exports this API to keep existing callers stable during migration. `latent0-kernel` owns quantized `QMatrix` and exact share products; `latent0-registry` owns signed manifest/shard types and assembly; `latent0-verify` owns identity, receipt and ledger APIs; and `latent0-worker` owns the cache and verified job executor. `ckks/src/registry.rs` remains the model-loading and quantization adapter.

## Constraints and validation

- No processor or worker receives the client's secret; payloads and transport frames remain ciphertext/shares.
- Keep Freivalds checks, signed receipts, exposure accounting, and checkpoint validation intact.
- Each move is mechanical where possible and must preserve existing commands and test suites.
- Root stable builds must not inherit CKKS nightly features or AVX2 flags. WASM support is evaluated after the field/kernel boundaries exist.

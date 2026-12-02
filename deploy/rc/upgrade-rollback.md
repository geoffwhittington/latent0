# Latent0 v1.0.0-rc1 Upgrade, Rollback & Incident Runbook

## 1. Zero-Downtime Rolling Upgrade
1. **Coordinator first (stateless control plane, 0 B inference data):** Deploy updated coordinator replica with `LATENT0_COORDINATOR_EPOCH` incremented. Existing worker P2P connections finish active requests without interruption and re-register on next heartbeat.
2. **Workers second (draining):** Send `SIGTERM` to worker batches (`25%` at a time). Workers stop accepting new sessions, complete in-flight encrypted turns, and migrate persistent `L0ESTATE16` ciphertexts directly to healthy standby workers over TCP (`0` decryption!).
3. **API Gateway last:** Blue/green switch after `GET /readyz` returns `"ready": true` and `GET /metrics` confirms `latent0_silent_downgrades_total 0`.

## 2. Immediate Rollback Procedure
- **Binary rollback:** Redeploy previous immutable container digest or release tarball (`v1.0.0-rc0`). Because `L0SHRD04` shards are content-addressed (`SHA-256`) and immutable, old and new versions coexist cleanly in the shard cache.
- **Shard rollback:** Pin previous signed `content_addressed_shard_sha256` in registry `aliases.json`; workers automatically verify Ed25519 signatures and switch cleanly.
- **Compromised worker revocation:** Call `EnterprisePoolController::revoke_worker(org_id, worker_id)` — worker is immediately evicted from routing and recorded in the SHA-256 hash-chained audit log. Because workers never hold customer `sk`, zero historical prompts or outputs are compromised.

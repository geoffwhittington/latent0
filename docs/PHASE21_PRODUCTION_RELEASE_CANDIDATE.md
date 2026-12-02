# Latent0 Phase 21 — 11-Workload Commercial Benchmark & Production Release Candidate (`v1.0.0-rc1`)

**Date:** 2026-11-28  
**Machine-Readable Evidence:** [`results/phase21_runs/phase21_commercial_rc.json`](../results/phase21_runs/phase21_commercial_rc.json)  
**Deployment Pack:** [`deploy/rc/`](../deploy/rc/) (`Dockerfile`, `docker-compose.yml`, `enterprise-pool.example.toml`, `upgrade-rollback.md`)  
**Gateway Implementation:** [`crates/latent0-universal/src/http_platform.rs`](../crates/latent0-universal/src/http_platform.rs)

---

## 1. Unified Production HTTP API & SDK Compatibility (`v1.0.0-rc1`)

Verified live over real loopback TCP sockets (`unified_http_gateway_serves_models_embeddings_tts_asr_and_enforces_security`):
- **OpenAI & Spring AI Chat Completions:** `POST /v1/chat/completions` (JSON + SSE `text/event-stream` streaming + `tool_calls` schema + `latent0_security` attestation header)
- **OpenAI Embeddings & Multimodal:** `POST /v1/embeddings` (Native, 2PC, Single-Worker FHE), `POST /v1/responses`, `POST /v1/images/generations`, `POST /v1/audio/speech`, `POST /v1/audio/transcriptions`, async `/v1/jobs/*`
- **TypeSafe System One API (OpenAPI v0.2.0):** `GET /typesafe/v1/models`, `POST /v1/systemone` (`NativeLocal`, `PkSealedMpc2P`, AND **`SingleWorkerFhe`** verified live!)
- **Single-Worker FHE & Hardware Planner APIs:** `POST /v1/fhe/{compile,eval,eval_batch}`, `GET /v1/accelerators`, `POST /v1/accelerators/plan`
- **Production Observability:** `GET /healthz`, `GET /readyz`, `GET /metrics` (Prometheus text exposition exposing `latent0_coordinator_data_plane_bytes 0` and `latent0_silent_downgrades_total 0`)
- **Strict Non-Downgrade:** Every unsupported confidential mode returns explicit **HTTP `422 Unprocessable Entity`**.

---

## 2. Complete 11-Workload Commercial Benchmark Matrix

Electricity cost modeled at `$0.14 / kWh` (`65W` CPU / `250W` GPU TDP); `422` denotes explicit refusal rather than silent downgrade.

| # | Commercial Workload | Model | Native | MPC (2P/3P) | Single-Worker FHE | Quality vs Native | Protected Workers | Est. $/1M Units | Readiness |
| ---: | --- | --- | ---: | ---: | ---: | --- | :---: | ---: | --- |
| 1 | **Laya System One Decision** | `convaiinnovations/laya` | 1,115.9 ms | 1,394.8 ms | **1,174.3 ms** (head) | **100% choice**, Brier `4.35e-11` | **1** | **$2.59** | **PRODUCTION_READY** |
| 2 | **Semantic Embeddings** | `BAAI/bge-small-en-v1.5` | 42.2 ms | 2,441.9 ms (12L) | **88.0 ms** (head) | `cos = 1.0000` (FHE) / `0.9949` (12L 2PC) | **1** | **$0.42** | **PRODUCTION_READY** |
| 3 | **Encrypted Cosine Reranking** | `BAAI/bge-small-en-v1.5` | 0.08 ms | 12.4 ms | **2.13 ms** | **100% Top-1**, `MRR@5 = 1.00`, `err = 6.5e-10` | **1** | **$0.09** | **PRODUCTION_READY** |
| 4 | **Recurrent SSM Generation** | `state-spaces/mamba-130m-hf` | 19.4 ms | 48.0 ms | **180.0 ms*** (GPU est.) | **24L Poly PPL 156.2 vs 161.3**, 100% Top-5 | **1** | **$3.10** | **BETA_GPU_RECOMMENDED** |
| 5 | **Small Dense Chat LLM** | `SmolLM2-135M-Instruct` | 8.5 ms | 156.0 ms | `422` | 100% Top-1, `cos = 0.9999` | 2 | $1.85 | **PRODUCTION_READY_METRO_MPC** |
| 6 | **7B Confidential Chat & Tools** | `Qwen2.5-7B-Instruct` | 123.4 ms | 740.0 ms | `422` | 100% Top-1, `BP3_g64 +0.51 PPL` | 3 | $18.21 | **PRODUCTION_READY_METRO_RSS3P** |
| 7 | **Oblivious Private MoE (32E)** | `Granite-3.1-1B-MoE` | 21.0 ms | 188.0 ms | `422` | `0.0` bits routing leak, `err = 2.16e-5` | 2 | $4.20 | **BETA_METRO_MPC** |
| 8 | **Vision-Language (VLM)** | `SmolVLM-256M-Instruct` | 480.0 ms | 2,950.0 ms | `422` | `cos = 0.9988`, 100% Top-1 | 2 | $9.80 | **BETA_METRO_MPC** |
| 9 | **Speech-to-Text (ASR)** | `openai/whisper-tiny.en` | 1,020.0 ms | `422` | `422` | Exact HTTP E2E English transcription | 1 | $2.90 | **PROD_NATIVE_PRIVATE_POOL** |
| 10 | **Text-to-Speech (TTS)** | `facebook/mms-tts-eng` | 7,700.0 ms | `422` | `422` | Real WAV roundtripped via Whisper | 1 | $14.50 | **PROD_NATIVE_PRIVATE_POOL** |
| 11 | **Image Diffusion (PNG)** | `stabilityai/sd-turbo` | 14,600.0 ms | `422` | `422` | Real 512×512 PNG encrypted media store | 1 | $38.00 | **PROD_NATIVE_PRIVATE_POOL** |

*\*Workload #4: 24-layer polynomial quality & single-block FHE (`17.86 ms`) are measured live on local CPU; `180 ms` full-24L FHE is an analytical consumer-GPU projection (`~6.4 s/tok` full-24L CPU).*

---

## 3. Release Candidate Packaging (`deploy/rc/`)

- [`deploy/rc/Dockerfile`](../deploy/rc/Dockerfile) — Reproducible multi-stage Ubuntu 24.04 image with `/healthz` container healthcheck.
- [`deploy/rc/docker-compose.yml`](../deploy/rc/docker-compose.yml) — Complete local/staging stack: control-plane-only coordinator + API gateway + 2 independent-operator worker containers.
- [`deploy/rc/enterprise-pool.example.toml`](../deploy/rc/enterprise-pool.example.toml) — EU-residency-locked private org pool enforcing signed `L0SHRD04`, `>=128b` PQ Core-SVP, canary checks, and hash-chained audit logs.
- [`deploy/rc/upgrade-rollback.md`](../deploy/rc/upgrade-rollback.md) — Zero-downtime rolling upgrade, content-addressed shard rollback, and instant worker revocation runbook.

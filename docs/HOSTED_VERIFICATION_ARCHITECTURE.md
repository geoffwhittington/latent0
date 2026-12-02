# Hosted API Migration & Distributed Verification Architecture

## 1. Architecture Audit (Before vs After)

### Previous Architecture (Client-Orchestrated)

Previously, every CLI command (`latent0 run`, `latent0 chat`, `latent0 do`, `latent0 decide`) invoked `PrivateClient::prepare(&model)` → `latent0_engine::daemon::prepare_client(model)` directly on the user's device:

| Step | Previous Location | Resource Footprint on 7B / 72B |
|---|---|---|
| 1. Model embeddings / norms / tokenizer | Client (`load_client_model`) | 15.2 GB / 136 GB HF safetensors (cut to 1.05 GB / ~2.4 GB by signed thin client bundle) |
| 2. Verifier metadata (`wfrac`, `row_fracs`, `norms`) | Client (`kernel_from_registry`) | Streamed 14.15 GB / 142.94 GB of shards to compute ~1.6–8 MB of public metadata |
| 3. Freivalds preparation (`v = rᵀ·W`) | Client (`freivalds_sets_streamed`) | Streamed 14.15 GB / 142.94 GB per refill pass (0 GB persisted on disk after zero-disk HTTP prefetch) |
| 4. Quorum scheduling & lease renewal | Account API (`/v1/sessions`) + Client | Client held coordinator URL & Noise keys directly |
| 5. Layer-by-layer round dispatch & reconstruction | Client (`ss.rs`) | Client maintained Noise NK links to `shares × pieces × slices` workers |
| 6. Freivalds & Ed25519 receipt verification | Client (`ss.rs` + `latent0-verify`) | Client checked every outsourced linear map & receipt |

### New Architecture (Thin Hosted API + Decoupled Verifier + Distributed Workers)

```text
CLI / Desktop / Agent  (0 B model weights, 0 B shards, 0 Freivalds setup, local agent tools stay local)
         |
         |  HTTPS POST /v1/chat/completions (SSE streaming, JSON Schema structured output)
         |  default: https://api.latent0.com  (override: LATENT0_API_URL / --api-url)
         v
   api.latent0.com  (stateless HTTP gateway + Postgres task queue + Redis SSE + elastic scheduler)
         |
         |  Unix socket (colocated LRU pool) OR TCP LATENT0_VERIFIER_ADDR (separate verifier host)
         v
   Verifier / Coordinator Service  (`latent0 engine serve-client --listen HOST:PORT`)
         |          |
         |          +-- Signed thin client bundle (~56 MB–2.4 GB, 0 HF safetensors)
         |          +-- Signed public verifier-meta (~0.15–8 MB, 0 shard scan for metadata)
         |          +-- Zero-disk HTTP shard streaming -> batched fvpool (1 pass = N sessions)
         |
         +---- Distributed Worker Network (Noise NK over blind WebSocket relay)
                    +-- Model shards (content-addressed, SHA-256/BLAKE3 checked against Ed25519 manifest)
                    +-- Shamir-shared matrix ops (pieces × parallel row slices)
                    +-- Signed per-round computation receipts
```

- **CLI default (`apps/cli/src/main.rs` + `crates/latent0-sdk/src/api.rs`):** `latent0 run`, `latent0 chat`, `latent0 do`, and `latent0 decide` call `POST /v1/chat/completions` on `https://api.latent0.com` (overridable via `LATENT0_API_URL` or `--api-url`) with streaming SSE, structured JSON Schema output (keeping `latent0 do` tools 100% local), and zero local model/shard/Freivalds/registry setup.
- **Self-orchestrated local mode preserved:** `--local` (or `LATENT0_LOCAL_INFERENCE=1`), `latent0 serve`, `latent0 engine ...`, and benchmark tools remain intact.
- **Hosted API (`services/api/src/main.rs`):**
  - Schedules across the public `pool:network` + requester's own workers with operator-distinctness, elastic layer pieces, parallel row slices (`slices`), and relay tickets.
  - Supports multi-model LRU verifier pool (`LATENT0_API_MAX_VERIFIERS`, default 2) AND complete gateway/verifier host separation via `LATENT0_VERIFIER_ADDR` (`host:port` or `unix:///path`) talking to standalone `latent0 engine serve-client --listen HOST:PORT`.

---

## 2. Measured Breakdown of Verification & Preparation Costs (Real GCE VMs)

All numbers below were measured on real separate GCE VMs in `europe-west1-b` against `gs://registry.latent0.com` (`https://registry.latent0.com`):

| Model | Kernel Size (Shards) | Registration Time (VM) | Thin Client Bundle (vs Full HF) | Verifier Cold Stream + Verify (`rᵀ·W`, 0 disk shards) | Metadata Norms/Scales Only | Worker Peak RAM (`VmHWM`) | Decode Speed (Once Running) | Verification Failures | Cloud Cost / Run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SmolLM2-135M#fused` | 462.0 MB (34) | 10.8s (`e2-standard-4`) | **56.1 MiB** (vs 269 MB) | **4.1s** (3.3s stream+verify, 0.8s norms) | 0.8s | 472.4 MiB (3w) | 0.786 tok/s (1,273 ms/tok) | 0 / 7,413 | **$0.0281** |
| `Qwen2.5-7B#unfused` | 14.15 GB (906) | 141.4s (`e2-standard-8`) | **1.05 GiB** (vs 15.2 GB, **14× smaller**) | **96.2s** (79.8s stream+verify, 16.4s norms) | 16.4s | 7,020 MiB (6w) / 1,939 MiB (24w) | 0.251–0.287 tok/s (6w) | 0 / 11,187 | **$0.2161** (down from $0.3333) |
| `Qwen2.5-32B#unfused` | 63.99 GB (3,933) | ~12 min (`e2-standard-16`) | ~1.5 GiB (vs 65.5 GB, **43× smaller**) | ~7 min (streamed @ ~150 MB/s) | ~74s | 20,840 MiB (9w) | 0.109 tok/s (9,190 ms/tok) | 0 / 25,443 | $2.4993 |
| `Qwen2.5-72B#unfused` | 142.94 GB (8,709) | ~26 min (`e2-standard-16`) | ~2.4 GiB (vs 136 GB, **57× smaller**) | ~16 min (streamed @ ~150 MB/s) | ~165s | 23,892 MiB (18w) | 0.062 tok/s (16,093 ms/tok) | 0 / 4,815 | $2.8756 |

### Key Bottleneck Breakdown
1. **Before Thin Client + Zero-Disk Streaming:** Client/API had to download full HF weights (`136 GB` on 72B) + store full quantized shards (`143 GB` on 72B) = `~279 GB` disk + `~40 min` cold start on `c3-standard-8`.
2. **After Thin Client + Zero-Disk Streaming + Signed Public `verifier-meta`:**
   - **Client CLI:** `0 B` disk, `0 B` model download, `0s` cold prep.
   - **Public HTTP API Gateway (`LATENT0_VERIFIER_ADDR`):** `0 B` model disk, `0 B` shard disk, `0 B` model RAM.
   - **Verifier Node:** `0 B` shard disk, `0 B` HF safetensors; only `56 MiB – 2.4 GiB` thin client bundle + `~0.15–8 MB` signed public `verifier-meta` + `~19–50 MB` per precomputed Freivalds set in `client-verifier/`.
   - **Remaining dominant cost on cold verifier refill:** streaming `W` once per batch of `LATENT0_FV_POOL` sets (`8` sets default → amortized `14.15 GB / 8 = 1.77 GB` and `~12s` per session on 7B; `32` sets → `0.44 GB` and `~3s` per session on 7B; `~30s` amortized on 72B).

---

## 3. Evaluation of Distributed Verification Alternatives (Honest Security Analysis)

| Approach | Verifier Bandwidth / Set (72B) | Verifier Disk (72B) | Soundness Guarantee | Privacy of `r` | New Trust Assumptions (Explicit) | Status |
|---|---:|---:|---|---|---|---|
| **Baseline: Streamed Centralized Freivalds + Signed `verifier-meta` (Phase 4)** | `143 GB / K` (`K=8..32` batched sets per pass) | `~2.4 GB` bundle + `~50 MB × K` sets (`0 B` shards) | **Unconditional** (`1/P ≈ 4.3e-19` even against `n`-of-`n` colluding workers) | **Perfect** (never leaves verifier) | None beyond hosted API trusting its own verifier node | **Implemented & default** |
| **Approach A: Shamir-Shared Distributed Preprocessing (`dist_fv.rs`, Phase 5)** | **~20–50 MB** (**~3,000×–7,000× less!**) | `~2.4 GB` bundle (`0 B` shards) | **Threshold** (`100%` tamper detection against `<= n - t - 1` cheaters; cheater ID at `n >= t + 3`) | Information-theoretic against `<= t` colluding workers | **Weakens soundness from unconditional to `<= t` non-collusion** (same threshold privacy already assumes; `t + 1` colluding workers can recover `r` or forge a degree-`t` bogus `V'(x)`) | **Prototyped & tested (`dist_fv.rs`), opt-in only** |
| **Approach B: Dedicated Verifier Nodes (`serve-client --listen`, Phase 2)** | `143 GB / K` on verifier node (**0 B** on API gateway) | `0 B` on API gateway; `~2.4 GB` + pool on verifier node | **Unconditional vs inference workers** (if verifier operator is disjoint from inference workers) | Perfect vs inference workers | Client/API trusts the verifier node operator (or attested TEE) not to collude with inference workers or read prompts | **Implemented (`LATENT0_VERIFIER_ADDR`)** |
| **Approach C: Registration-Time Public Artifacts (`verifier-meta`, Phase 4)** | **~8 MB once** (eliminates metadata scan) | `~8 MB` | **Unconditional** (Ed25519-signed by coordinator, bound to `model_digest` & `plan_digest`) | N/A (contains **zero** secret randomness) | Same coordinator manifest trust anchor already used by registry | **Implemented & default** |
| **Approach D: Alternative Protocols (Polynomial Commitments / Sum-Check / ZK / TEE)** | Sublinear / `O(1)`–`O(d log d)` | Tiny (`<1 MB` commitments) | Cryptographic / hardware | Public-coin (Fiat-Shamir) or TEE-enclave | **ZK/Sum-check** over 72B `i16` matrices costs `10^2–10^4×` prover overhead on workers (prohibitive on CPU today); **TEE** relies on hardware vendor attestation (Intel TDX / AMD SEV-SNP) rather than math | **Evaluated; deferred** |

### Why Publicly Storing `(r, rᵀ·W)` at Registration Is Rejected
Any public or reusable challenge `r` allows a malicious worker to pick a non-zero perturbation `δ ∈ ker(rᵀ)` (`rᵀ·δ = 0`) and return `y' = Wx + δ`, passing `rᵀy' = (rᵀW)x` with 100% probability. Therefore:
- **Public artifacts** may contain **only** deterministic weight metadata (`verifier-meta`: `wfrac`, `row_fracs`, `wbs`, `deltas`, `norms`).
- **Secret challenges `(r, rᵀ·W)`** MUST be freshly sampled, kept private to the verifier, and consumed **strictly once** (already enforced by `fvpool.rs`'s atomic claim-and-delete).

### Security Audit of Existing Guarantees (Section 7)
1. **What a malicious worker learns about inputs:** Under `(t, n)`-Shamir sharing across operator-distinct workers, any coalition of `<= t` workers observes information-theoretically uniform shares (0 bits of plaintext activations). Note: when moving orchestration from the user's device to `api.latent0.com`, **the hosted API/verifier node DOES see the user's plaintext prompt & tokens** (standard hosted-API trust boundary; users who want zero-trust-in-API keep `--local`).
2. **What worker receipts prove:** A worker's signed receipt proves *accountability* (the worker committed to `(job_id, attempt_id, round, input_digest, output_digest, shard_digests)` under its Ed25519 identity key), NOT mathematical correctness. Correctness is proven strictly by the Freivalds check `rᵀy == (rᵀW)x`.
3. **What a signed manifest proves:** Authenticates the public weights (`model_digest`, `execution_plan_digest`, `shard_digests`) so workers and verifiers agree on the exact model, NOT that a worker actually executed the matrix multiply honestly.
4. **Poisoning risk in Approach A:** Mitigated deterministically against up to `n - t - 1` malicious workers by checking degree-`<= t` Shamir consistency across all `n` returned `v^(j)` vectors before accepting `v` into `fvpool`. Against `t + 1` colluding workers, poisoning IS possible — which is why Approach A is kept opt-in and explicitly labeled.

---

## 4. Unresolved Security & Scalability Limitations

1. **Hosted-API Prompt Confidentiality Boundary:** Moving default inference to `https://api.latent0.com` eliminates 100% of client weight/shard downloads, at the trade-off that the hosted API/verifier sees plaintext prompts and embeddings (while distributed workers still only see Shamir shares). Users requiring end-to-end client privacy can pass `--local`.
2. **Verifier Cold-Refill Bandwidth on 72B–GLM-5.3:** Under unconditional-soundness centralized Freivalds, each verifier refill pass still streams `143 GB` (72B) or `~1.5 TB` (GLM-5.3 dense view) over the VPC/CDN link. Batching `LATENT0_FV_POOL=32` amortizes this 32× per session; crossing to `~1.5 TB` frontier MoE models without huge VPC transfer will eventually require either dedicated in-region verifier nodes (Approach B, free intra-region GCS egress) or opting into Shamir-distributed preprocessing (Approach A, `~50 MB` vs `1.5 TB`) with independent non-colluding verifier committees.
3. **Hosted Credit Settlement Integration:** `POST /v1/chat/completions` currently enforces auth, rate limits, verified quorum execution, and worker reputation, while credit reservation/settlement lives on `/v1/sessions` (keeping billing changes out of scope per instructions).
4. **Multi-Node Verifier Pool Routing:** `LATENT0_VERIFIER_ADDR` currently points an API gateway at one remote verifier service (which supports multi-model LRU). Scaling horizontally across many verifier nodes with consistent model-affinity hashing (HRW by `model_digest`) is a natural next step once traffic exceeds one verifier host.

---

## 5. Multimodal Models & Future Generative Modalities (Images, Video, Audio)

The thin-client / hosted-API / distributed-worker split was designed to generalize cleanly beyond text-only LLMs (aligning with `R1` generalised component DAGs and `R2` VLM support):

1. **Multimodal Inputs (VLMs, Audio-Language Models):**
   - Our signed thin-client bundle (`is_client_tensor_name`) already preserves vision towers (`vision_model.*`, `visual.*`, `mm_projector.*`, `multi_modal_projector.*`) alongside embeddings and 1D norms, keeping them decoupled from the massive decoder linear weights that stay sharded on workers.
   - Because `POST /v1/chat/completions` accepts standard OpenAI multipart `content` arrays (`image_url` data URLs, and future `input_audio`), the CLI/desktop/agent remains completely weightless even for multimodal prompts — it only sends the prompt/media payload over HTTPS, while the verifier/worker network executes the verified decoder.
2. **Future Multimodal Generation (Image / Video / Audio Diffusion, Flow-Matching DiTs, Codec Decoders):**
   - Generative media models split cleanly into the same two tiers:
     - **Heavy backbone blocks** (DiT / UNet / transformer linear projections across denoising steps): sharded by layer/block pieces and row slices across distributed workers, secret-shared and Freivalds-verified with the exact same `QMatrix` / signed-manifest / receipt / `verifier-meta` machinery.
     - **Compact boundary components** (text encoders, patchifiers, VAE decoders, audio vocoders): packaged as content-addressed, Ed25519-signed component bundles (`clients/<digest>.json` → `R1` multi-component manifests) loaded lazily by dedicated verifier/modality nodes, never stored on the CLI or stateless HTTP API gateway.
   - **Key implication for verification:** Denoising/diffusion models run 20–50 steps over the same backbone weights (`W`) per image/video — making **batched multi-set Freivalds pools (`fvpool`)** and **Approach A distributed Shamir preprocessing (`dist_fv.rs`)** even higher-leverage, because one amortized pass (or one ~20 MB Shamir preprocess) covers dozens of denoising steps without any single API gateway storing multi-hundred-GB video/image backbones.


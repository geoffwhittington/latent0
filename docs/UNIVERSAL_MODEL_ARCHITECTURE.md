# Latent0 Universal Model Architecture (Phases 5–8)

## 1. Architectural Invariants

Latent0 operates as **one unified compiled AI execution platform** across text LLMs, vision-language models, image/video diffusion, speech/audio/music synthesis, embeddings/rerankers, and specialized System One decision models (Laya):

1. **Trusted API Boundary**: Tokenization, prompt/media preprocessing, private media encryption at rest (`EncryptedMediaStore`), Laya virtual-model routing, secret sharing, and final reconstruction live strictly inside the trusted API boundary.
2. **Control-Plane-Only Coordinator (`0 B` Data Plane)**: The coordinator performs discovery, artifact registry metadata, hardware/security scheduling, credit accounting, and signed execution permits (`GeneralizedExecutionPermit`), and **never** processes, inspects, or relays prompts, activations, embeddings, images, audio, or video.
3. **Direct Worker-to-Worker Execution**: Multi-stage graphs and 2PC MPC peers communicate directly over authenticated peer channels with persistent stage state (KV caches, diffusion latents, audio codec frames).
4. **Compiled Signed Artifacts (`L0ART003`)**: Model-specific graph topology, hardware kernel target descriptors, security capabilities, preprocessing requirements, and progressive family metadata live in one Ed25519-signed binary format (`crates/latent0-universal/src/artifact_v3.rs`).
5. **Strict Non-Downgrade Security Semantics**: Security modes (`NativeLocal`, `PrivatePool`, `PkSealedMpc2P`, `TeeFuture`, `FheFuture`) are explicit, first-class graph validation constraints. Unsupported operators or modes fail compilation/execution loudly rather than downgrading silently.

---

## 2. Unified Compilation & Execution Pipeline

```mermaid
flowchart LR
    Src["HF / Safetensors / ONNX Checkpoint"] --> Imp["ExecutionGraph IR v1 (ir.rs)"]
    Imp --> Val{"Operator & SecurityMode Validator"}
    Val -- "Unsupported Op / Mode" --> Err["Explicit Compile Error (No Silent Downgrade)"]
    Val -- "Valid" --> Art["Signed UniversalArtifactV3 (L0ART003)"]
    Art --> Coord["Control-Plane Coordinator (0 B Data Plane)"]
    Coord --> Permit["Signed GeneralizedExecutionPermit"]
    Permit --> API["Trusted API Boundary + EncryptedMediaStore"]
    API --> W0["Stage 0 / Worker P0 (Persistent State)"]
    W0 <-->|"Direct P2P (2PC Shares / Stage Handoff)"| W1["Stage N / Worker P1 (Persistent State)"]
    W1 --> API
```

---

## 3. Generalized `ExecutionGraph` IR (`crates/latent0-universal/src/ir.rs`)

| Topology Class | Stage Pattern | Persistent Worker State | Metered Execution Unit | Supported Security Modes (Current) |
| :--- | :--- | :--- | :--- | :--- |
| **Autoregressive LLM** | Embed → Transformer Layers → LM Head | Per-layer KV cache (FP32 or `Z_{2^64}` secret shares) | `TextToken`, `PrefillBlock` | `NativeLocal`, `PrivatePool`, `PkSealedMpc2P` |
| **Bidirectional Encoder (BERT / BGE)** | Embed → N Encoder Layers → `[CLS]` Pool | None (stateless per batch) | `EmbeddingBatch` | `NativeLocal`, `PrivatePool`, `PkSealedMpc2P` |
| **Vision-Language (Idefics3 / SmolVLM)** | SigLIP Patch Encoder → Pixel Shuffle → Llama Decoder | Decoder KV cache | `ImagePatchBlock`, `TextToken` | `NativeLocal`, `PrivatePool`, `PkSealedMpc2P` (decoder) |
| **Decision Model (Laya / ModernBERT)** | ModernBERT Encoder → 2-Layer Head → Calibrated Scorer + Act Head | Shared state encoding cache | `DecisionEvaluation` | `NativeLocal`, `PrivatePool`, `PkSealedMpc2P` (decision head) |
| **Image Diffusion (SD-Turbo)** | CLIP Text Encoder → Persistent UNet Loop → VAE Decoder | Persistent `[1, 4, H/8, W/8]` latent tensor | `DenoisingStep` | `NativeLocal`, `PrivatePool` |
| **Speech Recognition (Whisper)** | Mel Filterbank → Audio Encoder → Cross-Attn Text Decoder | Encoder features + Decoder KV cache | `AudioFrameBlock`, `TextToken` | `NativeLocal`, `PrivatePool` |
| **Text-to-Speech (MMS-TTS VITS)** | Relative-Pos Text Encoder → Neural-Spline Duration Predictor → Reverse Flows → HiFi-GAN | None (streaming chunkable) | `AudioFrameBlock` | `NativeLocal`, `PrivatePool` |
| **Music Generation (MusicGen)** | T5 Encoder → 24L 4-Codebook Causal Decoder → EnCodec 32 kHz | Cross-attn K/V + Self-attn KV cache | `AudioFrameBlock` | `NativeLocal`, `PrivatePool` |
| **Video Diffusion** | Text Encoder → Spatiotemporal Denoiser → Temporal VAE | Persistent 5D spatiotemporal latent | `VideoLatentBlock`, `DenoisingStep` | `NativeLocal`, `PrivatePool` |

---

## 4. Artifact Format v3 (`L0ART003`) Binary Layout

```text
[magic:          8 bytes  = "L0ART003"]
[header_len:     4 bytes  = u32 LE]
[header_json:    N bytes  = canonical JSON UniversalArtifactHeader]
[payload_len:    8 bytes  = u64 LE]
[payload_bytes:  M bytes  = compiled quantized/factored weights + spline tables]
[payload_sha256: 32 bytes = SHA-256(payload_bytes)]
[ed25519_sig:    64 bytes = Ed25519(SHA-256(magic || header_len || header_json || payload_sha256))]
```

Key header metadata:
- `artifact_id`, `model_id`, `model_family`, `source_license`
- `modalities_in`, `modalities_out`, `tasks`, `stage_index`, `total_stages`
- `supported_security_modes` and `hardware_targets` (`target_id`, `backend_kind`, `kernel_format`, `verified_on_host`)
- `preprocessing` (`required_for_modes`, `offline_bytes_per_unit_est`, `consumes_one_time_masks`)
- Optional `progressive_family` (`family_id`, `tier`, `parent_artifact_id`, `shared_weight_bytes`) for Phase 8 Q4 base + Q8 residual refinement sharing storage.
- Embedded `execution_graph` (`ExecutionGraph` IR v1) and tensor byte-range index.

---

## 5. Generalized Coordinator Permits & API-Boundary Media Storage

- **`GeneralizedExecutionPermit` (`crates/latent0-proto/src/execution_path.rs`)**:
  - Coordinator signs `(permit_id, session_id, model_id, security_mode, unit_kind, allowed_units_start..end, allowed_stage_transitions, MediaResourceLimits, expires_unix_ms)`.
  - Workers enforce every step/transition/resolution/frame/state-byte ceiling locally via `authorize_step(...)` with zero coordinator involvement during execution.
- **`EncryptedMediaStore` + `AsyncJobManager` (`crates/latent0-universal/src/media_jobs.rs`)**:
  - Private generated images, audio, and video are encrypted at rest inside the API boundary using per-tenant keys derived via `SHA-256("latent0-media-tenant-key-v1" || master_key || tenant_id)` with ChaCha20-Poly1305.
  - Downloads require an HMAC-SHA256 signed expiring URL token scoped to `(tenant_id, media_id, expires_unix_s)`. Cross-tenant and expired downloads are cryptographically rejected.
  - Async media jobs (`/v1/jobs`, `/v1/videos`) track `Queued → Running → Succeeded / Failed / Cancelled / Expired` with tenant-scoped access and cancellation.

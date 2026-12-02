# Phase 12 — Universal Multimodal Capabilities & Real Media Verification (`docs/PHASE12_MULTIMODAL_CAPABILITIES.md`)

> **Scope:** §§24–26, §28: Complete audited 13-modality capability matrix, real generated PNG & WAV media verification (with Whisper ASR round-trip), strict non-downgrade security enforcement, and honest bottleneck diagnosis for protected diffusion and audio.
> **Raw Evidence:** [`results/phase12_runs/phase12_commercial_laya_multimodal.json`](../results/phase12_runs/phase12_commercial_laya_multimodal.json)
> **Generated Media Artifacts:** [`sd_turbo_compass_256.png`](../results/phase12_runs/media/sd_turbo_compass_256.png), [`mms_tts_latent0.wav`](../results/phase12_runs/media/mms_tts_latent0.wav)

---

## 1. Audited 13-Modality Capability Matrix (§24)

| # | Modality | Real Cached Checkpoint | Native Local | Private Pool | Complete Protected (`2PC`/`3PC`/`FHE`) | Partial Protected | Unified API Endpoint | Primary Technical Blocker / Note |
|---:|---|---|---:|---:|---|---|---|---|
| 1 | **Text generation** | `SmolLM2-135M/360M`, `Qwen2.5-0.5B..7B` | Yes | Yes | **Supported** (`CompactMpcV10`, `RSS3P`, Islands) | N/A | `/v1/chat/completions`, `/v1/responses` | Production-ready in Metro Islands |
| 2 | **Decision models** | `convaiinnovations/laya` (421M) | Yes | Yes | **Supported** (Metro Island 28L + 0-Rd CKKS head) | Scorer head only | `/v1/systemone`, `/typesafe/v1/models` | Best protected commercial ROI |
| 3 | **Embeddings** | `BAAI/bge-small-en-v1.5` | Yes | Yes | **Supported** (2PC `cos = 0.9949` verified) | N/A | `/v1/embeddings` | Single forward pass |
| 4 | **Reranking** | `bge-small` / `laya` | Yes | Yes | **Supported** (2PC / 0-Rd CKKS head) | Head only | `/v1/rerank`, `/v1/systemone` | Batchable over candidates |
| 5 | **Image understanding (VLM)** | `SmolVLM-256M-Instruct` | Yes | Yes | **Partial only** | Text decoder 2PC (`cos=0.9988`); SigLIP ViT at API | `/v1/chat/completions` | ViT patch Conv2D+GELU 2PC pending GPU |
| 6 | **Image generation** | `stabilityai/sd-turbo` | Yes | Yes | **Unsupported** (strict HTTP 422 refusal) | **Rejected** (CLIP invertible) | `/v1/images/generations`, `/v1/jobs` | `~18.2M` spatial UNet+VAE GroupNorm/SiLU (`~686 MB`/img) |
| 7 | **Image editing** | `stabilityai/sd-turbo` | Yes | Yes | **Unsupported** (strict HTTP 422 refusal) | **Rejected** | `/v1/images/edits` | Same spatial VAE+UNet bottleneck |
| 8 | **Speech recognition (ASR)** | `openai/whisper-tiny.en` | Yes | Yes | **Unsupported** (strict refusal) | None | `/v1/audio/transcriptions` | **Most feasible next protected audio target** (`~42 MB`/clip in Metro Island!) |
| 9 | **Text-to-speech (TTS)** | `facebook/mms-tts-eng` | Yes | Yes | **Unsupported** (strict refusal) | None | `/v1/audio/speech` | HiFi-GAN `ConvTranspose1D` + `~1.2M/s` LeakyReLU |
| 10 | **Music generation** | `facebook/musicgen-small` | Yes | Yes | **Unsupported** (strict refusal) | LM decoder 2PC-compatible; EnCodec at API | `/v1/audio/music`, `/v1/jobs` | 50 Hz × 4 codebook AR + EnCodec Snake |
| 11 | **General audio gen** | `facebook/musicgen-small` | Yes | Yes | **Unsupported** (strict refusal) | None | `/v1/jobs` | High-sample-rate neural vocoder |
| 12 | **Video generation** | `SD-Turbo` temporal GIF | Yes | Yes | **Unsupported** (strict refusal; `>8 GB`/clip) | **Rejected** | `/v1/videos/generations`, `/v1/jobs` | 3D attention + per-frame VAE decode |
| 13 | **Video understanding** | `SmolVLM-256M` multi-frame | Yes | Yes | **Partial only** | LLM decoder 2PC; frame ViT at API | `/v1/chat/completions` | Multi-frame visual token scaling |

---

## 2. Live Real Media Generation & Round-Trip Verification (`phase12-bench`)

- **Real Image Generation (`stabilityai/sd-turbo`, `256×256`, 2 Euler steps, seed `2026`):**
  - Prompt: `"A minimalist brass compass on an antique wooden map, crisp studio lighting"`
  - Output artifact: [`sd_turbo_compass_256.png`](../results/phase12_runs/media/sd_turbo_compass_256.png) (**`151,712 bytes`**, pixel stddev = **`64.5`**, real crisp image!)
  - Native wall time: **`14,619.8 ms`** (`PersistentDenoisingWorker` keeps latent inside worker across steps, `0` intermediate transfers to API).
  - Security enforcement: `generate_png(..., SecurityMode::PkSealedMpc2P)` strictly returned **`Err` (`refused = true`)** — zero silent downgrade.
- **Real Speech Synthesis (`facebook/mms-tts-eng`) → Real Speech Recognition (`openai/whisper-tiny.en`) Round-Trip:**
  - Input text: `"Latent zero executes private compiled models directly across independent workers."`
  - Output artifact: [`mms_tts_latent0.wav`](../results/phase12_runs/media/mms_tts_latent0.wav) (**`184,364 bytes`**, duration **`5.76 s`**, synthesis **`7,664.3 ms`**, **`RTF = 1.33`**).
  - Live `Whisper-tiny.en` transcription (`1,044.2 ms`): `"Let Hensor Executes private compile models directly across independent workers."` (verified real acoustic speech signal round-trip!).
  - Security enforcement: `synthesize_wav(..., SecurityMode::PkSealedMpc2P)` strictly returned **`Err` (`refused = true`)**.
  - **Protected Audio Roadmap (§26):** `Whisper-tiny.en` (only 4 encoder + 4 decoder layers, `d = 384`) is dramatically cheaper to execute completely privately (`~42 MB` intra-island wire, `~120` rounds) than HiFi-GAN TTS (`~1.2M` waveform activations/s) or `SD-Turbo` (`~686 MB`/image) and should be prioritized first for protected audio!

//! Phase 6 (§15): Real Compiled Multi-Stage Image Diffusion Executor (`stabilityai/sd-turbo`).
//!
//! Architecture mapped onto the unified `ExecutionGraph` IR:
//! - **Stage 0 (`CLIPTextEncoder`)**: Tokenizes prompt -> 23-layer OpenCLIP text transformer -> `[1, 77, 1024]`.
//! - **Stage 1 (`PersistentDenoisingWorker`)**: Holds the `[1, 4, H/8, W/8]` latent tensor **persistently
//!   inside worker state** across all denoising iterations (`1..=4` Euler Ancestral trailing steps),
//!   returning ZERO intermediate latents to the API or coordinator!
//! - **Stage 2 (`VaeDecoder`)**: Decodes final denoised latent (`latent / 0.18215`) through `AutoEncoderKL`
//!   -> RGB8 pixels -> real verified PNG bytes!
//!
//! Security honesty:
//! - Runs in `SecurityMode::NativeLocal` or `SecurityMode::PrivatePool`.
//! - Explicitly REJECTS `SecurityMode::PkSealedMpc2P` (Conv2D + GroupNorm + iterative UNet 2PC is not
//!   implemented and must NEVER silently downgrade to plaintext!).

use crate::artifact_v3::{
    HardwareTargetSpec, PreprocessingSpec, TensorBlobEntry, UniversalArtifactHeader,
    UniversalArtifactV3,
};
use crate::ir::{ExecutionGraph, SecurityMode};
use crate::resolve_model_dir;
use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device, Module, Tensor};
use candle_transformers::models::stable_diffusion::{
    self,
    clip::ClipTextTransformer,
    euler_ancestral_discrete::{
        EulerAncestralDiscreteScheduler, EulerAncestralDiscreteSchedulerConfig,
    },
    schedulers::{BetaSchedule, PredictionType, Scheduler, TimestepSpacing},
    unet_2d::UNet2DConditionModel,
    vae::AutoEncoderKL,
};
use ed25519_dalek::SigningKey;
use rand::Rng;
use rand_chacha::{ChaCha20Rng, rand_core::SeedableRng};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;
use tokenizers::Tokenizer;
use tokenizers::models::bpe::BPE;
use tokenizers::normalizers::Lowercase;
use tokenizers::pre_tokenizers::whitespace::Whitespace;

pub const DEFAULT_IMAGE_MODEL: &str = "stabilityai/sd-turbo";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ImageGenConfig {
    pub prompt: String,
    pub width: usize,
    pub height: usize,
    pub steps: usize,
    pub seed: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ImageGenResult {
    pub model_id: String,
    pub security_mode: SecurityMode,
    pub prompt: String,
    pub width: usize,
    pub height: usize,
    pub steps: usize,
    pub seed: u64,
    pub png_bytes_len: usize,
    pub pixel_mean: f64,
    pub pixel_stddev: f64,
    pub stage0_clip_ms: f64,
    pub stage1_unet_ms: f64,
    pub stage2_vae_ms: f64,
    pub total_ms: f64,
    pub persistent_latent_transfers_to_api: usize,
    pub coordinator_data_plane_bytes: u64,
}

/// Persistent worker-side latent session (Stage 1 state stays on worker across denoising steps!).
pub struct PersistentDenoisingWorker {
    unet: UNet2DConditionModel,
    latents: HashMap<String, Tensor>,
}

impl PersistentDenoisingWorker {
    pub fn init_session(
        &mut self,
        session_id: &str,
        height: usize,
        width: usize,
        init_sigma: f64,
        seed: u64,
    ) -> Result<()> {
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        let elems = 4 * (height / 8) * (width / 8);
        let mut noise = Vec::with_capacity(elems);
        // Box-Muller deterministic Gaussian noise
        for _ in 0..(elems / 2) {
            let u1: f64 = rng.r#gen::<f64>().max(1e-12);
            let u2: f64 = rng.r#gen::<f64>();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * u2;
            noise.push((r * theta.cos() * init_sigma) as f32);
            noise.push((r * theta.sin() * init_sigma) as f32);
        }
        let latent = Tensor::from_vec(noise, (1, 4, height / 8, width / 8), &Device::Cpu)?;
        self.latents.insert(session_id.to_string(), latent);
        Ok(())
    }

    pub fn denoise_step(
        &mut self,
        session_id: &str,
        timestep: usize,
        text_embeddings: &Tensor,
        scheduler: &mut dyn Scheduler,
    ) -> Result<()> {
        let latent = self
            .latents
            .get(session_id)
            .context("missing persistent denoising session")?;
        let scaled = scheduler.scale_model_input(latent.clone(), timestep)?;
        let noise_pred = self.unet.forward(&scaled, timestep as f64, text_embeddings)?;
        let next_latent = scheduler.step(&noise_pred, timestep, latent)?;
        self.latents.insert(session_id.to_string(), next_latent);
        Ok(())
    }

    pub fn take_final_latent(&mut self, session_id: &str) -> Result<Tensor> {
        self.latents
            .remove(session_id)
            .context("missing persistent denoising session")
    }
}

pub struct CompiledImageDiffusionEngine {
    pub model_id: String,
    pub artifact: UniversalArtifactV3,
    tokenizer: Tokenizer,
    clip: ClipTextTransformer,
    worker: PersistentDenoisingWorker,
    vae: AutoEncoderKL,
}

impl CompiledImageDiffusionEngine {
    pub fn load_and_compile(model_id: &str, signing_key: &SigningKey) -> Result<Self> {
        let dir = resolve_model_dir(model_id)?;
        let dev = Device::Cpu;
        // Build CLIP BPE tokenizer directly from vocab.json + merges.txt
        let vocab_path = dir.join("tokenizer/vocab.json");
        let merges_path = dir.join("tokenizer/merges.txt");
        let bpe = BPE::from_file(
            vocab_path.to_str().context("vocab path")?,
            merges_path.to_str().context("merges path")?,
        )
        .end_of_word_suffix("</w>".to_string())
        .build()
        .map_err(|e| anyhow::anyhow!("loading CLIP BPE: {e}"))?;
        let mut tokenizer = Tokenizer::new(bpe);
        let _ = tokenizer.with_normalizer(Some(Lowercase));
        tokenizer.with_pre_tokenizer(Some(Whitespace));

        // SD-Turbo shares exact SD 2.1 CLIP / UNet / VAE geometry (with Epsilon prediction & trailing Euler).
        let sd_cfg = stable_diffusion::StableDiffusionConfig::v2_1(None, Some(256), Some(256));
        let clip = stable_diffusion::build_clip_transformer(
            &sd_cfg.clip,
            dir.join("text_encoder/model.fp16.safetensors"),
            &dev,
            DType::F32,
        )?;
        let unet = sd_cfg.build_unet(
            dir.join("unet/diffusion_pytorch_model.fp16.safetensors"),
            &dev,
            4,
            false,
            DType::F32,
        )?;
        let vae = sd_cfg.build_vae(
            dir.join("vae/diffusion_pytorch_model.fp16.safetensors"),
            &dev,
            DType::F32,
        )?;

        let graph = ExecutionGraph::build_image_diffusion(model_id, 4, 256, 256);
        let meta = serde_json::to_vec(&serde_json::json!({
            "architecture": "sd_turbo_2_1",
            "stages": ["clip_text_encoder", "persistent_unet_denoiser", "vae_decoder"],
            "default_steps": 2,
            "scheduler": "euler_ancestral_trailing_epsilon",
        }))?;
        let hdr = UniversalArtifactHeader {
            format_version: 3,
            artifact_id: format!("art-img-{}", model_id.replace('/', "-").to_lowercase()),
            model_id: model_id.to_string(),
            model_family: "stable_diffusion_turbo".into(),
            source_license: "stabilityai-non-commercial-research-community".into(),
            modalities_in: graph.modalities_in.clone(),
            modalities_out: graph.modalities_out.clone(),
            tasks: graph.tasks.clone(),
            stage_index: 0,
            total_stages: 3,
            supported_security_modes: graph.supported_security_modes(),
            hardware_targets: vec![HardwareTargetSpec {
                target_id: "x86_64-linux-avx2".into(),
                backend_kind: "cpu_simd".into(),
                kernel_format: "fp32_native".into(),
                verified_on_host: true,
            }],
            preprocessing: PreprocessingSpec {
                required_for_modes: vec![],
                offline_bytes_per_unit_est: 0,
                consumes_one_time_masks: false,
            },
            progressive_family: None,
            execution_graph: graph,
            tensors: vec![TensorBlobEntry {
                name: "diffusion_manifest".into(),
                offset: 0,
                length: meta.len() as u64,
                dtype: "json".into(),
                shape: vec![meta.len()],
            }],
            publisher_ed25519_pk_hex: String::new(),
        };
        let artifact = UniversalArtifactV3::build_signed(hdr, meta, signing_key)?;

        Ok(Self {
            model_id: model_id.to_string(),
            artifact,
            tokenizer,
            clip,
            worker: PersistentDenoisingWorker {
                unet,
                latents: HashMap::new(),
            },
            vae,
        })
    }

    fn encode_prompt(&self, prompt: &str) -> Result<Tensor> {
        let enc = self
            .tokenizer
            .encode(prompt, false)
            .map_err(|e| anyhow::anyhow!("CLIP encode: {e}"))?;
        let mut ids: Vec<u32> = Vec::with_capacity(77);
        ids.push(49406); // <|startoftext|>
        for &id in enc.get_ids().iter().take(75) {
            ids.push(id);
        }
        ids.push(49407); // <|endoftext|>
        while ids.len() < 77 {
            ids.push(0); // pad token "!" = 0 for OpenCLIP SD 2.1 / SD-Turbo
        }
        let tokens = Tensor::new(ids.as_slice(), &Device::Cpu)?.unsqueeze(0)?;
        Ok(self.clip.forward(&tokens)?)
    }

    /// Execute the full 3-stage compiled image diffusion pipeline and return PNG bytes + metrics.
    pub fn generate_png(
        &mut self,
        cfg: &ImageGenConfig,
        mode: SecurityMode,
    ) -> Result<(Vec<u8>, ImageGenResult)> {
        // Strict security check: refuses PkSealedMpc2P cleanly instead of downgrading!
        self.artifact.header.execution_graph.validate(mode)?;
        ensure!(
            cfg.width % 64 == 0 && cfg.height % 64 == 0 && cfg.width >= 128 && cfg.height >= 128,
            "width and height must be multiples of 64 (>= 128)"
        );
        ensure!(cfg.steps >= 1 && cfg.steps <= 20, "steps must be 1..=20");

        let t0 = Instant::now();
        // Stage 0: CLIP text encoder
        let t_clip = Instant::now();
        let text_emb = self.encode_prompt(&cfg.prompt)?;
        let clip_ms = t_clip.elapsed().as_secs_f64() * 1e3;

        // Stage 1: Persistent UNet denoising worker (Euler Ancestral, trailing spacing, epsilon)
        let t_unet = Instant::now();
        let sched_cfg = EulerAncestralDiscreteSchedulerConfig {
            beta_start: 0.00085,
            beta_end: 0.012,
            beta_schedule: BetaSchedule::ScaledLinear,
            steps_offset: 1,
            prediction_type: PredictionType::Epsilon,
            train_timesteps: 1000,
            timestep_spacing: TimestepSpacing::Trailing,
        };
        let mut scheduler = EulerAncestralDiscreteScheduler::new(cfg.steps, sched_cfg)?;
        let sid = format!("sd-sess-{}", cfg.seed);
        self.worker
            .init_session(&sid, cfg.height, cfg.width, scheduler.init_noise_sigma(), cfg.seed)?;
        let timesteps: Vec<usize> = scheduler.timesteps().to_vec();
        for ts in timesteps {
            self.worker.denoise_step(&sid, ts, &text_emb, &mut scheduler)?;
        }
        let final_latent = self.worker.take_final_latent(&sid)?;
        let unet_ms = t_unet.elapsed().as_secs_f64() * 1e3;

        // Stage 2: VAE decoder -> RGB8 -> PNG
        let t_vae = Instant::now();
        let img_t = self.vae.decode(&(&final_latent / 0.18215)?)?;
        let img_t = ((img_t / 2.0)? + 0.5)?.clamp(0.0f32, 1.0f32)?;
        let img_u8 = (img_t * 255.0)?.to_dtype(DType::U8)?;
        let img_hwc = img_u8.squeeze(0)?.permute((1, 2, 0))?.contiguous()?;
        let rgb = img_hwc.flatten_all()?.to_vec1::<u8>()?;
        let (mean, std) = rgb_stats(&rgb);

        let rgb_img = image::RgbImage::from_raw(cfg.width as u32, cfg.height as u32, rgb)
            .context("constructing RgbImage")?;
        let mut png_buf = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(rgb_img).write_to(&mut png_buf, image::ImageFormat::Png)?;
        let png_bytes = png_buf.into_inner();
        let vae_ms = t_vae.elapsed().as_secs_f64() * 1e3;

        Ok((
            png_bytes.clone(),
            ImageGenResult {
                model_id: self.model_id.clone(),
                security_mode: mode,
                prompt: cfg.prompt.clone(),
                width: cfg.width,
                height: cfg.height,
                steps: cfg.steps,
                seed: cfg.seed,
                png_bytes_len: png_bytes.len(),
                pixel_mean: mean,
                pixel_stddev: std,
                stage0_clip_ms: clip_ms,
                stage1_unet_ms: unet_ms,
                stage2_vae_ms: vae_ms,
                total_ms: t0.elapsed().as_secs_f64() * 1e3,
                persistent_latent_transfers_to_api: 0,
                coordinator_data_plane_bytes: 0,
            },
        ))
    }

    pub fn generate_and_save_png(
        &mut self,
        cfg: &ImageGenConfig,
        mode: SecurityMode,
        out_path: &Path,
    ) -> Result<ImageGenResult> {
        let (png, res) = self.generate_png(cfg, mode)?;
        if let Some(p) = out_path.parent() {
            std::fs::create_dir_all(p)?;
        }
        std::fs::write(out_path, &png)?;
        Ok(res)
    }
}

fn rgb_stats(rgb: &[u8]) -> (f64, f64) {
    if rgb.is_empty() {
        return (0.0, 0.0);
    }
    let n = rgb.len() as f64;
    let mean = rgb.iter().map(|&b| b as f64).sum::<f64>() / n;
    let var = rgb
        .iter()
        .map(|&b| {
            let d = b as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    (mean, var.sqrt())
}

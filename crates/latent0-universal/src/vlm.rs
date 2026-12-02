//! Phase 6 (§14): Real Compiled Vision-Language Model Executor (`HuggingFaceTB/SmolVLM-256M-Instruct`).
//!
//! Architecture:
//! - Stage 0 (Trusted API boundary): SigLIP vision tower (`VisionEncoder`) + Idefics3 pixel-shuffle
//!   modality connector (`64` visual patch embeddings `[64, 576]`).
//! - Stage 1 (Autoregressive decoder): 30-layer SmolLM2-style Llama text decoder (`hidden=576`,
//!   `9` heads, `3` KV heads, `intermediate=1536`).
//!
//! Supports BOTH:
//! - `SecurityMode::NativeLocal`: full FP32 visual encoding + autoregressive generation.
//! - `SecurityMode::PkSealedMpc2P`: visual patch embeddings + text token embeddings are split into
//!   additive `Z_{2^64}` secret shares across Worker P0 & Worker P1 and executed through the Phase 4/5
//!   2PC MPC compiled shard (`CompiledShard`), so workers NEVER see the image or prompt!

use crate::artifact_v3::{
    HardwareTargetSpec, PreprocessingSpec, TensorBlobEntry, UniversalArtifactHeader,
    UniversalArtifactV3,
};
use crate::ir::{ExecutionGraph, SecurityMode};
use anyhow::{Context, Result, ensure};
use candle_core::Tensor;
use ed25519_dalek::SigningKey;
use latent0::model::{KvCache, PublicModel, load_public_model};
use latent0::vision::{VisionEncoder, image_prompt_tokens};
use latent0_pkshard::artifact::{CompiledShard, compile_model_to_shards};
use latent0_pkshard::mpc2p::{
    PartyPreprocess, ProtectedKvCache, mpc_execute_shard_step, reconstruct_f64,
};
use latent0_pkshard::p2p::MemPeerChannel;
use latent0_pkshard::quant::{QuantFormat, f64_to_z64};
use rand::RngCore;
use rand_chacha::{ChaCha20Rng, rand_core::SeedableRng};
use serde::{Deserialize, Serialize};
use std::sync::atomic::Ordering;
use std::time::Instant;

pub const DEFAULT_VLM_MODEL: &str = "HuggingFaceTB/SmolVLM-256M-Instruct";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VlmRunResult {
    pub model_id: String,
    pub security_mode: SecurityMode,
    pub prompt: String,
    pub image_width: u32,
    pub image_height: u32,
    pub visual_tokens: usize,
    pub total_prompt_tokens: usize,
    pub generated_text: String,
    pub generated_token_ids: Vec<u32>,
    pub vision_encode_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
    pub mpc_rounds: u64,
    pub mpc_wire_bytes: u64,
    pub coordinator_data_plane_bytes: u64,
    pub first_token_cosine_vs_native: Option<f64>,
}

pub struct CompiledVlmEngine {
    pub model_id: String,
    pub model: PublicModel,
    pub vision: VisionEncoder,
    pub artifact: UniversalArtifactV3,
}

impl CompiledVlmEngine {
    pub fn load_and_compile(model_id: &str, signing_key: &SigningKey) -> Result<Self> {
        let model = load_public_model(model_id)
            .with_context(|| format!("loading VLM model '{model_id}'"))?;
        let vcfg = model
            .transformer
            .cfg
            .vlm
            .clone()
            .context("model config does not contain Idefics3 vision_config")?;

        let dir = crate::resolve_model_dir(model_id)?;
        let cfg_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
        let st = unsafe {
            candle_core::safetensors::MmapedSafetensors::new(dir.join("model.safetensors"))?
        };
        let vision = VisionEncoder::load(&st, vcfg.clone())?;

        let graph = ExecutionGraph::import_hf_config(model_id, &cfg_json)?;
        let meta = serde_json::to_vec(&serde_json::json!({
            "vision_hidden": vcfg.hidden,
            "vision_layers": vcfg.layers,
            "image_tokens": vcfg.image_tokens(),
            "text_hidden": model.transformer.cfg.hidden_size,
            "text_layers": model.transformer.cfg.num_hidden_layers,
        }))?;
        let hdr = UniversalArtifactHeader {
            format_version: 3,
            artifact_id: format!("art-vlm-{}", model_id.replace('/', "-").to_lowercase()),
            model_id: model_id.to_string(),
            model_family: "idefics3_smolvlm".into(),
            source_license: "apache-2.0".into(),
            modalities_in: graph.modalities_in.clone(),
            modalities_out: graph.modalities_out.clone(),
            tasks: graph.tasks.clone(),
            stage_index: 0,
            total_stages: 2,
            supported_security_modes: graph.supported_security_modes(),
            hardware_targets: vec![HardwareTargetSpec {
                target_id: "x86_64-linux-avx2".into(),
                backend_kind: "cpu_simd".into(),
                kernel_format: "q8_row_z64".into(),
                verified_on_host: true,
            }],
            preprocessing: PreprocessingSpec {
                required_for_modes: vec![SecurityMode::PkSealedMpc2P],
                offline_bytes_per_unit_est: 6 * 1024 * 1024,
                consumes_one_time_masks: true,
            },
            progressive_family: None,
            execution_graph: graph,
            tensors: vec![TensorBlobEntry {
                name: "vlm_manifest".into(),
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
            model,
            vision,
            artifact,
        })
    }

    pub fn prepare_multimodal_embeddings(
        &self,
        image_bytes: &[u8],
        question: &str,
    ) -> Result<(Tensor, Vec<u32>, u32, u32, f64)> {
        let img = image::load_from_memory(image_bytes).context("decoding VLM input image")?;
        let (w, h) = (img.width(), img.height());
        let t_vis = Instant::now();
        let vis_embs = self.vision.embed_image_bytes(image_bytes)?;
        let vis_ms = t_vis.elapsed().as_secs_f64() * 1e3;

        let img_prompt = image_prompt_tokens(&self.vision.cfg);
        let full_prompt =
            format!("<|im_start|>User:{img_prompt}{question}<end_of_utterance>\nAssistant:");
        let enc = self
            .model
            .tokenizer
            .encode(full_prompt.as_str(), false)
            .map_err(|e| anyhow::anyhow!("vlm tokenize: {e}"))?;
        let ids: Vec<u32> = enc.get_ids().to_vec();
        let img_tok_id = self.vision.cfg.image_token_id;
        let num_img_slots = ids.iter().filter(|&&id| id == img_tok_id).count();
        ensure!(
            num_img_slots == self.vision.cfg.image_tokens(),
            "expected {} <image> tokens, found {}",
            self.vision.cfg.image_tokens(),
            num_img_slots
        );

        let combined = self.model.embed_ids_with_image(&ids, Some(&vis_embs))?;
        Ok((combined, ids, w, h, vis_ms))
    }

    pub fn answer_native(
        &self,
        image_bytes: &[u8],
        question: &str,
        max_new_tokens: usize,
    ) -> Result<(VlmRunResult, Vec<f32>)> {
        self.artifact
            .header
            .execution_graph
            .validate(SecurityMode::NativeLocal)?;
        let t0 = Instant::now();
        let (embs, ids, w, h, vis_ms) =
            self.prepare_multimodal_embeddings(image_bytes, question)?;
        let prompt_len = ids.len();

        let t_dec = Instant::now();
        let mut cache = KvCache::new(self.model.transformer.cfg.num_hidden_layers);
        let mut gen_ids = Vec::with_capacity(max_new_tokens);
        let mut first_logits = Vec::new();
        let mut cur_in = embs;
        for step in 0..max_new_tokens {
            let resid = self.model.transformer.forward_cached(&cur_in, &mut cache)?;
            let last = resid.get(resid.dim(0)? - 1)?.unsqueeze(0)?;
            let logits = self
                .model
                .logits_from_hidden(&last)?
                .squeeze(0)?
                .to_vec1::<f32>()?;
            if step == 0 {
                first_logits = logits.clone();
            }
            let next_id = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i as u32)
                .unwrap_or(2);
            if next_id == 2 || next_id == 49279 {
                break;
            }
            gen_ids.push(next_id);
            cur_in = self.model.embed_ids(&[next_id])?;
        }
        let dec_ms = t_dec.elapsed().as_secs_f64() * 1e3;
        let generated_text = self
            .model
            .tokenizer
            .decode(&gen_ids, true)
            .map_err(|e| anyhow::anyhow!("vlm decode: {e}"))?;

        Ok((
            VlmRunResult {
                model_id: self.model_id.clone(),
                security_mode: SecurityMode::NativeLocal,
                prompt: question.to_string(),
                image_width: w,
                image_height: h,
                visual_tokens: self.vision.cfg.image_tokens(),
                total_prompt_tokens: prompt_len,
                generated_text: generated_text.trim().to_string(),
                generated_token_ids: gen_ids,
                vision_encode_ms: vis_ms,
                decode_ms: dec_ms,
                total_ms: t0.elapsed().as_secs_f64() * 1e3,
                mpc_rounds: 0,
                mpc_wire_bytes: 0,
                coordinator_data_plane_bytes: 0,
                first_token_cosine_vs_native: Some(1.0),
            },
            first_logits,
        ))
    }

    /// Protected 2PC MPC execution of SmolVLM-256M over secret-shared visual + text embeddings!
    pub fn answer_mpc2p(
        &self,
        image_bytes: &[u8],
        question: &str,
        max_new_tokens: usize,
        signing_key: &SigningKey,
    ) -> Result<(VlmRunResult, Vec<f32>)> {
        self.artifact
            .header
            .execution_graph
            .validate(SecurityMode::PkSealedMpc2P)?;
        let t0 = Instant::now();
        let (embs, ids, w, h, vis_ms) =
            self.prepare_multimodal_embeddings(image_bytes, question)?;
        let prompt_len = ids.len();
        let d = self.model.transformer.cfg.hidden_size;

        let shard_dir = std::env::temp_dir().join("l0_smolvlm_mpc_shard");
        let manifest = compile_model_to_shards(
            &self.model_id,
            1,
            QuantFormat::Q8RowZ64,
            &shard_dir,
            signing_key,
        )?;
        let shard = CompiledShard::load_verified(
            &shard_dir.join(&manifest.shards[0].file_path),
            Some(signing_key.verifying_key().as_bytes()),
        )?;

        let t_dec = Instant::now();
        let mut rng = ChaCha20Rng::seed_from_u64(0x5A01_0001);
        let (mut ch0, mut ch1) = MemPeerChannel::pair();
        let (mut prep0, mut prep1, _dealer) = PartyPreprocess::pair_from_dealer([0x55u8; 32]);
        let arch = &shard.header.model_arch;
        let mut kv0 =
            ProtectedKvCache::new(shard.layers.len(), arch.num_key_value_heads, arch.head_dim);
        let mut kv1 =
            ProtectedKvCache::new(shard.layers.len(), arch.num_key_value_heads, arch.head_dim);

        let mut all_rows: Vec<Vec<f32>> = Vec::with_capacity(prompt_len);
        for pos in 0..prompt_len {
            all_rows.push(embs.get(pos)?.to_vec1::<f32>()?);
        }

        let mut first_logits = Vec::new();
        let mut last_logits = Vec::new();
        for (pos, row) in all_rows.iter().enumerate() {
            let compute_logits = pos + 1 == prompt_len;
            let mut s0 = vec![0u64; d];
            let mut s1 = vec![0u64; d];
            for j in 0..d {
                let v = f64_to_z64(row[j] as f64);
                let r = rng.next_u64();
                s0[j] = r;
                s1[j] = v.wrapping_sub(r);
            }
            let (o0, o1) = std::thread::scope(|sc| -> Result<(Vec<u64>, Vec<u64>)> {
                let kv0_r = &mut kv0;
                let kv1_r = &mut kv1;
                let p0_r = &mut prep0;
                let p1_r = &mut prep1;
                let c0_r = &mut ch0;
                let c1_r = &mut ch1;
                let h0 = sc.spawn(|| {
                    mpc_execute_shard_step(
                        0,
                        &shard,
                        None,
                        Some(&s0),
                        pos,
                        compute_logits,
                        kv0_r,
                        p0_r,
                        c0_r,
                    )
                });
                let h1 = sc.spawn(|| {
                    mpc_execute_shard_step(
                        1,
                        &shard,
                        None,
                        Some(&s1),
                        pos,
                        compute_logits,
                        kv1_r,
                        p1_r,
                        c1_r,
                    )
                });
                Ok((h0.join().expect("p0")?, h1.join().expect("p1")?))
            })?;
            if compute_logits {
                last_logits = reconstruct_f64(&o0, &o1)
                    .into_iter()
                    .map(|v| v as f32)
                    .collect();
            }
        }

        let mut gen_ids = Vec::with_capacity(max_new_tokens);
        for step in 0..max_new_tokens {
            if step == 0 {
                first_logits = last_logits.clone();
            }
            let next_id = last_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i as u32)
                .unwrap_or(2);
            if next_id == 2 || next_id == 49279 {
                break;
            }
            gen_ids.push(next_id);
            if step + 1 < max_new_tokens {
                let pos = prompt_len + step;
                let row = self.model.embed_ids(&[next_id])?.squeeze(0)?.to_vec1::<f32>()?;
                let mut s0 = vec![0u64; d];
                let mut s1 = vec![0u64; d];
                for j in 0..d {
                    let v = f64_to_z64(row[j] as f64);
                    let r = rng.next_u64();
                    s0[j] = r;
                    s1[j] = v.wrapping_sub(r);
                }
                let (o0, o1) = std::thread::scope(|sc| -> Result<(Vec<u64>, Vec<u64>)> {
                    let kv0_r = &mut kv0;
                    let kv1_r = &mut kv1;
                    let p0_r = &mut prep0;
                    let p1_r = &mut prep1;
                    let c0_r = &mut ch0;
                    let c1_r = &mut ch1;
                    let h0 = sc.spawn(|| {
                        mpc_execute_shard_step(
                            0,
                            &shard,
                            None,
                            Some(&s0),
                            pos,
                            true,
                            kv0_r,
                            p0_r,
                            c0_r,
                        )
                    });
                    let h1 = sc.spawn(|| {
                        mpc_execute_shard_step(
                            1,
                            &shard,
                            None,
                            Some(&s1),
                            pos,
                            true,
                            kv1_r,
                            p1_r,
                            c1_r,
                        )
                    });
                    Ok((h0.join().expect("p0")?, h1.join().expect("p1")?))
                })?;
                last_logits = reconstruct_f64(&o0, &o1)
                    .into_iter()
                    .map(|v| v as f32)
                    .collect();
            }
        }
        let dec_ms = t_dec.elapsed().as_secs_f64() * 1e3;
        let generated_text = self
            .model
            .tokenizer
            .decode(&gen_ids, true)
            .map_err(|e| anyhow::anyhow!("vlm decode: {e}"))?;

        let rounds = ch0.metrics.mpc_rounds.load(Ordering::Relaxed);
        let wire = ch0.metrics.bytes_sent.load(Ordering::Relaxed)
            + ch1.metrics.bytes_sent.load(Ordering::Relaxed);

        Ok((
            VlmRunResult {
                model_id: self.model_id.clone(),
                security_mode: SecurityMode::PkSealedMpc2P,
                prompt: question.to_string(),
                image_width: w,
                image_height: h,
                visual_tokens: self.vision.cfg.image_tokens(),
                total_prompt_tokens: prompt_len,
                generated_text: generated_text.trim().to_string(),
                generated_token_ids: gen_ids,
                vision_encode_ms: vis_ms,
                decode_ms: dec_ms,
                total_ms: t0.elapsed().as_secs_f64() * 1e3,
                mpc_rounds: rounds,
                mpc_wire_bytes: wire,
                coordinator_data_plane_bytes: 0,
                first_token_cosine_vs_native: None,
            },
            first_logits,
        ))
    }
}

pub fn make_test_vlm_png() -> Result<Vec<u8>> {
    let mut img = image::RgbImage::new(256, 256);
    for (x, y, px) in img.enumerate_pixels_mut() {
        let dx = x as f32 - 128.0;
        let dy = y as f32 - 128.0;
        if dx * dx + dy * dy <= 70.0 * 70.0 {
            *px = image::Rgb([235, 35, 35]);
        } else {
            *px = image::Rgb([240, 245, 255]);
        }
    }
    let mut buf = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(img).write_to(&mut buf, image::ImageFormat::Png)?;
    Ok(buf.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smolvlm_256m_answers_real_image_native() {
        let sk = SigningKey::from_bytes(&[0x42u8; 32]);
        let eng = CompiledVlmEngine::load_and_compile(DEFAULT_VLM_MODEL, &sk).unwrap();
        let png = make_test_vlm_png().unwrap();
        let (res, _logits) = eng
            .answer_native(&png, "What shape and color do you see in this image?", 12)
            .unwrap();
        eprintln!(
            "[SmolVLM Native] vis={:.1}ms dec={:.1}ms answer={:?}",
            res.vision_encode_ms, res.decode_ms, res.generated_text
        );
        assert!(!res.generated_text.is_empty());
        assert_eq!(res.visual_tokens, 64);
        assert_eq!(res.coordinator_data_plane_bytes, 0);
    }
}

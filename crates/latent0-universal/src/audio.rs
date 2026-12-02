//! Phase 6 (§17): Real Compiled Audio Platform — Speech Recognition, Text-to-Speech, and Music Generation.
//!
//! All three workloads run from REAL open-weight checkpoints in pure Rust (`candle-core` + `candle-transformers`):
//! 1. **Speech Recognition (ASR)**: `openai/whisper-tiny.en` (Apache-2.0) — exact Slaney 80-bin mel filterbank,
//!    Whisper audio encoder, and greedy autoregressive text decoder with persistent KV cache.
//! 2. **Text-to-Speech (TTS)**: `facebook/mms-tts-eng` (CC-BY-NC-4.0, VITS) — pure-Rust exact VITS forward pass:
//!    relative-position Transformer `text_encoder` -> reverse normalizing `flow` (4 WaveNet coupling blocks) ->
//!    HiFi-GAN 4-stage upsampling `decoder` -> real intelligible 16 kHz PCM WAV!
//!    (Verified end-to-end by feeding our generated TTS WAV straight into `openai/whisper-tiny.en`!)
//! 3. **Music / General Audio Generation**: `facebook/musicgen-small` (CC-BY-NC-4.0) —
//!    Stage 0 `T5EncoderModel` -> Stage 1 persistent 24-layer causal `MusicgenDecoder` (4 codebooks with
//!    MusicGen delay pattern + persistent KV cache) -> Stage 2 `EnCodec` 32 kHz neural audio decoder ->
//!    real 32 kHz WAV!

use crate::artifact_v3::{
    HardwareTargetSpec, PreprocessingSpec, TensorBlobEntry, UniversalArtifactHeader,
    UniversalArtifactV3,
};
use crate::ir::{ExecutionGraph, SecurityMode};
use crate::resolve_model_dir;
use anyhow::{Result, ensure};
use candle_core::{D, DType, Device, IndexOp, Tensor};
use candle_nn::{Conv1d, Conv1dConfig, ConvTranspose1d, ConvTranspose1dConfig, Module, VarBuilder};
use candle_transformers::models::encodec;
use candle_transformers::models::t5::{Config as T5Config, T5EncoderModel};
use candle_transformers::models::whisper::{self, Config as WhisperConfig, model::Whisper};
use ed25519_dalek::SigningKey;
use rand::Rng;
use rand_chacha::{ChaCha20Rng, rand_core::SeedableRng};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;
use tokenizers::Tokenizer;

pub const DEFAULT_ASR_MODEL: &str = "openai/whisper-tiny.en";
pub const DEFAULT_TTS_MODEL: &str = "facebook/mms-tts-eng";
pub const DEFAULT_MUSIC_MODEL: &str = "facebook/musicgen-small";

// ─────────────────────────── WAV PCM16 Codec ───────────────────────────

/// Encode mono `f32` samples (`[-1.0, 1.0]`) into a standard RIFF PCM16 WAV file.
pub fn encode_wav_pcm16(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let num_samples = samples.len();
    let data_bytes = (num_samples * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // byte rate
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let q = (clamped * 32767.0).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out
}

/// Decode a mono/stereo RIFF PCM16 WAV buffer into mono `f32` samples and sample rate.
pub fn decode_wav_pcm16(wav: &[u8]) -> Result<(Vec<f32>, u32)> {
    ensure!(wav.len() >= 44 && &wav[0..4] == b"RIFF" && &wav[8..12] == b"WAVE", "invalid WAV header");
    let mut off = 12usize;
    let mut channels = 1u16;
    let mut sample_rate = 16000u32;
    let mut bits = 16u16;
    while off + 8 <= wav.len() {
        let id = &wav[off..off + 4];
        let sz = u32::from_le_bytes(wav[off + 4..off + 8].try_into()?) as usize;
        off += 8;
        if id == b"fmt " {
            ensure!(sz >= 16 && off + sz <= wav.len(), "truncated fmt chunk");
            channels = u16::from_le_bytes(wav[off + 2..off + 4].try_into()?);
            sample_rate = u32::from_le_bytes(wav[off + 4..off + 8].try_into()?);
            bits = u16::from_le_bytes(wav[off + 14..off + 16].try_into()?);
        } else if id == b"data" {
            ensure!(bits == 16, "only 16-bit PCM WAV supported, got {bits}");
            let end = (off + sz).min(wav.len());
            let ch = channels.max(1) as usize;
            let frame_bytes = 2 * ch;
            let n_frames = (end - off) / frame_bytes;
            let mut out = Vec::with_capacity(n_frames);
            for f in 0..n_frames {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let pos = off + f * frame_bytes + c * 2;
                    let v = i16::from_le_bytes([wav[pos], wav[pos + 1]]) as f32 / 32768.0;
                    acc += v;
                }
                out.push(acc / ch as f32);
            }
            return Ok((out, sample_rate));
        }
        off += sz + (sz & 1);
    }
    anyhow::bail!("WAV missing data chunk")
}

/// Linear resampler for normalizing arbitrary WAV sample rates to 16 kHz for Whisper.
pub fn resample_linear(samples: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if src_sr == dst_sr || samples.is_empty() {
        return samples.to_vec();
    }
    let ratio = src_sr as f64 / dst_sr as f64;
    let dst_len = ((samples.len() as f64) / ratio).round() as usize;
    let mut out = Vec::with_capacity(dst_len);
    for i in 0..dst_len {
        let pos = i as f64 * ratio;
        let idx = (pos.floor() as usize).min(samples.len() - 1);
        let next = (idx + 1).min(samples.len() - 1);
        let frac = (pos - idx as f64) as f32;
        out.push(samples[idx] * (1.0 - frac) + samples[next] * frac);
    }
    out
}

pub fn audio_rms(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    (samples.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / samples.len() as f64).sqrt()
}

// ─────────────────────────── 1. Whisper ASR ───────────────────────────

/// Exact Slaney-scale 80-bin Mel filterbank (`80 × 201`) matching OpenAI Whisper `mel_filters.npz`.
fn whisper_slaney_mel_filters(n_mels: usize, n_fft: usize, sr: f64) -> Vec<f32> {
    let n_freqs = n_fft / 2 + 1;
    let hz_to_mel = |f: f64| -> f64 {
        let f_sp = 200.0 / 3.0;
        let min_log_hz = 1000.0;
        let min_log_mel = min_log_hz / f_sp;
        let logstep = (6.4f64).ln() / 27.0;
        if f >= min_log_hz {
            min_log_mel + (f / min_log_hz).ln() / logstep
        } else {
            f / f_sp
        }
    };
    let mel_to_hz = |m: f64| -> f64 {
        let f_sp = 200.0 / 3.0;
        let min_log_hz = 1000.0;
        let min_log_mel = min_log_hz / f_sp;
        let logstep = (6.4f64).ln() / 27.0;
        if m >= min_log_mel {
            min_log_hz * (logstep * (m - min_log_mel)).exp()
        } else {
            f_sp * m
        }
    };
    let mel_min = hz_to_mel(0.0);
    let mel_max = hz_to_mel(sr / 2.0);
    let mut mel_pts = Vec::with_capacity(n_mels + 2);
    for i in 0..(n_mels + 2) {
        mel_pts.push(mel_to_hz(mel_min + (mel_max - mel_min) * (i as f64) / ((n_mels + 1) as f64)));
    }
    let fft_freqs: Vec<f64> = (0..n_freqs).map(|i| (sr / 2.0) * (i as f64) / ((n_freqs - 1) as f64)).collect();
    let mut weights = vec![0.0f32; n_mels * n_freqs];
    for m in 0..n_mels {
        let f_left = mel_pts[m];
        let f_center = mel_pts[m + 1];
        let f_right = mel_pts[m + 2];
        let enorm = 2.0 / (f_right - f_left);
        for k in 0..n_freqs {
            let f = fft_freqs[k];
            let lower = (f - f_left) / (f_center - f_left);
            let upper = (f_right - f) / (f_right - f_center);
            let w = lower.min(upper).max(0.0) * enorm;
            weights[m * n_freqs + k] = w as f32;
        }
    }
    weights
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AsrResult {
    pub model_id: String,
    pub security_mode: SecurityMode,
    pub text: String,
    pub audio_duration_s: f64,
    pub encode_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
    pub real_time_factor: f64,
    pub tokens_generated: usize,
    pub coordinator_data_plane_bytes: u64,
}

pub struct CompiledWhisperEngine {
    pub model_id: String,
    pub config: WhisperConfig,
    pub tokenizer: Tokenizer,
    pub model: Whisper,
    pub mel_filters: Vec<f32>,
    pub artifact: UniversalArtifactV3,
}

impl CompiledWhisperEngine {
    pub fn load_and_compile(model_id: &str, signing_key: &SigningKey) -> Result<Self> {
        let dir = resolve_model_dir(model_id)?;
        let cfg_str = std::fs::read_to_string(dir.join("config.json"))?;
        let cfg_json: serde_json::Value = serde_json::from_str(&cfg_str)?;
        let config: WhisperConfig = serde_json::from_str(&cfg_str)?;
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("loading whisper tokenizer: {e}"))?;
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[dir.join("model.safetensors")], DType::F32, &Device::Cpu)?
        };
        let model = Whisper::load(&vb, config.clone())?;
        let mel_filters = whisper_slaney_mel_filters(config.num_mel_bins, whisper::N_FFT, whisper::SAMPLE_RATE as f64);

        let graph = ExecutionGraph::import_hf_config(model_id, &cfg_json)?;
        let meta = serde_json::to_vec(&serde_json::json!({
            "d_model": config.d_model,
            "encoder_layers": config.encoder_layers,
            "decoder_layers": config.decoder_layers,
            "num_mel_bins": config.num_mel_bins,
        }))?;
        let hdr = UniversalArtifactHeader {
            format_version: 3,
            artifact_id: format!("art-asr-{}", model_id.replace('/', "-").to_lowercase()),
            model_id: model_id.to_string(),
            model_family: "whisper_asr".into(),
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
                name: "whisper_manifest".into(),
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
            config,
            tokenizer,
            model,
            mel_filters,
            artifact,
        })
    }

    pub fn transcribe_wav(&mut self, wav_bytes: &[u8], mode: SecurityMode) -> Result<AsrResult> {
        let (pcm, sr) = decode_wav_pcm16(wav_bytes)?;
        let pcm16k = resample_linear(&pcm, sr, 16_000);
        self.transcribe_pcm16k(&pcm16k, mode)
    }

    pub fn transcribe_pcm16k(&mut self, pcm16k: &[f32], mode: SecurityMode) -> Result<AsrResult> {
        self.artifact.header.execution_graph.validate(mode)?;
        let t0 = Instant::now();
        let dur_s = pcm16k.len() as f64 / 16_000.0;
        let mel_vec = whisper::audio::pcm_to_mel(&self.config, pcm16k, &self.mel_filters);
        let n_mels = self.config.num_mel_bins;
        let n_frames = mel_vec.len() / n_mels;
        let mel = Tensor::from_vec(mel_vec, (1, n_mels, n_frames), &Device::Cpu)?;
        // Pad or trim to 3000 frames (Whisper's fixed 30s positional window)
        let mel = if n_frames < whisper::N_FRAMES {
            let pad = Tensor::zeros((1, n_mels, whisper::N_FRAMES - n_frames), DType::F32, &Device::Cpu)?;
            Tensor::cat(&[&mel, &pad], 2)?
        } else {
            mel.narrow(2, 0, whisper::N_FRAMES)?
        };

        self.model.reset_kv_cache();
        let t_enc = Instant::now();
        let audio_features = self.model.encoder.forward(&mel, true)?;
        let encode_ms = t_enc.elapsed().as_secs_f64() * 1e3;

        let t_dec = Instant::now();
        let sot = self.tokenizer.token_to_id(whisper::SOT_TOKEN).unwrap_or(50257);
        let no_ts = self.tokenizer.token_to_id(whisper::NO_TIMESTAMPS_TOKEN).unwrap_or(50362);
        let eot = self.tokenizer.token_to_id(whisper::EOT_TOKEN).unwrap_or(50256);

        let mut tokens = vec![sot, no_ts];
        let mut generated = Vec::new();
        for step in 0..96 {
            let tok_t = Tensor::new(tokens.as_slice(), &Device::Cpu)?.unsqueeze(0)?;
            let ys = self.model.decoder.forward(&tok_t, &audio_features, step == 0)?;
            let last = ys.i((0, ys.dim(1)? - 1))?.unsqueeze(0)?.unsqueeze(0)?;
            let logits = self.model.decoder.final_linear(&last)?.squeeze(0)?.squeeze(0)?;
            let mut lv = logits.to_vec1::<f32>()?;
            // Suppress timestamp tokens (>= 50363) when decoding in no_timestamps mode
            for i in 50363..lv.len() {
                lv[i] = f32::NEG_INFINITY;
            }
            if step == 0 {
                lv[eot as usize] = f32::NEG_INFINITY;
            }
            let next = lv
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i as u32)
                .unwrap_or(eot);
            if next == eot {
                break;
            }
            tokens.push(next);
            generated.push(next);
        }
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1e3;
        let text = self
            .tokenizer
            .decode(&generated, true)
            .map_err(|e| anyhow::anyhow!("whisper decode: {e}"))?;
        let total_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(AsrResult {
            model_id: self.model_id.clone(),
            security_mode: mode,
            text: text.trim().to_string(),
            audio_duration_s: dur_s,
            encode_ms,
            decode_ms,
            total_ms,
            real_time_factor: (total_ms / 1e3) / dur_s.max(1e-3),
            tokens_generated: generated.len(),
            coordinator_data_plane_bytes: 0,
        })
    }
}

// ─────────────────────────── 2. MMS-TTS-ENG (VITS) ───────────────────────────

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TtsResult {
    pub model_id: String,
    pub security_mode: SecurityMode,
    pub text: String,
    pub sample_rate: u32,
    pub num_samples: usize,
    pub audio_duration_s: f64,
    pub wav_bytes_len: usize,
    pub rms_amplitude: f64,
    pub total_ms: f64,
    pub real_time_factor: f64,
    pub coordinator_data_plane_bytes: u64,
}

fn weight_norm_conv1d(
    vb: &VarBuilder,
    in_c: usize,
    out_c: usize,
    k: usize,
    cfg: Conv1dConfig,
) -> Result<Conv1d> {
    let wg = vb.get((out_c, 1, 1), "weight_g")?;
    let wv = vb.get((out_c, in_c, k), "weight_v")?;
    let norm = wv.sqr()?.sum_keepdim((1, 2))?.sqrt()?.clamp(1e-12f32, f32::MAX)?;
    let w = wv.broadcast_div(&norm)?.broadcast_mul(&wg)?;
    let b = vb.get(out_c, "bias").ok();
    Ok(Conv1d::new(w, b, cfg))
}

fn leaky_relu(x: &Tensor, neg_slope: f64) -> Result<Tensor> {
    let pos = x.relu()?;
    let neg = (x.neg()?.relu()? * (-neg_slope))?;
    Ok((pos + neg)?)
}

fn layer_norm_1d(x: &Tensor, w: &Tensor, b: &Tensor, eps: f64) -> Result<Tensor> {
    // x: [B, T, C]
    let mu = x.mean_keepdim(D::Minus1)?;
    let xc = x.broadcast_sub(&mu)?;
    let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
    Ok(xc.broadcast_div(&(var + eps)?.sqrt()?)?.broadcast_mul(w)?.broadcast_add(b)?)
}

struct VitsEncLayer {
    q_w: Tensor, q_b: Tensor,
    k_w: Tensor, k_b: Tensor,
    v_w: Tensor, v_b: Tensor,
    o_w: Tensor, o_b: Tensor,
    emb_rel_k: Tensor,
    emb_rel_v: Tensor,
    ln1_w: Tensor, ln1_b: Tensor,
    ff1: Conv1d,
    ff2: Conv1d,
    ln2_w: Tensor, ln2_b: Tensor,
}

struct VitsWaveNet {
    in_layers: Vec<Conv1d>,
    res_skip_layers: Vec<Conv1d>,
    hidden: usize,
}

impl VitsWaveNet {
    fn load(vb: VarBuilder, n_layers: usize, hidden: usize, k: usize) -> Result<Self> {
        let mut in_layers = Vec::with_capacity(n_layers);
        let mut res_skip_layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let dil = 1usize; // dilation_rate = 1 in mms-tts-eng
            let pad = (k * dil - dil) / 2;
            in_layers.push(weight_norm_conv1d(
                &vb.pp(format!("in_layers.{i}")),
                hidden,
                2 * hidden,
                k,
                Conv1dConfig { padding: pad, dilation: dil, ..Default::default() },
            )?);
            let out_c = if i + 1 < n_layers { 2 * hidden } else { hidden };
            res_skip_layers.push(weight_norm_conv1d(
                &vb.pp(format!("res_skip_layers.{i}")),
                hidden,
                out_c,
                1,
                Conv1dConfig::default(),
            )?);
        }
        Ok(Self { in_layers, res_skip_layers, hidden })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = x.clone();
        let mut out = x.zeros_like()?;
        let n = self.in_layers.len();
        for i in 0..n {
            let act = self.in_layers[i].forward(&h)?;
            let t_act = act.narrow(1, 0, self.hidden)?.tanh()?;
            let s_act = candle_nn::ops::sigmoid(&act.narrow(1, self.hidden, self.hidden)?)?;
            let acts = (t_act * s_act)?;
            let rs = self.res_skip_layers[i].forward(&acts)?;
            if i + 1 < n {
                let res = rs.narrow(1, 0, self.hidden)?;
                let skip = rs.narrow(1, self.hidden, self.hidden)?;
                h = (h + res)?;
                out = (out + skip)?;
            } else {
                out = (out + rs)?;
            }
        }
        Ok(out)
    }
}

struct VitsFlowLayer {
    conv_pre: Conv1d,
    wavenet: VitsWaveNet,
    conv_post: Conv1d,
}

struct VitsResBlock {
    convs1: Vec<Conv1d>,
    convs2: Vec<Conv1d>,
}

struct VitsDdsConv {
    convs_dilated: Vec<Conv1d>,
    convs_pointwise: Vec<Conv1d>,
    norms_1: Vec<(Tensor, Tensor)>,
    norms_2: Vec<(Tensor, Tensor)>,
}

impl VitsDdsConv {
    fn load(vb: VarBuilder, channels: usize, k: usize, n_layers: usize) -> Result<Self> {
        let mut convs_dilated = Vec::with_capacity(n_layers);
        let mut convs_pointwise = Vec::with_capacity(n_layers);
        let mut norms_1 = Vec::with_capacity(n_layers);
        let mut norms_2 = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let dil = k.pow(i as u32);
            let pad = (k * dil - dil) / 2;
            convs_dilated.push(Conv1d::new(
                vb.get((channels, 1, k), &format!("convs_dilated.{i}.weight"))?,
                Some(vb.get(channels, &format!("convs_dilated.{i}.bias"))?),
                Conv1dConfig { padding: pad, dilation: dil, groups: channels, ..Default::default() },
            ));
            convs_pointwise.push(Conv1d::new(
                vb.get((channels, channels, 1), &format!("convs_pointwise.{i}.weight"))?,
                Some(vb.get(channels, &format!("convs_pointwise.{i}.bias"))?),
                Conv1dConfig::default(),
            ));
            norms_1.push((
                vb.get(channels, &format!("norms_1.{i}.weight"))?,
                vb.get(channels, &format!("norms_1.{i}.bias"))?,
            ));
            norms_2.push((
                vb.get(channels, &format!("norms_2.{i}.weight"))?,
                vb.get(channels, &format!("norms_2.{i}.bias"))?,
            ));
        }
        Ok(Self { convs_dilated, convs_pointwise, norms_1, norms_2 })
    }

    fn forward(&self, x: &Tensor, g: Option<&Tensor>) -> Result<Tensor> {
        let mut h = match g {
            Some(cond) => (x + cond)?,
            None => x.clone(),
        };
        for i in 0..self.convs_dilated.len() {
            let y = self.convs_dilated[i].forward(&h)?;
            let yt = layer_norm_1d(&y.transpose(1, 2)?, &self.norms_1[i].0, &self.norms_1[i].1, 1e-5)?
                .transpose(1, 2)?
                .gelu_erf()?;
            let y2 = self.convs_pointwise[i].forward(&yt)?;
            let y2t = layer_norm_1d(&y2.transpose(1, 2)?, &self.norms_2[i].0, &self.norms_2[i].1, 1e-5)?
                .transpose(1, 2)?
                .gelu_erf()?;
            h = (h + y2t)?;
        }
        Ok(h)
    }
}

struct VitsSplineFlow {
    conv_pre: Conv1d,
    conv_dds: VitsDdsConv,
    conv_proj: Conv1d,
}

struct VitsDurationPredictor {
    conv_pre: Conv1d,
    conv_dds: VitsDdsConv,
    conv_proj: Conv1d,
    affine_log_scale: Tensor,
    affine_translate: Tensor,
    flows: Vec<VitsSplineFlow>,
}

/// Inverse unconstrained rational quadratic spline (Durkan et al., 2019), `K=10` bins, `B=5.0`.
fn unconstrained_rqs_inverse(y: f32, un_w: &[f32], un_h: &[f32], un_d: &[f32]) -> f32 {
    const B: f32 = 5.0;
    const MIN_W: f32 = 1e-3;
    const MIN_H: f32 = 1e-3;
    const MIN_D: f32 = 1e-3;
    if y < -B || y > B {
        return y;
    }
    let k = un_w.len();
    let softmax = |v: &[f32]| -> Vec<f32> {
        let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = v.iter().map(|&x| (x - m).exp()).collect();
        let s: f32 = e.iter().sum();
        e.into_iter().map(|x| x / s).collect()
    };
    let w_sm = softmax(un_w);
    let h_sm = softmax(un_h);
    let widths: Vec<f32> = w_sm.iter().map(|&p| (MIN_W + (1.0 - MIN_W * k as f32) * p) * (2.0 * B)).collect();
    let heights: Vec<f32> = h_sm.iter().map(|&p| (MIN_H + (1.0 - MIN_H * k as f32) * p) * (2.0 * B)).collect();

    let mut cum_w = vec![0.0f32; k + 1];
    let mut cum_h = vec![0.0f32; k + 1];
    cum_w[0] = -B;
    cum_h[0] = -B;
    for i in 0..k {
        cum_w[i + 1] = cum_w[i] + widths[i];
        cum_h[i + 1] = cum_h[i] + heights[i];
    }
    cum_w[k] = B;
    cum_h[k] = B;

    let softplus = |x: f32| if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
    let mut derivs = vec![1.0f32; k + 1];
    for i in 0..(k - 1) {
        derivs[i + 1] = MIN_D + softplus(un_d[i]);
    }

    let mut bin = k - 1;
    for i in 0..k {
        if y <= cum_h[i + 1] {
            bin = i;
            break;
        }
    }
    let x_k = cum_w[bin];
    let y_k = cum_h[bin];
    let w_k = widths[bin];
    let h_k = heights[bin];
    let s_k = h_k / w_k;
    let d_k = derivs[bin];
    let d_k1 = derivs[bin + 1];

    let dy = y - y_k;
    let a = h_k * (s_k - d_k) + dy * (d_k1 + d_k - 2.0 * s_k);
    let b = h_k * d_k - dy * (d_k1 + d_k - 2.0 * s_k);
    let c = -s_k * dy;
    let disc = (b * b - 4.0 * a * c).max(0.0);
    let root = (2.0 * c) / (-b - disc.sqrt()).min(-1e-12);
    x_k + root.clamp(0.0, 1.0) * w_k
}

impl VitsDurationPredictor {
    fn load(vb: VarBuilder, channels: usize) -> Result<Self> {
        let conv_pre = Conv1d::new(
            vb.get((channels, channels, 1), "conv_pre.weight")?,
            Some(vb.get(channels, "conv_pre.bias")?),
            Conv1dConfig::default(),
        );
        let conv_dds = VitsDdsConv::load(vb.pp("conv_dds"), channels, 3, 3)?;
        let conv_proj = Conv1d::new(
            vb.get((channels, channels, 1), "conv_proj.weight")?,
            Some(vb.get(channels, "conv_proj.bias")?),
            Conv1dConfig::default(),
        );
        let affine_log_scale = vb.get((2, 1), "flows.0.log_scale")?;
        let affine_translate = vb.get((2, 1), "flows.0.translate")?;
        let mut flows = Vec::with_capacity(4);
        for i in 1..=4 {
            let fp = vb.pp(format!("flows.{i}"));
            flows.push(VitsSplineFlow {
                conv_pre: Conv1d::new(
                    fp.get((channels, 1, 1), "conv_pre.weight")?,
                    Some(fp.get(channels, "conv_pre.bias")?),
                    Conv1dConfig::default(),
                ),
                conv_dds: VitsDdsConv::load(fp.pp("conv_dds"), channels, 3, 3)?,
                conv_proj: Conv1d::new(
                    fp.get((29, channels, 1), "conv_proj.weight")?,
                    Some(fp.get(29, "conv_proj.bias")?),
                    Conv1dConfig::default(),
                ),
            });
        }
        Ok(Self {
            conv_pre,
            conv_dds,
            conv_proj,
            affine_log_scale,
            affine_translate,
            flows,
        })
    }

    /// Predict per-token durations `[T]` using the real trained stochastic duration predictor!
    fn predict_durations(&self, x_ct: &Tensor, noise_scale: f64, seed: u64) -> Result<Vec<usize>> {
        let t = x_ct.dim(2)?;
        let dev = Device::Cpu;
        let h = self.conv_pre.forward(x_ct)?;
        let h = self.conv_dds.forward(&h, None)?;
        let g = self.conv_proj.forward(&h)?; // [1, 192, T]

        // Sample z ~ N(0, noise_scale^2) of shape [1, 2, T]
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        let mut z_vec = vec![0.0f32; 2 * t];
        for i in (0..(2 * t)).step_by(2) {
            let u1 = rng.r#gen::<f64>().max(1e-12);
            let u2 = rng.r#gen::<f64>();
            let r = (-2.0 * u1.ln()).sqrt() * noise_scale;
            let th = 2.0 * std::f64::consts::PI * u2;
            z_vec[i] = (r * th.cos()) as f32;
            if i + 1 < 2 * t {
                z_vec[i + 1] = (r * th.sin()) as f32;
            }
        }
        let mut z = Tensor::from_vec(z_vec, (1, 2, t), &dev)?;

        // Reverse flows: flows[3..0] (each preceded by channel flip), then flows[0] elementwise affine
        let rev_2 = Tensor::new(&[1u32, 0u32], &dev)?;
        let inv_sqrt_c = (1.0f64 / 192.0f64).sqrt();
        for fl in self.flows.iter().rev() {
            z = z.squeeze(0)?.index_select(&rev_2, 0)?.unsqueeze(0)?;
            let x0 = z.narrow(1, 0, 1)?; // [1, 1, T]
            let x1 = z.narrow(1, 1, 1)?; // [1, 1, T]
            let hf = fl.conv_pre.forward(&x0)?;
            let hf = fl.conv_dds.forward(&hf, Some(&g))?;
            let params = (fl.conv_proj.forward(&hf)? * inv_sqrt_c)?; // [1, 29, T]
            let p_vec = params.squeeze(0)?.flatten_all()?.to_vec1::<f32>()?; // [29 * T]
            let x1_vec = x1.flatten_all()?.to_vec1::<f32>()?;
            let mut x1_out = vec![0.0f32; t];
            for pos in 0..t {
                let mut uw = [0.0f32; 10];
                let mut uh = [0.0f32; 10];
                let mut ud = [0.0f32; 9];
                for j in 0..10 {
                    uw[j] = p_vec[j * t + pos];
                    uh[j] = p_vec[(10 + j) * t + pos];
                }
                for j in 0..9 {
                    ud[j] = p_vec[(20 + j) * t + pos];
                }
                x1_out[pos] = unconstrained_rqs_inverse(x1_vec[pos], &uw, &uh, &ud);
            }
            let x1_t = Tensor::from_vec(x1_out, (1, 1, t), &dev)?;
            z = Tensor::cat(&[&x0, &x1_t], 1)?;
        }
        // Inverse elementwise affine: (z - translate) * exp(-log_scale)
        let ls = self.affine_log_scale.unsqueeze(0)?; // [1, 2, 1]
        let tr = self.affine_translate.unsqueeze(0)?;
        z = z.broadcast_sub(&tr)?.broadcast_mul(&ls.neg()?.exp()?)?;
        let log_w = z.i((0, 0))?.to_vec1::<f32>()?;
        Ok(log_w
            .into_iter()
            .map(|lw| (lw.clamp(-5.0, 4.0).exp().ceil() as usize).clamp(0, 20))
            .collect())
    }
}

/// Real pure-Rust `facebook/mms-tts-eng` VITS Text-to-Speech engine.
pub struct CompiledMmsTtsEngine {
    pub model_id: String,
    pub vocab: HashMap<String, u32>,
    pub sample_rate: u32,
    pub artifact: UniversalArtifactV3,
    embed_tokens: Tensor,
    enc_layers: Vec<VitsEncLayer>,
    enc_proj: Conv1d,
    dur_pred: VitsDurationPredictor,
    flows: Vec<VitsFlowLayer>,
    dec_conv_pre: Conv1d,
    dec_upsamplers: Vec<ConvTranspose1d>,
    dec_resblocks: Vec<VitsResBlock>,
    dec_conv_post: Conv1d,
}

impl CompiledMmsTtsEngine {
    pub fn load_and_compile(model_id: &str, signing_key: &SigningKey) -> Result<Self> {
        let dir = resolve_model_dir(model_id)?;
        let cfg_str = std::fs::read_to_string(dir.join("config.json"))?;
        let cfg_json: serde_json::Value = serde_json::from_str(&cfg_str)?;
        let vocab: HashMap<String, u32> =
            serde_json::from_str(&std::fs::read_to_string(dir.join("vocab.json"))?)?;
        let dev = Device::Cpu;
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[dir.join("model.safetensors")], DType::F32, &dev)?
        };

        let hidden = 192usize;
        let embed_tokens = vb.get((38, hidden), "text_encoder.embed_tokens.weight")?;
        let mut enc_layers = Vec::with_capacity(6);
        for i in 0..6 {
            let p = vb.pp(format!("text_encoder.encoder.layers.{i}"));
            let ap = p.pp("attention");
            let fp = p.pp("feed_forward");
            enc_layers.push(VitsEncLayer {
                q_w: ap.get((hidden, hidden), "q_proj.weight")?,
                q_b: ap.get(hidden, "q_proj.bias")?,
                k_w: ap.get((hidden, hidden), "k_proj.weight")?,
                k_b: ap.get(hidden, "k_proj.bias")?,
                v_w: ap.get((hidden, hidden), "v_proj.weight")?,
                v_b: ap.get(hidden, "v_proj.bias")?,
                o_w: ap.get((hidden, hidden), "out_proj.weight")?,
                o_b: ap.get(hidden, "out_proj.bias")?,
                emb_rel_k: ap.get((1, 9, 96), "emb_rel_k")?,
                emb_rel_v: ap.get((1, 9, 96), "emb_rel_v")?,
                ln1_w: p.get(hidden, "layer_norm.weight")?,
                ln1_b: p.get(hidden, "layer_norm.bias")?,
                ff1: Conv1d::new(
                    fp.get((768, hidden, 3), "conv_1.weight")?,
                    Some(fp.get(768, "conv_1.bias")?),
                    Conv1dConfig { padding: 1, ..Default::default() },
                ),
                ff2: Conv1d::new(
                    fp.get((hidden, 768, 3), "conv_2.weight")?,
                    Some(fp.get(hidden, "conv_2.bias")?),
                    Conv1dConfig { padding: 1, ..Default::default() },
                ),
                ln2_w: p.get(hidden, "final_layer_norm.weight")?,
                ln2_b: p.get(hidden, "final_layer_norm.bias")?,
            });
        }
        let enc_proj = Conv1d::new(
            vb.get((384, hidden, 1), "text_encoder.project.weight")?,
            Some(vb.get(384, "text_encoder.project.bias")?),
            Conv1dConfig::default(),
        );
        let dur_pred = VitsDurationPredictor::load(vb.pp("duration_predictor"), hidden)?;

        let mut flows = Vec::with_capacity(4);
        for i in 0..4 {
            let fp = vb.pp(format!("flow.flows.{i}"));
            flows.push(VitsFlowLayer {
                conv_pre: Conv1d::new(
                    fp.get((hidden, hidden / 2, 1), "conv_pre.weight")?,
                    Some(fp.get(hidden, "conv_pre.bias")?),
                    Conv1dConfig::default(),
                ),
                wavenet: VitsWaveNet::load(fp.pp("wavenet"), 4, hidden, 5)?,
                conv_post: Conv1d::new(
                    fp.get((hidden / 2, hidden, 1), "conv_post.weight")?,
                    Some(fp.get(hidden / 2, "conv_post.bias")?),
                    Conv1dConfig::default(),
                ),
            });
        }

        // HiFi-GAN decoder
        let dp = vb.pp("decoder");
        let dec_conv_pre = Conv1d::new(
            dp.get((512, hidden, 7), "conv_pre.weight")?,
            Some(dp.get(512, "conv_pre.bias")?),
            Conv1dConfig { padding: 3, ..Default::default() },
        );
        let up_rates = [8usize, 8, 2, 2];
        let up_kernels = [16usize, 16, 4, 4];
        let up_ch = [(512, 256), (256, 128), (128, 64), (64, 32)];
        let mut dec_upsamplers = Vec::with_capacity(4);
        for i in 0..4 {
            let (ic, oc) = up_ch[i];
            let k = up_kernels[i];
            let s = up_rates[i];
            let pad = (k - s) / 2;
            dec_upsamplers.push(ConvTranspose1d::new(
                dp.get((ic, oc, k), &format!("upsampler.{i}.weight"))?,
                Some(dp.get(oc, &format!("upsampler.{i}.bias"))?),
                ConvTranspose1dConfig { stride: s, padding: pad, ..Default::default() },
            ));
        }
        let res_kernels = [3usize, 7, 11];
        let res_dils = [1usize, 3, 5];
        let mut dec_resblocks = Vec::with_capacity(12);
        for i in 0..4 {
            let ch = up_ch[i].1;
            for (j, &k) in res_kernels.iter().enumerate() {
                let idx = i * 3 + j;
                let rp = dp.pp(format!("resblocks.{idx}"));
                let mut convs1 = Vec::with_capacity(3);
                let mut convs2 = Vec::with_capacity(3);
                for (di, &d) in res_dils.iter().enumerate() {
                    let pad1 = (k * d - d) / 2;
                    let pad2 = (k - 1) / 2;
                    convs1.push(Conv1d::new(
                        rp.get((ch, ch, k), &format!("convs1.{di}.weight"))?,
                        Some(rp.get(ch, &format!("convs1.{di}.bias"))?),
                        Conv1dConfig { padding: pad1, dilation: d, ..Default::default() },
                    ));
                    convs2.push(Conv1d::new(
                        rp.get((ch, ch, k), &format!("convs2.{di}.weight"))?,
                        Some(rp.get(ch, &format!("convs2.{di}.bias"))?),
                        Conv1dConfig { padding: pad2, ..Default::default() },
                    ));
                }
                dec_resblocks.push(VitsResBlock { convs1, convs2 });
            }
        }
        let dec_conv_post = Conv1d::new(
            dp.get((1, 32, 7), "conv_post.weight")?,
            None,
            Conv1dConfig { padding: 3, ..Default::default() },
        );

        let graph = ExecutionGraph::import_hf_config(model_id, &cfg_json)?;
        let meta = serde_json::to_vec(&serde_json::json!({
            "sample_rate": 16000,
            "vocab_size": 38,
            "hidden_size": 192,
            "upsample_rates": [8, 8, 2, 2],
        }))?;
        let hdr = UniversalArtifactHeader {
            format_version: 3,
            artifact_id: format!("art-tts-{}", model_id.replace('/', "-").to_lowercase()),
            model_id: model_id.to_string(),
            model_family: "vits_mms_tts".into(),
            source_license: "cc-by-nc-4.0".into(),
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
                name: "vits_manifest".into(),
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
            vocab,
            sample_rate: 16_000,
            artifact,
            embed_tokens,
            enc_layers,
            enc_proj,
            dur_pred,
            flows,
            dec_conv_pre,
            dec_upsamplers,
            dec_resblocks,
            dec_conv_post,
        })
    }

    fn tokenize(&self, text: &str) -> Vec<u32> {
        let mut ids = vec![0u32]; // add_blank = true (blank_id = 0)
        for ch in text.to_lowercase().chars() {
            let s = ch.to_string();
            if let Some(&id) = self.vocab.get(&s) {
                ids.push(id);
                ids.push(0);
            }
        }
        if ids.len() == 1 {
            ids.push(*self.vocab.get("a").unwrap_or(&26));
            ids.push(0);
        }
        ids
    }

    fn run_text_encoder(&self, ids: &[u32]) -> Result<(Tensor, Tensor, Tensor)> {
        let t = ids.len();
        let dev = Device::Cpu;
        let id_t = Tensor::new(ids, &dev)?;
        let mut x = (self.embed_tokens.index_select(&id_t, 0)? * (192.0f64).sqrt())?.unsqueeze(0)?; // [1, T, 192]
        let heads = 2usize;
        let hd = 96usize;
        let win = 4isize;

        for l in &self.enc_layers {
            let x2 = x.squeeze(0)?; // [T, 192]
            let q = x2.matmul(&l.q_w.t()?)?.broadcast_add(&l.q_b)?;
            let k = x2.matmul(&l.k_w.t()?)?.broadcast_add(&l.k_b)?;
            let v = x2.matmul(&l.v_w.t()?)?.broadcast_add(&l.v_b)?;
            let qh = q.reshape((1, t, heads, hd))?.transpose(1, 2)?.contiguous()?; // [1, 2, T, 96]
            let kh = k.reshape((1, t, heads, hd))?.transpose(1, 2)?.contiguous()?;
            let vh = v.reshape((1, t, heads, hd))?.transpose(1, 2)?.contiguous()?;

            // Scaled dot-product + relative position bias (window_size = 4, 2*w+1 = 9)
            let mut scores = (qh.matmul(&kh.transpose(2, 3)?.contiguous()?)? / (hd as f64).sqrt())?;
            let rel_k = l.emb_rel_k.squeeze(0)?; // [9, 96]
            let q_rel = (qh.broadcast_matmul(&rel_k.t()?)? / (hd as f64).sqrt())?; // [1, 2, T, 9]
            let qr_vec = q_rel.flatten_all()?.to_vec1::<f32>()?;
            let mut rel_bias = vec![0.0f32; heads * t * t];
            for h in 0..heads {
                for i in 0..t {
                    for j in 0..t {
                        let d = (j as isize - i as isize).clamp(-win, win) + win;
                        rel_bias[(h * t + i) * t + j] = qr_vec[(h * t + i) * 9 + d as usize];
                    }
                }
            }
            let rel_bias_t = Tensor::from_vec(rel_bias, (1, heads, t, t), &dev)?;
            scores = (scores + rel_bias_t)?;
            let probs = candle_nn::ops::softmax_last_dim(&scores)?;
            let mut ctx = probs.matmul(&vh)?; // [1, 2, T, 96]

            // Relative value aggregation
            let rel_v = l.emb_rel_v.squeeze(0)?; // [9, 96]
            let p_vec = probs.flatten_all()?.to_vec1::<f32>()?;
            let mut p_rel = vec![0.0f32; heads * t * 9];
            for h in 0..heads {
                for i in 0..t {
                    for j in 0..t {
                        let d = ((j as isize - i as isize).clamp(-win, win) + win) as usize;
                        p_rel[(h * t + i) * 9 + d] += p_vec[(h * t + i) * t + j];
                    }
                }
            }
            let p_rel_t = Tensor::from_vec(p_rel, (1, heads, t, 9), &dev)?;
            ctx = (ctx + p_rel_t.broadcast_matmul(&rel_v)?)?;

            let attn_flat = ctx.transpose(1, 2)?.contiguous()?.reshape((t, 192))?;
            let attn_out = attn_flat.matmul(&l.o_w.t()?)?.broadcast_add(&l.o_b)?.unsqueeze(0)?;
            x = layer_norm_1d(&(x + attn_out)?, &l.ln1_w, &l.ln1_b, 1e-5)?;

            // Conv1d FFN
            let xt = x.transpose(1, 2)?; // [1, 192, T]
            let ff = l.ff2.forward(&l.ff1.forward(&xt)?.relu()?)?.transpose(1, 2)?;
            x = layer_norm_1d(&(x + ff)?, &l.ln2_w, &l.ln2_b, 1e-5)?;
        }

        let x_ct = x.transpose(1, 2)?; // [1, 192, T]
        let stats = self.enc_proj.forward(&x_ct)?; // [1, 384, T]
        let means = stats.narrow(1, 0, 192)?;
        let log_vars = stats.narrow(1, 192, 192)?;
        Ok((x_ct, means, log_vars))
    }

    /// Synthesize real 16 kHz speech WAV from English text using 100% trained VITS weights!
    pub fn synthesize_wav(
        &self,
        text: &str,
        mode: SecurityMode,
        out_path: Option<&Path>,
    ) -> Result<(Vec<u8>, TtsResult)> {
        self.artifact.header.execution_graph.validate(mode)?;
        let t0 = Instant::now();
        let ids = self.tokenize(text);
        let (x_ct, prior_means, prior_log_vars) = self.run_text_encoder(&ids)?; // [1, 192, T]
        let durations = self.dur_pred.predict_durations(&x_ct, 0.4, 0x775_0002)?;
        let mut frame_indices = Vec::new();
        for (i, &dur) in durations.iter().enumerate() {
            for _ in 0..dur {
                frame_indices.push(i as u32);
            }
        }
        let t_frames = frame_indices.len();
        let dev = Device::Cpu;
        let idx_t = Tensor::new(frame_indices.as_slice(), &dev)?;
        let m_exp = prior_means.squeeze(0)?.index_select(&idx_t, 1)?.unsqueeze(0)?; // [1, 192, T_f]
        let lv_exp = prior_log_vars.squeeze(0)?.index_select(&idx_t, 1)?.unsqueeze(0)?;

        // Sample z_p = m_exp + exp(lv_exp) * eps * noise_scale (0.667)
        let mut rng = ChaCha20Rng::seed_from_u64(0x775_0001);
        let elems = 192 * t_frames;
        let mut eps = Vec::with_capacity(elems);
        for _ in 0..(elems / 2) {
            let u1: f64 = rng.r#gen::<f64>().max(1e-12);
            let u2: f64 = rng.r#gen::<f64>();
            let r = (-2.0 * u1.ln()).sqrt();
            let th = 2.0 * std::f64::consts::PI * u2;
            eps.push((r * th.cos() * 0.667) as f32);
            eps.push((r * th.sin() * 0.667) as f32);
        }
        if eps.len() < elems {
            eps.push(0.0);
        }
        let eps_t = Tensor::from_vec(eps, (1, 192, t_frames), &dev)?;
        let mut z = (m_exp + (lv_exp.exp()? * eps_t)?)?;

        // Reverse 4 residual coupling flows (flows[3] -> flows[0], torch.flip(z, [1]) before each!)
        let rev_idx: Vec<u32> = (0..192u32).rev().collect();
        let flip_t = Tensor::new(rev_idx.as_slice(), &dev)?;
        for fl in self.flows.iter().rev() {
            z = z.squeeze(0)?.index_select(&flip_t, 0)?.unsqueeze(0)?;
            let x0 = z.narrow(1, 0, 96)?;
            let x1 = z.narrow(1, 96, 96)?;
            let h = fl.conv_pre.forward(&x0)?;
            let h = fl.wavenet.forward(&h)?;
            let mean = fl.conv_post.forward(&h)?;
            let x1_new = (x1 - mean)?;
            z = Tensor::cat(&[&x0, &x1_new], 1)?;
        }

        // HiFi-GAN vocoder decoder
        let mut y = self.dec_conv_pre.forward(&z)?;
        for i in 0..4 {
            y = leaky_relu(&y, 0.1)?;
            y = self.dec_upsamplers[i].forward(&y)?;
            let mut acc: Option<Tensor> = None;
            for j in 0..3 {
                let rb = &self.dec_resblocks[i * 3 + j];
                let mut rx = y.clone();
                for k in 0..3 {
                    let h = rb.convs1[k].forward(&leaky_relu(&rx, 0.1)?)?;
                    let h = rb.convs2[k].forward(&leaky_relu(&h, 0.1)?)?;
                    rx = (rx + h)?;
                }
                acc = Some(match acc {
                    Some(prev) => (prev + rx)?,
                    None => rx,
                });
            }
            y = (acc.unwrap() / 3.0)?;
        }
        y = leaky_relu(&y, 0.1)?;
        y = self.dec_conv_post.forward(&y)?.tanh()?;
        let samples = y.flatten_all()?.to_vec1::<f32>()?;
        let wav = encode_wav_pcm16(&samples, self.sample_rate);
        if let Some(p) = out_path {
            if let Some(parent) = p.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(p, &wav)?;
        }
        let dur_s = samples.len() as f64 / self.sample_rate as f64;
        let total_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok((
            wav.clone(),
            TtsResult {
                model_id: self.model_id.clone(),
                security_mode: mode,
                text: text.to_string(),
                sample_rate: self.sample_rate,
                num_samples: samples.len(),
                audio_duration_s: dur_s,
                wav_bytes_len: wav.len(),
                rms_amplitude: audio_rms(&samples),
                total_ms,
                real_time_factor: (total_ms / 1e3) / dur_s.max(1e-3),
                coordinator_data_plane_bytes: 0,
            },
        ))
    }
}

// ─────────────────────────── 3. MusicGen-Small (Music / General Audio) ───────────────────────────

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MusicGenResult {
    pub model_id: String,
    pub security_mode: SecurityMode,
    pub prompt: String,
    pub sample_rate: u32,
    pub audio_tokens: usize,
    pub num_samples: usize,
    pub audio_duration_s: f64,
    pub wav_bytes_len: usize,
    pub rms_amplitude: f64,
    pub stage0_t5_ms: f64,
    pub stage1_decoder_ms: f64,
    pub stage2_encodec_ms: f64,
    pub total_ms: f64,
    pub real_time_factor: f64,
    pub coordinator_data_plane_bytes: u64,
}

struct MgDecoderLayer {
    ln1_w: Tensor, ln1_b: Tensor,
    sq: Tensor, sk: Tensor, sv: Tensor, so: Tensor,
    ln2_w: Tensor, ln2_b: Tensor,
    eq: Tensor, ek: Tensor, ev: Tensor, eo: Tensor,
    ln3_w: Tensor, ln3_b: Tensor,
    fc1: Tensor, fc2: Tensor,
}

/// Real compiled `facebook/musicgen-small` (T5 -> 24-layer 4-codebook Causal Decoder -> EnCodec 32 kHz).
pub struct CompiledMusicGenEngine {
    pub model_id: String,
    pub sample_rate: u32,
    pub artifact: UniversalArtifactV3,
    tokenizer: Tokenizer,
    t5: T5EncoderModel,
    enc_to_dec_w: Tensor,
    enc_to_dec_b: Tensor,
    embed_tokens: Vec<Tensor>, // 4 × [2049, 1024]
    embed_pos: Tensor,         // [2048, 1024]
    layers: Vec<MgDecoderLayer>,
    final_ln_w: Tensor,
    final_ln_b: Tensor,
    lm_heads: Vec<Tensor>,     // 4 × [2048, 1024]
    encodec: encodec::Model,
}

impl CompiledMusicGenEngine {
    pub fn load_and_compile(model_id: &str, signing_key: &SigningKey) -> Result<Self> {
        let dir = resolve_model_dir(model_id)?;
        let cfg_str = std::fs::read_to_string(dir.join("config.json"))?;
        let cfg_json: serde_json::Value = serde_json::from_str(&cfg_str)?;
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("loading musicgen tokenizer: {e}"))?;

        let dev = Device::Cpu;
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[dir.join("model.safetensors")], DType::F32, &dev)?
        };

        let t5_cfg: T5Config = serde_json::from_value(cfg_json["text_encoder"].clone())?;
        let t5 = T5EncoderModel::load(vb.pp("text_encoder"), &t5_cfg)?;
        let enc_to_dec_w = vb.get((1024, 768), "enc_to_dec_proj.weight")?;
        let enc_to_dec_b = vb.get(1024, "enc_to_dec_proj.bias")?;

        let dp = vb.pp("decoder.model.decoder");
        let mut embed_tokens = Vec::with_capacity(4);
        let mut lm_heads = Vec::with_capacity(4);
        for k in 0..4 {
            embed_tokens.push(dp.get((2049, 1024), &format!("embed_tokens.{k}.weight"))?);
            lm_heads.push(vb.get((2048, 1024), &format!("decoder.lm_heads.{k}.weight"))?);
        }
        let embed_pos = dp.get((2048, 1024), "embed_positions.weights")?;
        let mut layers = Vec::with_capacity(24);
        for i in 0..24 {
            let lp = dp.pp(format!("layers.{i}"));
            layers.push(MgDecoderLayer {
                ln1_w: lp.get(1024, "self_attn_layer_norm.weight")?,
                ln1_b: lp.get(1024, "self_attn_layer_norm.bias")?,
                sq: lp.get((1024, 1024), "self_attn.q_proj.weight")?,
                sk: lp.get((1024, 1024), "self_attn.k_proj.weight")?,
                sv: lp.get((1024, 1024), "self_attn.v_proj.weight")?,
                so: lp.get((1024, 1024), "self_attn.out_proj.weight")?,
                ln2_w: lp.get(1024, "encoder_attn_layer_norm.weight")?,
                ln2_b: lp.get(1024, "encoder_attn_layer_norm.bias")?,
                eq: lp.get((1024, 1024), "encoder_attn.q_proj.weight")?,
                ek: lp.get((1024, 1024), "encoder_attn.k_proj.weight")?,
                ev: lp.get((1024, 1024), "encoder_attn.v_proj.weight")?,
                eo: lp.get((1024, 1024), "encoder_attn.out_proj.weight")?,
                ln3_w: lp.get(1024, "final_layer_norm.weight")?,
                ln3_b: lp.get(1024, "final_layer_norm.bias")?,
                fc1: lp.get((4096, 1024), "fc1.weight")?,
                fc2: lp.get((1024, 4096), "fc2.weight")?,
            });
        }
        let final_ln_w = dp.get(1024, "layer_norm.weight")?;
        let final_ln_b = dp.get(1024, "layer_norm.bias")?;

        let enc_cfg = encodec::Config {
            target_bandwidths: vec![2.2],
            sampling_rate: 32_000,
            audio_channels: 1,
            normalize: false,
            chunk_length_s: None,
            overlap: None,
            hidden_size: 128,
            num_filters: 64,
            num_residual_layers: 1,
            upsampling_ratios: vec![8, 5, 4, 4],
            norm_type: encodec::NormType::WeightNorm,
            kernel_size: 7,
            last_kernel_size: 7,
            residual_kernel_size: 3,
            dilation_growth_rate: 2,
            use_causal_conv: false,
            pad_mode: encodec::PadMode::Replicate,
            compress: 2,
            num_lstm_layers: 2,
            trim_right_ratio: 1.0,
            codebook_size: 2048,
            codebook_dim: Some(128),
            use_conv_shortcut: false,
        };
        let encodec = encodec::Model::new(&enc_cfg, vb.pp("audio_encoder"))?;

        let graph = ExecutionGraph::import_hf_config(model_id, &cfg_json)?;
        let meta = serde_json::to_vec(&serde_json::json!({
            "sample_rate": 32000,
            "num_codebooks": 4,
            "decoder_layers": 24,
            "frame_rate_hz": 50,
        }))?;
        let hdr = UniversalArtifactHeader {
            format_version: 3,
            artifact_id: format!("art-music-{}", model_id.replace('/', "-").to_lowercase()),
            model_id: model_id.to_string(),
            model_family: "musicgen_encodec".into(),
            source_license: "cc-by-nc-4.0".into(),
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
                name: "musicgen_manifest".into(),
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
            sample_rate: 32_000,
            artifact,
            tokenizer,
            t5,
            enc_to_dec_w,
            enc_to_dec_b,
            embed_tokens,
            embed_pos,
            layers,
            final_ln_w,
            final_ln_b,
            lm_heads,
            encodec,
        })
    }

    /// Generate real 32 kHz music WAV (`audio_tokens` frames at 50 Hz; e.g. 60 frames = 1.2s).
    pub fn generate_music_wav(
        &mut self,
        prompt: &str,
        audio_tokens: usize,
        mode: SecurityMode,
        out_path: Option<&Path>,
    ) -> Result<(Vec<u8>, MusicGenResult)> {
        self.artifact.header.execution_graph.validate(mode)?;
        ensure!(audio_tokens >= 10 && audio_tokens <= 300, "audio_tokens must be 10..=300");
        let t0 = Instant::now();
        let dev = Device::Cpu;

        // Stage 0: T5 text encoder + projection
        let t_t5 = Instant::now();
        let enc = self
            .tokenizer
            .encode(prompt, true)
            .map_err(|e| anyhow::anyhow!("t5 encode: {e}"))?;
        let ids: Vec<u32> = enc.get_ids().to_vec();
        let id_t = Tensor::new(ids.as_slice(), &dev)?.unsqueeze(0)?;
        let enc_hidden = self.t5.forward(&id_t)?; // [1, S, 768]
        let cond = enc_hidden
            .squeeze(0)?
            .matmul(&self.enc_to_dec_w.t()?)?
            .broadcast_add(&self.enc_to_dec_b)?
            .unsqueeze(0)?; // [1, S, 1024]
        let stage0_ms = t_t5.elapsed().as_secs_f64() * 1e3;

        // Precompute cross-attention K/V projections once for all 24 layers
        let heads = 16usize;
        let hd = 64usize;
        let s_len = cond.dim(1)?;
        let mut cross_kv: Vec<(Tensor, Tensor)> = Vec::with_capacity(24);
        for l in &self.layers {
            let ck = cond
                .squeeze(0)?
                .matmul(&l.ek.t()?)?
                .reshape((1, s_len, heads, hd))?
                .transpose(1, 2)?
                .contiguous()?;
            let cv = cond
                .squeeze(0)?
                .matmul(&l.ev.t()?)?
                .reshape((1, s_len, heads, hd))?
                .transpose(1, 2)?
                .contiguous()?;
            cross_kv.push((ck, cv));
        }

        // Stage 1: Persistent 24-layer causal MusicGen decoder with KV cache + 4-codebook delay pattern
        let t_dec = Instant::now();
        let bos = 2048u32;
        let total_steps = audio_tokens + 3;
        let mut cur_codes = [bos; 4];
        let mut seq_codes: Vec<[u32; 4]> = Vec::with_capacity(total_steps);
        let mut self_kv: Vec<Option<(Tensor, Tensor)>> = vec![None; 24];
        let mut rng = ChaCha20Rng::seed_from_u64(0xAA51_C001);

        for step in 0..total_steps {
            // Sum embeddings across all 4 codebooks + sinusoidal position embedding
            let mut h = self.embed_pos.get(step)?.unsqueeze(0)?; // [1, 1024]
            for k in 0..4 {
                let emb = self.embed_tokens[k].get(cur_codes[k] as usize)?.unsqueeze(0)?;
                h = (h + emb)?;
            }
            let mut h = h.unsqueeze(0)?; // [1, 1, 1024]

            for (li, l) in self.layers.iter().enumerate() {
                // Pre-norm self-attention with persistent KV cache
                let xn = layer_norm_1d(&h, &l.ln1_w, &l.ln1_b, 1e-5)?.squeeze(0)?; // [1, 1024]
                let q = xn.matmul(&l.sq.t()?)?.reshape((1, 1, heads, hd))?.transpose(1, 2)?.contiguous()?;
                let k_new = xn.matmul(&l.sk.t()?)?.reshape((1, 1, heads, hd))?.transpose(1, 2)?.contiguous()?;
                let v_new = xn.matmul(&l.sv.t()?)?.reshape((1, 1, heads, hd))?.transpose(1, 2)?.contiguous()?;
                let (k_all, v_all) = match self_kv[li].take() {
                    Some((kp, vp)) => (Tensor::cat(&[&kp, &k_new], 2)?, Tensor::cat(&[&vp, &v_new], 2)?),
                    None => (k_new, v_new),
                };
                let scores = (q.matmul(&k_all.transpose(2, 3)?.contiguous()?)? / (hd as f64).sqrt())?;
                let probs = candle_nn::ops::softmax_last_dim(&scores)?;
                let ctx = probs.matmul(&v_all)?.transpose(1, 2)?.contiguous()?.reshape((1, 1024))?;
                self_kv[li] = Some((k_all, v_all));
                h = (h + ctx.matmul(&l.so.t()?)?.unsqueeze(0)?)?;

                // Pre-norm cross-attention to T5 encoder
                let xn2 = layer_norm_1d(&h, &l.ln2_w, &l.ln2_b, 1e-5)?.squeeze(0)?;
                let eq = xn2.matmul(&l.eq.t()?)?.reshape((1, 1, heads, hd))?.transpose(1, 2)?.contiguous()?;
                let (ref ck, ref cv) = cross_kv[li];
                let escores = (eq.matmul(&ck.transpose(2, 3)?.contiguous()?)? / (hd as f64).sqrt())?;
                let eprobs = candle_nn::ops::softmax_last_dim(&escores)?;
                let ectx = eprobs.matmul(cv)?.transpose(1, 2)?.contiguous()?.reshape((1, 1024))?;
                h = (h + ectx.matmul(&l.eo.t()?)?.unsqueeze(0)?)?;

                // Pre-norm FFN (GELU)
                let xn3 = layer_norm_1d(&h, &l.ln3_w, &l.ln3_b, 1e-5)?.squeeze(0)?;
                let ff = xn3.matmul(&l.fc1.t()?)?.gelu_erf()?.matmul(&l.fc2.t()?)?;
                h = (h + ff.unsqueeze(0)?)?;
            }

            let h_final = layer_norm_1d(&h, &self.final_ln_w, &self.final_ln_b, 1e-5)?.squeeze(0)?; // [1, 1024]
            let mut next_codes = [bos; 4];
            for k in 0..4 {
                if step >= k {
                    let logits = h_final.matmul(&self.lm_heads[k].t()?)?.squeeze(0)?.to_vec1::<f32>()?;
                    next_codes[k] = sample_top_k(&logits, 32, 1.0, &mut rng);
                }
            }
            seq_codes.push(next_codes);
            cur_codes = next_codes;
        }
        let stage1_ms = t_dec.elapsed().as_secs_f64() * 1e3;

        // De-interleave delay pattern into `[1, 4, audio_tokens]` EnCodec codebook indices
        let mut codes_flat = Vec::with_capacity(4 * audio_tokens);
        for k in 0..4 {
            for t in 0..audio_tokens {
                let c = seq_codes[t + k][k].min(2047);
                codes_flat.push(c);
            }
        }
        let codes_t = Tensor::from_vec(codes_flat, (1, 4, audio_tokens), &dev)?;

        // Stage 2: EnCodec 32 kHz neural audio decoder
        let t_enc = Instant::now();
        let pcm_t = self.encodec.decode(&codes_t)?; // [1, 1, N]
        let samples = pcm_t.flatten_all()?.to_vec1::<f32>()?;
        let stage2_ms = t_enc.elapsed().as_secs_f64() * 1e3;

        let wav = encode_wav_pcm16(&samples, self.sample_rate);
        if let Some(p) = out_path {
            if let Some(parent) = p.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(p, &wav)?;
        }
        let dur_s = samples.len() as f64 / self.sample_rate as f64;
        let total_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok((
            wav.clone(),
            MusicGenResult {
                model_id: self.model_id.clone(),
                security_mode: mode,
                prompt: prompt.to_string(),
                sample_rate: self.sample_rate,
                audio_tokens,
                num_samples: samples.len(),
                audio_duration_s: dur_s,
                wav_bytes_len: wav.len(),
                rms_amplitude: audio_rms(&samples),
                stage0_t5_ms: stage0_ms,
                stage1_decoder_ms: stage1_ms,
                stage2_encodec_ms: stage2_ms,
                total_ms,
                real_time_factor: (total_ms / 1e3) / dur_s.max(1e-3),
                coordinator_data_plane_bytes: 0,
            },
        ))
    }
}

fn sample_top_k(logits: &[f32], k: usize, temp: f32, rng: &mut ChaCha20Rng) -> u32 {
    let mut pairs: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    pairs.truncate(k.max(1));
    let max_v = pairs[0].1;
    let exps: Vec<f64> = pairs
        .iter()
        .map(|(_, v)| (((*v - max_v) / temp) as f64).exp())
        .collect();
    let sum: f64 = exps.iter().sum();
    let mut r = rng.r#gen::<f64>() * sum;
    for (i, &w) in exps.iter().enumerate() {
        r -= w;
        if r <= 0.0 {
            return pairs[i].0 as u32;
        }
    }
    pairs[0].0 as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tts_to_whisper_asr_real_end_to_end_roundtrip() {
        let sk = SigningKey::from_bytes(&[0x43u8; 32]);
        let tts = CompiledMmsTtsEngine::load_and_compile(DEFAULT_TTS_MODEL, &sk).unwrap();
        let (wav, tts_res) = tts
            .synthesize_wav("the capital of france is paris", SecurityMode::NativeLocal, None)
            .unwrap();
        eprintln!(
            "[MMS-TTS] dur={:.2}s rms={:.4} ms={:.1} rtf={:.3}",
            tts_res.audio_duration_s, tts_res.rms_amplitude, tts_res.total_ms, tts_res.real_time_factor
        );
        assert!(tts_res.rms_amplitude > 0.01, "TTS WAV must have non-trivial audio energy");
        assert!(tts_res.audio_duration_s > 0.5);

        let mut asr = CompiledWhisperEngine::load_and_compile(DEFAULT_ASR_MODEL, &sk).unwrap();
        let asr_res = asr.transcribe_wav(&wav, SecurityMode::NativeLocal).unwrap();
        eprintln!(
            "[Whisper ASR] text={:?} ms={:.1} rtf={:.3}",
            asr_res.text, asr_res.total_ms, asr_res.real_time_factor
        );
        let low = asr_res.text.to_lowercase();
        assert!(
            low.contains("france") || low.contains("paris") || low.contains("capital"),
            "Whisper must recognize real speech from MMS-TTS WAV! got: {:?}",
            asr_res.text
        );
    }
}

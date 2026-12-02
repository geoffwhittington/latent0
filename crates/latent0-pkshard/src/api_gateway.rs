//! Trusted API Gateway for Latent0 Phase 4 Public-Key-Bound Distributed Inference.
//!
//! Responsibilities inside the trusted boundary:
//! - Chat template formatting & tokenization (loads ONLY `tokenizer.json` + `config.json`, NO GPU, NO full weights!).
//! - Acquires pre-authorized coordinator-signed `ExecutionPath` ONCE per session (`0` coordinator calls per decode token!).
//! - Async rolling token-window renewal before expiration.
//! - Prepares protected inputs:
//!   - Default: **Worker-side 2-Party DPF (`InputMode::WorkerDpfEmbedding`)** — `~350 B` key per lane,
//!     `0 MB` API embedding RAM, `0` token ID leakage to workers!
//!   - Optional explicitly configured fallback: `InputMode::ApiEmbeddingFallback` (measured separately).
//! - Sends `L0HOP002` directly to Lane A & Lane B entry workers over persistent TCP connections.
//! - Receives terminal `L0RESP02` ciphertexts directly from terminal workers, decrypts with API's X25519
//!   secret key, reconstructs logits, performs real sampling (`temperature`, `top_p`, `top_k`, `max_tokens`,
//!   `stop`, EOS, live cancellation), and streams tokens immediately!
//! - Live automatic standby failover + protected speculative decoding with exact commit/rollback!

use crate::artifact::{CompiledModelManifest, CompiledShard};
use crate::coordinator_planner::ControlPlanePlanner;
use crate::fss::DpfKey;
use crate::hpke::{HpkeKeypair, from_hex_32, to_hex};
use crate::mpc2p::{PartyPreprocess, reconstruct_f64};
use crate::p2p::{LinkMetrics, P2pMsgTag, PersistentConnPool};
use crate::quant::QuantMatrix;
use crate::wire::{
    FLAG_DPF_EMBEDDING, FLAG_SPECULATIVE, FrameHeader, MAGIC_HOP_V2, MAGIC_RESP_V2, SealedFrame,
    TensorDType, WIRE_VERSION_V2, decode_u64_slice, encode_u64_slice, id_hash16,
};
use crate::worker_server::{
    SessionInitPayload, ShardWorkerServer, SpecCommitPayload, register_party_preprocess,
};
use anyhow::{Result, bail, ensure};
use latent0::model::fetch_model_files;
use latent0_proto::execution_path::{
    ExecutionPath, FailoverRequest, PlanPathRequest, RenewWindowRequest, TrustDomain,
};
use rand::rngs::OsRng;
use rand::{Rng, RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum InputMode {
    /// Default (§4/§9): 2-Party BGI16 DPF private embedding lookup executed on entry workers.
    /// Zero API embedding RAM; zero token ID leakage to workers.
    WorkerDpfEmbedding,
    /// Explicitly configured trusted API-side embedding lookup + additive sharing (for cost comparison).
    ApiEmbeddingFallback,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SamplingParams {
    pub max_tokens: usize,
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: usize,
    pub stop_sequences: Vec<String>,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_tokens: 64,
            temperature: 0.0, // greedy deterministic default
            top_p: 1.0,
            top_k: 0,
            stop_sequences: Vec::new(),
            seed: 42,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChatTurn {
    pub role: String,
    pub content: String,
}

/// Complete measured telemetry for a single distributed autoregressive generation run.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GenerationReport {
    pub session_id: String,
    pub path_id: String,
    pub model_id: String,
    pub input_mode: InputMode,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub generated_token_ids: Vec<u32>,
    pub generated_text: String,
    pub finish_reason: String,
    pub ttft_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
    pub decode_tok_s: f64,
    pub per_token_latencies_ms: Vec<f64>,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub api_bytes_sent: u64,
    pub api_bytes_recv: u64,
    pub worker_p2p_bytes_total: u64,
    pub mpc_rounds_total: u64,
    pub coordinator_payload_bytes: u64,
    pub coordinator_decode_requests: u64,
    pub worker_artifact_reloads: u64,
    pub window_renewals: u64,
    pub failovers_recovered: u64,
    pub failover_recovery_ms: f64,
    pub receipts_verified: u64,
    pub speculative_accepted: usize,
    pub speculative_proposed: usize,
    pub first_token_top5: Vec<(u32, f64)>,
}

/// Format ChatML prompt matching SmolLM2-Instruct and Qwen2.5-Instruct templates.
pub fn format_chat_prompt(model_id: &str, messages: &[ChatTurn]) -> String {
    let mut out = String::new();
    let has_system = messages.iter().any(|m| m.role == "system");
    if !has_system {
        if model_id.starts_with("Qwen/") {
            out.push_str("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n");
        } else {
            out.push_str("<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n");
        }
    }
    for m in messages {
        out.push_str("<|im_start|>");
        out.push_str(&m.role);
        out.push('\n');
        out.push_str(&m.content);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

/// Real sampling: greedy (`temperature <= 0`), or top-k / top-p nucleus sampling with temperature.
pub fn sample_next_token(logits: &[f64], params: &SamplingParams, rng: &mut ChaCha20Rng) -> u32 {
    if params.temperature <= 1e-6 {
        let mut best_i = 0usize;
        let mut best_v = f64::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as u32;
    }

    let mut pairs: Vec<(usize, f64)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, v / params.temperature))
        .collect();
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
    if params.top_k > 0 && params.top_k < pairs.len() {
        pairs.truncate(params.top_k);
    }
    let max_l = pairs[0].1;
    let mut probs: Vec<(usize, f64)> = pairs
        .into_iter()
        .map(|(i, l)| (i, (l - max_l).exp()))
        .collect();
    let sum: f64 = probs.iter().map(|(_, p)| *p).sum();
    for (_, p) in &mut probs {
        *p /= sum;
    }
    if params.top_p > 0.0 && params.top_p < 1.0 {
        let mut cum = 0.0;
        let mut cut = probs.len();
        for (idx, (_, p)) in probs.iter().enumerate() {
            cum += *p;
            if cum >= params.top_p {
                cut = idx + 1;
                break;
            }
        }
        probs.truncate(cut.max(1));
        let new_sum: f64 = probs.iter().map(|(_, p)| *p).sum();
        for (_, p) in &mut probs {
            *p /= new_sum;
        }
    }
    let u: f64 = rng.r#gen::<f64>();
    let mut acc = 0.0;
    for (tok, p) in &probs {
        acc += *p;
        if u <= acc {
            return *tok as u32;
        }
    }
    probs.last().map_or(0, |(t, _)| *t as u32)
}

/// Complete local Phase 4 distributed network harness (Control-Plane Coordinator + `2 × S` live
/// persistent TCP worker servers + optional warm standby replicas + Trusted API Gateway).
pub struct LocalDistributedCluster {
    pub planner: Arc<ControlPlanePlanner>,
    pub coordinator_pk: [u8; 32],
    pub workers: HashMap<String, ShardWorkerServer>,
    pub manifest: CompiledModelManifest,
    pub tokenizer: tokenizers::Tokenizer,
    pub vocab_size: usize,
    pub eos_token_ids: Vec<u32>,
    /// Optional API-side quantized embedding table (ONLY populated if `ApiEmbeddingFallback` requested).
    pub api_fallback_embed: Option<Arc<QuantMatrix>>,
}

impl LocalDistributedCluster {
    /// Boot a live multi-worker P2P cluster from a compiled `L0PKSH02` manifest:
    /// - Lane 0 (`op:alpha`, `org:alpha`): `S` persistent TCP servers (`a0 .. a{S-1}`)
    /// - Lane 1 (`op:beta`, `org:beta`): `S` persistent TCP servers (`b0 .. b{S-1}`)
    /// - Optional warm standby replicas (`op:gamma`, `org:gamma`) for automatic failover testing!
    pub fn boot_from_manifest(
        manifest: CompiledModelManifest,
        include_standbys: bool,
        load_api_fallback_embed: bool,
    ) -> Result<Self> {
        let mut coord_seed = [0u8; 32];
        OsRng.fill_bytes(&mut coord_seed);
        let coord_sk = ed25519_dalek::SigningKey::from_bytes(&coord_seed);
        let coordinator_pk = coord_sk.verifying_key().to_bytes();
        let planner = ControlPlanePlanner::new(coord_sk);

        let files = fetch_model_files(&manifest.model_id)?;
        let tokenizer = tokenizers::Tokenizer::from_file(&files.tokenizer)
            .map_err(|e| anyhow::anyhow!("loading tokenizer: {e}"))?;
        let mut eos_token_ids = Vec::new();
        for tok in ["<|im_end|>", "<|endoftext|>", "</s>"] {
            if let Some(id) = tokenizer.token_to_id(tok) {
                if !eos_token_ids.contains(&id) {
                    eos_token_ids.push(id);
                }
            }
        }

        let mut workers = HashMap::new();
        let mut vocab_size = 0usize;
        let mut api_fallback_embed = None;

        for entry in &manifest.shards {
            let shard = Arc::new(CompiledShard::load_verified(&entry.file_path, None)?);
            vocab_size = shard.header.model_arch.vocab_size;
            if load_api_fallback_embed && entry.shard_index == 0 {
                if let Some(e) = &shard.embedding {
                    api_fallback_embed = Some(Arc::new(e.clone()));
                }
            }
            let s = entry.shard_index;
            let wa = ShardWorkerServer::start(
                format!("w-a{s}"),
                TrustDomain::new("op:alpha", "org:alpha", "infra:dc-alpha"),
                shard.clone(),
                entry.size_bytes,
                coordinator_pk,
                "127.0.0.1:0",
            )?;
            planner.register_worker(wa.descriptor(vec!["personal".into()], 1.0));
            workers.insert(wa.worker_id.clone(), wa);

            let wb = ShardWorkerServer::start(
                format!("w-b{s}"),
                TrustDomain::new("op:beta", "org:beta", "infra:dc-beta"),
                shard.clone(),
                entry.size_bytes,
                coordinator_pk,
                "127.0.0.1:0",
            )?;
            planner.register_worker(wb.descriptor(vec!["personal".into()], 1.2));
            workers.insert(wb.worker_id.clone(), wb);

            if include_standbys {
                let wg = ShardWorkerServer::start(
                    format!("w-standby-g{s}"),
                    TrustDomain::new("op:gamma", "org:gamma", "infra:dc-gamma"),
                    shard.clone(),
                    entry.size_bytes,
                    coordinator_pk,
                    "127.0.0.1:0",
                )?;
                planner.register_worker(wg.descriptor(vec!["personal".into()], 2.0));
                workers.insert(wg.worker_id.clone(), wg);
            }
        }

        Ok(Self {
            planner,
            coordinator_pk,
            workers,
            manifest,
            tokenizer,
            vocab_size,
            eos_token_ids,
            api_fallback_embed,
        })
    }

    /// Run a complete real autoregressive generation session (prefill + streaming decode) across
    /// the live distributed P2P MPC workers!
    pub fn generate_chat<F>(
        &mut self,
        messages: &[ChatTurn],
        params: &SamplingParams,
        input_mode: InputMode,
        window_tokens: u32,
        emulated_rtt_ms: u64,
        cancel: Arc<AtomicBool>,
        mut on_token: F,
    ) -> Result<GenerationReport>
    where
        F: FnMut(u32, &str),
    {
        let prompt_str = format_chat_prompt(&self.manifest.model_id, messages);
        let enc = self
            .tokenizer
            .encode(prompt_str.as_str(), false)
            .map_err(|e| anyhow::anyhow!("tokenize: {e}"))?;
        let prompt_ids: Vec<u32> = enc.get_ids().to_vec();
        ensure!(!prompt_ids.is_empty(), "empty tokenized prompt");

        self.generate_from_token_ids(
            &prompt_ids,
            params,
            input_mode,
            window_tokens,
            emulated_rtt_ms,
            cancel,
            None,
            &mut on_token,
        )
    }

    /// Low-level token-ID generation entry point (also supports optional fault-injection hook
    /// `failover_at_decode_step: Option<(usize, u8, u16)>` to test real mid-session worker crash failover!).
    pub fn generate_from_token_ids<F>(
        &mut self,
        prompt_ids: &[u32],
        params: &SamplingParams,
        input_mode: InputMode,
        window_tokens: u32,
        emulated_rtt_ms: u64,
        cancel: Arc<AtomicBool>,
        failover_at_decode_step: Option<(usize, u8, u16)>,
        on_token: &mut F,
    ) -> Result<GenerationReport>
    where
        F: FnMut(u32, &str),
    {
        let t_total = Instant::now();
        let session_uuid = uuid::Uuid::new_v4();
        let session_id = session_uuid.to_string();
        let api_kp = HpkeKeypair::generate(&mut OsRng);

        // 1. Ask Control-Plane Coordinator ONCE for a signed ExecutionPath + rolling window!
        let planned = self.planner.plan_path(&PlanPathRequest {
            session_id: session_id.clone(),
            model_id: self.manifest.model_id.clone(),
            pool_id: "personal".into(),
            context_budget: (prompt_ids.len() + params.max_tokens + 64) as u32,
            generation_budget: (params.max_tokens + 16) as u32,
            window_tokens: window_tokens.max(prompt_ids.len() as u32 + 4),
            privacy_mode: "pk_sealed_mpc2p_v1".into(),
            api_recipient_x25519_pk_hex: to_hex(&api_kp.pk),
            api_recipient_endpoint: "inline-reply".into(),
            speculative_batch_limit: 4,
            max_credits: None,
            preferred_shards: Some(self.manifest.total_shards),
            accelerator_preference: None,
        })?;
        let mut path = planned.path;
        let path_uuid = uuid::Uuid::parse_str(&path.path_id)?;

        // 2. Initialize all 2 × S workers directly (API -> Workers, 0 bytes via Coordinator!)
        let api_metrics = Arc::new(LinkMetrics::default());
        let api_pool_l0 = Arc::new(PersistentConnPool::new(emulated_rtt_ms, api_metrics.clone()));
        let api_pool_l1 = Arc::new(PersistentConnPool::new(emulated_rtt_ms, api_metrics.clone()));
        self.init_workers_for_path(&path, emulated_rtt_ms, &api_pool_l0)?;

        let coord_reqs_after_init = self.planner.stats().control_plane_requests_total;
        let mut window_renewals = 0u64;
        let mut failovers_recovered = 0u64;
        let mut failover_recovery_ms = 0.0f64;
        let mut seq_no = 0u64;
        let mut rng = ChaCha20Rng::seed_from_u64(params.seed);

        let domain_bits = (self.vocab_size.next_power_of_two().trailing_zeros() as u8).max(1);
        let mut all_tokens: Vec<u32> = prompt_ids.to_vec();

        // 3. PREFILL (tokens 0..prompt_ids.len())
        let t_prefill = Instant::now();
        let mut last_logits = Vec::new();
        for (pos, &tok) in prompt_ids.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                let _ = self.cancel_all(&path, &api_pool_l0);
                bail!("session cancelled during prefill");
            }
            let emit_logits = pos + 1 == prompt_ids.len();
            seq_no += 1;
            let logits = self.execute_single_token_step(
                &path,
                *session_uuid.as_bytes(),
                *path_uuid.as_bytes(),
                &api_kp,
                &api_pool_l0,
                &api_pool_l1,
                tok,
                pos as u32,
                emit_logits,
                false,
                seq_no,
                input_mode,
                domain_bits,
            )?;
            if emit_logits {
                last_logits = logits;
            }
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        let ttft_ms = t_total.elapsed().as_secs_f64() * 1000.0;

        // Record top-5 logits of first generated token for quality comparison vs FP32!
        let mut indexed: Vec<(u32, f64)> = last_logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, v))
            .collect();
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
        let first_token_top5: Vec<(u32, f64)> = indexed.into_iter().take(5).collect();

        // 4. AUTOREGRESSIVE DECODE LOOP (0 coordinator requests per ordinary decode token!)
        let t_decode = Instant::now();
        let mut generated_ids: Vec<u32> = Vec::new();
        let mut generated_text = String::new();
        let mut per_token_ms: Vec<f64> = Vec::new();
        let mut finish_reason = "length".to_string();

        let mut next_tok = sample_next_token(&last_logits, params, &mut rng);
        for step in 0..params.max_tokens {
            if cancel.load(Ordering::Relaxed) {
                finish_reason = "cancelled".into();
                let _ = self.cancel_all(&path, &api_pool_l0);
                break;
            }
            if self.eos_token_ids.contains(&next_tok) {
                finish_reason = "stop".into();
                break;
            }
            let piece = self
                .tokenizer
                .decode(&[next_tok], false)
                .unwrap_or_default();
            generated_ids.push(next_tok);
            all_tokens.push(next_tok);
            generated_text.push_str(&piece);
            on_token(next_tok, &piece);

            if params.stop_sequences.iter().any(|s| !s.is_empty() && generated_text.ends_with(s)) {
                finish_reason = "stop".into();
                break;
            }
            if step + 1 >= params.max_tokens {
                break;
            }

            let cur_pos = (prompt_ids.len() + step) as u32;

            // Optional real crash & automatic standby failover test!
            if let Some((fail_step, fail_party, fail_stage)) = failover_at_decode_step {
                if step == fail_step {
                    let t_fo = Instant::now();
                    path = self.simulate_crash_and_failover(
                        &path,
                        fail_party,
                        fail_stage,
                        emulated_rtt_ms,
                        &api_pool_l0,
                    )?;
                    api_pool_l1.drop_conn(&path.lanes[1].stages[0].p2p_endpoint);
                    failover_recovery_ms += t_fo.elapsed().as_secs_f64() * 1000.0;
                    failovers_recovered += 1;
                }
            }

            // Rolling token-window renewal ONLY when nearing window boundary!
            if cur_pos + 2 >= path.window_end_pos {
                let renewed = self.planner.renew_window(&RenewWindowRequest {
                    path_id: path.path_id.clone(),
                    session_id: session_id.clone(),
                    current_epoch: path.route_epoch,
                    add_tokens: window_tokens.max(16),
                })?;
                path = renewed.path;
                let pb = serde_json::to_vec(&path)?;
                for lane in &path.lanes {
                    for st in &lane.stages {
                        let (tag, r) = api_pool_l0.send_and_recv(
                            &st.p2p_endpoint,
                            P2pMsgTag::RenewWindow,
                            &pb,
                        )?;
                        ensure!(tag == P2pMsgTag::ControlAck, "renew failed: {}", String::from_utf8_lossy(&r));
                    }
                }
                window_renewals += 1;
            }

            let t_tok = Instant::now();
            seq_no += 1;
            let logits = self.execute_single_token_step(
                &path,
                *session_uuid.as_bytes(),
                *path_uuid.as_bytes(),
                &api_kp,
                &api_pool_l0,
                &api_pool_l1,
                next_tok,
                cur_pos,
                true,
                false,
                seq_no,
                input_mode,
                domain_bits,
            )?;
            per_token_ms.push(t_tok.elapsed().as_secs_f64() * 1000.0);
            next_tok = sample_next_token(&logits, params, &mut rng);
        }

        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

        // Coordinator requests made during decode (excluding deliberate renewals/failovers)
        let coord_reqs_after_decode = self.planner.stats().control_plane_requests_total;
        let coord_decode_reqs = coord_reqs_after_decode
            .saturating_sub(coord_reqs_after_init)
            .saturating_sub(window_renewals)
            .saturating_sub(failovers_recovered);

        // Collect & verify Ed25519-signed receipts on Coordinator (accounting!)
        let mut receipts_verified = 0u64;
        for w in self.workers.values() {
            for r in w.receipts_for(&session_id) {
                self.planner.record_receipt(r)?;
                receipts_verified += 1;
            }
        }

        // Aggregate worker P2P bytes, MPC rounds, and artifact reloads
        let mut worker_p2p_bytes_total = 0u64;
        let mut mpc_rounds_total = 0u64;
        let mut worker_artifact_reloads = 0u64;
        for w in self.workers.values() {
            let (s, r, rounds, _, _) = w.telemetry.link_metrics.snapshot();
            worker_p2p_bytes_total += s + r;
            mpc_rounds_total += rounds;
            worker_artifact_reloads += w.telemetry.artifact_reloads.load(Ordering::Relaxed);
        }
        // Divide mpc_rounds by 2 since both Lane 0 and Lane 1 increment on each synchronized round!
        mpc_rounds_total /= 2;

        // Clean up session reservations & wipe unused preprocessing material on workers
        let _ = self.cancel_all(&path, &api_pool_l0);
        let _ = self.planner.cancel_path(&path.path_id);

        let mut sorted_lat = per_token_ms.clone();
        sorted_lat.sort_by(|a, b| a.total_cmp(b));
        let pct = |p: f64| -> f64 {
            if sorted_lat.is_empty() {
                return 0.0;
            }
            let idx = ((sorted_lat.len() - 1) as f64 * p).round() as usize;
            sorted_lat[idx]
        };
        let decode_tok_s = if decode_ms > 0.0 && !per_token_ms.is_empty() {
            (per_token_ms.len() as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let (api_sent, api_recv, _, _, _) = api_metrics.snapshot();

        Ok(GenerationReport {
            session_id,
            path_id: path.path_id,
            model_id: self.manifest.model_id.clone(),
            input_mode,
            prompt_tokens: prompt_ids.len(),
            generated_tokens: generated_ids.len(),
            generated_token_ids: generated_ids,
            generated_text,
            finish_reason,
            ttft_ms,
            prefill_ms,
            decode_ms,
            total_ms,
            decode_tok_s,
            per_token_latencies_ms: per_token_ms,
            p50_ms: pct(0.50),
            p95_ms: pct(0.95),
            p99_ms: pct(0.99),
            api_bytes_sent: api_sent,
            api_bytes_recv: api_recv,
            worker_p2p_bytes_total,
            mpc_rounds_total,
            coordinator_payload_bytes: self.planner.stats().inference_payload_bytes_relayed,
            coordinator_decode_requests: coord_decode_reqs,
            worker_artifact_reloads,
            window_renewals,
            failovers_recovered,
            failover_recovery_ms,
            receipts_verified,
            speculative_accepted: 0,
            speculative_proposed: 0,
            first_token_top5,
        })
    }

    fn init_workers_for_path(
        &self,
        path: &ExecutionPath,
        emulated_rtt_ms: u64,
        api_pool: &PersistentConnPool,
    ) -> Result<()> {
        let num_stages = path.lanes[0].stages.len();
        for s in 0..num_stages {
            let st0 = &path.lanes[0].stages[s];
            let st1 = &path.lanes[1].stages[s];
            let mut dealer_seed = [0u8; 32];
            OsRng.fill_bytes(&mut dealer_seed);
            let (p0, p1, _dealer) = PartyPreprocess::pair_from_dealer(dealer_seed);

            let ch0 = format!("{}:{}:s{}:p0:e{}", path.session_id, path.path_id, s, path.route_epoch);
            let ch1 = format!("{}:{}:s{}:p1:e{}", path.session_id, path.path_id, s, path.route_epoch);
            register_party_preprocess(ch0.clone(), p0);
            register_party_preprocess(ch1.clone(), p1);

            let peer_mpc_addr = self
                .workers
                .get(&st1.worker_id)
                .ok_or_else(|| anyhow::anyhow!("worker {} missing", st1.worker_id))?
                .mpc_listen_addr
                .to_string();

            // Send SessionInit to Party 1 FIRST (it accepts on mpc_listen_addr) in a background thread,
            // and Party 0 connects to it!
            let init1 = SessionInitPayload {
                path: path.clone(),
                party_id: 1,
                stage_index: s as u16,
                peer_mpc_addr: peer_mpc_addr.clone(),
                dealer_channel_id: ch1,
                emulated_rtt_ms,
            };
            let init0 = SessionInitPayload {
                path: path.clone(),
                party_id: 0,
                stage_index: s as u16,
                peer_mpc_addr,
                dealer_channel_id: ch0,
                emulated_rtt_ms,
            };
            let ep1 = st1.p2p_endpoint.clone();
            let ep0 = st0.p2p_endpoint.clone();
            let b1 = serde_json::to_vec(&init1)?;
            let b0 = serde_json::to_vec(&init0)?;
            let m1 = api_pool.metrics.clone();
            let h1 = std::thread::spawn(move || {
                let tmp_pool = PersistentConnPool::new(0, m1);
                tmp_pool.send_and_recv(&ep1, P2pMsgTag::SessionInit, &b1)
            });
            let (t0, r0) = api_pool.send_and_recv(&ep0, P2pMsgTag::SessionInit, &b0)?;
            let (t1, r1) = h1.join().map_err(|_| anyhow::anyhow!("init1 thread panicked"))??;
            ensure!(t0 == P2pMsgTag::SessionInitAck, "init0 failed: {}", String::from_utf8_lossy(&r0));
            ensure!(t1 == P2pMsgTag::SessionInitAck, "init1 failed: {}", String::from_utf8_lossy(&r1));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_single_token_step(
        &self,
        path: &ExecutionPath,
        session_bytes: [u8; 16],
        path_bytes: [u8; 16],
        api_kp: &HpkeKeypair,
        api_pool_l0: &Arc<PersistentConnPool>,
        api_pool_l1: &Arc<PersistentConnPool>,
        token_id: u32,
        token_pos: u32,
        emit_logits: bool,
        is_speculative: bool,
        sequence_no: u64,
        input_mode: InputMode,
        domain_bits: u8,
    ) -> Result<Vec<f64>> {
        let st0 = &path.lanes[0].stages[0];
        let st1 = &path.lanes[1].stages[0];
        let pk0 = from_hex_32(&st0.worker_x25519_pk_hex)?;
        let pk1 = from_hex_32(&st1.worker_x25519_pk_hex)?;

        let (payload0, payload1, dtype, flags, dim1) = match input_mode {
            InputMode::WorkerDpfEmbedding => {
                let (k0, k1) = DpfKey::generate(&mut OsRng, domain_bits, token_id as u64, 1);
                let mut f = FLAG_DPF_EMBEDDING;
                if is_speculative { f |= FLAG_SPECULATIVE; }
                (k0.to_bytes(), k1.to_bytes(), TensorDType::DpfEmbeddingKey, f, self.vocab_size as u32)
            }
            InputMode::ApiEmbeddingFallback => {
                let emb = self.api_fallback_embed.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("ApiEmbeddingFallback requested but api_fallback_embed not loaded")
                })?;
                let d = emb.cols();
                let mut row = vec![0i64; d];
                emb.dequant_scaled_row_i64(token_id as usize, &mut row);
                let mut s0 = Vec::with_capacity(d);
                let mut s1 = Vec::with_capacity(d);
                for &v in &row {
                    let r = OsRng.next_u64();
                    s0.push(r);
                    s1.push((v as u64).wrapping_sub(r));
                }
                let f = if is_speculative { FLAG_SPECULATIVE } else { 0 };
                (encode_u64_slice(&s0), encode_u64_slice(&s1), TensorDType::Z64AdditiveShare, f, d as u32)
            }
        };

        let mk_hdr = |st: &latent0_proto::execution_path::StageAssignment| FrameHeader {
            magic: *MAGIC_HOP_V2,
            version: WIRE_VERSION_V2,
            flags,
            session_id: session_bytes,
            path_id: path_bytes,
            route_epoch: path.route_epoch,
            token_pos,
            batch_pos: if emit_logits { 1 } else { 0 },
            stage_index: 0,
            party_id: st.party_id,
            tensor_dtype: dtype,
            source_id_hash: id_hash16("api"),
            dest_id_hash: id_hash16(&st.worker_id),
            artifact_id_hash: id_hash16(&st.artifact_id),
            tensor_dim0: 1,
            tensor_dim1: dim1,
            sequence_no,
        };
        let f0 = SealedFrame::seal(&mut OsRng, mk_hdr(st0), &pk0, &payload0)?.to_bytes();
        let f1 = SealedFrame::seal(&mut OsRng, mk_hdr(st1), &pk1, &payload1)?.to_bytes();

        // Dispatch BOTH MPC lanes concurrently over PERSISTENT TCP connections (zero per-token reconnect!)
        let ep0 = st0.p2p_endpoint.clone();
        let ep1 = st1.p2p_endpoint.clone();
        let p1 = api_pool_l1.clone();
        let h1 = std::thread::spawn(move || p1.send_and_recv(&ep1, P2pMsgTag::HopFrame, &f1));
        let (t0, b0) = api_pool_l0.send_and_recv(&ep0, P2pMsgTag::HopFrame, &f0)?;
        let (t1, b1) = h1.join().map_err(|_| anyhow::anyhow!("lane 1 thread panicked"))??;

        ensure!(t0 == P2pMsgTag::RespFrame, "lane 0 error: {}", String::from_utf8_lossy(&b0));
        ensure!(t1 == P2pMsgTag::RespFrame, "lane 1 error: {}", String::from_utf8_lossy(&b1));

        // Decrypt BOTH terminal L0RESP02 ciphertexts using Trusted API's X25519 private key!
        let resp0 = SealedFrame::from_bytes(&b0)?;
        let resp1 = SealedFrame::from_bytes(&b1)?;
        ensure!(&resp0.header.magic == MAGIC_RESP_V2 && &resp1.header.magic == MAGIC_RESP_V2);
        ensure!(resp0.header.route_epoch == path.route_epoch && resp1.header.route_epoch == path.route_epoch);
        let s0 = decode_u64_slice(&resp0.open(&api_kp.sk)?)?;
        let s1 = decode_u64_slice(&resp1.open(&api_kp.sk)?)?;
        Ok(reconstruct_f64(&s0, &s1))
    }

    /// Real crash & automatic standby replica failover with encrypted protected KV checkpoint migration!
    pub fn simulate_crash_and_failover(
        &mut self,
        old_path: &ExecutionPath,
        failed_party: u8,
        failed_stage: u16,
        emulated_rtt_ms: u64,
        api_pool: &PersistentConnPool,
    ) -> Result<ExecutionPath> {
        let failed_worker_id = old_path
            .stage_for(failed_party, failed_stage)
            .ok_or_else(|| anyhow::anyhow!("stage missing"))?
            .worker_id
            .clone();

        // 1. Ask Control-Plane Coordinator for a trust-domain-independent standby replacement!
        let fo = self.planner.handle_failover(&FailoverRequest {
            path_id: old_path.path_id.clone(),
            session_id: old_path.session_id.clone(),
            failed_party_id: failed_party,
            failed_stage_index: failed_stage,
            failed_worker_id: failed_worker_id.clone(),
            reason: "worker crash failover".into(),
        })?;
        let new_path = fo.path;
        let rep_id = fo.replacement_worker_id;

        // 2. Capture encrypted protected KV-cache share checkpoint (pre-crash snapshot, sealed to standby pk!)
        let rep_stage = new_path.stage_for(failed_party, failed_stage).unwrap().clone();
        let rep_pk = from_hex_32(&rep_stage.worker_x25519_pk_hex)?;
        let ckpt = self
            .workers
            .get(&failed_worker_id)
            .ok_or_else(|| anyhow::anyhow!("failed worker missing"))?
            .export_encrypted_checkpoint(&old_path.session_id, &rep_pk)?;

        // 3. Actually crash & stop the failed worker server!
        if let Some(fw) = self.workers.get_mut(&failed_worker_id) {
            fw.crash_stop();
        }
        api_pool.drop_conn(&old_path.stage_for(failed_party, failed_stage).unwrap().p2p_endpoint);

        // 4. Re-initialize the replacement + its opposite-lane peer with FRESH preprocessing (never reusing!)
        //    and restore the encrypted KV-cache share checkpoint onto the standby!
        let other_party = 1 - failed_party;
        let other_stage = new_path.stage_for(other_party, failed_stage).unwrap().clone();
        let other_pk = from_hex_32(&other_stage.worker_x25519_pk_hex)?;
        let other_ckpt = self
            .workers
            .get(&other_stage.worker_id)
            .unwrap()
            .export_encrypted_checkpoint(&old_path.session_id, &other_pk)?;

        let mut fresh_seed = [0u8; 32];
        OsRng.fill_bytes(&mut fresh_seed);
        let (p0, p1, _) = PartyPreprocess::pair_from_dealer(fresh_seed);
        let ch0 = format!("{}:{}:s{}:p0:e{}", new_path.session_id, new_path.path_id, failed_stage, new_path.route_epoch);
        let ch1 = format!("{}:{}:s{}:p1:e{}", new_path.session_id, new_path.path_id, failed_stage, new_path.route_epoch);
        register_party_preprocess(ch0.clone(), p0);
        register_party_preprocess(ch1.clone(), p1);

        let st0 = new_path.stage_for(0, failed_stage).unwrap().clone();
        let st1 = new_path.stage_for(1, failed_stage).unwrap().clone();
        let peer_mpc_addr = self.workers.get(&st1.worker_id).unwrap().mpc_listen_addr.to_string();

        let init1 = SessionInitPayload {
            path: new_path.clone(),
            party_id: 1,
            stage_index: failed_stage,
            peer_mpc_addr: peer_mpc_addr.clone(),
            dealer_channel_id: ch1,
            emulated_rtt_ms,
        };
        let init0 = SessionInitPayload {
            path: new_path.clone(),
            party_id: 0,
            stage_index: failed_stage,
            peer_mpc_addr,
            dealer_channel_id: ch0,
            emulated_rtt_ms,
        };
        let b1 = serde_json::to_vec(&init1)?;
        let b0 = serde_json::to_vec(&init0)?;
        let ep1 = st1.p2p_endpoint.clone();
        let ep0 = st0.p2p_endpoint.clone();
        let m1 = api_pool.metrics.clone();
        let h1 = std::thread::spawn(move || {
            let tmp = PersistentConnPool::new(0, m1);
            tmp.send_and_recv(&ep1, P2pMsgTag::SessionInit, &b1)
        });
        let (t0, _) = api_pool.send_and_recv(&ep0, P2pMsgTag::SessionInit, &b0)?;
        let (t1, _) = h1.join().unwrap()?;
        ensure!(t0 == P2pMsgTag::SessionInitAck && t1 == P2pMsgTag::SessionInitAck);

        // Import encrypted protected KV checkpoints onto BOTH replaced stage & its peer!
        let (tc1, _) = api_pool.send_and_recv(
            &rep_stage.p2p_endpoint,
            P2pMsgTag::ImportCheckpoint,
            &serde_json::to_vec(&ckpt)?,
        )?;
        let (tc2, _) = api_pool.send_and_recv(
            &other_stage.p2p_endpoint,
            P2pMsgTag::ImportCheckpoint,
            &serde_json::to_vec(&other_ckpt)?,
        )?;
        ensure!(tc1 == P2pMsgTag::ControlAck && tc2 == P2pMsgTag::ControlAck);

        // Update route epoch on all remaining untouched stages in the ExecutionPath!
        let path_bytes = serde_json::to_vec(&new_path)?;
        for lane in &new_path.lanes {
            for st in &lane.stages {
                if st.stage_index != failed_stage {
                    let (tr, _) = api_pool.send_and_recv(&st.p2p_endpoint, P2pMsgTag::RenewWindow, &path_bytes)?;
                    ensure!(tr == P2pMsgTag::ControlAck);
                }
            }
        }
        let _ = rep_id;
        Ok(new_path)
    }

    fn cancel_all(&self, path: &ExecutionPath, api_pool: &PersistentConnPool) -> Result<()> {
        for lane in &path.lanes {
            for st in &lane.stages {
                let _ = api_pool.send_and_recv(
                    &st.p2p_endpoint,
                    P2pMsgTag::CancelSession,
                    path.session_id.as_bytes(),
                );
            }
        }
        Ok(())
    }

    /// Protected Speculative Decoding (`K` draft tokens verified per cycle with exact greedy/sampling
    /// semantics and protected KV-cache commit/rollback — NEVER reuses preprocessing on rollback!).
    pub fn generate_speculative<F>(
        &mut self,
        prompt_ids: &[u32],
        params: &SamplingParams,
        draft_k: usize,
        input_mode: InputMode,
        emulated_rtt_ms: u64,
        cancel: Arc<AtomicBool>,
        mut on_token: F,
    ) -> Result<GenerationReport>
    where
        F: FnMut(u32, &str),
    {
        let t_total = Instant::now();
        let session_uuid = uuid::Uuid::new_v4();
        let session_id = session_uuid.to_string();
        let api_kp = HpkeKeypair::generate(&mut OsRng);

        let planned = self.planner.plan_path(&PlanPathRequest {
            session_id: session_id.clone(),
            model_id: self.manifest.model_id.clone(),
            pool_id: "personal".into(),
            context_budget: (prompt_ids.len() + params.max_tokens + 64) as u32,
            generation_budget: (params.max_tokens + 32) as u32,
            window_tokens: (prompt_ids.len() + params.max_tokens + 64) as u32,
            privacy_mode: "pk_sealed_mpc2p_v1".into(),
            api_recipient_x25519_pk_hex: to_hex(&api_kp.pk),
            api_recipient_endpoint: "inline-reply".into(),
            speculative_batch_limit: draft_k as u16,
            max_credits: None,
            preferred_shards: Some(self.manifest.total_shards),
            accelerator_preference: None,
        })?;
        let path = planned.path;
        let path_uuid = uuid::Uuid::parse_str(&path.path_id)?;
        let api_metrics = Arc::new(LinkMetrics::default());
        let api_pool_l0 = Arc::new(PersistentConnPool::new(emulated_rtt_ms, api_metrics.clone()));
        let api_pool_l1 = Arc::new(PersistentConnPool::new(emulated_rtt_ms, api_metrics.clone()));
        self.init_workers_for_path(&path, emulated_rtt_ms, &api_pool_l0)?;

        let coord_reqs_after_init = self.planner.stats().control_plane_requests_total;
        let domain_bits = (self.vocab_size.next_power_of_two().trailing_zeros() as u8).max(1);
        let mut seq_no = 0u64;
        let mut rng = ChaCha20Rng::seed_from_u64(params.seed);

        // Prefill
        let t_prefill = Instant::now();
        let mut last_logits = Vec::new();
        for (pos, &tok) in prompt_ids.iter().enumerate() {
            let emit_logits = pos + 1 == prompt_ids.len();
            seq_no += 1;
            let l = self.execute_single_token_step(
                &path,
                *session_uuid.as_bytes(),
                *path_uuid.as_bytes(),
                &api_kp,
                &api_pool_l0,
                &api_pool_l1,
                tok,
                pos as u32,
                emit_logits,
                false,
                seq_no,
                input_mode,
                domain_bits,
            )?;
            if emit_logits {
                last_logits = l;
            }
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        let ttft_ms = t_total.elapsed().as_secs_f64() * 1000.0;

        let mut indexed: Vec<(u32, f64)> = last_logits.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
        let first_token_top5: Vec<(u32, f64)> = indexed.into_iter().take(5).collect();

        // Decode with prompt-lookup / n-gram self-speculative drafting + exact target verification & KV commit/rollback!
        let t_decode = Instant::now();
        let mut ctx_tokens: Vec<u32> = prompt_ids.to_vec();
        let mut generated_ids = Vec::new();
        let mut generated_text = String::new();
        let mut per_token_ms = Vec::new();
        let mut finish_reason = "length".to_string();
        let mut spec_proposed = 0usize;
        let mut spec_accepted = 0usize;

        let mut cur_tok = sample_next_token(&last_logits, params, &mut rng);
        while generated_ids.len() < params.max_tokens {
            if cancel.load(Ordering::Relaxed) {
                finish_reason = "cancelled".into();
                break;
            }
            if self.eos_token_ids.contains(&cur_tok) {
                finish_reason = "stop".into();
                break;
            }
            let piece = self.tokenizer.decode(&[cur_tok], false).unwrap_or_default();
            generated_ids.push(cur_tok);
            ctx_tokens.push(cur_tok);
            generated_text.push_str(&piece);
            on_token(cur_tok, &piece);
            if generated_ids.len() >= params.max_tokens {
                break;
            }

            // Propose up to `draft_k` n-gram lookup draft tokens (100% zero extra model weight cost on API!)
            let drafts = propose_ngram_draft(&ctx_tokens, draft_k.min(params.max_tokens - generated_ids.len()));
            let committed_kv_len = ctx_tokens.len() - 1; // KV currently has positions 0..committed_kv_len

            if drafts.is_empty() {
                // Standard 1-token step
                let t0 = Instant::now();
                seq_no += 1;
                let logits = self.execute_single_token_step(
                    &path,
                    *session_uuid.as_bytes(),
                    *path_uuid.as_bytes(),
                    &api_kp,
                    &api_pool_l0,
                    &api_pool_l1,
                    cur_tok,
                    committed_kv_len as u32,
                    true,
                    false,
                    seq_no,
                    input_mode,
                    domain_bits,
                )?;
                per_token_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                cur_tok = sample_next_token(&logits, params, &mut rng);
            } else {
                // Execute `cur_tok` + `drafts` speculatively, verify exact target agreement, then Commit/Rollback KV!
                let t0 = Instant::now();
                spec_proposed += drafts.len();
                let mut cand_seq = Vec::with_capacity(1 + drafts.len());
                cand_seq.push(cur_tok);
                cand_seq.extend_from_slice(&drafts);

                let mut verified_next = Vec::with_capacity(cand_seq.len());
                for (offset, &tok) in cand_seq.iter().enumerate() {
                    seq_no += 1;
                    let logits = self.execute_single_token_step(
                        &path,
                        *session_uuid.as_bytes(),
                        *path_uuid.as_bytes(),
                        &api_kp,
                        &api_pool_l0,
                        &api_pool_l1,
                        tok,
                        (committed_kv_len + offset) as u32,
                        true,
                        offset > 0,
                        seq_no,
                        input_mode,
                        domain_bits,
                    )?;
                    verified_next.push(sample_next_token(&logits, params, &mut rng));
                }

                // Exact greedy/target acceptance check
                let mut accepted = 0usize;
                for i in 0..drafts.len() {
                    if verified_next[i] == drafts[i] {
                        accepted += 1;
                    } else {
                        break;
                    }
                }
                spec_accepted += accepted;

                // Commit accepted prefix OR rollback rejected speculative KV entries (strictly never reusing preprocessing!)
                let target_kv_len = committed_kv_len + 1 + accepted;
                let is_rollback = accepted < drafts.len();
                let commit_payload = serde_json::to_vec(&SpecCommitPayload {
                    session_id: session_id.clone(),
                    route_epoch: path.route_epoch,
                    commit_len: target_kv_len,
                    is_rollback,
                })?;
                for lane in &path.lanes {
                    let entry = &lane.stages[0];
                    let (tc, _) = api_pool_l0.send_and_recv(
                        &entry.p2p_endpoint,
                        P2pMsgTag::SpecCommitRollback,
                        &commit_payload,
                    )?;
                    ensure!(tc == P2pMsgTag::ControlAck);
                }

                let step_ms = t0.elapsed().as_secs_f64() * 1000.0;
                // Emit all accepted draft tokens!
                let mut stopped = false;
                for i in 0..accepted {
                    if generated_ids.len() >= params.max_tokens {
                        stopped = true;
                        break;
                    }
                    let dtok = drafts[i];
                    if self.eos_token_ids.contains(&dtok) {
                        finish_reason = "stop".into();
                        stopped = true;
                        break;
                    }
                    let p = self.tokenizer.decode(&[dtok], false).unwrap_or_default();
                    generated_ids.push(dtok);
                    ctx_tokens.push(dtok);
                    generated_text.push_str(&p);
                    on_token(dtok, &p);
                    per_token_ms.push(step_ms / (accepted + 1) as f64);
                }
                if stopped {
                    break;
                }
                per_token_ms.push(step_ms / (accepted + 1) as f64);
                cur_tok = verified_next[accepted];
            }
        }

        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let coord_decode_reqs = self
            .planner
            .stats()
            .control_plane_requests_total
            .saturating_sub(coord_reqs_after_init);
        let mut receipts_verified = 0u64;
        for w in self.workers.values() {
            for r in w.receipts_for(&session_id) {
                self.planner.record_receipt(r)?;
                receipts_verified += 1;
            }
        }
        let mut worker_p2p_bytes_total = 0u64;
        let mut mpc_rounds_total = 0u64;
        let mut worker_artifact_reloads = 0u64;
        for w in self.workers.values() {
            let (s, r, rounds, _, _) = w.telemetry.link_metrics.snapshot();
            worker_p2p_bytes_total += s + r;
            mpc_rounds_total += rounds;
            worker_artifact_reloads += w.telemetry.artifact_reloads.load(Ordering::Relaxed);
        }
        mpc_rounds_total /= 2;
        let _ = self.cancel_all(&path, &api_pool_l0);
        let _ = self.planner.cancel_path(&path.path_id);

        let (api_sent, api_recv, _, _, _) = api_metrics.snapshot();
        let decode_tok_s = if decode_ms > 0.0 && !per_token_ms.is_empty() {
            (per_token_ms.len() as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };
        Ok(GenerationReport {
            session_id,
            path_id: path.path_id,
            model_id: self.manifest.model_id.clone(),
            input_mode,
            prompt_tokens: prompt_ids.len(),
            generated_tokens: generated_ids.len(),
            generated_token_ids: generated_ids,
            generated_text,
            finish_reason,
            ttft_ms,
            prefill_ms,
            decode_ms,
            total_ms,
            decode_tok_s,
            per_token_latencies_ms: per_token_ms,
            p50_ms: 0.0,
            p95_ms: 0.0,
            p99_ms: 0.0,
            api_bytes_sent: api_sent,
            api_bytes_recv: api_recv,
            worker_p2p_bytes_total,
            mpc_rounds_total,
            coordinator_payload_bytes: self.planner.stats().inference_payload_bytes_relayed,
            coordinator_decode_requests: coord_decode_reqs,
            worker_artifact_reloads,
            window_renewals: 0,
            failovers_recovered: 0,
            failover_recovery_ms: 0.0,
            receipts_verified,
            speculative_accepted: spec_accepted,
            speculative_proposed: spec_proposed,
            first_token_top5,
        })
    }
}

/// Prompt-lookup n-gram drafter (looks for longest suffix match in context to propose up to `k` tokens).
fn propose_ngram_draft(ctx: &[u32], k: usize) -> Vec<u32> {
    if k == 0 || ctx.len() < 4 {
        return Vec::new();
    }
    for gram in [3usize, 2] {
        if ctx.len() <= gram {
            continue;
        }
        let tail = &ctx[ctx.len() - gram..];
        for i in (0..ctx.len() - gram).rev() {
            if &ctx[i..i + gram] == tail {
                let start = i + gram;
                let end = (start + k).min(ctx.len());
                if start < end {
                    return ctx[start..end].to_vec();
                }
            }
        }
    }
    Vec::new()
}

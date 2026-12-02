//! Persistent Resident Shard Worker Server (`latent0-shard serve`) & File Executor (`latent0-shard execute`).
//!
//! Production invariants:
//! - Compiled `L0PKSH02` weights are verified (Ed25519 + SHA-256) and loaded into RAM **ONCE** at startup
//!   (`artifact_reloads == 0` across all tokens!).
//! - Persistent TCP connections are reused across tokens (no per-token process restart, no weight reloads,
//!   no temporary activation files!).
//! - Every worker maintains a session-scoped state machine (`SessionLifecycle`) with colocated
//!   `ProtectedKvCache` shares, strict `HandoffValidator`, monotonic `PartyPreprocess`, and chained
//!   Ed25519-signed `SignedShardReceipt`s.
//! - Workers communicate directly peer-to-peer (`A_i <-> B_i` for 2PC MPC, `A_i -> A_{i+1}` for `L0HOP002`,
//!   `A_{last} -> API` for `L0RESP02`) with **0 B** relayed through the coordinator!

use crate::artifact::CompiledShard;
use crate::coordinator_planner::ControlPlanePlanner;
use crate::fss::DpfKey;
use crate::hpke::{HpkeKeypair, from_hex_32, to_hex};
use crate::mpc2p::{PartyPreprocess, ProtectedKvCache, mpc_execute_shard_step};
use crate::p2p::{
    LinkMetrics, MpcPeerChannel, P2pMsgTag, PersistentConnPool, TcpPeerChannel, read_frame,
    write_frame,
};
use crate::wire::{
    FLAG_DPF_EMBEDDING, FLAG_SPECULATIVE, FrameHeader, HandoffValidator, MAGIC_HOP_V2,
    MAGIC_RESP_V2, SealedFrame, TensorDType, WIRE_VERSION_V2, decode_u64_slice, encode_u64_slice,
    id_hash16,
};
use anyhow::{Context, Result, bail, ensure};
use ed25519_dalek::{Signature, Signer, SigningKey};
use latent0_proto::execution_path::{
    ExecutionPath, P2pWorkerDescriptor, SignedShardReceipt, StageAssignment, TrustDomain,
};
use rand::rngs::OsRng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

/// Explicit session-scoped worker state machine (§10).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SessionLifecycle {
    Init,
    Prefill,
    Decode,
    Speculative,
    Committed,
    RolledBack,
    Migrated,
    Cancelled,
    Failed,
    Expired,
}

/// Control payload sent by Trusted API to initialize a worker for an `ExecutionPath` session.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SessionInitPayload {
    pub path: ExecutionPath,
    pub party_id: u8,
    pub stage_index: u16,
    /// Peer MPC listener endpoint (`Party 1` binds & accepts; `Party 0` connects to it!).
    pub peer_mpc_addr: String,
    /// Per-session preprocessing seed tag (local in-process dealer registry key when running
    /// on one host, or explicit dealer stream ID). Neither party ever sees the other's shares!
    pub dealer_channel_id: String,
    /// Optional emulated RTT (ms) on peer MPC & hop links for reproducible WAN benchmarks.
    pub emulated_rtt_ms: u64,
}

/// Control payload for `SpecCommitRollback`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpecCommitPayload {
    pub session_id: String,
    pub route_epoch: u64,
    pub commit_len: usize,
    pub is_rollback: bool,
}

/// Control payload for `ExportCheckpoint` / `ImportCheckpoint`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CheckpointTransferPayload {
    pub session_id: String,
    pub route_epoch: u64,
    /// HPKE-encrypted `ProtectedKvCache` share bytes (sealed to standby worker's X25519 pk!).
    pub hpke_enc: [u8; 32],
    pub encrypted_kv: Vec<u8>,
    pub committed_seq: u64,
}

/// Global local dealer registry so local multi-server tests/deployments can attach each
/// party's independent `PartyPreprocess` queue (Party 0 ONLY gets P0 queue, Party 1 ONLY gets P1!).
static LOCAL_PREP_QUEUES: std::sync::OnceLock<Mutex<HashMap<String, PartyPreprocess>>> =
    std::sync::OnceLock::new();

pub fn register_party_preprocess(channel_key: String, prep: PartyPreprocess) {
    LOCAL_PREP_QUEUES
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap()
        .insert(channel_key, prep);
}

fn take_party_preprocess(channel_key: &str) -> Result<PartyPreprocess> {
    LOCAL_PREP_QUEUES
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap()
        .remove(channel_key)
        .ok_or_else(|| anyhow::anyhow!("missing preprocessing queue for channel '{channel_key}'"))
}

struct WorkerSessionState {
    lifecycle: SessionLifecycle,
    path: ExecutionPath,
    stage: StageAssignment,
    validator: HandoffValidator,
    kv_cache: ProtectedKvCache,
    prep: PartyPreprocess,
    peer_channel: TcpPeerChannel,
    downstream_pool: PersistentConnPool,
    outgoing_seq: u64,
    prev_receipt_hash: [u8; 32],
    receipts: Vec<SignedShardReceipt>,
    cancelled: Arc<AtomicBool>,
}

/// Live telemetry exposed by a `ShardWorkerServer`.
#[derive(Default, Debug)]
pub struct WorkerTelemetry {
    pub artifact_reloads: AtomicU64,
    pub tokens_executed: AtomicU64,
    pub failovers_imported: AtomicU64,
    pub sessions_initialized: AtomicU64,
    pub link_metrics: Arc<LinkMetrics>,
}

/// Persistent resident compiled-shard worker server (`latent0-shard serve`).
pub struct ShardWorkerServer {
    pub worker_id: String,
    pub trust_domain: TrustDomain,
    pub ed25519_sk: SigningKey,
    pub hpke_kp: HpkeKeypair,
    pub coordinator_pk: [u8; 32],
    pub shard: Arc<CompiledShard>,
    pub shard_file_size: u64,
    pub listen_addr: SocketAddr,
    pub mpc_listen_addr: SocketAddr,
    pub telemetry: Arc<WorkerTelemetry>,
    shutdown: Arc<AtomicBool>,
    sessions: Arc<Mutex<HashMap<String, Arc<Mutex<WorkerSessionState>>>>>,
    handle: Option<thread::JoinHandle<()>>,
    mpc_listener_handle: Arc<Mutex<Option<TcpListener>>>,
}

impl ShardWorkerServer {
    /// Start a live persistent TCP worker server with the verified `L0PKSH02` shard resident in RAM.
    pub fn start(
        worker_id: impl Into<String>,
        trust_domain: TrustDomain,
        shard: Arc<CompiledShard>,
        shard_file_size: u64,
        coordinator_pk: [u8; 32],
        bind_addr: &str,
    ) -> Result<Self> {
        let worker_id = worker_id.into();
        let mut ed_seed = [0u8; 32];
        rand::RngCore::fill_bytes(&mut OsRng, &mut ed_seed);
        let ed25519_sk = SigningKey::from_bytes(&ed_seed);
        let hpke_kp = HpkeKeypair::generate(&mut OsRng);

        let listener = TcpListener::bind(bind_addr)
            .with_context(|| format!("binding worker {worker_id} on {bind_addr}"))?;
        listener.set_nonblocking(true)?;
        let listen_addr = listener.local_addr()?;

        let mpc_listener = TcpListener::bind("127.0.0.1:0")?;
        let mpc_listen_addr = mpc_listener.local_addr()?;
        let mpc_listener_arc = Arc::new(Mutex::new(Some(mpc_listener)));

        let telemetry = Arc::new(WorkerTelemetry::default());
        let shutdown = Arc::new(AtomicBool::new(false));
        let sessions: Arc<Mutex<HashMap<String, Arc<Mutex<WorkerSessionState>>>>> =
            Arc::new(Mutex::new(HashMap::new()));

        let ctx = Arc::new(ServerCtx {
            worker_id: worker_id.clone(),
            ed25519_sk: ed25519_sk.clone(),
            hpke_kp: hpke_kp.clone(),
            coordinator_pk,
            shard: shard.clone(),
            telemetry: telemetry.clone(),
            shutdown: shutdown.clone(),
            sessions: sessions.clone(),
            mpc_listener: mpc_listener_arc.clone(),
        });

        let sh_flag = shutdown.clone();
        let handle = thread::spawn(move || {
            while !sh_flag.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_nodelay(true);
                        let c = ctx.clone();
                        thread::spawn(move || {
                            let _ = handle_connection(stream, c);
                        });
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(std::time::Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
        });

        Ok(Self {
            worker_id,
            trust_domain,
            ed25519_sk,
            hpke_kp,
            coordinator_pk,
            shard,
            shard_file_size,
            listen_addr,
            mpc_listen_addr,
            telemetry,
            shutdown,
            sessions,
            handle: Some(handle),
            mpc_listener_handle: mpc_listener_arc,
        })
    }

    /// Build the control-plane `P2pWorkerDescriptor` to register with the Coordinator.
    pub fn descriptor(&self, pool_ids: Vec<String>, rtt_ms_estimate: f64) -> P2pWorkerDescriptor {
        P2pWorkerDescriptor {
            worker_id: self.worker_id.clone(),
            trust_domain: self.trust_domain.clone(),
            ed25519_pk_hex: to_hex(self.ed25519_sk.verifying_key().as_bytes()),
            x25519_pk_hex: to_hex(&self.hpke_kp.pk),
            p2p_endpoint: self.listen_addr.to_string(),
            target_abi: self.shard.header.target_abi.clone(),
            max_memory_bytes: 8 << 30,
            free_memory_bytes: 6 << 30,
            max_sessions: 16,
            active_sessions: self.sessions.lock().unwrap().len() as u32,
            pool_ids,
            public_opted_in: true,
            artifacts: vec![self.shard.header.to_artifact_ref(self.shard_file_size, true)],
            gpu_capabilities: Vec::new(),
            rtt_ms_estimate,
            healthy: !self.shutdown.load(Ordering::Relaxed),
            last_heartbeat_unix_ms: 0,
        }
    }

    /// Simulate an abrupt worker crash (kills listener & drops all active sessions immediately!).
    pub fn crash_stop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        for s in self.sessions.lock().unwrap().values() {
            if let Ok(mut st) = s.try_lock() {
                st.lifecycle = SessionLifecycle::Failed;
                st.cancelled.store(true, Ordering::SeqCst);
            }
        }
        self.sessions.lock().unwrap().clear();
        self.mpc_listener_handle.lock().unwrap().take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }

    /// Export a session's encrypted protected KV-cache checkpoint directly (for failover recovery).
    pub fn export_encrypted_checkpoint(
        &self,
        session_id: &str,
        standby_x25519_pk: &[u8; 32],
    ) -> Result<CheckpointTransferPayload> {
        let sess_arc = self
            .sessions
            .lock()
            .unwrap()
            .get(session_id)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("session {session_id} not found on {}", self.worker_id))?;
        let st = sess_arc.lock().unwrap();
        let kv_bytes = st.kv_cache.to_bytes();
        let aad = format!("latent0:kv-ckpt:{session_id}:{}", st.path.route_epoch);
        let (enc, ct) = crate::hpke::seal_base(
            &mut OsRng,
            standby_x25519_pk,
            b"latent0-ckpt-v2",
            aad.as_bytes(),
            &kv_bytes,
        )?;
        Ok(CheckpointTransferPayload {
            session_id: session_id.to_string(),
            route_epoch: st.path.route_epoch,
            hpke_enc: enc,
            encrypted_kv: ct,
            committed_seq: st.validator.last_accepted_seq,
        })
    }

    /// Retrieve all Ed25519-signed execution receipts produced for `session_id`.
    pub fn receipts_for(&self, session_id: &str) -> Vec<SignedShardReceipt> {
        self.sessions
            .lock()
            .unwrap()
            .get(session_id)
            .map(|a| a.lock().unwrap().receipts.clone())
            .unwrap_or_default()
    }
}

impl Drop for ShardWorkerServer {
    fn drop(&mut self) {
        self.crash_stop();
    }
}

struct ServerCtx {
    worker_id: String,
    ed25519_sk: SigningKey,
    hpke_kp: HpkeKeypair,
    coordinator_pk: [u8; 32],
    shard: Arc<CompiledShard>,
    telemetry: Arc<WorkerTelemetry>,
    shutdown: Arc<AtomicBool>,
    sessions: Arc<Mutex<HashMap<String, Arc<Mutex<WorkerSessionState>>>>>,
    mpc_listener: Arc<Mutex<Option<TcpListener>>>,
}

fn handle_connection(mut stream: TcpStream, ctx: Arc<ServerCtx>) -> Result<()> {
    while !ctx.shutdown.load(Ordering::Relaxed) {
        let (tag, payload) = match read_frame(&mut stream, 128 * 1024 * 1024, Some(&ctx.telemetry.link_metrics)) {
            Ok(v) => v,
            Err(_) => break,
        };
        let reply = match tag {
            P2pMsgTag::SessionInit => handle_session_init(&payload, &ctx),
            P2pMsgTag::HopFrame => handle_hop_frame(&payload, &ctx),
            P2pMsgTag::RenewWindow => handle_renew_window(&payload, &ctx),
            P2pMsgTag::SpecCommitRollback => handle_spec_commit(&payload, &ctx),
            P2pMsgTag::ImportCheckpoint => handle_import_checkpoint(&payload, &ctx),
            P2pMsgTag::CancelSession => handle_cancel_session(&payload, &ctx),
            other => Err(anyhow::anyhow!("unexpected P2P message tag {other:?}")),
        };
        match reply {
            Ok((rtag, rbytes)) => {
                write_frame(&mut stream, rtag, &rbytes, Some(&ctx.telemetry.link_metrics))?;
            }
            Err(e) => {
                let msg = format!("{e:#}");
                let _ = write_frame(
                    &mut stream,
                    P2pMsgTag::ControlErr,
                    msg.as_bytes(),
                    Some(&ctx.telemetry.link_metrics),
                );
            }
        }
    }
    Ok(())
}

fn handle_session_init(payload: &[u8], ctx: &ServerCtx) -> Result<(P2pMsgTag, Vec<u8>)> {
    let init: SessionInitPayload = serde_json::from_slice(payload)?;
    // 1. Cryptographically verify Coordinator's Ed25519 signature & cross-lane trust-domain independence!
    ControlPlanePlanner::verify_path_signature(&init.path, &ctx.coordinator_pk)
        .context("rejecting unverified ExecutionPath")?;
    let stage = init
        .path
        .stage_for(init.party_id, init.stage_index)
        .ok_or_else(|| anyhow::anyhow!("stage not found in ExecutionPath"))?
        .clone();
    ensure!(
        stage.worker_id == ctx.worker_id,
        "ExecutionPath stage assigned to {}, not {}",
        stage.worker_id,
        ctx.worker_id
    );
    ensure!(
        stage.artifact_id == ctx.shard.header.artifact_id,
        "loaded artifact {} != ExecutionPath artifact {}",
        ctx.shard.header.artifact_id,
        stage.artifact_id
    );

    let prep = take_party_preprocess(&init.dealer_channel_id)?;
    let cancelled = Arc::new(AtomicBool::new(false));

    // Establish persistent direct TCP 2PC MPC channel between Lane 0 and Lane 1!
    let peer_channel = if init.party_id == 0 {
        TcpPeerChannel::connect_to(
            &init.peer_mpc_addr,
            0,
            init.emulated_rtt_ms,
            ctx.telemetry.link_metrics.clone(),
            cancelled.clone(),
        )?
    } else {
        let listener_guard = ctx.mpc_listener.lock().unwrap();
        let listener = listener_guard
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("worker MPC listener closed"))?;
        TcpPeerChannel::accept_from(
            listener,
            1,
            init.emulated_rtt_ms,
            ctx.telemetry.link_metrics.clone(),
            cancelled.clone(),
        )?
    };

    let sess_uuid = uuid::Uuid::parse_str(&init.path.session_id)?;
    let path_uuid = uuid::Uuid::parse_str(&init.path.path_id)?;
    let validator = HandoffValidator {
        expected_session_id: *sess_uuid.as_bytes(),
        expected_path_id: *path_uuid.as_bytes(),
        active_route_epoch: init.path.route_epoch,
        expected_stage_index: init.stage_index,
        expected_party_id: init.party_id,
        expected_source_hash: id_hash16(&stage.permitted_predecessor),
        expected_dest_hash: id_hash16(&ctx.worker_id),
        expected_artifact_hash: id_hash16(&ctx.shard.header.artifact_id),
        window_start_pos: init.path.window_start_pos,
        window_end_pos: init.path.window_end_pos,
        last_accepted_seq: 0,
    };

    let kv_layout = &ctx.shard.header.kv_cache_layout;
    let kv_cache = ProtectedKvCache::new(
        kv_layout.num_layers,
        kv_layout.num_kv_heads,
        kv_layout.head_dim,
    );

    let state = WorkerSessionState {
        lifecycle: SessionLifecycle::Init,
        path: init.path.clone(),
        stage,
        validator,
        kv_cache,
        prep,
        peer_channel,
        downstream_pool: PersistentConnPool::new(
            init.emulated_rtt_ms,
            ctx.telemetry.link_metrics.clone(),
        ),
        outgoing_seq: 0,
        prev_receipt_hash: [0u8; 32],
        receipts: Vec::new(),
        cancelled,
    };

    ctx.sessions
        .lock()
        .unwrap()
        .insert(init.path.session_id.clone(), Arc::new(Mutex::new(state)));
    ctx.telemetry.sessions_initialized.fetch_add(1, Ordering::Relaxed);
    Ok((P2pMsgTag::SessionInitAck, b"ok".to_vec()))
}

fn handle_renew_window(payload: &[u8], ctx: &ServerCtx) -> Result<(P2pMsgTag, Vec<u8>)> {
    let new_path: ExecutionPath = serde_json::from_slice(payload)?;
    ControlPlanePlanner::verify_path_signature(&new_path, &ctx.coordinator_pk)?;
    let sess_arc = ctx
        .sessions
        .lock()
        .unwrap()
        .get(&new_path.session_id)
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("unknown session for renew"))?;
    let mut st = sess_arc.lock().unwrap();
    ensure!(new_path.route_epoch >= st.path.route_epoch, "cannot downgrade route_epoch");
    st.validator.active_route_epoch = new_path.route_epoch;
    st.validator.window_start_pos = new_path.window_start_pos;
    st.validator.window_end_pos = new_path.window_end_pos;
    if let Some(updated_stage) = new_path.stage_for(st.stage.party_id, st.stage.stage_index) {
        st.validator.expected_source_hash = id_hash16(&updated_stage.permitted_predecessor);
        st.stage = updated_stage.clone();
    }
    st.path = new_path;
    Ok((P2pMsgTag::ControlAck, b"renewed".to_vec()))
}

fn handle_spec_commit(payload: &[u8], ctx: &ServerCtx) -> Result<(P2pMsgTag, Vec<u8>)> {
    let req: SpecCommitPayload = serde_json::from_slice(payload)?;
    let sess_arc = ctx
        .sessions
        .lock()
        .unwrap()
        .get(&req.session_id)
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("unknown session for spec commit"))?;
    let mut st = sess_arc.lock().unwrap();
    ensure!(req.route_epoch == st.path.route_epoch, "epoch mismatch on spec commit");
    if req.is_rollback {
        st.kv_cache.rollback(req.commit_len);
        // CRITICAL SECURITY INVARIANT: strictly advance preprocessing cursor on rollback!
        st.prep.advance_on_rollback();
        st.lifecycle = SessionLifecycle::RolledBack;
    } else {
        st.kv_cache.commit(req.commit_len);
        st.lifecycle = SessionLifecycle::Committed;
    }
    // Forward commit/rollback directly downstream along the lane!
    if st.stage.permitted_successor != "api" {
        if let Some(next_stage) = st.path.stage_for(st.stage.party_id, st.stage.stage_index + 1) {
            let (tag, r) = st.downstream_pool.send_and_recv(
                &next_stage.p2p_endpoint,
                P2pMsgTag::SpecCommitRollback,
                payload,
            )?;
            ensure!(tag == P2pMsgTag::ControlAck, "downstream spec commit failed: {}", String::from_utf8_lossy(&r));
        }
    }
    Ok((P2pMsgTag::ControlAck, b"ok".to_vec()))
}

fn handle_import_checkpoint(payload: &[u8], ctx: &ServerCtx) -> Result<(P2pMsgTag, Vec<u8>)> {
    let ckpt: CheckpointTransferPayload = serde_json::from_slice(payload)?;
    let sess_arc = ctx
        .sessions
        .lock()
        .unwrap()
        .get(&ckpt.session_id)
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("unknown session for checkpoint import"))?;
    let mut st = sess_arc.lock().unwrap();
    let aad = format!("latent0:kv-ckpt:{}:{}", ckpt.session_id, ckpt.route_epoch);
    let plain_kv_share = crate::hpke::open_base(
        &ckpt.hpke_enc,
        &ctx.hpke_kp.sk,
        b"latent0-ckpt-v2",
        aad.as_bytes(),
        &ckpt.encrypted_kv,
    )?;
    st.kv_cache = ProtectedKvCache::from_bytes(&plain_kv_share)?;
    st.validator.last_accepted_seq = ckpt.committed_seq;
    st.outgoing_seq = ckpt.committed_seq;
    st.lifecycle = SessionLifecycle::Migrated;
    ctx.telemetry.failovers_imported.fetch_add(1, Ordering::Relaxed);
    Ok((P2pMsgTag::ControlAck, b"imported".to_vec()))
}

fn handle_cancel_session(payload: &[u8], ctx: &ServerCtx) -> Result<(P2pMsgTag, Vec<u8>)> {
    let session_id = String::from_utf8(payload.to_vec())?;
    if let Some(sess_arc) = ctx.sessions.lock().unwrap().remove(&session_id) {
        let mut st = sess_arc.lock().unwrap();
        st.cancelled.store(true, Ordering::SeqCst);
        st.lifecycle = SessionLifecycle::Cancelled;
        st.prep.wipe_unused();
    }
    Ok((P2pMsgTag::ControlAck, b"cancelled".to_vec()))
}

fn handle_hop_frame(payload: &[u8], ctx: &ServerCtx) -> Result<(P2pMsgTag, Vec<u8>)> {
    let t0 = Instant::now();
    let frame = SealedFrame::from_bytes(payload)?;
    let sess_id = uuid::Uuid::from_bytes(frame.header.session_id).to_string();

    let sess_arc = ctx
        .sessions
        .lock()
        .unwrap()
        .get(&sess_id)
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("unknown or cancelled session {sess_id}"))?;
    let mut st = sess_arc.lock().unwrap();
    ensure!(
        !matches!(st.lifecycle, SessionLifecycle::Cancelled | SessionLifecycle::Failed | SessionLifecycle::Expired),
        "session {sess_id} is in terminal state {:?}",
        st.lifecycle
    );

    // 1. Validate execution metadata BEFORE decrypting!
    st.validator.validate_and_advance(&frame.header)?;

    // 2. Decrypt L0HOP002 via RFC 9180 HPKE (binds all 128 bytes of metadata as AAD!)
    let plain_share_bytes = frame.open(&ctx.hpke_kp.sk)?;
    let input_digest: [u8; 32] = Sha256::digest(&plain_share_bytes).into();

    let is_dpf = (frame.header.flags & FLAG_DPF_EMBEDDING) != 0
        || frame.header.tensor_dtype == TensorDType::DpfEmbeddingKey;
    let is_spec = (frame.header.flags & FLAG_SPECULATIVE) != 0;
    let compute_logits = frame.header.batch_pos == 1; // 1 = emit logits, 0 = prefill KV-only token

    st.lifecycle = if is_spec {
        SessionLifecycle::Speculative
    } else if !compute_logits {
        SessionLifecycle::Prefill
    } else {
        SessionLifecycle::Decode
    };

    // 3. Execute real 2PC MPC shard operators on resident L0PKSH02 weights!
    let party_id = st.stage.party_id;
    let token_pos = frame.header.token_pos as usize;
    let out_shares = {
        let WorkerSessionState {
            kv_cache,
            prep,
            peer_channel,
            ..
        } = &mut *st;
        if is_dpf {
            let dpf = DpfKey::from_bytes(&plain_share_bytes)?;
            mpc_execute_shard_step(
                party_id,
                &ctx.shard,
                Some(&dpf),
                None,
                token_pos,
                compute_logits,
                kv_cache,
                prep,
                peer_channel,
            )?
        } else {
            let h_in = decode_u64_slice(&plain_share_bytes)?;
            mpc_execute_shard_step(
                party_id,
                &ctx.shard,
                None,
                Some(&h_in),
                token_pos,
                compute_logits,
                kv_cache,
                prep,
                peer_channel,
            )?
        }
    };
    ctx.telemetry.tokens_executed.fetch_add(1, Ordering::Relaxed);

    let out_bytes = encode_u64_slice(&out_shares);
    let output_digest: [u8; 32] = Sha256::digest(&out_bytes).into();
    let exec_us = t0.elapsed().as_micros() as u64;

    // 4. Emit chained Ed25519-signed execution receipt (accountability, NOT a mathematical proof!)
    let mut receipt = SignedShardReceipt {
        session_id: sess_id.clone(),
        path_id: st.path.path_id.clone(),
        route_epoch: st.path.route_epoch,
        party_id,
        stage_index: st.stage.stage_index,
        worker_id: ctx.worker_id.clone(),
        artifact_id: ctx.shard.header.artifact_id.clone(),
        token_pos: frame.header.token_pos,
        sequence_no: frame.header.sequence_no,
        input_digest_hex: to_hex(&input_digest),
        output_digest_hex: to_hex(&output_digest),
        prev_receipt_hash_hex: to_hex(&st.prev_receipt_hash),
        exec_us,
        worker_ed25519_pk_hex: to_hex(ctx.ed25519_sk.verifying_key().as_bytes()),
        signature_hex: String::new(),
    };
    let r_dig = receipt.canonical_signing_digest();
    let r_sig: Signature = ctx.ed25519_sk.sign(&r_dig);
    receipt.signature_hex = to_hex(&r_sig.to_bytes());
    let mut nh = Sha256::new();
    nh.update(&r_sig.to_bytes());
    nh.update(&output_digest);
    st.prev_receipt_hash = nh.finalize().into();
    st.receipts.push(receipt);

    // 5. Either forward directly to successor worker (`L0HOP002`) OR seal final `L0RESP02` to Trusted API!
    st.outgoing_seq += 1;
    if st.stage.permitted_successor == "api" {
        let api_pk = from_hex_32(&st.path.api_recipient_x25519_pk_hex)?;
        let resp_hdr = FrameHeader {
            magic: *MAGIC_RESP_V2,
            version: WIRE_VERSION_V2,
            flags: frame.header.flags & FLAG_SPECULATIVE,
            session_id: frame.header.session_id,
            path_id: frame.header.path_id,
            route_epoch: st.path.route_epoch,
            token_pos: frame.header.token_pos,
            batch_pos: frame.header.batch_pos,
            stage_index: st.stage.stage_index,
            party_id,
            tensor_dtype: TensorDType::Z64LogitShare,
            source_id_hash: id_hash16(&ctx.worker_id),
            dest_id_hash: id_hash16("api"),
            artifact_id_hash: id_hash16(&ctx.shard.header.artifact_id),
            tensor_dim0: 1,
            tensor_dim1: out_shares.len() as u32,
            sequence_no: st.outgoing_seq,
        };
        let sealed = SealedFrame::seal(&mut OsRng, resp_hdr, &api_pk, &out_bytes)?;
        Ok((P2pMsgTag::RespFrame, sealed.to_bytes()))
    } else {
        let next_stage = st
            .path
            .stage_for(party_id, st.stage.stage_index + 1)
            .ok_or_else(|| anyhow::anyhow!("missing successor stage in ExecutionPath"))?
            .clone();
        let next_pk = from_hex_32(&next_stage.worker_x25519_pk_hex)?;
        let hop_hdr = FrameHeader {
            magic: *MAGIC_HOP_V2,
            version: WIRE_VERSION_V2,
            flags: frame.header.flags & FLAG_SPECULATIVE,
            session_id: frame.header.session_id,
            path_id: frame.header.path_id,
            route_epoch: st.path.route_epoch,
            token_pos: frame.header.token_pos,
            batch_pos: frame.header.batch_pos,
            stage_index: next_stage.stage_index,
            party_id,
            tensor_dtype: TensorDType::Z64AdditiveShare,
            source_id_hash: id_hash16(&ctx.worker_id),
            dest_id_hash: id_hash16(&next_stage.worker_id),
            artifact_id_hash: id_hash16(&next_stage.artifact_id),
            tensor_dim0: 1,
            tensor_dim1: out_shares.len() as u32,
            sequence_no: st.outgoing_seq,
        };
        let sealed_hop = SealedFrame::seal(&mut OsRng, hop_hdr, &next_pk, &out_bytes)?;
        let hop_bytes = sealed_hop.to_bytes();
        // Direct worker-to-worker P2P forwarding (0 bytes through coordinator!)
        let (rtag, rbytes) = st.downstream_pool.send_and_recv(
            &next_stage.p2p_endpoint,
            P2pMsgTag::HopFrame,
            &hop_bytes,
        )?;
        if rtag == P2pMsgTag::ControlErr {
            bail!("downstream worker {} error: {}", next_stage.worker_id, String::from_utf8_lossy(&rbytes));
        }
        Ok((rtag, rbytes))
    }
}

/// Offline / reproducible file-based shard execution (`latent0-shard execute --shard ... --input ... --output ...`).
/// Decrypts an input `L0HOP002` file, runs linear projection / shard verification, and writes sealed `L0RESP02`/`L0HOP002`.
pub fn execute_shard_file(
    shard_path: &Path,
    input_path: &Path,
    output_path: &Path,
    worker_sk: &[u8; 32],
    recipient_pk: &[u8; 32],
    peer_channel: &mut dyn MpcPeerChannel,
    prep: &mut PartyPreprocess,
) -> Result<usize> {
    let shard = CompiledShard::load_verified(shard_path, None)?;
    let raw_in = std::fs::read(input_path)?;
    let frame = SealedFrame::from_bytes(&raw_in)?;
    let plain = frame.open(worker_sk)?;
    let is_dpf = (frame.header.flags & FLAG_DPF_EMBEDDING) != 0;
    let mut kv = ProtectedKvCache::new(
        shard.header.kv_cache_layout.num_layers,
        shard.header.kv_cache_layout.num_kv_heads,
        shard.header.kv_cache_layout.head_dim,
    );
    let out = if is_dpf {
        let dpf = DpfKey::from_bytes(&plain)?;
        mpc_execute_shard_step(
            frame.header.party_id,
            &shard,
            Some(&dpf),
            None,
            frame.header.token_pos as usize,
            true,
            &mut kv,
            prep,
            peer_channel,
        )?
    } else {
        let x = decode_u64_slice(&plain)?;
        mpc_execute_shard_step(
            frame.header.party_id,
            &shard,
            None,
            Some(&x),
            frame.header.token_pos as usize,
            true,
            &mut kv,
            prep,
            peer_channel,
        )?
    };
    let out_bytes = encode_u64_slice(&out);
    let mut out_hdr = frame.header.clone();
    out_hdr.magic = if shard.header.has_lm_head {
        *MAGIC_RESP_V2
    } else {
        *MAGIC_HOP_V2
    };
    out_hdr.tensor_dim1 = out.len() as u32;
    let sealed = SealedFrame::seal(&mut OsRng, out_hdr, recipient_pk, &out_bytes)?;
    let wire = sealed.to_bytes();
    std::fs::write(output_path, &wire)?;
    Ok(wire.len())
}

//! Direct Persistent Authenticated TCP Peer-to-Peer Transport (`crates/latent0-pkshard/src/p2p.rs`).
//!
//! Used for:
//! 1. Direct `Lane A_i <-> Lane B_i` 2PC MPC communication (Beaver, Truncation, DCF, Bit-Prefix).
//! 2. Direct `Stage i -> Stage i+1` `L0HOP002` binary handoffs (NO coordinator relay!).
//! 3. Direct `Terminal Stage -> Trusted API` `L0RESP02` delivery.
//!
//! Features:
//! - Persistent TCP connections with `TCP_NODELAY` (no per-token reconnects!).
//! - Optional symmetric emulated network RTT injection (`rtt_ms`) for reproducible local WAN
//!   benchmarking across `0, 5, 15, 30, 50, 100 ms` without requiring root `tc netem`.
//! - Exact atomic wire-byte and communication-round accounting (actual serialized bytes, not estimates).

use anyhow::{Context, Result, ensure};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Wire message tags on persistent P2P worker connections.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum P2pMsgTag {
    /// Initialize/bind a session with coordinator-signed `ExecutionPath` + preprocessing batch.
    SessionInit = 1,
    /// Acknowledge `SessionInit`.
    SessionInitAck = 2,
    /// `L0HOP002` HPKE-sealed binary activation/DPF handoff.
    HopFrame = 3,
    /// `L0RESP02` HPKE-sealed terminal logit share response.
    RespFrame = 4,
    /// `Lane A <-> Lane B` 2PC MPC batched `u64` exchange (Beaver / Trunc / DCF / Prefix).
    MpcExchange = 5,
    /// Renew rolling token window with updated signed `ExecutionPath`.
    RenewWindow = 6,
    /// Export encrypted protected KV-cache checkpoint for standby failover.
    ExportCheckpoint = 7,
    /// Import encrypted protected KV-cache checkpoint on standby worker.
    ImportCheckpoint = 8,
    /// Commit or rollback speculative KV-cache tokens.
    SpecCommitRollback = 9,
    /// Cancel session and wipe protected state + unused preprocessing material.
    CancelSession = 10,
    /// Generic OK / Error control reply.
    ControlAck = 11,
    ControlErr = 12,
    /// Signed `ShardReceipt` return / query.
    Receipt = 13,
}

impl P2pMsgTag {
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            1 => Ok(Self::SessionInit),
            2 => Ok(Self::SessionInitAck),
            3 => Ok(Self::HopFrame),
            4 => Ok(Self::RespFrame),
            5 => Ok(Self::MpcExchange),
            6 => Ok(Self::RenewWindow),
            7 => Ok(Self::ExportCheckpoint),
            8 => Ok(Self::ImportCheckpoint),
            9 => Ok(Self::SpecCommitRollback),
            10 => Ok(Self::CancelSession),
            11 => Ok(Self::ControlAck),
            12 => Ok(Self::ControlErr),
            13 => Ok(Self::Receipt),
            other => anyhow::bail!("unknown P2pMsgTag {other}"),
        }
    }
}

/// Shared traffic & round metrics across all P2P links.
#[derive(Default, Debug)]
pub struct LinkMetrics {
    pub bytes_sent: AtomicU64,
    pub bytes_recv: AtomicU64,
    pub mpc_rounds: AtomicU64,
    pub hop_frames_sent: AtomicU64,
    pub resp_frames_sent: AtomicU64,
}

impl LinkMetrics {
    pub fn snapshot(&self) -> (u64, u64, u64, u64, u64) {
        (
            self.bytes_sent.load(Ordering::Relaxed),
            self.bytes_recv.load(Ordering::Relaxed),
            self.mpc_rounds.load(Ordering::Relaxed),
            self.hop_frames_sent.load(Ordering::Relaxed),
            self.resp_frames_sent.load(Ordering::Relaxed),
        )
    }
}

/// Low-level framed TCP stream helper (`[tag: u8][len: u32 LE][payload: len bytes]`).
pub fn write_frame(stream: &mut TcpStream, tag: P2pMsgTag, payload: &[u8], metrics: Option<&LinkMetrics>) -> Result<usize> {
    let mut hdr = [0u8; 5];
    hdr[0] = tag as u8;
    hdr[1..5].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    stream.write_all(&hdr)?;
    if !payload.is_empty() {
        stream.write_all(payload)?;
    }
    stream.flush()?;
    let total = 5 + payload.len();
    if let Some(m) = metrics {
        m.bytes_sent.fetch_add(total as u64, Ordering::Relaxed);
        match tag {
            P2pMsgTag::HopFrame => { m.hop_frames_sent.fetch_add(1, Ordering::Relaxed); }
            P2pMsgTag::RespFrame => { m.resp_frames_sent.fetch_add(1, Ordering::Relaxed); }
            _ => {}
        }
    }
    Ok(total)
}

pub fn read_frame(stream: &mut TcpStream, max_bytes: usize, metrics: Option<&LinkMetrics>) -> Result<(P2pMsgTag, Vec<u8>)> {
    let mut hdr = [0u8; 5];
    stream.read_exact(&mut hdr)?;
    let tag = P2pMsgTag::from_u8(hdr[0])?;
    let len = u32::from_le_bytes(hdr[1..5].try_into()?) as usize;
    ensure!(len <= max_bytes, "P2P frame too large: {len} > {max_bytes}");
    let mut payload = vec![0u8; len];
    if len > 0 {
        stream.read_exact(&mut payload)?;
    }
    if let Some(m) = metrics {
        m.bytes_recv.fetch_add((5 + len) as u64, Ordering::Relaxed);
    }
    Ok((tag, payload))
}

/// Abstract bidirectional 2PC peer exchange channel (`Lane A_i <-> Lane B_i`).
/// Supports both real persistent TCP (`TcpPeerChannel`) and in-memory duplex (`MemPeerChannel`)
/// for fast isolated operator unit tests!
pub trait MpcPeerChannel: Send {
    /// Synchronously exchange a vector of `u64` masked values with the peer party (1 round trip!).
    /// Returns the peer's `Vec<u64>` of the exact same length.
    fn exchange_u64(&mut self, outgoing: &[u64]) -> Result<Vec<u64>>;

    /// Synchronously exchange raw bytes (e.g. bit-packed `GF(2)` Beaver openings) in 1 round trip!
    fn exchange_bytes(&mut self, outgoing: &[u8]) -> Result<Vec<u8>>;
}

/// Real persistent TCP peer channel between `Lane A_i` and `Lane B_i` with optional emulated RTT!
pub struct TcpPeerChannel {
    stream: TcpStream,
    party_id: u8,
    /// Emulated one-way network latency = `rtt_ms / 2` (applied once per exchange on Party 0
    /// or half on each side; applying full `rtt_ms` once per round trip is exact!).
    emulated_rtt_ms: u64,
    metrics: Arc<LinkMetrics>,
    cancelled: Arc<AtomicBool>,
}

impl TcpPeerChannel {
    pub fn new(
        stream: TcpStream,
        party_id: u8,
        emulated_rtt_ms: u64,
        metrics: Arc<LinkMetrics>,
        cancelled: Arc<AtomicBool>,
    ) -> Result<Self> {
        stream.set_nodelay(true)?;
        stream.set_read_timeout(Some(Duration::from_secs(60)))?;
        stream.set_write_timeout(Some(Duration::from_secs(60)))?;
        Ok(Self {
            stream,
            party_id,
            emulated_rtt_ms,
            metrics,
            cancelled,
        })
    }

    /// Connect two peers directly over TCP (`Party 0` connects to `Party 1`'s listener).
    pub fn connect_to(
        addr: &str,
        party_id: u8,
        emulated_rtt_ms: u64,
        metrics: Arc<LinkMetrics>,
        cancelled: Arc<AtomicBool>,
    ) -> Result<Self> {
        let mut last_err = None;
        for _ in 0..40 {
            match TcpStream::connect(addr) {
                Ok(s) => return Self::new(s, party_id, emulated_rtt_ms, metrics, cancelled),
                Err(e) => {
                    last_err = Some(e);
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
        }
        Err(anyhow::anyhow!("connect P2P peer {addr}: {:?}", last_err))
    }

    pub fn accept_from(
        listener: &TcpListener,
        party_id: u8,
        emulated_rtt_ms: u64,
        metrics: Arc<LinkMetrics>,
        cancelled: Arc<AtomicBool>,
    ) -> Result<Self> {
        let (s, _) = listener.accept().context("accepting P2P peer connection")?;
        Self::new(s, party_id, emulated_rtt_ms, metrics, cancelled)
    }

    fn check_cancel(&self) -> Result<()> {
        ensure!(!self.cancelled.load(Ordering::Relaxed), "session cancelled");
        Ok(())
    }

    fn apply_emulated_rtt(&self) {
        if self.emulated_rtt_ms > 0 && self.party_id == 0 {
            // Sleep full RTT once per synchronized round-trip barrier (blocks both peers equally!).
            std::thread::sleep(Duration::from_millis(self.emulated_rtt_ms));
        }
    }
}

impl MpcPeerChannel for TcpPeerChannel {
    fn exchange_u64(&mut self, outgoing: &[u64]) -> Result<Vec<u64>> {
        #[cfg(target_endian = "little")]
        let resp = {
            // SAFETY: u64 has no padding and target is little-endian; read-only byte slice view.
            let bytes = unsafe {
                std::slice::from_raw_parts(outgoing.as_ptr() as *const u8, outgoing.len() * 8)
            };
            self.exchange_bytes(bytes)?
        };
        #[cfg(not(target_endian = "little"))]
        let resp = {
            let mut bytes = Vec::with_capacity(outgoing.len() * 8);
            for &v in outgoing {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            self.exchange_bytes(&bytes)?
        };
        ensure!(
            resp.len() == outgoing.len() * 8,
            "MPC peer u64 exchange length mismatch: {} != {}",
            resp.len(),
            outgoing.len() * 8
        );
        let mut out = vec![0u64; outgoing.len()];
        #[cfg(target_endian = "little")]
        unsafe {
            std::ptr::copy_nonoverlapping(resp.as_ptr(), out.as_mut_ptr() as *mut u8, resp.len());
        }
        #[cfg(not(target_endian = "little"))]
        for (i, c) in resp.chunks_exact(8).enumerate() {
            out[i] = u64::from_le_bytes(c.try_into()?);
        }
        Ok(out)
    }

    fn exchange_bytes(&mut self, outgoing: &[u8]) -> Result<Vec<u8>> {
        self.check_cancel()?;
        self.apply_emulated_rtt();
        self.metrics.mpc_rounds.fetch_add(1, Ordering::Relaxed);
        // To prevent TCP send-buffer deadlock on large messages (>256 KB), Party 0 writes then
        // reads while Party 1 reads then writes (or split-thread for huge payloads; sequential
        // P0->P1 then P1->P0 is 100% deadlock-free and still 1 RTT on loopback/emulated RTT!).
        if self.party_id == 0 {
            write_frame(&mut self.stream, P2pMsgTag::MpcExchange, outgoing, Some(&self.metrics))?;
            let (tag, payload) = read_frame(&mut self.stream, 128 * 1024 * 1024, Some(&self.metrics))?;
            ensure!(tag == P2pMsgTag::MpcExchange, "expected MpcExchange, got {tag:?}");
            Ok(payload)
        } else {
            let (tag, payload) = read_frame(&mut self.stream, 128 * 1024 * 1024, Some(&self.metrics))?;
            ensure!(tag == P2pMsgTag::MpcExchange, "expected MpcExchange, got {tag:?}");
            write_frame(&mut self.stream, P2pMsgTag::MpcExchange, outgoing, Some(&self.metrics))?;
            Ok(payload)
        }
    }
}

/// In-memory synchronized channel pair for ultra-fast unit tests of 2PC operators.
pub struct MemPeerChannel {
    tx: std::sync::mpsc::Sender<Vec<u8>>,
    rx: std::sync::mpsc::Receiver<Vec<u8>>,
    pub metrics: Arc<LinkMetrics>,
}

impl MemPeerChannel {
    pub fn pair() -> (Self, Self) {
        let (tx0, rx1) = std::sync::mpsc::channel();
        let (tx1, rx0) = std::sync::mpsc::channel();
        let m0 = Arc::new(LinkMetrics::default());
        let m1 = Arc::new(LinkMetrics::default());
        (
            Self { tx: tx0, rx: rx0, metrics: m0 },
            Self { tx: tx1, rx: rx1, metrics: m1 },
        )
    }
}

impl MpcPeerChannel for MemPeerChannel {
    fn exchange_u64(&mut self, outgoing: &[u64]) -> Result<Vec<u64>> {
        let mut bytes = Vec::with_capacity(outgoing.len() * 8);
        for &v in outgoing {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let resp = self.exchange_bytes(&bytes)?;
        ensure!(resp.len() == bytes.len(), "mem peer len mismatch");
        let mut out = Vec::with_capacity(outgoing.len());
        for c in resp.chunks_exact(8) {
            out.push(u64::from_le_bytes(c.try_into()?));
        }
        Ok(out)
    }

    fn exchange_bytes(&mut self, outgoing: &[u8]) -> Result<Vec<u8>> {
        self.metrics.mpc_rounds.fetch_add(1, Ordering::Relaxed);
        self.metrics.bytes_sent.fetch_add(outgoing.len() as u64, Ordering::Relaxed);
        self.tx.send(outgoing.to_vec()).map_err(|_| anyhow::anyhow!("mem peer closed"))?;
        let resp = self.rx.recv().map_err(|_| anyhow::anyhow!("mem peer closed"))?;
        self.metrics.bytes_recv.fetch_add(resp.len() as u64, Ordering::Relaxed);
        Ok(resp)
    }
}

/// Persistent outbound TCP connection pool (keeps authenticated connections alive across tokens!).
#[derive(Default)]
pub struct PersistentConnPool {
    conns: Mutex<std::collections::HashMap<String, TcpStream>>,
    pub metrics: Arc<LinkMetrics>,
    pub emulated_rtt_ms: u64,
}

impl PersistentConnPool {
    pub fn new(emulated_rtt_ms: u64, metrics: Arc<LinkMetrics>) -> Self {
        Self {
            conns: Mutex::new(std::collections::HashMap::new()),
            metrics,
            emulated_rtt_ms,
        }
    }

    /// Send a frame over a persistent connection (opening once on first use) and read the reply!
    pub fn send_and_recv(
        &self,
        addr: &str,
        tag: P2pMsgTag,
        payload: &[u8],
    ) -> Result<(P2pMsgTag, Vec<u8>)> {
        let mut map = self.conns.lock().unwrap_or_else(|e| e.into_inner());
        let stream = match map.get_mut(addr) {
            Some(s) => s,
            None => {
                let s = TcpStream::connect(addr)
                    .with_context(|| format!("connecting persistent P2P socket to {addr}"))?;
                s.set_nodelay(true)?;
                s.set_read_timeout(Some(Duration::from_secs(120)))?;
                s.set_write_timeout(Some(Duration::from_secs(120)))?;
                map.insert(addr.to_string(), s);
                map.get_mut(addr).unwrap()
            }
        };
        if self.emulated_rtt_ms > 0 {
            std::thread::sleep(Duration::from_millis(self.emulated_rtt_ms));
        }
        if let Err(e) = write_frame(stream, tag, payload, Some(&self.metrics)) {
            map.remove(addr);
            return Err(e);
        }
        match read_frame(stream, 128 * 1024 * 1024, Some(&self.metrics)) {
            Ok(r) => Ok(r),
            Err(e) => {
                map.remove(addr);
                Err(e)
            }
        }
    }

    pub fn drop_conn(&self, addr: &str) {
        self.conns.lock().unwrap_or_else(|e| e.into_inner()).remove(addr);
    }

    pub fn bind_ephemeral_listener() -> Result<(TcpListener, SocketAddr)> {
        let l = TcpListener::bind("127.0.0.1:0")?;
        let addr = l.local_addr()?;
        Ok((l, addr))
    }
}

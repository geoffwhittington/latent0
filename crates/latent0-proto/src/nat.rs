//! Automatic NAT traversal (RFC 5389 STUN, simultaneous UDP hole punching) and reliable
//! ordered framed transport over punched UDP sockets for direct encrypted P2P links.
//!
//! Security model:
//! - STUN discovery and coordinator punch rendezvous carry ONLY network addresses and an
//!   ephemeral 16-byte punch token (zero inference data, zero secrets).
//! - Once the UDP pinhole opens, all application traffic is immediately wrapped in
//!   [`crate::noise::NoiseTransport`] (Noise_NK pinned to the worker's static Curve25519 key)
//!   and gated by the API-minted session ticket — identical security to direct TCP or relay.

#![cfg(not(target_arch = "wasm32"))]

use crate::{Frame, Transport, TransportError, decode_control, encode_control};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::{Duration, Instant};
use tokio::net::UdpSocket;
use tokio::sync::{Mutex, Notify, mpsc};

// =========================================================================
// 1. RFC 5389 STUN Binding Client & Server (Zero External Dependencies)
// =========================================================================

const STUN_BINDING_REQUEST: u16 = 0x0001;
const STUN_BINDING_SUCCESS: u16 = 0x0101;
const STUN_MAGIC_COOKIE: u32 = 0x2112_A442;
const STUN_ATTR_MAPPED_ADDRESS: u16 = 0x0001;
const STUN_ATTR_XOR_MAPPED_ADDRESS: u16 = 0x0020;

/// Public fallback STUN servers used if the coordinator's own UDP reflector is unreachable.
pub const DEFAULT_FALLBACK_STUN: &[&str] = &[
    "stun.l.google.com:19302",
    "stun.cloudflare.com:3478",
];

fn random_bytes<const N: usize>() -> [u8; N] {
    let mut out = [0u8; N];
    // Mix wall time, stack address, and OS random via getrandom-free std/sha2 fallback or snow RNG
    use sha2::{Digest, Sha256};
    static COUNTER: AtomicU32 = AtomicU32::new(1);
    let c = COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut h = Sha256::new();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    h.update(now.to_le_bytes());
    h.update(std::process::id().to_le_bytes());
    h.update(c.to_le_bytes());
    h.update((&out as *const _ as usize).to_le_bytes());
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        use std::io::Read;
        let mut os = [0u8; 32];
        if f.read_exact(&mut os).is_ok() {
            h.update(os);
        }
    }
    let dig = h.finalize();
    for i in 0..N {
        out[i] = dig[i % 32];
    }
    out
}

/// Encode an RFC 5389 STUN Binding Request with a 12-byte transaction ID.
pub fn encode_stun_binding_request(tx_id: &[u8; 12]) -> [u8; 20] {
    let mut pkt = [0u8; 20];
    pkt[0..2].copy_from_slice(&STUN_BINDING_REQUEST.to_be_bytes());
    pkt[2..4].copy_from_slice(&0u16.to_be_bytes());
    pkt[4..8].copy_from_slice(&STUN_MAGIC_COOKIE.to_be_bytes());
    pkt[8..20].copy_from_slice(tx_id);
    pkt
}

/// Encode an RFC 5389 STUN Binding Success Response carrying `XOR-MAPPED-ADDRESS`.
pub fn encode_stun_binding_response(tx_id: &[u8; 12], peer: SocketAddr) -> Vec<u8> {
    let mut attr = Vec::with_capacity(24);
    let xport = peer.port() ^ ((STUN_MAGIC_COOKIE >> 16) as u16);
    match peer.ip() {
        IpAddr::V4(v4) => {
            attr.extend_from_slice(&STUN_ATTR_XOR_MAPPED_ADDRESS.to_be_bytes());
            attr.extend_from_slice(&8u16.to_be_bytes());
            attr.push(0);
            attr.push(0x01); // IPv4
            attr.extend_from_slice(&xport.to_be_bytes());
            let xip = u32::from(v4) ^ STUN_MAGIC_COOKIE;
            attr.extend_from_slice(&xip.to_be_bytes());
        }
        IpAddr::V6(v6) => {
            attr.extend_from_slice(&STUN_ATTR_XOR_MAPPED_ADDRESS.to_be_bytes());
            attr.extend_from_slice(&20u16.to_be_bytes());
            attr.push(0);
            attr.push(0x02); // IPv6
            attr.extend_from_slice(&xport.to_be_bytes());
            let mut mask = [0u8; 16];
            mask[0..4].copy_from_slice(&STUN_MAGIC_COOKIE.to_be_bytes());
            mask[4..16].copy_from_slice(tx_id);
            let raw = v6.octets();
            for i in 0..16 {
                attr.push(raw[i] ^ mask[i]);
            }
        }
    }
    let mut pkt = Vec::with_capacity(20 + attr.len());
    pkt.extend_from_slice(&STUN_BINDING_SUCCESS.to_be_bytes());
    pkt.extend_from_slice(&(attr.len() as u16).to_be_bytes());
    pkt.extend_from_slice(&STUN_MAGIC_COOKIE.to_be_bytes());
    pkt.extend_from_slice(tx_id);
    pkt.extend_from_slice(&attr);
    pkt
}

/// Parse an RFC 5389 STUN Binding Success Response matching `expected_tx_id`.
pub fn decode_stun_binding_response(pkt: &[u8], expected_tx_id: &[u8; 12]) -> Option<SocketAddr> {
    if pkt.len() < 20 {
        return None;
    }
    let msg_type = u16::from_be_bytes([pkt[0], pkt[1]]);
    let msg_len = u16::from_be_bytes([pkt[2], pkt[3]]) as usize;
    let cookie = u32::from_be_bytes([pkt[4], pkt[5], pkt[6], pkt[7]]);
    if msg_type != STUN_BINDING_SUCCESS
        || cookie != STUN_MAGIC_COOKIE
        || &pkt[8..20] != expected_tx_id
        || pkt.len() < 20 + msg_len
    {
        return None;
    }
    let mut off = 20usize;
    let end = 20 + msg_len;
    let mut fallback_mapped = None;
    while off + 4 <= end {
        let atype = u16::from_be_bytes([pkt[off], pkt[off + 1]]);
        let alen = u16::from_be_bytes([pkt[off + 2], pkt[off + 3]]) as usize;
        off += 4;
        if off + alen > end {
            break;
        }
        let val = &pkt[off..off + alen];
        if atype == STUN_ATTR_XOR_MAPPED_ADDRESS && alen >= 8 {
            let family = val[1];
            let port = u16::from_be_bytes([val[2], val[3]]) ^ ((STUN_MAGIC_COOKIE >> 16) as u16);
            if family == 0x01 && alen >= 8 {
                let xip = u32::from_be_bytes([val[4], val[5], val[6], val[7]]) ^ STUN_MAGIC_COOKIE;
                return Some(SocketAddr::new(IpAddr::V4(Ipv4Addr::from(xip)), port));
            } else if family == 0x02 && alen >= 20 {
                let mut mask = [0u8; 16];
                mask[0..4].copy_from_slice(&STUN_MAGIC_COOKIE.to_be_bytes());
                mask[4..16].copy_from_slice(expected_tx_id);
                let mut octs = [0u8; 16];
                for i in 0..16 {
                    octs[i] = val[4 + i] ^ mask[i];
                }
                return Some(SocketAddr::new(IpAddr::V6(Ipv6Addr::from(octs)), port));
            }
        } else if atype == STUN_ATTR_MAPPED_ADDRESS && alen >= 8 {
            let family = val[1];
            let port = u16::from_be_bytes([val[2], val[3]]);
            if family == 0x01 {
                let ip = Ipv4Addr::new(val[4], val[5], val[6], val[7]);
                fallback_mapped = Some(SocketAddr::new(IpAddr::V4(ip), port));
            }
        }
        // STUN attributes are padded to 4-byte boundaries.
        off += (alen + 3) & !3;
    }
    fallback_mapped
}

/// Latent0 comprehension-optional STUN TLV attribute (`0x8020`) carrying an authenticated
/// coordinator relay ticket (or coordinator token) so our STUN reflector serves ONLY our
/// authenticated workers and clients and silently drops all unauthorized traffic.
pub const STUN_ATTR_LATENT0_TICKET: u16 = 0x8020;

/// Encode an RFC 5389 STUN Binding Request, optionally carrying an authenticated Latent0 ticket.
pub fn encode_stun_binding_request_auth(tx_id: &[u8; 12], auth_token: Option<&str>) -> Vec<u8> {
    let Some(tok) = auth_token.filter(|t| !t.is_empty() && t.len() <= 512) else {
        return encode_stun_binding_request(tx_id).to_vec();
    };
    let raw = tok.as_bytes();
    let padded = (raw.len() + 3) & !3;
    let attr_len = 4 + padded;
    let mut pkt = Vec::with_capacity(20 + attr_len);
    pkt.extend_from_slice(&STUN_BINDING_REQUEST.to_be_bytes());
    pkt.extend_from_slice(&(attr_len as u16).to_be_bytes());
    pkt.extend_from_slice(&STUN_MAGIC_COOKIE.to_be_bytes());
    pkt.extend_from_slice(tx_id);
    pkt.extend_from_slice(&STUN_ATTR_LATENT0_TICKET.to_be_bytes());
    pkt.extend_from_slice(&(raw.len() as u16).to_be_bytes());
    pkt.extend_from_slice(raw);
    pkt.resize(20 + attr_len, 0);
    pkt
}

/// Extract the `0x8020` Latent0 auth ticket attribute from an incoming STUN Binding Request.
pub fn extract_stun_auth_token(pkt: &[u8]) -> Option<&str> {
    if pkt.len() < 20 {
        return None;
    }
    let msg_len = u16::from_be_bytes([pkt[2], pkt[3]]) as usize;
    if pkt.len() < 20 + msg_len {
        return None;
    }
    let mut off = 20usize;
    let end = 20 + msg_len;
    while off + 4 <= end {
        let atype = u16::from_be_bytes([pkt[off], pkt[off + 1]]);
        let alen = u16::from_be_bytes([pkt[off + 2], pkt[off + 3]]) as usize;
        off += 4;
        if off + alen > end {
            return None;
        }
        if atype == STUN_ATTR_LATENT0_TICKET {
            return std::str::from_utf8(&pkt[off..off + alen]).ok();
        }
        off += (alen + 3) & !3;
    }
    None
}

/// Run an **authenticated-only** RFC 5389 STUN Binding responder on `socket`.
///
/// Security guarantees:
/// - **Strictly restricted to Latent0 workers & clients**: requires a valid `0x8020`
///   `LATENT0-AUTH-TICKET` attribute accepted by `auth_check` (e.g. a live coordinator-signed
///   worker/client relay ticket or coordinator token).
/// - **Silent drop (0 bytes returned)** on missing, malformed, expired, or invalid tokens so
///   unauthenticated probes cannot detect or abuse the server for UDP reflection/amplification.
/// - **Per-source-IP rate limit** (max 20 authenticated requests/sec per IP, bounded 4096-IP table).
pub async fn serve_stun_udp_authenticated<F>(socket: UdpSocket, auth_check: F)
where
    F: Fn(&str) -> bool + Send + Sync + 'static,
{
    let mut buf = [0u8; 1024];
    let mut rates: HashMap<IpAddr, (Instant, u32)> = HashMap::new();
    loop {
        let Ok((n, peer)) = socket.recv_from(&mut buf).await else {
            continue;
        };
        if n < 20 {
            continue;
        }
        let pkt = &buf[..n];
        let msg_type = u16::from_be_bytes([pkt[0], pkt[1]]);
        let cookie = u32::from_be_bytes([pkt[4], pkt[5], pkt[6], pkt[7]]);
        if msg_type != STUN_BINDING_REQUEST || cookie != STUN_MAGIC_COOKIE {
            continue;
        }
        let Some(token) = extract_stun_auth_token(pkt) else {
            continue;
        };
        if !auth_check(token) {
            continue;
        }
        let now = Instant::now();
        if rates.len() > 4096 {
            rates.retain(|_, (t, _)| now.saturating_duration_since(*t) < Duration::from_secs(2));
        }
        let entry = rates.entry(peer.ip()).or_insert((now, 0));
        if now.saturating_duration_since(entry.0) >= Duration::from_secs(1) {
            *entry = (now, 1);
        } else {
            entry.1 = entry.1.saturating_add(1);
            if entry.1 > 20 {
                continue;
            }
        }
        let tx_id: [u8; 12] = pkt[8..20].try_into().unwrap();
        let resp = encode_stun_binding_response(&tx_id, peer);
        let _ = socket.send_to(&resp, peer).await;
    }
}

/// Discover this UDP socket's reflexive public `(ip, port)` via STUN, keeping the exact same
/// local socket open so the NAT pinhole mapping stays alive for subsequent hole punching.
///
/// Authenticated `0x8020` tickets are sent ONLY to `coord_stun_servers` (never leaked to
/// third-party `public_stun_servers`).
pub async fn stun_discover_on_socket(
    socket: &UdpSocket,
    coord_stun_servers: &[SocketAddr],
    public_stun_servers: &[SocketAddr],
    auth_token: Option<&str>,
    timeout: Duration,
) -> Option<SocketAddr> {
    let tx_id = random_bytes::<12>();
    let auth_req = encode_stun_binding_request_auth(&tx_id, auth_token);
    let plain_req = encode_stun_binding_request(&tx_id);
    for &server in coord_stun_servers {
        let _ = socket.send_to(&auth_req, server).await;
    }
    for &server in public_stun_servers {
        let _ = socket.send_to(&plain_req, server).await;
    }
    let deadline = Instant::now() + timeout;
    let mut buf = [0u8; 512];
    while Instant::now() < deadline {
        let rem = deadline.saturating_duration_since(Instant::now());
        match tokio::time::timeout(rem.min(Duration::from_millis(250)), socket.recv_from(&mut buf)).await {
            Ok(Ok((n, _from))) => {
                if let Some(mapped) = decode_stun_binding_response(&buf[..n], &tx_id) {
                    return Some(mapped);
                }
            }
            Ok(Err(_)) => break,
            Err(_) => {
                for &server in coord_stun_servers {
                    let _ = socket.send_to(&auth_req, server).await;
                }
                for &server in public_stun_servers {
                    let _ = socket.send_to(&plain_req, server).await;
                }
            }
        }
    }
    None
}

/// Determine this machine's preferred local non-loopback LAN IPv4 address (no packets sent).
pub fn local_lan_ipv4() -> Option<Ipv4Addr> {
    let sock = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    sock.connect("8.8.8.8:80").ok()?;
    match sock.local_addr().ok()?.ip() {
        IpAddr::V4(v4) if !v4.is_loopback() && !v4.is_unspecified() => Some(v4),
        _ => None,
    }
}

/// Gather local + STUN reflexive UDP candidates for `socket`.
pub async fn gather_udp_candidates(
    socket: &UdpSocket,
    coord_stun_addrs: &[SocketAddr],
    public_stun_addrs: &[SocketAddr],
    auth_token: Option<&str>,
    stun_timeout: Duration,
) -> Vec<SocketAddr> {
    let mut out = Vec::new();
    let local_port = socket.local_addr().map(|a| a.port()).unwrap_or(0);
    if local_port != 0 {
        if let Some(lan) = local_lan_ipv4() {
            out.push(SocketAddr::new(IpAddr::V4(lan), local_port));
        }
    }
    if !coord_stun_addrs.is_empty() || !public_stun_addrs.is_empty() {
        if let Some(reflexive) =
            stun_discover_on_socket(socket, coord_stun_addrs, public_stun_addrs, auth_token, stun_timeout).await
        {
            if !out.contains(&reflexive) {
                out.push(reflexive);
            }
        }
    }
    if out.is_empty() && local_port != 0 {
        out.push(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), local_port));
    }
    out
}

/// Resolve `(coordinator_stun_addrs, public_fallback_stun_addrs)` separately so coordinator
/// auth tickets are NEVER transmitted to third-party public STUN servers.
pub async fn resolve_stun_servers_split(
    coordinator_http_url: Option<&str>,
    include_public_fallback: bool,
) -> (Vec<SocketAddr>, Vec<SocketAddr>) {
    let mut coord_targets: Vec<String> = Vec::new();
    if let Ok(custom) = std::env::var("LATENT0_STUN_SERVER") {
        let s = custom.trim();
        if !s.is_empty() {
            coord_targets.push(s.to_owned());
        }
    }
    if let Some(coord) = coordinator_http_url {
        if let Some((_, rest)) = coord.split_once("://") {
            let auth = rest.split('/').next().unwrap_or_default();
            let host = auth.rsplit_once(':').map_or(auth, |(h, _)| h);
            if !host.is_empty() && host != "127.0.0.1" && host != "localhost" {
                coord_targets.push(format!("{host}:3478"));
            }
        }
    }
    let mut coord_addrs = Vec::new();
    for t in coord_targets {
        if let Ok(Ok(iter)) = tokio::time::timeout(Duration::from_millis(500), tokio::net::lookup_host(&t)).await {
            for a in iter {
                if a.is_ipv4() && !coord_addrs.contains(&a) {
                    coord_addrs.push(a);
                    break;
                }
            }
        }
    }
    let mut pub_addrs = Vec::new();
    let allow_public = include_public_fallback
        && !matches!(
            std::env::var("LATENT0_STUN_PUBLIC_FALLBACK").ok().as_deref(),
            Some("0" | "false" | "no" | "off")
        );
    if allow_public {
        for &t in DEFAULT_FALLBACK_STUN {
            if let Ok(Ok(iter)) = tokio::time::timeout(Duration::from_millis(500), tokio::net::lookup_host(t)).await {
                for a in iter {
                    if a.is_ipv4() && !pub_addrs.contains(&a) {
                        pub_addrs.push(a);
                        break;
                    }
                }
            }
        }
    }
    (coord_addrs, pub_addrs)
}

// =========================================================================
// 2. Simultaneous UDP Hole Punching
// =========================================================================

const PUNCH_PROBE_MAGIC: &[u8; 4] = b"L0PN";
const PUNCH_ACK_MAGIC: &[u8; 4] = b"L0PA";

/// Execute simultaneous UDP hole punching on `socket` against `peer_candidates` using shared
/// 16-byte `punch_token`. Returns the first verified bidirectional peer `SocketAddr`.
pub async fn punch_udp_pair(
    socket: &UdpSocket,
    peer_candidates: &[SocketAddr],
    punch_token: &[u8; 16],
    timeout: Duration,
) -> Result<SocketAddr, TransportError> {
    if peer_candidates.is_empty() {
        return Err(TransportError::WebSocket("no UDP peer candidates for hole punching".into()));
    }
    let mut probe = [0u8; 20];
    probe[0..4].copy_from_slice(PUNCH_PROBE_MAGIC);
    probe[4..20].copy_from_slice(punch_token);

    let mut ack = [0u8; 20];
    ack[0..4].copy_from_slice(PUNCH_ACK_MAGIC);
    ack[4..20].copy_from_slice(punch_token);

    let deadline = Instant::now() + timeout;
    let mut last_send = Instant::now() - Duration::from_secs(1);
    let mut buf = [0u8; 128];
    let mut peer_confirmed: Option<SocketAddr> = None;

    while Instant::now() < deadline {
        if last_send.elapsed() >= Duration::from_millis(25) {
            if let Some(target) = peer_confirmed {
                let _ = socket.send_to(&ack, target).await;
                let _ = socket.send_to(&probe, target).await;
            } else {
                for &cand in peer_candidates {
                    let _ = socket.send_to(&probe, cand).await;
                }
            }
            last_send = Instant::now();
        }
        let rem = deadline.saturating_duration_since(Instant::now());
        match tokio::time::timeout(rem.min(Duration::from_millis(25)), socket.recv_from(&mut buf)).await {
            Ok(Ok((n, from))) if n == 20 && &buf[4..20] == punch_token => {
                if &buf[0..4] == PUNCH_PROBE_MAGIC {
                    peer_confirmed = Some(from);
                    let _ = socket.send_to(&ack, from).await;
                } else if &buf[0..4] == PUNCH_ACK_MAGIC {
                    let target = peer_confirmed.unwrap_or(from);
                    let _ = socket.send_to(&ack, target).await;
                    let _ = socket.send_to(&ack, target).await;
                    return Ok(target);
                }
            }
            Ok(Ok(_)) => {} // ignore stray packets
            Ok(Err(e)) => return Err(TransportError::WebSocket(format!("UDP punch IO error: {e}"))),
            Err(_) => {}
        }
    }
    Err(TransportError::WebSocket("UDP hole punch timed out (strict NAT or UDP blocked)".into()))
}

// =========================================================================
// 3. Reliable Ordered Framed UDP Transport (`UdpFrameTransport`)
//    Wrapped directly by `NoiseTransport<UdpFrameTransport>`!
// =========================================================================

const UDP_MAGIC: [u8; 2] = *b"L0";
const PKT_DATA: u8 = 1;
const PKT_ACK: u8 = 2;
const PKT_FIN: u8 = 3;
const DATA_HDR_LEN: usize = 24;
const ACK_HDR_LEN: usize = 24;
/// Conservative MTU-safe UDP payload (avoids IP fragmentation across WAN/VPN/PPPoE).
const MAX_UDP_PAYLOAD: usize = 1200;
/// Sliding window size (packets in flight = 128 * 1200 ≈ 150 KB/RTT).
const WINDOW_PKTS: u32 = 128;
/// Initial retransmission timeout; adapts cleanly to measured RTT.
const MIN_RTO: Duration = Duration::from_millis(30);
const MAX_RTO: Duration = Duration::from_millis(1200);
const IDLE_LINK_TIMEOUT: Duration = Duration::from_secs(30);

struct InFlightPkt {
    wire: Vec<u8>,
    sent_at: Instant,
    retries: u32,
}

struct SendWindow {
    next_seq: u32,
    base_seq: u32,
    next_msg_id: u32,
    in_flight: BTreeMap<u32, InFlightPkt>,
    srtt_ms: f64,
    closed: bool,
}

impl SendWindow {
    fn rto(&self) -> Duration {
        let ms = (self.srtt_ms * 2.5).clamp(MIN_RTO.as_millis() as f64, MAX_RTO.as_millis() as f64);
        Duration::from_millis(ms as u64)
    }
}

struct Reassembly {
    total: usize,
    got: usize,
    parts: Vec<Option<Vec<u8>>>,
}

/// Reliable, ordered, SACK-accelerated message transport over a hole-punched UDP socket.
/// Implements [`Transport`], so [`crate::noise::NoiseTransport`] layers Noise_NK encryption
/// transparently on top without changing a single byte of upper-layer protocol.
pub struct UdpFrameTransport {
    socket: Arc<UdpSocket>,
    peer: SocketAddr,
    conn_id: u64,
    send_win: Arc<Mutex<SendWindow>>,
    send_notify: Arc<Notify>,
    rx_frames: Mutex<mpsc::Receiver<Result<Frame, TransportError>>>,
    closed: Arc<AtomicBool>,
    _tasks: Vec<tokio::task::JoinHandle<()>>,
}

impl UdpFrameTransport {
    /// Start reliable framed transport on an already-punched `socket` <-> `peer` pair.
    pub fn new(socket: UdpSocket, peer: SocketAddr, conn_id: u64) -> Self {
        let socket = Arc::new(socket);
        let send_win = Arc::new(Mutex::new(SendWindow {
            next_seq: 1,
            base_seq: 1,
            next_msg_id: 1,
            in_flight: BTreeMap::new(),
            srtt_ms: 40.0,
            closed: false,
        }));
        let send_notify = Arc::new(Notify::new());
        let closed = Arc::new(AtomicBool::new(false));
        let (tx_frames, rx_frames) = mpsc::channel::<Result<Frame, TransportError>>(256);

        // Background receiver + ACK/SACK + frame reassembly task
        let rx_task = {
            let socket = Arc::clone(&socket);
            let send_win = Arc::clone(&send_win);
            let send_notify = Arc::clone(&send_notify);
            let closed = Arc::clone(&closed);
            tokio::spawn(async move {
                let mut buf = vec![0u8; 2048];
                let mut expected_seq: u32 = 1;
                let mut oo_buf: BTreeMap<u32, (u32, u16, u16, Vec<u8>)> = BTreeMap::new();
                let mut reasm: HashMap<u32, Reassembly> = HashMap::new();
                let mut ready_msgs: VecDeque<Vec<u8>> = VecDeque::new();
                let mut last_peer_activity = Instant::now();
                let mut unacked_count = 0u32;

                loop {
                    if closed.load(Ordering::Relaxed) {
                        break;
                    }
                    let recv = tokio::time::timeout(Duration::from_millis(50), socket.recv_from(&mut buf)).await;
                    match recv {
                        Ok(Ok((n, from))) => {
                            if from != peer || n < 12 || buf[0..2] != UDP_MAGIC {
                                continue;
                            }
                            let pkt_conn = u64::from_le_bytes(buf[4..12].try_into().unwrap());
                            if pkt_conn != conn_id {
                                continue;
                            }
                            last_peer_activity = Instant::now();
                            match buf[2] {
                                PKT_DATA if n >= DATA_HDR_LEN => {
                                    let msg_id = u32::from_le_bytes(buf[12..16].try_into().unwrap());
                                    let frag_idx = u16::from_le_bytes(buf[16..18].try_into().unwrap());
                                    let frag_cnt = u16::from_le_bytes(buf[18..20].try_into().unwrap());
                                    let seq = u32::from_le_bytes(buf[20..24].try_into().unwrap());
                                    let payload = buf[DATA_HDR_LEN..n].to_vec();

                                    if seq >= expected_seq && seq < expected_seq.wrapping_add(WINDOW_PKTS * 4) {
                                        oo_buf.entry(seq).or_insert((msg_id, frag_idx, frag_cnt, payload));
                                        while let Some((mid, fidx, fcnt, data)) = oo_buf.remove(&expected_seq) {
                                            expected_seq = expected_seq.wrapping_add(1);
                                            if fcnt <= 1 {
                                                ready_msgs.push_back(data);
                                            } else {
                                                let entry = reasm.entry(mid).or_insert_with(|| Reassembly {
                                                    total: fcnt as usize,
                                                    got: 0,
                                                    parts: vec![None; fcnt as usize],
                                                });
                                                let idx = fidx as usize;
                                                if idx < entry.total && entry.parts[idx].is_none() {
                                                    entry.parts[idx] = Some(data);
                                                    entry.got += 1;
                                                    if entry.got == entry.total {
                                                        if let Some(done) = reasm.remove(&mid) {
                                                            let total_len: usize = done.parts.iter().flatten().map(Vec::len).sum();
                                                            let mut full = Vec::with_capacity(total_len);
                                                            for p in done.parts.into_iter().flatten() {
                                                                full.extend_from_slice(&p);
                                                            }
                                                            ready_msgs.push_back(full);
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    unacked_count += 1;
                                    // Immediate ACK on out-of-order, message boundary, or every 4 packets
                                    let need_ack = !oo_buf.is_empty() || !ready_msgs.is_empty() || unacked_count >= 4;
                                    if need_ack {
                                        unacked_count = 0;
                                        let ack_pkt = build_ack_pkt(conn_id, expected_seq.wrapping_sub(1), &oo_buf, expected_seq);
                                        let _ = socket.send_to(&ack_pkt, peer).await;
                                    }
                                    while let Some(raw) = ready_msgs.pop_front() {
                                        let frame = decode_udp_frame(&raw);
                                        if tx_frames.send(frame).await.is_err() {
                                            closed.store(true, Ordering::Relaxed);
                                            return;
                                        }
                                    }
                                }
                                PKT_ACK if n >= ACK_HDR_LEN => {
                                    let cum_ack = u32::from_le_bytes(buf[12..16].try_into().unwrap());
                                    let sack_mask = u64::from_le_bytes(buf[16..24].try_into().unwrap());
                                    let mut w = send_win.lock().await;
                                    let now = Instant::now();
                                    let mut progressed = false;
                                    while w.base_seq != w.next_seq && w.base_seq <= cum_ack {
                                        let bs = w.base_seq;
                                        if let Some(pkt) = w.in_flight.remove(&bs) {
                                            if pkt.retries == 0 {
                                                let sample_ms = now.saturating_duration_since(pkt.sent_at).as_secs_f64() * 1e3;
                                                w.srtt_ms = 0.8 * w.srtt_ms + 0.2 * sample_ms.clamp(1.0, 500.0);
                                            }
                                            progressed = true;
                                        }
                                        w.base_seq = w.base_seq.wrapping_add(1);
                                    }
                                    // Selective ACK removal for packets beyond cum_ack
                                    for bit in 0..64u32 {
                                        if (sack_mask & (1u64 << bit)) != 0 {
                                            let sseq = cum_ack.wrapping_add(1 + bit);
                                            if w.in_flight.remove(&sseq).is_some() {
                                                progressed = true;
                                            }
                                        }
                                    }
                                    if progressed {
                                        send_notify.notify_waiters();
                                    }
                                }
                                PKT_FIN => {
                                    closed.store(true, Ordering::Relaxed);
                                    let _ = tx_frames.send(Err(TransportError::Closed)).await;
                                    send_notify.notify_waiters();
                                    return;
                                }
                                _ => {}
                            }
                        }
                        Ok(Err(e)) => {
                            closed.store(true, Ordering::Relaxed);
                            let _ = tx_frames.send(Err(TransportError::WebSocket(format!("UDP recv: {e}")))).await;
                            send_notify.notify_waiters();
                            return;
                        }
                        Err(_) => {
                            if unacked_count > 0 {
                                unacked_count = 0;
                                let ack_pkt = build_ack_pkt(conn_id, expected_seq.wrapping_sub(1), &oo_buf, expected_seq);
                                let _ = socket.send_to(&ack_pkt, peer).await;
                            }
                            if last_peer_activity.elapsed() > IDLE_LINK_TIMEOUT {
                                // Only time out if sender actually has unacked traffic stuck
                                let stuck = !send_win.lock().await.in_flight.is_empty();
                                if stuck {
                                    closed.store(true, Ordering::Relaxed);
                                    let _ = tx_frames.send(Err(TransportError::Closed)).await;
                                    send_notify.notify_waiters();
                                    return;
                                }
                            }
                        }
                    }
                }
            })
        };

        // Background retransmission timer task
        let rtx_task = {
            let socket = Arc::clone(&socket);
            let send_win = Arc::clone(&send_win);
            let send_notify = Arc::clone(&send_notify);
            let closed = Arc::clone(&closed);
            tokio::spawn(async move {
                while !closed.load(Ordering::Relaxed) {
                    tokio::time::sleep(Duration::from_millis(15)).await;
                    let mut to_resend: Vec<Vec<u8>> = Vec::new();
                    let mut fatal = false;
                    {
                        let mut w = send_win.lock().await;
                        let rto = w.rto();
                        let now = Instant::now();
                        for pkt in w.in_flight.values_mut() {
                            if now.saturating_duration_since(pkt.sent_at) >= rto {
                                pkt.retries += 1;
                                if pkt.retries > 16 {
                                    fatal = true;
                                    w.closed = true;
                                    break;
                                }
                                pkt.sent_at = now;
                                to_resend.push(pkt.wire.clone());
                            }
                        }
                    }
                    if fatal {
                        closed.store(true, Ordering::Relaxed);
                        send_notify.notify_waiters();
                        break;
                    }
                    for pkt in to_resend {
                        let _ = socket.send_to(&pkt, peer).await;
                    }
                }
            })
        };

        Self {
            socket,
            peer,
            conn_id,
            send_win,
            send_notify,
            rx_frames: Mutex::new(rx_frames),
            closed,
            _tasks: vec![rx_task, rtx_task],
        }
    }

    pub fn peer_addr(&self) -> SocketAddr {
        self.peer
    }

    async fn send_encoded(&self, raw: Vec<u8>) -> Result<(), TransportError> {
        let chunks: Vec<&[u8]> = if raw.is_empty() {
            vec![&[]]
        } else {
            raw.chunks(MAX_UDP_PAYLOAD).collect()
        };
        let frag_cnt = u16::try_from(chunks.len())
            .map_err(|_| TransportError::WebSocket("UDP frame too large (>65535 fragments)".into()))?;

        let msg_id = {
            let mut w = self.send_win.lock().await;
            let id = w.next_msg_id;
            w.next_msg_id = w.next_msg_id.wrapping_add(1);
            id
        };

        for (idx, chunk) in chunks.into_iter().enumerate() {
            loop {
                if self.closed.load(Ordering::Relaxed) {
                    return Err(TransportError::Closed);
                }
                let notified = self.send_notify.notified();
                let maybe_wire = {
                    let mut w = self.send_win.lock().await;
                    if w.closed {
                        return Err(TransportError::Closed);
                    }
                    if (w.in_flight.len() as u32) < WINDOW_PKTS {
                        let seq = w.next_seq;
                        w.next_seq = w.next_seq.wrapping_add(1);
                        let mut wire = Vec::with_capacity(DATA_HDR_LEN + chunk.len());
                        wire.extend_from_slice(&UDP_MAGIC);
                        wire.push(PKT_DATA);
                        wire.push(0);
                        wire.extend_from_slice(&self.conn_id.to_le_bytes());
                        wire.extend_from_slice(&msg_id.to_le_bytes());
                        wire.extend_from_slice(&(idx as u16).to_le_bytes());
                        wire.extend_from_slice(&frag_cnt.to_le_bytes());
                        wire.extend_from_slice(&seq.to_le_bytes());
                        wire.extend_from_slice(chunk);
                        w.in_flight.insert(
                            seq,
                            InFlightPkt {
                                wire: wire.clone(),
                                sent_at: Instant::now(),
                                retries: 0,
                            },
                        );
                        Some(wire)
                    } else {
                        None
                    }
                };
                if let Some(wire) = maybe_wire {
                    self.socket
                        .send_to(&wire, self.peer)
                        .await
                        .map_err(|e| TransportError::WebSocket(format!("UDP send: {e}")))?;
                    break;
                }
                notified.await;
            }
        }
        Ok(())
    }
}

impl Drop for UdpFrameTransport {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::Relaxed);
        let mut fin = [0u8; 12];
        fin[0..2].copy_from_slice(&UDP_MAGIC);
        fin[2] = PKT_FIN;
        fin[4..12].copy_from_slice(&self.conn_id.to_le_bytes());
        let sock = Arc::clone(&self.socket);
        let peer = self.peer;
        let _ = sock.try_send_to(&fin, peer);
        for h in &self._tasks {
            h.abort();
        }
    }
}

fn build_ack_pkt(
    conn_id: u64,
    cum_ack: u32,
    oo_buf: &BTreeMap<u32, (u32, u16, u16, Vec<u8>)>,
    expected_seq: u32,
) -> [u8; ACK_HDR_LEN] {
    let mut sack_mask = 0u64;
    for &seq in oo_buf.keys() {
        let diff = seq.wrapping_sub(expected_seq);
        if diff < 64 {
            sack_mask |= 1u64 << diff;
        }
    }
    let mut pkt = [0u8; ACK_HDR_LEN];
    pkt[0..2].copy_from_slice(&UDP_MAGIC);
    pkt[2] = PKT_ACK;
    pkt[4..12].copy_from_slice(&conn_id.to_le_bytes());
    pkt[12..16].copy_from_slice(&cum_ack.to_le_bytes());
    pkt[16..24].copy_from_slice(&sack_mask.to_le_bytes());
    pkt
}

fn encode_udp_frame(frame: Frame) -> Result<Vec<u8>, TransportError> {
    match frame {
        Frame::Control(c) => {
            let json = encode_control(c)?;
            let mut out = Vec::with_capacity(1 + json.len());
            out.push(1);
            out.extend_from_slice(&json);
            Ok(out)
        }
        Frame::Data(bytes) => {
            let mut out = Vec::with_capacity(1 + bytes.len());
            out.push(2);
            out.extend_from_slice(&bytes);
            Ok(out)
        }
    }
}

fn decode_udp_frame(raw: &[u8]) -> Result<Frame, TransportError> {
    match raw.first().copied() {
        Some(1) => decode_control(&raw[1..]).map(Frame::Control),
        Some(2) => Ok(Frame::Data(raw[1..].to_vec())),
        _ => Err(TransportError::WebSocket("invalid UDP frame tag".into())),
    }
}

impl Transport for UdpFrameTransport {
    async fn send(&self, frame: Frame) -> Result<(), TransportError> {
        let raw = encode_udp_frame(frame)?;
        self.send_encoded(raw).await
    }

    async fn recv(&self) -> Result<Frame, TransportError> {
        self.rx_frames
            .lock()
            .await
            .recv()
            .await
            .unwrap_or(Err(TransportError::Closed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::noise::{NoiseIdentity, NoiseTransport};

    #[tokio::test]
    async fn authenticated_stun_server_silently_drops_unauthenticated_and_invalid_tickets() {
        let server = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let server_addr = server.local_addr().unwrap();
        let h = tokio::spawn(serve_stun_udp_authenticated(server, |tok| tok == "valid-worker-ticket"));

        let client = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let expected = client.local_addr().unwrap();

        // 1. Plain unauthenticated STUN request MUST be silently dropped (0 bytes returned)
        let unauth = stun_discover_on_socket(&client, &[server_addr], &[], None, Duration::from_millis(250)).await;
        assert!(unauth.is_none(), "unauthenticated STUN probe must be silently dropped");

        // 2. Wrong/forged ticket MUST be silently dropped
        let bad = stun_discover_on_socket(
            &client,
            &[server_addr],
            &[],
            Some("forged-token"),
            Duration::from_millis(250),
        )
        .await;
        assert!(bad.is_none(), "forged STUN ticket must be silently dropped");

        // 3. Valid Latent0 worker/client ticket MUST reflect XOR-MAPPED-ADDRESS immediately
        let mapped = stun_discover_on_socket(
            &client,
            &[server_addr],
            &[],
            Some("valid-worker-ticket"),
            Duration::from_secs(2),
        )
        .await
        .expect("authenticated STUN mapped address");
        assert_eq!(mapped, expected);
        h.abort();
    }

    #[tokio::test]
    async fn simultaneous_udp_hole_punch_and_pinned_noise_transfer() {
        let sock_a = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let sock_b = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let addr_a = sock_a.local_addr().unwrap();
        let addr_b = sock_b.local_addr().unwrap();
        let token = [0x42u8; 16];

        let cands_b = [addr_b];
        let cands_a = [addr_a];
        let (peer_for_a, peer_for_b) = tokio::join!(
            punch_udp_pair(&sock_a, &cands_b, &token, Duration::from_secs(2)),
            punch_udp_pair(&sock_b, &cands_a, &token, Duration::from_secs(2)),
        );
        let peer_for_a = peer_for_a.expect("punch A->B");
        let peer_for_b = peer_for_b.expect("punch B->A");
        assert_eq!(peer_for_a, addr_b);
        assert_eq!(peer_for_b, addr_a);

        // Wrap punched UDP sockets directly in pinned Noise_NK!
        let worker_id = NoiseIdentity::generate().unwrap();
        let conn_id = 0x1122_3344_5566_7788u64;
        let ua = UdpFrameTransport::new(sock_a, peer_for_a, conn_id);
        let ub = UdpFrameTransport::new(sock_b, peer_for_b, conn_id);

        let (client, worker) = tokio::join!(
            NoiseTransport::connect(ua, &worker_id.public),
            NoiseTransport::accept(ub, &worker_id),
        );
        let client = client.expect("Noise connect over UDP");
        let worker = worker.expect("Noise accept over UDP");

        // Send a multi-fragment 256 KiB payload across Noise-over-UDP and verify bit-exact delivery!
        let payload: Vec<u8> = (0..262_144).map(|i| ((i * 31 + 7) & 0xff) as u8).collect();
        let send_task = tokio::spawn({
            let p = payload.clone();
            async move {
                client.send(Frame::Data(p)).await.unwrap();
                client.recv().await.unwrap()
            }
        });
        let got = worker.recv().await.unwrap();
        assert_eq!(got, Frame::Data(payload));
        worker
            .send(Frame::Control(crate::Control::Ready {
                job_id: "udp-p2p-ok".into(),
            }))
            .await
            .unwrap();
        let reply = send_task.await.unwrap();
        assert_eq!(
            reply,
            Frame::Control(crate::Control::Ready {
                job_id: "udp-p2p-ok".into(),
            })
        );
    }
}

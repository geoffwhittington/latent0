//! Encrypted, authenticated client <-> worker links (Noise NK, X25519 + ChaCha20-Poly1305 + BLAKE2s).
//!
//! The secret-sharing tier hides data from each worker by *splitting* it; this module
//! hides it from everyone *between* the client and the workers (a network eavesdropper
//! who taps every link would otherwise collect all shares and reconstruct).
//!
//! Pattern `NK`: the worker has a static identity key that the client knows in advance
//! (pinned); the client is anonymous and uses a fresh ephemeral key per session, so
//! every session has forward secrecy and each link has its own keys.
//! In this local prototype the worker announces its identity key over the spawn pipe;
//! in a product the key comes from the worker registry / enrolment, never the same
//! channel the session runs on.
//!
//! Framing: `u32 len || noise_ciphertext` (each ≤ 65535 bytes, AEAD tag 16 bytes),
//! explicit per-direction nonce counters (no nonce ever repeats, frames cannot be
//! reordered, replayed or dropped without the next decryption failing).

use anyhow::{Context, Result, bail, ensure};
use snow::{Builder, StatelessTransportState};
use std::io::{Read, Write};
use std::sync::Arc;
use zeroize::Zeroize;

pub const PATTERN: &str = "Noise_NK_25519_ChaChaPoly_BLAKE2s";
const MAXMSG: usize = 65535;
const TAG: usize = 16;
const CHUNK: usize = MAXMSG - TAG;

/// `LATENT0_SS_PLAIN_LINKS=1` disables link encryption (overhead measurements only).
pub fn links_encrypted() -> bool {
    std::env::var_os("LATENT0_SS_PLAIN_LINKS").is_none()
}

pub struct Identity {
    pub private: Vec<u8>,
    pub public: [u8; 32],
}

impl Drop for Identity {
    fn drop(&mut self) {
        self.private.zeroize();
    }
}

pub fn generate_identity() -> Result<Identity> {
    let kp = Builder::new(PATTERN.parse()?).generate_keypair()?;
    let mut public = [0u8; 32];
    public.copy_from_slice(&kp.public);
    Ok(Identity {
        private: kp.private,
        public,
    })
}

/// Saves a worker Noise keypair as `private[32] || public[32]` with owner-only permissions.
pub fn save_identity(path: &std::path::Path, identity: &Identity) -> Result<()> {
    use std::io::Write as _;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(path)?;
    file.write_all(&identity.private)?;
    file.write_all(&identity.public)?;
    file.sync_all()?;
    Ok(())
}

/// Loads an owner-only worker Noise keypair saved by `save_identity`.
pub fn load_identity(path: &std::path::Path) -> Result<Identity> {
    use anyhow::Context as _;
    #[cfg(unix)]
    {
        let metadata = std::fs::metadata(path)
            .with_context(|| format!("stat worker identity {}", path.display()))?;
        use std::os::unix::fs::PermissionsExt;
        ensure!(
            metadata.permissions().mode() & 0o077 == 0,
            "worker identity file permissions must be 0600"
        );
    }
    let mut bytes =
        std::fs::read(path).with_context(|| format!("read worker identity {}", path.display()))?;
    if bytes.len() != 64 {
        bytes.zeroize();
        bail!("worker identity must contain 64 bytes");
    }
    let private = bytes[..32].to_vec();
    let public = bytes[32..].try_into().unwrap();
    bytes.zeroize();
    Ok(Identity { private, public })
}

fn write_frame<W: Write>(w: &mut W, b: &[u8]) -> Result<()> {
    let mut framed = Vec::with_capacity(4 + b.len());
    framed.extend_from_slice(&(b.len() as u32).to_le_bytes());
    framed.extend_from_slice(b);
    w.write_all(&framed)?;
    w.flush()?;
    Ok(())
}

fn read_frame<R: Read>(r: &mut R) -> Result<Vec<u8>> {
    let mut l = [0u8; 4];
    r.read_exact(&mut l)?;
    let n = u32::from_le_bytes(l) as usize;
    ensure!(n <= MAXMSG, "oversized frame");
    let mut b = vec![0u8; n];
    r.read_exact(&mut b)?;
    Ok(b)
}

/// Worker side of the handshake.
pub fn accept<R: Read, W: Write>(
    rd: &mut R,
    wr: &mut W,
    id: &Identity,
) -> Result<Arc<StatelessTransportState>> {
    let mut hs = Builder::new(PATTERN.parse()?)
        .local_private_key(&id.private)
        .build_responder()?;
    let m1 = read_frame(rd).context("handshake: no message from client")?;
    let mut buf = vec![0u8; MAXMSG];
    hs.read_message(&m1, &mut buf)
        .map_err(|e| anyhow::anyhow!("handshake failed: {e}"))?;
    let n = hs.write_message(&[], &mut buf)?;
    write_frame(wr, &buf[..n])?;
    Ok(Arc::new(hs.into_stateless_transport_mode()?))
}

/// Client side of the handshake; `worker_key` is the pinned worker identity.
pub fn connect<R: Read, W: Write>(
    rd: &mut R,
    wr: &mut W,
    worker_key: &[u8; 32],
) -> Result<Arc<StatelessTransportState>> {
    let mut hs = Builder::new(PATTERN.parse()?)
        .remote_public_key(worker_key)
        .build_initiator()?;
    let mut buf = vec![0u8; MAXMSG];
    let n = hs.write_message(&[], &mut buf)?;
    write_frame(wr, &buf[..n])?;
    let m2 = read_frame(rd).context("handshake: no reply from worker")?;
    hs.read_message(&m2, &mut buf)
        .map_err(|e| anyhow::anyhow!("handshake failed (wrong worker key?): {e}"))?;
    Ok(Arc::new(hs.into_stateless_transport_mode()?))
}

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

static NOISE_ENC_NS: AtomicU64 = AtomicU64::new(0);
static NOISE_DEC_NS: AtomicU64 = AtomicU64::new(0);

/// Cumulative process-wide Noise NK AEAD encrypt/decrypt nanoseconds for critical-path profiling.
pub fn noise_timings_ns() -> (u64, u64) {
    (NOISE_ENC_NS.load(Ordering::Relaxed), NOISE_DEC_NS.load(Ordering::Relaxed))
}

pub struct SecureWriter<W: Write> {
    inner: W,
    st: Arc<StatelessTransportState>,
    nonce: u64,
    buf: Vec<u8>,
    wire: Vec<u8>,
}

impl<W: Write> SecureWriter<W> {
    pub fn new(inner: W, st: Arc<StatelessTransportState>) -> Self {
        Self {
            inner,
            st,
            nonce: 0,
            buf: Vec::with_capacity(CHUNK),
            wire: Vec::with_capacity(MAXMSG + 4),
        }
    }

    fn encrypt_slice_and_send(&mut self, src: &[u8]) -> std::io::Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        let chunks = src.len().div_ceil(CHUNK);
        let needed = src.len() + chunks * (4 + TAG);
        if self.wire.len() < needed {
            self.wire.resize(needed, 0);
        }
        let mut off = 0;
        let mut wpos = 0;
        let t_enc = Instant::now();
        while off < src.len() {
            let end = (off + CHUNK).min(src.len());
            let n = self
                .st
                .write_message(self.nonce, &src[off..end], &mut self.wire[wpos + 4..])
                .map_err(std::io::Error::other)?;
            self.nonce += 1;
            self.wire[wpos..wpos + 4].copy_from_slice(&(n as u32).to_le_bytes());
            wpos += 4 + n;
            off = end;
        }
        NOISE_ENC_NS.fetch_add(t_enc.elapsed().as_nanos() as u64, Ordering::Relaxed);
        // Single coalesced write avoids 4-byte framing frames and Nagle+delayed-ACK stalls on small seed messages.
        self.inner.write_all(&self.wire[..wpos])?;
        Ok(())
    }

    fn emit(&mut self, upto: usize) -> std::io::Result<()> {
        if upto == 0 {
            return Ok(());
        }
        let mut buf = std::mem::take(&mut self.buf);
        let res = self.encrypt_slice_and_send(&buf[..upto]);
        if upto == buf.len() {
            buf.clear();
        } else {
            buf.drain(..upto);
        }
        self.buf = buf;
        res
    }
}

impl<W: Write> Write for SecureWriter<W> {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        // Buffer up to 14 Noise chunks (~917 KiB < ByteStream's 1 MiB frame cap) so typical
        // round messages flush in a single coalesced write_all with zero tiny tail frames.
        const AUTO_EMIT: usize = CHUNK * 14;
        if self.buf.is_empty() && b.len() >= AUTO_EMIT {
            let full = b.len() / CHUNK * CHUNK;
            self.encrypt_slice_and_send(&b[..full])?;
            self.buf.extend_from_slice(&b[full..]);
            return Ok(b.len());
        }
        self.buf.extend_from_slice(b);
        if self.buf.len() >= AUTO_EMIT {
            let full = self.buf.len() / CHUNK * CHUNK;
            self.emit(full)?;
        }
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        let n = self.buf.len();
        self.emit(n)?;
        self.inner.flush()
    }
}

pub struct SecureReader<R: Read> {
    inner: std::io::BufReader<R>,
    st: Arc<StatelessTransportState>,
    nonce: u64,
    buf: Vec<u8>,
    valid: usize,
    pos: usize,
    ct: Vec<u8>,
}

impl<R: Read> SecureReader<R> {
    pub fn new(inner: R, st: Arc<StatelessTransportState>) -> Self {
        Self {
            inner: std::io::BufReader::with_capacity(256 * 1024, inner),
            st,
            nonce: 0,
            buf: vec![0u8; MAXMSG],
            valid: 0,
            pos: 0,
            ct: vec![0u8; MAXMSG],
        }
    }
}

impl<R: Read> Read for SecureReader<R> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        if self.pos >= self.valid {
            let mut l = [0u8; 4];
            match self.inner.read_exact(&mut l) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(0),
                Err(e) => return Err(e),
            }
            let n = u32::from_le_bytes(l) as usize;
            if !(TAG..=MAXMSG).contains(&n) {
                return Err(std::io::Error::other("bad encrypted frame length"));
            }
            self.inner.read_exact(&mut self.ct[..n])?;
            // Zero-copy fast path: when the caller's slice can hold the entire frame
            // (including ring's in-place ciphertext scratch), decrypt directly into `out`.
            if out.len() >= n {
                let t_dec = Instant::now();
                let m = self
                    .st
                    .read_message(self.nonce, &self.ct[..n], out)
                    .map_err(|_| {
                        std::io::Error::other(
                            "link authentication failed (tampered, replayed or reordered frame)",
                        )
                    })?;
                NOISE_DEC_NS.fetch_add(t_dec.elapsed().as_nanos() as u64, Ordering::Relaxed);
                self.nonce += 1;
                return Ok(m);
            }
            let t_dec = Instant::now();
            let m = self
                .st
                .read_message(self.nonce, &self.ct[..n], &mut self.buf)
                .map_err(|_| {
                    std::io::Error::other(
                        "link authentication failed (tampered, replayed or reordered frame)",
                    )
                })?;
            NOISE_DEC_NS.fetch_add(t_dec.elapsed().as_nanos() as u64, Ordering::Relaxed);
            self.nonce += 1;
            self.valid = m;
            self.pos = 0;
        }
        let k = out.len().min(self.valid - self.pos);
        out[..k].copy_from_slice(&self.buf[self.pos..self.pos + k]);
        self.pos += k;
        Ok(k)
    }
}

/// Wrap a link in encryption when enabled (both ends must agree).
/// Plain links get a single 256 KiB BufReader/BufWriter so callers never need a second buffer layer.
pub fn wrap<R: Read + Send + 'static, W: Write + Send + 'static>(
    rd: R,
    wr: W,
    st: Option<Arc<StatelessTransportState>>,
) -> (Box<dyn Read + Send>, Box<dyn Write + Send>) {
    match st {
        Some(st) => (
            Box::new(SecureReader::new(rd, st.clone())),
            Box::new(SecureWriter::new(wr, st)),
        ),
        None => (
            Box::new(std::io::BufReader::with_capacity(256 * 1024, rd)),
            Box::new(std::io::BufWriter::with_capacity(256 * 1024, wr)),
        ),
    }
}

pub fn check_key(k: &[u8]) -> Result<[u8; 32]> {
    if k.len() != 32 {
        bail!("bad worker identity key");
    }
    let mut a = [0u8; 32];
    a.copy_from_slice(k);
    Ok(a)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// Run a real NK handshake over in-memory pipes (two threads).
    fn pair(
        pin_wrong_key: bool,
    ) -> Result<(Arc<StatelessTransportState>, Arc<StatelessTransportState>)> {
        let id = generate_identity()?;
        let key = if pin_wrong_key {
            generate_identity()?.public
        } else {
            id.public
        };
        let (c2w_tx, c2w_rx) = std::sync::mpsc::channel::<Vec<u8>>();
        let (w2c_tx, w2c_rx) = std::sync::mpsc::channel::<Vec<u8>>();
        struct Tx(std::sync::mpsc::Sender<Vec<u8>>);
        impl Write for Tx {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                let _ = self.0.send(b.to_vec());
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        struct Rx(std::sync::mpsc::Receiver<Vec<u8>>, Vec<u8>);
        impl Read for Rx {
            fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
                while self.1.is_empty() {
                    match self.0.recv() {
                        Ok(b) => self.1 = b,
                        Err(_) => return Ok(0),
                    }
                }
                let k = out.len().min(self.1.len());
                out[..k].copy_from_slice(&self.1[..k]);
                self.1.drain(..k);
                Ok(k)
            }
        }
        let w =
            std::thread::spawn(move || accept(&mut Rx(c2w_rx, Vec::new()), &mut Tx(w2c_tx), &id));
        let c = connect(&mut Rx(w2c_rx, Vec::new()), &mut Tx(c2w_tx), &key);
        let wres = w.join().unwrap();
        Ok((c?, wres?))
    }

    fn seal(st: &Arc<StatelessTransportState>, data: &[u8]) -> Vec<u8> {
        let mut w = SecureWriter::new(Vec::new(), st.clone());
        w.write_all(data).unwrap();
        w.flush().unwrap();
        w.inner
    }

    fn frames(b: &[u8]) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        let mut p = 0;
        while p < b.len() {
            let n = u32::from_le_bytes(b[p..p + 4].try_into().unwrap()) as usize;
            out.push(b[p..p + 4 + n].to_vec());
            p += 4 + n;
        }
        out
    }

    #[test]
    fn roundtrip_large_message() {
        let (c, w) = pair(false).unwrap();
        let data: Vec<u8> = (0..300_000u32).map(|i| (i * 7 + 3) as u8).collect();
        let wire = seal(&c, &data);
        assert!(!wire.windows(64).any(|x| x == &data[1000..1064]));
        let mut r = SecureReader::new(Cursor::new(wire), w);
        let mut got = Vec::new();
        r.read_to_end(&mut got).unwrap();
        assert_eq!(got, data);
    }

    #[test]
    fn tamper_replay_reorder_and_wrong_key_fail() {
        let (c, w) = pair(false).unwrap();
        let data = vec![42u8; 200_000];
        let wire = seal(&c, &data);
        let read_all = |b: Vec<u8>| -> std::io::Result<Vec<u8>> {
            let mut r = SecureReader::new(Cursor::new(b), w.clone());
            let mut got = Vec::new();
            r.read_to_end(&mut got).map(|_| got)
        };
        // bit flip
        let mut t = wire.clone();
        t[100] ^= 1;
        assert!(read_all(t).is_err());
        let f = frames(&wire);
        assert!(f.len() >= 3);
        // reorder two frames
        let mut sw = f.clone();
        sw.swap(0, 1);
        assert!(read_all(sw.concat()).is_err());
        // replay a frame
        let mut rp = f.clone();
        rp.insert(1, f[0].clone());
        assert!(read_all(rp.concat()).is_err());
        // drop a frame
        let mut dr = f.clone();
        dr.remove(1);
        assert!(read_all(dr.concat()).is_err());
        // worker -> client direction uses a different key: a reflected frame is rejected
        let mut r = SecureReader::new(Cursor::new(wire.clone()), c.clone());
        assert!(r.read_to_end(&mut Vec::new()).is_err());
        // a client that pins the wrong worker key cannot complete the handshake
        assert!(pair(true).is_err());
    }
}

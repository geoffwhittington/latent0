//! Noise NK encryption for typed transports. The outer relay sees only binary ciphertext.

use crate::{Frame, Transport, TransportError, decode_control, encode_control};
use snow::{Builder, StatelessTransportState, params::NoiseParams};
use std::sync::Arc;
use tokio::sync::Mutex;
use zeroize::Zeroize;

pub const PATTERN: &str = "Noise_NK_25519_ChaChaPoly_BLAKE2s";
const MAX_NOISE_MESSAGE: usize = 65_535;
const NOISE_TAG: usize = 16;
const RECORD_HEADER: usize = 24;
const CHUNK_BYTES: usize = MAX_NOISE_MESSAGE - NOISE_TAG - RECORD_HEADER;
const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;
const RECORD_MAGIC: &[u8; 4] = b"L0NF";

/// Persistent responder identity. The private key is zeroized when dropped.
pub struct NoiseIdentity {
    private: Vec<u8>,
    pub public: [u8; 32],
}

impl NoiseIdentity {
    pub fn generate() -> Result<Self, TransportError> {
        let keypair = Builder::new(pattern()?)
            .generate_keypair()
            .map_err(noise_error)?;
        let public: [u8; 32] = keypair
            .public
            .as_slice()
            .try_into()
            .map_err(|_| TransportError::Noise("unexpected Noise public key length".into()))?;
        Ok(Self {
            private: keypair.private,
            public,
        })
    }

    /// Persists this identity as `private[32] || public[32]` with owner-only permissions.
    pub fn save_to(&self, path: &std::path::Path) -> Result<(), TransportError> {
        use std::io::Write as _;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| TransportError::Noise(e.to_string()))?;
        }
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options
            .open(path)
            .map_err(|e| TransportError::Noise(e.to_string()))?;
        file.write_all(&self.private)
            .and_then(|_| file.write_all(&self.public))
            .and_then(|_| file.sync_all())
            .map_err(|e| TransportError::Noise(e.to_string()))
    }

    /// Loads an owner-only identity written by `save_to`.
    pub fn load_from(path: &std::path::Path) -> Result<Self, TransportError> {
        #[cfg(unix)]
        let metadata = std::fs::metadata(path).map_err(|e| TransportError::Noise(e.to_string()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if metadata.permissions().mode() & 0o077 != 0 {
                return Err(TransportError::Noise(
                    "worker identity file permissions must be 0600".into(),
                ));
            }
        }
        let mut bytes = std::fs::read(path).map_err(|e| TransportError::Noise(e.to_string()))?;
        if bytes.len() != 64 {
            bytes.zeroize();
            return Err(TransportError::Noise(
                "worker identity must contain 64 bytes".into(),
            ));
        }
        let private = bytes[..32].to_vec();
        let public = bytes[32..].try_into().expect("length checked");
        bytes.zeroize();
        Ok(Self { private, public })
    }
}

impl Drop for NoiseIdentity {
    fn drop(&mut self) {
        self.private.zeroize();
    }
}

/// A pinned, message-level Noise channel over any typed transport.
pub struct NoiseTransport<T> {
    inner: T,
    state: Arc<StatelessTransportState>,
    send_state: Mutex<SendState>,
    recv_state: Mutex<RecvState>,
}

#[derive(Default)]
struct SendState {
    nonce: u64,
    frame_id: u64,
}

#[derive(Default)]
struct RecvState {
    nonce: u64,
    frame_id: u64,
}

impl<T: Transport> NoiseTransport<T> {
    /// Client handshake. `worker_key` must come from a trusted/pinned worker record.
    pub async fn connect(inner: T, worker_key: &[u8; 32]) -> Result<Self, TransportError> {
        let mut hs = Builder::new(pattern()?)
            .remote_public_key(worker_key)
            .build_initiator()
            .map_err(noise_error)?;
        let mut buf = vec![0u8; MAX_NOISE_MESSAGE];
        let n = hs.write_message(&[], &mut buf).map_err(noise_error)?;
        inner.send(Frame::Data(buf[..n].to_vec())).await?;
        let reply = recv_handshake(&inner).await?;
        hs.read_message(&reply, &mut buf).map_err(noise_error)?;
        let state = hs.into_stateless_transport_mode().map_err(noise_error)?;
        Ok(Self::new(inner, state))
    }

    /// Worker handshake using its persistent static identity.
    pub async fn accept(inner: T, identity: &NoiseIdentity) -> Result<Self, TransportError> {
        let mut hs = Builder::new(pattern()?)
            .local_private_key(&identity.private)
            .build_responder()
            .map_err(noise_error)?;
        let hello = recv_handshake(&inner).await?;
        let mut buf = vec![0u8; MAX_NOISE_MESSAGE];
        hs.read_message(&hello, &mut buf).map_err(noise_error)?;
        let n = hs.write_message(&[], &mut buf).map_err(noise_error)?;
        inner.send(Frame::Data(buf[..n].to_vec())).await?;
        let state = hs.into_stateless_transport_mode().map_err(noise_error)?;
        Ok(Self::new(inner, state))
    }

    fn new(inner: T, state: StatelessTransportState) -> Self {
        Self {
            inner,
            state: Arc::new(state),
            send_state: Mutex::new(SendState::default()),
            recv_state: Mutex::new(RecvState::default()),
        }
    }

    fn seal_record(&self, plaintext: &[u8], nonce: &mut u64) -> Result<Frame, TransportError> {
        let mut ciphertext = vec![0u8; plaintext.len() + NOISE_TAG];
        let n = self
            .state
            .write_message(*nonce, plaintext, &mut ciphertext)
            .map_err(noise_error)?;
        *nonce = nonce
            .checked_add(1)
            .ok_or_else(|| TransportError::Noise("send nonce exhausted".into()))?;
        ciphertext.truncate(n);
        Ok(Frame::Data(ciphertext))
    }

    async fn recv_record(&self, nonce: &mut u64) -> Result<Vec<u8>, TransportError> {
        let ciphertext = match self.inner.recv().await? {
            Frame::Data(data) => data,
            Frame::Control(_) => {
                return Err(TransportError::Noise(
                    "unencrypted control frame received on Noise link".into(),
                ));
            }
        };
        if ciphertext.len() < NOISE_TAG || ciphertext.len() > MAX_NOISE_MESSAGE {
            return Err(TransportError::Noise("invalid Noise record length".into()));
        }
        let mut plaintext = vec![0u8; ciphertext.len() - NOISE_TAG];
        let n = self
            .state
            .read_message(*nonce, &ciphertext, &mut plaintext)
            .map_err(noise_error)?;
        *nonce = nonce
            .checked_add(1)
            .ok_or_else(|| TransportError::Noise("receive nonce exhausted".into()))?;
        plaintext.truncate(n);
        Ok(plaintext)
    }
}

impl<T: Transport> Transport for NoiseTransport<T> {
    async fn send(&self, frame: Frame) -> Result<(), TransportError> {
        let payload = match frame {
            Frame::Control(control) => {
                let mut bytes = vec![1];
                bytes.extend_from_slice(&encode_control(control)?);
                bytes
            }
            Frame::Data(data) => {
                let mut bytes = Vec::with_capacity(data.len() + 1);
                bytes.push(2);
                bytes.extend_from_slice(&data);
                bytes
            }
        };
        if payload.len() > MAX_FRAME_BYTES {
            return Err(TransportError::Noise("frame exceeds 64 MiB limit".into()));
        }
        let chunks = payload.len().div_ceil(CHUNK_BYTES);
        let chunk_count = u32::try_from(chunks)
            .map_err(|_| TransportError::Noise("too many Noise fragments".into()))?;
        let mut state = self.send_state.lock().await;
        let mut batch = Vec::with_capacity(chunks);
        let mut record = Vec::with_capacity(RECORD_HEADER + payload.len().min(CHUNK_BYTES));
        for (index, chunk) in payload.chunks(CHUNK_BYTES).enumerate() {
            record.clear();
            record.extend_from_slice(RECORD_MAGIC);
            record.extend_from_slice(&state.frame_id.to_le_bytes());
            record.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            record.extend_from_slice(&(index as u32).to_le_bytes());
            record.extend_from_slice(&chunk_count.to_le_bytes());
            record.extend_from_slice(chunk);
            batch.push(self.seal_record(&record, &mut state.nonce)?);
        }
        state.frame_id = state
            .frame_id
            .checked_add(1)
            .ok_or_else(|| TransportError::Noise("frame id exhausted".into()))?;
        // Pipeline all Noise chunks into a single WebSocket flush (zero protocol change)
        self.inner.send_batch(batch).await?;
        Ok(())
    }

    async fn recv(&self) -> Result<Frame, TransportError> {
        let mut state = self.recv_state.lock().await;
        let mut payload = Vec::new();
        let mut expected_total = None;
        let mut expected_chunks = None;
        let mut frame_id = None;
        let mut index = 0u32;
        loop {
            let record = self.recv_record(&mut state.nonce).await?;
            if record.len() < RECORD_HEADER || &record[..4] != RECORD_MAGIC {
                return Err(TransportError::Noise(
                    "invalid Noise fragment header".into(),
                ));
            }
            let id = u64::from_le_bytes(record[4..12].try_into().unwrap());
            let total = u32::from_le_bytes(record[12..16].try_into().unwrap()) as usize;
            let part = u32::from_le_bytes(record[16..20].try_into().unwrap());
            let parts = u32::from_le_bytes(record[20..24].try_into().unwrap());
            if total == 0 || total > MAX_FRAME_BYTES || parts == 0 {
                return Err(TransportError::Noise("invalid Noise fragment size".into()));
            }
            let count = total.div_ceil(CHUNK_BYTES) as u32;
            if parts != count || part != index || frame_id.is_some_and(|old| old != id) {
                return Err(TransportError::Noise(
                    "missing, reordered, or inconsistent Noise fragment".into(),
                ));
            }
            if expected_total.is_some_and(|old| old != total)
                || expected_chunks.is_some_and(|old| old != parts)
            {
                return Err(TransportError::Noise(
                    "inconsistent Noise fragment length".into(),
                ));
            }
            frame_id = Some(id);
            expected_total = Some(total);
            expected_chunks = Some(parts);
            let part_bytes = &record[RECORD_HEADER..];
            let expected_part_len = (total - payload.len()).min(CHUNK_BYTES);
            if part_bytes.len() != expected_part_len {
                return Err(TransportError::Noise(
                    "invalid Noise fragment payload length".into(),
                ));
            }
            payload.extend_from_slice(part_bytes);
            index += 1;
            if index == parts {
                if payload.len() != total || frame_id != Some(state.frame_id) {
                    return Err(TransportError::Noise("invalid Noise frame sequence".into()));
                }
                state.frame_id = state
                    .frame_id
                    .checked_add(1)
                    .ok_or_else(|| TransportError::Noise("frame id exhausted".into()))?;
                return match payload[0] {
                    1 => decode_control(&payload[1..]).map(Frame::Control),
                    2 => Ok(Frame::Data(payload[1..].to_vec())),
                    _ => Err(TransportError::Noise("unknown encrypted frame type".into())),
                };
            }
        }
    }
}

async fn recv_handshake<T: Transport>(inner: &T) -> Result<Vec<u8>, TransportError> {
    match inner.recv().await? {
        Frame::Data(data) => Ok(data),
        Frame::Control(_) => Err(TransportError::Noise(
            "control frame received during Noise handshake".into(),
        )),
    }
}

fn pattern() -> Result<NoiseParams, TransportError> {
    PATTERN
        .parse()
        .map_err(|err: snow::Error| TransportError::Noise(err.to_string()))
}

fn noise_error(error: snow::Error) -> TransportError {
    TransportError::Noise(error.to_string())
}

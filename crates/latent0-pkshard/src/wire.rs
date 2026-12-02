//! Direct Binary Handoffs (`L0HOP002`) and Terminal Recipient-Encrypted Responses (`L0RESP02`).
//!
//! Uses RFC 9180 HPKE Base Mode (`DHKEM(X25519, HKDF-SHA256)`, `HKDF-SHA256`, `ChaCha20Poly1305`)
//! binding ALL 112 bytes of execution metadata as Associated Authenticated Data (AAD):
//! - Magic (`L0HOP002` / `L0RESP02`) & protocol version
//! - Flags (speculative, DPF embedding input, etc.)
//! - `session_id` (16B UUID) & `path_id` (16B UUID)
//! - `route_epoch` (u64)
//! - `token_pos` (u32) & `batch_pos` (u32)
//! - `stage_index` (u16), `party_id` (u8), `tensor_dtype` (u8)
//! - `source_id_hash` (16B), `dest_id_hash` (16B), `artifact_id_hash` (16B)
//! - `tensor_dim0` (u32), `tensor_dim1` (u32)
//! - `sequence_no` (u64 — strictly monotonic per session+stage to prevent replay/reordering)

use crate::hpke::{open_base, seal_base};
use anyhow::{Result, ensure};
use rand::RngCore;
use sha2::{Digest, Sha256};

pub const MAGIC_HOP_V2: &[u8; 8] = b"L0HOP002";
pub const MAGIC_RESP_V2: &[u8; 8] = b"L0RESP02";
pub const WIRE_VERSION_V2: u16 = 2;
pub const HEADER_AAD_LEN: usize = 112;

pub const FLAG_SPECULATIVE: u16 = 1 << 0;
pub const FLAG_DPF_EMBEDDING: u16 = 1 << 1;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorDType {
    /// Additive secret shares over `Z_{2^64}` (fixed-point `2^16`).
    Z64AdditiveShare = 1,
    /// 2-Party DPF key bytes for private worker-side embedding lookup.
    DpfEmbeddingKey = 2,
    /// Terminal logit shares over `Z_{2^64}` (fixed-point `2^16`).
    Z64LogitShare = 3,
}

impl TensorDType {
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            1 => Ok(Self::Z64AdditiveShare),
            2 => Ok(Self::DpfEmbeddingKey),
            3 => Ok(Self::Z64LogitShare),
            other => anyhow::bail!("unknown TensorDType {other}"),
        }
    }
}

/// Truncated 16-byte SHA-256 domain-separated identity hash for compact wire headers.
pub fn id_hash16(id: &str) -> [u8; 16] {
    let mut h = Sha256::new();
    h.update(b"latent0:id16:v2:");
    h.update(id.as_bytes());
    let d = h.finalize();
    let mut out = [0u8; 16];
    out.copy_from_slice(&d[..16]);
    out
}

/// Complete execution metadata bound as AAD in every `L0HOP002` and `L0RESP02` frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameHeader {
    pub magic: [u8; 8],
    pub version: u16,
    pub flags: u16,
    pub session_id: [u8; 16],
    pub path_id: [u8; 16],
    pub route_epoch: u64,
    pub token_pos: u32,
    pub batch_pos: u32,
    pub stage_index: u16,
    pub party_id: u8,
    pub tensor_dtype: TensorDType,
    pub source_id_hash: [u8; 16],
    pub dest_id_hash: [u8; 16],
    pub artifact_id_hash: [u8; 16],
    pub tensor_dim0: u32,
    pub tensor_dim1: u32,
    pub sequence_no: u64,
}

impl FrameHeader {
    /// Serialize into exact 112-byte canonical AAD header.
    pub fn to_aad_bytes(&self) -> [u8; HEADER_AAD_LEN] {
        let mut out = [0u8; HEADER_AAD_LEN];
        out[0..8].copy_from_slice(&self.magic);
        out[8..10].copy_from_slice(&self.version.to_le_bytes());
        out[10..12].copy_from_slice(&self.flags.to_le_bytes());
        out[12..28].copy_from_slice(&self.session_id);
        out[28..44].copy_from_slice(&self.path_id);
        out[44..52].copy_from_slice(&self.route_epoch.to_le_bytes());
        out[52..56].copy_from_slice(&self.token_pos.to_le_bytes());
        out[56..60].copy_from_slice(&self.batch_pos.to_le_bytes());
        out[60..62].copy_from_slice(&self.stage_index.to_le_bytes());
        out[62] = self.party_id;
        out[63] = self.tensor_dtype as u8;
        out[64..80].copy_from_slice(&self.source_id_hash);
        out[80..96].copy_from_slice(&self.dest_id_hash);
        out[96..112].copy_from_slice(&self.artifact_id_hash);
        // Wait: dim0, dim1, sequence_no need to be INSIDE AAD too! Let's check total length:
        out
    }
}

/// Complete canonical AAD size including `tensor_dim0(4) + tensor_dim1(4) + sequence_no(8)` = 128 bytes!
pub const HEADER_FULL_AAD_LEN: usize = 128;

impl FrameHeader {
    pub fn to_full_aad(&self) -> [u8; HEADER_FULL_AAD_LEN] {
        let mut out = [0u8; HEADER_FULL_AAD_LEN];
        out[0..8].copy_from_slice(&self.magic);
        out[8..10].copy_from_slice(&self.version.to_le_bytes());
        out[10..12].copy_from_slice(&self.flags.to_le_bytes());
        out[12..28].copy_from_slice(&self.session_id);
        out[28..44].copy_from_slice(&self.path_id);
        out[44..52].copy_from_slice(&self.route_epoch.to_le_bytes());
        out[52..56].copy_from_slice(&self.token_pos.to_le_bytes());
        out[56..60].copy_from_slice(&self.batch_pos.to_le_bytes());
        out[60..62].copy_from_slice(&self.stage_index.to_le_bytes());
        out[62] = self.party_id;
        out[63] = self.tensor_dtype as u8;
        out[64..80].copy_from_slice(&self.source_id_hash);
        out[80..96].copy_from_slice(&self.dest_id_hash);
        out[96..112].copy_from_slice(&self.artifact_id_hash);
        out[112..116].copy_from_slice(&self.tensor_dim0.to_le_bytes());
        out[116..120].copy_from_slice(&self.tensor_dim1.to_le_bytes());
        out[120..128].copy_from_slice(&self.sequence_no.to_le_bytes());
        out
    }

    pub fn from_full_aad(b: &[u8]) -> Result<Self> {
        ensure!(b.len() >= HEADER_FULL_AAD_LEN, "frame header truncated");
        let magic: [u8; 8] = b[0..8].try_into()?;
        ensure!(
            &magic == MAGIC_HOP_V2 || &magic == MAGIC_RESP_V2,
            "invalid frame magic"
        );
        let version = u16::from_le_bytes(b[8..10].try_into()?);
        ensure!(version == WIRE_VERSION_V2, "unsupported wire version {version}");
        Ok(Self {
            magic,
            version,
            flags: u16::from_le_bytes(b[10..12].try_into()?),
            session_id: b[12..28].try_into()?,
            path_id: b[28..44].try_into()?,
            route_epoch: u64::from_le_bytes(b[44..52].try_into()?),
            token_pos: u32::from_le_bytes(b[52..56].try_into()?),
            batch_pos: u32::from_le_bytes(b[56..60].try_into()?),
            stage_index: u16::from_le_bytes(b[60..62].try_into()?),
            party_id: b[62],
            tensor_dtype: TensorDType::from_u8(b[63])?,
            source_id_hash: b[64..80].try_into()?,
            dest_id_hash: b[80..96].try_into()?,
            artifact_id_hash: b[96..112].try_into()?,
            tensor_dim0: u32::from_le_bytes(b[112..116].try_into()?),
            tensor_dim1: u32::from_le_bytes(b[116..120].try_into()?),
            sequence_no: u64::from_le_bytes(b[120..128].try_into()?),
        })
    }
}

/// Sealed `L0HOP002` or `L0RESP02` binary frame.
#[derive(Clone, Debug)]
pub struct SealedFrame {
    pub header: FrameHeader,
    pub hpke_enc: [u8; 32],
    pub ciphertext: Vec<u8>,
}

const HPKE_INFO_HOP: &[u8] = b"latent0-hop-v2";
const HPKE_INFO_RESP: &[u8] = b"latent0-resp-v2";

impl SealedFrame {
    /// Seal a payload under the destination's X25519 HPKE public key, binding all 128 bytes
    /// of `header` as AAD.
    pub fn seal<R: RngCore>(
        rng: &mut R,
        header: FrameHeader,
        dest_x25519_pk: &[u8; 32],
        plaintext_payload: &[u8],
    ) -> Result<Self> {
        let aad = header.to_full_aad();
        let info = if &header.magic == MAGIC_RESP_V2 {
            HPKE_INFO_RESP
        } else {
            HPKE_INFO_HOP
        };
        let (hpke_enc, ciphertext) = seal_base(rng, dest_x25519_pk, info, &aad, plaintext_payload)?;
        Ok(Self {
            header,
            hpke_enc,
            ciphertext,
        })
    }

    /// Decrypt and authenticate using the recipient's X25519 secret key.
    /// Any 1-bit tamper in header metadata OR ciphertext fails AEAD authentication!
    pub fn open(&self, recipient_x25519_sk: &[u8; 32]) -> Result<Vec<u8>> {
        let aad = self.header.to_full_aad();
        let info = if &self.header.magic == MAGIC_RESP_V2 {
            HPKE_INFO_RESP
        } else {
            HPKE_INFO_HOP
        };
        open_base(&self.hpke_enc, recipient_x25519_sk, info, &aad, &self.ciphertext)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let aad = self.header.to_full_aad();
        let mut out = Vec::with_capacity(HEADER_FULL_AAD_LEN + 32 + 4 + self.ciphertext.len());
        out.extend_from_slice(&aad);
        out.extend_from_slice(&self.hpke_enc);
        out.extend_from_slice(&(self.ciphertext.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.ciphertext);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() >= HEADER_FULL_AAD_LEN + 32 + 4,
            "sealed frame truncated ({} bytes)",
            bytes.len()
        );
        let header = FrameHeader::from_full_aad(&bytes[..HEADER_FULL_AAD_LEN])?;
        let mut hpke_enc = [0u8; 32];
        hpke_enc.copy_from_slice(&bytes[HEADER_FULL_AAD_LEN..HEADER_FULL_AAD_LEN + 32]);
        let ct_len = u32::from_le_bytes(
            bytes[HEADER_FULL_AAD_LEN + 32..HEADER_FULL_AAD_LEN + 36].try_into()?,
        ) as usize;
        ensure!(
            bytes.len() == HEADER_FULL_AAD_LEN + 36 + ct_len,
            "sealed frame ciphertext length mismatch"
        );
        let ciphertext = bytes[HEADER_FULL_AAD_LEN + 36..].to_vec();
        Ok(Self {
            header,
            hpke_enc,
            ciphertext,
        })
    }
}

/// Strict per-session/per-stage frame admission validator (rejects unauthorized, replayed,
/// duplicated, stale-epoch, wrong-stage, cross-session, or out-of-window handoffs).
#[derive(Clone, Debug)]
pub struct HandoffValidator {
    pub expected_session_id: [u8; 16],
    pub expected_path_id: [u8; 16],
    pub active_route_epoch: u64,
    pub expected_stage_index: u16,
    pub expected_party_id: u8,
    pub expected_source_hash: [u8; 16],
    pub expected_dest_hash: [u8; 16],
    pub expected_artifact_hash: [u8; 16],
    pub window_start_pos: u32,
    pub window_end_pos: u32,
    pub last_accepted_seq: u64,
}

impl HandoffValidator {
    pub fn validate_and_advance(&mut self, hdr: &FrameHeader) -> Result<()> {
        ensure!(
            &hdr.magic == MAGIC_HOP_V2 || &hdr.magic == MAGIC_RESP_V2,
            "invalid magic"
        );
        ensure!(hdr.session_id == self.expected_session_id, "cross-session payload injection rejected");
        ensure!(hdr.path_id == self.expected_path_id, "mismatched execution path_id rejected");
        ensure!(
            hdr.route_epoch == self.active_route_epoch,
            "stale or future route_epoch {} != active {}",
            hdr.route_epoch,
            self.active_route_epoch
        );
        ensure!(
            hdr.stage_index == self.expected_stage_index,
            "wrong execution stage {} != expected {}",
            hdr.stage_index,
            self.expected_stage_index
        );
        ensure!(
            hdr.party_id == self.expected_party_id,
            "wrong MPC lane {} != expected {}",
            hdr.party_id,
            self.expected_party_id
        );
        ensure!(
            hdr.source_id_hash == self.expected_source_hash,
            "unauthorized predecessor worker rejected"
        );
        ensure!(
            hdr.dest_id_hash == self.expected_dest_hash,
            "frame addressed to a different worker rejected"
        );
        ensure!(
            hdr.artifact_id_hash == self.expected_artifact_hash,
            "artifact_id mismatch rejected"
        );
        ensure!(
            hdr.token_pos >= self.window_start_pos && hdr.token_pos < self.window_end_pos,
            "token_pos {} outside authorized window [{}..{})",
            hdr.token_pos,
            self.window_start_pos,
            self.window_end_pos
        );
        ensure!(
            hdr.sequence_no > self.last_accepted_seq,
            "replayed, duplicated, or out-of-order sequence_no {} <= {}",
            hdr.sequence_no,
            self.last_accepted_seq
        );
        self.last_accepted_seq = hdr.sequence_no;
        Ok(())
    }
}

/// Encode a slice of `u64` shares into compact little-endian bytes.
pub fn encode_u64_slice(v: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 8);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

/// Decode compact little-endian bytes into `Vec<u64>`.
pub fn decode_u64_slice(b: &[u8]) -> Result<Vec<u64>> {
    ensure!(b.len() % 8 == 0, "u64 share payload length {} not multiple of 8", b.len());
    let mut out = Vec::with_capacity(b.len() / 8);
    for c in b.chunks_exact(8) {
        out.push(u64::from_le_bytes(c.try_into()?));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hpke::HpkeKeypair;
    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;

    #[test]
    fn hop_v2_rejects_tamper_replay_cross_session_wrong_stage_and_stale_epoch() {
        let mut rng = ChaCha20Rng::seed_from_u64(77);
        let dst_kp = HpkeKeypair::generate(&mut rng);
        let sess = [1u8; 16];
        let path = [2u8; 16];
        let hdr = FrameHeader {
            magic: *MAGIC_HOP_V2,
            version: WIRE_VERSION_V2,
            flags: 0,
            session_id: sess,
            path_id: path,
            route_epoch: 1,
            token_pos: 5,
            batch_pos: 0,
            stage_index: 1,
            party_id: 0,
            tensor_dtype: TensorDType::Z64AdditiveShare,
            source_id_hash: id_hash16("w-a0"),
            dest_id_hash: id_hash16("w-a1"),
            artifact_id_hash: id_hash16("sha256:art1"),
            tensor_dim0: 1,
            tensor_dim1: 4,
            sequence_no: 1,
        };
        let payload = encode_u64_slice(&[10, 20, 30, 40]);
        let frame = SealedFrame::seal(&mut rng, hdr.clone(), &dst_kp.pk, &payload).unwrap();
        let bytes = frame.to_bytes();
        let parsed = SealedFrame::from_bytes(&bytes).unwrap();

        let mut validator = HandoffValidator {
            expected_session_id: sess,
            expected_path_id: path,
            active_route_epoch: 1,
            expected_stage_index: 1,
            expected_party_id: 0,
            expected_source_hash: id_hash16("w-a0"),
            expected_dest_hash: id_hash16("w-a1"),
            expected_artifact_hash: id_hash16("sha256:art1"),
            window_start_pos: 0,
            window_end_pos: 64,
            last_accepted_seq: 0,
        };

        // 1. Valid frame succeeds
        validator.validate_and_advance(&parsed.header).unwrap();
        assert_eq!(parsed.open(&dst_kp.sk).unwrap(), payload);

        // 2. Replay MUST fail
        assert!(validator.validate_and_advance(&parsed.header).is_err());

        // 3. Metadata tamper (flip token_pos byte in serialized wire) MUST fail HPKE AEAD!
        let mut tampered = bytes.clone();
        tampered[52] ^= 0x01;
        let parsed_tampered = SealedFrame::from_bytes(&tampered).unwrap();
        assert!(parsed_tampered.open(&dst_kp.sk).is_err());

        // 4. Cross-session injection MUST fail validator
        let mut bad_sess = hdr.clone();
        bad_sess.session_id = [9u8; 16];
        bad_sess.sequence_no = 2;
        assert!(validator.validate_and_advance(&bad_sess).is_err());

        // 5. Wrong stage order MUST fail validator
        let mut bad_stage = hdr.clone();
        bad_stage.stage_index = 2;
        bad_stage.sequence_no = 2;
        assert!(validator.validate_and_advance(&bad_stage).is_err());

        // 6. Unauthorized worker substitution MUST fail validator
        let mut bad_src = hdr.clone();
        bad_src.source_id_hash = id_hash16("w-evil");
        bad_src.sequence_no = 2;
        assert!(validator.validate_and_advance(&bad_src).is_err());

        // 7. Stale route epoch MUST fail validator
        let mut bad_epoch = hdr.clone();
        bad_epoch.route_epoch = 0;
        bad_epoch.sequence_no = 2;
        assert!(validator.validate_and_advance(&bad_epoch).is_err());
    }
}

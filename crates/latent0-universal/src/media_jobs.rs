//! Phase 6 (§19, §20): Encrypted API-Boundary Media Storage & Async Multimodal Job Manager.
//!
//! Security & privacy invariants:
//! - Private user prompts, input images/audio, and generated media (PNG, WAV, video) live
//!   STRICTLY inside the trusted API boundary encrypted at rest with per-tenant ChaCha20-Poly1305 keys!
//! - NEVER stored in the public model artifact registry!
//! - Download URLs carry HMAC-SHA256 expiring tokens bound to `(tenant_id, media_id, expires_unix_s)`.
//! - Cross-tenant access and expired URLs are deterministically rejected!

use anyhow::{Result, bail, ensure};
use chacha20poly1305::aead::{Aead, KeyInit};
use chacha20poly1305::{ChaCha20Poly1305, Nonce};
use hmac::{Hmac, Mac};
use rand::RngCore;
use rand::rngs::OsRng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

type HmacSha256 = Hmac<Sha256>;

fn now_unix_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StoredMediaMeta {
    pub media_id: String,
    pub tenant_id: String,
    pub mime_type: String,
    pub plain_size_bytes: usize,
    pub sha256_hex: String,
    pub created_unix_s: u64,
    pub expires_unix_s: u64,
}

struct EncryptedBlob {
    meta: StoredMediaMeta,
    nonce: [u8; 12],
    ciphertext: Vec<u8>,
}

/// Encrypted API-boundary media store with per-tenant key derivation & signed expiring URLs.
pub struct EncryptedMediaStore {
    master_key: [u8; 32],
    hmac_key: [u8; 32],
    disk_dir: Option<PathBuf>,
    blobs: Mutex<HashMap<String, EncryptedBlob>>,
}

impl EncryptedMediaStore {
    pub fn new(master_key: [u8; 32], hmac_key: [u8; 32], disk_dir: Option<PathBuf>) -> Result<Self> {
        if let Some(dir) = &disk_dir {
            std::fs::create_dir_all(dir)?;
        }
        Ok(Self {
            master_key,
            hmac_key,
            disk_dir,
            blobs: Mutex::new(HashMap::new()),
        })
    }

    fn tenant_key(&self, tenant_id: &str) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"latent0-media-tenant-key-v1");
        h.update(self.master_key);
        h.update(tenant_id.as_bytes());
        h.finalize().into()
    }

    /// Encrypt and store private media inside the API boundary; returns metadata + signed expiring URL token.
    pub fn put(
        &self,
        tenant_id: &str,
        mime_type: &str,
        plaintext: &[u8],
        ttl_seconds: u64,
    ) -> Result<(StoredMediaMeta, String)> {
        let media_id = format!("med_{}", uuid::Uuid::new_v4().simple());
        let key = self.tenant_key(tenant_id);
        let cipher = ChaCha20Poly1305::new((&key).into());
        let mut nonce_bytes = [0u8; 12];
        OsRng.fill_bytes(&mut nonce_bytes);
        let ct = cipher
            .encrypt(Nonce::from_slice(&nonce_bytes), plaintext)
            .map_err(|_| anyhow::anyhow!("media encryption failed"))?;

        let now = now_unix_s();
        let expires = now.saturating_add(ttl_seconds.max(1));
        let sha: [u8; 32] = Sha256::digest(plaintext).into();
        let meta = StoredMediaMeta {
            media_id: media_id.clone(),
            tenant_id: tenant_id.to_string(),
            mime_type: mime_type.to_string(),
            plain_size_bytes: plaintext.len(),
            sha256_hex: sha.iter().map(|b| format!("{b:02x}")).collect(),
            created_unix_s: now,
            expires_unix_s: expires,
        };

        if let Some(dir) = &self.disk_dir {
            // Store ONLY ciphertext + nonce on disk (never plaintext!).
            let mut on_disk = Vec::with_capacity(12 + ct.len());
            on_disk.extend_from_slice(&nonce_bytes);
            on_disk.extend_from_slice(&ct);
            std::fs::write(dir.join(format!("{media_id}.enc")), &on_disk)?;
        }

        let token = self.sign_url_token(tenant_id, &media_id, expires);
        self.blobs.lock().unwrap().insert(
            media_id,
            EncryptedBlob {
                meta: meta.clone(),
                nonce: nonce_bytes,
                ciphertext: ct,
            },
        );
        Ok((meta, token))
    }

    pub fn sign_url_token(&self, tenant_id: &str, media_id: &str, expires_unix_s: u64) -> String {
        let mut mac = <HmacSha256 as Mac>::new_from_slice(&self.hmac_key).unwrap();
        mac.update(tenant_id.as_bytes());
        mac.update(b"|");
        mac.update(media_id.as_bytes());
        mac.update(b"|");
        mac.update(&expires_unix_s.to_le_bytes());
        let tag = mac.finalize().into_bytes();
        let hex: String = tag.iter().map(|b| format!("{b:02x}")).collect();
        format!("{expires_unix_s}.{hex}")
    }

    /// Decrypt media ONLY if tenant matches, signature is valid, and URL has not expired!
    pub fn get_authorized(
        &self,
        tenant_id: &str,
        media_id: &str,
        url_token: &str,
    ) -> Result<(StoredMediaMeta, Vec<u8>)> {
        let (exp_str, sig_hex) = url_token
            .split_once('.')
            .ok_or_else(|| anyhow::anyhow!("malformed signed media token"))?;
        let exp: u64 = exp_str.parse()?;
        ensure!(now_unix_s() <= exp, "signed media URL expired");
        let expected = self.sign_url_token(tenant_id, media_id, exp);
        ensure!(
            expected == format!("{exp}.{sig_hex}"),
            "unauthorized media token or tenant mismatch"
        );

        let guard = self.blobs.lock().unwrap();
        let blob = guard
            .get(media_id)
            .ok_or_else(|| anyhow::anyhow!("media '{media_id}' not found"))?;
        ensure!(blob.meta.tenant_id == tenant_id, "cross-tenant media access denied");
        ensure!(now_unix_s() <= blob.meta.expires_unix_s, "media TTL expired");

        let key = self.tenant_key(tenant_id);
        let cipher = ChaCha20Poly1305::new((&key).into());
        let plain = cipher
            .decrypt(Nonce::from_slice(&blob.nonce), blob.ciphertext.as_ref())
            .map_err(|_| anyhow::anyhow!("media decryption failed"))?;
        Ok((blob.meta.clone(), plain))
    }

    pub fn delete(&self, tenant_id: &str, media_id: &str) -> Result<()> {
        let mut guard = self.blobs.lock().unwrap();
        if let Some(b) = guard.get(media_id) {
            ensure!(b.meta.tenant_id == tenant_id, "cross-tenant delete denied");
        } else {
            bail!("media '{media_id}' not found");
        }
        guard.remove(media_id);
        if let Some(dir) = &self.disk_dir {
            let _ = std::fs::remove_file(dir.join(format!("{media_id}.enc")));
        }
        Ok(())
    }
}

// =========================================================================
// Async Job Lifecycle Manager (`/v1/jobs`, `/v1/videos`, §19)
// =========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Queued,
    Running,
    Succeeded,
    Failed,
    Cancelled,
    Expired,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AsyncJobRecord {
    pub job_id: String,
    pub tenant_id: String,
    pub model: String,
    pub task: String,
    pub status: JobStatus,
    pub progress_pct: f32,
    pub created_unix_s: u64,
    pub updated_unix_s: u64,
    pub output_media_id: Option<String>,
    pub output_url_token: Option<String>,
    pub output_mime_type: Option<String>,
    pub error: Option<String>,
}

#[derive(Clone, Default)]
pub struct AsyncJobManager {
    jobs: Arc<Mutex<HashMap<String, AsyncJobRecord>>>,
}

impl AsyncJobManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn submit(&self, tenant_id: &str, model: &str, task: &str) -> AsyncJobRecord {
        let now = now_unix_s();
        let rec = AsyncJobRecord {
            job_id: format!("job_{}", uuid::Uuid::new_v4().simple()),
            tenant_id: tenant_id.to_string(),
            model: model.to_string(),
            task: task.to_string(),
            status: JobStatus::Queued,
            progress_pct: 0.0,
            created_unix_s: now,
            updated_unix_s: now,
            output_media_id: None,
            output_url_token: None,
            output_mime_type: None,
            error: None,
        };
        self.jobs.lock().unwrap().insert(rec.job_id.clone(), rec.clone());
        rec
    }

    pub fn set_running(&self, job_id: &str, progress_pct: f32) {
        if let Some(j) = self.jobs.lock().unwrap().get_mut(job_id) {
            if j.status != JobStatus::Cancelled {
                j.status = JobStatus::Running;
                j.progress_pct = progress_pct.clamp(0.0, 99.9);
                j.updated_unix_s = now_unix_s();
            }
        }
    }

    pub fn complete(&self, job_id: &str, media_id: String, url_token: String, mime_type: String) {
        if let Some(j) = self.jobs.lock().unwrap().get_mut(job_id) {
            if j.status != JobStatus::Cancelled {
                j.status = JobStatus::Succeeded;
                j.progress_pct = 100.0;
                j.output_media_id = Some(media_id);
                j.output_url_token = Some(url_token);
                j.output_mime_type = Some(mime_type);
                j.updated_unix_s = now_unix_s();
            }
        }
    }

    pub fn fail(&self, job_id: &str, err: String) {
        if let Some(j) = self.jobs.lock().unwrap().get_mut(job_id) {
            j.status = JobStatus::Failed;
            j.error = Some(err);
            j.updated_unix_s = now_unix_s();
        }
    }

    pub fn cancel(&self, tenant_id: &str, job_id: &str) -> Result<AsyncJobRecord> {
        let mut map = self.jobs.lock().unwrap();
        let j = map.get_mut(job_id).ok_or_else(|| anyhow::anyhow!("job '{job_id}' not found"))?;
        ensure!(j.tenant_id == tenant_id, "cross-tenant cancel denied");
        j.status = JobStatus::Cancelled;
        j.updated_unix_s = now_unix_s();
        Ok(j.clone())
    }

    pub fn get(&self, tenant_id: &str, job_id: &str) -> Result<AsyncJobRecord> {
        let map = self.jobs.lock().unwrap();
        let j = map.get(job_id).ok_or_else(|| anyhow::anyhow!("job '{job_id}' not found"))?;
        ensure!(j.tenant_id == tenant_id, "cross-tenant job access denied");
        Ok(j.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encrypted_media_enforces_tenant_isolation_and_expiry() {
        let store = EncryptedMediaStore::new([0x11u8; 32], [0x22u8; 32], None).unwrap();
        let payload = b"PNG-PRIVATE-IMAGE-BYTES";
        let (meta, tok) = store.put("tenant-a", "image/png", payload, 300).unwrap();

        // Authorized tenant A succeeds
        let (m2, got) = store.get_authorized("tenant-a", &meta.media_id, &tok).unwrap();
        assert_eq!(got, payload);
        assert_eq!(m2.mime_type, "image/png");

        // Cross-tenant B MUST be rejected!
        assert!(store.get_authorized("tenant-b", &meta.media_id, &tok).is_err());

        // Expired token MUST be rejected!
        let expired_tok = store.sign_url_token("tenant-a", &meta.media_id, 1);
        assert!(store.get_authorized("tenant-a", &meta.media_id, &expired_tok).is_err());
    }
}

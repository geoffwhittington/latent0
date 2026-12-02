//! Canonical serialization and digest primitives shared by the registry and verifier.

use anyhow::{Context, Result, ensure};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// v3: per-round receipt digests and checkpoint bindings use BLAKE3 (`blake3:`). A worker
/// and a client on different protocol versions refuse each other at LOAD (manifest and load
/// receipt protocol checks) instead of failing round receipts as if a worker cheated.
pub const PROTOCOL: &str = "latent0-ss/3";

pub mod manifest;
pub mod slices;

pub use manifest::*;

// ------------------------------------------------------------------ hashing & canonical JSON

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

pub fn unhex(s: &str) -> Result<Vec<u8>> {
    ensure!(s.len() % 2 == 0, "odd hex length");
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).context("bad hex"))
        .collect()
}

pub fn sha256(b: &[u8]) -> [u8; 32] {
    Sha256::digest(b).into()
}

/// `sha256:<hex>`
pub fn digest_str(b: &[u8]) -> String {
    format!("sha256:{}", hex(&sha256(b)))
}

/// `blake3:<hex>` — 256-bit BLAKE3 for large per-round data (receipt input/output
/// digests, checkpoint bindings). Several times faster than SHA-256 in software on CPUs
/// without SHA extensions. Content addresses of shards and manifests stay SHA-256.
pub fn round_digest_str(b: &[u8]) -> String {
    format!("blake3:{}", blake3::hash(b).to_hex())
}

/// Create a new private key file. Key persistence is intentionally unavailable on targets
/// where this crate cannot enforce restrictive file permissions.
#[cfg(unix)]
pub fn create_private_file(path: &std::path::Path) -> Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    Ok(std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)?)
}

#[cfg(not(unix))]
pub fn create_private_file(_path: &std::path::Path) -> Result<std::fs::File> {
    anyhow::bail!("private key file creation requires Unix file permissions")
}

// ------------------------------------------------------------------ shard payload digests
//
// A shard's `payload_digest` names its algorithm. `sha256:` was the only one before
// 2026-11-20; new registrations use `blake3:` (LATENT0_PAYLOAD_DIGEST=sha256 keeps the old
// behaviour). On this laptop BLAKE3 hashes ~15x faster per core than SHA-256 and runs in
// parallel within one shard (~60x on 4 cores), which dominates every full pass over a large
// model. Both are 256-bit cryptographic hashes; verification always uses the algorithm the
// SIGNED manifest names, and an unknown algorithm never verifies.

/// Algorithm for new registrations.
pub fn payload_alg_blake3() -> bool {
    std::env::var("LATENT0_PAYLOAD_DIGEST").map_or(true, |v| v != "sha256")
}

/// Payload digest for a new registration.
pub fn payload_digest(b: &[u8]) -> String {
    if payload_alg_blake3() { blake3_str(b) } else { digest_str(b) }
}

fn blake3_str(b: &[u8]) -> String {
    let mut h = blake3::Hasher::new();
    if b.len() >= 1 << 20 {
        h.update_rayon(b);
    } else {
        h.update(b);
    }
    format!("blake3:{}", h.finalize().to_hex())
}

/// Does `b` match the signed payload digest `expected` (under the algorithm it names)?
pub fn verify_payload(expected: &str, b: &[u8]) -> bool {
    if expected.starts_with("blake3:") {
        blake3_str(b) == expected
    } else if expected.starts_with("sha256:") {
        digest_str(b) == expected
    } else {
        false
    }
}

/// Streaming payload hasher for the algorithm `expected` names (downloads).
pub enum PayloadHasher {
    Sha256(Sha256),
    Blake3(Box<blake3::Hasher>),
    Unknown,
}

impl PayloadHasher {
    pub fn for_digest(expected: &str) -> Self {
        if expected.starts_with("blake3:") {
            Self::Blake3(Box::new(blake3::Hasher::new()))
        } else if expected.starts_with("sha256:") {
            Self::Sha256(Sha256::new())
        } else {
            Self::Unknown
        }
    }
    pub fn update(&mut self, b: &[u8]) {
        match self {
            Self::Sha256(h) => h.update(b),
            Self::Blake3(h) => {
                h.update(b);
            }
            Self::Unknown => {}
        }
    }
    /// The digest string, or `None` for an unknown algorithm (never matches).
    pub fn finish(self) -> Option<String> {
        match self {
            Self::Sha256(h) => Some(format!("sha256:{}", hex(&h.finalize()))),
            Self::Blake3(h) => Some(format!("blake3:{}", h.finalize().to_hex())),
            Self::Unknown => None,
        }
    }
}

pub fn parse_digest(s: &str) -> Result<[u8; 32]> {
    let h = s
        .strip_prefix("sha256:")
        .context("digest must start with sha256:")?;
    let v = unhex(h)?;
    ensure!(v.len() == 32, "digest length");
    Ok(v.try_into().unwrap())
}

fn canon_into(v: &serde_json::Value, out: &mut Vec<u8>) -> Result<()> {
    use serde_json::Value::*;
    match v {
        Null => out.extend_from_slice(b"null"),
        Bool(b) => out.extend_from_slice(if *b { b"true" } else { b"false" }),
        Number(n) => {
            ensure!(
                n.is_i64() || n.is_u64(),
                "canonical JSON: floats are not allowed ({n})"
            );
            out.extend_from_slice(n.to_string().as_bytes());
        }
        String(s) => out.extend_from_slice(serde_json::to_string(s)?.as_bytes()),
        Array(a) => {
            out.push(b'[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                canon_into(x, out)?;
            }
            out.push(b']');
        }
        Object(m) => {
            let sorted: BTreeMap<&std::string::String, &serde_json::Value> = m.iter().collect();
            out.push(b'{');
            for (i, (k, x)) in sorted.into_iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                out.extend_from_slice(serde_json::to_string(k)?.as_bytes());
                out.push(b':');
                canon_into(x, out)?;
            }
            out.push(b'}');
        }
    }
    Ok(())
}

/// Canonical JSON bytes of any serialisable value.
pub fn canonical<T: Serialize>(v: &T) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    canon_into(&serde_json::to_value(v)?, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn canonical_objects_sort_keys_and_reject_floats() {
        assert_eq!(
            canonical(&json!({"z": 1, "a": [true, "x"]})).unwrap(),
            br#"{"a":[true,"x"],"z":1}"#
        );
        assert!(canonical(&json!({"not_an_integer": 1.5})).is_err());
    }

    #[test]
    fn digests_roundtrip() {
        let digest = digest_str(b"latent0");
        assert_eq!(parse_digest(&digest).unwrap(), sha256(b"latent0"));
        assert_eq!(hex(&unhex(&hex(b"bytes")).unwrap()), hex(b"bytes"));
    }
}

#[cfg(test)]
mod payload_digest_tests {
    use super::*;

    #[test]
    fn payload_digests_verify_under_the_algorithm_they_name() {
        let data: Vec<u8> = (0..(3u32 << 20)).map(|i| (i * 31 % 251) as u8).collect();
        let sha = digest_str(&data);
        let b3 = blake3_str(&data);
        assert!(b3.starts_with("blake3:") && b3.len() == 7 + 64);
        assert!(verify_payload(&sha, &data) && verify_payload(&b3, &data));
        let mut bad = data.clone();
        bad[123_457] ^= 1;
        assert!(!verify_payload(&sha, &bad) && !verify_payload(&b3, &bad), "one flipped bit fails both");
        // a digest is only ever checked with the algorithm it names: no cross-acceptance,
        // and an unknown algorithm never verifies
        assert!(!verify_payload(&format!("blake3:{}", &sha[7..]), &data));
        assert!(!verify_payload(&format!("md5:{}", &sha[7..]), &data));
        // streaming (downloads) == one-shot, for both
        for d in [&sha, &b3] {
            let mut h = PayloadHasher::for_digest(d);
            for c in data.chunks(1 << 20) {
                h.update(c);
            }
            assert_eq!(h.finish().as_deref(), Some(d.as_str()));
        }
        assert!(PayloadHasher::for_digest("md5:00").finish().is_none());
        // the parallel path (>= 1 MiB) equals the sequential hash
        assert_eq!(b3, format!("blake3:{}", blake3::hash(&data).to_hex()));
    }

    #[test]
    fn client_bundle_signing_and_tamper_rejection() {
        use crate::manifest::*;
        let sk = ed25519_dalek::SigningKey::from_bytes(&[7u8; 32]);
        let pk = sk.verifying_key();
        let other_pk = ed25519_dalek::SigningKey::from_bytes(&[9u8; 32]).verifying_key();
        let md = digest_str(b"manifest-body");
        let body = ClientBundleBody {
            schema: CLIENT_BUNDLE_SCHEMA.into(),
            model_digest: md.clone(),
            model_id: "org/test-model".into(),
            signing: SigningInfo {
                algorithm: "ed25519".into(),
                key_id: key_id(&pk),
            },
            files: vec![
                ClientBundleFile { name: "config.json".into(), bytes: 42, sha256: digest_str(b"cfg") },
                ClientBundleFile { name: "tokenizer.json".into(), bytes: 100, sha256: digest_str(b"tok") },
                ClientBundleFile { name: "model.safetensors".into(), bytes: 1024, sha256: digest_str(b"wt") },
            ],
            embed_table: None,
        };
        let signed = sign_client_bundle(body, &sk).unwrap();
        verify_client_bundle(&signed, &md, &pk).unwrap();
        // wrong model digest fails
        assert!(verify_client_bundle(&signed, &digest_str(b"other"), &pk).is_err());
        // wrong verifying key fails
        assert!(verify_client_bundle(&signed, &md, &other_pk).is_err());
        // tampered file sha256 fails
        let mut tampered = signed.clone();
        tampered.body.files[2].sha256 = digest_str(b"evil-weights");
        assert!(verify_client_bundle(&tampered, &md, &pk).is_err());

        // signed public verifier-meta envelope round-trip & tamper rejection
        let plan_d = digest_str(b"plan-body");
        let vm_body = VerifierMetaBody {
            schema: VERIFIER_META_SCHEMA.into(),
            model_digest: md.clone(),
            execution_plan_digest: plan_d.clone(),
            signing: SigningInfo {
                algorithm: "ed25519".into(),
                key_id: key_id(&pk),
            },
            bytes: 4096,
            sha256: digest_str(b"meta-json"),
        };
        let signed_vm = sign_verifier_meta(vm_body, &sk).unwrap();
        verify_verifier_meta(&signed_vm, &md, &plan_d, &pk).unwrap();
        assert!(verify_verifier_meta(&signed_vm, &md, &digest_str(b"other-plan"), &pk).is_err());
        assert!(verify_verifier_meta(&signed_vm, &md, &plan_d, &other_pk).is_err());
        let mut bad_vm = signed_vm.clone();
        bad_vm.body.sha256 = digest_str(b"tampered-meta");
        assert!(verify_verifier_meta(&bad_vm, &md, &plan_d, &pk).is_err());
    }
}

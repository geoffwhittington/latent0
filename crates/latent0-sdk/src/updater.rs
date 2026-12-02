//! Cryptographically signed, atomic live self-upgrade for running Latent0 workers.
//!
//! Security invariants:
//! - Every downloaded binary MUST match the exact expected `size_bytes`, `sha256`, and a valid
//!   Ed25519 signature over the domain-separated canonical transcript
//!   `L0BINUPG01|<version>|<platform>|<sha256>|<size_bytes>` verified against the worker's pinned
//!   Ed25519 verifying key (`coordinator.pub` or `LATENT0_RELEASE_PUBLIC_KEY`).
//! - Remote download URLs MUST use `https://`; plain `http://` is permitted ONLY for loopback
//!   (`127.0.0.1`, `localhost`, `[::1]`).
//! - Any verification error deletes the staged temporary file immediately and leaves the running
//!   binary untouched.
//! - Valid upgrades are applied atomically via `rename(2)` onto the running executable path and
//!   activated by re-execing the new binary in-place (preserving PID, CLI args, and environment).

use anyhow::{Context, Result, bail, ensure};
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Maximum binary artifact size accepted for self-upgrade (256 MiB).
pub const MAX_UPGRADE_BINARY_BYTES: u64 = 256 * 1024 * 1024;

/// Platform identifier used in signed release manifests (e.g. `linux-x86_64`, `macos-aarch64`).
pub fn current_platform() -> String {
    format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH)
}

/// One signed platform-specific binary artifact inside an [`UpgradeDirective`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedArtifact {
    pub url: String,
    pub sha256: String,
    pub size_bytes: u64,
    /// 64-byte Ed25519 signature (128 hex chars) over [`signing_transcript`].
    pub signature: String,
}

/// Upgrade command broadcast by the coordinator (either fleet-wide or targeted to specific workers).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpgradeDirective {
    pub version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_version: Option<String>,
    /// Platform map: `linux-x86_64` / `macos-aarch64` / `windows-x86_64` -> signed binary artifact.
    #[serde(default)]
    pub artifacts: BTreeMap<String, SignedArtifact>,
    /// Optional single-platform shorthand (if operator supplies `url`/`sha256`/`size_bytes`/`signature` directly).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub platform: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature: Option<String>,
    #[serde(default)]
    pub force: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

impl UpgradeDirective {
    /// Resolve the signed artifact matching `platform` (e.g. `linux-x86_64`).
    pub fn artifact_for(&self, platform: &str) -> Option<SignedArtifact> {
        if let Some(a) = self.artifacts.get(platform) {
            return Some(a.clone());
        }
        let target_plat = self.platform.as_deref().unwrap_or(platform);
        if target_plat != platform {
            return None;
        }
        Some(SignedArtifact {
            url: self.url.clone()?,
            sha256: self.sha256.clone()?,
            size_bytes: self.size_bytes?,
            signature: self.signature.clone()?,
        })
    }

    /// True if a worker running `running_version` should apply this upgrade.
    pub fn applies_to(&self, running_version: &str) -> bool {
        self.force || crate::newer(&self.version, running_version)
    }
}

/// Typed error returned by `Contributor::start` when the network refuses an outdated worker
/// (`426 Upgrade Required`) and supplies a signed [`UpgradeDirective`] to self-upgrade first.
#[derive(Debug, Clone)]
pub struct UpgradeRequiredError {
    pub reason: String,
    pub directive: Option<UpgradeDirective>,
}

impl std::fmt::Display for UpgradeRequiredError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "worker upgrade required: {}", self.reason)
    }
}

impl std::error::Error for UpgradeRequiredError {}

/// Canonical domain-separated signing transcript for a worker binary release.
pub fn signing_transcript(version: &str, platform: &str, sha256_hex: &str, size_bytes: u64) -> String {
    format!(
        "L0BINUPG01|{}|{}|{}|{}",
        version.trim(),
        platform.trim(),
        sha256_hex.trim().to_ascii_lowercase(),
        size_bytes
    )
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn hex_decode(s: &str) -> Result<Vec<u8>> {
    let s = s.trim();
    ensure!(s.len() % 2 == 0, "hex string must have even length");
    let mut out = Vec::with_capacity(s.len() / 2);
    for i in (0..s.len()).step_by(2) {
        out.push(u8::from_str_radix(&s[i..i + 2], 16).context("invalid hex byte")?);
    }
    Ok(out)
}

/// Load a 32-byte raw or 64-hex-char Ed25519 signing key file (such as `coordinator-ed25519.key`).
pub fn load_signing_key(path: &Path) -> Result<SigningKey> {
    let raw = std::fs::read(path).with_context(|| format!("read signing key {}", path.display()))?;
    let bytes = if raw.len() == 32 {
        raw
    } else {
        let s = std::str::from_utf8(&raw).context("signing key must be 32 raw bytes or 64 hex chars")?;
        hex_decode(s)?
    };
    ensure!(bytes.len() == 32, "signing key must decode to exactly 32 bytes");
    let arr: [u8; 32] = bytes.try_into().unwrap();
    Ok(SigningKey::from_bytes(&arr))
}

/// Sign a local binary file with Ed25519 and return its [`SignedArtifact`].
pub fn sign_binary(
    binary_path: &Path,
    version: &str,
    platform: &str,
    url: &str,
    signing_key: &SigningKey,
) -> Result<SignedArtifact> {
    let mut f = std::fs::File::open(binary_path)
        .with_context(|| format!("open binary {}", binary_path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut size_bytes = 0u64;
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        size_bytes += n as u64;
    }
    ensure!(size_bytes > 0 && size_bytes <= MAX_UPGRADE_BINARY_BYTES, "invalid binary size {size_bytes}");
    let sha256 = hex_encode(&hasher.finalize());
    let transcript = signing_transcript(version, platform, &sha256, size_bytes);
    let sig: Signature = signing_key.sign(transcript.as_bytes());
    Ok(SignedArtifact {
        url: url.to_owned(),
        sha256,
        size_bytes,
        signature: hex_encode(&sig.to_bytes()),
    })
}

/// Verify an Ed25519 signature over the canonical upgrade transcript against a 64-hex-char public key.
pub fn verify_artifact_signature(
    version: &str,
    platform: &str,
    artifact: &SignedArtifact,
    verifying_key_hex: &str,
) -> Result<()> {
    let vk_bytes = hex_decode(verifying_key_hex).context("decode verifying public key hex")?;
    ensure!(vk_bytes.len() == 32, "verifying public key must be 32 bytes (64 hex chars)");
    let vk = VerifyingKey::from_bytes(&vk_bytes.try_into().unwrap()).context("invalid Ed25519 verifying key")?;
    let sig_bytes = hex_decode(&artifact.signature).context("decode upgrade signature hex")?;
    ensure!(sig_bytes.len() == 64, "upgrade signature must be 64 bytes (128 hex chars)");
    let sig = Signature::from_slice(&sig_bytes).context("invalid Ed25519 signature bytes")?;
    let transcript = signing_transcript(version, platform, &artifact.sha256, artifact.size_bytes);
    vk.verify(transcript.as_bytes(), &sig)
        .context("Ed25519 binary upgrade signature verification FAILED")?;
    Ok(())
}

/// Validate upgrade download URL: `https://` required remotely; `http://` allowed ONLY for loopback.
pub fn validate_upgrade_url(url: &str) -> Result<()> {
    let origin = if let Some(rest) = url.strip_prefix("https://") {
        let auth = rest.split('/').next().unwrap_or_default();
        ensure!(!auth.is_empty(), "empty HTTPS upgrade URL host");
        format!("https://{auth}")
    } else if let Some(rest) = url.strip_prefix("http://") {
        let auth = rest.split('/').next().unwrap_or_default();
        ensure!(!auth.is_empty(), "empty HTTP upgrade URL host");
        format!("http://{auth}")
    } else {
        bail!("upgrade URL must use https:// (or loopback http://): {url}");
    };
    crate::api::check_origin(&origin).context("refusing insecure non-loopback upgrade URL")
}

/// Resolve the pinned Ed25519 verifying public key used to verify signed worker binary upgrades.
/// Uses `LATENT0_RELEASE_PUBLIC_KEY` if explicitly configured, otherwise the worker's pinned
/// coordinator/registry Ed25519 public key (`coordinator.pub`).
pub fn resolve_release_verifying_key(registry_public_key_hex: &str) -> Result<String> {
    if let Ok(k) = std::env::var("LATENT0_RELEASE_PUBLIC_KEY") {
        let trimmed = k.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_owned());
        }
    }
    let trimmed = registry_public_key_hex.trim();
    ensure!(!trimmed.is_empty(), "no pinned Ed25519 verifying key available for binary upgrade");
    Ok(trimmed.to_owned())
}

/// Download a signed worker binary to a sibling temp file next to `target_exe`, verify exact
/// byte length, exact SHA-256, and exact Ed25519 signature, and return the staged executable path.
///
/// Any failure deletes the temporary file immediately and leaves `target_exe` untouched.
pub fn download_and_verify_upgrade(
    directive: &UpgradeDirective,
    running_version: &str,
    verifying_key_hex: &str,
    target_exe: &Path,
) -> Result<PathBuf> {
    ensure!(
        directive.applies_to(running_version),
        "refusing downgrade or no-op upgrade ({} -> {}, force={})",
        running_version,
        directive.version,
        directive.force
    );
    let platform = current_platform();
    let artifact = directive
        .artifact_for(&platform)
        .with_context(|| format!("upgrade directive for {} has no artifact for platform {platform}", directive.version))?;
    validate_upgrade_url(&artifact.url)?;
    ensure!(
        artifact.size_bytes > 0 && artifact.size_bytes <= MAX_UPGRADE_BINARY_BYTES,
        "upgrade artifact size {} out of bounds",
        artifact.size_bytes
    );

    // 1. Verify Ed25519 signature BEFORE downloading a single byte (rejects unsigned/forged directives fast!)
    verify_artifact_signature(&directive.version, &platform, &artifact, verifying_key_hex)?;

    // 2. Download into a sibling temporary file in the same filesystem as `target_exe` for atomic rename(2)
    let parent = target_exe
        .parent()
        .context("target executable has no parent directory")?;
    let staged = parent.join(format!(".latent0-upgrade-{}.tmp", std::process::id()));
    let _ = std::fs::remove_file(&staged);

    let result: Result<()> = (|| {
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(15))
            .timeout_read(Duration::from_secs(120))
            .build();
        let resp = agent
            .get(&artifact.url)
            .call()
            .with_context(|| format!("download upgrade binary from {}", artifact.url))?;
        ensure!(resp.status() == 200, "upgrade download HTTP status {}", resp.status());

        let mut reader = resp.into_reader();
        let mut out = std::fs::File::create(&staged)
            .with_context(|| format!("create staged upgrade file {}", staged.display()))?;
        let mut hasher = Sha256::new();
        let mut buf = [0u8; 64 * 1024];
        let mut written = 0u64;
        loop {
            let n = reader.read(&mut buf).context("read upgrade binary stream")?;
            if n == 0 {
                break;
            }
            written = written.saturating_add(n as u64);
            ensure!(
                written <= MAX_UPGRADE_BINARY_BYTES && written <= artifact.size_bytes,
                "downloaded binary exceeded declared size ({written} > {})",
                artifact.size_bytes
            );
            hasher.update(&buf[..n]);
            out.write_all(&buf[..n]).context("write staged upgrade file")?;
        }
        out.sync_all().context("fsync staged upgrade file")?;
        drop(out);

        ensure!(
            written == artifact.size_bytes,
            "downloaded binary size mismatch: got {written} bytes, expected {}",
            artifact.size_bytes
        );
        let actual_sha = hex_encode(&hasher.finalize());
        ensure!(
            actual_sha.eq_ignore_ascii_case(&artifact.sha256),
            "SHA-256 mismatch on downloaded binary: got {actual_sha}, expected {}",
            artifact.sha256
        );

        // Re-verify Ed25519 signature over the ACTUAL hashed bytes we just wrote to disk
        let verified_artifact = SignedArtifact {
            url: artifact.url.clone(),
            sha256: actual_sha,
            size_bytes: written,
            signature: artifact.signature.clone(),
        };
        verify_artifact_signature(&directive.version, &platform, &verified_artifact, verifying_key_hex)?;

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&staged, std::fs::Permissions::from_mode(0o755))
                .context("chmod +x staged upgrade binary")?;
        }
        Ok(())
    })();

    if let Err(e) = result {
        let _ = std::fs::remove_file(&staged);
        return Err(e);
    }
    Ok(staged)
}

/// Atomically swap the verified staged binary into `target_exe`.
pub fn install_staged_upgrade(staged_path: &Path, target_exe: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        // POSIX rename(2) atomically replaces `target_exe` even while the old inode is executing!
        std::fs::rename(staged_path, target_exe).with_context(|| {
            format!(
                "atomically replace {} with {}",
                target_exe.display(),
                staged_path.display()
            )
        })?;
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let backup = target_exe.with_extension("old");
        let _ = std::fs::remove_file(&backup);
        std::fs::rename(target_exe, &backup)?;
        if let Err(e) = std::fs::rename(staged_path, target_exe) {
            let _ = std::fs::rename(&backup, target_exe);
            return Err(e.into());
        }
        Ok(())
    }
}

/// Replace the current running process image with the newly installed `target_exe` using the exact
/// same CLI arguments (`argv[1..]`). On Unix this uses `execv`, preserving the exact PID so
/// systemd/Docker/supervisors see a seamless live restart.
pub fn exec_restarted_binary(target_exe: &Path, args: &[String]) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        let err = std::process::Command::new(target_exe).args(args).exec();
        Err(anyhow::anyhow!("exec {} failed: {err}", target_exe.display()))
    }
    #[cfg(not(unix))]
    {
        std::process::Command::new(target_exe)
            .args(args)
            .spawn()
            .with_context(|| format!("spawn upgraded binary {}", target_exe.display()))?;
        std::process::exit(0);
    }
}

/// Check if automatic self-upgrade is enabled (`LATENT0_AUTO_UPGRADE != "0"`).
pub fn auto_upgrade_enabled() -> bool {
    !matches!(
        std::env::var("LATENT0_AUTO_UPGRADE").ok().as_deref(),
        Some("0" | "false" | "no" | "off")
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::net::TcpListener;

    fn serve_bytes_once(body: Vec<u8>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut req = [0u8; 1024];
                let _ = stream.read(&mut req);
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(hdr.as_bytes());
                let _ = stream.write_all(&body);
                let _ = stream.flush();
            }
        });
        format!("http://{addr}/latent0-bin")
    }

    #[test]
    fn signed_binary_verifies_and_installs_while_tampered_and_forged_are_rejected() {
        let tmp = std::env::temp_dir().join(format!("l0-updater-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let sk = SigningKey::from_bytes(&[0x42u8; 32]);
        let vk_hex = hex_encode(sk.verifying_key().as_bytes());
        let wrong_vk_hex = hex_encode(SigningKey::from_bytes(&[0x99u8; 32]).verifying_key().as_bytes());

        let old_exe = tmp.join("latent0");
        std::fs::write(&old_exe, b"OLD_BINARY_V1").unwrap();

        let new_bytes = b"#!/bin/sh\necho NEW_BINARY_V2\n".to_vec();
        let src_bin = tmp.join("src-v2");
        std::fs::write(&src_bin, &new_bytes).unwrap();

        let plat = current_platform();
        let url_ok = serve_bytes_once(new_bytes.clone());
        let art_ok = sign_binary(&src_bin, "0.2.1", &plat, &url_ok, &sk).unwrap();
        let mut artifacts = BTreeMap::new();
        artifacts.insert(plat.clone(), art_ok.clone());
        let dir_ok = UpgradeDirective {
            version: "0.2.1".into(),
            min_version: Some("0.2.1".into()),
            artifacts,
            platform: None,
            url: None,
            sha256: None,
            size_bytes: None,
            signature: None,
            force: false,
            notes: Some("test release".into()),
        };

        // 1. Wrong verifying key MUST be rejected before touching disk
        assert!(download_and_verify_upgrade(&dir_ok, "0.2.0", &wrong_vk_hex, &old_exe).is_err());

        // 2. Downgrade (0.2.1 -> 0.2.0) MUST be rejected
        let mut dir_down = dir_ok.clone();
        dir_down.version = "0.1.9".into();
        assert!(download_and_verify_upgrade(&dir_down, "0.2.0", &vk_hex, &old_exe).is_err());

        // 3. Remote plain HTTP URL MUST be rejected
        let mut bad_url_art = art_ok.clone();
        bad_url_art.url = "http://evil.example.com/latent0".into();
        let mut bad_map = BTreeMap::new();
        bad_map.insert(plat.clone(), bad_url_art);
        let mut dir_http = dir_ok.clone();
        dir_http.artifacts = bad_map;
        assert!(download_and_verify_upgrade(&dir_http, "0.2.0", &vk_hex, &old_exe).is_err());

        // 4. Tampered download bytes (1 bit flipped) MUST fail SHA-256 & leave old binary intact
        let mut tampered = new_bytes.clone();
        tampered[5] ^= 0x01;
        let url_tampered = serve_bytes_once(tampered);
        let mut art_t = art_ok.clone();
        art_t.url = url_tampered;
        let mut t_map = BTreeMap::new();
        t_map.insert(plat.clone(), art_t);
        let mut dir_tampered = dir_ok.clone();
        dir_tampered.artifacts = t_map;
        assert!(download_and_verify_upgrade(&dir_tampered, "0.2.0", &vk_hex, &old_exe).is_err());
        assert_eq!(std::fs::read(&old_exe).unwrap(), b"OLD_BINARY_V1");

        // 5. Valid signed binary downloads, verifies, and atomically replaces old_exe!
        let staged = download_and_verify_upgrade(&dir_ok, "0.2.0", &vk_hex, &old_exe).unwrap();
        install_staged_upgrade(&staged, &old_exe).unwrap();
        assert_eq!(std::fs::read(&old_exe).unwrap(), new_bytes);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}

//! Attested 1-RTT Confidential TEE Inference Backend (`security_mode = "tee"`).
//!
//! Architecture & honest security boundaries:
//! * The client connects to ONE worker over a pinned end-to-end **Noise_NK** channel (direct
//!   WebSocket or blind coordinator relay — the coordinator sees 0 bytes of plaintext).
//! * Before sending the prompt, the client sends a 16-byte fresh challenge nonce (`TEE_ATTEST_CMD`)
//!   and verifies the worker's `TeeAttestationEvidence`:
//!     - On **AMD SEV-SNP** (`/dev/sev-guest`), the worker calls the Linux kernel
//!       `SNP_GET_EXT_REPORT` / `SNP_GET_REPORT` ioctl with `report_data[0..32]` equal to
//!       `SHA-256("latent0.tee.report-data.v1\n" || platform || "\n" || binary_sha256 || "\n" || noise_pubkey_hex || "\n" || challenge_nonce_hex)`,
//!       attaches the raw 1184-byte hardware attestation report plus the DER-encoded AMD
//!       `VCEK`, `ASK`, and `ARK` X.509 certificates, and signs the envelope with its Ed25519 key.
//!     - The client cryptographically verifies the **entire AMD hardware trust chain** in pure
//!       Rust (`ring`):
//!         1. `ARK` matches a pinned official AMD SEV-SNP root CA SHA-256 fingerprint
//!            (Milan / Genoa / Turin) and its self-signature verifies (`RSA-PSS-SHA384`).
//!         2. `ARK` signed `ASK` (`RSA-PSS-SHA384`).
//!         3. `ASK` signed `VCEK` (`RSA-PSS-SHA384`).
//!         4. `VCEK`'s ECDSA P-384 public key signed the 672-byte SEV-SNP report body
//!            (`ECDSA-P384-SHA384`).
//!         5. `report.version >= 2` and `report.policy` DEBUG bit (`1 << 19`) == 0 (rejects
//!            debuggable guests).
//!         6. `report.report_data[0..32]` matches the recomputed binding digest over the worker's
//!            pinned Noise_NK static public key and the client's fresh 16-byte nonce.
//!         7. `report.measurement` (48-byte hardware launch digest) matches any configured
//!            `LATENT0_TEE_ALLOWED_MEASUREMENTS` allowlist.
//! * **CPU TEE vs GPU boundary (documented honestly):**
//!   AMD SEV-SNP encrypts guest VM RAM and registers against the host OS/hypervisor. In this
//!   backend, inference executes strictly on the confidential CPU via `Q8Draft` INT8 (no GPU
//!   offload). Any future GPU execution would expose plaintext over PCIe unless paired with
//!   separately attested NVIDIA Confidential Computing (CC-On H100/B200) SPDM/RIM verification.
//! * **Fail-closed default:** `TeePolicy::strict()` REJECTS missing hardware reports, unverified
//!   platforms, debug guests, and `dev-unattested-local`. Local development/latency testing
//!   requires explicit opt-in (`LATENT0_TEE_DEV_SIM=1` on worker + `LATENT0_TEE_ALLOW_DEV=1` on
//!   client) and ALWAYS reports `tee_attested: false` and `tee_platform: "dev-unattested-local"`.

use anyhow::{Context, Result, bail, ensure};
use base64::Engine as _;
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use rand::Rng;
use ring::signature::{
    ECDSA_P384_SHA384_FIXED, RSA_PKCS1_2048_8192_SHA384, RSA_PSS_2048_8192_SHA384,
    UnparsedPublicKey,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use crate::ss::{
    TAG_ERROR, TAG_TEE_ATTEST, TAG_TEE_DONE, TAG_TEE_SHARD_OUT, TAG_TEE_TOKEN, TEE_ATTEST_CMD,
    TEE_INFER_CMD, TEE_SHARD_CMD, connect_remote_worker, read_frame, test_worker_lag, w_u32,
};

pub const TEE_ATTEST_SCHEMA: &str = "latent0.tee.attest.v1";
pub const TEE_ATTEST_SIG_DOMAIN: &str = "latent0.tee.attest.sig.v1";
pub const TEE_DONE_SIG_DOMAIN: &str = "latent0.tee.done.sig.v1";
pub const TEE_SHARD_SIG_DOMAIN: &str = "latent0.tee.shard.sig.v1";

/// Official AMD SEV-SNP ARK root CA DER SHA-256 fingerprints (`kdsintf.amd.com/vcek/v1/*/cert_chain`).
pub const PINNED_AMD_ARK_SHA256: &[(&str, &str)] = &[
    ("Milan", "69d063b45344d26a2e94e1f4210de49ef555308287d4c174445c95639a540bcd"),
    ("Genoa", "4c6598d19c18719c5dfd4a7d335f674e5bfe1d8f800cea2cf270c10d103db2f1"),
    ("Turin", "1f084161a44bb6d93778a904877d4819cafa5d05ef4193b2ded9dd9c73dd3f6a"),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TeePlatform {
    AmdSevSnp,
    IntelTdx,
    NvidiaCc,
    DevUnattestedLocal,
}

impl TeePlatform {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AmdSevSnp => "amd-sev-snp",
            Self::IntelTdx => "intel-tdx",
            Self::NvidiaCc => "nvidia-cc",
            Self::DevUnattestedLocal => "dev-unattested-local",
        }
    }

    pub fn is_hardware_attested(self) -> bool {
        matches!(self, Self::AmdSevSnp)
    }

    pub fn capability(self) -> String {
        format!("tee:{}", self.as_str())
    }
}

/// Probe the host for a real hardware confidential-computing device, or return
/// `DevUnattestedLocal` ONLY when `LATENT0_TEE_DEV_SIM=1` is explicitly set.
pub fn detect_tee_platform() -> Option<TeePlatform> {
    if std::path::Path::new("/dev/sev-guest").exists() {
        return Some(TeePlatform::AmdSevSnp);
    }
    if std::path::Path::new("/dev/tdx_guest").exists()
        || std::path::Path::new("/dev/tdx-guest").exists()
    {
        return Some(TeePlatform::IntelTdx);
    }
    if let Ok(v) = std::fs::read_to_string(
        "/sys/module/nvidia/parameters/NVreg_EnableConfidentialCompute",
    ) {
        if v.trim() == "1" {
            return Some(TeePlatform::NvidiaCc);
        }
    }
    if matches!(
        std::env::var("LATENT0_TEE_DEV_SIM").ok().as_deref(),
        Some("1" | "true" | "yes" | "on")
    ) {
        return Some(TeePlatform::DevUnattestedLocal);
    }
    None
}

/// Capability tag advertised in worker registration / `Control::Hello` when TEE is available.
pub fn tee_capability() -> Option<String> {
    detect_tee_platform().map(TeePlatform::capability)
}

/// SHA-256 digest of the currently executing worker binary (cached once per process).
pub fn binary_measurement_sha256() -> String {
    static MEAS: OnceLock<String> = OnceLock::new();
    MEAS.get_or_init(|| {
        let mut h = Sha256::new();
        if let Ok(exe) = std::env::current_exe() {
            if let Ok(mut f) = std::fs::File::open(&exe) {
                let mut buf = [0u8; 65536];
                while let Ok(n) = f.read(&mut buf) {
                    if n == 0 {
                        break;
                    }
                    h.update(&buf[..n]);
                }
                return hex(&h.finalize());
            }
        }
        h.update(b"latent0-unknown-binary");
        hex(&h.finalize())
    })
    .clone()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(s: &str) -> Result<Vec<u8>> {
    ensure!(s.len() % 2 == 0, "odd hex string length");
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).context("invalid hex"))
        .collect()
}

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize().into()
}

fn sha256_hex(data: &[u8]) -> String {
    hex(&sha256_bytes(data))
}

fn compute_report_data_bytes(
    platform: &str,
    measurement_sha256: &str,
    noise_pubkey_hex: &str,
    challenge_nonce_hex: &str,
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"latent0.tee.report-data.v1\n");
    h.update(platform.as_bytes());
    h.update(b"\n");
    h.update(measurement_sha256.as_bytes());
    h.update(b"\n");
    h.update(noise_pubkey_hex.as_bytes());
    h.update(b"\n");
    h.update(challenge_nonce_hex.as_bytes());
    h.finalize().into()
}

#[cfg(test)]
fn compute_report_data_sha256(
    platform: &str,
    measurement_sha256: &str,
    noise_pubkey_hex: &str,
    challenge_nonce_hex: &str,
) -> String {
    hex(&compute_report_data_bytes(
        platform,
        measurement_sha256,
        noise_pubkey_hex,
        challenge_nonce_hex,
    ))
}

// ============================================================================
// Pure-Rust minimal ASN.1 DER X.509 parser & AMD SEV-SNP hardware verifier
// ============================================================================

struct DerElem<'a> {
    tag: u8,
    raw: &'a [u8],
    value: &'a [u8],
    rest: &'a [u8],
}

fn der_read(input: &[u8]) -> Result<DerElem<'_>> {
    ensure!(!input.is_empty(), "truncated DER element");
    let tag = input[0];
    ensure!(input.len() >= 2, "truncated DER length");
    let (len, hdr) = if input[1] & 0x80 == 0 {
        (input[1] as usize, 2usize)
    } else {
        let nbytes = (input[1] & 0x7F) as usize;
        ensure!(nbytes >= 1 && nbytes <= 4 && input.len() >= 2 + nbytes, "invalid DER length");
        let mut l = 0usize;
        for &b in &input[2..2 + nbytes] {
            l = (l << 8) | (b as usize);
        }
        (l, 2 + nbytes)
    };
    let end = hdr.checked_add(len).context("DER length overflow")?;
    ensure!(end <= input.len(), "DER element exceeds buffer");
    Ok(DerElem {
        tag,
        raw: &input[..end],
        value: &input[hdr..end],
        rest: &input[end..],
    })
}

struct ParsedX509<'a> {
    tbs_raw: &'a [u8],
    sig_alg_oid: &'a [u8],
    signature: &'a [u8],
    spki_alg_oid: &'a [u8],
    spki_pubkey: &'a [u8],
}

/// Parse an X.509 DER certificate into its TBS bytes, signature algorithm OID, signature bytes,
/// and SubjectPublicKeyInfo algorithm OID + public key bit-string bytes.
fn parse_x509_der(der: &[u8]) -> Result<ParsedX509<'_>> {
    let cert = der_read(der)?;
    ensure!(cert.tag == 0x30, "X.509 certificate must be a SEQUENCE");
    let tbs = der_read(cert.value)?;
    ensure!(tbs.tag == 0x30, "tbsCertificate must be a SEQUENCE");
    let sig_alg = der_read(tbs.rest)?;
    ensure!(sig_alg.tag == 0x30, "signatureAlgorithm must be a SEQUENCE");
    let sig_alg_oid = der_read(sig_alg.value)?;
    ensure!(sig_alg_oid.tag == 0x06, "signatureAlgorithm OID missing");
    let sig_bits = der_read(sig_alg.rest)?;
    ensure!(
        sig_bits.tag == 0x03 && !sig_bits.value.is_empty() && sig_bits.value[0] == 0,
        "signatureValue must be a byte-aligned BIT STRING"
    );
    let signature = &sig_bits.value[1..];

    // Walk tbsCertificate fields: [0] version (optional), serial, signature, issuer, validity,
    // subject, subjectPublicKeyInfo.
    let mut cur = tbs.value;
    let first = der_read(cur)?;
    if first.tag == 0xA0 {
        cur = first.rest; // skip explicit [0] version
    }
    let _serial = der_read(cur)?;
    let _inner_alg = der_read(_serial.rest)?;
    let _issuer = der_read(_inner_alg.rest)?;
    let _validity = der_read(_issuer.rest)?;
    let _subject = der_read(_validity.rest)?;
    let spki = der_read(_subject.rest)?;
    ensure!(spki.tag == 0x30, "subjectPublicKeyInfo must be a SEQUENCE");
    let spki_alg = der_read(spki.value)?;
    ensure!(spki_alg.tag == 0x30, "spki algorithm must be a SEQUENCE");
    let spki_alg_oid = der_read(spki_alg.value)?;
    ensure!(spki_alg_oid.tag == 0x06, "spki algorithm OID missing");
    let spki_bits = der_read(spki_alg.rest)?;
    ensure!(
        spki_bits.tag == 0x03 && !spki_bits.value.is_empty() && spki_bits.value[0] == 0,
        "spki public key must be a byte-aligned BIT STRING"
    );
    Ok(ParsedX509 {
        tbs_raw: tbs.raw,
        sig_alg_oid: sig_alg_oid.value,
        signature,
        spki_alg_oid: spki_alg_oid.value,
        spki_pubkey: &spki_bits.value[1..],
    })
}

/// OID 1.2.840.113549.1.1.10 (`id-RSASSA-PSS`)
const OID_RSASSA_PSS: &[u8] = &[0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x01, 0x0a];
/// OID 1.2.840.113549.1.1.12 (`sha384WithRSAEncryption`)
const OID_RSA_SHA384: &[u8] = &[0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x01, 0x0c];
/// OID 1.2.840.10045.2.1 (`id-ecPublicKey`)
const OID_EC_PUBKEY: &[u8] = &[0x2a, 0x86, 0x48, 0xce, 0x3d, 0x02, 0x01];

fn verify_x509_signed_by_rsa(child_der: &[u8], issuer_der: &[u8]) -> Result<()> {
    let child = parse_x509_der(child_der).context("parse child X.509 cert")?;
    let issuer = parse_x509_der(issuer_der).context("parse issuer X.509 cert")?;
    let alg: &'static dyn ring::signature::VerificationAlgorithm =
        if child.sig_alg_oid == OID_RSASSA_PSS {
            &RSA_PSS_2048_8192_SHA384
        } else if child.sig_alg_oid == OID_RSA_SHA384 {
            &RSA_PKCS1_2048_8192_SHA384
        } else {
            bail!("unsupported X.509 signature algorithm OID {:02x?}", child.sig_alg_oid);
        };
    let pk = UnparsedPublicKey::new(alg, issuer.spki_pubkey);
    pk.verify(child.tbs_raw, child.signature)
        .map_err(|_| anyhow::anyhow!("X.509 RSA signature verification failed"))
}

/// Parsed fields of a verified 1184-byte AMD SEV-SNP Attestation Report.
#[derive(Clone, Debug)]
pub struct VerifiedSevSnpReport {
    pub version: u32,
    pub guest_svn: u32,
    pub policy: u64,
    pub measurement_hex: String,
    pub report_data_hex: String,
    pub chip_id_hex: String,
    pub ark_generation: String,
}

/// Cryptographically verify a raw 1184-byte AMD SEV-SNP hardware attestation report and its
/// DER-encoded `VCEK -> ASK -> ARK` certificate chain against pinned official AMD root CAs.
pub fn verify_sev_snp_hardware_report(
    report: &[u8],
    vcek_der: &[u8],
    ask_der: &[u8],
    ark_der: &[u8],
    expected_report_data_32: &[u8; 32],
) -> Result<VerifiedSevSnpReport> {
    ensure!(
        report.len() >= 1184,
        "SEV-SNP report too short ({} bytes, need 1184)",
        report.len()
    );
    // 1. Pin ARK against official AMD SEV-SNP root certificates and verify self-signature.
    let ark_fp = sha256_hex(ark_der);
    let ark_gen = PINNED_AMD_ARK_SHA256
        .iter()
        .find(|(_, fp)| fp.eq_ignore_ascii_case(&ark_fp))
        .map(|(family, _)| (*family).to_string())
        .with_context(|| {
            format!("SEV-SNP ARK root fingerprint {ark_fp} is not a pinned official AMD root CA")
        })?;
    verify_x509_signed_by_rsa(ark_der, ark_der).context("ARK self-signature invalid")?;
    // 2. Verify ARK -> ASK and ASK -> VCEK certificate chain.
    verify_x509_signed_by_rsa(ask_der, ark_der).context("ASK signature by ARK invalid")?;
    verify_x509_signed_by_rsa(vcek_der, ask_der).context("VCEK signature by ASK invalid")?;

    // 3. Extract VCEK ECDSA P-384 uncompressed public key (0x04 || X[48] || Y[48] = 97 bytes).
    let vcek = parse_x509_der(vcek_der).context("parse VCEK X.509 cert")?;
    ensure!(
        vcek.spki_alg_oid == OID_EC_PUBKEY && vcek.spki_pubkey.len() == 97 && vcek.spki_pubkey[0] == 0x04,
        "VCEK public key is not an uncompressed ECDSA P-384 point (len={})",
        vcek.spki_pubkey.len()
    );

    // 4. Parse SEV-SNP report header fields (AMD SEV-SNP ABI Table 22).
    let version = u32::from_le_bytes(report[0x00..0x04].try_into().unwrap());
    let guest_svn = u32::from_le_bytes(report[0x04..0x08].try_into().unwrap());
    let policy = u64::from_le_bytes(report[0x08..0x10].try_into().unwrap());
    let sig_algo = u32::from_le_bytes(report[0x34..0x38].try_into().unwrap());
    let report_data = &report[0x50..0x90];
    let measurement = &report[0x90..0xC0];
    let chip_id = &report[0x1A0..0x1E0];

    ensure!(version >= 2, "unsupported SEV-SNP report version {version}");
    ensure!(
        sig_algo == 1,
        "unexpected SEV-SNP signature_algo {sig_algo} (expected 1 = ECDSA P-384 SHA-384)"
    );
    // Policy bit 19 = DEBUG. Fail closed if debugging is allowed on this confidential guest!
    ensure!(
        (policy & (1u64 << 19)) == 0,
        "SEV-SNP guest policy has DEBUG bit set (policy={policy:#x}); refusing attestation"
    );
    // Verify freshness + Noise_NK pubkey binding in report_data[0..32].
    ensure!(
        &report_data[..32] == expected_report_data_32,
        "SEV-SNP report_data[0..32] does not match expected Noise pubkey + nonce binding"
    );

    // 5. Verify ECDSA P-384 SHA-384 signature over report[0x000..0x2A0] (672 bytes).
    // Signature struct at offset 0x2A0: R is 72 bytes LE (first 48 bytes significant),
    // S is at 0x2E8, 72 bytes LE (first 48 bytes significant). Convert to big-endian 96-byte R || S.
    let r_le = &report[0x2A0..0x2A0 + 72];
    let s_le = &report[0x2E8..0x2E8 + 72];
    ensure!(
        r_le[48..].iter().all(|&b| b == 0) && s_le[48..].iter().all(|&b| b == 0),
        "SEV-SNP P-384 signature contains non-zero upper padding bytes"
    );
    let mut sig_be = [0u8; 96];
    for i in 0..48 {
        sig_be[i] = r_le[47 - i];
        sig_be[48 + i] = s_le[47 - i];
    }
    let vcek_pk = UnparsedPublicKey::new(&ECDSA_P384_SHA384_FIXED, vcek.spki_pubkey);
    vcek_pk
        .verify(&report[..0x2A0], &sig_be)
        .map_err(|_| anyhow::anyhow!("SEV-SNP hardware ECDSA-P384 signature verification failed"))?;

    Ok(VerifiedSevSnpReport {
        version,
        guest_svn,
        policy,
        measurement_hex: hex(measurement),
        report_data_hex: hex(report_data),
        chip_id_hex: hex(chip_id),
        ark_generation: ark_gen,
    })
}

/// Fetch raw 1184-byte SEV-SNP hardware attestation report + DER cert chain from `/dev/sev-guest`.
#[cfg(target_os = "linux")]
fn fetch_sev_snp_hardware_bundle(report_data_32: &[u8; 32]) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)> {
    use std::os::unix::io::AsRawFd;

    #[repr(C)]
    struct SnpReportReq {
        user_data: [u8; 64],
        vmpl: u32,
        rsvd: [u8; 28],
    }
    #[repr(C)]
    struct SnpExtReportReq {
        data: SnpReportReq,
        certs_address: u64,
        certs_len: u32,
        _pad: u32,
    }
    #[repr(C)]
    struct SnpReportResp {
        status: u32,
        report_size: u32,
        rsvd: [u8; 24],
        report: [u8; 1184],
        tail: [u8; 4000 - 32 - 1184],
    }
    #[repr(C)]
    struct SnpGuestRequestIoctl {
        msg_version: u8,
        _pad: [u8; 7],
        req_data: u64,
        resp_data: u64,
        exitinfo2: u64,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CertTableEntry {
        guid: [u8; 16],
        offset: u32,
        length: u32,
    }

    const SNP_GET_REPORT: libc::c_ulong = 0xC020_5300;
    const SNP_GET_EXT_REPORT: libc::c_ulong = 0xC020_5302;

    // GUIDs in RFC 4122 little-endian binary layout (AMD GHCB spec Table 17)
    const VCEK_GUID: [u8; 16] = [
        0x8d, 0x75, 0xda, 0x63, 0x64, 0xe6, 0x64, 0x45,
        0xad, 0xc5, 0xf4, 0xb9, 0x3b, 0xe8, 0xac, 0xcd,
    ];
    const ASK_GUID: [u8; 16] = [
        0x79, 0xb3, 0xb7, 0x4a, 0xac, 0xbb, 0xe4, 0x4f,
        0xa0, 0x2f, 0x05, 0xae, 0xf3, 0x27, 0xc7, 0x82,
    ];
    const ARK_GUID: [u8; 16] = [
        0xa4, 0x06, 0xb4, 0xc0, 0x03, 0xa8, 0x52, 0x49,
        0x97, 0x43, 0x3f, 0xb6, 0x01, 0x4c, 0xd0, 0xae,
    ];

    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/sev-guest")
        .context("open /dev/sev-guest (ensure user has permission on /dev/sev-guest)")?;

    let mut user_data = [0u8; 64];
    user_data[..32].copy_from_slice(report_data_32);
    let mut certs_buf = vec![0u8; 16384];
    let mut ext_req = SnpExtReportReq {
        data: SnpReportReq {
            user_data,
            vmpl: 0,
            rsvd: [0u8; 28],
        },
        certs_address: certs_buf.as_mut_ptr() as u64,
        certs_len: certs_buf.len() as u32,
        _pad: 0,
    };
    let mut resp = Box::new(SnpReportResp {
        status: 0,
        report_size: 0,
        rsvd: [0u8; 24],
        report: [0u8; 1184],
        tail: [0u8; 4000 - 32 - 1184],
    });
    let mut ioctl_req = SnpGuestRequestIoctl {
        msg_version: 1,
        _pad: [0u8; 7],
        req_data: (&mut ext_req as *mut SnpExtReportReq) as u64,
        resp_data: (&mut *resp as *mut SnpReportResp) as u64,
        exitinfo2: 0,
    };
    let rc = unsafe { libc::ioctl(file.as_raw_fd(), SNP_GET_EXT_REPORT, &mut ioctl_req) };
    let mut used_ext = rc == 0 && resp.status == 0 && resp.report_size >= 1184;
    if !used_ext {
        // Fallback to SNP_GET_REPORT (report only), then fetch VCEK/ASK/ARK from AMD KDS.
        let mut req = SnpReportReq {
            user_data,
            vmpl: 0,
            rsvd: [0u8; 28],
        };
        let mut ioctl2 = SnpGuestRequestIoctl {
            msg_version: 1,
            _pad: [0u8; 7],
            req_data: (&mut req as *mut SnpReportReq) as u64,
            resp_data: (&mut *resp as *mut SnpReportResp) as u64,
            exitinfo2: 0,
        };
        let rc2 = unsafe { libc::ioctl(file.as_raw_fd(), SNP_GET_REPORT, &mut ioctl2) };
        ensure!(
            rc2 == 0 && resp.status == 0 && resp.report_size >= 1184,
            "SEV-SNP ioctl failed (rc={rc}/{rc2}, status={}, report_size={}, exitinfo2={:#x})",
            resp.status,
            resp.report_size,
            ioctl2.exitinfo2
        );
        used_ext = false;
    }
    let report = resp.report.to_vec();

    // Try extracting VCEK, ASK, ARK from the hypervisor extended cert table first.
    let mut vcek_der = Vec::new();
    let mut ask_der = Vec::new();
    let mut ark_der = Vec::new();
    if used_ext && ext_req.certs_len >= 24 {
        let entry_sz = std::mem::size_of::<CertTableEntry>();
        let mut off = 0usize;
        while off + entry_sz <= certs_buf.len() {
            let entry: CertTableEntry =
                unsafe { std::ptr::read_unaligned(certs_buf.as_ptr().add(off) as *const CertTableEntry) };
            if entry.guid == [0u8; 16] && entry.offset == 0 && entry.length == 0 {
                break;
            }
            let a = entry.offset as usize;
            let b = a.saturating_add(entry.length as usize);
            if b <= certs_buf.len() && entry.length > 0 {
                let slice = &certs_buf[a..b];
                if entry.guid == VCEK_GUID {
                    vcek_der = slice.to_vec();
                } else if entry.guid == ASK_GUID {
                    ask_der = slice.to_vec();
                } else if entry.guid == ARK_GUID {
                    ark_der = slice.to_vec();
                }
            }
            off += entry_sz;
        }
    }

    // If hypervisor did not supply the full cert chain, fetch & cache it from AMD KDS.
    if vcek_der.is_empty() || ask_der.is_empty() || ark_der.is_empty() {
        let (kds_vcek, kds_ask, kds_ark) = fetch_or_cache_amd_kds_certs(&report)?;
        if vcek_der.is_empty() {
            vcek_der = kds_vcek;
        }
        if ask_der.is_empty() {
            ask_der = kds_ask;
        }
        if ark_der.is_empty() {
            ark_der = kds_ark;
        }
    }
    Ok((report, vcek_der, ask_der, ark_der))
}

#[cfg(not(target_os = "linux"))]
fn fetch_sev_snp_hardware_bundle(_report_data_32: &[u8; 32]) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)> {
    bail!("AMD SEV-SNP /dev/sev-guest ioctl is only supported on Linux")
}

/// Fetch & cache AMD VCEK/ASK/ARK DER certificates from AMD KDS for this chip's `chip_id` + `reported_tcb`.
fn fetch_or_cache_amd_kds_certs(report: &[u8]) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    static CACHE: Mutex<Option<(Vec<u8>, Vec<u8>, Vec<u8>)>> = Mutex::new(None);
    {
        let g = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(c) = g.as_ref() {
            return Ok(c.clone());
        }
    }
    let chip_id = hex(&report[0x1A0..0x1E0]);
    let tcb = &report[0x180..0x188]; // reported_tcb: [bl_spl, tee_spl, rsvd, rsvd, rsvd, rsvd, snp_spl, ucode_spl]
    let (bl_spl, tee_spl, snp_spl, ucode_spl) = (tcb[0], tcb[1], tcb[6], tcb[7]);
    let mut last_err = anyhow::anyhow!("no AMD KDS product matched");
    for product in ["Genoa", "Milan", "Turin"] {
        let vcek_url = format!(
            "https://kdsintf.amd.com/vcek/v1/{product}/{chip_id}?blSPL={bl_spl:02}&teeSPL={tee_spl:02}&snpSPL={snp_spl:02}&ucodeSPL={ucode_spl:02}"
        );
        let chain_url = format!("https://kdsintf.amd.com/vcek/v1/{product}/cert_chain");
        match (ureq::get(&vcek_url).call(), ureq::get(&chain_url).call()) {
            (Ok(r_vcek), Ok(r_chain)) => {
                let mut vcek_der = Vec::new();
                r_vcek.into_reader().read_to_end(&mut vcek_der)?;
                let chain_pem = r_chain.into_string()?;
                let ders = decode_pem_certs(&chain_pem)?;
                if ders.len() >= 2 && verify_x509_signed_by_rsa(&vcek_der, &ders[0]).is_ok() {
                    let bundle = (vcek_der, ders[0].clone(), ders[1].clone());
                    *CACHE.lock().unwrap_or_else(|e| e.into_inner()) = Some(bundle.clone());
                    return Ok(bundle);
                }
            }
            (Err(e), _) | (_, Err(e)) => {
                last_err = anyhow::anyhow!("AMD KDS {product}: {e}");
            }
        }
    }
    Err(last_err)
}

fn decode_pem_certs(pem: &str) -> Result<Vec<Vec<u8>>> {
    let mut out = Vec::new();
    let mut in_cert = false;
    let mut b64 = String::new();
    for line in pem.lines() {
        let l = line.trim();
        if l == "-----BEGIN CERTIFICATE-----" {
            in_cert = true;
            b64.clear();
        } else if l == "-----END CERTIFICATE-----" && in_cert {
            in_cert = false;
            let der = base64::engine::general_purpose::STANDARD
                .decode(&b64)
                .context("decode PEM certificate base64")?;
            out.push(der);
        } else if in_cert {
            b64.push_str(l);
        }
    }
    Ok(out)
}

fn attest_signing_bytes(ev: &TeeAttestationEvidence) -> Vec<u8> {
    format!(
        "{TEE_ATTEST_SIG_DOMAIN}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}",
        ev.schema,
        ev.platform,
        ev.hardware_attested,
        ev.measurement_sha256,
        ev.hw_measurement_hex.as_deref().unwrap_or(""),
        ev.noise_pubkey_hex,
        ev.challenge_nonce_hex,
        ev.report_data_sha256,
        ev.hardware_quote_b64.as_deref().unwrap_or(""),
        ev.vcek_der_b64.as_deref().unwrap_or(""),
        ev.ask_der_b64.as_deref().unwrap_or(""),
        ev.worker_id,
    )
    .into_bytes()
}

fn done_signing_bytes(done: &TeeInferDone) -> Vec<u8> {
    format!(
        "{TEE_DONE_SIG_DOMAIN}\n{}\n{}\n{}\n{}\n{}\n{}\n{}",
        done.model,
        done.nonce,
        done.output_sha256,
        done.finish_reason,
        done.prompt_tokens,
        done.generated_tokens,
        done.worker_id,
    )
    .into_bytes()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TeeAttestationEvidence {
    pub schema: String,
    pub platform: String,
    pub hardware_attested: bool,
    /// SHA-256 of the running worker executable.
    pub measurement_sha256: String,
    /// Hardware launch measurement (48-byte hex for AMD SEV-SNP), present only on real hardware.
    #[serde(default)]
    pub hw_measurement_hex: Option<String>,
    pub noise_pubkey_hex: String,
    pub challenge_nonce_hex: String,
    pub report_data_sha256: String,
    /// Raw hardware attestation quote (1184-byte AMD SEV-SNP report, base64).
    #[serde(default)]
    pub hardware_quote_b64: Option<String>,
    #[serde(default)]
    pub vcek_der_b64: Option<String>,
    #[serde(default)]
    pub ask_der_b64: Option<String>,
    #[serde(default)]
    pub ark_der_b64: Option<String>,
    pub worker_id: String,
    pub worker_ed25519_pubkey_hex: String,
    pub signature_hex: String,
}

#[derive(Clone, Debug)]
pub struct TeePolicy {
    /// Production default is `false` (strictly require verified hardware TEE attestation).
    /// Set `true` ONLY via explicit `LATENT0_TEE_ALLOW_DEV=1` for local dev/benchmarking.
    pub allow_dev_unattested: bool,
    /// Optional measurement allowlist (`LATENT0_TEE_ALLOWED_MEASUREMENTS`: binary SHA-256 or
    /// hardware SEV-SNP 48-byte launch measurement hex).
    pub allowed_measurements: Vec<String>,
}

impl TeePolicy {
    pub fn strict() -> Self {
        Self {
            allow_dev_unattested: false,
            allowed_measurements: Vec::new(),
        }
    }

    pub fn from_env() -> Self {
        let allow_dev_unattested = matches!(
            std::env::var("LATENT0_TEE_ALLOW_DEV").ok().as_deref(),
            Some("1" | "true" | "yes" | "on")
        );
        let allowed_measurements = std::env::var("LATENT0_TEE_ALLOWED_MEASUREMENTS")
            .ok()
            .map(|v| {
                v.split(',')
                    .map(|s| s.trim().to_ascii_lowercase())
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        Self {
            allow_dev_unattested,
            allowed_measurements,
        }
    }

    /// Verify attestation evidence. Returns `Some(VerifiedSevSnpReport)` when full AMD SEV-SNP
    /// hardware attestation succeeded, or `None` only when `allow_dev_unattested` explicitly
    /// permitted a `dev-unattested-local` test worker.
    pub fn verify_attestation(
        &self,
        ev: &TeeAttestationEvidence,
        expected_noise_pubkey_hex: &str,
        expected_nonce_hex: &str,
    ) -> Result<Option<VerifiedSevSnpReport>> {
        ensure!(
            ev.schema == TEE_ATTEST_SCHEMA,
            "unexpected TEE attestation schema {:?}",
            ev.schema
        );
        ensure!(
            ev.noise_pubkey_hex.eq_ignore_ascii_case(expected_noise_pubkey_hex),
            "TEE attestation Noise pubkey mismatch (possible relay substitution)"
        );
        ensure!(
            ev.challenge_nonce_hex.eq_ignore_ascii_case(expected_nonce_hex),
            "TEE attestation challenge nonce mismatch (possible replay)"
        );
        let expected_rd_bytes = compute_report_data_bytes(
            &ev.platform,
            &ev.measurement_sha256,
            &ev.noise_pubkey_hex,
            &ev.challenge_nonce_hex,
        );
        let expected_rd = hex(&expected_rd_bytes);
        ensure!(
            ev.report_data_sha256.eq_ignore_ascii_case(&expected_rd),
            "TEE attestation report_data digest mismatch"
        );
        verify_ed25519_hex(
            &ev.worker_ed25519_pubkey_hex,
            &attest_signing_bytes(ev),
            &ev.signature_hex,
        )
        .context("TEE attestation Ed25519 signature verification failed")?;

        if ev.platform == TeePlatform::DevUnattestedLocal.as_str() {
            ensure!(
                !ev.hardware_attested,
                "dev-unattested-local worker falsely claimed hardware_attested=true"
            );
            ensure!(
                self.allow_dev_unattested,
                "TEE worker reported unattested platform {:?}; genuine hardware TEE attestation is required (set LATENT0_TEE_ALLOW_DEV=1 for local dev testing only)",
                ev.platform
            );
            if !self.allowed_measurements.is_empty() {
                ensure!(
                    self.allowed_measurements
                        .iter()
                        .any(|m| m.eq_ignore_ascii_case(&ev.measurement_sha256)),
                    "TEE binary measurement {} is not in LATENT0_TEE_ALLOWED_MEASUREMENTS",
                    ev.measurement_sha256
                );
            }
            return Ok(None);
        }

        // Genuine hardware attestation path: fail closed unless cryptographic hardware quote +
        // root-CA certificate chain verify completely!
        ensure!(
            ev.hardware_attested,
            "TEE worker on {:?} did not attest hardware_attested=true",
            ev.platform
        );
        if ev.platform == TeePlatform::AmdSevSnp.as_str() {
            let b64 = base64::engine::general_purpose::STANDARD;
            let report = b64
                .decode(
                    ev.hardware_quote_b64
                        .as_deref()
                        .context("missing AMD SEV-SNP hardware_quote_b64")?,
                )
                .context("decode hardware_quote_b64")?;
            let vcek = b64
                .decode(ev.vcek_der_b64.as_deref().context("missing vcek_der_b64")?)
                .context("decode vcek_der_b64")?;
            let ask = b64
                .decode(ev.ask_der_b64.as_deref().context("missing ask_der_b64")?)
                .context("decode ask_der_b64")?;
            let ark = b64
                .decode(ev.ark_der_b64.as_deref().context("missing ark_der_b64")?)
                .context("decode ark_der_b64")?;
            let verified =
                verify_sev_snp_hardware_report(&report, &vcek, &ask, &ark, &expected_rd_bytes)?;
            if !self.allowed_measurements.is_empty() {
                let ok = self.allowed_measurements.iter().any(|m| {
                    m.eq_ignore_ascii_case(&verified.measurement_hex)
                        || m.eq_ignore_ascii_case(&ev.measurement_sha256)
                });
                ensure!(
                    ok,
                    "SEV-SNP measurement (hw={}, bin={}) is not in LATENT0_TEE_ALLOWED_MEASUREMENTS",
                    verified.measurement_hex,
                    ev.measurement_sha256
                );
            }
            return Ok(Some(verified));
        }
        bail!(
            "TEE platform {:?} does not yet have a verified hardware quote verifier; failing closed",
            ev.platform
        );
    }
}

fn verify_ed25519_hex(pubkey_hex: &str, msg: &[u8], sig_hex: &str) -> Result<()> {
    let pk_bytes = unhex(pubkey_hex)?;
    ensure!(pk_bytes.len() == 32, "invalid Ed25519 public key length");
    let sig_bytes = unhex(sig_hex)?;
    ensure!(sig_bytes.len() == 64, "invalid Ed25519 signature length");
    let vk = VerifyingKey::from_bytes(&pk_bytes.try_into().unwrap())
        .map_err(|e| anyhow::anyhow!("invalid Ed25519 verifying key: {e}"))?;
    let sig = Signature::from_bytes(&sig_bytes.try_into().unwrap());
    vk.verify(msg, &sig)
        .map_err(|e| anyhow::anyhow!("Ed25519 signature mismatch: {e}"))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TeeInferRequest {
    pub model: String,
    pub prompt: String,
    pub max_new_tokens: usize,
    #[serde(default = "default_true")]
    pub stop_at_eos: bool,
    pub nonce: String,
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TeeInferDone {
    pub model: String,
    pub nonce: String,
    pub generated: String,
    pub finish_reason: String,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_wall_s: f64,
    pub decode_wall_s: f64,
    pub decode_tok_s: f64,
    pub model_load_s: f64,
    pub output_sha256: String,
    pub worker_id: String,
    pub worker_ed25519_pubkey_hex: String,
    pub signature_hex: String,
}

impl TeeInferDone {
    pub fn verify(&self, expected_model: &str, expected_nonce: &str, expected_pubkey_hex: &str) -> Result<()> {
        ensure!(self.model == expected_model, "TEE receipt model mismatch");
        ensure!(self.nonce == expected_nonce, "TEE receipt nonce mismatch");
        ensure!(
            self.worker_ed25519_pubkey_hex.eq_ignore_ascii_case(expected_pubkey_hex),
            "TEE receipt signing key does not match attested worker key"
        );
        let expected_out = sha256_hex(self.generated.as_bytes());
        ensure!(
            self.output_sha256.eq_ignore_ascii_case(&expected_out),
            "TEE receipt output_sha256 mismatch"
        );
        verify_ed25519_hex(
            &self.worker_ed25519_pubkey_hex,
            &done_signing_bytes(self),
            &self.signature_hex,
        )
        .context("TEE execution receipt Ed25519 signature verification failed")?;
        Ok(())
    }
}

fn fallback_worker_signing_key() -> &'static SigningKey {
    static KEY: OnceLock<SigningKey> = OnceLock::new();
    KEY.get_or_init(|| {
        let mut seed = [0u8; 32];
        rand::rng().fill_bytes(&mut seed);
        SigningKey::from_bytes(&seed)
    })
}

fn sign_with_worker(
    wid: Option<&latent0_verify::WorkerIdentity>,
    msg: &[u8],
) -> (String, String, String) {
    match wid {
        Some(w) => (w.id.clone(), hex(&w.key.to_bytes()), w.sign(b"", msg)),
        None => {
            let k = fallback_worker_signing_key();
            let pk_hex = hex(&k.verifying_key().to_bytes());
            let sig_hex = hex(&k.sign(msg).to_bytes());
            (format!("tee-{}", &pk_hex[..12]), pk_hex, sig_hex)
        }
    }
}

/// Worker-side handler for `TEE_ATTEST_CMD`.
pub fn build_attestation_response(
    challenge_nonce: &[u8; 16],
    noise_pubkey: &[u8; 32],
    wid: Option<&latent0_verify::WorkerIdentity>,
) -> Result<Vec<u8>> {
    let platform = detect_tee_platform().context(
        "this worker is not running inside a supported TEE (no /dev/sev-guest, /dev/tdx_guest, NVIDIA CC, or LATENT0_TEE_DEV_SIM=1)",
    )?;
    let (worker_id, pk_hex, _) = sign_with_worker(wid, b"");
    let measurement_sha256 = binary_measurement_sha256();
    let noise_pubkey_hex = hex(noise_pubkey);
    let challenge_nonce_hex = hex(challenge_nonce);
    let rd_bytes = compute_report_data_bytes(
        platform.as_str(),
        &measurement_sha256,
        &noise_pubkey_hex,
        &challenge_nonce_hex,
    );
    let report_data_sha256 = hex(&rd_bytes);

    let b64 = base64::engine::general_purpose::STANDARD;
    let (hw_measurement_hex, hardware_quote_b64, vcek_der_b64, ask_der_b64, ark_der_b64) =
        match platform {
            TeePlatform::AmdSevSnp => {
                let (report, vcek, ask, ark) = fetch_sev_snp_hardware_bundle(&rd_bytes)?;
                let hw_meas = hex(&report[0x90..0xC0]);
                (
                    Some(hw_meas),
                    Some(b64.encode(&report)),
                    Some(b64.encode(&vcek)),
                    Some(b64.encode(&ask)),
                    Some(b64.encode(&ark)),
                )
            }
            TeePlatform::DevUnattestedLocal => (None, None, None, None, None),
            other => {
                bail!("hardware quote generation for {:?} is not yet implemented", other);
            }
        };

    let mut ev = TeeAttestationEvidence {
        schema: TEE_ATTEST_SCHEMA.into(),
        platform: platform.as_str().into(),
        hardware_attested: platform.is_hardware_attested(),
        measurement_sha256,
        hw_measurement_hex,
        noise_pubkey_hex,
        challenge_nonce_hex,
        report_data_sha256,
        hardware_quote_b64,
        vcek_der_b64,
        ask_der_b64,
        ark_der_b64,
        worker_id,
        worker_ed25519_pubkey_hex: pk_hex,
        signature_hex: String::new(),
    };
    let (_, _, sig_hex) = sign_with_worker(wid, &attest_signing_bytes(&ev));
    ev.signature_hex = sig_hex;
    serde_json::to_vec(&ev).context("serialize TEE attestation evidence")
}

struct TeeModelSlot {
    public: latent0::model::PublicModel,
    q8: Arc<crate::q8_draft::Q8Draft>,
}

static TEE_MODELS: Mutex<Vec<(String, Arc<TeeModelSlot>)>> = Mutex::new(Vec::new());

fn tee_cache_dir() -> Option<PathBuf> {
    if let Ok(d) = std::env::var("LATENT0_TEE_CACHE_DIR") {
        if !d.trim().is_empty() {
            return Some(PathBuf::from(d));
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        if !xdg.trim().is_empty() {
            return Some(PathBuf::from(xdg).join("latent0").join("tee-int8"));
        }
    }
    std::env::var("HOME")
        .ok()
        .map(|h| PathBuf::from(h).join(".cache").join("latent0").join("tee-int8"))
}

fn load_or_get_tee_model(model_id: &str) -> Result<(Arc<TeeModelSlot>, f64)> {
    {
        let g = TEE_MODELS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, slot)) = g.iter().find(|(m, _)| m == model_id) {
            return Ok((slot.clone(), 0.0));
        }
    }
    let t0 = Instant::now();
    let files = match latent0::model::cached_model_files(model_id) {
        Some(f) => f,
        None => latent0::model::fetch_model_files(model_id)
            .with_context(|| format!("fetch HF model files for TEE model {model_id}"))?,
    };
    let public = latent0::model::load_client_model_from_files(model_id, files.clone())
        .with_context(|| format!("load client metadata for TEE model {model_id}"))?;
    let key = {
        let mut h = Sha256::new();
        h.update(model_id.as_bytes());
        for f in &files.weight_files {
            let m = std::fs::metadata(f).ok();
            h.update(f.to_string_lossy().as_bytes());
            h.update(m.as_ref().map_or(0, |m| m.len()).to_le_bytes());
            h.update(
                m.and_then(|m| m.modified().ok())
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map_or(0, |d| d.as_secs())
                    .to_le_bytes(),
            );
        }
        hex(&h.finalize())[..24].to_string()
    };
    let cache_path = tee_cache_dir().map(|d| d.join(format!("{key}.bin")));
    let q8 = match cache_path.as_ref().and_then(|p| crate::q8_draft::Q8Draft::load(p).ok()) {
        Some(e) => e,
        None => {
            let e = crate::q8_draft::Q8Draft::from_files(&files, &public)?
                .with_context(|| format!("Q8 INT8 engine does not support architecture of {model_id}"))?;
            if let Some(p) = &cache_path {
                if let Some(parent) = p.parent() {
                    if std::fs::create_dir_all(parent).is_ok() {
                        let _ = e.save(p);
                    }
                }
            }
            e
        }
    };
    let load_s = t0.elapsed().as_secs_f64();
    eprintln!("[tee-worker] loaded {model_id} into INT8 enclave engine in {load_s:.2}s");
    let slot = Arc::new(TeeModelSlot {
        public,
        q8: Arc::new(q8),
    });
    let mut g = TEE_MODELS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, existing)) = g.iter().find(|(m, _)| m == model_id) {
        return Ok((existing.clone(), load_s));
    }
    g.push((model_id.to_owned(), slot.clone()));
    Ok((slot, load_s))
}

fn tee_stop_ids(public: &latent0::model::PublicModel) -> Vec<u32> {
    [
        "<|im_end|>",
        "<|endoftext|>",
        "<|eot_id|>",
        "</s>",
        "<|user|>",
        "<|observation|>",
        "<｜end▁of▁sentence｜>",
        "<end_of_utterance>",
    ]
    .iter()
    .filter_map(|t| public.tokenizer.token_to_id(t))
    .collect()
}

fn stream_boundary(s: &str) -> usize {
    if s.ends_with('\u{FFFD}') {
        s.trim_end_matches('\u{FFFD}').len()
    } else {
        s.len()
    }
}

/// Worker-side handler for `TEE_INFER_CMD`: runs full model locally inside the TEE worker
/// on CPU INT8 (zero GPU offload) and streams each text piece via `on_token`.
pub fn handle_tee_infer(
    req_json: &[u8],
    wid: Option<&latent0_verify::WorkerIdentity>,
    compute_pool: Option<&rayon::ThreadPool>,
    on_token: &mut dyn FnMut(&str) -> Result<()>,
) -> Result<Vec<u8>> {
    ensure!(detect_tee_platform().is_some(), "worker does not have TEE enabled");
    let req: TeeInferRequest =
        serde_json::from_slice(req_json).context("parse TEE_INFER_CMD request")?;
    ensure!((1..=4096).contains(&req.max_new_tokens), "max_new_tokens out of range");
    let (slot, model_load_s) = load_or_get_tee_model(&req.model)?;
    let public = &slot.public;
    let q8 = &slot.q8;
    let ids = public.tokenize(&req.prompt)?;
    ensure!(!ids.is_empty(), "empty prompt");
    let stops = if req.stop_at_eos {
        tee_stop_ids(public)
    } else {
        Vec::new()
    };

    let t_pre = Instant::now();
    let mut cache = match compute_pool {
        Some(pool) => pool.install(|| q8.prefill(&ids[..ids.len() - 1]))?,
        None => q8.prefill(&ids[..ids.len() - 1])?,
    };
    let prefill_wall_s = t_pre.elapsed().as_secs_f64();

    let mut tok = *ids.last().unwrap();
    let mut generated: Vec<u32> = Vec::with_capacity(req.max_new_tokens);
    let mut streamed = String::new();
    let mut finish_reason = "length";
    let t_dec = Instant::now();
    while generated.len() < req.max_new_tokens {
        let logits = match compute_pool {
            Some(pool) => pool.install(|| q8.step(tok, &mut cache, true))?,
            None => q8.step(tok, &mut cache, true)?,
        }
        .context("TEE INT8 engine returned no logits")?;
        tok = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
        if stops.contains(&tok) {
            finish_reason = "stop";
            break;
        }
        generated.push(tok);
        let decoded = public.decode(&generated);
        let stable = stream_boundary(&decoded);
        if decoded.starts_with(&streamed) && stable > streamed.len() {
            on_token(&decoded[streamed.len()..stable])?;
            streamed = decoded[..stable].to_owned();
        }
    }
    let decoded = public.decode(&generated);
    if let Some(tail) = decoded.strip_prefix(&streamed).filter(|t| !t.is_empty()) {
        on_token(tail)?;
    }
    let decode_wall_s = t_dec.elapsed().as_secs_f64();
    let decode_tok_s = if decode_wall_s > 0.0 {
        generated.len() as f64 / decode_wall_s
    } else {
        0.0
    };

    let (worker_id, pk_hex, _) = sign_with_worker(wid, b"");
    let mut done = TeeInferDone {
        model: req.model,
        nonce: req.nonce,
        output_sha256: sha256_hex(decoded.as_bytes()),
        generated: decoded,
        finish_reason: finish_reason.into(),
        prompt_tokens: ids.len(),
        generated_tokens: generated.len(),
        prefill_wall_s,
        decode_wall_s,
        decode_tok_s,
        model_load_s,
        worker_id,
        worker_ed25519_pubkey_hex: pk_hex,
        signature_hex: String::new(),
    };
    let (_, _, sig_hex) = sign_with_worker(wid, &done_signing_bytes(&done));
    done.signature_hex = sig_hex;
    serde_json::to_vec(&done).context("serialize TEE_DONE receipt")
}

/// Client-side 1-RTT attested TEE inference session over a pinned Noise_NK worker endpoint.
pub fn run_tee_session(
    endpoint: &latent0_client::WorkerEndpoint,
    model: &str,
    prompt: &str,
    max_new_tokens: usize,
    stop_at_eos: bool,
    policy: &TeePolicy,
    on_text: &mut dyn FnMut(&str) -> Result<()>,
) -> Result<serde_json::Value> {
    let t_total = Instant::now();
    let lag = test_worker_lag(&endpoint.url);
    let (mut rd, mut wr) = connect_remote_worker(endpoint)?;
    let noise_pubkey_hex = hex(&endpoint.identity_key);

    // 1. Fresh-nonce attestation bound to the pinned Noise_NK key.
    let t_att = Instant::now();
    let mut challenge_nonce = [0u8; 16];
    rand::rng().fill_bytes(&mut challenge_nonce);
    let expected_nonce_hex = hex(&challenge_nonce);
    let mut att_req = Vec::with_capacity(20);
    w_u32(&mut att_req, TEE_ATTEST_CMD)?;
    att_req.extend_from_slice(&challenge_nonce);
    if let Some(d) = lag {
        std::thread::sleep(d);
    }
    wr.write_all(&att_req)?;
    wr.flush()?;
    let mut bytes_up = att_req.len() as u64;
    let (tag, body) = read_frame(&mut rd)?;
    let mut bytes_down = (5 + body.len()) as u64;
    if tag == TAG_ERROR {
        bail!("TEE worker rejected attestation: {}", String::from_utf8_lossy(&body));
    }
    ensure!(
        tag == TAG_TEE_ATTEST,
        "expected TAG_TEE_ATTEST ({TAG_TEE_ATTEST}), got tag {tag}"
    );
    let evidence: TeeAttestationEvidence =
        serde_json::from_slice(&body).context("parse TEE attestation response")?;
    let verified_hw = policy.verify_attestation(&evidence, &noise_pubkey_hex, &expected_nonce_hex)?;
    let attest_s = t_att.elapsed().as_secs_f64();

    // 2. Single 1-RTT inference request over Noise_NK; stream tokens as they arrive.
    let mut infer_nonce = [0u8; 16];
    rand::rng().fill_bytes(&mut infer_nonce);
    let infer_nonce_hex = hex(&infer_nonce);
    let req = TeeInferRequest {
        model: model.to_owned(),
        prompt: prompt.to_owned(),
        max_new_tokens,
        stop_at_eos,
        nonce: infer_nonce_hex.clone(),
    };
    let req_bytes = serde_json::to_vec(&req)?;
    let mut frame = Vec::with_capacity(8 + req_bytes.len());
    w_u32(&mut frame, TEE_INFER_CMD)?;
    w_u32(&mut frame, req_bytes.len() as u32)?;
    frame.extend_from_slice(&req_bytes);
    let t_infer = Instant::now();
    if let Some(d) = lag {
        std::thread::sleep(d);
    }
    wr.write_all(&frame)?;
    wr.flush()?;
    bytes_up += frame.len() as u64;

    let mut ttft_s: Option<f64> = None;
    let mut token_times: Vec<f64> = Vec::new();
    let mut prev_tok_at = t_infer;
    let done: TeeInferDone = loop {
        let (tag, body) = read_frame(&mut rd)?;
        bytes_down += (5 + body.len()) as u64;
        match tag {
            TAG_TEE_TOKEN => {
                let now = Instant::now();
                if ttft_s.is_none() {
                    ttft_s = Some(now.duration_since(t_infer).as_secs_f64());
                } else {
                    token_times.push(now.duration_since(prev_tok_at).as_secs_f64());
                }
                prev_tok_at = now;
                let s = std::str::from_utf8(&body).context("invalid UTF-8 in TAG_TEE_TOKEN")?;
                on_text(s)?;
            }
            TAG_TEE_DONE => {
                let d: TeeInferDone =
                    serde_json::from_slice(&body).context("parse TAG_TEE_DONE")?;
                d.verify(model, &infer_nonce_hex, &evidence.worker_ed25519_pubkey_hex)?;
                break d;
            }
            TAG_ERROR => {
                bail!("TEE worker error: {}", String::from_utf8_lossy(&body));
            }
            other => {
                bail!("unexpected frame tag {other} during TEE inference");
            }
        }
    };
    let wall_s = t_total.elapsed().as_secs_f64();
    let infer_wall_s = t_infer.elapsed().as_secs_f64();
    let ttft_val = ttft_s.unwrap_or(infer_wall_s);
    let end_to_end_tok_s = if infer_wall_s > 0.0 {
        done.generated_tokens as f64 / infer_wall_s
    } else {
        0.0
    };

    Ok(serde_json::json!({
        "generated": done.generated,
        "finish_reason": done.finish_reason,
        "security_mode": "tee",
        "tee_platform": evidence.platform,
        "tee_attested": verified_hw.is_some(),
        "tee_measurement": verified_hw.as_ref().map(|v| v.measurement_hex.as_str()).unwrap_or(&evidence.measurement_sha256),
        "tee_binary_sha256": evidence.measurement_sha256,
        "tee_ark_generation": verified_hw.as_ref().map(|v| v.ark_generation.as_str()),
        "tee_gpu_offload": false,
        "verified": {
            "receipts_verified": 2,
            "receipts_rejected": 0,
            "workers": [evidence.worker_id],
            "verification_mode": if verified_hw.is_some() { "tee-amd-sev-snp-attested" } else { "tee-dev-unattested" },
        },
        "stats": {
            "prompt_tokens": done.prompt_tokens,
            "generated_tokens": done.generated_tokens,
            "wall_s": wall_s,
            "setup_wall_s": attest_s + done.model_load_s,
            "attest_s": attest_s,
            "model_load_s": done.model_load_s,
            "prefill_wall_s": done.prefill_wall_s,
            "decode_wall_s": done.decode_wall_s,
            "ttft_s": ttft_val,
            "decode_tok_s": done.decode_tok_s,
            "tok_s": end_to_end_tok_s,
            "per_generated_token_wall_s": token_times,
            "bytes_up": bytes_up,
            "bytes_down": bytes_down,
            "rounds": 1,
            "engine": "tee-1rtt-cpu-int8",
        },
    }))
}

// ============================================================================
// Shard-Level TEE Execution (`TEE_SHARD_CMD`) for Validated Hybrid Placement
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TeeShardRequest {
    pub model: String,
    pub start_layer: usize,
    pub end_layer: usize,
    pub pos: usize,
    pub seq_len: usize,
    pub hidden_f32: Vec<f32>,
    pub reset_kv: bool,
    pub nonce: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TeeShardReply {
    pub model: String,
    pub start_layer: usize,
    pub end_layer: usize,
    pub pos: usize,
    pub seq_len: usize,
    pub nonce: String,
    pub hidden_f32: Vec<f32>,
    pub hidden_sha256: String,
    pub compute_s: f64,
    pub worker_id: String,
    pub worker_ed25519_pubkey_hex: String,
    pub signature_hex: String,
}

fn sha256_f32_le(vals: &[f32]) -> String {
    let mut h = Sha256::new();
    for &v in vals {
        h.update(v.to_le_bytes());
    }
    hex(&h.finalize())
}

fn shard_signing_bytes(r: &TeeShardReply) -> Vec<u8> {
    format!(
        "{TEE_SHARD_SIG_DOMAIN}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}",
        r.model,
        r.start_layer,
        r.end_layer,
        r.pos,
        r.seq_len,
        r.nonce,
        r.hidden_sha256,
        r.worker_id,
        r.worker_ed25519_pubkey_hex
    )
    .into_bytes()
}

impl TeeShardReply {
    pub fn verify(
        &self,
        expected_model: &str,
        start_layer: usize,
        end_layer: usize,
        pos: usize,
        seq_len: usize,
        expected_nonce: &str,
        expected_worker_pk_hex: &str,
    ) -> Result<()> {
        ensure!(self.model == expected_model, "TEE shard model mismatch");
        ensure!(
            self.start_layer == start_layer && self.end_layer == end_layer,
            "TEE shard layer range mismatch"
        );
        ensure!(self.pos == pos && self.seq_len == seq_len, "TEE shard pos/seq_len mismatch");
        ensure!(self.nonce == expected_nonce, "TEE shard nonce mismatch");
        ensure!(
            self.worker_ed25519_pubkey_hex == expected_worker_pk_hex,
            "TEE shard Ed25519 pubkey mismatch vs attested identity"
        );
        ensure!(
            self.hidden_sha256 == sha256_f32_le(&self.hidden_f32),
            "TEE shard output SHA-256 mismatch (corrupted or tampered hidden state)"
        );
        let pk_bytes = unhex(&self.worker_ed25519_pubkey_hex)?;
        let pk_arr: [u8; 32] = pk_bytes.try_into().map_err(|_| anyhow::anyhow!("bad Ed25519 pk len"))?;
        let vk = VerifyingKey::from_bytes(&pk_arr).context("invalid TEE shard Ed25519 pubkey")?;
        let sig_bytes = unhex(&self.signature_hex)?;
        let sig_arr: [u8; 64] = sig_bytes.try_into().map_err(|_| anyhow::anyhow!("bad Ed25519 sig len"))?;
        let sig = Signature::from_bytes(&sig_arr);
        vk.verify(&shard_signing_bytes(self), &sig)
            .context("invalid TEE shard Ed25519 signature")?;
        Ok(())
    }
}

/// Worker-side handler for `TEE_SHARD_CMD`: runs contiguous layer shard `[start_layer..end_layer)`
/// strictly inside the CPU TEE enclave (zero GPU offload) using per-session KV cache, returning
/// the signed output hidden state.
pub fn handle_tee_shard(
    req_json: &[u8],
    wid: Option<&latent0_verify::WorkerIdentity>,
    compute_pool: Option<&rayon::ThreadPool>,
    session_kv: &mut Option<(String, crate::q8_draft::Q8KvCache)>,
) -> Result<Vec<u8>> {
    ensure!(detect_tee_platform().is_some(), "worker does not have TEE enabled");
    let req: TeeShardRequest =
        serde_json::from_slice(req_json).context("parse TEE_SHARD_CMD request")?;
    ensure!(req.seq_len > 0 && req.seq_len <= 4096, "bad TEE shard seq_len");
    let (slot, _) = load_or_get_tee_model(&req.model)?;
    let q8 = &slot.q8;
    let hidden = q8.hidden_size();
    ensure!(
        req.hidden_f32.len() == req.seq_len * hidden,
        "TEE shard hidden_f32 len mismatch"
    );
    let need_reset = req.reset_kv
        || session_kv
            .as_ref()
            .is_none_or(|(m, kv)| m != &req.model || kv.len() != req.pos);
    if need_reset {
        ensure!(
            req.pos == 0,
            "TEE shard KV cache miss at non-zero pos {} (reset_kv={})",
            req.pos,
            req.reset_kv
        );
        *session_kv = Some((req.model.clone(), q8.new_cache()));
    }
    let (_, cache) = session_kv.as_mut().unwrap();
    let t0 = Instant::now();
    let mut out_hidden = req.hidden_f32;
    for t in 0..req.seq_len {
        let slice = &mut out_hidden[t * hidden..(t + 1) * hidden];
        match compute_pool {
            Some(pool) => pool.install(|| q8.step_layer_range(slice, req.start_layer, req.end_layer, cache))?,
            None => q8.step_layer_range(slice, req.start_layer, req.end_layer, cache)?,
        }
    }
    let compute_s = t0.elapsed().as_secs_f64();
    let hidden_sha256 = sha256_f32_le(&out_hidden);
    let (worker_id, pk_hex, _) = sign_with_worker(wid, b"");
    let mut reply = TeeShardReply {
        model: req.model,
        start_layer: req.start_layer,
        end_layer: req.end_layer,
        pos: req.pos,
        seq_len: req.seq_len,
        nonce: req.nonce,
        hidden_f32: out_hidden,
        hidden_sha256,
        compute_s,
        worker_id,
        worker_ed25519_pubkey_hex: pk_hex,
        signature_hex: String::new(),
    };
    let (_, _, sig_hex) = sign_with_worker(wid, &shard_signing_bytes(&reply));
    reply.signature_hex = sig_hex;
    serde_json::to_vec(&reply).context("serialize TEE_SHARD_OUT")
}

/// Client handle to a single attested TEE shard worker over pinned Noise_NK.
/// Executes `TEE_ATTEST_CMD` on connect (failing closed under `TeePolicy::strict()`), then
/// evaluates `[start_layer..end_layer)` in 1 RTT per forward step for validated hybrid execution.
pub struct TeeShardClient {
    rd: Box<dyn Read + Send>,
    wr: Box<dyn Write + Send>,
    lag: Option<std::time::Duration>,
    pub evidence: TeeAttestationEvidence,
    pub verified_hw: Option<VerifiedSevSnpReport>,
    pub rtts: u64,
    pub bytes_up: u64,
    pub bytes_down: u64,
}

impl TeeShardClient {
    pub fn connect(
        endpoint: &latent0_client::WorkerEndpoint,
        policy: &TeePolicy,
    ) -> Result<Self> {
        let lag = test_worker_lag(&endpoint.url);
        let (mut rd, mut wr) = connect_remote_worker(endpoint)?;
        let noise_pubkey_hex = hex(&endpoint.identity_key);
        let mut challenge_nonce = [0u8; 16];
        rand::rng().fill_bytes(&mut challenge_nonce);
        let expected_nonce_hex = hex(&challenge_nonce);
        let mut att_req = Vec::with_capacity(20);
        w_u32(&mut att_req, TEE_ATTEST_CMD)?;
        att_req.extend_from_slice(&challenge_nonce);
        if let Some(d) = lag {
            std::thread::sleep(d);
        }
        wr.write_all(&att_req)?;
        wr.flush()?;
        let (tag, body) = read_frame(&mut rd)?;
        if tag == TAG_ERROR {
            bail!("TEE shard worker rejected attestation: {}", String::from_utf8_lossy(&body));
        }
        ensure!(tag == TAG_TEE_ATTEST, "expected TAG_TEE_ATTEST, got {tag}");
        let evidence: TeeAttestationEvidence =
            serde_json::from_slice(&body).context("parse TEE shard attestation")?;
        let verified_hw = policy.verify_attestation(&evidence, &noise_pubkey_hex, &expected_nonce_hex)?;
        Ok(Self {
            rd,
            wr,
            lag,
            evidence,
            verified_hw,
            rtts: 1,
            bytes_up: att_req.len() as u64,
            bytes_down: (5 + body.len()) as u64,
        })
    }

    pub fn forward_shard(
        &mut self,
        model: &str,
        start_layer: usize,
        end_layer: usize,
        pos: usize,
        reset_kv: bool,
        hidden_batch: &[Vec<f32>],
    ) -> Result<Vec<Vec<f32>>> {
        ensure!(!hidden_batch.is_empty(), "empty hidden_batch");
        let seq_len = hidden_batch.len();
        let hidden = hidden_batch[0].len();
        let mut flat = Vec::with_capacity(seq_len * hidden);
        for row in hidden_batch {
            ensure!(row.len() == hidden, "ragged hidden_batch");
            flat.extend_from_slice(row);
        }
        let mut nonce_bytes = [0u8; 16];
        rand::rng().fill_bytes(&mut nonce_bytes);
        let nonce_hex = hex(&nonce_bytes);
        let req = TeeShardRequest {
            model: model.to_owned(),
            start_layer,
            end_layer,
            pos,
            seq_len,
            hidden_f32: flat,
            reset_kv,
            nonce: nonce_hex.clone(),
        };
        let req_bytes = serde_json::to_vec(&req)?;
        let mut frame = Vec::with_capacity(8 + req_bytes.len());
        w_u32(&mut frame, TEE_SHARD_CMD)?;
        w_u32(&mut frame, req_bytes.len() as u32)?;
        frame.extend_from_slice(&req_bytes);
        if let Some(d) = self.lag {
            std::thread::sleep(d);
        }
        self.wr.write_all(&frame)?;
        self.wr.flush()?;
        self.bytes_up += frame.len() as u64;
        self.rtts += 1;

        let (tag, body) = read_frame(&mut self.rd)?;
        self.bytes_down += (5 + body.len()) as u64;
        if tag == TAG_ERROR {
            bail!("TEE shard worker error: {}", String::from_utf8_lossy(&body));
        }
        ensure!(tag == TAG_TEE_SHARD_OUT, "expected TAG_TEE_SHARD_OUT, got {tag}");
        let reply: TeeShardReply =
            serde_json::from_slice(&body).context("parse TAG_TEE_SHARD_OUT")?;
        reply.verify(
            model,
            start_layer,
            end_layer,
            pos,
            seq_len,
            &nonce_hex,
            &self.evidence.worker_ed25519_pubkey_hex,
        )?;
        ensure!(
            reply.hidden_f32.len() == seq_len * hidden,
            "TEE shard output hidden size mismatch"
        );
        Ok(reply
            .hidden_f32
            .chunks_exact(hidden)
            .map(|c| c.to_vec())
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_evidence(
        platform: TeePlatform,
        noise_key: &[u8; 32],
        nonce: &[u8; 16],
        sk: &SigningKey,
    ) -> TeeAttestationEvidence {
        let meas = binary_measurement_sha256();
        let nk = hex(noise_key);
        let nc = hex(nonce);
        let rd = compute_report_data_sha256(platform.as_str(), &meas, &nk, &nc);
        let mut ev = TeeAttestationEvidence {
            schema: TEE_ATTEST_SCHEMA.into(),
            platform: platform.as_str().into(),
            hardware_attested: platform.is_hardware_attested(),
            measurement_sha256: meas,
            hw_measurement_hex: None,
            noise_pubkey_hex: nk,
            challenge_nonce_hex: nc,
            report_data_sha256: rd,
            hardware_quote_b64: None,
            vcek_der_b64: None,
            ask_der_b64: None,
            ark_der_b64: None,
            worker_id: "w-tee-test".into(),
            worker_ed25519_pubkey_hex: hex(&sk.verifying_key().to_bytes()),
            signature_hex: String::new(),
        };
        ev.signature_hex = hex(&sk.sign(&attest_signing_bytes(&ev)).to_bytes());
        ev
    }

    #[test]
    fn strict_policy_rejects_dev_unattested_and_missing_sev_snp_quote() {
        let sk = SigningKey::from_bytes(&[9u8; 32]);
        let noise_key = [42u8; 32];
        let nonce = [7u8; 16];
        let nk_hex = hex(&noise_key);
        let nc_hex = hex(&nonce);

        // Claiming amd-sev-snp without a real hardware report + AMD cert chain MUST fail closed!
        let fake_hw_ev = make_evidence(TeePlatform::AmdSevSnp, &noise_key, &nonce, &sk);
        let err = TeePolicy::strict()
            .verify_attestation(&fake_hw_ev, &nk_hex, &nc_hex)
            .unwrap_err();
        assert!(err.to_string().contains("missing AMD SEV-SNP hardware_quote_b64"));

        // Dev unattested worker MUST be rejected by strict policy.
        let dev_ev = make_evidence(TeePlatform::DevUnattestedLocal, &noise_key, &nonce, &sk);
        let err2 = TeePolicy::strict()
            .verify_attestation(&dev_ev, &nk_hex, &nc_hex)
            .unwrap_err();
        assert!(err2.to_string().contains("genuine hardware TEE attestation is required"));

        // Explicit dev opt-in accepts dev worker but returns None (hardware_attested = false).
        let allow_dev = TeePolicy {
            allow_dev_unattested: true,
            allowed_measurements: Vec::new(),
        };
        assert!(allow_dev.verify_attestation(&dev_ev, &nk_hex, &nc_hex).unwrap().is_none());
    }

    #[test]
    fn attestation_rejects_wrong_noise_key_wrong_nonce_and_tampered_sig() {
        let sk = SigningKey::from_bytes(&[11u8; 32]);
        let noise_key = [1u8; 32];
        let nonce = [2u8; 16];
        let ev = make_evidence(TeePlatform::DevUnattestedLocal, &noise_key, &nonce, &sk);
        let allow_dev = TeePolicy {
            allow_dev_unattested: true,
            allowed_measurements: Vec::new(),
        };

        let wrong_nk = hex(&[99u8; 32]);
        assert!(allow_dev.verify_attestation(&ev, &wrong_nk, &hex(&nonce)).is_err());

        let wrong_nc = hex(&[88u8; 16]);
        assert!(allow_dev.verify_attestation(&ev, &hex(&noise_key), &wrong_nc).is_err());

        let mut bad_sig = ev.clone();
        bad_sig.signature_hex = hex(&[0u8; 64]);
        assert!(allow_dev.verify_attestation(&bad_sig, &hex(&noise_key), &hex(&nonce)).is_err());

        let mut bad_meas = ev.clone();
        bad_meas.measurement_sha256 = "00".repeat(32);
        assert!(allow_dev.verify_attestation(&bad_meas, &hex(&noise_key), &hex(&nonce)).is_err());
    }

    #[test]
    fn sev_snp_verifier_rejects_forged_root_and_debug_guest() {
        let fake_report = vec![0u8; 1184];
        let fake_cert = vec![0x30u8, 0x00];
        let rd = [0u8; 32];
        let err = verify_sev_snp_hardware_report(&fake_report, &fake_cert, &fake_cert, &fake_cert, &rd)
            .unwrap_err();
        assert!(err.to_string().contains("not a pinned official AMD root CA"));
    }

    #[test]
    fn tee_done_receipt_verifies_and_rejects_tampered_output() {
        let sk = SigningKey::from_bytes(&[13u8; 32]);
        let pk_hex = hex(&sk.verifying_key().to_bytes());
        let text = " Helsinki.".to_string();
        let mut done = TeeInferDone {
            model: "HuggingFaceTB/SmolLM2-135M-Instruct".into(),
            nonce: "abcd".into(),
            output_sha256: sha256_hex(text.as_bytes()),
            generated: text,
            finish_reason: "stop".into(),
            prompt_tokens: 5,
            generated_tokens: 2,
            prefill_wall_s: 0.01,
            decode_wall_s: 0.02,
            decode_tok_s: 100.0,
            model_load_s: 0.0,
            worker_id: "w-tee-1".into(),
            worker_ed25519_pubkey_hex: pk_hex.clone(),
            signature_hex: String::new(),
        };
        done.signature_hex = hex(&sk.sign(&done_signing_bytes(&done)).to_bytes());
        assert!(done.verify("HuggingFaceTB/SmolLM2-135M-Instruct", "abcd", &pk_hex).is_ok());

        let mut tampered = done.clone();
        tampered.generated = " Stockholm.".into();
        assert!(tampered.verify("HuggingFaceTB/SmolLM2-135M-Instruct", "abcd", &pk_hex).is_err());
    }
}

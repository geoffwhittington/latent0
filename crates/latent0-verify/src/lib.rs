//! Experiment 6: worker identities, signed execution receipts, the share-exposure
//! ledger and the verified-checkpoint ledger.
//!
//! **A receipt is attribution, not proof.** A worker's signature says "worker W claims it
//! ran operation O of job J on input digest I with shards S and produced output digest
//! O'". It lets the coordinator reject replays, stale attempts and mismatched metadata,
//! and it pins blame on an identity. It does NOT show that the arithmetic was done with
//! the approved weights — only the client's independent Freivalds check does that.

use anyhow::{Context, Result, bail, ensure};
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use latent0_registry::{canonical, hex, unhex};
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};

const RECEIPT_DOMAIN: &[u8] = b"latent0/receipt/v1\0";
const HELLO_DOMAIN: &[u8] = b"latent0/hello/v1\0";

pub struct WorkerIdentity {
    sk: SigningKey,
    pub key: VerifyingKey,
    pub id: String,
    pub operator: String,
}

pub fn worker_id_of(pk: &VerifyingKey) -> String {
    format!("w-{}", hex(&latent0_registry::sha256(pk.as_bytes())[..8]))
}

/// The worker's trust-domain label: an explicit label (`LATENT0_OPERATOR`, set from the
/// contributor's configured operator) wins and is persisted; otherwise the persisted label;
/// otherwise the worker id (each unlabelled worker is its own domain).
/// Concurrent session hosts may start at once: never expose a half-written file.
fn write_atomic(path: &std::path::Path, text: &str) -> Result<()> {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    // per process AND per call: in-process hosts may write the same file concurrently
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = path.with_extension(format!("tmp{}.{n}", std::process::id()));
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

fn resolve_operator(path: &std::path::Path, id: &str, explicit: Option<String>) -> Result<String> {
    let old = std::fs::read_to_string(path).ok().map(|s| s.trim().to_string());
    match (explicit.map(|o| o.trim().to_string()).filter(|o| !o.is_empty()), old) {
        (Some(o), old) => {
            if old.as_deref() != Some(o.as_str()) {
                write_atomic(path, &o)?;
            }
            Ok(o)
        }
        (None, Some(s)) if !s.is_empty() => Ok(s),
        (None, _) => {
            write_atomic(path, id)?;
            Ok(id.to_string())
        }
    }
}

/// Persistent Ed25519 identity in `<dir>/identity.ed25519` (0600) and the operator name
/// in `<dir>/operator` (first run: `$LATENT0_OPERATOR` or the worker id).
pub fn load_or_create_identity(dir: &Path) -> Result<WorkerIdentity> {
    load_or_create_identity_for(dir, std::env::var("LATENT0_OPERATOR").ok())
}

/// [`load_or_create_identity`] with an explicit operator label instead of `$LATENT0_OPERATOR`
/// (in-process hosts: several contributors may live in one process).
pub fn load_or_create_identity_for(dir: &Path, operator_label: Option<String>) -> Result<WorkerIdentity> {
    std::fs::create_dir_all(dir)?;
    let p = dir.join("identity.ed25519");
    let sk = match std::fs::read(&p) {
        Ok(b) => {
            ensure!(b.len() == 32, "bad identity file");
            SigningKey::from_bytes(&b.try_into().unwrap())
        }
        Err(_) => {
            let mut seed = [0u8; 32];
            rand::Rng::fill_bytes(&mut rand::rng(), &mut seed);
            let mut f = latent0_registry::create_private_file(&p)?;
            f.write_all(&seed)?;
            f.sync_all()?;
            SigningKey::from_bytes(&seed)
        }
    };
    let key = sk.verifying_key();
    let id = worker_id_of(&key);
    let op = dir.join("operator");
    let operator = resolve_operator(&op, &id, operator_label)?;
    Ok(WorkerIdentity {
        sk,
        key,
        id,
        operator,
    })
}

impl WorkerIdentity {
    pub fn sign(&self, domain: &[u8], body: &[u8]) -> String {
        let mut m = domain.to_vec();
        m.extend_from_slice(body);
        hex(&self.sk.sign(&m).to_bytes())
    }
}

pub const FV_PREPROCESS_SIG_DOMAIN: &[u8] = b"latent0/fv-preprocess/v1\0";
pub const EMBED_PIR_SIG_DOMAIN: &[u8] = b"latent0/embed-pir/v1\0";

/// Sign an auxiliary worker reply (e.g., distributed Freivalds preprocessing or DPF-PIR
/// embedding lookup), cryptographically binding the worker's Ed25519 identity to the
/// domain, session/job/model/nonce binding bytes, and SHA-256 of the raw reply payload.
pub fn sign_aux_reply(id: &WorkerIdentity, domain: &[u8], binding: &[u8], payload: &[u8]) -> String {
    let mut msg = Vec::with_capacity(binding.len() + 32);
    msg.extend_from_slice(binding);
    msg.extend_from_slice(&latent0_registry::sha256(payload));
    let digest = latent0_registry::sha256(&msg);
    id.sign(domain, &digest)
}

/// Verify an auxiliary worker reply signed by [`sign_aux_reply`].
pub fn verify_aux_reply(
    pk: &VerifyingKey,
    domain: &[u8],
    binding: &[u8],
    payload: &[u8],
    sig_hex: &str,
) -> Result<()> {
    let mut msg = Vec::with_capacity(binding.len() + 32);
    msg.extend_from_slice(binding);
    msg.extend_from_slice(&latent0_registry::sha256(payload));
    let digest = latent0_registry::sha256(&msg);
    verify_sig(pk, domain, &digest, sig_hex)
}

/// Domain-separated 32-byte seed for the deterministic registered-weight fingerprint probe
/// `s = expand_seed(seed, rows)` of `(model_digest, tensor_name, rows)`.
pub fn weight_fingerprint_seed(model_digest: &str, tensor_name: &str, rows: usize) -> [u8; 32] {
    let mut buf = Vec::with_capacity(32 + model_digest.len() + tensor_name.len() + 8);
    buf.extend_from_slice(b"latent0.weight-fingerprint.v1\0");
    buf.extend_from_slice(model_digest.as_bytes());
    buf.push(0);
    buf.extend_from_slice(tensor_name.as_bytes());
    buf.push(0);
    buf.extend_from_slice(&(rows as u64).to_le_bytes());
    latent0_registry::sha256(&buf)
}

/// Canonical 32-byte SHA-256 commitment of a finite-field vector `u = s^T W mod P`.
pub fn hash_field_vec(v: &[u64]) -> [u8; 32] {
    let mut raw = Vec::with_capacity(v.len() * 8);
    for &x in v {
        raw.extend_from_slice(&x.to_le_bytes());
    }
    latent0_registry::sha256(&raw)
}

/// Canonical lowercase hex SHA-256 commitment of a finite-field vector `u = s^T W mod P`.
pub fn hash_field_vec_hex(v: &[u64]) -> String {
    hex(&hash_field_vec(v))
}

fn verify_sig(pk: &VerifyingKey, domain: &[u8], body: &[u8], sig: &str) -> Result<()> {
    let s = Signature::from_slice(&unhex(sig)?).context("bad signature encoding")?;
    let mut m = domain.to_vec();
    m.extend_from_slice(body);
    pk.verify(&m, &s)
        .map_err(|_| anyhow::anyhow!("signature invalid"))
}

// ------------------------------------------------------------------ hello (capabilities)

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Hello {
    pub schema: String,
    pub worker_id: String,
    pub worker_key: String,
    pub operator: String,
    pub cpus: u64,
    pub ram_bytes: u64,
    pub ram_available_bytes: u64,
    pub gpu: String,
    pub memory_budget_bytes: u64,
    pub cached_shards: u64,
    pub cached_bytes: u64,
    /// coordinator challenge, binds the signature to this session
    pub challenge: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignedHello {
    pub hello: Hello,
    pub signature: String,
}

pub fn sign_hello(id: &WorkerIdentity, h: Hello) -> Result<Vec<u8>> {
    let sig = id.sign(HELLO_DOMAIN, &canonical(&h)?);
    canonical(&SignedHello {
        hello: h,
        signature: sig,
    })
}

pub fn verify_hello(b: &[u8], challenge: &str) -> Result<(Hello, VerifyingKey)> {
    let s: SignedHello = serde_json::from_slice(b)?;
    let pk = VerifyingKey::from_bytes(
        &unhex(&s.hello.worker_key)?
            .try_into()
            .map_err(|_| anyhow::anyhow!("bad key"))?,
    )?;
    ensure!(
        worker_id_of(&pk) == s.hello.worker_id,
        "worker id does not match its key"
    );
    ensure!(
        s.hello.challenge == challenge,
        "hello is not for this session"
    );
    verify_sig(&pk, HELLO_DOMAIN, &canonical(&s.hello)?, &s.signature)
        .context("hello signature")?;
    Ok((s.hello, pk))
}

/// System RAM field in bytes (`"MemTotal:"` or `"MemAvailable:"`; 0 if unavailable).
/// Reads `/proc/meminfo` on Linux and `sysctl`/`vm_stat` on macOS (so Apple Silicon unified
/// memory is detected accurately).
pub fn meminfo(field: &str) -> u64 {
    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with(field))
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|v| v.parse::<u64>().ok())
            })
            .map(|kb| kb * 1024)
            .unwrap_or(0)
    }
    #[cfg(target_os = "macos")]
    {
        fn macos_mem_total() -> u64 {
            static TOTAL: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
            *TOTAL.get_or_init(|| {
                std::process::Command::new("sysctl")
                    .args(["-n", "hw.memsize"])
                    .output()
                    .ok()
                    .and_then(|o| o.status.success().then_some(o.stdout))
                    .and_then(|b| String::from_utf8(b).ok())
                    .and_then(|s| s.trim().parse::<u64>().ok())
                    .unwrap_or(0)
            })
        }
        fn macos_mem_available() -> u64 {
            let total = macos_mem_total();
            let parsed = std::process::Command::new("vm_stat")
                .output()
                .ok()
                .and_then(|o| o.status.success().then_some(o.stdout))
                .and_then(|b| String::from_utf8(b).ok())
                .and_then(|text| {
                    let mut page_size: u64 = 16384; // Apple Silicon default
                    let mut pages: u64 = 0;
                    for line in text.lines() {
                        if let Some(rest) = line.split("page size of ").nth(1) {
                            if let Some(ps) = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()) {
                                page_size = ps;
                            }
                        } else if line.starts_with("Pages free:")
                            || line.starts_with("Pages inactive:")
                            || line.starts_with("Pages speculative:")
                            || line.starts_with("Pages purgeable:")
                        {
                            if let Some(n) = line
                                .split(':')
                                .nth(1)
                                .map(|s| s.trim().trim_end_matches('.'))
                                .and_then(|v| v.parse::<u64>().ok())
                            {
                                pages = pages.saturating_add(n);
                            }
                        }
                    }
                    (pages > 0).then(|| pages.saturating_mul(page_size))
                });
            parsed.unwrap_or_else(|| total.saturating_mul(7) / 10)
        }
        match field {
            "MemTotal:" => macos_mem_total(),
            "MemAvailable:" => macos_mem_available(),
            _ => 0,
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = field;
        0
    }
}

// ------------------------------------------------------------------ receipts

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Receipt {
    pub schema: String,
    pub protocol: String,
    pub job_id: String,
    pub attempt_id: String,
    pub worker_id: String,
    pub model_digest: String,
    pub execution_plan_digest: String,
    pub weight_shard_digests: Vec<String>,
    pub input_checkpoint_digest: String,
    pub output_checkpoint_digest: String,
    pub operation: String,
    pub partition: String,
    pub request_index: u64,
    pub nonce: String,
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignedReceipt {
    pub receipt: Receipt,
    pub signature: String,
}

/// Fast direct canonical JSON serializer for `Receipt` (keys in exact sorted order,
/// bit-identical to `latent0_registry::canonical(&r)`, without building an intermediate
/// `serde_json::Value` + `BTreeMap` tree).
pub fn canonical_receipt(r: &Receipt) -> Result<Vec<u8>> {
    use std::io::Write as _;
    let mut out = Vec::with_capacity(768);
    out.extend_from_slice(b"{\"attempt_id\":");
    serde_json::to_writer(&mut out, &r.attempt_id)?;
    out.extend_from_slice(b",\"execution_plan_digest\":");
    serde_json::to_writer(&mut out, &r.execution_plan_digest)?;
    out.extend_from_slice(b",\"input_checkpoint_digest\":");
    serde_json::to_writer(&mut out, &r.input_checkpoint_digest)?;
    out.extend_from_slice(b",\"job_id\":");
    serde_json::to_writer(&mut out, &r.job_id)?;
    out.extend_from_slice(b",\"model_digest\":");
    serde_json::to_writer(&mut out, &r.model_digest)?;
    out.extend_from_slice(b",\"nonce\":");
    serde_json::to_writer(&mut out, &r.nonce)?;
    out.extend_from_slice(b",\"operation\":");
    serde_json::to_writer(&mut out, &r.operation)?;
    out.extend_from_slice(b",\"output_checkpoint_digest\":");
    serde_json::to_writer(&mut out, &r.output_checkpoint_digest)?;
    out.extend_from_slice(b",\"partition\":");
    serde_json::to_writer(&mut out, &r.partition)?;
    out.extend_from_slice(b",\"protocol\":");
    serde_json::to_writer(&mut out, &r.protocol)?;
    out.extend_from_slice(b",\"request_index\":");
    let _ = write!(&mut out, "{}", r.request_index);
    out.extend_from_slice(b",\"schema\":");
    serde_json::to_writer(&mut out, &r.schema)?;
    out.extend_from_slice(b",\"status\":");
    serde_json::to_writer(&mut out, &r.status)?;
    out.extend_from_slice(b",\"weight_shard_digests\":[");
    for (i, d) in r.weight_shard_digests.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        serde_json::to_writer(&mut out, d)?;
    }
    out.extend_from_slice(b"],\"worker_id\":");
    serde_json::to_writer(&mut out, &r.worker_id)?;
    out.push(b'}');
    Ok(out)
}

pub const COMPACT_RECEIPT_MAGIC: u8 = 0xC2;

/// Compact binary receipt (~95 bytes vs ~1,100 bytes JSON, -91% receipt bandwidth).
/// Signs the EXACT same canonical `Receipt` bytes under `RECEIPT_DOMAIN` as [`sign_receipt`],
/// omitting fields the client already knows (`job_id`, `attempt_id`, `model_digest`, `plan_digest`,
/// `shard_digests`, `input_digest`, `output_digest`, `operation`, `nonce`, `worker_id`, `status`).
/// Format: `[0xC2, request_index: u64 LE, partition_len: u16 LE, partition_utf8, sig: 64B raw]`.
pub fn sign_receipt_compact(id: &WorkerIdentity, r: Receipt) -> Result<Vec<u8>> {
    ensure!(r.status == "completed", "compact receipts only encode completed status");
    let body = canonical_receipt(&r)?;
    let sig_hex = id.sign(RECEIPT_DOMAIN, &body);
    let sig_bytes = decode_hex_64(&sig_hex)?;
    let part = r.partition.as_bytes();
    ensure!(part.len() <= u16::MAX as usize, "partition too long");
    let mut out = Vec::with_capacity(1 + 8 + 2 + part.len() + 64);
    out.push(COMPACT_RECEIPT_MAGIC);
    out.extend_from_slice(&r.request_index.to_le_bytes());
    out.extend_from_slice(&(part.len() as u16).to_le_bytes());
    out.extend_from_slice(part);
    out.extend_from_slice(&sig_bytes);
    Ok(out)
}

fn decode_hex_64(s: &str) -> Result<[u8; 64]> {
    ensure!(s.len() == 128, "bad signature hex length");
    let mut out = [0u8; 64];
    for i in 0..64 {
        out[i] = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).context("bad hex sig")?;
    }
    Ok(out)
}

fn encode_hex_64(b: &[u8; 64]) -> String {
    let mut s = String::with_capacity(128);
    for &x in b {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{x:02x}");
    }
    s
}

pub fn sign_receipt(id: &WorkerIdentity, r: Receipt) -> Result<Vec<u8>> {
    let body = canonical_receipt(&r)?;
    let sig = id.sign(RECEIPT_DOMAIN, &body);
    let mut out = Vec::with_capacity(body.len() + sig.len() + 32);
    out.extend_from_slice(b"{\"receipt\":");
    out.extend_from_slice(&body);
    out.extend_from_slice(b",\"signature\":\"");
    out.extend_from_slice(sig.as_bytes());
    out.extend_from_slice(b"\"}");
    Ok(out)
}

/// What the coordinator expects for one reply. Every field must match exactly.
pub struct Expect<'a> {
    pub worker_key: &'a VerifyingKey,
    pub job_id: &'a str,
    pub attempt_id: &'a str,
    pub model_digest: &'a str,
    pub plan_digest: &'a str,
    pub shard_digests: &'a [String],
    pub input_digest: &'a str,
    pub output_digest: &'a str,
    pub operation: &'a str,
    pub nonce: &'a str,
    pub statuses: &'a [&'a str],
}

pub fn verify_receipt(b: &[u8], e: &Expect) -> Result<Receipt> {
    if b.first() == Some(&COMPACT_RECEIPT_MAGIC) {
        ensure!(b.len() >= 1 + 8 + 2 + 64, "compact receipt truncated");
        let request_index = u64::from_le_bytes(b[1..9].try_into().unwrap());
        let plen = u16::from_le_bytes(b[9..11].try_into().unwrap()) as usize;
        ensure!(b.len() == 11 + plen + 64, "compact receipt length mismatch");
        let partition = std::str::from_utf8(&b[11..11 + plen])
            .context("compact receipt partition utf8")?
            .to_owned();
        let sig_arr: [u8; 64] = b[11 + plen..11 + plen + 64].try_into().unwrap();
        let sig_hex = encode_hex_64(&sig_arr);
        ensure!(e.statuses.contains(&"completed"), "receipt status mismatch");
        let r = Receipt {
            schema: "latent0.receipt.v1".into(),
            protocol: latent0_registry::PROTOCOL.into(),
            job_id: e.job_id.to_owned(),
            attempt_id: e.attempt_id.to_owned(),
            worker_id: worker_id_of(e.worker_key),
            model_digest: e.model_digest.to_owned(),
            execution_plan_digest: e.plan_digest.to_owned(),
            weight_shard_digests: e.shard_digests.to_vec(),
            input_checkpoint_digest: e.input_digest.to_owned(),
            output_checkpoint_digest: e.output_digest.to_owned(),
            operation: e.operation.to_owned(),
            partition,
            request_index,
            nonce: e.nonce.to_owned(),
            status: "completed".into(),
        };
        verify_sig(e.worker_key, RECEIPT_DOMAIN, &canonical_receipt(&r)?, &sig_hex)
            .context("compact receipt signature")?;
        return Ok(r);
    }
    let s: SignedReceipt = serde_json::from_slice(b).context("receipt is not valid JSON")?;
    verify_sig(
        e.worker_key,
        RECEIPT_DOMAIN,
        &canonical_receipt(&s.receipt)?,
        &s.signature,
    )
    .context("receipt signature")?;
    let r = s.receipt;
    let chk = |ok: bool, what: &str| -> Result<()> {
        if !ok {
            bail!("receipt {what} mismatch");
        }
        Ok(())
    };
    chk(
        r.schema == "latent0.receipt.v1" && r.protocol == latent0_registry::PROTOCOL,
        "schema/protocol",
    )?;
    chk(r.worker_id == worker_id_of(e.worker_key), "worker id")?;
    chk(r.job_id == e.job_id, "job id")?;
    chk(r.attempt_id == e.attempt_id, "attempt id")?;
    chk(r.nonce == e.nonce, "nonce (stale or replayed)")?;
    chk(r.model_digest == e.model_digest, "model digest")?;
    chk(
        r.execution_plan_digest == e.plan_digest,
        "execution plan digest",
    )?;
    chk(
        r.weight_shard_digests == e.shard_digests,
        "weight shard digests",
    )?;
    chk(r.input_checkpoint_digest == e.input_digest, "input digest")?;
    chk(
        r.output_checkpoint_digest == e.output_digest,
        "output digest",
    )?;
    chk(r.operation == e.operation, "operation")?;
    chk(e.statuses.contains(&r.status.as_str()), "status")?;
    Ok(r)
}

// ------------------------------------------------------------------ ledgers

fn ledger_dir() -> PathBuf {
    std::env::var_os("LATENT0_LEDGER_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(".latent0-ledger"))
}

fn append(path: &Path, rec: &serde_json::Value, sync: bool) -> Result<u64> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    let mut line = serde_json::to_vec(rec)?;
    line.push(b'\n');
    f.write_all(&line)?;
    if sync {
        f.sync_data()?;
    }
    Ok(line.len() as u64)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Exposure {
    pub kind: String, // "assigned" | "blocked"
    pub job_id: String,
    pub worker_id: String,
    pub operator: String,
    pub slot: usize,
    pub piece: [usize; 2],
    pub reason: String,
}

/// Persistent share-exposure ledger: which identity / operator ever received which share
/// slot of which job. Policy: within one job, an identity or operator may only ever hold
/// ONE share slot (so retries, replacements and re-joins can never hand one party two
/// different shares of the same secrets); blocked identities/operators are refused.
/// It cannot detect Sybils: two identities run by one person look independent.
pub struct ExposureLedger {
    pub path: PathBuf,
    pub records: Vec<Exposure>,
}

impl ExposureLedger {
    pub fn open() -> Result<Self> {
        Self::open_in(ledger_dir())
    }

    pub fn open_in(dir: impl AsRef<Path>) -> Result<Self> {
        let path = dir.as_ref().join("exposure.jsonl");
        let records = std::fs::read_to_string(&path)
            .map(|s| {
                s.lines()
                    .filter_map(|l| serde_json::from_str(l).ok())
                    .collect()
            })
            .unwrap_or_default();
        Ok(Self { path, records })
    }

    pub fn check_and_record(
        &mut self,
        job: &str,
        worker: &str,
        operator: &str,
        slot: usize,
        piece: (usize, usize),
    ) -> Result<()> {
        for r in &self.records {
            if r.kind == "blocked" && (r.worker_id == worker || r.operator == operator) {
                bail!(
                    "exposure policy: {worker} / operator {operator} is blocked ({})",
                    r.reason
                );
            }
            if r.kind == "assigned"
                && r.job_id == job
                && (r.worker_id == worker || r.operator == operator)
                && r.slot != slot
            {
                bail!(
                    "exposure policy: {worker} (operator {operator}) already holds share slot {} of job {job}; refusing slot {slot}",
                    r.slot
                );
            }
        }
        let e = Exposure {
            kind: "assigned".into(),
            job_id: job.into(),
            worker_id: worker.into(),
            operator: operator.into(),
            slot,
            piece: [piece.0, piece.1],
            reason: String::new(),
        };
        append(&self.path, &serde_json::to_value(&e)?, true)?;
        self.records.push(e);
        Ok(())
    }

    pub fn block(&mut self, job: &str, worker: &str, operator: &str, reason: &str) -> Result<()> {
        let e = Exposure {
            kind: "blocked".into(),
            job_id: job.into(),
            worker_id: worker.into(),
            operator: operator.into(),
            slot: usize::MAX,
            piece: [0, 0],
            reason: reason.into(),
        };
        append(&self.path, &serde_json::to_value(&e)?, true)?;
        self.records.push(e);
        Ok(())
    }
}

/// HMAC-SHA256 (RFC 2104), zero-allocation streaming pads.
pub fn hmac(key: &[u8; 32], msg: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..32 {
        ipad[i] ^= key[i];
        opad[i] ^= key[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(msg);
    let inner_digest = inner.finalize();
    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_digest);
    outer.finalize().into()
}

enum CkptCmd {
    Accept {
        rec: serde_json::Value,
        result: Vec<u64>,
    },
    Flush(std::sync::mpsc::Sender<(String, u64, Option<String>)>),
}

/// Verified-checkpoint ledger. Only rounds whose result passed the client's Freivalds
/// check become checkpoints; failed attempts are logged with their evidence. Checkpoint
/// digests are an HMAC chain under a per-session client key, so the ledger can be kept
/// by the coordinator without revealing anything about the private activations.
pub struct CheckpointLedger {
    pub path: PathBuf,
    key: [u8; 32],
    pub last: String,
    pub accepted: u64,
    pub failed: u64,
    pub bytes: u64,
    writer: std::sync::Mutex<Option<std::io::BufWriter<std::fs::File>>>,
    bg_tx: Option<std::sync::mpsc::Sender<CkptCmd>>,
    bg_join: Option<std::thread::JoinHandle<()>>,
}

impl CheckpointLedger {
    pub fn open(job: &str) -> Result<Self> {
        Self::open_in(job, ledger_dir())
    }

    pub fn open_in(job: &str, dir: impl AsRef<Path>) -> Result<Self> {
        let mut key = [0u8; 32];
        rand::Rng::fill_bytes(&mut rand::rng(), &mut key);
        Ok(Self {
            path: dir.as_ref().join(format!("checkpoints-{job}.jsonl")),
            key,
            last: "genesis".into(),
            accepted: 0,
            failed: 0,
            bytes: 0,
            writer: std::sync::Mutex::new(None),
            bg_tx: None,
            bg_join: None,
        })
    }

    fn compute_accept_entry(
        key: &[u8; 32],
        last: &str,
        mut rec: serde_json::Value,
        result: &[u64],
    ) -> Result<(String, Vec<u8>)> {
        // hash-then-MAC: the chain binds a BLAKE3 digest of the verified result vector
        // (the vector itself can be megabytes per round during prefill)
        let mut hasher = blake3::Hasher::new();
        if cfg!(target_endian = "little") {
            // SAFETY: u64 has no padding; on little-endian targets these are exactly the
            // `to_le_bytes` of every element, in order.
            let bytes = unsafe {
                std::slice::from_raw_parts(result.as_ptr() as *const u8, std::mem::size_of_val(result))
            };
            if bytes.len() >= 128 * 1024 {
                hasher.update_rayon(bytes);
            } else {
                hasher.update(bytes);
            }
        } else {
            for v in result {
                hasher.update(&v.to_le_bytes());
            }
        }
        let mut m = last.as_bytes().to_vec();
        m.extend_from_slice(&canonical(&rec)?);
        m.extend_from_slice(b"blake3:");
        m.extend_from_slice(hasher.finalize().as_bytes());
        let out = format!("hmac-sha256:{}", hex(&hmac(key, &m)));
        rec["input_checkpoint"] = last.into();
        rec["output_checkpoint"] = out.clone().into();
        rec["verification"] = rec
            .get("verification")
            .cloned()
            .unwrap_or("freivalds".into());
        let mut line = serde_json::to_vec(&rec)?;
        line.push(b'\n');
        Ok((out, line))
    }

    fn append_line(&self, line: &[u8], flush_and_sync: bool) -> Result<u64> {
        let mut guard = self.writer.lock().unwrap();
        if guard.is_none() {
            if let Some(d) = self.path.parent() {
                std::fs::create_dir_all(d)?;
            }
            let f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.path)?;
            *guard = Some(std::io::BufWriter::with_capacity(64 * 1024, f));
        }
        let w = guard.as_mut().unwrap();
        w.write_all(line)?;
        if flush_and_sync {
            w.flush()?;
            w.get_ref().sync_data()?;
        }
        Ok(line.len() as u64)
    }

    fn append_buffered(&self, rec: &serde_json::Value, flush_and_sync: bool) -> Result<u64> {
        let mut line = serde_json::to_vec(rec)?;
        line.push(b'\n');
        self.append_line(&line, flush_and_sync)
    }

    /// Enqueue an accepted (already Freivalds-verified) round onto the sequential background
    /// checkpoint thread so BLAKE3 + canonical JSON + HMAC-SHA256 + disk buffering overlap with
    /// the next round's network RTT while preserving the exact sequential HMAC chain.
    /// Call [`flush_pending`] before emitting verified tokens or inspecting `self.last` / `self.bytes`.
    pub fn accept_async(&mut self, rec: serde_json::Value, result: Vec<u64>) -> Result<()> {
        if self.bg_tx.is_none() {
            // Flush any previously buffered synchronous writes before transferring writer ownership.
            if let Ok(mut guard) = self.writer.lock() {
                if let Some(w) = guard.as_mut() {
                    let _ = w.flush();
                }
                *guard = None;
            }
            let (tx, rx) = std::sync::mpsc::channel::<CkptCmd>();
            let path = self.path.clone();
            let key = self.key;
            let mut last = self.last.clone();
            let mut total_bytes = self.bytes;
            let join = std::thread::spawn(move || {
                let mut bw: Option<std::io::BufWriter<std::fs::File>> = None;
                let mut err: Option<String> = None;
                while let Ok(cmd) = rx.recv() {
                    match cmd {
                        CkptCmd::Accept { rec, result } => {
                            if err.is_some() {
                                continue;
                            }
                            match Self::compute_accept_entry(&key, &last, rec, &result) {
                                Ok((out, line)) => {
                                    if bw.is_none() {
                                        if let Some(d) = path.parent() {
                                            if let Err(e) = std::fs::create_dir_all(d) {
                                                err = Some(format!("{e:#}"));
                                                continue;
                                            }
                                        }
                                        match std::fs::OpenOptions::new()
                                            .create(true)
                                            .append(true)
                                            .open(&path)
                                        {
                                            Ok(f) => bw = Some(std::io::BufWriter::with_capacity(64 * 1024, f)),
                                            Err(e) => {
                                                err = Some(format!("{e:#}"));
                                                continue;
                                            }
                                        }
                                    }
                                    if let Some(w) = bw.as_mut() {
                                        if let Err(e) = w.write_all(&line) {
                                            err = Some(format!("{e:#}"));
                                            continue;
                                        }
                                    }
                                    total_bytes += line.len() as u64;
                                    last = out;
                                }
                                Err(e) => err = Some(format!("{e:#}")),
                            }
                        }
                        CkptCmd::Flush(reply) => {
                            if let Some(w) = bw.as_mut() {
                                if let Err(e) = w.flush() {
                                    if err.is_none() {
                                        err = Some(format!("{e:#}"));
                                    }
                                }
                            }
                            let _ = reply.send((last.clone(), total_bytes, err.take()));
                        }
                    }
                }
                if let Some(w) = bw.as_mut() {
                    let _ = w.flush();
                }
            });
            self.bg_tx = Some(tx);
            self.bg_join = Some(join);
        }
        self.bg_tx
            .as_ref()
            .unwrap()
            .send(CkptCmd::Accept { rec, result })
            .map_err(|_| anyhow::anyhow!("checkpoint background thread terminated"))?;
        self.accepted += 1;
        Ok(())
    }

    /// Wait for all queued async checkpoints to finish chaining and flushing to disk.
    pub fn flush_pending(&mut self) -> Result<()> {
        if let Some(tx) = &self.bg_tx {
            let (rtx, rrx) = std::sync::mpsc::channel();
            tx.send(CkptCmd::Flush(rtx))
                .map_err(|_| anyhow::anyhow!("checkpoint background thread terminated"))?;
            let (last, bytes, err) = rrx
                .recv()
                .map_err(|_| anyhow::anyhow!("checkpoint background thread dropped reply"))?;
            self.last = last;
            self.bytes = bytes;
            if let Some(e) = err {
                bail!("checkpoint ledger error: {e}");
            }
        }
        Ok(())
    }

    fn stop_bg(&mut self) -> Result<()> {
        let res = self.flush_pending();
        self.bg_tx.take();
        if let Some(j) = self.bg_join.take() {
            let _ = j.join();
        }
        res
    }

    /// Record an accepted (verified) round synchronously; returns the new checkpoint digest.
    pub fn accept(&mut self, rec: serde_json::Value, result: &[u64]) -> Result<String> {
        self.stop_bg()?;
        let (out, line) = Self::compute_accept_entry(&self.key, &self.last, rec, result)?;
        self.bytes += self.append_line(&line, false)?;
        self.last = out.clone();
        self.accepted += 1;
        Ok(out)
    }

    pub fn fail(&mut self, mut rec: serde_json::Value) -> Result<()> {
        self.stop_bg()?;
        rec["status"] = "failed".into();
        rec["input_checkpoint"] = self.last.clone().into();
        self.bytes += self.append_buffered(&rec, true)?;
        self.failed += 1;
        Ok(())
    }

    pub fn sync(&self) -> Result<()> {
        if let Some(tx) = &self.bg_tx {
            let (rtx, rrx) = std::sync::mpsc::channel();
            let _ = tx.send(CkptCmd::Flush(rtx));
            let _ = rrx.recv();
        }
        let mut guard = self.writer.lock().unwrap();
        if let Some(w) = guard.as_mut() {
            w.flush()?;
            w.get_ref().sync_all()?;
        } else if let Ok(f) = std::fs::File::open(&self.path) {
            f.sync_all()?;
        }
        Ok(())
    }
}

impl Drop for CheckpointLedger {
    fn drop(&mut self) {
        let _ = self.stop_bg();
        if let Ok(mut guard) = self.writer.lock() {
            if let Some(w) = guard.as_mut() {
                let _ = w.flush();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The checkpoint chain: each output is HMAC(key, previous || canonical(record) ||
    /// "blake3:" || BLAKE3(result as little-endian u64s)); every input changes it.
    #[test]
    fn checkpoint_chain_binds_previous_record_and_result() {
        let dir = std::env::temp_dir().join(format!("latent0-ckpt-chain-{}", std::process::id()));
        let mut ledger = CheckpointLedger::open_in("job-chain", &dir).unwrap();
        let rec = serde_json::json!({"seq": 1, "layer": 0, "op": 4});
        let result = [1u64, 2, u64::MAX >> 3, 0];
        let expected = |key: &[u8; 32], last: &str, rec: &serde_json::Value, result: &[u64]| {
            let bytes: Vec<u8> = result.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut m = last.as_bytes().to_vec();
            m.extend_from_slice(&canonical(rec).unwrap());
            m.extend_from_slice(b"blake3:");
            m.extend_from_slice(blake3::hash(&bytes).as_bytes());
            format!("hmac-sha256:{}", hex(&hmac(key, &m)))
        };
        let first = ledger.accept(rec.clone(), &result).unwrap();
        assert_eq!(first, expected(&ledger.key, "genesis", &rec, &result));
        let second = ledger.accept(rec.clone(), &result).unwrap();
        assert_eq!(second, expected(&ledger.key, &first, &rec, &result), "chained on the previous output");
        assert_ne!(first, second);
        let mut changed = result;
        changed[3] = 1;
        assert_ne!(expected(&ledger.key, &first, &rec, &changed), second, "result is bound");
        let other = serde_json::json!({"seq": 2, "layer": 0, "op": 4});
        assert_ne!(expected(&ledger.key, &first, &other, &result), second, "record is bound");
        assert_eq!(ledger.accepted, 2);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn checkpoint_async_matches_sync_chain_bit_for_bit() {
        let dir = std::env::temp_dir().join(format!("latent0-ckpt-async-{}", std::process::id()));
        let mut sync_l = CheckpointLedger::open_in("job-sync", &dir).unwrap();
        let mut async_l = CheckpointLedger::open_in("job-async", &dir).unwrap();
        async_l.key = sync_l.key;
        let recs = [
            (serde_json::json!({"seq": 1, "layer": 0, "op": 0}), vec![1u64, 2, 3, 4]),
            (serde_json::json!({"seq": 2, "layer": 0, "op": 1}), vec![99u64, 100, 101]),
            (serde_json::json!({"seq": 3, "layer": 0, "op": 2}), vec![0u64, 7, 13, 29, 31]),
        ];
        for (rec, res) in &recs {
            sync_l.accept(rec.clone(), res).unwrap();
            async_l.accept_async(rec.clone(), res.clone()).unwrap();
        }
        async_l.flush_pending().unwrap();
        sync_l.sync().unwrap();
        async_l.sync().unwrap();
        assert_eq!(async_l.last, sync_l.last);
        assert_eq!(async_l.accepted, sync_l.accepted);
        assert_eq!(async_l.bytes, sync_l.bytes);
        assert_eq!(
            std::fs::read(&async_l.path).unwrap(),
            std::fs::read(&sync_l.path).unwrap(),
            "async checkpoint JSONL must be bit-identical to sync"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn fast_canonical_receipt_is_bit_identical() {
        let dir = std::env::temp_dir().join(format!("latent0-rcpt-canon-{}", std::process::id()));
        let wid = load_or_create_identity(&dir).unwrap();
        let r = Receipt {
            schema: "latent0.receipt.v1".into(),
            protocol: latent0_registry::PROTOCOL.into(),
            job_id: "job-abc\"quoted\"".into(),
            attempt_id: "42".into(),
            worker_id: wid.id.clone(),
            model_digest: "sha256:aaa".into(),
            execution_plan_digest: "sha256:bbb".into(),
            weight_shard_digests: vec!["sha256:111".into(), "sha256:222".into()],
            input_checkpoint_digest: "blake3:333".into(),
            output_checkpoint_digest: "blake3:444".into(),
            operation: "layers.0.gu[token_rows=3x16]".into(),
            partition: "slot 0 piece 0..49".into(),
            request_index: 99,
            nonce: "deadbeef".into(),
            status: "completed".into(),
        };
        assert_eq!(canonical_receipt(&r).unwrap(), canonical(&r).unwrap());
        let signed = sign_receipt(&wid, r.clone()).unwrap();
        let parsed: SignedReceipt = serde_json::from_slice(&signed).unwrap();
        assert_eq!(signed, canonical(&parsed).unwrap());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn ledgers_accept_explicit_storage_directory() {
        let dir = std::env::temp_dir().join(format!(
            "latent0-ledger-config-{}-{}",
            std::process::id(),
            rand::random::<u64>()
        ));
        let exposure = ExposureLedger::open_in(&dir).unwrap();
        assert_eq!(exposure.path, dir.join("exposure.jsonl"));
        let checkpoint = CheckpointLedger::open_in("job-test", &dir).unwrap();
        assert_eq!(checkpoint.path, dir.join("checkpoints-job-test.jsonl"));
        let _ = std::fs::remove_dir_all(dir);
    }
}

/// Digest of the request bytes a party received for one round (header + share section).
pub fn input_digest(bytes: &[u8]) -> String {
    latent0_registry::round_digest_str(bytes)
}

#[cfg(test)]
mod operator_tests {
    #[test]
    fn explicit_operator_label_overrides_and_persists() {
        let dir = std::env::temp_dir().join(format!("l0-op-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("operator");
        assert_eq!(super::resolve_operator(&p, "w1", None).unwrap(), "w1");
        assert_eq!(super::resolve_operator(&p, "w1", Some("home".into())).unwrap(), "home");
        assert_eq!(super::resolve_operator(&p, "w1", None).unwrap(), "home", "label persists");
        assert_eq!(super::resolve_operator(&p, "w1", Some(" cloud-a ".into())).unwrap(), "cloud-a");
        std::fs::remove_dir_all(dir).unwrap();
    }
}


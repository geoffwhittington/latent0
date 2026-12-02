//! Client-side persistence for large (streamed) verifier kernels.
//!
//! For a model too big to keep resident, every Freivalds set costs one pass over the whole
//! signed kernel: the client must compute `v = rᵀ·W` for fresh secret `r`, and nobody else may
//! do it (whoever computes `rᵀ·W` learns `r`). That cost cannot be removed, but it can be kept
//! off the startup and request paths:
//!
//! - **Metadata cache.** Per-matrix scales and row norms are a pure function of the signed
//!   kernel. They are computed once and stored under the client's registry directory, keyed by
//!   model digest and execution-plan digest. A restart needs no pass over the model.
//! - **Persistent, consume-once set pool.** Secret Freivalds sets are written as files
//!   (mode 0600, directory 0700) and consumed exactly once: a set is claimed by an atomic
//!   rename and deleted before it is used. A crash can lose a set but never reuse one. A
//!   background pass refills the pool, several sets per pass.
//!
//! The sets are as secret as the client's in-memory state. They live on the trusted client's
//! own disk, never leave it, and are bound to one kernel key.

use anyhow::{Context, Result, ensure};
use rand::Rng;
use rand_chacha::rand_core::SeedableRng;
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use zeroize::Zeroizing;

pub type FvSet = std::collections::HashMap<(usize, usize), (Vec<u64>, Vec<u64>)>;

#[derive(serde::Serialize, serde::Deserialize, Clone)]
pub struct Meta {
    pub key: String,
    pub wfrac: Vec<Vec<i32>>,
    pub row_fracs: Vec<Vec<Option<Vec<i32>>>>,
    pub wbs: Vec<Vec<i32>>,
    pub deltas: Vec<Vec<Option<i32>>>,
    pub norms: Vec<Vec<f64>>,
    /// Coordinator-signed deterministic weight fingerprints (`tensor_name -> hex(SHA256(s^T W mod P))`)
    /// binding distributed Freivalds preprocessing to the exact registered quantized weights.
    #[serde(default)]
    pub weight_fingerprints: std::collections::BTreeMap<String, String>,
}

pub struct Pool {
    dir: PathBuf,
    key: String,
    /// 32-byte master key for Encrypt-then-MAC (`L0FVSET2`) at-rest protection of `.fv` files.
    master_key: Zeroizing<[u8; 32]>,
    /// `LATENT0_FV_POOL_DISK=0`: secret sets live only in this process's memory (lost on
    /// restart, which then needs one pass over the model); metadata is public and still cached
    memory: Option<std::sync::Mutex<Vec<FvSet>>>,
}

/// Tag recognised by common backup tools (restic, borg, tar --exclude-caches, ...): the pool
/// directory is regenerable and holds secret one-time material, so it should not be backed up.
const CACHEDIR_TAG: &str = "Signature: 8a477f597d28d172789f06886806bc55\n# Latent0 client verifier pool: secret one-time Freivalds sets. Do not back up.\n";

const MAGIC_V1: &[u8; 8] = b"L0FVSET1";
const MAGIC_V2: &[u8; 8] = b"L0FVSET2";

fn hmac_sha256(key: &[u8; 32], parts: &[&[u8]]) -> [u8; 32] {
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..32 {
        ipad[i] ^= key[i];
        opad[i] ^= key[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    for p in parts {
        inner.update(p);
    }
    let inner_hash = inner.finalize();
    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_hash);
    outer.finalize().into()
}

fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

fn derive_subkey(master: &[u8; 32], label: &[u8], nonce: &[u8; 24]) -> Zeroizing<[u8; 32]> {
    let mut h = Sha256::new();
    h.update(label);
    h.update(master);
    h.update(nonce);
    Zeroizing::new(h.finalize().into())
}

fn encrypt_etm(master: &[u8; 32], aad: &[u8], plaintext: &[u8]) -> Vec<u8> {
    let mut nonce = [0u8; 24];
    rand::rng().fill_bytes(&mut nonce);
    let enc_key = derive_subkey(master, b"l0-fvpool-enc-v2", &nonce);
    let mac_key = derive_subkey(master, b"l0-fvpool-mac-v2", &nonce);
    let mut stream = rand_chacha::ChaCha20Rng::from_seed(*enc_key);
    let mut ct = plaintext.to_vec();
    let mut pad = [0u8; 4096];
    for chunk in ct.chunks_mut(pad.len()) {
        let n = chunk.len();
        stream.fill_bytes(&mut pad[..n]);
        for (c, p) in chunk.iter_mut().zip(&pad[..n]) {
            *c ^= *p;
        }
    }
    let tag = hmac_sha256(&mac_key, &[MAGIC_V2, &nonce, aad, &ct]);
    let mut out = Vec::with_capacity(8 + 24 + 32 + ct.len());
    out.extend_from_slice(MAGIC_V2);
    out.extend_from_slice(&nonce);
    out.extend_from_slice(&tag);
    out.extend_from_slice(&ct);
    out
}

fn decrypt_etm(master: &[u8; 32], aad: &[u8], blob: &[u8]) -> Result<Vec<u8>> {
    ensure!(blob.len() >= 8 + 24 + 32, "truncated encrypted Freivalds set");
    ensure!(&blob[..8] == MAGIC_V2, "bad encrypted Freivalds magic");
    let nonce: [u8; 24] = blob[8..32].try_into().unwrap();
    let got_tag: [u8; 32] = blob[32..64].try_into().unwrap();
    let ct = &blob[64..];
    let enc_key = derive_subkey(master, b"l0-fvpool-enc-v2", &nonce);
    let mac_key = derive_subkey(master, b"l0-fvpool-mac-v2", &nonce);
    let expected = hmac_sha256(&mac_key, &[MAGIC_V2, &nonce, aad, ct]);
    ensure!(ct_eq_32(&got_tag, &expected), "encrypted Freivalds set failed authentication (wrong key, tampered, or swapped kernel)");
    let mut stream = rand_chacha::ChaCha20Rng::from_seed(*enc_key);
    let mut pt = ct.to_vec();
    let mut pad = [0u8; 4096];
    for chunk in pt.chunks_mut(pad.len()) {
        let n = chunk.len();
        stream.fill_bytes(&mut pad[..n]);
        for (c, p) in chunk.iter_mut().zip(&pad[..n]) {
            *c ^= *p;
        }
    }
    Ok(pt)
}

fn parse_hex_key(s: &str) -> Option<[u8; 32]> {
    let s = s.trim();
    if s.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(out)
}

fn load_or_create_master_key(base_dir: &Path) -> Result<Zeroizing<[u8; 32]>> {
    if let Ok(hex) = std::env::var("LATENT0_FV_POOL_KEY") {
        if !hex.trim().is_empty() {
            let k = parse_hex_key(&hex).context("LATENT0_FV_POOL_KEY must be 64 hex chars (32 bytes)")?;
            return Ok(Zeroizing::new(k));
        }
    }
    let key_path = base_dir.join(".pool.key");
    if let Ok(raw) = std::fs::read(&key_path) {
        if raw.len() == 32 {
            let mut k = [0u8; 32];
            k.copy_from_slice(&raw);
            return Ok(Zeroizing::new(k));
        }
    }
    let mut k = [0u8; 32];
    rand::rng().fill_bytes(&mut k);
    write_private(&key_path, &k)?;
    Ok(Zeroizing::new(k))
}

fn private_dir(p: &Path) -> Result<()> {
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(p)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

fn write_private(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut f = options.open(&tmp)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    drop(f);
    std::fs::rename(&tmp, path)?;
    Ok(())
}

impl Pool {
    /// `<registry>/client-verifier/<digest of key>/`. Leftovers of interrupted writes or claims
    /// are removed (a claimed-but-unused set is discarded, never put back).
    pub fn open(registry_dir: &Path, key: &str) -> Result<Self> {
        Self::open_with(registry_dir, key, std::env::var("LATENT0_FV_POOL_DISK").map_or(true, |v| v != "0"))
    }

    pub fn open_with(registry_dir: &Path, key: &str, disk: bool) -> Result<Self> {
        let base_dir = registry_dir.join("client-verifier");
        private_dir(&base_dir)?;
        let master_key = load_or_create_master_key(&base_dir)?;
        let id = latent0_registry::digest_str(key.as_bytes());
        let dir = base_dir.join(id.trim_start_matches("sha256:").get(..32).unwrap_or("x"));
        private_dir(&dir)?;
        private_dir(&dir.join("sets"))?;
        let tag = dir.join("CACHEDIR.TAG");
        if !tag.exists() {
            write_private(&tag, CACHEDIR_TAG.as_bytes())?;
        }
        for e in std::fs::read_dir(dir.join("sets"))?.flatten() {
            let n = e.file_name().to_string_lossy().to_string();
            if n.contains(".claimed") || n.contains(".tmp") {
                let _ = std::fs::remove_file(e.path());
            }
        }
        Ok(Self {
            dir,
            key: key.to_string(),
            master_key,
            memory: (!disk).then(|| std::sync::Mutex::new(Vec::new())),
        })
    }

    pub fn load_meta(&self) -> Option<Meta> {
        let b = std::fs::read(self.dir.join("meta.json")).ok()?;
        let m: Meta = serde_json::from_slice(&b).ok()?;
        (m.key == self.key).then_some(m)
    }

    pub fn save_meta(&self, m: &Meta) -> Result<()> {
        ensure!(m.key == self.key, "metadata of another kernel");
        write_private(&self.dir.join("meta.json"), &serde_json::to_vec(m)?)
    }

    fn sets(&self) -> Vec<PathBuf> {
        std::fs::read_dir(self.dir.join("sets"))
            .map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "fv")).collect())
            .unwrap_or_default()
    }

    pub fn count(&self) -> usize {
        match &self.memory {
            Some(m) => m.lock().map(|v| v.len()).unwrap_or(0),
            None => self.sets().len(),
        }
    }

    pub fn put(&self, set: &FvSet) -> Result<()> {
        if let Some(m) = &self.memory {
            m.lock().map_err(|_| anyhow::anyhow!("set pool lock poisoned"))?.push(set.clone());
            return Ok(());
        }
        let mut b = Vec::new();
        b.extend_from_slice(MAGIC_V1);
        b.extend_from_slice(&(self.key.len() as u64).to_le_bytes());
        b.extend_from_slice(self.key.as_bytes());
        b.extend_from_slice(&(set.len() as u64).to_le_bytes());
        let mut keys: Vec<_> = set.keys().copied().collect();
        keys.sort();
        for (layer, op) in keys {
            let (r, v) = &set[&(layer, op)];
            for x in [layer as u64, op as u64, r.len() as u64, v.len() as u64] {
                b.extend_from_slice(&x.to_le_bytes());
            }
            for x in r.iter().chain(v) {
                b.extend_from_slice(&x.to_le_bytes());
            }
        }
        let sealed = encrypt_etm(&self.master_key, self.key.as_bytes(), &b);
        let mut name = [0u8; 16];
        rand::Rng::fill_bytes(&mut rand::rng(), &mut name);
        let hex: String = name.iter().map(|x| format!("{x:02x}")).collect();
        write_private(&self.dir.join("sets").join(format!("{hex}.fv")), &sealed)
    }

    /// Claim one set: atomic rename (another process cannot claim the same file), read, delete.
    pub fn take(&self) -> Result<Option<FvSet>> {
        if let Some(m) = &self.memory {
            return Ok(m.lock().map_err(|_| anyhow::anyhow!("set pool lock poisoned"))?.pop());
        }
        for p in self.sets() {
            let claimed = p.with_extension(format!("claimed{}", std::process::id()));
            if std::fs::rename(&p, &claimed).is_err() {
                continue; // claimed by another process meanwhile
            }
            let read = std::fs::File::open(&claimed).and_then(|mut f| {
                let mut b = Vec::new();
                f.read_to_end(&mut b).map(|_| b)
            });
            scrub(&claimed);
            std::fs::remove_file(&claimed)?;
            match read.map_err(anyhow::Error::from).and_then(|b| self.decode(&b)) {
                Ok(set) => return Ok(Some(set)),
                Err(e) => eprintln!("discarding unreadable Freivalds set {}: {e:#}", p.display()),
            }
        }
        Ok(None)
    }

    fn decode(&self, raw: &[u8]) -> Result<FvSet> {
        let decrypted;
        let b: &[u8] = if raw.get(..8) == Some(MAGIC_V2.as_slice()) {
            decrypted = decrypt_etm(&self.master_key, self.key.as_bytes(), raw)?;
            &decrypted
        } else {
            raw
        };
        let mut pos = 0usize;
        let u64_at = |pos: &mut usize| -> Result<u64> {
            let s = b.get(*pos..*pos + 8).context("truncated set")?;
            *pos += 8;
            Ok(u64::from_le_bytes(s.try_into().unwrap()))
        };
        ensure!(b.get(..8) == Some(MAGIC_V1.as_slice()), "not a Freivalds set");
        pos += 8;
        let kl = u64_at(&mut pos)? as usize;
        ensure!(b.get(pos..pos + kl) == Some(self.key.as_bytes()), "set of another kernel");
        pos += kl;
        let n = u64_at(&mut pos)? as usize;
        let mut set = FvSet::new();
        for _ in 0..n {
            let (layer, op, rl, vl) = (u64_at(&mut pos)?, u64_at(&mut pos)?, u64_at(&mut pos)? as usize, u64_at(&mut pos)? as usize);
            ensure!(rl.max(vl) <= 1 << 28, "implausible set size");
            let r = (0..rl).map(|_| u64_at(&mut pos)).collect::<Result<Vec<_>>>()?;
            let v = (0..vl).map(|_| u64_at(&mut pos)).collect::<Result<Vec<_>>>()?;
            set.insert((layer as usize, op as usize), (r, v));
        }
        ensure!(pos == b.len(), "trailing bytes");
        Ok(set)
    }
}

/// Overwrite a consumed set file with zeros before unlinking it (best effort: copy-on-write
/// filesystems and SSD wear levelling may keep old blocks; full-disk encryption is the real
/// protection for data at rest).
fn scrub(path: &Path) {
    if let Ok(len) = std::fs::metadata(path).map(|m| m.len()) {
        if let Ok(mut f) = std::fs::OpenOptions::new().write(true).open(path) {
            let zeros = vec![0u8; 1 << 20];
            let mut left = len;
            while left > 0 {
                let n = left.min(zeros.len() as u64) as usize;
                if f.write_all(&zeros[..n]).is_err() {
                    break;
                }
                left -= n as u64;
            }
            let _ = f.sync_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_only_pool_never_writes_sets_to_disk() {
        let root = std::env::temp_dir().join(format!("l0-fvpool-mem-{}-{}", std::process::id(), rand::random::<u64>()));
        let pool = Pool::open_with(&root, "sha256:aa|sha256:bb", false).unwrap();
        let mut set = FvSet::new();
        set.insert((0, 0), (vec![7], vec![8]));
        pool.put(&set).unwrap();
        assert_eq!(pool.count(), 1);
        assert_eq!(std::fs::read_dir(pool.dir.join("sets")).unwrap().count(), 0, "no set file");
        assert_eq!(pool.take().unwrap().unwrap(), set);
        assert!(pool.take().unwrap().is_none());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn sets_are_consumed_exactly_once_and_bound_to_their_kernel() {
        let root = std::env::temp_dir().join(format!("l0-fvpool-{}-{}", std::process::id(), rand::random::<u64>()));
        let pool = Pool::open(&root, "sha256:aa|sha256:bb").unwrap();
        let mut set = FvSet::new();
        set.insert((0, 1), (vec![1, 2, 3], vec![4, 5]));
        set.insert((3, 0), (vec![u64::MAX >> 3], vec![]));
        pool.put(&set).unwrap();
        pool.put(&set).unwrap();
        assert_eq!(pool.count(), 2);
        assert_eq!(pool.take().unwrap().unwrap(), set);
        assert_eq!(pool.take().unwrap().unwrap(), set);
        assert!(pool.take().unwrap().is_none(), "never handed out twice");
        // a set file of another kernel (moved into this pool) is refused and discarded
        let other = Pool::open(&root, "sha256:cc|sha256:dd").unwrap();
        other.put(&set).unwrap();
        for p in other.sets() {
            std::fs::rename(&p, pool.dir.join("sets").join(p.file_name().unwrap())).unwrap();
        }
        assert!(pool.take().unwrap().is_none());
        assert_eq!(pool.count(), 0);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(pool.dir.join("sets")).unwrap().permissions().mode() & 0o777, 0o700);
        }
        assert!(std::fs::read_to_string(pool.dir.join("CACHEDIR.TAG")).unwrap().starts_with("Signature: 8a477f597d28d172789f06886806bc55"));
        // metadata round-trips exactly (f64 norms included) and is bound to the key
        let m = Meta { key: "sha256:aa|sha256:bb".into(), wfrac: vec![vec![3]], row_fracs: vec![vec![Some(vec![1, -2])]], wbs: vec![vec![15]], deltas: vec![vec![None]], norms: vec![vec![0.1 + 0.2]], weight_fingerprints: Default::default() };
        pool.save_meta(&m).unwrap();
        let back = pool.load_meta().unwrap();
        assert_eq!(back.norms[0][0].to_bits(), m.norms[0][0].to_bits());
        assert!(other.load_meta().is_none());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn disk_pool_is_encrypted_at_rest_and_rejects_tampering() {
        let root = std::env::temp_dir().join(format!("l0-fvpool-enc-{}-{}", std::process::id(), rand::random::<u64>()));
        let pool = Pool::open(&root, "sha256:enc1|sha256:plan1").unwrap();
        let mut set = FvSet::new();
        let secret_sentinel = 0x1122_3344_5566_7788u64;
        set.insert((0, 0), (vec![secret_sentinel, 42], vec![99, 100]));
        pool.put(&set).unwrap();

        let files = pool.sets();
        assert_eq!(files.len(), 1);
        let raw = std::fs::read(&files[0]).unwrap();
        assert_eq!(&raw[..8], MAGIC_V2, "disk set must use encrypted L0FVSET2 format");
        assert!(
            !raw.windows(8).any(|w| w == secret_sentinel.to_le_bytes()),
            "secret challenge bytes must not appear in plaintext on disk"
        );

        // Tamper 1 bit in ciphertext: must fail authentication and be discarded
        let mut tampered = raw.clone();
        let last = tampered.len() - 1;
        tampered[last] ^= 0x01;
        std::fs::write(&files[0], &tampered).unwrap();
        assert!(pool.take().unwrap().is_none(), "tampered encrypted set must be rejected");
        assert_eq!(pool.count(), 0);

        // Fresh write round-trips cleanly
        pool.put(&set).unwrap();
        assert_eq!(pool.take().unwrap().unwrap(), set);
        std::fs::remove_dir_all(root).unwrap();
    }
}

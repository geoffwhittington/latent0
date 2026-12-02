//! Private transformation key: generation, storage and loading.
//!
//! The key is a 256-bit seed plus the transformation spec. All secret matrices
//! (residual basis change, per-layer gauge transforms) are derived from it
//! deterministically with ChaCha20. The key file is written with mode 0600 inside
//! a 0700 directory, and the seed is zeroized on drop.
//!
//! `key_id` is a random, NON-secret identifier used only to detect a mismatch
//! between a payload and a key. (It does make payloads from the same key linkable.)

use anyhow::{Context, Result, bail};
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};
use zeroize::{Zeroize, ZeroizeOnDrop};

const KEY_MAGIC: &[u8; 8] = b"L0KEY\x00\x00\x01";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
pub enum ResidualKind {
    /// Haar-random orthogonal change of basis of the residual stream.
    Orthogonal,
    /// Random signed permutation of the residual stream coordinates.
    SignedPermutation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransformSpec {
    pub residual: ResidualKind,
    /// Also apply internal gauge symmetries (MLP neuron permutation+scaling,
    /// V/O per-head invertible maps, RoPE-commuting Q/K pair rotations+scalings).
    pub inner_gauge: bool,
}

impl TransformSpec {
    pub fn id(&self) -> String {
        let r = match self.residual {
            ResidualKind::Orthogonal => "orthogonal-residual",
            ResidualKind::SignedPermutation => "signed-permutation-residual",
        };
        if self.inner_gauge {
            format!("{r}+inner-gauge")
        } else {
            r.to_string()
        }
    }
    pub fn from_id(s: &str) -> Result<Self> {
        let (r, g) = match s.strip_suffix("+inner-gauge") {
            Some(r) => (r, true),
            None => (s, false),
        };
        let residual = match r {
            "orthogonal-residual" => ResidualKind::Orthogonal,
            "signed-permutation-residual" => ResidualKind::SignedPermutation,
            _ => bail!("unknown transformation id {s:?}"),
        };
        Ok(Self { residual, inner_gauge: g })
    }
}

impl Default for TransformSpec {
    fn default() -> Self {
        Self { residual: ResidualKind::Orthogonal, inner_gauge: true }
    }
}

#[derive(Zeroize, ZeroizeOnDrop)]
pub struct PrivateKey {
    seed: [u8; 32],
    #[zeroize(skip)]
    pub key_id: [u8; 16],
    #[zeroize(skip)]
    pub spec: TransformSpec,
}

impl PrivateKey {
    pub fn generate(spec: TransformSpec) -> Self {
        let mut rng = rand::rng();
        let mut seed = [0u8; 32];
        let mut key_id = [0u8; 16];
        rng.fill_bytes(&mut seed);
        rng.fill_bytes(&mut key_id);
        Self { seed, key_id, spec }
    }

    /// Deterministic key for tests / reproducible research runs only.
    pub fn from_seed_for_research(seed: [u8; 32], spec: TransformSpec) -> Self {
        let mut key_id = [0u8; 16];
        key_id.copy_from_slice(&seed[16..]);
        key_id[0] ^= 0x5a;
        Self { seed, key_id, spec }
    }

    pub fn seed(&self) -> &[u8; 32] {
        &self.seed
    }

    pub fn key_id_hex(&self) -> String {
        hex(&self.key_id)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(dir) = path.parent() {
            if !dir.as_os_str().is_empty() {
                std::fs::create_dir_all(dir)?;
                set_mode(dir, 0o700);
            }
        }
        let mut buf = Vec::with_capacity(64);
        buf.extend_from_slice(KEY_MAGIC);
        buf.push(match self.spec.residual {
            ResidualKind::Orthogonal => 1,
            ResidualKind::SignedPermutation => 2,
        });
        buf.push(self.spec.inner_gauge as u8);
        buf.extend_from_slice(&self.seed);
        buf.extend_from_slice(&self.key_id);
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let tmp = path.with_extension("tmp");
        let _ = std::fs::remove_file(&tmp);
        let mut f = opts.open(&tmp).with_context(|| format!("creating {}", tmp.display()))?;
        f.write_all(&buf)?;
        f.sync_all()?;
        buf.zeroize();
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let mut buf = std::fs::read(path).with_context(|| format!("reading key {}", path.display()))?;
        let r = (|| {
            if buf.len() != 8 + 2 + 32 + 16 || &buf[..8] != KEY_MAGIC {
                bail!("not a Latent0 key file: {}", path.display());
            }
            let residual = match buf[8] {
                1 => ResidualKind::Orthogonal,
                2 => ResidualKind::SignedPermutation,
                _ => bail!("bad key file"),
            };
            let mut seed = [0u8; 32];
            seed.copy_from_slice(&buf[10..42]);
            let mut key_id = [0u8; 16];
            key_id.copy_from_slice(&buf[42..58]);
            Ok(Self { seed, key_id, spec: TransformSpec { residual, inner_gauge: buf[9] != 0 } })
        })();
        buf.zeroize();
        r
    }

    pub fn load_or_generate(path: &Path, spec: TransformSpec) -> Result<(Self, bool)> {
        if path.exists() {
            Ok((Self::load(path)?, false))
        } else {
            let k = Self::generate(spec);
            k.save(path)?;
            Ok((k, true))
        }
    }

    /// The deterministic stream every secret matrix is derived from.
    pub fn rng(&self) -> rand_chacha::ChaCha20Rng {
        use rand::SeedableRng;
        rand_chacha::ChaCha20Rng::from_seed(self.seed)
    }
}

pub fn default_key_path() -> PathBuf {
    std::env::var_os("LATENT0_KEY")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(".latent0/private.key"))
}

fn set_mode(_p: &Path, _mode: u32) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(_p, std::fs::Permissions::from_mode(_mode));
    }
}

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

pub fn unhex(s: &str) -> Result<Vec<u8>> {
    if s.len() % 2 != 0 {
        bail!("bad hex");
    }
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).map_err(Into::into))
        .collect()
}

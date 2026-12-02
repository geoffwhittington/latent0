//! Worker-side content-addressed shard cache, filled from the shard CDN.
//!
//! * Files are keyed by **shard digest** (`<dir>/sha256/<hex>`) and verified against the
//!   signed manifest's payload digest **every time they are used** (corrupt or truncated
//!   files are deleted and re-downloaded). A cached file's existence proves nothing about
//!   what the worker later executes — that is the verifier's job (Freivalds).
//! * Downloads stream in 1 MiB chunks into `<dir>/tmp/<hex>.part` (bounded memory),
//!   resume from an interrupted `.part`, are hash-checked, fsync'd and atomically renamed.
//! * LRU eviction (file mtime = last use) keeps the cache under `LATENT0_CACHE_MAX_BYTES`;
//!   shards needed by the current job are never evicted.
//! * Different model revisions have different digests, so they coexist and can never
//!   silently replace each other.
//!
//! The CDN is addressed by a base URL; in this prototype `file:///path` (or a plain
//! path). Transport integrity is NOT relied upon: everything is checked against digests
//! the coordinator signed.

use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use std::collections::HashSet;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const CHUNK: usize = 1 << 20;

#[derive(Debug, Default, Clone, Serialize, serde::Deserialize)]
pub struct FetchStats {
    pub hits: usize,
    pub misses: usize,
    pub bytes_downloaded: u64,
    pub bytes_resumed: u64,
    pub retries: usize,
    pub corrupt_detected: usize,
    pub evicted: usize,
    pub fetch_s: f64,
    pub verify_s: f64,
    /// shared store: shards another co-located process fetched while this one waited
    #[serde(default)]
    pub waited_for_peer: usize,
    /// loads whose file was unchanged since it was hashed (inode, length, ctime): not re-hashed
    #[serde(default)]
    pub verified_by_mark: usize,
}

impl FetchStats {
    pub fn merge_from(&mut self, other: &FetchStats) {
        self.hits += other.hits;
        self.misses += other.misses;
        self.bytes_downloaded += other.bytes_downloaded;
        self.bytes_resumed += other.bytes_resumed;
        self.retries += other.retries;
        self.corrupt_detected += other.corrupt_detected;
        self.evicted += other.evicted;
        self.verify_s += other.verify_s;
        self.waited_for_peer += other.waited_for_peer;
        self.verified_by_mark += other.verified_by_mark;
    }
}

pub struct Cache {
    pub dir: PathBuf,
    pub max_bytes: u64,
    /// several worker processes share this directory (per-process partial downloads)
    pub shared: bool,
    /// shards downloaded (hash-checked) but not yet made durable: marked only after one
    /// filesystem-wide sync (`commit_downloads`), never per file (fsync per 7 MB shard measured
    /// 13 MB/s on this machine vs ~2 GB/s without)
    pending: std::sync::Mutex<Vec<(String, String)>>,
    /// distinguishes partial downloads of several handles of one shared store in one process
    handle: u64,
    /// Approximate bytes currently cached on disk (avoids scanning thousands of files on every
    /// lazy MoE miss when well under `max_bytes`; refreshed on eviction).
    approx_bytes: std::sync::atomic::AtomicU64,
    /// Bytes reserved by in-flight concurrent downloads / `.p4x32` writes so parallel loader
    /// threads (`ensure_many`) never concurrently oversubscribe `max_bytes`.
    in_flight_bytes: std::sync::atomic::AtomicU64,
    /// Serializes disk LRU eviction scans across parallel loader threads.
    evict_lock: std::sync::Mutex<()>,
}

/// RAII reservation of disk-cache bytes held across a concurrent download or `.p4x32` write.
pub struct DiskReservation<'a> {
    cache: &'a Cache,
    bytes: u64,
}

impl Drop for DiskReservation<'_> {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.cache.sub_in_flight(self.bytes);
        }
    }
}

/// Flush dirty data and metadata of the filesystem holding `dir`: `syncfs(2)` on Linux,
/// `sync(2)` on macOS/BSD (where `syncfs` does not exist).
#[cfg(unix)]
fn sync_filesystem(dir: &Path) -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        let f = std::fs::File::open(dir)?;
        // SAFETY: a valid open file descriptor for the duration of the call
        let r = unsafe { libc::syncfs(f.as_raw_fd()) };
        ensure!(r == 0, "syncfs failed: {}", std::io::Error::last_os_error());
        Ok(())
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        let _ = std::fs::File::open(dir)?;
        // SAFETY: POSIX `sync(2)` takes no arguments and flushes dirty buffers on macOS/BSD.
        unsafe { libc::sync() };
        Ok(())
    }
}

fn hexd(d: &str) -> Result<String> {
    Ok(latent0_registry::hex(&latent0_registry::parse_digest(d)?))
}

fn cache_limit_bytes(value: Option<&str>) -> u64 {
    value
        .and_then(|value| value.parse().ok())
        .unwrap_or(2 * 1024 * 1024 * 1024)
}

/// Test hooks (worker env): corrupt / interrupt the first N downloads.
fn hook(name: &str) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
}
static CORRUPTED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static INTERRUPTED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

impl Cache {
    pub fn open(dir: impl Into<PathBuf>) -> Result<Self> {
        let limit = std::env::var("LATENT0_CACHE_MAX_BYTES").ok();
        Self::open_with_limit(dir, cache_limit_bytes(limit.as_deref()))
    }

    /// Open with an explicit size limit (in-process hosts carry their own configuration).
    pub fn open_with_limit(dir: impl Into<PathBuf>, max_bytes: u64) -> Result<Self> {
        let dir = dir.into();
        std::fs::create_dir_all(dir.join("sha256"))?;
        std::fs::create_dir_all(dir.join("tmp"))?;
        static HANDLES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let handle = HANDLES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let c = Self {
            dir,
            max_bytes,
            shared: false,
            pending: Default::default(),
            handle,
            approx_bytes: std::sync::atomic::AtomicU64::new(0),
            in_flight_bytes: std::sync::atomic::AtomicU64::new(0),
            evict_lock: std::sync::Mutex::new(()),
        };
        let initial = c.used_bytes();
        c.approx_bytes.store(initial, std::sync::atomic::Ordering::Relaxed);
        Ok(c)
    }

    fn sub_approx(&self, n: u64) {
        if n == 0 {
            return;
        }
        let mut cur = self.approx_bytes.load(std::sync::atomic::Ordering::Relaxed);
        loop {
            let next = cur.saturating_sub(n);
            match self.approx_bytes.compare_exchange_weak(
                cur,
                next,
                std::sync::atomic::Ordering::Relaxed,
                std::sync::atomic::Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(v) => cur = v,
            }
        }
    }

    fn sub_in_flight(&self, n: u64) {
        if n == 0 {
            return;
        }
        let mut cur = self.in_flight_bytes.load(std::sync::atomic::Ordering::Relaxed);
        loop {
            let next = cur.saturating_sub(n);
            match self.in_flight_bytes.compare_exchange_weak(
                cur,
                next,
                std::sync::atomic::Ordering::Relaxed,
                std::sync::atomic::Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(v) => cur = v,
            }
        }
    }

    /// A cache directory shared by several worker processes on one host (one machine is one
    /// trust domain). Shards are content-addressed and only ever installed by rename, so a
    /// mapped file never changes underneath a reader; partial downloads are per process.
    pub fn open_shared(dir: impl Into<PathBuf>) -> Result<Self> {
        let mut c = Self::open(dir)?;
        c.shared = true;
        Ok(c)
    }

    pub fn open_shared_with_limit(dir: impl Into<PathBuf>, max_bytes: u64) -> Result<Self> {
        let mut c = Self::open_with_limit(dir, max_bytes)?;
        c.shared = true;
        Ok(c)
    }

    fn handle_id(&self) -> u64 {
        self.handle
    }
    pub fn path(&self, d: &str) -> Result<PathBuf> {
        Ok(self.dir.join("sha256").join(hexd(d)?))
    }
    fn part(&self, d: &str) -> Result<PathBuf> {
        if self.shared {
            // per process AND per cache handle: several in-process hosts may share a store
            return Ok(self.dir.join("tmp").join(format!("{}.{}.{}.part", hexd(d)?, std::process::id(), self.handle_id())));
        }
        // several in-process hosts may open one cache: only the first handle of a process uses
        // the stable (resumable across restarts) name, the others get their own partial files
        if self.handle == 0 {
            return Ok(self.dir.join("tmp").join(format!("{}.part", hexd(d)?)));
        }
        Ok(self.dir.join("tmp").join(format!("{}.h{}.part", hexd(d)?, self.handle)))
    }

    /// As [`Cache::read_verified`], but memory-maps the shard read-only and verifies the digest
    /// over the mapped bytes. Processes mapping the same file share its page-cache pages, so
    /// co-located parties hold one copy of the (public) weights instead of one each.
    pub fn read_verified_mapped(
        &self,
        d: &str,
        len: u64,
        payload_digest: &str,
        st: &mut FetchStats,
    ) -> Result<Option<std::sync::Arc<memmap2::Mmap>>> {
        let p = self.path(d)?;
        let Ok(f) = std::fs::File::open(&p) else {
            return Ok(None);
        };
        let meta = f.metadata()?;
        if meta.len() != len {
            st.corrupt_detected += 1;
            drop(f);
            let _ = std::fs::remove_file(&p);
            let _ = std::fs::remove_file(self.mark_path(d)?);
            let _ = std::fs::remove_file(self.packed_path(d)?);
            let _ = std::fs::remove_file(self.packed_mark_path(d)?);
            return Ok(None);
        }
        // SAFETY: read-only private mapping of a content-addressed file that is only ever
        // replaced by rename (never written in place); its digest is checked below unless this
        // very inode was hashed before and has not changed since (see `mark`).
        let m = unsafe { memmap2::MmapOptions::new().map_copy_read_only(&f)? };
        if self.marked(d, &meta, payload_digest)? {
            st.verified_by_mark += 1;
        } else {
            let t = Instant::now();
            let ok = latent0_registry::verify_payload(payload_digest, &m);
            st.verify_s += t.elapsed().as_secs_f64();
            if !ok {
                st.corrupt_detected += 1;
                drop(m);
                drop(f);
                let _ = std::fs::remove_file(&p);
                let _ = std::fs::remove_file(self.mark_path(d)?);
                let _ = std::fs::remove_file(self.packed_path(d)?);
                let _ = std::fs::remove_file(self.packed_mark_path(d)?);
                return Ok(None);
            }
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if meta.permissions().mode() & 0o777 != 0o444 {
                let _ = std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o444));
            }
            let _ = f.set_modified(std::time::SystemTime::now()); // owner may futimens
            // record the file's identity AFTER our own chmod/touch, so the next load can trust it.
            // A record must never become durable before the bytes it vouches for. A file
            // hashed here without an existing record is flushed first (once per file).
            if std::fs::metadata(self.mark_path(d)?).is_err() {
                f.sync_all()?;
            }
            self.mark(d, &f.metadata()?, payload_digest);
        }
        #[cfg(not(unix))]
        let _ = std::fs::OpenOptions::new().write(true).open(&p)
            .and_then(|file| file.set_modified(std::time::SystemTime::now()));
        Ok(Some(std::sync::Arc::new(m)))
    }

    fn mark_path(&self, d: &str) -> Result<PathBuf> {
        Ok(self.dir.join("verified").join(hexd(d)?))
    }

    /// Path to the worker-local prepacked `Packed4x32` cache file for shard `d`.
    pub fn packed_path(&self, d: &str) -> Result<PathBuf> {
        Ok(self.dir.join("packed").join(format!("{}.p4x32", hexd(d)?)))
    }

    fn packed_mark_path(&self, d: &str) -> Result<PathBuf> {
        Ok(self.dir.join("verified_packed").join(hexd(d)?))
    }

    /// Best-effort free disk space check (`statvfs`) so writing optional `.p4x32` prepacked files
    /// never risks filling the host filesystem (`>= 2 GiB` free headroom required).
    #[cfg(unix)]
    fn has_packed_disk_headroom(&self, need_bytes: u64) -> bool {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        let Ok(cpath) = CString::new(self.dir.as_os_str().as_bytes()) else {
            return true;
        };
        let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::statvfs(cpath.as_ptr(), &mut st) };
        if rc != 0 {
            return true;
        }
        let avail = (st.f_bavail as u64).saturating_mul(st.f_frsize as u64);
        avail >= need_bytes.saturating_add(2 * 1024 * 1024 * 1024)
    }

    #[cfg(not(unix))]
    fn has_packed_disk_headroom(&self, _need_bytes: u64) -> bool {
        true
    }

    /// Non-blocking OS page-cache readahead hint (`posix_fadvise(POSIX_FADV_WILLNEED)`) for bounded
    /// cross-layer expert prefetch. Zero worker RSS increase and zero eviction pressure.
    #[cfg(target_os = "linux")]
    pub fn advise_willneed_packed(&self, d: &str) {
        use std::os::unix::io::AsRawFd;
        let path = self
            .packed_path(d)
            .ok()
            .filter(|p| p.is_file())
            .or_else(|| self.path(d).ok().filter(|p| p.is_file()));
        let Some(p) = path else { return };
        if let Ok(f) = std::fs::File::open(&p) {
            // SAFETY: valid file descriptor; `offset=0, len=0` advises the entire file.
            unsafe {
                let _ = libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_WILLNEED);
            }
        }
    }

    #[cfg(not(target_os = "linux"))]
    pub fn advise_willneed_packed(&self, _d: &str) {}

    /// Remove any prepacked `.p4x32` cache file and its mark for shard `d`.
    pub fn remove_packed(&self, d: &str) {
        if let Ok(pp) = self.packed_path(d) {
            let len = std::fs::metadata(&pp).map(|m| m.len()).unwrap_or(0);
            if std::fs::remove_file(pp).is_ok() {
                self.sub_approx(len);
            }
        }
        if let Ok(pm) = self.packed_mark_path(d) {
            let _ = std::fs::remove_file(pm);
        }
    }

    /// Remove the raw `<sha256>/<hex>` shard file and its verified mark once compacted to `.p4x32`.
    pub fn remove_raw(&self, d: &str) {
        if let Ok(rp) = self.path(d) {
            let len = std::fs::metadata(&rp).map(|m| m.len()).unwrap_or(0);
            if std::fs::remove_file(rp).is_ok() {
                self.sub_approx(len);
            }
        }
        if let Ok(rm) = self.mark_path(d) {
            let _ = std::fs::remove_file(rm);
        }
    }

    /// Drop OS page-cache pages for shard `d` (both raw and `.p4x32`) via `POSIX_FADV_DONTNEED`.
    /// Intended for cold-disk reload benchmarks.
    #[cfg(target_os = "linux")]
    pub fn advise_dontneed(&self, d: &str) {
        use std::os::unix::io::AsRawFd;
        for p in [self.packed_path(d).ok(), self.path(d).ok()].into_iter().flatten() {
            if let Ok(f) = std::fs::File::open(&p) {
                unsafe {
                    let _ = libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
                }
            }
        }
    }

    #[cfg(not(target_os = "linux"))]
    pub fn advise_dontneed(&self, _d: &str) {}

    /// Open a verified, read-only memory-mapped `.p4x32` prepacked shard file if present and valid.
    /// Cryptographically bound to `payload_digest` (and body BLAKE3 digest) via header + inode/ctime
    /// mark; any corrupt/truncated/mismatched file is deleted cleanly so the caller rebuilds it from
    /// the signed raw shard.
    pub fn open_packed_mapped(
        &self,
        d: &str,
        payload_digest: &str,
        n_regions: usize,
        st: &mut FetchStats,
    ) -> Result<Option<std::sync::Arc<memmap2::Mmap>>> {
        let p = self.packed_path(d)?;
        let Ok(f) = std::fs::File::open(&p) else {
            return Ok(None);
        };
        let meta = f.metadata()?;
        if meta.len() < 128 {
            let _ = std::fs::remove_file(&p);
            let _ = std::fs::remove_file(self.packed_mark_path(d)?);
            return Ok(None);
        }
        // SAFETY: read-only private mapping of a content-addressed `.p4x32` file that is only ever
        // installed by atomic rename, never modified in place.
        let m = unsafe { memmap2::MmapOptions::new().map_copy_read_only(&f)? };
        let expect_raw = latent0_registry::payload_digest(payload_digest.as_bytes());
        let expect_raw_hex = expect_raw.trim_start_matches("blake3:");
        let header_ok = &m[0..8] == b"L0P4X32\x01"
            && u32::from_le_bytes(m[8..12].try_into().unwrap()) as usize == n_regions
            && std::str::from_utf8(&m[16..80]).ok() == Some(expect_raw_hex);
        if !header_ok {
            st.corrupt_detected += 1;
            drop(m);
            drop(f);
            let _ = std::fs::remove_file(&p);
            let _ = std::fs::remove_file(self.packed_mark_path(d)?);
            return Ok(None);
        }
        let body_dig_str = std::str::from_utf8(&m[80..128]).unwrap_or("").trim_end_matches('\0');
        let mark_key = format!("p4x32:{payload_digest}:{body_dig_str}");
        let is_marked = {
            #[cfg(unix)]
            {
                std::env::var_os("LATENT0_REHASH").is_none()
                    && std::fs::read_to_string(self.packed_mark_path(d)?)
                        .is_ok_and(|mk| mk == Self::identity(&meta, &mark_key))
            }
            #[cfg(not(unix))]
            {
                false
            }
        };
        if is_marked {
            st.verified_by_mark += 1;
        } else {
            let t = Instant::now();
            let got = latent0_registry::payload_digest(&m[128..]);
            let got_prefix = &got.trim_start_matches("blake3:")[..48];
            st.verify_s += t.elapsed().as_secs_f64();
            if got_prefix != body_dig_str {
                st.corrupt_detected += 1;
                drop(m);
                drop(f);
                let _ = std::fs::remove_file(&p);
                let _ = std::fs::remove_file(self.packed_mark_path(d)?);
                return Ok(None);
            }
            #[cfg(unix)]
            {
                let _ = std::fs::create_dir_all(self.dir.join("verified_packed"));
                let mp = self.packed_mark_path(d)?;
                let tmp = mp.with_extension(format!("{}.tmp", std::process::id()));
                if std::fs::write(&tmp, Self::identity(&meta, &mark_key)).is_ok() {
                    let _ = std::fs::rename(&tmp, &mp);
                }
            }
        }
        #[cfg(target_os = "linux")]
        {
            // Trigger kernel sequential readahead across the prepacked 64-byte cache-line panels.
            unsafe {
                let _ = libc::madvise(m.as_ptr() as *mut libc::c_void, m.len(), libc::MADV_WILLNEED);
            }
        }
        Ok(Some(std::sync::Arc::new(m)))
    }

    /// Atomically persist a prepacked `.p4x32` shard file bound to `payload_digest`.
    /// Enforces both `self.max_bytes` (via `evict_and_reserve`) and >= 2 GiB host free space so
    /// optional prepacking never oversubscribes the configured cache budget or causes ENOSPC.
    pub fn write_packed_atomic(
        &self,
        d: &str,
        payload_digest: &str,
        n_regions: usize,
        body: &[u8],
    ) -> Result<bool> {
        let empty = HashSet::new();
        let mut st = FetchStats::default();
        self.write_packed_atomic_budgeted(d, payload_digest, n_regions, body, &empty, &mut st)
    }

    /// Like [`Cache::write_packed_atomic`], while protecting `keep` from LRU eviction and
    /// recording eviction counts into `st`.
    pub fn write_packed_atomic_budgeted(
        &self,
        d: &str,
        payload_digest: &str,
        n_regions: usize,
        body: &[u8],
        keep: &HashSet<String>,
        st: &mut FetchStats,
    ) -> Result<bool> {
        let total_len = 128u64.saturating_add(body.len() as u64);
        if !self.has_packed_disk_headroom(total_len) {
            return Ok(false);
        }
        let p = self.packed_path(d)?;
        if p.is_file() {
            return Ok(true);
        }
        // Strictly enforce `self.max_bytes` BEFORE writing the `.p4x32` file (including during
        // raw->`.p4x32` compaction and parallel `ensure_many` writes). If the cache budget cannot
        // hold this `.p4x32` alongside protected shards, skip persisting `.p4x32` rather than
        // exceeding `max_bytes`.
        let _reservation = if !self.shared {
            match self.evict_and_reserve(total_len, keep, st) {
                Ok(r) => Some(r),
                Err(_) => return Ok(false),
            }
        } else {
            None
        };
        std::fs::create_dir_all(self.dir.join("packed"))?;
        let mut hdr = [0u8; 128];
        hdr[0..8].copy_from_slice(b"L0P4X32\x01");
        hdr[8..12].copy_from_slice(&(n_regions as u32).to_le_bytes());
        let raw_hash = latent0_registry::payload_digest(payload_digest.as_bytes());
        let raw_hex = raw_hash.trim_start_matches("blake3:").as_bytes();
        hdr[16..80].copy_from_slice(&raw_hex[..64]);
        let body_hash = latent0_registry::payload_digest(body);
        let body_prefix = &body_hash.trim_start_matches("blake3:")[..48];
        hdr[80..128].copy_from_slice(body_prefix.as_bytes());

        static PACKED_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = PACKED_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp = self.dir.join("tmp").join(format!(
            "{}.{}.{}.{}.p4x32.tmp",
            hexd(d)?,
            std::process::id(),
            self.handle_id(),
            seq
        ));
        {
            let mut f = std::fs::File::create(&tmp)?;
            f.write_all(&hdr)?;
            f.write_all(body)?;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o444));
        }
        let _ev_commit = self.evict_lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Err(e) = std::fs::rename(&tmp, &p) {
            drop(_ev_commit);
            let _ = std::fs::remove_file(&tmp);
            return Err(e.into());
        }
        self.approx_bytes
            .fetch_add(total_len, std::sync::atomic::Ordering::Relaxed);
        drop(_reservation);
        drop(_ev_commit);
        #[cfg(unix)]
        if let Ok(meta) = std::fs::metadata(&p) {
            let _ = std::fs::create_dir_all(self.dir.join("verified_packed"));
            let mp = self.packed_mark_path(d)?;
            let mark_key = format!("p4x32:{payload_digest}:{body_prefix}");
            let mtmp = mp.with_extension(format!("{}.{}.tmp", std::process::id(), seq));
            if std::fs::write(&mtmp, Self::identity(&meta, &mark_key)).is_ok() {
                let _ = std::fs::rename(&mtmp, &mp);
            }
        }
        Ok(true)
    }

    /// Identity of a hashed file: inode, length and ctime (nanoseconds). ctime cannot be set by
    /// an unprivileged process and changes on every write, truncation, chmod or rename-over,
    /// so an unchanged identity means unchanged bytes. `LATENT0_REHASH=1` ignores marks.
    #[cfg(unix)]
    fn identity(meta: &std::fs::Metadata, payload_digest: &str) -> String {
        use std::os::unix::fs::MetadataExt;
        format!("{} {} {} {} {payload_digest}", meta.ino(), meta.len(), meta.ctime(), meta.ctime_nsec())
    }

    #[cfg(unix)]
    fn marked(&self, d: &str, meta: &std::fs::Metadata, payload_digest: &str) -> Result<bool> {
        if std::env::var_os("LATENT0_REHASH").is_some() {
            return Ok(false);
        }
        Ok(std::fs::read_to_string(self.mark_path(d)?).is_ok_and(|m| m == Self::identity(meta, payload_digest)))
    }

    // Without inode and ctime, verify the digest on every map.
    #[cfg(not(unix))]
    fn marked(&self, _: &str, _: &std::fs::Metadata, _: &str) -> Result<bool> {
        Ok(false)
    }

    #[cfg(unix)]
    fn mark(&self, d: &str, meta: &std::fs::Metadata, payload_digest: &str) {
        let Ok(path) = self.mark_path(d) else { return };
        let _ = std::fs::create_dir_all(self.dir.join("verified"));
        let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
        if std::fs::write(&tmp, Self::identity(meta, payload_digest)).is_ok() {
            let _ = std::fs::rename(&tmp, &path);
        }
    }

    /// Read a cached shard, verifying length and payload digest. A bad file is deleted.
    pub fn read_verified(
        &self,
        d: &str,
        len: u64,
        payload_digest: &str,
        st: &mut FetchStats,
    ) -> Result<Option<Vec<u8>>> {
        let p = self.path(d)?;
        let Ok(b) = std::fs::read(&p) else {
            return Ok(None);
        };
        let t = Instant::now();
        let ok = b.len() as u64 == len && latent0_registry::verify_payload(payload_digest, &b);
        st.verify_s += t.elapsed().as_secs_f64();
        if !ok {
            st.corrupt_detected += 1;
            let _ = std::fs::remove_file(&p);
            return Ok(None);
        }
        let _ = std::fs::File::options()
            .write(true)
            .open(&p)
            .and_then(|f| f.set_modified(std::time::SystemTime::now()));
        Ok(Some(b))
    }

    /// Is a cached copy present (either raw `<sha256>/<hex>` of exact length `len`, OR a
    /// prepacked `<packed>/<hex>.p4x32` file)? Full cryptographic digest verification happens
    /// when the file is mapped/loaded. Corrupt raw files of wrong length are removed.
    pub fn has_file(&self, d: &str, len: u64, st: &mut FetchStats) -> Result<bool> {
        let p = self.path(d)?;
        match std::fs::metadata(&p) {
            Ok(m) if m.is_file() && m.len() == len => return Ok(true),
            Ok(_) => {
                st.corrupt_detected += 1;
                let _ = std::fs::remove_file(&p);
            }
            Err(_) => {}
        }
        let pp = self.packed_path(d)?;
        if let Ok(m) = std::fs::metadata(&pp) {
            if m.is_file() && m.len() >= 128 {
                return Ok(true);
            }
            let _ = std::fs::remove_file(&pp);
        }
        Ok(false)
    }

    pub fn has_verified(
        &self,
        d: &str,
        len: u64,
        payload_digest: &str,
        st: &mut FetchStats,
    ) -> Result<bool> {
        Ok(self.read_verified(d, len, payload_digest, st)?.is_some())
    }

    pub fn inventory(&self) -> Vec<(String, u64)> {
        let mut map: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
        if let Ok(rd) = std::fs::read_dir(self.dir.join("sha256")) {
            for e in rd.flatten() {
                if let (Some(n), Ok(m)) = (e.file_name().to_str().map(String::from), e.metadata()) {
                    *map.entry(format!("sha256:{n}")).or_insert(0) += m.len();
                }
            }
        }
        if let Ok(rd) = std::fs::read_dir(self.dir.join("packed")) {
            for e in rd.flatten() {
                if let (Some(n), Ok(m)) = (e.file_name().to_str().map(String::from), e.metadata()) {
                    if let Some(hex) = n.strip_suffix(".p4x32") {
                        *map.entry(format!("sha256:{hex}")).or_insert(0) += m.len();
                    }
                }
            }
        }
        map.into_iter().collect()
    }

    pub fn used_bytes(&self) -> u64 {
        self.inventory().iter().map(|x| x.1).sum()
    }

    /// LRU eviction until `incoming` more bytes fit; never evicts `keep`.
    /// Accounts for both raw `<sha256>/<hex>` and prepacked `<packed>/<hex>.p4x32` files plus
    /// any bytes reserved by concurrent in-flight writers.
    pub fn evict_for(
        &self,
        incoming: u64,
        keep: &HashSet<String>,
        st: &mut FetchStats,
    ) -> Result<()> {
        let _ = self.evict_and_reserve_inner(incoming, keep, st, false)?;
        Ok(())
    }

    /// Like [`Cache::evict_for`], and atomically reserves `incoming` bytes in `in_flight_bytes`
    /// while holding `evict_lock` so parallel writers (`ensure_many`) cannot concurrently
    /// oversubscribe `max_bytes`. The reservation releases automatically when dropped.
    pub fn evict_and_reserve<'a>(
        &'a self,
        incoming: u64,
        keep: &HashSet<String>,
        st: &mut FetchStats,
    ) -> Result<DiskReservation<'a>> {
        self.evict_and_reserve_inner(incoming, keep, st, true)
    }

    fn evict_and_reserve_inner<'a>(
        &'a self,
        incoming: u64,
        keep: &HashSet<String>,
        st: &mut FetchStats,
        reserve: bool,
    ) -> Result<DiskReservation<'a>> {
        if self.max_bytes == u64::MAX {
            return Ok(DiskReservation { cache: self, bytes: 0 });
        }
        let _ev_guard = self.evict_lock.lock().unwrap_or_else(|e| e.into_inner());
        let in_flight = self.in_flight_bytes.load(std::sync::atomic::Ordering::Relaxed);
        let approx = self.approx_bytes.load(std::sync::atomic::Ordering::Relaxed);
        if approx.saturating_add(in_flight).saturating_add(incoming) <= self.max_bytes {
            if reserve && incoming > 0 {
                self.in_flight_bytes
                    .fetch_add(incoming, std::sync::atomic::Ordering::Relaxed);
            }
            return Ok(DiskReservation {
                cache: self,
                bytes: if reserve { incoming } else { 0 },
            });
        }
        let mut by_dig: std::collections::HashMap<String, (std::time::SystemTime, u64)> =
            std::collections::HashMap::new();
        if let Ok(rd) = std::fs::read_dir(self.dir.join("sha256")) {
            for e in rd.flatten() {
                let Ok(m) = e.metadata() else { continue };
                let Ok(mt) = m.modified() else { continue };
                let d = format!("sha256:{}", e.file_name().to_string_lossy());
                let entry = by_dig.entry(d).or_insert((mt, 0));
                if mt > entry.0 {
                    entry.0 = mt;
                }
                entry.1 += m.len();
            }
        }
        if let Ok(rd) = std::fs::read_dir(self.dir.join("packed")) {
            for e in rd.flatten() {
                let Ok(m) = e.metadata() else { continue };
                let Ok(mt) = m.modified() else { continue };
                let fname = e.file_name().to_string_lossy().into_owned();
                let Some(hex) = fname.strip_suffix(".p4x32") else { continue };
                let d = format!("sha256:{hex}");
                let entry = by_dig.entry(d).or_insert((mt, 0));
                if mt > entry.0 {
                    entry.0 = mt;
                }
                entry.1 += m.len();
            }
        }
        let mut files: Vec<(std::time::SystemTime, u64, String)> = by_dig
            .into_iter()
            .map(|(d, (mt, len))| (mt, len, d))
            .collect();
        files.sort();
        let mut used: u64 = files.iter().map(|f| f.1).sum();
        let needed_total = in_flight.saturating_add(incoming);
        // Evict down to 90% of budget (hysteresis) when triggered so the next ~10% of lazy misses
        // hit the O(1) fast path without re-scanning the directory every single shard!
        let target_limit = if used.saturating_add(needed_total) > self.max_bytes {
            self.max_bytes.saturating_sub(self.max_bytes / 10)
        } else {
            self.max_bytes
        };
        let recent = std::time::SystemTime::now() - std::time::Duration::from_secs(3600);
        for (mtime, len, d) in files {
            if used.saturating_add(needed_total) <= target_limit {
                break;
            }
            if keep.contains(&d) || (self.shared && mtime > recent) {
                continue;
            }
            self.remove_raw(&d);
            self.remove_packed(&d);
            used = used.saturating_sub(len);
            st.evicted += 1;
        }
        self.approx_bytes.store(used, std::sync::atomic::Ordering::Relaxed);
        if self.shared && used.saturating_add(needed_total) > self.max_bytes {
            eprintln!(
                "shared shard store over its limit ({} + {} > {} bytes): shards in use are kept",
                used, needed_total, self.max_bytes
            );
            return Ok(DiskReservation { cache: self, bytes: 0 });
        }
        ensure!(
            used.saturating_add(needed_total) <= self.max_bytes,
            "cache limit {} B too small for the assigned piece",
            self.max_bytes
        );
        if reserve && incoming > 0 {
            self.in_flight_bytes
                .fetch_add(incoming, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(DiskReservation {
            cache: self,
            bytes: if reserve { incoming } else { 0 },
        })
    }

    /// Stream a single shard directly into RAM over pooled HTTP (or local `file://`), verifying
    /// exact length and signed `payload_digest` in-flight without writing a redundant raw file to
    /// disk. Used by lazy MoE expert fetching so cold experts go straight to compact `.p4x32`.
    pub fn fetch_verified_bytes(
        &self,
        cdn: &str,
        d: &str,
        len: u64,
        payload_digest: &str,
        st: &mut FetchStats,
    ) -> Result<Vec<u8>> {
        let is_http = cdn.starts_with("http://") || cdn.starts_with("https://");
        let max_attempts = if is_http { 5 } else { 3 };
        let mut last = None;
        for attempt in 0..max_attempts {
            if attempt > 0 {
                st.retries += 1;
                if is_http {
                    std::thread::sleep(std::time::Duration::from_millis(250 * (attempt as u64)));
                }
            }
            let t = Instant::now();
            let res: Result<Vec<u8>> = (|| {
                let mut reader: Box<dyn Read> = if is_http {
                    static STREAM_AGENT: std::sync::OnceLock<ureq::Agent> =
                        std::sync::OnceLock::new();
                    let agent = STREAM_AGENT.get_or_init(|| {
                        ureq::AgentBuilder::new()
                            .timeout_connect(std::time::Duration::from_secs(15))
                            .timeout_read(std::time::Duration::from_secs(30))
                            .timeout_write(std::time::Duration::from_secs(15))
                            .max_idle_connections_per_host(32)
                            .build()
                    });
                    let url = format!("{}/shards/{}", cdn.trim_end_matches('/'), hexd(d)?);
                    let fresh_agent;
                    let req_agent = if attempt > 0 {
                        fresh_agent = ureq::AgentBuilder::new()
                            .timeout_connect(std::time::Duration::from_secs(15))
                            .timeout_read(std::time::Duration::from_secs(30))
                            .timeout_write(std::time::Duration::from_secs(15))
                            .build();
                        &fresh_agent
                    } else {
                        agent
                    };
                    let mut req = req_agent.get(&url);
                    if let Ok(tok) = std::env::var("LATENT0_CDN_TOKEN") {
                        let tok = tok.trim();
                        if !tok.is_empty() {
                            req = req.set("Authorization", &format!("Bearer {tok}"));
                        }
                    }
                    let resp = req
                        .call()
                        .map_err(|e| anyhow::anyhow!("CDN HTTP fetch failed for {d}: {e}"))?;
                    Box::new(resp.into_reader())
                } else {
                    let base = cdn.strip_prefix("file://").unwrap_or(cdn);
                    let src = Path::new(base).join("shards").join(hexd(d)?);
                    let f = std::fs::File::open(&src)
                        .with_context(|| format!("shard {d} is not available on the CDN"))?;
                    Box::new(f)
                };
                let mut out = Vec::with_capacity(len as usize);
                let mut h = latent0_registry::PayloadHasher::for_digest(payload_digest);
                let mut chunk = vec![0u8; CHUNK.min((len as usize).max(4096))];
                let mut pos = 0u64;
                while pos < len {
                    let want = ((len - pos) as usize).min(chunk.len());
                    let k = reader.read(&mut chunk[..want])?;
                    if k == 0 {
                        bail!("CDN copy of {d} is truncated ({pos}/{len})");
                    }
                    h.update(&chunk[..k]);
                    out.extend_from_slice(&chunk[..k]);
                    pos += k as u64;
                    st.bytes_downloaded += k as u64;
                }
                st.fetch_s += t.elapsed().as_secs_f64();
                if h.finish().as_deref() != Some(payload_digest) {
                    st.corrupt_detected += 1;
                    bail!("streamed shard {d} does not match the signed digest");
                }
                Ok(out)
            })();
            match res {
                Ok(b) => return Ok(b),
                Err(e) => last = Some(e),
            }
        }
        Err(last.unwrap()).with_context(|| {
            format!("shard {d} could not be streamed and verified after {max_attempts} attempts")
        })
    }

    /// Download one shard from the CDN into the cache (resumable, hash-checked, atomic),
    /// retrying up to 3 times. `d` = shard digest (file name), `payload_digest` = SHA-256
    /// of the bytes.
    /// Fetch (if absent) and memory-map a coordinator-signed client blob (such as the raw BF16
    /// `embed_tokens` table for DPF-PIR) from `{cdn}/clients/{hex}`, strictly verifying its
    /// exact SHA-256 digest before installing and mapping read-only.
    pub fn open_verified_client_blob_mapped(
        &self,
        cdn: &str,
        sha256_digest: &str,
        expected_len: u64,
    ) -> Result<memmap2::Mmap> {
        let h = hexd(sha256_digest)?;
        let dir = self.dir.join("clients");
        std::fs::create_dir_all(&dir)?;
        let dst = dir.join(&h);
        if !dst.is_file() || std::fs::metadata(&dst).map(|m| m.len() != expected_len).unwrap_or(true) {
            let tmp = self.dir.join("tmp").join(format!("client-{h}.{}.{}.tmp", std::process::id(), self.handle));
            if let Some(p) = tmp.parent() {
                std::fs::create_dir_all(p)?;
            }
            if cdn.starts_with("http://") || cdn.starts_with("https://") {
                let url = format!("{}/clients/{h}", cdn.trim_end_matches('/'));
                let resp = ureq::get(&url).call().with_context(|| format!("fetch client blob {url}"))?;
                let mut reader = resp.into_reader();
                let mut out = std::fs::File::create(&tmp)?;
                std::io::copy(&mut reader, &mut out)?;
                out.flush()?;
            } else {
                let base = cdn.strip_prefix("file://").unwrap_or(cdn);
                let src = PathBuf::from(base).join("clients").join(&h);
                ensure!(src.is_file(), "client blob missing in local CDN: {}", src.display());
                if std::fs::hard_link(&src, &tmp).is_err() {
                    std::fs::copy(&src, &tmp)?;
                }
            }
            let got_len = std::fs::metadata(&tmp)?.len();
            ensure!(got_len == expected_len, "client blob {h} length mismatch: got {got_len}, expected {expected_len}");
            // Verify exact SHA-256 over the downloaded bytes before atomic install
            {
                use sha2::{Digest, Sha256};
                let mut f = std::fs::File::open(&tmp)?;
                let mut hasher = Sha256::new();
                let mut buf = vec![0u8; 1 << 20];
                loop {
                    let n = f.read(&mut buf)?;
                    if n == 0 {
                        break;
                    }
                    hasher.update(&buf[..n]);
                }
                let got = format!("sha256:{}", latent0_registry::hex(&hasher.finalize()));
                if got != sha256_digest {
                    let _ = std::fs::remove_file(&tmp);
                    bail!("client blob {h} failed SHA-256 verification: got {got}, expected {sha256_digest}");
                }
            }
            std::fs::rename(&tmp, &dst)?;
        }
        let f = std::fs::File::open(&dst)?;
        // SAFETY: content-addressed file installed atomically by rename, mapped read-only.
        let m = unsafe { memmap2::MmapOptions::new().map(&f)? };
        ensure!(m.len() as u64 == expected_len, "mapped client blob length mismatch");
        Ok(m)
    }

    pub fn fetch(
        &self,
        cdn: &str,
        d: &str,
        len: u64,
        payload_digest: &str,
        st: &mut FetchStats,
    ) -> Result<()> {
        // Fast path: never redownload a shard that is already cached locally (either raw or
        // compacted `.p4x32`).
        if self.has_file(d, len, st)? {
            return Ok(());
        }
        // shared store: one process fetches a shard while the others wait for it, instead of
        // every co-located worker copying (and hashing, fsyncing) the same bytes at once
        let _guard = if self.shared {
            let dir = self.dir.join("locks");
            std::fs::create_dir_all(&dir)?;
            let lock = std::fs::OpenOptions::new()
                .create(true)
                .truncate(false)
                .write(true)
                .open(dir.join(hexd(d)?))?;
            lock.lock()?;
            // another process installed (or compacted) it meanwhile (installs are rename-after-
            // digest-check; the caller still verifies the digest when it maps the file)
            if self.has_file(d, len, st)? {
                st.waited_for_peer += 1;
                return Ok(());
            }
            Some(lock)
        } else {
            None
        };
        let mut last = None;
        let max_attempts = if cdn.starts_with("http://") || cdn.starts_with("https://") { 5 } else { 3 };
        for attempt in 0..max_attempts {
            if attempt > 0 {
                st.retries += 1;
                if cdn.starts_with("http://") || cdn.starts_with("https://") {
                    std::thread::sleep(std::time::Duration::from_millis(250 * (attempt as u64)));
                }
            }
            match self.fetch_once(cdn, d, len, payload_digest, st, attempt > 0) {
                Ok(()) => return Ok(()),
                Err(e) => last = Some(e),
            }
        }
        Err(last.unwrap()).with_context(|| {
            format!("shard {d} could not be fetched and verified after {max_attempts} attempts")
        })
    }

    fn fetch_once(
        &self,
        cdn: &str,
        d: &str,
        len: u64,
        payload_digest: &str,
        st: &mut FetchStats,
        fresh_conn: bool,
    ) -> Result<()> {
        let t = Instant::now();
        let part = self.part(d)?;
        if let Some(r) = self.try_hardlink(cdn, d, len, payload_digest, &part, st, t)? {
            return Ok(r);
        }
        // resume: re-hash what is already on disk
        let mut h = latent0_registry::PayloadHasher::for_digest(payload_digest);
        let mut have = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        if have > len {
            std::fs::remove_file(&part)?;
            have = 0;
        }
        if have > 0 {
            let mut f = std::fs::File::open(&part)?;
            let mut buf = vec![0u8; CHUNK];
            let mut left = have;
            while left > 0 {
                let k = f.read(&mut buf[..(left as usize).min(CHUNK)])?;
                ensure!(k > 0, "short .part");
                h.update(&buf[..k]);
                left -= k as u64;
            }
            st.bytes_resumed += have;
        }
        let mut input: Box<dyn Read> = if cdn.starts_with("http://") || cdn.starts_with("https://") {
            static AGENT: std::sync::OnceLock<ureq::Agent> = std::sync::OnceLock::new();
            let agent = AGENT.get_or_init(|| {
                ureq::AgentBuilder::new()
                    .timeout_connect(std::time::Duration::from_secs(15))
                    .timeout_read(std::time::Duration::from_secs(30))
                    .timeout_write(std::time::Duration::from_secs(15))
                    .max_idle_connections_per_host(32)
                    .build()
            });
            let url = format!("{}/shards/{}", cdn.trim_end_matches('/'), hexd(d)?);
            let fresh_agent;
            let req_agent = if fresh_conn {
                fresh_agent = ureq::AgentBuilder::new()
                    .timeout_connect(std::time::Duration::from_secs(15))
                    .timeout_read(std::time::Duration::from_secs(30))
                    .timeout_write(std::time::Duration::from_secs(15))
                    .build();
                &fresh_agent
            } else {
                agent
            };
            let mut req = req_agent.get(&url);
            if have > 0 {
                req = req.set("Range", &format!("bytes={have}-"));
            }
            if let Ok(tok) = std::env::var("LATENT0_CDN_TOKEN") {
                let tok = tok.trim();
                if !tok.is_empty() {
                    req = req.set("Authorization", &format!("Bearer {tok}"));
                }
            }
            let resp = req
                .call()
                .map_err(|e| anyhow::anyhow!("CDN HTTP fetch failed for {d}: {e}"))?;
            if have > 0 && resp.status() == 200 {
                // Origin ignored Range; restart cleanly from byte 0.
                let _ = std::fs::remove_file(&part);
                have = 0;
                h = latent0_registry::PayloadHasher::for_digest(payload_digest);
                st.bytes_resumed = 0;
            }
            Box::new(resp.into_reader())
        } else {
            let base = cdn.strip_prefix("file://").unwrap_or(cdn);
            let src = Path::new(base).join("shards").join(hexd(d)?);
            let mut f = std::fs::File::open(&src)
                .with_context(|| format!("shard {d} is not available on the CDN"))?;
            f.seek(SeekFrom::Start(have))?;
            Box::new(f)
        };
        let mut out = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&part)?;
        let corrupt = CORRUPTED.load(std::sync::atomic::Ordering::SeqCst)
            < hook("LATENT0_TEST_CORRUPT_FETCH");
        let interrupt = INTERRUPTED.load(std::sync::atomic::Ordering::SeqCst)
            < hook("LATENT0_TEST_INTERRUPT_FETCH");
        let mbps: f64 = std::env::var("LATENT0_SIM_CDN_MBPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0);
        let mut buf = vec![0u8; CHUNK];
        let mut pos = have;
        let mut first = true;
        while pos < len {
            let k = input.read(&mut buf[..((len - pos) as usize).min(CHUNK)])?;
            if k == 0 {
                bail!("CDN copy of {d} is truncated");
            }
            if corrupt && first {
                buf[k / 2] ^= 0x40; // in-transit corruption (test hook)
                CORRUPTED.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
            first = false;
            out.write_all(&buf[..k])?;
            h.update(&buf[..k]);
            pos += k as u64;
            st.bytes_downloaded += k as u64;
            if mbps > 0.0 {
                std::thread::sleep(std::time::Duration::from_secs_f64(
                    k as f64 * 8.0 / (mbps * 1e6),
                ));
            }
            if interrupt && pos >= len / 2 && pos < len {
                out.sync_all()?;
                INTERRUPTED.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                st.fetch_s += t.elapsed().as_secs_f64();
                bail!("connection dropped (test hook)");
            }
        }
        #[cfg(not(unix))]
        out.sync_all()?;
        drop(out);
        st.fetch_s += t.elapsed().as_secs_f64();
        if h.finish().as_deref() != Some(payload_digest) {
            st.corrupt_detected += 1;
            std::fs::remove_file(&part)?;
            bail!("downloaded shard {d} does not match the signed digest");
        }
        std::fs::rename(&part, self.path(d)?)?;
        self.approx_bytes
            .fetch_add(len, std::sync::atomic::Ordering::Relaxed);
        // durability is batched: see `commit_downloads` (until then there is no verified-file
        // record, so a crash leaves at worst an unrecorded file that is re-hashed on load)
        if let Ok(mut p) = self.pending.lock() {
            p.push((d.to_string(), payload_digest.to_string()));
        }
        Ok(())
    }

    /// Same-host labs (`LATENT0_CDN_HARDLINK=1`, a `file://` CDN on the same filesystem): verify
    /// the CDN file against the signed digest, then hard-link it into the cache instead of
    /// copying it (a 1.5 TB kernel is not stored twice). Registry shards are content-addressed,
    /// written atomically and never modified in place. `None`: not applicable, copy as usual.
    #[allow(clippy::too_many_arguments)]
    fn try_hardlink(&self, cdn: &str, d: &str, len: u64, payload_digest: &str, part: &Path, st: &mut FetchStats, t: Instant) -> Result<Option<()>> {
        if std::env::var("LATENT0_CDN_HARDLINK").ok().as_deref() != Some("1")
            || cdn.starts_with("http://")
            || cdn.starts_with("https://")
            || std::fs::metadata(part).is_ok()
            || hook("LATENT0_TEST_CORRUPT_FETCH") > 0
            || hook("LATENT0_TEST_INTERRUPT_FETCH") > 0
        {
            return Ok(None);
        }
        let base = cdn.strip_prefix("file://").unwrap_or(cdn);
        let src = Path::new(base).join("shards").join(hexd(d)?);
        let Ok(m) = std::fs::metadata(&src) else { return Ok(None) };
        if m.len() != len {
            return Ok(None);
        }
        let mut h = latent0_registry::PayloadHasher::for_digest(payload_digest);
        let mut f = std::fs::File::open(&src)?;
        let mut buf = vec![0u8; CHUNK];
        loop {
            let k = f.read(&mut buf)?;
            if k == 0 {
                break;
            }
            h.update(&buf[..k]);
        }
        if h.finish().as_deref() != Some(payload_digest) {
            st.corrupt_detected += 1;
            bail!("CDN shard {d} does not match the signed digest");
        }
        #[cfg(not(unix))]
        std::fs::OpenOptions::new().write(true).open(&src)?.sync_all()?;
        let dst = self.path(d)?;
        if std::fs::hard_link(&src, &dst).is_err() {
            return Ok(None); // another filesystem: copy
        }
        // LRU by mtime: the link is fresh (the shared inode's mtime is the CDN file's too)
        if let Ok(f) = std::fs::OpenOptions::new().write(true).open(&dst) {
            let _ = f.set_modified(std::time::SystemTime::now());
        }
        st.bytes_downloaded += len;
        st.fetch_s += t.elapsed().as_secs_f64();
        if let Ok(mut p) = self.pending.lock() {
            p.push((d.to_string(), payload_digest.to_string()));
        }
        Ok(Some(()))
    }

    /// On Unix, flush the downloads in one filesystem sync and record their verification marks.
    /// Elsewhere each file is flushed before rename and hashed again when mapped.
    pub fn commit_downloads(&self) -> Result<usize> {
        let pending: Vec<(String, String)> = match self.pending.lock() {
            Ok(mut p) => std::mem::take(&mut *p),
            Err(_) => return Ok(0),
        };
        if pending.is_empty() {
            return Ok(0);
        }
        #[cfg(unix)]
        {
            sync_filesystem(&self.dir.join("sha256"))?;
            for (d, payload) in &pending {
                if let Ok(m) = std::fs::metadata(self.path(d)?) {
                    self.mark(d, &m, payload);
                }
            }
        }
        Ok(pending.len())
    }
}

#[cfg(test)]
mod tests {
    use super::cache_limit_bytes;

    #[cfg(unix)]
    #[test]
    fn mapped_reads_verify_the_digest_and_share_the_same_file() {
        let dir = std::env::temp_dir().join(format!("l0-mapcache-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let a = super::Cache::open_shared(&dir).unwrap();
        let b = super::Cache::open_shared(&dir).unwrap();
        let payload: Vec<u8> = (0..4096u32).map(|i| (i * 31 % 251) as u8).collect();
        let dg = latent0_registry::digest_str(&payload);
        std::fs::write(a.path(&dg).unwrap(), &payload).unwrap();
        let mut st = super::FetchStats::default();
        let m1 = a.read_verified_mapped(&dg, payload.len() as u64, &dg, &mut st).unwrap().unwrap();
        let m2 = b.read_verified_mapped(&dg, payload.len() as u64, &dg, &mut st).unwrap().unwrap();
        assert_eq!(&m1[..], &payload[..]);
        assert_eq!(&m2[..], &payload[..]);
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(std::fs::metadata(a.path(&dg).unwrap()).unwrap().permissions().mode() & 0o777, 0o444);
        // per-process partial downloads in a shared directory
        assert!(a.part(&dg).unwrap().to_string_lossy().contains(&std::process::id().to_string()));
        // a corrupted copy is rejected and removed (the existing mappings stay intact)
        let p = a.path(&dg).unwrap();
        std::fs::remove_file(&p).unwrap();
        let mut bad = payload.clone();
        bad[100] ^= 1;
        std::fs::write(&p, &bad).unwrap();
        assert!(a.read_verified_mapped(&dg, payload.len() as u64, &dg, &mut st).unwrap().is_none());
        assert!(!p.exists());
        assert_eq!(st.corrupt_detected, 1);
        assert_eq!(&m1[..], &payload[..]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Same-host labs: a verified CDN shard is hard-linked (same inode, no second copy); a CDN
    /// file that does not match its signed digest is refused, not linked.
    #[cfg(unix)]
    #[test]
    fn local_cdn_hardlink_is_verified_and_shares_the_inode() {
        use std::os::unix::fs::MetadataExt;
        let base = std::env::temp_dir().join(format!("l0-hardlink-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let cdn = base.join("cdn");
        std::fs::create_dir_all(cdn.join("shards")).unwrap();
        let payload: Vec<u8> = (0..70_000u32).map(|i| (i % 241) as u8).collect();
        let dg = latent0_registry::digest_str(&payload);
        let src = cdn.join("shards").join(dg.trim_start_matches("sha256:"));
        std::fs::write(&src, &payload).unwrap();
        let c = super::Cache::open_shared(&base.join("store")).unwrap();
        let mut st = super::FetchStats::default();
        let part = c.part(&dg).unwrap();
        // SAFETY: test-only env flag (read by try_hardlink); the other tests do not depend on it
        unsafe { std::env::set_var("LATENT0_CDN_HARDLINK", "1") };
        let r = c.try_hardlink(cdn.to_str().unwrap(), &dg, payload.len() as u64, &dg, &part, &mut st, std::time::Instant::now());
        assert!(r.unwrap().is_some());
        assert_eq!(std::fs::metadata(c.path(&dg).unwrap()).unwrap().ino(), std::fs::metadata(&src).unwrap().ino());
        let m = c.read_verified_mapped(&dg, payload.len() as u64, &dg, &mut st).unwrap().unwrap();
        assert_eq!(&m[..], &payload[..]);
        // a tampered CDN file (same length) is refused
        let mut bad = payload.clone();
        bad[123] ^= 1;
        let dg2 = latent0_registry::digest_str(&payload[..60_000]);
        std::fs::write(cdn.join("shards").join(dg2.trim_start_matches("sha256:")), &bad[..60_000]).unwrap();
        let part2 = c.part(&dg2).unwrap();
        let e = c.try_hardlink(cdn.to_str().unwrap(), &dg2, 60_000, &dg2, &part2, &mut st, std::time::Instant::now());
        unsafe { std::env::remove_var("LATENT0_CDN_HARDLINK") };
        assert!(e.is_err());
        assert!(!c.path(&dg2).unwrap().exists());
        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn concurrent_fetches_into_a_shared_store_copy_each_shard_once() {
        let base = std::env::temp_dir().join(format!("l0-sharedfetch-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let cdn = base.join("cdn");
        std::fs::create_dir_all(cdn.join("shards")).unwrap();
        let payload: Vec<u8> = (0..(3u32 << 20)).map(|i| (i % 253) as u8).collect();
        let dg = latent0_registry::digest_str(&payload);
        std::fs::write(cdn.join("shards").join(dg.trim_start_matches("sha256:")), &payload).unwrap();
        let store = base.join("store");
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let (store, cdn, dg, n) = (store.clone(), cdn.clone(), dg.clone(), payload.len() as u64);
                std::thread::spawn(move || {
                    let c = super::Cache::open_shared(&store).unwrap();
                    let mut st = super::FetchStats::default();
                    c.fetch(cdn.to_str().unwrap(), &dg, n, &dg, &mut st).unwrap();
                    let m = c.read_verified_mapped(&dg, n, &dg, &mut st).unwrap().unwrap();
                    assert_eq!(m.len() as u64, n);
                    st
                })
            })
            .collect();
        let stats: Vec<super::FetchStats> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        let copied: u64 = stats.iter().map(|s| s.bytes_downloaded).sum();
        assert_eq!(copied, payload.len() as u64, "exactly one process copies the shard");
        assert_eq!(stats.iter().map(|s| s.waited_for_peer).sum::<usize>(), 3);
        std::fs::remove_dir_all(base).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn unchanged_files_are_not_rehashed_and_any_change_is() {
        let dir = std::env::temp_dir().join(format!("l0-mark-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let c = super::Cache::open(&dir).unwrap();
        let payload: Vec<u8> = (0..8192u32).map(|i| (i * 7 % 251) as u8).collect();
        let dg = latent0_registry::digest_str(&payload);
        std::fs::write(c.path(&dg).unwrap(), &payload).unwrap();
        let mut st = super::FetchStats::default();
        let n = payload.len() as u64;
        assert!(c.read_verified_mapped(&dg, n, &dg, &mut st).unwrap().is_some());
        assert_eq!(st.verified_by_mark, 0, "first load hashes");
        assert!(c.read_verified_mapped(&dg, n, &dg, &mut st).unwrap().is_some());
        assert_eq!(st.verified_by_mark, 1, "unchanged file: no re-hash");
        // same-length in-place modification (as a disk fault or a same-user process could do)
        let p = c.path(&dg).unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o644)).unwrap();
        let mut bad = payload.clone();
        bad[4000] ^= 1;
        std::fs::OpenOptions::new().write(true).open(&p).and_then(|mut f| std::io::Write::write_all(&mut f, &bad)).unwrap();
        assert!(c.read_verified_mapped(&dg, n, &dg, &mut st).unwrap().is_none(), "a changed file is re-hashed and rejected");
        assert_eq!((st.verified_by_mark, st.corrupt_detected), (1, 1));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn batched_downloads_are_recorded_only_after_commit() {
        let base = std::env::temp_dir().join(format!("l0-commit-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let cdn = base.join("cdn");
        std::fs::create_dir_all(cdn.join("shards")).unwrap();
        let payload: Vec<u8> = (0..(2u32 << 20)).map(|i| (i % 241) as u8).collect();
        let dg = latent0_registry::digest_str(&payload);
        std::fs::write(cdn.join("shards").join(dg.trim_start_matches("sha256:")), &payload).unwrap();
        let c = super::Cache::open(base.join("cache")).unwrap();
        let mut st = super::FetchStats::default();
        c.fetch(cdn.to_str().unwrap(), &dg, payload.len() as u64, &dg, &mut st).unwrap();
        assert!(!c.mark_path(&dg).unwrap().exists(), "no record before the batch is durable");
        assert_eq!(c.commit_downloads().unwrap(), 1);
        assert!(c.mark_path(&dg).unwrap().exists());
        assert!(c.read_verified_mapped(&dg, payload.len() as u64, &dg, &mut st).unwrap().is_some());
        assert_eq!(st.verified_by_mark, 1, "hashed while streaming in: the first load needs no hash");
        assert_eq!(c.commit_downloads().unwrap(), 0);
        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn cache_limit_defaults_to_two_gib_and_accepts_explicit_overrides() {
        assert_eq!(cache_limit_bytes(None), 2 * 1024 * 1024 * 1024);
        assert_eq!(cache_limit_bytes(Some("1048576")), 1_048_576);
        assert_eq!(cache_limit_bytes(Some("invalid")), 2 * 1024 * 1024 * 1024);
    }

    #[test]
    fn http_range_resume_and_bearer_auth_work() {
        use std::io::{BufRead, BufReader, Write};
        use std::net::TcpListener;

        let base = std::env::temp_dir().join(format!(
            "l0-http-cdn-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let payload: Vec<u8> = (0..16384u32).map(|i| (i * 13 % 251) as u8).collect();
        let dg = latent0_registry::digest_str(&payload);
        let hex_dg = dg.trim_start_matches("sha256:").to_string();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let payload_srv = payload.clone();
        let expected_path = format!("/shards/{hex_dg}");

        let srv = std::thread::spawn(move || {
            for attempt in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                reader.read_line(&mut req_line).unwrap();
                assert!(req_line.starts_with(&format!("GET {expected_path} ")));

                let mut range_start = 0usize;
                let mut auth_ok = false;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        break;
                    }
                    if let Some(v) = trimmed.strip_prefix("Range: bytes=") {
                        if let Some(start_s) = v.strip_suffix('-') {
                            range_start = start_s.parse().unwrap_or(0);
                        }
                    }
                    if trimmed == "Authorization: Bearer test-cdn-secret" {
                        auth_ok = true;
                    }
                }
                assert!(auth_ok, "expected Bearer token header");
                if attempt == 0 {
                    // Send first half then drop connection cleanly to test Range resume.
                    let first_half = &payload_srv[..8192];
                    write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        payload_srv.len()
                    )
                    .unwrap();
                    stream.write_all(first_half).unwrap();
                } else {
                    assert_eq!(range_start, 8192, "second attempt must resume at byte 8192");
                    let rest = &payload_srv[range_start..];
                    write!(
                        stream,
                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {}-{}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        range_start,
                        payload_srv.len() - 1,
                        payload_srv.len(),
                        rest.len()
                    )
                    .unwrap();
                    stream.write_all(rest).unwrap();
                }
            }
        });

        unsafe { std::env::set_var("LATENT0_CDN_TOKEN", "test-cdn-secret") };
        let c = super::Cache::open(base.join("cache")).unwrap();
        let mut st = super::FetchStats::default();
        c.fetch(
            &format!("http://{addr}"),
            &dg,
            payload.len() as u64,
            &dg,
            &mut st,
        )
        .unwrap();
        unsafe { std::env::remove_var("LATENT0_CDN_TOKEN") };
        srv.join().unwrap();

        assert_eq!(st.bytes_resumed, 8192);
        assert_eq!(c.commit_downloads().unwrap(), 1);
        assert!(c
            .read_verified_mapped(&dg, payload.len() as u64, &dg, &mut st)
            .unwrap()
            .is_some());
        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn cache_cap_strictly_enforced_under_parallel_p4x32_writes() {
        let dir = std::env::temp_dir().join(format!(
            "l0-cap-strict-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        // Budget holds at most 5 shards (~5 * 64 KiB + 128 B headers): 1 protected backbone shard
        // + 4 slots so all 4 parallel writers can hold concurrent in-flight reservations while
        // hammering 20 unique shards through strict eviction (never exceeding max_bytes).
        let shard_body_len = 64 * 1024usize;
        let max_bytes = 5 * (shard_body_len as u64 + 128);
        let cache = std::sync::Arc::new(super::Cache::open_with_limit(&dir, max_bytes).unwrap());
        let mut protected = std::collections::HashSet::new();
        let backbone_body = vec![0xAAu8; shard_body_len];
        let backbone_d = latent0_registry::digest_str(&backbone_body);
        protected.insert(backbone_d.clone());
        let mut st0 = super::FetchStats::default();
        assert!(cache
            .write_packed_atomic_budgeted(&backbone_d, &backbone_d, 1, &backbone_body, &protected, &mut st0)
            .unwrap());

        // Hammer the cache with 4 parallel threads writing 16 unique `.p4x32` shards simultaneously.
        let prot_arc = std::sync::Arc::new(protected);
        std::thread::scope(|sc| {
            for tid in 0..4u8 {
                let c = cache.clone();
                let prot = prot_arc.clone();
                sc.spawn(move || {
                    let mut st = super::FetchStats::default();
                    for i in 0..4u8 {
                        let mut body = vec![tid.wrapping_mul(17).wrapping_add(i); shard_body_len];
                        body[0] = tid;
                        body[1] = i;
                        let d = latent0_registry::digest_str(&body);
                        assert!(c
                            .write_packed_atomic_budgeted(&d, &d, 1, &body, &prot, &mut st)
                            .unwrap());
                        let used = c.used_bytes();
                        assert!(
                            used <= max_bytes,
                            "cache used_bytes ({used}) exceeded strict cap ({max_bytes})"
                        );
                    }
                });
            }
        });
        assert!(cache.used_bytes() <= max_bytes);
        assert!(
            cache.packed_path(&backbone_d).unwrap().is_file(),
            "protected backbone shard must never be evicted"
        );
        std::fs::remove_dir_all(dir).unwrap();
    }
}

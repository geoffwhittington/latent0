//! Experiment 4: distributed CKKS over isolated local worker processes.
//!
//! * The client splits an input vector into column partitions and encrypts every
//!   partition INDEPENDENTLY (fresh randomness, own ciphertexts).
//! * A coordinator (no keys) runs a pull-based job queue on a Unix-domain socket.
//!   Workers (separate OS processes, cleared environment) connect, PULL jobs, and
//!   return encrypted results.
//! * `y = W x = Σ_i W[:, C_i] x[C_i]`: worker i computes the encrypted partial
//!   product from ONLY `Enc(x[C_i])`. A reduce job adds the encrypted partials
//!   homomorphically (no key, no decryption). The client decrypts the sum.
//! * Isolation rule enforced by the coordinator: for a vector split into P >= 2
//!   partitions, no worker is ever sent all P partitions.

use crate::engine::{self, Client, Ct, CtMeta, Server, ct_from_bytes, ct_meta, ct_to_bytes};
use anyhow::{Context, Result, bail, ensure};
use latent0::model::PublicModel;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::{BufReader, BufWriter, Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use poulpy_hal::api::ScratchOwnedAlloc;
use std::time::{Duration, Instant};

pub const MAGIC_PIN: &[u8; 8] = b"LATENT0P";
pub const MAGIC_POUT: &[u8; 8] = b"LATENT0Q";

// matrices: see crate::matrices (re-exported here)
pub use crate::matrices::*;

pub fn galois_for(rows: usize, (s, e): (usize, usize)) -> Vec<i64> {
    engine::galois_elements(&[engine::operand_layout(rows, e - s, 2)])
}

/// Exact count of non-zero plaintext diagonals of the slot map of a dense
/// rows x c block in the replicated layout (= plaintext-ciphertext products).
pub fn diagonal_count(rows: usize, c: usize) -> usize {
    let (ic, oc) = (engine::chunk_for(c), engine::chunk_for(rows));
    let mut total = 0;
    for ot in 0..rows.div_ceil(oc) {
        for it in 0..c.div_ceil(ic) {
            let mut set = BTreeSet::new();
            for r in 0..oc.min(rows - ot * oc) {
                for k in 0..ic.min(c - it * ic) {
                    set.insert((k as i64 - r as i64).rem_euclid(engine::in_period(c) as i64));
                }
            }
            total += set.len();
        }
    }
    total
}

// ------------------------------------------------------------------ wire format

/// A ciphertext as raw bytes + metadata; the coordinator never parses ciphertexts.
pub type RawCt = (CtMeta, Vec<u8>);
/// Per-token vector of ciphertexts.
pub type RawBatch = Vec<Vec<RawCt>>;

pub fn raw(ct: &Ct) -> Result<RawCt> {
    Ok((ct_meta(ct), ct_to_bytes(ct)?))
}

fn w_u8<W: Write>(w: &mut W, v: u8) -> Result<()> {
    Ok(w.write_all(&[v])?)
}
fn w_u32<W: Write>(w: &mut W, v: u32) -> Result<()> {
    Ok(w.write_all(&v.to_le_bytes())?)
}
fn w_u64<W: Write>(w: &mut W, v: u64) -> Result<()> {
    Ok(w.write_all(&v.to_le_bytes())?)
}
fn r_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}
fn r_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn r_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn w_bytes<W: Write>(w: &mut W, b: &[u8]) -> Result<()> {
    w_u64(w, b.len() as u64)?;
    Ok(w.write_all(b)?)
}
fn r_bytes<R: Read>(r: &mut R, max: usize) -> Result<Vec<u8>> {
    let n = r_u64(r)? as usize;
    ensure!(n <= max, "frame too large ({n} bytes)");
    let mut v = vec![0u8; n];
    r.read_exact(&mut v)?;
    Ok(v)
}

pub fn w_raw_batch<W: Write>(w: &mut W, b: &RawBatch) -> Result<()> {
    w_u32(w, b.len() as u32)?;
    for v in b {
        w_u32(w, v.len() as u32)?;
        for (m, bytes) in v {
            w_u32(w, m.k as u32)?;
            w_u32(w, m.log_delta as u32)?;
            w_u32(w, m.log_sparsity as u32)?;
            w_u8(w, m.real as u8)?;
            w_bytes(w, bytes)?;
        }
    }
    Ok(())
}
pub fn r_raw_batch<R: Read>(r: &mut R) -> Result<RawBatch> {
    let n = r_u32(r)? as usize;
    ensure!(n <= 8192, "too many tokens");
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let c = r_u32(r)? as usize;
        ensure!(c <= 64, "too many ciphertexts");
        let mut v = Vec::with_capacity(c);
        for _ in 0..c {
            let m = CtMeta { k: r_u32(r)? as usize, log_delta: r_u32(r)? as usize, log_sparsity: r_u32(r)? as usize, real: r_u8(r)? != 0 };
            v.push((m, r_bytes(r, 4 << 20)?));
        }
        out.push(v);
    }
    Ok(out)
}

fn to_cts(module: &poulpy_hal::layouts::Module<engine::BE>, b: &RawBatch) -> Result<Vec<Vec<Ct>>> {
    b.iter().map(|v| v.iter().map(|(m, bytes)| ct_from_bytes(module, *m, bytes)).collect()).collect()
}
fn from_cts(b: &[Vec<Ct>]) -> Result<RawBatch> {
    b.iter().map(|v| v.iter().map(raw).collect()).collect()
}

fn sha256(parts: &[&[u8]]) -> String {
    let mut h = Sha256::new();
    for p in parts {
        h.update(p);
    }
    latent0::key::hex(&h.finalize())
}

const T_HELLO: u8 = 1;
const T_PULL: u8 = 2;
const T_JOB: u8 = 3;
const T_WAIT: u8 = 4;
const T_SHUTDOWN: u8 = 5;
const T_RESULT: u8 = 6;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Hello {
    pub worker_id: String,
    pub pid: u32,
    pub threads: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobHeader {
    pub job_id: u64,
    pub request_id: String,
    pub kind: String, // "matvec" | "reduce"
    pub matrix: Option<MatrixId>,
    pub cols: Option<(usize, usize)>,
    pub log_budget: usize,
    pub partition: Option<(usize, usize)>, // (index, total)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResultHeader {
    pub job_id: u64,
    pub worker_id: String,
    /// SHA-256 over the job body the worker received (binds result to job + input).
    pub input_digest: String,
    pub compute_s: f64,
    pub encode_s: f64,
    pub cache_hit: bool,
    pub peak_rss_bytes: u64,
    pub plaintext_ct_products: usize,
    pub rotations: usize,
}

// ------------------------------------------------------------------ worker

#[derive(Debug, Clone, Default)]
pub struct WorkerOpts {
    pub id: String,
    pub socket: PathBuf,
    pub connect_timeout: Duration,
    /// "wrong" | "drop" | "replay" | "replay-relabel" | "slow"  (security tests only)
    pub malicious: Option<String>,
    pub cache_mb: usize,
}

pub fn default_socket() -> PathBuf {
    PathBuf::from(".latent0/run/coordinator.sock")
}

fn peak_rss() -> u64 {
    unsafe {
        let mut ru: libc::rusage = std::mem::zeroed();
        libc::getrusage(libc::RUSAGE_SELF, &mut ru);
        let v = ru.ru_maxrss as u64;
        if cfg!(target_os = "macos") { v } else { v * 1024 }
    }
}

/// `latent0-ckks worker --id ... --local`: untrusted, pull-based worker.
pub fn worker_main(o: WorkerOpts) -> Result<()> {
    ensure!(std::env::var_os("LATENT0_CKKS_KEY").is_none(), "refusing to run: a worker must not be given the secret key path");
    let start = Instant::now();
    let stream = loop {
        match UnixStream::connect(&o.socket) {
            Ok(s) => break s,
            Err(_) if start.elapsed() < o.connect_timeout => std::thread::sleep(Duration::from_millis(100)),
            Err(e) => return Err(e).with_context(|| format!("connecting to {}", o.socket.display())),
        }
    };
    let mut rd = BufReader::with_capacity(1 << 20, stream.try_clone()?);
    let mut wr = BufWriter::with_capacity(1 << 20, stream);
    let threads = std::env::var("RAYON_NUM_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    w_u8(&mut wr, T_HELLO)?;
    w_bytes(&mut wr, &serde_json::to_vec(&Hello { worker_id: o.id.clone(), pid: std::process::id(), threads })?)?;
    wr.flush()?;
    let mut server = Server::new(&[])?;
    let mut public: Option<PublicModel> = None;
    let mut cache: HashMap<(MatrixId, (usize, usize)), engine::Linear> = HashMap::new();
    let mut cache_bytes: usize = 0;
    let mut last_result: Option<(ResultHeader, RawBatch)> = None;
    let mut scratch = poulpy_hal::layouts::ScratchOwned::<engine::BE>::alloc(engine::add_tmp_bytes(&server.module));
    loop {
        w_u8(&mut wr, T_PULL)?;
        wr.flush()?;
        match r_u8(&mut rd)? {
            T_SHUTDOWN => break,
            T_WAIT => {
                let ms = r_u32(&mut rd)?;
                std::thread::sleep(Duration::from_millis(ms as u64));
            }
            T_JOB => {
                let hb = r_bytes(&mut rd, 1 << 20)?;
                let h: JobHeader = serde_json::from_slice(&hb)?;
                let body = r_bytes(&mut rd, 1 << 30)?;
                let digest = sha256(&[&hb, &body]);
                let mut br = &body[..];
                // public evaluation keys this worker does not have yet
                let nk = r_u32(&mut br)? as usize;
                let mut keys = Vec::with_capacity(nk);
                for _ in 0..nk {
                    let p = r_u64(&mut br)? as i64;
                    keys.push((p, r_bytes(&mut br, 64 << 20)?));
                }
                server.add_keys(&keys)?;
                let t0 = Instant::now();
                let (mut out, encode_s, cache_hit, products, rotations) = match h.kind.as_str() {
                    "matvec" => {
                        let input = r_raw_batch(&mut br)?;
                        let id = h.matrix.clone().context("matvec without matrix")?;
                        let cols = h.cols.context("matvec without cols")?;
                        let te = Instant::now();
                        let hit = cache.contains_key(&(id.clone(), cols));
                        if !hit {
                            let p = match &public {
                                Some(p) => p,
                                None => public.insert(latent0::model::load_public_model(&crate::model_id())?),
                            };
                            let (w, rows, ccount) = matrix(p, &id)?;
                            let ws = slice_cols(&w, rows, ccount, cols);
                            let before = engine::rss_bytes();
                            let lin = server.linear_with_budget(&ws, rows, cols.1 - cols.0, h.log_budget)?;
                            let grew = engine::rss_bytes().saturating_sub(before) as usize;
                            if cache_bytes + grew <= o.cache_mb << 20 {
                                cache_bytes += grew;
                                cache.insert((id.clone(), cols), lin);
                            } else {
                                cache.insert((id.clone(), cols), lin); // used once below, then evicted
                            }
                        }
                        let encode_s = te.elapsed().as_secs_f64();
                        let lin = &cache[&(id.clone(), cols)];
                        let (rows, c) = (lin.rows, lin.cols);
                        let mut outs = Vec::with_capacity(input.len());
                        for v in to_cts(&server.module, &input)? {
                            outs.push(server.apply(lin, v)?);
                        }
                        let products = diagonal_count(rows, c) * input.len();
                        let rotations = galois_for(rows, cols).len() * input.len();
                        if !hit && cache_bytes > o.cache_mb << 20 {
                            cache.remove(&(id, cols));
                        } else if !hit && !cache.is_empty() && cache_bytes == 0 {
                            // nothing
                        }
                        (from_cts(&outs)?, encode_s, hit, products, rotations)
                    }
                    "reduce" => {
                        let n = r_u32(&mut br)? as usize;
                        let mut parts = Vec::with_capacity(n);
                        for _ in 0..n {
                            parts.push(to_cts(&server.module, &r_raw_batch(&mut br)?)?);
                        }
                        ensure!(!parts.is_empty(), "empty reduce");
                        let mut acc = parts.remove(0);
                        for p in &parts {
                            for (a, b) in acc.iter_mut().zip(p) {
                                for (x, y) in a.iter_mut().zip(b) {
                                    engine::add_assign(&server.module, x, y, &mut scratch)?;
                                }
                            }
                        }
                        (from_cts(&acc)?, 0.0, false, 0, 0)
                    }
                    k => bail!("unknown job kind {k}"),
                };
                let mut rh = ResultHeader {
                    job_id: h.job_id,
                    worker_id: o.id.clone(),
                    input_digest: digest,
                    compute_s: t0.elapsed().as_secs_f64(),
                    encode_s,
                    cache_hit,
                    peak_rss_bytes: peak_rss(),
                    plaintext_ct_products: products,
                    rotations,
                };
                // ---- deliberately malicious behaviours (security tests only) ----
                match o.malicious.as_deref() {
                    Some("wrong") => {
                        // return a valid ciphertext of a WRONG value: 2 * result
                        let mut cts = to_cts(&server.module, &out)?;
                        for v in cts.iter_mut() {
                            for x in v.iter_mut() {
                                let y = ct_from_bytes(&server.module, ct_meta(x), &ct_to_bytes(x)?)?;
                                engine::add_assign(&server.module, x, &y, &mut scratch)?;
                            }
                        }
                        out = from_cts(&cts)?;
                    }
                    Some("drop") => loop {
                        std::thread::sleep(Duration::from_secs(3600));
                    },
                    Some("slow") => std::thread::sleep(Duration::from_secs(600)),
                    Some("replay") => {
                        if let Some((old_h, old_b)) = &last_result {
                            rh = old_h.clone();
                            out = old_b.clone();
                        }
                    }
                    Some("replay-relabel") => {
                        if let Some((_, old_b)) = &last_result {
                            out = old_b.clone(); // keeps the CURRENT job id and digest
                        }
                    }
                    _ => {}
                }
                last_result = Some((rh.clone(), out.clone()));
                w_u8(&mut wr, T_RESULT)?;
                w_bytes(&mut wr, &serde_json::to_vec(&rh)?)?;
                let mut ob = Vec::new();
                w_raw_batch(&mut ob, &out)?;
                w_bytes(&mut wr, &ob)?;
                wr.flush()?;
            }
            t => bail!("unexpected message {t}"),
        }
    }
    Ok(())
}

// ------------------------------------------------------------------ coordinator

#[derive(Debug, Clone)]
pub struct JobSpec {
    pub header: JobHeader,
    /// Galois elements the job needs (keys are sent only if the worker lacks them).
    pub galois: Vec<i64>,
    /// Serialized job input (batch for matvec, list of batches for reduce).
    pub input: Arc<Vec<u8>>,
    /// Only this worker may take the job (None = any eligible worker).
    pub pin: Option<String>,
    /// Workers that must not take the job.
    pub exclude: BTreeSet<String>,
}

#[derive(Debug, Clone)]
pub struct JobResult {
    pub header: ResultHeader,
    pub output: RawBatch,
    pub output_bytes: u64,
    pub sent_bytes: u64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct WorkerStats {
    pub jobs: usize,
    pub bytes_to_worker: u64,
    pub bytes_from_worker: u64,
    pub compute_s: f64,
    pub encode_s: f64,
    pub peak_rss_bytes: u64,
    pub partitions_received: BTreeMap<String, BTreeSet<usize>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Incident {
    pub worker: String,
    pub job_id: u64,
    pub kind: String,
    pub detected: bool,
    pub detail: String,
}

struct Pending {
    spec: JobSpec,
    issued: Option<String>,
    attempts: usize,
    excluded: BTreeSet<String>,
}

#[derive(Default)]
struct State {
    pending: BTreeMap<u64, Pending>,
    done: HashMap<u64, JobResult>,
    workers: BTreeMap<String, Hello>,
    dead: BTreeSet<String>,
    worker_keys: HashMap<String, BTreeSet<i64>>,
    stats: BTreeMap<String, WorkerStats>,
    incidents: Vec<Incident>,
    shutdown: bool,
}

pub struct Coordinator {
    shared: Arc<(Mutex<State>, Condvar)>,
    keys: Arc<Mutex<HashMap<i64, Arc<Vec<u8>>>>>,
    pub socket: PathBuf,
    pub latency: Duration,
    pub job_timeout: Duration,
    pub transcript_dir: Option<PathBuf>,
    next_id: std::sync::atomic::AtomicU64,
    children: Mutex<Vec<std::process::Child>>,
    accept: Option<std::thread::JoinHandle<()>>,
}

impl Coordinator {
    pub fn start(socket: &Path, latency: Duration, job_timeout: Duration, transcript_dir: Option<PathBuf>) -> Result<Self> {
        if let Some(d) = socket.parent() {
            std::fs::create_dir_all(d)?;
        }
        let _ = std::fs::remove_file(socket);
        let listener = UnixListener::bind(socket).with_context(|| format!("binding {}", socket.display()))?;
        if let Some(d) = &transcript_dir {
            std::fs::create_dir_all(d)?;
        }
        let shared = Arc::new((Mutex::new(State::default()), Condvar::new()));
        let keys: Arc<Mutex<HashMap<i64, Arc<Vec<u8>>>>> = Arc::default();
        let (sh, ks, td) = (shared.clone(), keys.clone(), transcript_dir.clone());
        let accept = std::thread::spawn(move || {
            for conn in listener.incoming() {
                let Ok(conn) = conn else { break };
                let (sh, ks, td) = (sh.clone(), ks.clone(), td.clone());
                std::thread::spawn(move || {
                    let _ = serve_worker(conn, sh, ks, latency, job_timeout, td);
                });
            }
        });
        Ok(Self {
            shared,
            keys,
            socket: socket.to_path_buf(),
            latency,
            job_timeout,
            transcript_dir,
            next_id: std::sync::atomic::AtomicU64::new(1),
            children: Mutex::new(Vec::new()),
            accept: Some(accept),
        })
    }

    pub fn add_keys(&self, keys: &[(i64, Vec<u8>)]) {
        let mut k = self.keys.lock().unwrap();
        for (p, b) in keys {
            k.entry(*p).or_insert_with(|| Arc::new(b.clone()));
        }
    }

    /// Spawn `n` local worker processes (cleared environment, no key path).
    pub fn spawn_local(&self, n: usize, threads_per_worker: usize, malicious: &HashMap<String, String>, cache_mb: usize) -> Result<Vec<String>> {
        let exe = worker_exe()?;
        let mut ids = Vec::new();
        let base = self.shared.0.lock().unwrap().workers.len() + self.children.lock().unwrap().len();
        for i in 0..n {
            let id = format!("worker-{}", base + i + 1);
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["worker", "--id", &id, "--socket", &self.socket.to_string_lossy(), "--cache-mb", &cache_mb.to_string()]);
            if let Some(m) = malicious.get(&id) {
                cmd.args(["--malicious", m]);
            }
            cmd.env_clear();
            for k in ["HOME", "HF_HOME", "HF_HUB_CACHE", "PATH", "LATENT0_MODEL"] {
                if let Some(v) = std::env::var_os(k) {
                    cmd.env(k, v);
                }
            }
            if threads_per_worker > 0 {
                cmd.env("RAYON_NUM_THREADS", threads_per_worker.to_string());
            }
            cmd.stdin(std::process::Stdio::null());
            self.children.lock().unwrap().push(cmd.spawn()?);
            ids.push(id);
        }
        Ok(ids)
    }

    pub fn wait_for_workers(&self, n: usize, timeout: Duration) -> Result<Vec<String>> {
        let (m, cv) = &*self.shared;
        let mut st = m.lock().unwrap();
        let t0 = Instant::now();
        while st.workers.len() < n {
            let left = timeout.checked_sub(t0.elapsed()).context("timed out waiting for workers")?;
            st = cv.wait_timeout(st, left).unwrap().0;
        }
        Ok(st.workers.keys().cloned().collect())
    }

    pub fn live_workers(&self) -> Vec<String> {
        let st = self.shared.0.lock().unwrap();
        st.workers.keys().filter(|w| !st.dead.contains(*w)).cloned().collect()
    }

    pub fn next_job_id(&self) -> u64 {
        self.next_id.fetch_add(1, std::sync::atomic::Ordering::SeqCst)
    }

    /// Submit jobs and block until all have results (reassigning on timeouts).
    pub fn run(&self, jobs: Vec<JobSpec>, overall: Duration) -> Result<Vec<JobResult>> {
        let ids: Vec<u64> = jobs.iter().map(|j| j.header.job_id).collect();
        let (m, cv) = &*self.shared;
        {
            let mut st = m.lock().unwrap();
            for j in jobs {
                let excluded = j.exclude.clone();
                st.pending.insert(j.header.job_id, Pending { spec: j, issued: None, attempts: 0, excluded });
            }
            cv.notify_all();
        }
        let t0 = Instant::now();
        let mut st = m.lock().unwrap();
        while !ids.iter().all(|i| st.done.contains_key(i)) {
            let left = overall.checked_sub(t0.elapsed()).context("distributed job batch timed out")?;
            if st.workers.len() > 0 && st.workers.keys().all(|w| st.dead.contains(w)) {
                bail!("all workers failed");
            }
            st = cv.wait_timeout(st, left.min(Duration::from_millis(200))).unwrap().0;
        }
        Ok(ids.iter().map(|i| st.done.remove(i).unwrap()).collect())
    }

    pub fn worker_pids(&self) -> BTreeMap<String, u32> {
        self.shared.0.lock().unwrap().workers.iter().map(|(k, h)| (k.clone(), h.pid)).collect()
    }

    pub fn stats(&self) -> BTreeMap<String, WorkerStats> {
        self.shared.0.lock().unwrap().stats.clone()
    }
    pub fn incidents(&self) -> Vec<Incident> {
        self.shared.0.lock().unwrap().incidents.clone()
    }
    pub fn note_incident(&self, i: Incident) {
        self.shared.0.lock().unwrap().incidents.push(i);
    }

    pub fn shutdown(mut self) -> Result<()> {
        {
            let (m, cv) = &*self.shared;
            m.lock().unwrap().shutdown = true;
            cv.notify_all();
        }
        let t0 = Instant::now();
        for mut c in self.children.lock().unwrap().drain(..) {
            loop {
                if c.try_wait()?.is_some() {
                    break;
                }
                if t0.elapsed() > Duration::from_secs(10) {
                    let _ = c.kill();
                    let _ = c.wait();
                    break;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        }
        let _ = std::fs::remove_file(&self.socket);
        drop(self.accept.take());
        Ok(())
    }
}

/// One connection = one worker. Runs on its own coordinator thread.
fn serve_worker(
    conn: UnixStream,
    shared: Arc<(Mutex<State>, Condvar)>,
    keys: Arc<Mutex<HashMap<i64, Arc<Vec<u8>>>>>,
    latency: Duration,
    job_timeout: Duration,
    transcript_dir: Option<PathBuf>,
) -> Result<()> {
    let (m, cv) = &*shared;
    let mut rd = BufReader::with_capacity(1 << 20, conn.try_clone()?);
    let mut wr = BufWriter::with_capacity(1 << 20, conn.try_clone()?);
    ensure!(r_u8(&mut rd)? == T_HELLO, "expected hello");
    let hello: Hello = serde_json::from_slice(&r_bytes(&mut rd, 1 << 16)?)?;
    let me = hello.worker_id.clone();
    let mut transcript = match &transcript_dir {
        Some(d) => Some(std::fs::File::create(d.join(format!("{me}.bin")))?),
        None => None,
    };
    {
        let mut st = m.lock().unwrap();
        ensure!(!st.workers.contains_key(&me), "duplicate worker id {me}");
        st.workers.insert(me.clone(), hello);
        st.stats.entry(me.clone()).or_default();
        cv.notify_all();
    }
    let mark_dead = |reason: &str, job: Option<u64>| {
        let mut st = m.lock().unwrap();
        st.dead.insert(me.clone());
        if let Some(j) = job {
            if let Some(p) = st.pending.get_mut(&j) {
                p.issued = None;
                p.excluded.insert(me.clone());
            }
            st.incidents.push(Incident { worker: me.clone(), job_id: j, kind: reason.into(), detected: true, detail: "job reassigned".into() });
        }
        cv.notify_all();
    };
    loop {
        let t = match r_u8(&mut rd) {
            Ok(t) => t,
            Err(_) => {
                mark_dead("disconnected", None);
                return Ok(());
            }
        };
        ensure!(t == T_PULL, "expected pull");
        // pick a job
        let picked = {
            let mut st = m.lock().unwrap();
            if st.shutdown {
                None
            } else {
                let mut choice = None;
                for (id, p) in st.pending.iter() {
                    if p.issued.is_some() || p.excluded.contains(&me) {
                        continue;
                    }
                    if let Some(pin) = &p.spec.pin {
                        if pin != &me && !st.dead.contains(pin) {
                            continue;
                        }
                    }
                    // isolation rule: never hand one worker all partitions of one vector
                    if let Some((idx, total)) = p.spec.header.partition {
                        if total >= 2 {
                            let have = st.stats.get(&me).and_then(|s| s.partitions_received.get(&p.spec.header.request_id)).cloned().unwrap_or_default();
                            let mut after = have.clone();
                            after.insert(idx);
                            if after.len() >= total {
                                continue;
                            }
                        }
                    }
                    choice = Some(*id);
                    break;
                }
                if let Some(id) = choice {
                    let p = st.pending.get_mut(&id).unwrap();
                    p.issued = Some(me.clone());
                    p.attempts += 1;
                    let spec = p.spec.clone();
                    if let Some((idx, _)) = spec.header.partition {
                        st.stats.get_mut(&me).unwrap().partitions_received.entry(spec.header.request_id.clone()).or_default().insert(idx);
                    }
                    let have = st.worker_keys.entry(me.clone()).or_default();
                    let missing: Vec<i64> = spec.galois.iter().filter(|g| !have.contains(g)).cloned().collect();
                    have.extend(missing.iter().cloned());
                    Some((spec, missing))
                } else {
                    None
                }
            }
        };
        let Some((spec, missing)) = picked else {
            let shutdown = m.lock().unwrap().shutdown;
            if shutdown {
                w_u8(&mut wr, T_SHUTDOWN)?;
                wr.flush()?;
                return Ok(());
            }
            w_u8(&mut wr, T_WAIT)?;
            w_u32(&mut wr, 20)?;
            wr.flush()?;
            // wait for new work instead of spinning
            let st = m.lock().unwrap();
            let _ = cv.wait_timeout(st, Duration::from_millis(50)).unwrap();
            continue;
        };
        // body = keys the worker lacks + input
        let mut body = Vec::new();
        {
            let k = keys.lock().unwrap();
            w_u32(&mut body, missing.len() as u32)?;
            for g in &missing {
                let b = k.get(g).with_context(|| format!("coordinator lacks key {g}"))?;
                w_u64(&mut body, *g as u64)?;
                w_bytes(&mut body, b)?;
            }
        }
        body.extend_from_slice(&spec.input);
        let hb = serde_json::to_vec(&spec.header)?;
        let digest = sha256(&[&hb, &body]);
        std::thread::sleep(latency);
        let mut msg = Vec::with_capacity(body.len() + hb.len() + 32);
        w_u8(&mut msg, T_JOB)?;
        w_bytes(&mut msg, &hb)?;
        w_bytes(&mut msg, &body)?;
        if let Some(t) = transcript.as_mut() {
            t.write_all(&msg)?;
        }
        wr.write_all(&msg)?;
        wr.flush()?;
        // wait for the result (timeout => reassign)
        conn.set_read_timeout(Some(job_timeout))?;
        let res = (|| -> Result<(ResultHeader, RawBatch, u64)> {
            let t = r_u8(&mut rd)?;
            ensure!(t == T_RESULT, "expected result, got {t}");
            let rh: ResultHeader = serde_json::from_slice(&r_bytes(&mut rd, 1 << 20)?)?;
            let ob = r_bytes(&mut rd, 1 << 31)?;
            let n = ob.len() as u64;
            Ok((rh, r_raw_batch(&mut &ob[..])?, n))
        })();
        conn.set_read_timeout(None)?;
        let job_id = spec.header.job_id;
        let (rh, out, nbytes) = match res {
            Ok(x) => x,
            Err(e) => {
                let kind = if e.to_string().contains("timed out") || e.to_string().contains("WouldBlock") || e.to_string().contains("Resource temporarily") { "timeout" } else { "connection-error" };
                mark_dead(kind, Some(job_id));
                return Ok(());
            }
        };
        std::thread::sleep(latency);
        let mut st = m.lock().unwrap();
        // integrity checks the coordinator CAN do without keys
        if rh.job_id != job_id || rh.input_digest != digest || rh.worker_id != me {
            st.incidents.push(Incident {
                worker: me.clone(),
                job_id,
                kind: "replay-or-mislabel".into(),
                detected: true,
                detail: format!("result header job {} digest-ok {}", rh.job_id, rh.input_digest == digest),
            });
            if let Some(p) = st.pending.get_mut(&job_id) {
                p.issued = None;
                p.excluded.insert(me.clone());
            }
            st.dead.insert(me.clone());
            cv.notify_all();
            drop(st);
            w_u8(&mut wr, T_SHUTDOWN)?;
            wr.flush()?;
            return Ok(());
        }
        let s = st.stats.get_mut(&me).unwrap();
        s.jobs += 1;
        s.bytes_to_worker += msg.len() as u64;
        s.bytes_from_worker += nbytes;
        s.compute_s += rh.compute_s;
        s.encode_s += rh.encode_s;
        s.peak_rss_bytes = s.peak_rss_bytes.max(rh.peak_rss_bytes);
        if st.pending.remove(&job_id).is_some() {
            st.done.insert(job_id, JobResult { header: rh, output: out, output_bytes: nbytes, sent_bytes: msg.len() as u64 });
        }
        cv.notify_all();
    }
}

// ------------------------------------------------------------------ distributed matvec

#[derive(Debug, Clone, Default, Serialize)]
pub struct MatvecReport {
    pub partitions: usize,
    pub wall_s: f64,
    pub partial_wall_s: f64,
    pub reduce_wall_s: f64,
    pub max_worker_compute_s: f64,
    pub sum_worker_compute_s: f64,
    pub reduce_compute_s: f64,
    pub bytes_to_workers: u64,
    pub bytes_from_workers: u64,
    pub plaintext_ct_products: usize,
    pub rotations: usize,
    pub ciphertext_additions: usize,
    pub workers_used: Vec<String>,
}

/// Encrypted per-token partition inputs for one matrix product:
/// `parts[i][t]` = ciphertexts of partition i of token t.
pub struct PartitionedInput {
    pub request_id: String,
    pub ranges: Vec<(usize, usize)>,
    pub parts: Vec<RawBatch>,
}

pub fn random_id() -> String {
    let mut b = [0u8; 16];
    rand::Rng::fill_bytes(&mut rand::rng(), &mut b);
    latent0::key::hex(&b)
}

/// Client side: partition and encrypt each partition independently.
pub fn encrypt_partitioned(client: &mut Client, xs: &[Vec<f64>], p: usize) -> Result<PartitionedInput> {
    let d = xs[0].len();
    let ranges = partition_ranges(d, p);
    let mut parts = Vec::with_capacity(ranges.len());
    for &(s, e) in &ranges {
        let mut batch = Vec::with_capacity(xs.len());
        for x in xs {
            batch.push(client.encrypt(&x[s..e])?.iter().map(raw).collect::<Result<Vec<_>>>()?);
        }
        parts.push(batch);
    }
    Ok(PartitionedInput { request_id: random_id(), ranges, parts })
}

/// Coordinator side: schedule partial products + a reduce job; returns the encrypted sum.
pub fn distributed_matvec(
    coord: &Coordinator,
    id: &MatrixId,
    rows: usize,
    budget: usize,
    input: &PartitionedInput,
    redundancy: bool,
) -> Result<(RawBatch, MatvecReport)> {
    let t0 = Instant::now();
    let workers = coord.live_workers();
    ensure!(!workers.is_empty(), "no workers");
    let p = input.ranges.len();
    let mut jobs = Vec::new();
    for (i, (&cols, batch)) in input.ranges.iter().zip(&input.parts).enumerate() {
        let mut buf = Vec::new();
        w_raw_batch(&mut buf, batch)?;
        let buf = Arc::new(buf);
        let copies = if redundancy { 2 } else { 1 };
        let mut used = BTreeSet::new();
        for c in 0..copies {
            let pin = workers[(i + c) % workers.len()].clone();
            let mut exclude = BTreeSet::new();
            if c > 0 {
                exclude.extend(used.iter().cloned());
            }
            used.insert(pin.clone());
            jobs.push(JobSpec {
                header: JobHeader {
                    job_id: coord.next_job_id(),
                    request_id: input.request_id.clone(),
                    kind: "matvec".into(),
                    matrix: Some(id.clone()),
                    cols: Some(cols),
                    log_budget: budget,
                    partition: Some((i, p)),
                },
                galois: galois_for(rows, cols),
                input: buf.clone(),
                pin: Some(pin),
                exclude,
            });
        }
    }
    let results = coord.run(jobs, Duration::from_secs(3600))?;
    let partial_wall_s = t0.elapsed().as_secs_f64();
    let mut rep = MatvecReport { partitions: p, partial_wall_s, ..Default::default() };
    let mut partials = Vec::new();
    let mut by_part: BTreeMap<usize, Vec<&JobResult>> = BTreeMap::new();
    let copies = if redundancy { 2 } else { 1 };
    for (k, r) in results.iter().enumerate() {
        by_part.entry(k / copies).or_default().push(r);
        rep.max_worker_compute_s = rep.max_worker_compute_s.max(r.header.compute_s);
        rep.sum_worker_compute_s += r.header.compute_s;
        rep.bytes_to_workers += r.sent_bytes;
        rep.bytes_from_workers += r.output_bytes;
        rep.plaintext_ct_products += r.header.plaintext_ct_products;
        rep.rotations += r.header.rotations;
        if !rep.workers_used.contains(&r.header.worker_id) {
            rep.workers_used.push(r.header.worker_id.clone());
        }
    }
    for (part, rs) in &by_part {
        if rs.len() == 2 && rs[0].output != rs[1].output {
            coord.note_incident(Incident {
                worker: format!("{} vs {}", rs[0].header.worker_id, rs[1].header.worker_id),
                job_id: rs[0].header.job_id,
                kind: "result-mismatch".into(),
                detected: true,
                detail: format!("partition {part}: redundant executions disagree (deterministic evaluation => at least one worker is faulty)"),
            });
            bail!("redundant results disagree for partition {part}: refusing to use them");
        }
        partials.push(rs[0].output.clone());
    }
    let t1 = Instant::now();
    let out = if partials.len() == 1 {
        partials.remove(0)
    } else {
        let mut buf = Vec::new();
        w_u32(&mut buf, partials.len() as u32)?;
        for pb in &partials {
            w_raw_batch(&mut buf, pb)?;
        }
        rep.ciphertext_additions = (partials.len() - 1) * partials[0].iter().map(|v| v.len()).sum::<usize>();
        let job = JobSpec {
            header: JobHeader {
                job_id: coord.next_job_id(),
                request_id: input.request_id.clone(),
                kind: "reduce".into(),
                matrix: None,
                cols: None,
                log_budget: 0,
                partition: None,
            },
            galois: vec![],
            input: Arc::new(buf),
            pin: None,
            exclude: BTreeSet::new(),
        };
        let r = coord.run(vec![job], Duration::from_secs(3600))?.remove(0);
        rep.reduce_compute_s = r.header.compute_s;
        rep.bytes_to_workers += r.sent_bytes;
        rep.bytes_from_workers += r.output_bytes;
        r.output
    };
    rep.reduce_wall_s = t1.elapsed().as_secs_f64();
    rep.wall_s = t0.elapsed().as_secs_f64();
    Ok((out, rep))
}

pub fn decrypt_batch(client: &mut Client, b: &RawBatch, rows: usize) -> Result<Vec<Vec<f64>>> {
    let cts = to_cts(&client.module, b)?;
    cts.iter().map(|v| client.decrypt(v, rows)).collect()
}

// ------------------------------------------------------------------ payload files (3-command workflow)

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartitionInfo {
    pub id: usize,
    pub cols: (usize, usize),
    pub ciphertexts: usize,
    pub galois_elements: Vec<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub format: String,
    pub kind: String, // "partitioned-input" | "distributed-output"
    pub model_id: String,
    pub matrix: MatrixId,
    pub rows: usize,
    pub cols: usize,
    pub log_budget: usize,
    pub request_id: String,
    pub workers: usize,
    pub ckks: serde_json::Value,
    pub partitions: Vec<PartitionInfo>,
    pub dependencies: Vec<String>,
}

pub fn ckks_params_json() -> serde_json::Value {
    serde_json::json!({"ring_degree": engine::N, "log2_q": engine::K, "base2k": engine::BASE2K,
        "key_aux_bits": engine::BASE2K + engine::N.ilog2() as usize, "log_delta": engine::LOG_DELTA,
        "matrix_log_p": engine::LOG_P, "period": engine::PERIOD, "secret": "uniform ternary"})
}

pub fn write_payload(path: &Path, magic: &[u8; 8], m: &Manifest, batches: &[RawBatch], keys: &[(i64, Vec<u8>)]) -> Result<u64> {
    let mut f = BufWriter::new(std::fs::File::create(path)?);
    f.write_all(magic)?;
    f.write_all(&1u16.to_le_bytes())?;
    w_bytes(&mut f, &serde_json::to_vec(m)?)?;
    w_u32(&mut f, batches.len() as u32)?;
    for b in batches {
        w_raw_batch(&mut f, b)?;
    }
    w_u32(&mut f, keys.len() as u32)?;
    for (p, b) in keys {
        w_u64(&mut f, *p as u64)?;
        w_bytes(&mut f, b)?;
    }
    f.flush()?;
    Ok(std::fs::metadata(path)?.len())
}

pub fn read_payload(path: &Path, magic: &[u8; 8]) -> Result<(Manifest, Vec<RawBatch>, Vec<(i64, Vec<u8>)>)> {
    let mut f = BufReader::new(std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?);
    let mut mg = [0u8; 8];
    f.read_exact(&mut mg)?;
    ensure!(&mg == magic, "unexpected payload type");
    let mut v = [0u8; 2];
    f.read_exact(&mut v)?;
    ensure!(u16::from_le_bytes(v) == 1, "unsupported version");
    let m: Manifest = serde_json::from_slice(&r_bytes(&mut f, 1 << 20)?)?;
    let nb = r_u32(&mut f)? as usize;
    ensure!(nb <= 1024, "too many partitions");
    let batches = (0..nb).map(|_| r_raw_batch(&mut f)).collect::<Result<Vec<_>>>()?;
    let nk = r_u32(&mut f)? as usize;
    ensure!(nk <= 4096, "too many keys");
    let mut keys = Vec::with_capacity(nk);
    for _ in 0..nk {
        let p = r_u64(&mut f)? as i64;
        keys.push((p, r_bytes(&mut f, 64 << 20)?));
    }
    let mut rest = Vec::new();
    f.read_to_end(&mut rest)?;
    ensure!(rest.is_empty(), "trailing bytes");
    Ok((m, batches, keys))
}

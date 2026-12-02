//! Per-user background private client (`latent0 client-daemon`, started on demand by `run`).
//!
//! Preparing the private client (registry sync, verifying the signed kernel, local LM head,
//! loading the draft) costs seconds on every `latent0 run`. This daemon keeps prepared clients
//! (per model and draft setting) and serves runs over a Unix socket in the user's private cache
//! directory (0700), so repeat runs start at once. It runs the same `run_prompt` as the CLI, in a
//! process owned by the same user: the prompt never leaves the machine except as secret shares.
//! It exits after `LATENT0_CLIENT_DAEMON_IDLE_S` (600) idle seconds. `LATENT0_CLIENT_DAEMON=0`
//! keeps runs in-process.
//!
//! Frames: u32-LE length-prefixed JSON. Request `{"v":1, api_url, token, coordinator, model,
//! prompt, max_tokens, draft, draft_k}`; replies `{"type":"event",...}`, `{"type":"delta","text"}`,
//! then `{"type":"done",...}`, `{"type":"insufficient",...}` or `{"type":"error","message"}`.

use anyhow::{bail, ensure, Result};
#[cfg(unix)]
use anyhow::Context;
use latent0_sdk::{RunEvent, RunOutcome};
#[cfg(unix)]
use latent0_sdk::{PrivateClient, RunOptions};
use serde_json::{json, Value};
#[cfg(unix)]
use std::collections::HashMap;
use std::io::{Read, Write};
#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
#[cfg(unix)]
use std::sync::Arc;
use std::time::Duration;
#[cfg(unix)]
use std::time::Instant;

const MAX_FRAME: usize = 64 << 20;

pub fn write_frame(w: &mut impl Write, v: &Value) -> Result<()> {
    let b = serde_json::to_vec(v)?;
    ensure!(b.len() <= MAX_FRAME, "frame too large");
    w.write_all(&(b.len() as u32).to_le_bytes())?;
    w.write_all(&b)?;
    w.flush()?;
    Ok(())
}

pub fn read_frame(r: &mut impl Read) -> Result<Value> {
    let mut n = [0u8; 4];
    r.read_exact(&mut n)?;
    let n = u32::from_le_bytes(n) as usize;
    ensure!(n <= MAX_FRAME, "frame too large");
    let mut b = vec![0u8; n];
    r.read_exact(&mut b)?;
    Ok(serde_json::from_slice(&b)?)
}

#[cfg(not(unix))]
pub fn socket_path() -> Option<PathBuf> {
    None
}

/// The socket path: `$XDG_RUNTIME_DIR/latent0/client-<build>.sock`, else
/// `~/.cache/latent0/run/client-<build>.sock` (directory created 0700).
#[cfg(unix)]
pub fn socket_path() -> Option<PathBuf> {
    let dir = std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .map(|p| p.join("latent0"))
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/latent0/run")))?;
    use std::os::unix::fs::DirBuilderExt;
    std::fs::DirBuilder::new().recursive(true).mode(0o700).create(&dir).ok()?;
    use std::os::unix::fs::PermissionsExt;
    let mode = std::fs::metadata(&dir).ok()?.permissions().mode();
    if mode & 0o077 != 0 {
        return None; // not private: do not use it
    }
    // one daemon per binary build: an upgraded `latent0` never talks to a stale daemon (the old
    // one exits when idle)
    let build = std::env::current_exe()
        .ok()
        .and_then(|p| std::fs::metadata(&p).ok().map(|m| (p, m)))
        .map(|(p, m)| {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            p.hash(&mut h);
            m.len().hash(&mut h);
            m.modified().ok().hash(&mut h);
            h.finish()
        })
        .unwrap_or(0);
    Some(dir.join(format!("client-{build:016x}.sock")))
}

pub fn event_to_json(e: &RunEvent) -> Value {
    match e {
        RunEvent::Balance { available, required } => json!({"type":"event","kind":"balance","available":available,"required":required}),
        RunEvent::Contributing => json!({"type":"event","kind":"contributing"}),
        RunEvent::Earned { delta, available, required } => json!({"type":"event","kind":"earned","delta":delta,"available":available,"required":required}),
        RunEvent::Waiting { available, required, elapsed } => json!({"type":"event","kind":"waiting","available":available,"required":required,"elapsed_s":elapsed.as_secs_f64()}),
        RunEvent::WaitingForWorkers { reason, elapsed } => json!({"type":"event","kind":"waiting_workers","reason":reason,"elapsed_s":elapsed.as_secs_f64()}),
        RunEvent::Running { session_id, reserved, workers } => json!({"type":"event","kind":"running","session_id":session_id,"reserved":reserved,"workers":workers}),
        RunEvent::Settled { charged, released, pending_attestation } => json!({"type":"event","kind":"settled","charged":charged,"released":released,"pending_attestation":pending_attestation}),
    }
}

pub fn event_from_json(v: &Value) -> Option<RunEvent> {
    let i = |k: &str| v[k].as_i64().unwrap_or(0);
    Some(match v["kind"].as_str()? {
        "balance" => RunEvent::Balance { available: i("available"), required: i("required") },
        "contributing" => RunEvent::Contributing,
        "earned" => RunEvent::Earned { delta: i("delta"), available: i("available"), required: i("required") },
        "waiting" => RunEvent::Waiting { available: i("available"), required: i("required"), elapsed: Duration::from_secs_f64(v["elapsed_s"].as_f64().unwrap_or(0.0)) },
        "waiting_workers" => RunEvent::WaitingForWorkers { reason: v["reason"].as_str().unwrap_or("waiting for workers").to_owned(), elapsed: Duration::from_secs_f64(v["elapsed_s"].as_f64().unwrap_or(0.0)) },
        "running" => RunEvent::Running { session_id: v["session_id"].as_str().unwrap_or_default().to_owned(), reserved: i("reserved"), workers: v["workers"].as_u64().unwrap_or(0) as usize },
        "settled" => RunEvent::Settled { charged: i("charged"), released: i("released"), pending_attestation: v["pending_attestation"].as_bool().unwrap_or(false) },
        _ => return None,
    })
}

#[cfg(not(unix))]
pub fn main(_args: &[String]) -> Result<()> {
    bail!("client-daemon requires Unix domain sockets; runs execute in-process on Windows")
}

/// `latent0 client-daemon [--socket PATH]`
#[cfg(unix)]
pub fn main(args: &[String]) -> Result<()> {
    let socket = match args.iter().position(|a| a == "--socket") {
        Some(i) => PathBuf::from(args.get(i + 1).context("--socket needs a path")?),
        None => socket_path().context("no private directory for the client socket")?,
    };
    let _ = std::fs::remove_file(&socket);
    let listener = UnixListener::bind(&socket).with_context(|| format!("bind {}", socket.display()))?;
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&socket, std::fs::Permissions::from_mode(0o600))?;
    }
    listener.set_nonblocking(true)?;
    let idle = Duration::from_secs(std::env::var("LATENT0_CLIENT_DAEMON_IDLE_S").ok().and_then(|v| v.parse().ok()).unwrap_or(600));
    // concurrent runs (several terminals) are served on their own threads; prepared clients are
    // shared (preparation of one model happens once, under its own lock)
    let clients: Arc<std::sync::Mutex<HashMap<String, Arc<std::sync::OnceLock<Arc<PrivateClient>>>>>> = Arc::default();
    let active = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut last = Instant::now();
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                stream.set_nonblocking(false)?;
                let (clients, active) = (clients.clone(), active.clone());
                active.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                std::thread::spawn(move || {
                    let mut s = stream;
                    if let Err(e) = serve_one(&mut s, &clients) {
                        let _ = write_frame(&mut s, &json!({"type":"error","message":format!("{e:#}")}));
                    }
                    active.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                });
                last = Instant::now();
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                if active.load(std::sync::atomic::Ordering::SeqCst) > 0 {
                    last = Instant::now();
                }
                if last.elapsed() > idle {
                    let _ = std::fs::remove_file(&socket);
                    return Ok(());
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(e) => return Err(e.into()),
        }
    }
}

#[cfg(unix)]
#[allow(clippy::type_complexity)]
fn serve_one(s: &mut UnixStream, clients: &std::sync::Mutex<HashMap<String, Arc<std::sync::OnceLock<Arc<PrivateClient>>>>>) -> Result<()> {
    let req = read_frame(s)?;
    ensure!(req["v"].as_u64() == Some(1), "unsupported request version");
    let api_url = req["api_url"].as_str().context("api_url")?;
    let token = req["token"].as_str().context("token")?;
    let coordinator = req["coordinator"].as_str().context("coordinator")?;
    let model = req["model"].as_str().context("model")?.to_owned();
    let prompt = req["prompt"].as_str().context("prompt")?;
    let max_tokens = req["max_tokens"].as_u64().unwrap_or(256) as usize;
    let mut opts = latent0_sdk::DraftOptions::from_env_or(latent0_sdk::DraftMode::Auto);
    if let Some(d) = req["draft"].as_str() {
        opts.mode = d.parse().unwrap_or_default();
    }
    if let Some(k) = req["draft_k"].as_u64() {
        opts.k = Some(k as usize);
    }
    let key = format!("{model}|{}|{:?}", req["draft"].as_str().unwrap_or(""), opts.k);
    let cell = clients.lock().unwrap_or_else(|e| e.into_inner()).entry(key.clone()).or_default().clone();
    let client = match cell.get() {
        Some(c) => c.clone(),
        None => {
            eprintln!("Preparing the private client for {model} (verifying the signed model kernel)...");
            let c = Arc::new(PrivateClient::prepare_with_draft(&model, &opts)?.with_prefix_cache(Some("local".into())));
            let _ = cell.set(c.clone());
            cell.get().cloned().unwrap_or(c)
        }
    };
    let api = latent0_sdk::Api::new(api_url, token)?;
    let w = std::cell::RefCell::new(s.try_clone()?);
    let mut on_event = |e: RunEvent| {
        let _ = write_frame(&mut *w.borrow_mut(), &event_to_json(&e));
    };
    let mut on_text = |t: &str| -> Result<()> { write_frame(&mut *w.borrow_mut(), &json!({"type":"delta","text":t})) };
    let outcome = latent0_sdk::run_prompt(
        &api,
        coordinator,
        &client,
        prompt,
        RunOptions { model: Some(model.clone()), max_tokens, start_contributing: None, max_wait: None, poll: Duration::from_secs(2), image: None, json_schema: None },
        &mut on_event,
        &mut on_text,
    )?;
    let msg = match outcome {
        RunOutcome::Completed { completion, settlement, waited } => json!({
            "type": "done",
            "text": completion.text,
            "prompt_tokens": completion.prompt_tokens,
            "completion_tokens": completion.completion_tokens,
            "finish_reason": completion.finish_reason,
            "wall_s": completion.wall_s,
            "report": completion.report,
            "worker_usage": completion.worker_usage.iter().map(|u| json!({"worker_id": u.worker_id, "verified_replies": u.verified_replies})).collect::<Vec<_>>(),
            "settlement": settlement,
            "waited_s": waited.as_secs_f64(),
        }),
        RunOutcome::InsufficientCredits { available, required, waited } => json!({"type":"insufficient","available":available,"required":required,"waited_s":waited.as_secs_f64()}),
    };
    write_frame(&mut *w.borrow_mut(), &msg)
}

#[cfg(not(unix))]
#[allow(clippy::too_many_arguments)]
pub fn run_via_daemon(_api_url: &str, _token: &str, _coordinator: &str, _model: &str, _prompt: &str, _max_tokens: usize, _draft: Option<&str>, _draft_k: Option<u8>, _on_event: &mut dyn FnMut(RunEvent), _on_text: &mut dyn FnMut(&str) -> Result<()>) -> Result<Option<RunOutcome>> {
    Ok(None)
}

#[cfg(unix)]
fn log_path_for(socket: &std::path::Path) -> PathBuf {
    socket.with_extension("log")
}

#[cfg(unix)]
fn open_daemon_log(path: &std::path::Path) -> std::io::Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    let truncate = std::fs::metadata(path).is_ok_and(|m| m.len() > (2 << 20));
    let mut opts = std::fs::OpenOptions::new();
    opts.create(true).write(true).mode(0o600);
    if truncate {
        opts.truncate(true);
    } else {
        opts.append(true);
    }
    opts.open(path)
}

#[cfg(unix)]
struct LogTailGuard {
    stop: Arc<std::sync::atomic::AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

#[cfg(unix)]
impl LogTailGuard {
    fn start(log_path: PathBuf, start_pos: u64) -> Option<Self> {
        if matches!(std::env::var("LATENT0_QUIET").ok().as_deref(), Some("1" | "true" | "yes")) {
            return None;
        }
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_bg = stop.clone();
        let handle = std::thread::spawn(move || {
            use std::io::Seek;
            let mut pos = start_pos;
            let mut buf = [0u8; 8192];
            let drain = |pos: &mut u64, buf: &mut [u8]| {
                let Ok(mut f) = std::fs::File::open(&log_path) else { return };
                let Ok(len) = f.metadata().map(|m| m.len()) else { return };
                if len < *pos {
                    // log was truncated on daemon restart
                    *pos = 0;
                }
                if len == *pos {
                    return;
                }
                if f.seek(std::io::SeekFrom::Start(*pos)).is_err() {
                    return;
                }
                let mut err = std::io::stderr();
                loop {
                    match f.read(buf) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            *pos += n as u64;
                            let _ = err.write_all(&buf[..n]);
                            let _ = err.flush();
                        }
                    }
                }
            };
            while !stop_bg.load(std::sync::atomic::Ordering::Relaxed) {
                drain(&mut pos, &mut buf);
                std::thread::sleep(Duration::from_millis(120));
            }
            // Final drain so the last daemon log line appears before returning
            drain(&mut pos, &mut buf);
        });
        Some(Self { stop, handle: Some(handle) })
    }
}

#[cfg(unix)]
impl Drop for LogTailGuard {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Run through the daemon (starting it if needed). `Ok(None)` = the daemon is unavailable (the
/// caller runs in-process).
#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
pub fn run_via_daemon(api_url: &str, token: &str, coordinator: &str, model: &str, prompt: &str, max_tokens: usize, draft: Option<&str>, draft_k: Option<u8>, on_event: &mut dyn FnMut(RunEvent), on_text: &mut dyn FnMut(&str) -> Result<()>) -> Result<Option<RunOutcome>> {
    if matches!(std::env::var("LATENT0_CLIENT_DAEMON").ok().as_deref(), Some("0" | "off" | "false" | "no")) {
        return Ok(None);
    }
    let Some(path) = socket_path() else { return Ok(None) };
    let log_path = log_path_for(&path);
    let mut log_start_pos = std::fs::metadata(&log_path).map(|m| m.len()).unwrap_or(0);
    let mut stream = match UnixStream::connect(&path) {
        Ok(s) => s,
        Err(_) => {
            // start it (detached) with stderr logged to a private file that callers tail live
            let exe = std::env::current_exe()?;
            let stderr_cfg = match open_daemon_log(&log_path) {
                Ok(f) => {
                    log_start_pos = f.metadata().map(|m| m.len()).unwrap_or(0);
                    std::process::Stdio::from(f)
                }
                Err(_) => std::process::Stdio::null(),
            };
            let spawned = std::process::Command::new(exe)
                .arg("client-daemon")
                .arg("--socket")
                .arg(&path)
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(stderr_cfg)
                .spawn();
            if spawned.is_err() {
                return Ok(None);
            }
            let t = Instant::now();
            loop {
                if let Ok(s) = UnixStream::connect(&path) {
                    break s;
                }
                if t.elapsed() > Duration::from_secs(10) {
                    return Ok(None);
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    };
    let _log_tail = LogTailGuard::start(log_path, log_start_pos);
    write_frame(&mut stream, &json!({"v":1,"api_url":api_url,"token":token,"coordinator":coordinator,"model":model,"prompt":prompt,"max_tokens":max_tokens,"draft":draft,"draft_k":draft_k}))?;
    loop {
        let f = read_frame(&mut stream)?;
        match f["type"].as_str() {
            Some("event") => {
                if let Some(e) = event_from_json(&f) {
                    on_event(e);
                }
            }
            Some("delta") => on_text(f["text"].as_str().unwrap_or_default())?,
            Some("done") => {
                let worker_usage = f["worker_usage"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|u| latent0_sdk::api::WorkerUsage { worker_id: u["worker_id"].as_str().unwrap_or_default().to_owned(), verified_replies: u["verified_replies"].as_i64().unwrap_or(0), rtt_ms: None, bw_mbps: u["bw_mbps"].as_f64(), timed: (0.0, 0.0, 0) })
                    .collect();
                let completion = latent0_sdk::Completion {
                    text: f["text"].as_str().unwrap_or_default().to_owned(),
                    prompt_tokens: f["prompt_tokens"].as_u64().unwrap_or(0) as usize,
                    completion_tokens: f["completion_tokens"].as_u64().unwrap_or(0) as usize,
                    finish_reason: f["finish_reason"].as_str().unwrap_or("length").to_owned(),
                    worker_usage,
                    wall_s: f["wall_s"].as_f64().unwrap_or(0.0),
                    report: f["report"].clone(),
                };
                return Ok(Some(RunOutcome::Completed { completion, settlement: f["settlement"].clone(), waited: Duration::from_secs_f64(f["waited_s"].as_f64().unwrap_or(0.0)) }));
            }
            Some("insufficient") => {
                return Ok(Some(RunOutcome::InsufficientCredits {
                    available: f["available"].as_i64().unwrap_or(0),
                    required: f["required"].as_i64().unwrap_or(0),
                    waited: Duration::from_secs_f64(f["waited_s"].as_f64().unwrap_or(0.0)),
                }))
            }
            Some("error") => bail!("{}", f["message"].as_str().unwrap_or("client daemon error")),
            _ => bail!("client daemon sent an unknown frame"),
        }
    }
}

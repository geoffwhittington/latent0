//! Embedded local OpenAI-compatible API endpoint for Latent0 Desktop (`http://127.0.0.1:8080/v1`).
//!
//! Runs `latent0_cli::server` strictly with `ServeRole::Api` so coding agents and harnesses
//! (OpenCode, Codex CLI, Pi, Claude Code bridge, Aider, Cline, Continue) can call
//! `/v1/chat/completions` and `/v1/models` on localhost. Does NOT serve a local web dashboard —
//! local dashboard hosting remains strictly CLI-only (`latent0`).

use anyhow::Result;
use latent0_cli::server::{ServeOptions, ServeRole, build_router, create_state};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::thread;
use std::time::Duration;
use tokio::sync::oneshot;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalApiSnapshot {
    pub running: bool,
    pub api_url: String,
    pub api_key: Option<String>,
    pub last_error: Option<String>,
    pub restarts: u32,
}

pub struct LocalApiController {
    bind: SocketAddr,
    registry_dir: PathBuf,
    state_path: PathBuf,
    public_contribution_opt_in: bool,
    stop_flag: Arc<AtomicBool>,
    shutdown_tx: Arc<Mutex<Option<oneshot::Sender<()>>>>,
    snapshot: Arc<Mutex<LocalApiSnapshot>>,
    thread: Option<thread::JoinHandle<()>>,
}

impl LocalApiController {
    pub fn start(
        bind_str: &str,
        registry_dir: PathBuf,
        state_path: PathBuf,
        public_contribution_opt_in: bool,
    ) -> Self {
        let bind: SocketAddr = bind_str
            .parse()
            .unwrap_or_else(|_| "127.0.0.1:8080".parse().unwrap());
        let snap = LocalApiSnapshot {
            running: false,
            api_url: format!("http://{bind}/v1"),
            api_key: None,
            last_error: None,
            restarts: 0,
        };
        let stop_flag = Arc::new(AtomicBool::new(false));
        let shutdown_tx = Arc::new(Mutex::new(None));
        let snapshot = Arc::new(Mutex::new(snap));

        let mut ctrl = Self {
            bind,
            registry_dir,
            state_path,
            public_contribution_opt_in,
            stop_flag,
            shutdown_tx,
            snapshot,
            thread: None,
        };
        ctrl.spawn_supervisor();
        ctrl
    }

    fn spawn_supervisor(&mut self) {
        let bind = self.bind;
        let registry_dir = self.registry_dir.clone();
        let state_path = self.state_path.clone();
        let public_opt_in = self.public_contribution_opt_in;
        let stop_flag = self.stop_flag.clone();
        let shutdown_tx_slot = self.shutdown_tx.clone();
        let snapshot = self.snapshot.clone();

        self.thread = Some(thread::spawn(move || {
            let mut restarts = 0u32;
            while !stop_flag.load(Ordering::SeqCst) {
                let opts = ServeOptions {
                    bind,
                    // API-only: serves /v1/chat/completions, /v1/models, /health, etc.
                    // Never serves the local web dashboard SPA (CLI-only).
                    role: ServeRole::Api,
                    registry_dir: registry_dir.clone(),
                    state_path: state_path.clone(),
                    start_local_worker: true,
                    desktop_mode: true,
                    headless: true,
                    allow_non_loopback: false,
                };
                match run_once(opts, public_opt_in, &shutdown_tx_slot, &snapshot) {
                    Ok(()) => break,
                    Err(err) => {
                        restarts += 1;
                        if let Ok(mut s) = snapshot.lock() {
                            s.running = false;
                            s.last_error = Some(format!("{err:#}"));
                            s.restarts = restarts;
                        }
                        if stop_flag.load(Ordering::SeqCst) {
                            break;
                        }
                        let backoff_s = (1u64 << restarts.min(4)).min(15);
                        for _ in 0..(backoff_s * 10) {
                            if stop_flag.load(Ordering::SeqCst) {
                                break;
                            }
                            thread::sleep(Duration::from_millis(100));
                        }
                    }
                }
            }
            if let Ok(mut s) = snapshot.lock() {
                s.running = false;
            }
        }));
    }

    pub fn snapshot(&self) -> LocalApiSnapshot {
        self.snapshot
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|e| e.into_inner().clone())
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Ok(mut guard) = self.shutdown_tx.lock() {
            if let Some(tx) = guard.take() {
                let _ = tx.send(());
            }
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
        if let Ok(mut s) = self.snapshot.lock() {
            s.running = false;
        }
    }
}

impl Drop for LocalApiController {
    fn drop(&mut self) {
        self.stop();
    }
}

fn ensure_local_api_key(
    store: &mut latent0_platform::store::PlatformStore,
    state_path: &std::path::Path,
) -> Option<String> {
    let key_path = state_path
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."))
        .join("local-api.key");
    if let Ok(raw) = std::fs::read_to_string(&key_path) {
        let trimmed = raw.trim().to_string();
        if !trimmed.is_empty() && store.authenticate_token(&trimmed).is_some() {
            return Some(trimmed);
        }
    }
    let (owner_uid, pool_id) = store.default_owner();
    let scopes = std::collections::BTreeSet::from(["inference".to_string()]);
    let (_, raw) = store
        .create_token(owner_uid, pool_id, "Desktop Local API", scopes, Default::default())
        .ok()?;
    let _ = std::fs::write(&key_path, format!("{raw}\n"));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&key_path, std::fs::Permissions::from_mode(0o600));
    }
    Some(raw)
}

fn run_once(
    opts: ServeOptions,
    public_opt_in: bool,
    shutdown_tx_slot: &Arc<Mutex<Option<oneshot::Sender<()>>>>,
    snapshot: &Arc<Mutex<LocalApiSnapshot>>,
) -> Result<()> {
    let state_path = opts.state_path.clone();
    let state = create_state(&opts)?;
    let api_key = {
        let mut s = state.store.write().unwrap_or_else(|e| e.into_inner());
        for w in s.state.workers.values_mut() {
            w.contribution_policy.public_enabled = public_opt_in;
            w.contribution_policy.enabled = public_opt_in;
        }
        let key = ensure_local_api_key(&mut s, &state_path);
        let _ = s.save();
        key
    };
    let app = build_router(state);
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(opts.bind).await?;
        let actual = listener.local_addr()?;
        let (tx, rx) = oneshot::channel::<()>();
        if let Ok(mut guard) = shutdown_tx_slot.lock() {
            *guard = Some(tx);
        }
        if let Ok(mut s) = snapshot.lock() {
            s.running = true;
            s.api_url = format!("http://{actual}/v1");
            s.api_key = api_key;
            s.last_error = None;
        }
        axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .await?;
        Ok::<(), anyhow::Error>(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpStream;

    fn http_get(addr: &str, path: &str, bearer: Option<&str>) -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        let auth = bearer
            .map(|t| format!("Authorization: Bearer {t}\r\n"))
            .unwrap_or_default();
        write!(
            s,
            "GET {path} HTTP/1.1\r\nHost: {addr}\r\n{auth}Connection: close\r\n\r\n"
        )
        .unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        resp
    }

    #[test]
    fn desktop_local_api_serves_openai_endpoints_and_never_serves_dashboard() {
        let tmp = tempfile::tempdir().unwrap();
        let reg = tmp.path().join("registry");
        let state = tmp.path().join("platform-state.json");
        let mut ctrl = LocalApiController::start("127.0.0.1:0", reg, state, false);

        let mut snap = ctrl.snapshot();
        for _ in 0..50 {
            snap = ctrl.snapshot();
            if snap.running {
                break;
            }
            thread::sleep(Duration::from_millis(50));
        }
        assert!(snap.running, "desktop local API failed to start");
        let api_key = snap.api_key.expect("local API key should be minted automatically");
        assert!(api_key.starts_with("l0_api_"));
        let host_port = snap
            .api_url
            .trim_start_matches("http://")
            .trim_end_matches("/v1");

        // 1. OpenAI-compatible /v1/models works with the Desktop local API key
        let models_resp = http_get(host_port, "/v1/models", Some(&api_key));
        assert!(models_resp.starts_with("HTTP/1.1 200"), "unexpected /v1/models: {models_resp}");
        assert!(models_resp.contains("\"object\":\"list\""), "missing model list: {models_resp}");

        // 2. Root "/" must NOT serve a local web dashboard (CLI-only)
        let root_resp = http_get(host_port, "/", None);
        assert!(root_resp.starts_with("HTTP/1.1 404"), "root must not serve dashboard: {root_resp}");

        ctrl.stop();
        assert!(!ctrl.snapshot().running);
    }
}

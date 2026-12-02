use anyhow::{Context, Result, ensure};
use std::io::{self, Read};
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[derive(Clone, Debug)]
pub struct WorkerConfig {
    pub executable: PathBuf,
    pub identity_file: PathBuf,
    pub party_id: usize,
    pub worker_threads: usize,
    pub home: Option<PathBuf>,
    pub hf_home: Option<PathBuf>,
    pub hf_hub_cache: Option<PathBuf>,
    pub verified_worker_dir: Option<PathBuf>,
    pub coordinator_public_key: Option<String>,
    pub operator: Option<String>,
    pub memory_limit_bytes: Option<u64>,
    pub cache_limit_bytes: Option<u64>,
    /// GPU adapter for the exact share kernel (`LATENT0_GPU`: name substring or "auto").
    pub gpu: Option<String>,
    /// Content-addressed shard store shared by co-located workers (memory-mapped read-only).
    pub shared_cache_dir: Option<PathBuf>,
}

/// Long-lived isolated `ss-party` child that serves consecutive client sessions.
///
/// Sessions are framed over the child's pipes as `[u32 len][bytes]` records (len 0 = end
/// of session). The child runs a fresh Noise handshake and fresh per-session state for
/// every session; its worker identity, disk cache and verified resident shards persist, so
/// a repeated job for the same signed model piece does not re-read and re-hash its shards.
pub struct PartyHost {
    child: std::process::Child,
    stdin: Option<std::process::ChildStdin>,
    stdout: Option<std::process::ChildStdout>,
}

impl PartyHost {
    pub fn spawn(config: &WorkerConfig, identity: &latent0_proto::noise::NoiseIdentity) -> Result<Self> {
        let mut command = party_command(config)?;
        command.env("LATENT0_WORKER_SESSIONS", "framed");
        let mut child = command.spawn().context("launch ss-party worker")?;
        let stdin = child.stdin.take().context("worker stdin was not piped")?;
        let mut stdout = child.stdout.take().context("worker stdout was not piped")?;
        if let Err(error) = read_startup(&mut stdout, identity) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(error);
        }
        Ok(Self { child, stdin: Some(stdin), stdout: Some(stdout) })
    }

    fn alive(&mut self) -> bool {
        self.stdin.is_some() && self.stdout.is_some() && matches!(self.child.try_wait(), Ok(None))
    }
}

impl Drop for PartyHost {
    fn drop(&mut self) {
        drop(self.stdin.take()); // EOF: the child exits between sessions
        if !matches!(self.child.try_wait(), Ok(Some(_))) {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            while std::time::Instant::now() < deadline {
                if matches!(self.child.try_wait(), Ok(Some(_))) {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

/// Idle persistent hosts, at most one per concurrent connection.
pub struct PartyPool {
    config: WorkerConfig,
    identity: latent0_proto::noise::NoiseIdentity,
    idle: std::sync::Mutex<Vec<PartyHost>>,
}

impl PartyPool {
    pub fn new(config: WorkerConfig) -> Result<Self> {
        ensure!(config.worker_threads > 0, "worker thread limit must be positive");
        let identity = latent0_proto::noise::NoiseIdentity::load_from(&config.identity_file)
            .context("load pinned worker Noise identity")?;
        Ok(Self { config, identity, idle: std::sync::Mutex::new(Vec::new()) })
    }

    pub fn config(&self) -> &WorkerConfig {
        &self.config
    }

    /// Start one host ahead of the first session (worker startup is not on the request path).
    pub fn prewarm(&self) -> Result<()> {
        let host = PartyHost::spawn(&self.config, &self.identity)?;
        self.idle.lock().unwrap_or_else(|e| e.into_inner()).push(host);
        Ok(())
    }

    fn take(&self) -> Result<PartyHost> {
        loop {
            let candidate = self.idle.lock().unwrap_or_else(|e| e.into_inner()).pop();
            match candidate {
                Some(mut host) => {
                    if host.alive() {
                        return Ok(host);
                    } // else dropped: reaped
                }
                None => return PartyHost::spawn(&self.config, &self.identity),
            }
        }
    }

    fn give_back(&self, mut host: PartyHost) {
        if host.alive() {
            self.idle.lock().unwrap_or_else(|e| e.into_inner()).push(host);
        }
    }
}

/// Authenticates one TCP socket with typed Noise, then attaches a persistent isolated
/// `ss-party` host for the session.
pub fn serve_connection(socket: std::net::TcpStream, pool: &PartyPool) -> Result<()> {
    let interrupt_reader = socket.try_clone().context("clone worker socket")?;
    let (network_reader, network_writer) =
        latent0_proto::byte_stream::accept_noise_websocket_stream_blocking(socket, &pool.identity)
            .context("upgrade and authenticate worker WebSocket")?;
    serve_authenticated_connection(network_reader, network_writer, pool, Some(interrupt_reader))
}

/// Connects outward to the coordinator relay, then serves the authenticated client session.
pub fn serve_relay_connection(endpoint: &str, token: &str, pool: &PartyPool) -> Result<()> {
    let (network_reader, network_writer) =
        latent0_proto::byte_stream::connect_relay_worker_blocking(endpoint, token, &pool.identity)
            .context("connect authenticated coordinator relay")?;
    serve_authenticated_connection(network_reader, network_writer, pool, None)
}

fn party_command(config: &WorkerConfig) -> Result<Command> {
    ensure!(
        config.worker_threads > 0,
        "worker thread limit must be positive"
    );
    let executable = config
        .executable
        .canonicalize()
        .with_context(|| format!("resolve worker executable {}", config.executable.display()))?;
    let identity_file = config
        .identity_file
        .canonicalize()
        .with_context(|| format!("resolve Noise identity {}", config.identity_file.display()))?;
    let mut command = Command::new(executable);
    command
        .args(["ss-party", "--id", &config.party_id.to_string()])
        .env_clear()
        .env("LATENT0_WORKER_NOISE_IDENTITY", identity_file)
        .env("RAYON_NUM_THREADS", config.worker_threads.to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    if let Some(path) = &config.home {
        command.env("HOME", path);
    }
    if let Some(path) = &config.verified_worker_dir {
        std::fs::create_dir_all(path)?;
        command.env("LATENT0_WORKER_DIR", path);
        let empty_hf_home = path.join("empty-hf-home");
        std::fs::create_dir_all(&empty_hf_home)?;
        command
            .env("HF_HOME", empty_hf_home)
            .env("HF_HUB_OFFLINE", "1");
        if let Some(operator) = &config.operator {
            command.env("LATENT0_OPERATOR", operator);
        }
        let coordinator_key = config
            .coordinator_public_key
            .as_deref()
            .context("verified workers require a pinned coordinator public key")?;
        command.env("LATENT0_COORDINATOR_PUBKEY", coordinator_key);
    } else {
        if let Some(path) = &config.hf_home {
            command.env("HF_HOME", path);
        }
        if let Some(path) = &config.hf_hub_cache {
            command.env("HF_HUB_CACHE", path);
        }
    }
    if let Some(bytes) = config.memory_limit_bytes {
        ensure!(bytes > 0, "worker memory limit must be positive");
        command.env("LATENT0_WORKER_MEM_BYTES", bytes.to_string());
    }
    if let Some(bytes) = config.cache_limit_bytes {
        ensure!(bytes > 0, "worker cache limit must be positive");
        command.env("LATENT0_CACHE_MAX_BYTES", bytes.to_string());
    }
    if let Some(gpu) = config.gpu.as_deref().filter(|g| !g.is_empty()) {
        command.env("LATENT0_GPU", gpu);
    }
    if let Some(dir) = &config.shared_cache_dir {
        std::fs::create_dir_all(dir)?;
        command.env("LATENT0_SHARED_CACHE_DIR", dir);
    }
    Ok(command)
}

fn read_startup(
    child_stdout: &mut std::process::ChildStdout,
    identity: &latent0_proto::noise::NoiseIdentity,
) -> Result<()> {
    let mut marker = [0u8; 4];
    child_stdout
        .read_exact(&mut marker)
        .context("read worker startup marker")?;
    ensure!(
        u32::from_le_bytes(marker) == 0x4c305353,
        "worker sent an invalid startup marker"
    );
    let mut announced_identity = [0u8; 32];
    child_stdout
        .read_exact(&mut announced_identity)
        .context("read worker identity")?;
    ensure!(
        announced_identity == identity.public,
        "worker child identity does not match service identity"
    );
    Ok(())
}

fn serve_authenticated_connection(
    mut network_reader: latent0_proto::byte_stream::BlockingReader<latent0_proto::BoxTransport>,
    mut network_writer: latent0_proto::byte_stream::BlockingWriter<latent0_proto::BoxTransport>,
    pool: &PartyPool,
    interrupt_reader: Option<std::net::TcpStream>,
) -> Result<()> {
    let mut host = pool.take()?;
    network_writer
        .send_control(latent0_proto::Control::Hello {
            identity: hex(&pool.identity.public),
            capabilities: vec!["secret-sharing".into(), "verified-shards".into()],
            max_memory_bytes: pool.config.memory_limit_bytes.unwrap_or(0),
        })
        .context("send worker HELLO")?;
    let mut child_stdin = host.stdin.take().context("worker host has no input pipe")?;
    let mut child_stdout = host.stdout.take().context("worker host has no output pipe")?;
    // network -> child: every read becomes a record; EOF or error ends the session
    let incoming = std::thread::spawn(move || {
        use std::io::Write;
        let mut buf = vec![0u8; 1 << 16];
        let result = (|| -> io::Result<()> {
            loop {
                let n = match network_reader.read(&mut buf) {
                    Ok(0) => return Ok(()),
                    Ok(n) => n,
                    Err(error) => return Err(error),
                };
                child_stdin.write_all(&(n as u32).to_le_bytes())?;
                child_stdin.write_all(&buf[..n])?;
                child_stdin.flush()?;
            }
        })();
        // the session is over for the child either way (EOF, network error or our own
        // shutdown after the child finished): always send the end-of-session marker
        let marker = child_stdin
            .write_all(&0u32.to_le_bytes())
            .and_then(|_| child_stdin.flush());
        (child_stdin, result, marker)
    });
    // child -> network: record payloads until the child's end-of-session marker
    let outgoing = std::thread::spawn(move || {
        use std::io::Write;
        let result = (|| -> io::Result<()> {
            let mut buf = Vec::new();
            loop {
                let mut header = [0u8; 4];
                child_stdout.read_exact(&mut header)?;
                let len = u32::from_le_bytes(header) as usize;
                if len == 0 {
                    return Ok(());
                }
                buf.resize(len, 0);
                child_stdout.read_exact(&mut buf)?;
                network_writer.write_all(&buf)?;
            }
        })();
        drop(network_writer); // half-close: the client sees the end of the session
        (child_stdout, result)
    });
    let (child_stdout, outgoing_result) = outgoing
        .join()
        .map_err(|_| anyhow::anyhow!("worker output pump panicked"))?;
    // Unblock the reader pump if the session ended before the peer half-closed its stream.
    let interrupted_after_end = interrupt_reader.is_some();
    if let Some(interrupt_reader) = interrupt_reader {
        let _ = interrupt_reader.shutdown(std::net::Shutdown::Both);
    }
    let (child_stdin, incoming_result, marker_result) = incoming
        .join()
        .map_err(|_| anyhow::anyhow!("worker input pump panicked"))?;
    // The host is reusable iff its framing stayed intact: it ended the session with its own
    // marker and received ours. A network error on the client side does not affect it.
    let healthy = outgoing_result.is_ok() && marker_result.is_ok();
    let incoming_result = if outgoing_result.is_ok() && interrupted_after_end {
        Ok(()) // we shut the socket ourselves after the child finished the session
    } else {
        incoming_result
    };
    host.stdin = Some(child_stdin);
    host.stdout = Some(child_stdout);
    if healthy {
        pool.give_back(host);
    } // else: dropped and reaped; the next session gets a fresh host
    outgoing_result.context("send worker output over WebSocket")?;
    incoming_result.context("receive WebSocket worker input")?;
    Ok(())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    #[test]
    fn bridges_websocket_bytes_to_an_isolated_child_and_back() {
        let root = std::env::temp_dir().join(format!(
            "latent0-worker-service-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let identity_file = root.join("identity.bin");
        let identity = latent0_proto::noise::NoiseIdentity::generate().unwrap();
        identity.save_to(&identity_file).unwrap();
        let octal_key = identity
            .public
            .iter()
            .map(|byte| format!("\\{:03o}", byte))
            .collect::<String>();
        let executable = root.join("echo-worker");
        std::fs::write(
            &executable,
            format!(
                "#!/bin/sh\necho started >> '{}'\nprintf '\\123\\123\\060\\114'\nprintf '{octal_key}'\nexec /bin/cat\n",
                root.join("starts.log").display()
            ),
        )
        .unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&executable, std::fs::Permissions::from_mode(0o700)).unwrap();

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let config = WorkerConfig {
            executable,
            identity_file,
            party_id: 0,
            worker_threads: 1,
            home: None,
            hf_home: None,
            hf_hub_cache: None,
            verified_worker_dir: None,
            coordinator_public_key: None,
            operator: None,
            memory_limit_bytes: None,
            cache_limit_bytes: None,
            gpu: None,
            shared_cache_dir: None,
        };
        let identity =
            latent0_proto::noise::NoiseIdentity::load_from(&config.identity_file).unwrap();
        let pinned_key = identity.public;
        let pool = PartyPool::new(config).unwrap();
        let server = std::thread::spawn(move || {
            // two consecutive client sessions on one persistent host (framed records: the
            // echo child returns each record, including the end-of-session marker)
            for _ in 0..2 {
                let (socket, _) = listener.accept().unwrap();
                serve_connection(socket, &pool).unwrap();
            }
        });
        for session in 0..2u8 {
            let (mut reader, mut writer) =
                latent0_proto::byte_stream::connect_noise_websocket_blocking(
                    &format!("ws://{address}/"),
                    &pinned_key,
                )
                .unwrap();
            assert!(matches!(
                reader.recv_control().unwrap(),
                latent0_proto::Control::Hello { identity, .. } if identity == hex(&pinned_key)
            ));
            let message = [b"bounded remote worker bytes".as_slice(), &[session]].concat();
            writer.write_all(&message).unwrap();
            let mut response = vec![0; message.len()];
            reader.read_exact(&mut response).unwrap();
            assert_eq!(response, message);
            drop(writer);
            let mut rest = Vec::new();
            reader.read_to_end(&mut rest).unwrap();
            assert!(rest.is_empty(), "no bytes after the session end");
        }
        server.join().unwrap();
        let starts = std::fs::read_to_string(root.join("starts.log")).unwrap();
        assert_eq!(starts.lines().count(), 1, "one host process served both sessions");
        std::fs::remove_dir_all(root).unwrap();
    }
}

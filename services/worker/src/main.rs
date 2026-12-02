use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use latent0_proto::noise::NoiseIdentity;
use latent0_worker_service::{PartyPool, WorkerConfig, serve_connection, serve_relay_connection};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Parser)]
#[command(
    name = "latent0-worker",
    about = "Host an isolated Latent0 secret-sharing worker"
)]
struct Cli {
    #[command(subcommand)]
    command: CommandLine,
}

#[derive(Subcommand)]
enum CommandLine {
    /// Generate and print a persistent worker Noise identity.
    Keygen { output: PathBuf },
    /// Accept outbound worker sessions and run one isolated ss-party child per connection.
    Serve {
        #[arg(long)]
        relay: bool,
        #[arg(long)]
        endpoint_url: Option<String>,
        #[arg(long, default_value = "127.0.0.1:8745")]
        bind: String,
        #[arg(long)]
        identity: PathBuf,
        #[arg(long)]
        worker_executable: PathBuf,
        #[arg(long, default_value_t = 0)]
        party_id: usize,
        #[arg(long, default_value_t = 1)]
        worker_threads: usize,
        #[arg(long, default_value_t = 1)]
        max_connections: usize,
        #[arg(long)]
        home: Option<PathBuf>,
        #[arg(long)]
        hf_home: Option<PathBuf>,
        #[arg(long)]
        hf_hub_cache: Option<PathBuf>,
        #[arg(long)]
        verified_worker_dir: Option<PathBuf>,
        #[arg(long)]
        coordinator_public_key: Option<String>,
        #[arg(long)]
        operator: Option<String>,
        #[arg(long)]
        memory_limit_bytes: Option<u64>,
        #[arg(long)]
        cache_limit_bytes: Option<u64>,
        /// GPU adapter for the exact share kernel: a name substring or "auto"
        #[arg(long)]
        gpu: Option<String>,
        /// shard store shared by co-located workers (memory-mapped, read-only)
        #[arg(long)]
        shared_cache_dir: Option<PathBuf>,
    },
}

fn main() -> Result<()> {
    match Cli::parse().command {
        CommandLine::Keygen { output } => {
            let identity = NoiseIdentity::generate().context("generate Noise identity")?;
            identity.save_to(&output).context("save Noise identity")?;
            for byte in identity.public {
                print!("{byte:02x}");
            }
            println!();
        }
        CommandLine::Serve {
            relay,
            endpoint_url,
            bind,
            identity,
            worker_executable,
            party_id,
            worker_threads,
            max_connections,
            home,
            hf_home,
            hf_hub_cache,
            verified_worker_dir,
            coordinator_public_key,
            operator,
            memory_limit_bytes,
            cache_limit_bytes,
            gpu,
            shared_cache_dir,
        } => {
            ensure!(max_connections > 0, "max-connections must be positive");
            ensure!(
                verified_worker_dir.is_none() || coordinator_public_key.is_some(),
                "verified worker service requires --coordinator-public-key"
            );
            let key = NoiseIdentity::load_from(&identity)
                .with_context(|| format!("load identity {}", identity.display()))?;
            eprintln!("worker Noise public key: {}", hex(&key.public));
            let pool = Arc::new(PartyPool::new(WorkerConfig {
                executable: worker_executable,
                identity_file: identity,
                party_id,
                worker_threads,
                home,
                hf_home,
                hf_hub_cache,
                verified_worker_dir,
                coordinator_public_key,
                operator,
                memory_limit_bytes,
                cache_limit_bytes,
                gpu,
                shared_cache_dir,
            })?);
            // the isolated party host starts (and survives) outside any request
            if let Err(error) = pool.prewarm() {
                eprintln!("worker host prewarm failed: {error:#}");
            }
            if relay {
                let endpoint = endpoint_url.context("--endpoint-url is required with --relay")?;
                let token = std::env::var("LATENT0_COORDINATOR_TOKEN")
                    .context("LATENT0_COORDINATOR_TOKEN is required for coordinator relay")?;
                // One relay loop per session slot (`--max-connections`): each keeps an idle
                // relay at the coordinator and serves one client session at a time on its
                // own isolated party host. Reconnect at once after a completed session; back
                // off (100 ms doubling to 2 s) only while connecting keeps failing.
                let slots = max_connections.max(1);
                let handles: Vec<_> = (0..slots)
                    .map(|slot| {
                        let pool = Arc::clone(&pool);
                        let endpoint = endpoint.clone();
                        let token = token.clone();
                        std::thread::spawn(move || {
                            let mut backoff = std::time::Duration::from_millis(100);
                            loop {
                                match serve_relay_connection(&endpoint, &token, &pool) {
                                    Ok(()) => backoff = std::time::Duration::from_millis(100),
                                    Err(error) => {
                                        eprintln!("coordinator relay session (slot {slot}) ended: {error:#}; reconnecting");
                                        std::thread::sleep(backoff);
                                        backoff = (backoff * 2).min(std::time::Duration::from_secs(2));
                                    }
                                }
                            }
                        })
                    })
                    .collect();
                for h in handles {
                    let _ = h.join();
                }
                return Ok(());
            }
            let listener = std::net::TcpListener::bind(&bind)
                .with_context(|| format!("bind worker listener {bind}"))?;
            eprintln!(
                "worker WebSocket listener ready at {}",
                listener.local_addr()?
            );
            let active = Arc::new(AtomicUsize::new(0));
            for connection in listener.incoming() {
                let socket = match connection {
                    Ok(socket) => socket,
                    Err(error) => return Err(error).context("accept worker socket"),
                };
                if !reserve(&active, max_connections) {
                    eprintln!("worker connection refused: capacity reached");
                    drop(socket);
                    continue;
                }
                let active = Arc::clone(&active);
                let pool = Arc::clone(&pool);
                std::thread::spawn(move || {
                    let _guard = ActiveGuard(active);
                    if let Err(error) = serve_connection(socket, &pool) {
                        eprintln!("worker session failed: {error:#}");
                    }
                });
            }
        }
    }
    Ok(())
}

fn reserve(active: &AtomicUsize, maximum: usize) -> bool {
    let mut current = active.load(Ordering::Relaxed);
    loop {
        if current >= maximum {
            return false;
        }
        match active.compare_exchange_weak(
            current,
            current + 1,
            Ordering::AcqRel,
            Ordering::Relaxed,
        ) {
            Ok(_) => return true,
            Err(observed) => current = observed,
        }
    }
}

struct ActiveGuard(Arc<AtomicUsize>);

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

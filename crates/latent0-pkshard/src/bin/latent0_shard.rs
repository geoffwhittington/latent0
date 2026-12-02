//! `latent0-shard`: Standalone CLI for compiling, inspecting, executing (file-based),
//! serving (persistent resident TCP server), and running real local distributed inference
//! with Latent0 Phase 4 `L0PKSH02` compiled model shards.

use anyhow::{Result, ensure};
use clap::{Parser, Subcommand};
use latent0_pkshard::api_gateway::{
    ChatTurn, InputMode, LocalDistributedCluster, SamplingParams,
};
use latent0_pkshard::artifact::{
    CompiledModelManifest, CompiledShard, compile_model_to_shards, load_or_create_publisher_key,
};
use latent0_pkshard::hpke::from_hex_32;
use latent0_pkshard::mpc2p::PartyPreprocess;
use latent0_pkshard::p2p::MemPeerChannel;
use latent0_pkshard::quant::QuantFormat;
use latent0_pkshard::worker_server::{ShardWorkerServer, execute_shard_file};
use latent0_proto::execution_path::TrustDomain;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

#[derive(Parser)]
#[command(
    name = "latent0-shard",
    version,
    about = "Latent0 compiled public-key-bound model shard compiler & persistent P2P runtime"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Compile a Hugging Face model into reusable Ed25519-signed L0PKSH02 shards
    Compile {
        #[arg(long)]
        model: String,
        #[arg(long, default_value_t = 2)]
        shards: usize,
        /// Quantization format: q8 (default for <=1.5B) or q4 (4-bit g64, recommended for 7B+)
        #[arg(long, default_value = "q8")]
        quant: String,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long)]
        publisher_key: Option<PathBuf>,
    },
    /// Verify Ed25519 signature and print metadata of an L0PKSH02 shard
    Inspect {
        shard: PathBuf,
        #[arg(long)]
        verify_payload: bool,
    },
    /// File-based shard execution (testing, reproducibility, offline pipelines)
    Execute {
        #[arg(long)]
        shard: PathBuf,
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        /// Hex-encoded 32-byte worker X25519 secret key
        #[arg(long)]
        worker_sk_hex: String,
        /// Hex-encoded 32-byte recipient X25519 public key
        #[arg(long)]
        recipient_pk_hex: String,
    },
    /// Persistent resident shard server (production: weights stay in RAM, persistent P2P TCP)
    Serve {
        #[arg(long, default_value = "127.0.0.1:9000")]
        listen: String,
        #[arg(long)]
        shard: PathBuf,
        #[arg(long, default_value = "worker-local-0")]
        worker_id: String,
        #[arg(long, default_value = "op:local")]
        operator_domain: String,
        #[arg(long, default_value = "org:local")]
        org_id: String,
        /// Coordinator Ed25519 public key (hex, 32 bytes)
        #[arg(long)]
        coordinator_pk_hex: String,
    },
    /// Launch a local multi-worker 2-lane P2P cluster and stream a real protected LLM response
    Generate {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 32)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        temperature: f64,
        #[arg(long, default_value_t = 0)]
        rtt_ms: u64,
        #[arg(long)]
        api_embedding_fallback: bool,
        #[arg(long)]
        speculative: bool,
        #[arg(long)]
        json: bool,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Compile {
            model,
            shards,
            quant,
            out_dir,
            publisher_key,
        } => {
            let qfmt = match quant.to_ascii_lowercase().as_str() {
                "q4" | "q4_g64" | "q4_g64_z64" => QuantFormat::Q4G64Z64,
                "q8" | "q8_row" | "q8_row_z64" => QuantFormat::Q8RowZ64,
                other => anyhow::bail!("unsupported quant format {other:?} (use q4 or q8)"),
            };
            let key_path = publisher_key.unwrap_or_else(|| out_dir.join("publisher.ed25519.key"));
            let sk = load_or_create_publisher_key(&key_path)?;
            let manifest = compile_model_to_shards(&model, shards, qfmt, &out_dir, &sk)?;
            println!("{}", serde_json::to_string_pretty(&manifest)?);
        }
        Cmd::Inspect {
            shard,
            verify_payload,
        } => {
            if verify_payload {
                let s = CompiledShard::load_verified(&shard, None)?;
                println!("{}", serde_json::to_string_pretty(&s.header)?);
            } else {
                let (hdr, _, _) = CompiledShard::read_header_verified(&shard, None)?;
                println!("{}", serde_json::to_string_pretty(&hdr)?);
            }
        }
        Cmd::Execute {
            shard,
            input,
            output,
            worker_sk_hex,
            recipient_pk_hex,
        } => {
            let sk = from_hex_32(&worker_sk_hex)?;
            let pk = from_hex_32(&recipient_pk_hex)?;
            let (mut p0, _p1, _) = PartyPreprocess::pair_from_dealer([0xA5u8; 32]);
            let (mut ch0, _ch1) = MemPeerChannel::pair();
            let written = execute_shard_file(&shard, &input, &output, &sk, &pk, &mut ch0, &mut p0)?;
            println!("{{\"status\":\"ok\",\"output_bytes\":{written}}}");
        }
        Cmd::Serve {
            listen,
            shard,
            worker_id,
            operator_domain,
            org_id,
            coordinator_pk_hex,
        } => {
            let coord_pk = from_hex_32(&coordinator_pk_hex)?;
            let size = std::fs::metadata(&shard)?.len();
            let loaded = Arc::new(CompiledShard::load_verified(&shard, None)?);
            let td = TrustDomain::new(&operator_domain, &org_id, format!("infra:{operator_domain}"));
            let srv = ShardWorkerServer::start(worker_id, td, loaded, size, coord_pk, &listen)?;
            let desc = srv.descriptor(vec!["personal".into()], 1.0);
            println!("{}", serde_json::to_string_pretty(&desc)?);
            eprintln!(
                "latent0-shard serve listening on {} (MPC peer port {}) — press Ctrl-C to stop",
                srv.listen_addr, srv.mpc_listen_addr
            );
            loop {
                std::thread::sleep(std::time::Duration::from_secs(60));
            }
        }
        Cmd::Generate {
            manifest,
            prompt,
            max_tokens,
            temperature,
            rtt_ms,
            api_embedding_fallback,
            speculative,
            json,
        } => {
            let m: CompiledModelManifest = serde_json::from_slice(&std::fs::read(&manifest)?)?;
            ensure!(!m.shards.is_empty(), "manifest contains zero shards");
            let mode = if api_embedding_fallback {
                InputMode::ApiEmbeddingFallback
            } else {
                InputMode::WorkerDpfEmbedding
            };
            let mut cluster = LocalDistributedCluster::boot_from_manifest(
                m,
                false,
                api_embedding_fallback,
            )?;
            let params = SamplingParams {
                max_tokens,
                temperature,
                ..Default::default()
            };
            let cancel = Arc::new(AtomicBool::new(false));
            let report = if speculative {
                let prompt_str = latent0_pkshard::api_gateway::format_chat_prompt(
                    &cluster.manifest.model_id,
                    &[ChatTurn { role: "user".into(), content: prompt }],
                );
                let ids: Vec<u32> = cluster
                    .tokenizer
                    .encode(prompt_str.as_str(), false)
                    .map_err(|e| anyhow::anyhow!("{e}"))?
                    .get_ids()
                    .to_vec();
                cluster.generate_speculative(&ids, &params, 4, mode, rtt_ms, cancel, |_, piece| {
                    if !json {
                        print!("{piece}");
                        let _ = std::io::stdout().flush();
                    }
                })?
            } else {
                cluster.generate_chat(
                    &[ChatTurn { role: "user".into(), content: prompt }],
                    &params,
                    mode,
                    64,
                    rtt_ms,
                    cancel,
                    |_, piece| {
                        if !json {
                            print!("{piece}");
                            let _ = std::io::stdout().flush();
                        }
                    },
                )?
            };
            if !json {
                println!("\n");
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
    }
    Ok(())
}

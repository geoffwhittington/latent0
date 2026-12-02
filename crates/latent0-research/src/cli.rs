//! Experiment 1 command line (keyed latent-space transform), callable in-process.

use anyhow::Result;
use clap::{Parser, Subcommand};
use crate::{benchmark, inference, key, model::DEFAULT_MODEL_ID};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "latent0",
    about = "Latent0 keyed latent-space inference experiment (research prototype)"
)]
struct Cli {
    /// Hugging Face model id.
    #[arg(long, global = true, default_value = DEFAULT_MODEL_ID)]
    model: String,
    /// Private key path (trusted commands only). Default: $LATENT0_KEY or .latent0/private.key
    #[arg(long, global = true)]
    key: Option<PathBuf>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Download the model into the Hugging Face cache (read-only use afterwards).
    Fetch,
    /// Generate a new private key.
    Keygen {
        #[arg(long, value_enum, default_value = "orthogonal")]
        transform: key::ResidualKind,
        /// Disable internal gauge transforms.
        #[arg(long)]
        no_inner_gauge: bool,
        /// Overwrite an existing key.
        #[arg(long)]
        force: bool,
    },
    /// [trusted] Tokenize + embed + transform text (reads stdin if TEXT omitted).
    Encrypt {
        text: Option<String>,
        #[arg(long, short, default_value = "input.latent0")]
        output: PathBuf,
    },
    /// Trusted preparer builds the transformed model in memory and runs an isolated processor child.
    Process { input: PathBuf, output: PathBuf },
    /// [untrusted] Internal: the processor child. Reads transformed weights from stdin.
    #[command(name = "worker-payload", hide = true)]
    PayloadWorker { input: PathBuf, output: PathBuf },
    /// [trusted] Undo the transform and recover the next-token prediction.
    Decrypt {
        input: PathBuf,
        #[arg(long, short)]
        output: Option<PathBuf>,
        #[arg(long, default_value_t = 5)]
        top_k: usize,
    },
    /// Ordinary untransformed inference for comparison.
    Baseline {
        text: String,
        #[arg(long, default_value_t = 5)]
        top_k: usize,
    },
    /// Run processor-side privacy attacks against a transformed input payload.
    Attack { input: PathBuf },
    /// [untrusted] Internal: attacker child.
    #[command(hide = true)]
    AttackWorker { input: PathBuf },
    /// Full benchmark + equivalence + attack evaluation; writes results/.
    Benchmark {
        #[arg(long, default_value = "results")]
        out_dir: PathBuf,
    },
}

/// Handler for engine (CKKS / secret-sharing experiment) commands: `args` without the
/// program name, e.g. `["process", "in.latent0", "out.latent0"]`.
pub type EngineHandler<'a> = &'a dyn Fn(Vec<String>) -> Result<()>;

fn is_engine_payload(path: &str) -> bool {
    let mut magic = [0u8; 8];
    std::fs::File::open(path)
        .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut magic))
        .map(|_| [b"LATENT0C", b"LATENT0D", b"LATENT0P", b"LATENT0Q"].contains(&&magic))
        .unwrap_or(false)
}

/// Whether `args` (without the program name) is an engine command: experiment 4/5 commands
/// and CKKS payloads (`./latent0 benchmark-distributed`, `./latent0 process in.latent0 ...`).
pub fn is_engine_command(args: &[String]) -> bool {
    let Some(cmd) = args.first() else { return false };
    matches!(cmd.as_str(), "benchmark-distributed" | "benchmark-ss" | "benchmark-final" | "speculative" | "generate" | "mpc")
        || (cmd == "worker" && args.iter().any(|a| a == "--id"))
        || ((cmd == "process" || cmd == "decrypt") && args.get(1).is_some_and(|p| is_engine_payload(p)))
}

/// Run an experiment-1 command; engine commands go to `engine` (in-process in the `latent0`
/// binary, or the sibling `latent0-ckks` executable for the standalone research binary).
pub fn main_with_args(args: Vec<String>, engine: EngineHandler) -> Result<()> {
    if is_engine_command(&args[1..]) {
        return engine(args[1..].to_vec());
    }
    let cli = Cli::parse_from(&args);
    match &cli.cmd {
        Cmd::Process { input, output } if is_engine_payload(&input.display().to_string()) => {
            return engine(vec!["process".into(), input.display().to_string(), output.display().to_string()]);
        }
        Cmd::Decrypt { input, output, .. } if is_engine_payload(&input.display().to_string()) => {
            let mut a = vec!["decrypt".to_string(), input.display().to_string()];
            if let Some(o) = output {
                a.extend(["--output".into(), o.display().to_string()]);
            }
            return engine(a);
        }
        _ => {}
    }
    let m = cli.model.as_str();
    match cli.cmd {
        Cmd::Fetch => {
            let f = crate::model::fetch_model_files(m)?;
            println!(
                "Model files ({}):\n  {}\n  {}\n  {}",
                inference::human_bytes(f.total_size()),
                f.config.display(),
                f.weights.display(),
                f.tokenizer.display()
            );
        }
        Cmd::Keygen {
            transform,
            no_inner_gauge,
            force,
        } => {
            let p = cli.key.unwrap_or_else(key::default_key_path);
            if p.exists() {
                anyhow::ensure!(force, "key {} exists (use --force to replace)", p.display());
                std::fs::remove_file(&p)?;
            }
            let k = key::PrivateKey::generate(key::TransformSpec {
                residual: transform,
                inner_gauge: !no_inner_gauge,
            });
            k.save(&p)?;
            println!(
                "Generated {} key {} at {}",
                k.spec.id(),
                k.key_id_hex(),
                p.display()
            );
        }
        Cmd::Encrypt { text, output } => inference::cmd_encrypt(text, output, cli.key, m)?,
        Cmd::Process { input, output } => inference::cmd_process(input, output, cli.key, m)?,
        Cmd::PayloadWorker { input, output } => inference::cmd_worker(input, output)?,
        Cmd::Decrypt {
            input,
            output,
            top_k,
        } => inference::cmd_decrypt(input, output, cli.key, m, top_k)?,
        Cmd::Baseline { text, top_k } => inference::cmd_baseline(text, m, top_k)?,
        Cmd::Attack { input } => inference::cmd_attack(input, cli.key, m)?,
        Cmd::AttackWorker { input } => inference::cmd_attack_worker(input, m)?,
        Cmd::Benchmark { out_dir } => benchmark::run(m, &out_dir)?,
    }
    Ok(())
}

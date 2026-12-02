//! `latent0`: one executable for private AI and contribution.
//!
//! Public commands (see USERGUIDE.md): signup, login, logout, whoami, token, models, run, chat,
//! do, serve, contribute, usage, balance. The private client and the contributor's party host
//! run inside this process (no helper executables). Legacy groups (`worker`, `auth`, `api`),
//! the research experiment commands and the engine's experiment commands stay available.

mod agent;
mod client_daemon;
use latent0_cli::server;

use anyhow::{Context, Result, bail, ensure};
use clap::{Args, Parser, Subcommand};
use latent0_sdk::{Api, ChatMessage, Contributor, ContributorConfig, ContributorEvent, Credentials, PrivateClient, RunEvent, RunOptions, RunOutcome};
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::time::Duration;

/// The command reference, as printed by `latent0 --help` and as written in
/// USERGUIDE.md ("Public Command Reference"; a unit test keeps the two identical).
const REFERENCE: &str = "RUNTIME
  serve        Start local coordinator, API gateway, embedded dashboard, registry & worker
  status       Show live runtime, pool, worker, and network status
  contribute   Share spare compute with a pool (--pool <slug>) or the public network (--public)

POOLS & MODELS
  pools        Manage personal, team, and community pools, routing policies & dry-runs
  models       List, register, inspect, enable, disable, or remove models

AI
  run          Run a prompt
  chat         Start an interactive chat session with an agent
  do           Give AI a task: an agent works in this directory with permitted tools
  decide       Pick one of several options (typed, verified)

ACCOUNT & ACTIVITY (configured via LATENT0_API_TOKEN and LATENT0_API_URL)
  whoami       Show the identity for the configured LATENT0_API_TOKEN
  token        Create, list and revoke scoped tokens
  usage        View usage and contributions
  balance      View credits

HELP
  guide        Read this guide in the terminal (latent0 guide <topic>)";

/// The user guide, built into the binary (`latent0 guide`).
const GUIDE: &str = include_str!("../../../USERGUIDE.md");

#[derive(Parser)]
#[command(
    name = "latent0",
    version,
    about = "Run AI your way. One executable for local, team, and distributed inference.",
    help_template = "latent0 {version}: {about}\n\nUsage: {usage}\n{after-help}\n\nOptions:\n{options}\n\nRunning `latent0` with no arguments starts the local standalone server and dashboard.\n`latent0 <command> --help` shows a command's options; `latent0 guide` the full guide.",
    after_help = REFERENCE
)]
struct Cli {
    /// Account API origin (default: $LATENT0_API_URL)
    #[arg(long, global = true)]
    api_url: Option<String>,
    /// Use this API token for this command (default: $LATENT0_API_TOKEN)
    #[arg(long, global = true)]
    token: Option<String>,
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Start the unified local server (coordinator, API gateway, embedded dashboard, registry & local worker)
    Serve(ServeArgs),
    /// Show live runtime, pool, worker, and network status
    Status,
    /// Manage personal, team, and community pools
    Pools {
        #[command(subcommand)]
        cmd: Option<PoolsCmd>,
    },
    /// Explore, register, enable, disable, and remove models
    Models {
        #[command(subcommand)]
        cmd: Option<ModelsSubCmd>,
    },
    /// Show the account associated with LATENT0_API_TOKEN
    Whoami,
    /// Tokens with account, inference and/or contribute permissions: create, list, revoke
    Token {
        #[command(subcommand)]
        cmd: TokenCmd,
    },
    /// Run a prompt privately; own workers consume zero credits
    Run(RunArgs),
    /// Interactive chat
    Chat(ChatArgs),
    /// Give AI a task: an agent works in this directory with permitted tools
    Do(DoArgs),
    /// Pick exactly one of several options (a typed, verified decision)
    Decide(DecideArgs),
    /// Share spare compute with a pool (--pool <slug>) or the public network (--public)
    Contribute(ContributeArgs),
    /// Inference sessions and contribution earnings
    Usage,
    /// Credits: available, held, earned, spent
    Balance,
    /// Read the user guide in the terminal; with a topic, only the matching sections
    Guide { topic: Vec<String> },
    /// (research) plaintext reference output for an OpenAI chat or decision request read from
    /// stdin: {"model": HF id, "chat": {...} | "decision": {...}}
    #[command(hide = true)]
    Reference,
}

#[derive(Args, Clone)]
struct ServeArgs {
    /// Bind address (default: localhost only)
    #[arg(long, default_value = "127.0.0.1:8080")]
    bind: String,
    /// Service role for independent deployment: all (default), coordinator, api, or registry
    #[arg(long, default_value = "all")]
    role: String,
    /// Model registry directory (default: $LATENT0_REGISTRY_DIR or OS data dir)
    #[arg(long)]
    registry_dir: Option<PathBuf>,
    /// Do not start the built-in local worker
    #[arg(long)]
    no_worker: bool,
    /// Suppress startup banner (headless daemon mode)
    #[arg(long)]
    headless: bool,
    /// Desktop app mode (switches frontend deployment context to 'desktop')
    #[arg(long, hide = true)]
    desktop: bool,
    /// Permit binding on a non-loopback interface (enforces Bearer admin auth)
    #[arg(long)]
    allow_non_loopback: bool,
}

#[derive(Subcommand, Clone)]
enum PoolsCmd {
    /// List accessible pools
    List,
    /// Create a new team or community pool
    Create {
        name: String,
        #[arg(long)]
        slug: Option<String>,
        #[arg(long, default_value = "team")]
        kind: String,
        /// Allow anyone to contribute compute to this pool by slug
        #[arg(long)]
        public_contributions: bool,
    },
    /// Show details and effective permissions for a pool
    Show { slug: String },
    /// Run a scheduler routing dry-run without executing inference
    DryRun {
        slug: String,
        #[arg(long, default_value = "HuggingFaceTB/SmolLM2-135M-Instruct")]
        model: String,
    },
    /// Create, list, or revoke pool contribution tokens (for private pools)
    Token {
        #[command(subcommand)]
        cmd: PoolTokenCmd,
    },
}

#[derive(Subcommand, Clone)]
enum PoolTokenCmd {
    /// Mint a scoped contribution token authorizing external workers to join a private pool
    Create {
        slug: String,
        #[arg(long, default_value = "worker-invite")]
        label: String,
    },
    /// List active contribution tokens for a pool
    List { slug: String },
    /// Revoke a pool contribution token by ID
    Revoke { slug: String, token_id: String },
}

#[derive(Subcommand, Clone)]
enum ModelsSubCmd {
    /// List models from the shared catalog and registry
    List {
        #[arg(long)]
        registry_dir: Option<PathBuf>,
    },
    /// Prepare, validate, and register a model into the registry directory
    Register {
        model: String,
        #[arg(long)]
        registry_dir: Option<PathBuf>,
        #[arg(long)]
        unfused: bool,
    },
    /// Show preparation and availability status of a model
    Status {
        model: String,
        #[arg(long)]
        registry_dir: Option<PathBuf>,
    },
    /// Enable a registered model for scheduling in a pool
    Enable {
        model: String,
        #[arg(long)]
        pool: Option<String>,
    },
    /// Disable a model (stops scheduling without deleting artifacts)
    Disable {
        model: String,
        #[arg(long)]
        pool: Option<String>,
    },
    /// Remove prepared artifacts for a model (blocked while active jobs use them)
    Remove {
        model: String,
        #[arg(long)]
        registry_dir: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum TokenCmd {
    /// New token with any mix of permissions, e.g. `latent0 token create --label ci --scope inference`
    Create {
        #[arg(long)]
        label: String,
        /// Comma-separated permissions: account (tokens, devices, workers), inference
        /// (run/chat/serve/balance) and contribute; `both` = inference,contribute; `all` = all three
        #[arg(long, default_value = "inference")]
        scope: String,
    },
    /// List this account's tokens (ids, labels, permissions)
    List,
    /// Revoke a token by id (see `token list`)
    Revoke { token_id: String },
}

/// Parse `--scope`: a comma-separated mix of account, inference and contribute.
fn parse_scopes(s: &str) -> Result<Vec<&'static str>> {
    let mut out: Vec<&'static str> = Vec::new();
    for part in s.split(',').map(|p| p.trim().to_ascii_lowercase()).filter(|p| !p.is_empty()) {
        let add: &[&'static str] = match part.as_str() {
            "account" => &["account"],
            "inference" => &["inference"],
            "contribute" => &["contribute"],
            "both" => &["inference", "contribute"],
            "all" => &["account", "inference", "contribute"],
            other => bail!("unknown permission {other:?}: use account, inference and/or contribute"),
        };
        for a in add {
            if !out.contains(a) {
                out.push(a);
            }
        }
    }
    ensure!(!out.is_empty(), "--scope needs at least one permission");
    Ok(out)
}

#[derive(Args, Clone)]
struct ModelArgs {
    /// Model (catalog key or Hugging Face id); default: the API's default model
    #[arg(long)]
    model: Option<String>,
    #[arg(long, default_value_t = 256)]
    max_tokens: usize,
}

/// Client-side speculative decoding and lightweight execution options (plaintext stays on this device).
#[derive(Args, Clone, Default)]
struct DraftArgs {
    /// Speculative draft: auto (zero-download prompt lookup or already-cached local draft; never
    /// blocks on downloads), off, mtp, lookup, remote:<URL>, or a Hugging Face model id.
    /// The output is identical with or without a draft. Default: auto ($LATENT0_DRAFT_MODEL)
    #[arg(long, value_name = "auto|off|mtp|lookup|remote:URL|MODEL_ID")]
    draft: Option<String>,
    /// Fixed speculation width, 1-16 (default: adapts to the measured round cost)
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u8).range(1..=16))]
    draft_k: Option<u8>,
    /// Verification preprocessing mode: auto (distributed Freivalds when n >= t+2 independent
    /// operators + signed verifier-meta), distributed (strict fail-closed), or centralized
    /// (client-streamed signed shards). Default: auto ($LATENT0_VERIFY_MODE)
    #[arg(long, value_name = "auto|distributed|centralized")]
    verify_mode: Option<String>,
    /// Input embedding lookup mode: auto / remote-pir (DPF-PIR over independent workers; zero
    /// local embed_tokens) or local (full local embedding table). Default: auto ($LATENT0_EMBED_MODE)
    #[arg(long, value_name = "auto|remote-pir|local")]
    embed_mode: Option<String>,
    /// Execute the final LM head locally instead of remotely on workers ($LATENT0_CLIENT_LM_HEAD=1)
    #[arg(long)]
    local_lm_head: bool,
}

impl DraftArgs {
    fn apply_env(&self) {
        if let Some(vm) = &self.verify_mode {
            unsafe { std::env::set_var("LATENT0_VERIFY_MODE", vm) };
        }
        if let Some(em) = &self.embed_mode {
            unsafe { std::env::set_var("LATENT0_EMBED_MODE", em) };
        }
        if self.local_lm_head {
            unsafe { std::env::set_var("LATENT0_CLIENT_LM_HEAD", "1") };
        }
    }

    fn options(&self) -> latent0_sdk::DraftOptions {
        let mut o = latent0_sdk::DraftOptions::from_env_or(latent0_sdk::DraftMode::Auto);
        if let Some(d) = &self.draft {
            o.mode = d.parse().unwrap_or_default();
        }
        if let Some(k) = self.draft_k {
            o.k = Some(k as usize);
        }
        o
    }

    fn explicit(&self) -> bool {
        self.draft.is_some() || self.draft_k.is_some()
    }

    /// The hosted API's `draft` request field: drafting runs on the API's verified client, which
    /// takes `auto` (its default) or `off`; other choices apply to `--local` runs only.
    fn hosted_field(&self) -> Option<&'static str> {
        let o = self.options();
        if self.explicit() && !matches!(o.mode, latent0_sdk::DraftMode::Auto | latent0_sdk::DraftMode::Off) || self.draft_k.is_some() {
            eprintln!("note: the hosted API drafts with auto (or off); other --draft / --draft-k choices apply to --local runs");
        }
        matches!(o.mode, latent0_sdk::DraftMode::Off).then_some("off")
    }
}

/// `--stats` for a hosted turn: the API returns its verified client's session report.
fn print_hosted_stats(api_url: &str, res: &latent0_sdk::api::ChatCompletionResult, wall_s: f64) {
    let l0 = &res.latent0;
    eprintln!(
        "hosted ({api_url}) | model {} | prompt {} tokens, generated {} | wall {wall_s:.2}s | rounds {} | receipts verified {} rejected {} | verified {}",
        res.model, res.prompt_tokens, res.completion_tokens, l0["round_trips"], l0["receipts_verified"], l0["receipts_rejected"], l0["verified"],
    );
    if l0["report"].is_object() {
        print_decode_stats(&l0["report"], res.completion_tokens as usize);
    }
}

#[derive(Args, Clone)]
struct ContributeOpts {
    /// Contribute until enough credits are earned, then run; keep contributing until exit
    #[arg(long)]
    contribute: bool,
    /// Name of the contributor started with --contribute
    #[arg(long)]
    contribute_name: Option<String>,
    /// Give up waiting for credits after this long (e.g. 30m, 90s, 2h); nothing is charged
    #[arg(long, value_parser = parse_duration)]
    max_wait: Option<Duration>,
}

#[derive(Args)]
struct RunArgs {
    /// The prompt (stdin if omitted)
    prompt: Option<String>,
    #[command(flatten)]
    model: ModelArgs,
    #[command(flatten)]
    contribute: ContributeOpts,
    #[command(flatten)]
    draft: DraftArgs,
    /// System prompt (default: the model family's)
    #[arg(long)]
    system: Option<String>,
    /// Print timing and verification statistics
    #[arg(long)]
    stats: bool,
    /// Write the client's session report (timings, rounds, receipts, decode stats) as JSON
    #[arg(long)]
    report: Option<PathBuf>,
    /// An image (PNG/JPEG) for a vision-language model; it is processed on this machine only
    #[arg(long)]
    image: Option<PathBuf>,
    /// Run the private client & verifier on this device (default): nobody but you sees the prompt;
    /// the API only schedules and settles (downloads the small client bundle once)
    #[arg(long)]
    local: bool,
    /// Use the hosted API's verified client instead (the API sees the prompt; nothing to download;
    /// $LATENT0_LOCAL_INFERENCE=0)
    #[arg(long)]
    hosted: bool,
}

#[derive(Args)]
struct DecideArgs {
    /// The situation or question
    input: String,
    /// The options, comma-separated (2 to 64)
    #[arg(long, value_delimiter = ',', required = true)]
    options: Vec<String>,
    /// Also give a short reason (before the choice)
    #[arg(long)]
    explain: bool,
    /// Extra instructions for the decision
    #[arg(long)]
    instructions: Option<String>,
    /// An image (PNG/JPEG) for a vision-language model; processed on this machine only
    #[arg(long)]
    image: Option<PathBuf>,
    #[arg(long)]
    model: Option<String>,
    /// Print the full JSON result
    #[arg(long)]
    json: bool,
    /// Run the private client & verifier on this device (default): nobody but you sees the prompt;
    /// the API only schedules and settles (downloads the small client bundle once)
    #[arg(long)]
    local: bool,
    /// Use the hosted API's verified client instead (the API sees the prompt; nothing to download;
    /// $LATENT0_LOCAL_INFERENCE=0)
    #[arg(long)]
    hosted: bool,
}

#[derive(Args)]
struct DoArgs {
    /// The task (omit for an interactive session)
    task: Option<String>,
    /// Model (catalog key or Hugging Face id); a larger model makes a better agent
    #[arg(long)]
    model: Option<String>,
    /// Tokens per step (each step is one private, verified generation)
    #[arg(long, default_value_t = 384)]
    max_tokens: usize,
    /// Give up after this many steps
    #[arg(long, default_value_t = 12)]
    max_steps: usize,
    /// Never ask: tools that were not pre-approved are denied (CI)
    #[arg(long)]
    non_interactive: bool,
    /// Allow writing files without asking
    #[arg(long)]
    allow_write: bool,
    /// Allow running shell commands without asking
    #[arg(long)]
    allow_run: bool,
    /// Allow everything without asking (= --allow-write --allow-run)
    #[arg(long)]
    yes: bool,
    /// Run the private client & verifier on this device (default): nobody but you sees the prompt;
    /// the API only schedules and settles (downloads the small client bundle once)
    #[arg(long)]
    local: bool,
    /// Use the hosted API's verified client instead (the API sees the prompt; nothing to download;
    /// $LATENT0_LOCAL_INFERENCE=0)
    #[arg(long)]
    hosted: bool,
    #[command(flatten)]
    contribute: ContributeOpts,
}

#[derive(Args)]
struct ChatArgs {
    #[command(flatten)]
    model: ModelArgs,
    #[command(flatten)]
    contribute: ContributeOpts,
    #[command(flatten)]
    draft: DraftArgs,
    /// Print timing, speculative-decoding and verification statistics after each turn
    #[arg(long)]
    stats: bool,
    /// Write each turn's session report to DIR/turn<N>.json
    #[arg(long)]
    report_dir: Option<PathBuf>,
    /// Run the private client & verifier on this device (default): nobody but you sees the prompt;
    /// the API only schedules and settles (downloads the small client bundle once)
    #[arg(long)]
    local: bool,
    /// Use the hosted API's verified client instead (the API sees the prompt; nothing to download;
    /// $LATENT0_LOCAL_INFERENCE=0)
    #[arg(long)]
    hosted: bool,
}

#[derive(Args, Clone)]
struct ContributeArgs {
    /// Name shown for this machine (tracking only; identity is automatic)
    #[arg(long)]
    name: Option<String>,
    /// One or more pool contribution keys (`l0_pcontrib_*`, comma-separated or repeated) or contributor token (default: $LATENT0_CONTRIBUTE_KEY)
    #[arg(long, alias = "enrollment-token", value_delimiter = ',')]
    key: Vec<String>,
    /// Number of workers to run on this machine in one command (default: 1)
    #[arg(long, short = 'n', default_value_t = 1)]
    workers: usize,
    /// One or more target pool slugs (comma-separated or repeated; inferred automatically when using pool keys)
    #[arg(long, value_delimiter = ',')]
    pool: Vec<String>,
    /// Explicitly opt in to contribute spare compute to the public Latent0 network
    #[arg(long)]
    public: bool,
    /// Only accept external work when local demand is idle (default: true)
    #[arg(long, default_value_t = true)]
    only_when_idle: bool,
    /// Maximum CPU percentage offered for external work (1..=100)
    #[arg(long, default_value_t = 50)]
    max_cpu_percent: u8,
    #[arg(long)]
    group: Option<String>,
    /// CPU threads for share arithmetic (default: all cores minus 1)
    #[arg(long)]
    threads: Option<usize>,
    /// RAM budget for model pieces, MiB (default: 50% of available RAM, 2–64 GiB)
    #[arg(long)]
    memory_mib: Option<u64>,
    /// Disk cache for verified shards, MiB (default: 2× --memory-mib, min 4 GiB)
    #[arg(long)]
    cache_mib: Option<u64>,
    /// Session slots: each holds one small piece of a model (or serves one session). Default:
    /// one per 2 GiB of --memory-mib (1..8), so bigger machines take more pieces
    #[arg(long)]
    slots: Option<usize>,
    /// GPU adapter for the exact share kernel (default: "auto", prefers Metal/Vulkan/DX12 and falls back to CPU; "none"/"0" forces CPU)
    #[arg(long)]
    gpu: Option<String>,
    /// Serve only this account's sessions (not the network pool; earns nothing from others)
    #[arg(long)]
    private: bool,
    /// Registry public key (hex); default $LATENT0_COORDINATOR_PUBKEY or the registry dir
    #[arg(long)]
    registry_key: Option<String>,
    /// Trust-domain label for this account's own quorums
    #[arg(long)]
    operator: Option<String>,
    /// Shard store shared by this operator's co-located workers
    #[arg(long)]
    shared_cache_dir: Option<PathBuf>,
    /// Network region label (default $LATENT0_REGION): requesters in the same region are
    /// preferably served by nearby workers
    #[arg(long)]
    region: Option<String>,
    /// Also accept direct client links on this address, e.g. 0.0.0.0:7443 (default
    /// $LATENT0_DIRECT_LISTEN); needs --direct-url
    #[arg(long)]
    direct_listen: Option<String>,
    /// Public ws://host:port of --direct-listen that clients connect to (default $LATENT0_DIRECT_URL)
    #[arg(long)]
    direct_url: Option<String>,
    /// Install and start a systemd user service that runs `latent0 contribute` with these
    /// options at boot (Linux; `systemctl --user`)
    #[arg(long, conflicts_with = "uninstall_service")]
    install_service: bool,
    /// Stop and remove the systemd user service
    #[arg(long)]
    uninstall_service: bool,
    /// Disable automatic binary self-upgrade when the coordinator pushes a new release
    /// (same as LATENT0_AUTO_UPGRADE=0). Outdated workers receive no workloads until upgraded manually.
    #[arg(long)]
    no_auto_upgrade: bool,
}

fn parse_duration(s: &str) -> Result<Duration, String> {
    let s = s.trim();
    let (n, unit) = s.split_at(s.find(|c: char| !c.is_ascii_digit() && c != '.').unwrap_or(s.len()));
    let n: f64 = n.parse().map_err(|_| format!("bad duration {s:?}"))?;
    let secs = match unit {
        "" | "s" => n,
        "m" => n * 60.0,
        "h" => n * 3600.0,
        "ms" => n / 1000.0,
        _ => return Err(format!("bad duration unit in {s:?} (use s, m, h)")),
    };
    Ok(Duration::from_secs_f64(secs))
}

/// The guide, or with a topic the `##`/`###` sections whose heading or text mention it.
fn guide_sections(guide: &str, topic: &str) -> String {
    let topic = topic.trim().to_lowercase();
    if topic.is_empty() {
        return guide.to_owned();
    }
    let mut out = String::new();
    let mut section = String::new();
    let flush = |section: &mut String, out: &mut String| {
        let heading = section.lines().next().unwrap_or("").to_lowercase();
        if heading.contains(&topic) || (!heading.is_empty() && section.to_lowercase().contains(&topic)) {
            out.push_str(section);
            out.push('\n');
        }
        section.clear();
    };
    let mut fence = false;
    for line in guide.lines() {
        if line.starts_with("```") {
            fence = !fence;
        }
        if !fence && (line.starts_with("## ") || line.starts_with("### ")) {
            flush(&mut section, &mut out);
        }
        section.push_str(line);
        section.push('\n');
    }
    flush(&mut section, &mut out);
    if out.is_empty() {
        format!("No guide section mentions {topic:?}. Try: latent0 guide run | do | serve | contribute | token | credits\n")
    } else {
        out
    }
}

/// Commands handled by this file; anything else goes to the legacy/research/engine CLIs.
const PRODUCT: &[&str] = &["serve", "status", "pools", "models", "whoami", "token", "run", "chat", "do", "decide", "contribute", "usage", "balance", "guide", "reference", "help", "--help", "-h", "--version", "-V"];
/// Engine experiment / internal commands (in-process).
const ENGINE: &[&str] = &["ss-party", "serve-client", "registry", "generate", "speculative", "benchmark-ss", "benchmark-final", "benchmark-distributed", "mpc", "mpc-party", "serve"];

fn engine_main(args: Vec<String>) -> Result<()> {
    let mut a = vec!["latent0 engine".to_string()];
    a.extend(args);
    latent0_engine::cli::main_with_args(a)
}

/// The subcommand word: the first argument that is neither a flag nor the value of a global
/// flag given as two words (`--token X`, `--api-url X`).
fn command_word(args: &[String]) -> Option<&String> {
    let mut skip_value = false;
    for a in args.iter().skip(1) {
        if skip_value {
            skip_value = false;
            continue;
        }
        if a == "--token" || a == "--api-url" {
            skip_value = true;
            continue;
        }
        if !a.starts_with('-') {
            return Some(a);
        }
    }
    None
}

fn use_local_inference(local_flag: bool, hosted_flag: bool) -> bool {
    if hosted_flag {
        return false;
    }
    if local_flag {
        return true;
    }
    // default: the private client runs on THIS device (the API only schedules, settles and
    // relays; it never sees the prompt or computes). LATENT0_LOCAL_INFERENCE=0 (or --hosted)
    // uses the hosted API's client instead.
    !std::env::var("LATENT0_LOCAL_INFERENCE").is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no"))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let first = args.get(1).map(String::as_str).unwrap_or("");
    // per-user background private client (started on demand by `run`)
    if first == "client-daemon" {
        return client_daemon::main(&args[2..]);
    }
    // Ed25519-sign a worker release binary and optionally push an upgrade command to the coordinator
    if first == "release-sign" {
        return cmd_release_sign(&args[2..]);
    }
    // `latent0 engine ...`: the engine experiment CLI; internal party/client entry points too
    if first == "engine" {
        return engine_main(args[2..].to_vec());
    }
    if ENGINE.contains(&first) && first != "serve" {
        return engine_main(args[1..].to_vec());
    }
    // Engine-specific S4 subcommands (`plan`, `fetch`, `cleanup`) still delegate cleanly to engine
    if first == "models"
        && args
            .get(2)
            .is_some_and(|a| matches!(a.as_str(), "plan" | "fetch" | "cleanup"))
    {
        return engine_main(args[1..].to_vec());
    }
    let cmd = command_word(&args);
    let is_product = args.len() < 2 || cmd.is_none_or(|c| PRODUCT.contains(&c.as_str())) || PRODUCT.contains(&first);
    if !is_product {
        return legacy_main(args);
    }
    let cli = Cli::parse_from(&args);
    let creds = Credentials::resolve(cli.token.as_deref(), cli.api_url.as_deref())?;
    let Some(subcmd) = cli.cmd else {
        // Default behavior (Section 2): running `latent0` starts the standalone local experience
        // (localhost only, never auto-joins public network, never auto-downloads models).
        let opts = server::default_serve_options("127.0.0.1:8080", "all", None, false, false, false, false)?;
        return server::run_serve(opts);
    };
    let needs_local_client = match &subcmd {
        Cmd::Run(a) => use_local_inference(a.local, a.hosted) || a.contribute.contribute,
        Cmd::Chat(a) => use_local_inference(a.local, a.hosted) || a.contribute.contribute,
        Cmd::Do(a) => use_local_inference(a.local, a.hosted) || a.contribute.contribute,
        Cmd::Decide(a) => use_local_inference(a.local, a.hosted),
        _ => false,
    };
    if needs_local_client {
        let state = latent0_sdk::config_dir().join("client");
        if std::env::var_os("LATENT0_REGISTRY_DIR").is_none() {
            // SAFETY: before any thread of this command starts
            unsafe { std::env::set_var("LATENT0_REGISTRY_DIR", latent0_sdk::config_dir().join("registry")) };
        }
        let reg_dir = PathBuf::from(std::env::var_os("LATENT0_REGISTRY_DIR").unwrap_or_default());
        if std::env::var_os("LATENT0_CDN_URL").is_none()
            && std::env::var_os("LATENT0_CDN_DIR").is_none()
            && !reg_dir.join("cdn").join("shards").read_dir().is_ok_and(|mut d| d.next().is_some())
        {
            // SAFETY: before any thread of this command starts
            unsafe { std::env::set_var("LATENT0_CDN_URL", "https://registry.latent0.com") };
        }
        for (k, sub) in [("LATENT0_LEDGER_DIR", "ledger"), ("LATENT0_WORKERS_ROOT", "workers")] {
            if std::env::var_os(k).is_none() {
                // SAFETY: before any thread of this command starts
                unsafe { std::env::set_var(k, state.join(sub)) };
            }
        }
    }
    match subcmd {
        Cmd::Serve(s) => {
            let opts = server::default_serve_options(
                &s.bind,
                &s.role,
                s.registry_dir,
                s.no_worker,
                s.desktop,
                s.headless,
                s.allow_non_loopback,
            )?;
            server::run_serve(opts)
        }
        Cmd::Status => status_cmd(&creds),
        Cmd::Pools { cmd } => pools_cmd(&creds, cmd),
        Cmd::Models { cmd } => models_cli_cmd(&creds, cmd),
        Cmd::Whoami => {
            let me = creds.account_api()?.me()?;
            println!("{}", me["user_id"].as_str().unwrap_or("?"));
            if let Some(e) = me["email"].as_str() {
                println!("{e}");
            }
            println!("API: {}", creds.api_url);
            Ok(())
        }
        Cmd::Token { cmd: TokenCmd::Create { label, scope } } => {
            let scopes = parse_scopes(&scope)?;
            let t = creds
                .account_api()
                .context("creating tokens requires LATENT0_API_TOKEN (account scope) or --token")?
                .create_token(&label, &scopes)?;
            println!("{}", t["token"].as_str().unwrap_or_default());
            let env = match (scopes.contains(&"inference"), scopes.contains(&"contribute")) {
                (true, true) => "LATENT0_API_TOKEN / LATENT0_CONTRIBUTE_TOKEN / --token",
                (true, false) => "LATENT0_API_TOKEN or --token",
                (false, true) => "LATENT0_CONTRIBUTE_TOKEN or --token",
                _ => "--token",
            };
            eprintln!("Permissions: {}. Shown once; store it as a secret ({env}).", scopes.join(", "));
            Ok(())
        }
        Cmd::Token { cmd: TokenCmd::List } => {
            let v = creds.account_api()?.list_tokens()?;
            println!("{:<38} {:<28} PERMISSIONS", "ID", "LABEL");
            for t in v["data"].as_array().into_iter().flatten() {
                let scopes: Vec<&str> = t["scopes"].as_array().into_iter().flatten().filter_map(|x| x.as_str()).collect();
                println!("{:<38} {:<28} {}{}", t["token_id"].as_str().unwrap_or("?"), t["label"].as_str().unwrap_or(""), scopes.join(","), if t["current"] == true { "  (this token)" } else { "" });
            }
            Ok(())
        }
        Cmd::Token { cmd: TokenCmd::Revoke { token_id } } => {
            creds.account_api()?.delete_token(&token_id)?;
            println!("Revoked {token_id}.");
            Ok(())
        }
        Cmd::Run(a) => run_cmd(&creds, a),
        Cmd::Chat(a) => chat_cmd(&creds, a),
        Cmd::Do(a) => do_cmd(&creds, a),
        Cmd::Decide(a) => decide_cmd(&creds, a),
        Cmd::Reference => reference_cmd(),
        Cmd::Guide { topic } => {
            print!("{}", guide_sections(GUIDE, &topic.join(" ")));
            Ok(())
        }
        Cmd::Contribute(a) if a.install_service => install_service(&cli.token, &args),
        Cmd::Contribute(a) if a.uninstall_service => uninstall_service(),
        Cmd::Contribute(a) => contribute_cmd(&creds, a),
        Cmd::Usage => {
            let u = creds.inference_api().or_else(|_| creds.contribute_api())?.usage()?;
            println!("Recent sessions:");
            for s in u["sessions"].as_array().into_iter().flatten() {
                println!(
                    "  {}  {:<36} {:>9}  {:>4}+{:<4} tokens  charged {}",
                    s["created_at"].as_str().unwrap_or("").get(..19).unwrap_or(""),
                    s["model"].as_str().unwrap_or(""),
                    s["state"].as_str().unwrap_or(""),
                    s["prompt_tokens"],
                    s["completion_tokens"],
                    s["charged"]
                );
            }
            println!("Daily credits (earned / spent):");
            for d in u["daily"].as_array().into_iter().flatten() {
                println!("  {}  +{} ({} verified payouts) / -{}", d["day"].as_str().unwrap_or(""), d["earned"], d["payouts"], d["spent"]);
            }
            Ok(())
        }
        Cmd::Balance => {
            let c = creds.inference_api().or_else(|_| creds.contribute_api())?.credits()?;
            println!("Available: {} credits", c.available);
            if c.held > 0 {
                println!("Held for running sessions: {}", c.held);
            }
            println!("Earned (verified work): {}   Spent: {}   Granted: {}", c.earned_total, c.spent_total, c.granted_total);
            Ok(())
        }
    }
}

fn status_cmd(creds: &Credentials) -> Result<()> {
    let target = if std::env::var_os("LATENT0_API_URL").is_some() {
        creds.api_url.clone()
    } else {
        "http://127.0.0.1:8080".to_owned()
    };
    let url = format!("{}/v1/status", target.trim_end_matches('/'));
    if let Ok(resp) = ureq::get(&url).timeout(Duration::from_secs(3)).call() {
        if let Ok(v) = resp.into_json::<serde_json::Value>() {
            println!("Latent0 status: {}", v["status"].as_str().unwrap_or("running"));
            if let Some(d) = v["dashboard_url"].as_str() {
                println!("Dashboard: {d}");
            }
            if let Some(a) = v["api_url"].as_str() {
                println!("API:       {a}");
            }
            println!("Pool:      {}", v["pool"].as_str().unwrap_or("personal"));
            println!("Workers:   {} online ({} available)", v["workers_online"], v["workers_available"]);
            println!("Network:   {}", v["network"].as_str().unwrap_or("Local"));
            println!("Registry:  {}", v["registry_dir"].as_str().unwrap_or(""));
            return Ok(());
        }
    }
    // Offline fallback: inspect local persistent platform state
    let state_path = latent0_sdk::config_dir().join("platform-state.json");
    let store = latent0_platform::store::PlatformStore::open(state_path, None)?;
    let (_, pid) = store.default_owner();
    let slug = store.state.pools.get(&pid).map(|p| p.slug.as_str()).unwrap_or("personal");
    println!("Latent0 local runtime: stopped (run `latent0` or `latent0 serve` to start)");
    println!("Pool:      {slug} ({} pools total)", store.state.pools.len());
    println!("Workers:   {} configured", store.state.workers.len());
    println!("Models:    {} enabled", store.state.enabled_models.len());
    println!("Registry:  {}", store.state.registry_dir);
    Ok(())
}

fn pools_cmd(_creds: &Credentials, cmd: Option<PoolsCmd>) -> Result<()> {
    let state_path = latent0_sdk::config_dir().join("platform-state.json");
    let mut store = latent0_platform::store::PlatformStore::open(state_path, None)?;
    let (owner_id, _) = store.default_owner();
    match cmd.unwrap_or(PoolsCmd::List) {
        PoolsCmd::List => {
            println!("{:<24} {:<12} {:<10} {:<18} NAME", "SLUG", "KIND", "PUBLIC", "ROUTING");
            for p in store.state.pools.values() {
                println!(
                    "{:<24} {:<12} {:<10} {:<18} {}",
                    p.slug,
                    format!("{:?}", p.kind).to_lowercase(),
                    if p.contribution_policy.allow_public_contributions { "open" } else { "private" },
                    format!("{:?}", p.routing_policy.mode).to_lowercase(),
                    p.name
                );
            }
            Ok(())
        }
        PoolsCmd::Create { name, slug, kind, public_contributions } => {
            let k = match kind.as_str() {
                "community" => latent0_platform::pools::PoolKind::Community,
                _ => latent0_platform::pools::PoolKind::Team,
            };
            let p = store.create_pool(owner_id, &name, slug.as_deref(), "", k, public_contributions)?;
            println!("Created pool '{}' (id: {}, slug: {})", p.name, p.id, p.slug);
            Ok(())
        }
        PoolsCmd::Show { slug } => {
            let p = store.pool_by_slug(&slug).with_context(|| format!("pool '{slug}' not found"))?;
            println!("{}", serde_json::to_string_pretty(p)?);
            Ok(())
        }
        PoolsCmd::DryRun { slug, model } => {
            let pool = store.pool_by_slug(&slug).cloned().with_context(|| format!("pool '{slug}' not found"))?;
            let subj = store.subject_for(owner_id);
            let access = latent0_platform::pools::evaluate_pool_access(&pool, &subj, &store.state.memberships, &store.state.grants, chrono::Utc::now());
            let bal = store.state.credits.pool_balance(pool.id, chrono::Utc::now());
            let req = latent0_platform::routing::PlacementRequest {
                subject: subj,
                requesting_pool: pool.clone(),
                token_scopes: std::collections::BTreeSet::from(["inference".into()]),
                token_allowed_models: std::collections::BTreeSet::new(),
                model_id: model,
                required_memory_bytes: 0,
                estimated_tokens: 256,
                payer_pool_id: pool.id,
                payer_available_credits: bal.available,
                payer_external_spent_today: 0,
                credit_spend_authorized: access.has(latent0_platform::pools::Permission::SpendCredits),
                credit_spend_remaining_limit: None,
                credit_spend_allows_public: pool.routing_policy.public_network_enabled,
                credit_spend_allowed_pools: pool.routing_policy.allowed_pool_ids.iter().copied().collect(),
                now: chrono::Utc::now(),
            };
            let cands: Vec<_> = store
                .state
                .workers
                .values()
                .map(|w| latent0_platform::routing::SchedulerWorkerCandidate {
                    worker_id: w.worker_id.clone(),
                    owner_user_id: w.owner_user_id,
                    home_pool_id: w.home_pool_id,
                    operator_domain: w.operator_domain.clone(),
                    online: w.online,
                    available_slots: 1,
                    memory_bytes: w.max_memory_bytes,
                    disk_bytes: w.max_disk_bytes,
                    models_ready: w.models_ready.iter().cloned().collect(),
                    region: w.region.clone(),
                    latency_ms: 1.5,
                    external_cost_milli_per_token: 200,
                    supports_verified: true,
                    accepting_external: w.contribution_policy.enabled,
                    pool_authorizations: w.pool_authorizations.clone(),
                    public_opted_in: w.contribution_policy.public_enabled,
                })
                .collect();
            let eval = latent0_platform::routing::evaluate_placement(&req, &store.state.pools, &store.state.memberships, &store.state.grants, &cands);
            println!("{}", serde_json::to_string_pretty(&eval)?);
            Ok(())
        }
        PoolsCmd::Token { cmd } => match cmd {
            PoolTokenCmd::Create { slug, label } => {
                let pool_id = store
                    .pool_by_slug(&slug)
                    .map(|p| p.id)
                    .with_context(|| format!("pool '{slug}' not found"))?;
                let (tok, raw) = store.create_pool_contribution_token(pool_id, owner_id, &label, None)?;
                println!("{raw}");
                eprintln!(
                    "Created contribution key {} for pool '{}' (shown once). Start contributing with:\n  latent0 contribute --key <KEY>\n  (add --workers 3 to launch multiple workers on one machine)",
                    tok.id, slug
                );
                Ok(())
            }
            PoolTokenCmd::List { slug } => {
                let pool_id = store
                    .pool_by_slug(&slug)
                    .map(|p| p.id)
                    .with_context(|| format!("pool '{slug}' not found"))?;
                println!("{:<38} {:<24} CREATED", "TOKEN ID", "LABEL");
                for t in store
                    .state
                    .pool_contribution_tokens
                    .iter()
                    .filter(|t| t.pool_id == pool_id && t.revoked_at.is_none())
                {
                    println!("{:<38} {:<24} {}", t.id, t.label, t.created_at.to_rfc3339());
                }
                Ok(())
            }
            PoolTokenCmd::Revoke { slug, token_id } => {
                let pool_id = store
                    .pool_by_slug(&slug)
                    .map(|p| p.id)
                    .with_context(|| format!("pool '{slug}' not found"))?;
                let id = uuid::Uuid::parse_str(&token_id).context("invalid token UUID")?;
                ensure!(
                    store.revoke_pool_contribution_token(pool_id, owner_id, id)?,
                    "contribution token {token_id} not found in pool '{slug}'"
                );
                println!("Revoked contribution token {token_id} in pool '{slug}'.");
                Ok(())
            }
        },
    }
}

fn models_cli_cmd(_creds: &Credentials, cmd: Option<ModelsSubCmd>) -> Result<()> {
    let state_path = latent0_sdk::config_dir().join("platform-state.json");
    let mut store = latent0_platform::store::PlatformStore::open(state_path, None)?;
    match cmd.unwrap_or(ModelsSubCmd::List { registry_dir: None }) {
        ModelsSubCmd::List { registry_dir } => {
            let reg = latent0_platform::models::resolve_registry_dir(registry_dir.as_deref());
            let entries = latent0_platform::models::build_catalog(
                None,
                &reg,
                &store.state.enabled_models,
                &store.state.disabled_models,
                &store.state.published_public_models,
                &store.state.model_jobs,
            );
            println!("{:<44} {:<14} {:<10} {}", "MODEL ID", "STATE", "PARAMS", "DISPLAY NAME");
            for e in entries {
                println!(
                    "{:<44} {:<14} {:<10} {}",
                    e.model_id,
                    format!("{:?}", e.state).to_lowercase(),
                    e.parameter_count,
                    e.display_name
                );
            }
            Ok(())
        }
        ModelsSubCmd::Register { model, registry_dir, unfused } => {
            let reg = latent0_platform::models::resolve_registry_dir(registry_dir.as_deref());
            std::fs::create_dir_all(&reg)?;
            // SAFETY: CLI single-threaded before invoking engine registration
            unsafe { std::env::set_var("LATENT0_REGISTRY_DIR", &reg) };
            let mut engine_args = vec!["models".into(), "register".into(), model.clone()];
            if unfused {
                engine_args.push("--unfused".into());
            }
            engine_main(engine_args)?;
            // Record in shared platform state (registration and public publication remain separate!)
            store.state.enabled_models.insert(model.clone());
            store.state.disabled_models.remove(&model);
            store.save()?;
            println!("Registered and enabled '{model}' in {}", reg.display());
            Ok(())
        }
        ModelsSubCmd::Status { model, registry_dir } => {
            let reg = latent0_platform::models::resolve_registry_dir(registry_dir.as_deref());
            let entries = latent0_platform::models::build_catalog(
                None,
                &reg,
                &store.state.enabled_models,
                &store.state.disabled_models,
                &store.state.published_public_models,
                &store.state.model_jobs,
            );
            let entry = entries
                .into_iter()
                .find(|e| e.model_id == model || e.key == model)
                .with_context(|| format!("model '{model}' not found in catalog or registry"))?;
            println!("{}", serde_json::to_string_pretty(&entry)?);
            Ok(())
        }
        ModelsSubCmd::Enable { model, .. } => {
            store.state.enabled_models.insert(model.clone());
            store.state.disabled_models.remove(&model);
            store.save()?;
            println!("Enabled model '{model}'.");
            Ok(())
        }
        ModelsSubCmd::Disable { model, .. } => {
            store.state.disabled_models.insert(model.clone());
            store.save()?;
            println!("Disabled model '{model}' (artifacts preserved on disk).");
            Ok(())
        }
        ModelsSubCmd::Remove { model, .. } => {
            latent0_platform::models::ensure_removable(&model, &store.state.active_job_models)
                .map_err(|e| anyhow::anyhow!(e))?;
            store.state.enabled_models.remove(&model);
            store.state.disabled_models.remove(&model);
            store.save()?;
            println!("Removed model '{model}' from local registry state.");
            Ok(())
        }
    }
}

/// The model to run: --model, else the API's default (first listed).
fn pick_model(api: &Api, model: Option<String>) -> Result<String> {
    if let Some(m) = model {
        // a catalog key or an HF id: the API resolves either to the canonical id; an explicit
        // HF id (`org/name`) also works offline (local-first runs need no API)
        return match api.quote(Some(&m), 1, 1) {
            Ok(q) => Ok(q.model),
            Err(_) if m.split('/').count() == 2 => Ok(m),
            Err(e) => Err(e),
        };
    }
    if let Ok(m) = std::env::var("LATENT0_MODEL") {
        if !m.is_empty() {
            return Ok(m);
        }
    }
    // the API's default model, resolved to its canonical id (catalog keys map to HF ids)
    Ok(api.quote(None, 1, 1)?.model)
}

fn registry_key(explicit: Option<String>, api_url: &str) -> Result<String> {
    if let Some(k) = explicit.or_else(|| std::env::var("LATENT0_COORDINATOR_PUBKEY").ok().filter(|k| !k.is_empty())) {
        return Ok(k.trim().to_owned());
    }
    let is_local_api = api_url.contains("127.0.0.1") || api_url.contains("localhost") || api_url.contains("[::1]");
    let explicit_reg_dir = std::env::var("LATENT0_REGISTRY_DIR").ok().is_some_and(|v| !v.trim().is_empty());
    if explicit_reg_dir || is_local_api {
        let dir = latent0_engine::registry::default_dir();
        if let Ok(k) = std::fs::read_to_string(dir.join("coordinator.pub")) {
            let k = k.trim();
            if !k.is_empty() {
                return Ok(k.to_owned());
            }
        }
    }
    Ok(latent0_sdk::profile::DEFAULT_COORDINATOR_PUBKEY.to_owned())
}

/// S8: offer RAM as slots of about 2 GiB, so the scheduler can place several small pieces on a
/// bigger machine (piece boundaries are common to all parties; memory is per slot).
fn auto_slots(memory_mib: u64) -> usize {
    ((memory_mib / 2048) as usize).clamp(1, 8)
}

/// Default RAM budget for `latent0 contribute`: 50% of available RAM (clamped 2..64 GiB),
/// using Linux `/proc/meminfo` or macOS `sysctl`/`vm_stat` so unified-memory Macs use their RAM.
fn auto_memory_mib() -> u64 {
    let avail = latent0_verify::meminfo("MemAvailable:");
    if avail == 0 {
        return 2048;
    }
    ((avail >> 20) / 2).clamp(2048, 65536)
}

/// Default CPU threads for `latent0 contribute`: all cores minus 1 for OS responsiveness (min 1).
fn auto_threads(cores: usize) -> usize {
    if cores <= 2 { cores.max(1) } else { cores - 1 }
}

fn contributor_config(creds: &Credentials, a: &ContributeArgs) -> Result<ContributorConfig> {
    let name = a.name.clone().unwrap_or_else(|| std::env::var("HOSTNAME").ok().filter(|h| !h.is_empty()).unwrap_or_else(|| "My Computer".into()));
    let slug: String = name.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '-' }).collect();
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2);
    let memory_mib = a.memory_mib.unwrap_or_else(auto_memory_mib);
    let cache_mib = a.cache_mib.unwrap_or_else(|| memory_mib.saturating_mul(2).max(4096));
    let gpu = match a.gpu.as_deref().map(str::trim) {
        Some(v) if v.is_empty() || v == "0" || v.eq_ignore_ascii_case("none") || v.eq_ignore_ascii_case("cpu") || v.eq_ignore_ascii_case("off") => None,
        Some(v) => Some(v.to_string()),
        None => Some("auto".into()),
    };
    Ok(ContributorConfig {
        api_url: creds.api_url.clone(),
        token: creds.contribute_token.clone().context("no contribution key: run `latent0 login`, pass `--key <KEY>`, or pass `--public` to volunteer anonymously")?,
        coordinator_url: creds.coordinator()?,
        name,
        group: a.group.clone(),
        connected_pools: a.pool.iter().skip(1).filter(|p| p.as_str() != "public").cloned().collect(),
        data_dir: latent0_sdk::config_dir().join("contributors").join(slug),
        threads: a.threads.unwrap_or_else(|| auto_threads(cores)),
        slots: a.slots.unwrap_or_else(|| auto_slots(memory_mib)),
        memory_limit_bytes: memory_mib << 20,
        cache_limit_bytes: cache_mib << 20,
        gpu,
        registry_public_key: registry_key(a.registry_key.clone(), &creds.api_url)?,
        network_pool: !a.private,
        operator: a.operator.clone(),
        shared_cache_dir: a
            .shared_cache_dir
            .clone()
            .or_else(|| Some(latent0_sdk::config_dir().join("shared-shard-cache"))),
        region: a.region.clone().or_else(|| std::env::var("LATENT0_REGION").ok().filter(|r| !r.is_empty())),
        direct_listen: a.direct_listen.clone().or_else(|| std::env::var("LATENT0_DIRECT_LISTEN").ok().filter(|v| !v.is_empty())),
        direct_url: a.direct_url.clone().or_else(|| std::env::var("LATENT0_DIRECT_URL").ok().filter(|v| !v.is_empty())),
        auto_upgrade: !a.no_auto_upgrade && latent0_sdk::updater::auto_upgrade_enabled(),
    })
}

fn log_ts() -> String {
    chrono::Local::now().format("%H:%M:%S").to_string()
}

fn print_contributor_event(e: ContributorEvent) {
    let ts = log_ts();
    match e {
        ContributorEvent::Registered { worker_id } => {
            eprintln!("[{ts}] ✓ Connected to network as {worker_id} (encrypted Noise NK identity pinned)");
        }
        ContributorEvent::RelayReady { slots } => {
            eprintln!(
                "[{ts}] ✓ Relay ready ({slots} concurrent session slot{}; waiting for verified inference jobs)",
                if slots == 1 { "" } else { "s" }
            );
        }
        ContributorEvent::Status { worker_id, message } => {
            eprintln!("[{ts}] • [{worker_id}] {message}");
        }
        ContributorEvent::SessionDone { ok: true, .. } => {
            eprintln!("[{ts}] ✓ Compute session verified & settled by requester client");
        }
        ContributorEvent::SessionDone { ok: false, error } => {
            eprintln!("[{ts}] ✗ Compute session failed: {}", error.unwrap_or_default());
        }
        ContributorEvent::Credits { available, delta } if delta > 0 => {
            eprintln!("[{ts}] ✓ Earned +{delta} credits (balance: {available})");
        }
        ContributorEvent::Credits { .. } => {}
        ContributorEvent::UpgradeRequested(dir) => {
            eprintln!("[{ts}] ↑ Coordinator requested signed upgrade to latent0 {}", dir.version);
        }
        ContributorEvent::Warning(w) => eprintln!("[{ts}] ! {w}"),
    }
}

/// Start a contributor whose events print in the background; keeps it alive in `slot`.
fn start_background_contributor(creds: &Credentials, opts: &ContributeOpts, slot: &mut Option<Contributor>, quiet_credits: bool) -> Result<()> {
    let args = ContributeArgs {
        name: opts.contribute_name.clone(),
        key: Vec::new(),
        workers: 1,
        pool: Vec::new(),
        public: true,
        only_when_idle: true,
        max_cpu_percent: 50,
        group: None,
        threads: None,
        memory_mib: Some(2048),
        cache_mib: Some(4096),
        slots: None,
        gpu: Some("auto".into()),
        private: false,
        registry_key: None,
        operator: None,
        shared_cache_dir: None,
        region: None,
        direct_listen: None,
        direct_url: None,
        install_service: false,
        uninstall_service: false,
        no_auto_upgrade: false,
    };
    let cfg = contributor_config(creds, &args)?;
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for e in rx {
            // during an earn-then-run wait the run loop reports credit changes itself
            if quiet_credits && matches!(e, ContributorEvent::Credits { .. }) {
                continue;
            }
            print_contributor_event(e);
        }
    });
    *slot = Some(Contributor::start(cfg, Some(tx))?);
    Ok(())
}

fn prepare_client(api: &Api, model: Option<String>) -> Result<(String, PrivateClient)> {
    prepare_client_with(api, model, &DraftArgs::default())
}

fn prepare_client_with(api: &Api, model: Option<String>, draft: &DraftArgs) -> Result<(String, PrivateClient)> {
    draft.apply_env();
    let model = pick_model(api, model)?;
    eprintln!("Preparing the private client for {model} (verifying the signed model kernel)...");
    // the CLI serves one local user: reuse its own prefix KV across turns
    let client = PrivateClient::prepare_with_draft(&model, &draft.options())?.with_prefix_cache(Some("local".into()));
    Ok((model, client))
}

/// Decode and speculative-decoding statistics of one client report (`--stats`).
fn print_decode_stats(r: &serde_json::Value, completion_tokens: usize) {
    let st = &r["stats"];
    let per_tok: Vec<f64> = st["per_generated_token_wall_s"].as_array().into_iter().flatten().filter_map(|v| v.as_f64()).collect();
    let decode_s: f64 = per_tok.iter().sum();
    // the first token comes from the prefill pass; the decode passes produce the rest
    let decode_tokens = completion_tokens.saturating_sub(1);
    let d = &r["decode"];
    let passes = d["passes"].as_u64().unwrap_or(0);
    let mut line = format!(
        "decode: prefill {:.2}s | {} tokens after the first in {:.2}s",
        st["prefill_wall_s"].as_f64().unwrap_or(0.0),
        decode_tokens,
        decode_s
    );
    if decode_tokens > 0 && decode_s > 0.0 {
        line.push_str(&format!(" ({:.2} tok/s, {:.0} ms/tok)", decode_tokens as f64 / decode_s, 1e3 * decode_s / decode_tokens as f64));
    }
    line.push_str(&format!(" | passes {passes} | end-to-end {:.2} tok/s", completion_tokens as f64 / st["wall_s"].as_f64().unwrap_or(f64::INFINITY)));
    eprintln!("{line}");
    match (r["draft_model"].as_str(), r["draft_active"].as_bool().unwrap_or(false)) {
        (Some(m), true) => eprintln!(
            "speculative: draft {m} ({}) | k {} (width {}{}) | proposed {} accepted {} ({}) | {} tokens/pass",
            r["draft_kind"].as_str().unwrap_or("?"),
            r["draft_k"],
            d["width"],
            if r["draft_k_fixed"].as_bool() == Some(true) { ", fixed" } else { ", adaptive" },
            d["proposed"],
            d["accepted"],
            r["acceptance_rate"].as_f64().map_or("n/a".into(), |a| format!("{:.0}%", a * 100.0)),
            r["avg_tokens_per_pass"].as_f64().map_or("n/a".into(), |a| format!("{a:.2}")),
        ),
        (Some(m), false) => eprintln!("speculative: draft {m} loaded but not used this session (k = 0 at the measured costs, or structured output)"),
        (None, _) => eprintln!("speculative: off (draft_model none)"),
    }
    if let Some(ss) = st.get("secret_sharing").filter(|v| !v.is_null()) {
        let embed_mode = ss["embedding_mode"].as_str().unwrap_or("local");
        let static_mb = ss["static_client_bytes"].as_u64().unwrap_or(0) as f64 / 1e6;
        let pir_up = ss["pir_bytes_up"].as_u64().unwrap_or(0);
        let pir_down = ss["pir_bytes_down"].as_u64().unwrap_or(0);
        let pir_ms = ss["pir_wall_s"].as_f64().unwrap_or(0.0) * 1e3;
        let v = &ss["verified"];
        let fv_sets = v["dist_fv_sets_generated"].as_u64().unwrap_or(0);
        let fv_up_mb = v["dist_fv_bytes_up"].as_u64().unwrap_or(0) as f64 / 1e6;
        let fv_down_mb = v["dist_fv_bytes_down"].as_u64().unwrap_or(0) as f64 / 1e6;
        let vmode = if fv_sets > 0 { "dist-fv" } else { "centralized" };
        eprintln!(
            "lightweight: verify={vmode} (prep up {fv_up_mb:.2} MB / down {fv_down_mb:.2} MB) | embed={embed_mode} (up {:.1} KB / down {:.1} KB, {pir_ms:.1} ms) | static={static_mb:.2} MB | lm_head={}",
            pir_up as f64 / 1e3,
            pir_down as f64 / 1e3,
            if latent0_engine::ss::local_lm_head_enabled() { "local" } else { "remote" }
        );
    }
}

fn print_run_event(e: RunEvent) {
    match e {
        RunEvent::Balance { available, required } => {
            eprintln!("Available: {available} credits\nEstimated cost: up to {required} credits");
            if available < required {
                eprintln!("Insufficient credits.");
            }
        }
        RunEvent::Contributing => eprintln!("Starting contribution..."),
        RunEvent::Earned { delta, available, required } => {
            if delta > 0 {
                eprintln!("✓ Compute task completed: +{delta} credits ({available}/{required})");
            } else {
                eprintln!("Credits changed: {delta} (available {available})");
            }
            if available >= required {
                eprintln!("Balance sufficient. Running prompt...");
            }
        }
        RunEvent::Waiting { available, required, elapsed } => eprintln!("… waiting for verified work: {available}/{required} credits after {:.0}s", elapsed.as_secs_f64()),
        RunEvent::WaitingForWorkers { reason, elapsed } => eprintln!("… waiting for workers ({:.0}s): {reason}", elapsed.as_secs_f64()),
        RunEvent::Running { workers: 1, .. } => eprintln!("Running on 1 verified own-pool worker (single-node mode; start 2+ workers for multi-party secret sharing)...\n"),
        RunEvent::Running { workers, .. } => eprintln!("Running privately on {workers} verified workers...\n"),
        RunEvent::Settled { charged, released, pending_attestation: false } => eprintln!("\n✓ Complete: charged {charged} credits ({released} released)"),
        RunEvent::Settled { charged, pending_attestation: true, .. } => eprintln!("\n✓ Complete: {charged} credits claimed; the final charge follows when the workers' attested replies arrive (never above the reservation)"),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_once(creds: &Credentials, api: &Api, client: &PrivateClient, model: &str, prompt: &str, max_tokens: usize, contribute: &ContributeOpts, contributor: &mut Option<Contributor>, stats: bool, report: Option<&std::path::Path>, image: Option<Vec<u8>>) -> Result<Option<String>> {
    let coordinator = creds.coordinator()?;
    let mut start = || -> Result<()> {
        if contributor.is_none() {
            start_background_contributor(creds, contribute, contributor, true)?;
        }
        Ok(())
    };
    let mut out = std::io::stdout();
    let mut text = String::new();
    let outcome = latent0_sdk::run_prompt(
        api,
        &coordinator,
        client,
        prompt,
        RunOptions {
            model: Some(model.to_owned()),
            max_tokens,
            start_contributing: if contribute.contribute { Some(&mut start) } else { None },
            max_wait: contribute.max_wait,
            poll: Duration::from_secs(2),
            image,
            json_schema: None,
        },
        &mut print_run_event,
        &mut |delta| {
            text.push_str(delta);
            out.write_all(delta.as_bytes())?;
            out.flush()?;
            Ok(())
        },
    )?;
    finish_run(outcome, text, contribute, stats, report)
}

/// Print and report a finished run (in-process or through the background client).
fn finish_run(outcome: RunOutcome, text: String, contribute: &ContributeOpts, stats: bool, report: Option<&std::path::Path>) -> Result<Option<String>> {
    match outcome {
        RunOutcome::Completed { completion, settlement, waited } => {
            println!();
            if let Some(path) = report {
                let r = serde_json::json!({"report": completion.report, "settlement": settlement, "credit_wait_s": waited.as_secs_f64(), "wall_s": completion.wall_s, "prompt_tokens": completion.prompt_tokens, "completion_tokens": completion.completion_tokens, "text": completion.text});
                std::fs::write(path, serde_json::to_vec_pretty(&r)?)?;
            }
            if stats && completion.report["local"].as_bool() == Some(true) {
                let st = &completion.report["stats"];
                eprintln!(
                    "local: the whole model ran on this device (nothing sent, nothing charged) | prompt {} tokens, generated {} | prefill {:.2}s | decode {:.1} tok/s | wall {:.2}s",
                    completion.prompt_tokens,
                    completion.completion_tokens,
                    st["prefill_wall_s"].as_f64().unwrap_or(0.0),
                    st["decode_tok_s"].as_f64().unwrap_or(0.0),
                    completion.wall_s
                );
            } else if stats {
                let r = &completion.report;
                let v = &r["stats"]["secret_sharing"]["verified"];
                eprintln!(
                    "prompt {} tokens, generated {} | wall {:.2}s | rounds {} | receipts verified {} rejected {} | Freivalds checks on every outsourced map | workers paid: {}",
                    completion.prompt_tokens,
                    completion.completion_tokens,
                    completion.wall_s,
                    r["stats"]["round_trips"],
                    v["receipts_verified"],
                    v["receipts_rejected"],
                    completion.worker_usage.len()
                );
                print_decode_stats(r, completion.completion_tokens);
            }
            Ok(Some(text))
        }
        RunOutcome::InsufficientCredits { available, required, waited } => {
            eprintln!(
                "Insufficient credits: {available} available, {required} required{}. Nothing was charged.",
                if contribute.contribute { format!(" after contributing for {:.0}s", waited.as_secs_f64()) } else { String::new() }
            );
            if !contribute.contribute {
                eprintln!("Add --contribute to earn credits with this machine's spare compute, then run automatically.");
            }
            std::process::exit(3)
        }
    }
}

/// Resolve short model keys (e.g. `smollm2-135m`, `qwen2.5-0.5b`) or HF IDs for local terminal inference.
fn resolve_local_model_id(requested: Option<&str>) -> String {
    let raw = requested
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| std::env::var("LATENT0_MODEL").ok().filter(|v| !v.trim().is_empty()))
        .unwrap_or_else(|| "HuggingFaceTB/SmolLM2-135M-Instruct".to_owned());
    let reg = latent0_platform::models::resolve_registry_dir(None);
    let catalog = latent0_platform::models::build_catalog(
        None,
        &reg,
        &std::collections::BTreeSet::new(),
        &std::collections::BTreeSet::new(),
        &std::collections::BTreeSet::new(),
        &[],
    );
    catalog
        .into_iter()
        .find(|m| m.key.eq_ignore_ascii_case(&raw) || m.model_id.eq_ignore_ascii_case(&raw))
        .map(|m| m.model_id)
        .unwrap_or(raw)
}

fn format_local_chatml(messages: &[(String, String)], model_id: &str) -> String {
    let mut out = String::new();
    if !messages.iter().any(|(r, _)| r == "system") {
        let sys = if model_id.starts_with("Qwen/") {
            "You are a helpful, concise assistant."
        } else {
            "You are a helpful, concise AI assistant."
        };
        out.push_str("<|im_start|>system\n");
        out.push_str(sys);
        out.push_str("<|im_end|>\n");
    }
    for (role, content) in messages {
        out.push_str("<|im_start|>");
        out.push_str(role);
        out.push('\n');
        out.push_str(content);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

/// Standalone local verified inference (0 tokens, 0 credits, streaming directly to stdout).
fn run_local_verified_turn(
    model_id: &str,
    messages: &[(String, String)],
    max_tokens: usize,
    stats: bool,
) -> Result<String> {
    use std::io::BufRead;
    use std::process::{Command, Stdio};

    let reg_dir = latent0_platform::models::resolve_registry_dir(None);
    let aliases_path = reg_dir.join("aliases.json");
    let mut verified = false;
    let mut unfused = false;
    if let Ok(raw) = std::fs::read_to_string(&aliases_path) {
        if let Ok(map) = serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(&raw) {
            if map.contains_key(&format!("{model_id}#fused")) {
                verified = true;
            } else if map.contains_key(&format!("{model_id}#unfused")) {
                verified = true;
                unfused = true;
            }
        }
    }

    let templated = format_local_chatml(messages, model_id);
    let exe = std::env::current_exe().context("locate latent0 executable")?;
    let mut cmd = Command::new(&exe);
    cmd.arg("engine")
        .arg("generate")
        .arg(&templated)
        .arg("--shares")
        .arg("4")
        .arg("--threshold")
        .arg("2")
        .arg("--freivalds")
        .arg("--max-new-tokens")
        .arg(max_tokens.to_string())
        .arg("--stream-jsonl");
    if verified {
        cmd.arg("--verified");
    }
    if unfused {
        cmd.arg("--unfused");
    }
    cmd.env("LATENT0_MODEL", model_id);
    cmd.env("LATENT0_REGISTRY_DIR", &reg_dir);
    cmd.stdout(Stdio::piped());
    cmd.stderr(if stats { Stdio::inherit() } else { Stdio::piped() });

    let t0 = std::time::Instant::now();
    let mut child = cmd.spawn().context("start local verified inference engine")?;
    let stdout = child.stdout.take().context("capture engine stdout")?;
    let reader = std::io::BufReader::new(stdout);

    let mut out = std::io::stdout();
    let mut reply = String::new();
    let mut chunks = 0usize;
    let mut stopped = false;

    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if !trimmed.starts_with('{') {
            continue;
        }
        let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed) else {
            continue;
        };
        if v.get("type").and_then(|t| t.as_str()) != Some("token") {
            continue;
        }
        let Some(chunk) = v.get("text").and_then(|t| t.as_str()) else {
            continue;
        };
        if stopped {
            continue;
        }
        let mut clean = chunk;
        for stop in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>"] {
            if let Some(idx) = clean.find(stop) {
                clean = &clean[..idx];
                stopped = true;
            }
        }
        if !clean.is_empty() {
            out.write_all(clean.as_bytes())?;
            out.flush()?;
            reply.push_str(clean);
            chunks += 1;
        }
    }

    let status = child.wait()?;
    if !status.success() && reply.is_empty() {
        let mut err_msg = String::new();
        if let Some(mut se) = child.stderr.take() {
            let _ = std::io::Read::read_to_string(&mut se, &mut err_msg);
        }
        anyhow::bail!(
            "local inference failed (model {model_id}): {}",
            err_msg.lines().last().unwrap_or("engine exited with error")
        );
    }
    println!();
    if stats {
        eprintln!(
            "local verified (Shamir t=2/n=4 + Freivalds) | model {model_id} | chunks {chunks} | wall {:.2}s | credits 0",
            t0.elapsed().as_secs_f64()
        );
    }
    Ok(reply)
}

fn run_cmd(creds: &Credentials, a: RunArgs) -> Result<()> {
    let prompt = match a.prompt {
        Some(p) => p,
        None => {
            let mut s = String::new();
            std::io::Read::read_to_string(&mut std::io::stdin(), &mut s)?;
            s
        }
    };
    ensure!(!prompt.trim().is_empty(), "empty prompt");
    // No API token? Run 100% locally on this machine right away (0 tokens, 0 credits).
    if creds.inference_token.is_none() && creds.explicit_token.is_none() && !a.hosted && !a.contribute.contribute {
        let model_id = resolve_local_model_id(a.model.model.as_deref());
        let mut messages = Vec::new();
        if let Some(s) = a.system {
            messages.push(("system".into(), s));
        }
        messages.push(("user".into(), prompt));
        if a.draft.explicit() {
            eprintln!("note: --draft applies to the private client of signed-in runs; this local research run decodes without a draft");
        }
        let _ = run_local_verified_turn(&model_id, &messages, a.model.max_tokens, a.stats)?;
        return Ok(());
    }
    let api = creds.inference_api()?;
    if !use_local_inference(a.local, a.hosted) && !a.contribute.contribute {
        let draft_field = a.draft.hosted_field();
        let mut messages = Vec::new();
        if let Some(s) = a.system {
            messages.push(serde_json::json!({"role": "system", "content": s}));
        }
        if let Some(ref img_path) = a.image {
            use base64::Engine;
            let bytes = std::fs::read(img_path).with_context(|| format!("read image {}", img_path.display()))?;
            let mime = if bytes.starts_with(b"\x89PNG") { "image/png" } else { "image/jpeg" };
            let url = format!("data:{mime};base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes));
            messages.push(serde_json::json!({
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": url}},
                    {"type": "text", "text": prompt}
                ]
            }));
        } else {
            messages.push(serde_json::json!({"role": "user", "content": prompt}));
        }
        let mut req = serde_json::json!({
            "messages": messages,
            "max_tokens": a.model.max_tokens,
            "stream": true,
        });
        if let Some(d) = draft_field {
            req["draft"] = serde_json::json!(d);
        }
        if let Some(m) = a.model.model.or_else(|| std::env::var("LATENT0_MODEL").ok().filter(|v| !v.is_empty())) {
            req["model"] = serde_json::json!(m);
        }
        let t0 = std::time::Instant::now();
        let mut out = std::io::stdout();
        let res = api.chat_completions_stream(&req, &mut |delta| {
            out.write_all(delta.as_bytes())?;
            out.flush()?;
            Ok(())
        })?;
        let wall_s = t0.elapsed().as_secs_f64();
        println!();
        if let Some(path) = a.report.as_deref() {
            let r = serde_json::json!({
                "mode": "hosted",
                "api_url": creds.api_url,
                "model": res.model,
                "finish_reason": res.finish_reason,
                "wall_s": wall_s,
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "text": res.text,
                "latent0": res.latent0,
                "report": res.latent0.get("report").cloned().unwrap_or_else(|| serde_json::json!({
                    "stats": {
                        "wall_s": res.latent0["wall_s"].as_f64().unwrap_or(wall_s),
                        "prefill_wall_s": res.latent0["prefill_wall_s"],
                        "round_trips": res.latent0["round_trips"],
                        "prompt_tokens": res.prompt_tokens,
                        "generated_tokens": res.completion_tokens,
                        "secret_sharing": {
                            "verified": {
                                "receipts_verified": res.latent0["receipts_verified"],
                                "receipts_rejected": res.latent0["receipts_rejected"],
                            }
                        }
                    }
                })),
            });
            std::fs::write(path, serde_json::to_vec_pretty(&r)?)?;
        }
        if a.stats {
            print_hosted_stats(&creds.api_url, &res, wall_s);
        }
        return Ok(());
    }
    eprintln!("Checking balance...");
    // repeat runs: a per-user background client keeps the private client prepared (no
    // seconds of kernel verification / draft loading per run); in-process otherwise
    if a.image.is_none() && !a.contribute.contribute {
        let model = pick_model(&api, a.model.model.clone())?;
        let mut messages = Vec::new();
        if let Some(sys) = &a.system {
            messages.push(ChatMessage { role: "system".into(), content: sys.clone() });
        }
        messages.push(ChatMessage { role: "user".into(), content: prompt.clone() });
        let templated = latent0_sdk::chat_prompt(&model, &messages);
        let token = creds.inference_token.clone().unwrap_or_default();
        let mut text = String::new();
        let mut out = std::io::stdout();
        let r = client_daemon::run_via_daemon(&creds.api_url, &token, &creds.coordinator()?, &model, &templated, a.model.max_tokens, a.draft.draft.as_deref(), a.draft.draft_k, &mut print_run_event, &mut |delta| {
            text.push_str(delta);
            out.write_all(delta.as_bytes())?;
            out.flush()?;
            Ok(())
        });
        match r {
            Ok(Some(outcome)) => {
                finish_run(outcome, text, &a.contribute, a.stats, a.report.as_deref())?;
                return Ok(());
            }
            Ok(None) => {}
            Err(e) if text.is_empty() => eprintln!("note: background client unavailable ({e:#}); running in this process"),
            Err(e) => return Err(e),
        }
    }
    let (model, client) = prepare_client_with(&api, a.model.model, &a.draft)?;
    let mut messages = Vec::new();
    if let Some(s) = a.system {
        messages.push(ChatMessage { role: "system".into(), content: s });
    }
    messages.push(ChatMessage { role: "user".into(), content: prompt });
    let image = match &a.image {
        Some(path) => Some(std::fs::read(path).with_context(|| format!("read image {}", path.display()))?),
        None => None,
    };
    ensure!(image.is_none() || client.vision().is_some(), "--image needs a vision-language model (e.g. --model HuggingFaceTB/SmolVLM-256M-Instruct)");
    let templated = client.prompt(&messages, image.is_some());
    let mut contributor = None;
    run_once(creds, &api, &client, &model, &templated, a.model.max_tokens, &a.contribute, &mut contributor, a.stats, a.report.as_deref(), image)?;
    if let Some(c) = contributor {
        c.stop();
    }
    Ok(())
}

/// Plaintext reference for research and tests (no network, no credits): the same prompt
/// templating and output constraint as `serve`, on the public model in plaintext.
/// The plaintext reference model: in RAM when its f32 weights fit in half of the available
/// memory, otherwise streamed layer by layer from the checkpoint (`LATENT0_REFERENCE_STREAM`
/// = 1 / 0 forces either).
fn reference_model(model: &str) -> Result<latent0::model::PublicModel> {
    let stream = match std::env::var("LATENT0_REFERENCE_STREAM").ok().as_deref() {
        Some("1") => true,
        Some("0") => false,
        _ => {
            let avail = {
                let b = latent0_verify::meminfo("MemAvailable:");
                if b > 0 { b } else { u64::MAX }
            };
            latent0::model::f32_weight_bytes(model)? > avail / 2
        }
    };
    if stream {
        eprintln!("reference: streaming {model} layer by layer (larger than half the available RAM)");
        latent0::model::load_streamed_model(model)
    } else {
        latent0::model::load_public_model(model)
    }
}

fn reference_cmd() -> Result<()> {
    let mut input = String::new();
    std::io::Read::read_to_string(&mut std::io::stdin(), &mut input)?;
    let req: serde_json::Value = serde_json::from_str(&input).context("stdin must be JSON")?;
    let model = req["model"].as_str().context("model (a Hugging Face id) is required")?;
    // raw mode (architecture checks against other implementations): an untemplated prompt
    if let Some(prompt) = req["prompt"].as_str() {
        let public = reference_model(model)?;
        let max = req["max_tokens"].as_u64().unwrap_or(8) as usize;
        let (text, ids, stopped) = latent0_engine::daemon::reference_generate(&public, prompt, max, None)?;
        println!("{}", serde_json::json!({"model": model, "prompt_ids": public.tokenize(prompt)?, "ids": ids, "text": text, "stopped": stopped}));
        return Ok(());
    }
    let (chat, decision) = if req["decision"].is_object() {
        let d = latent0_sdk::openai::parse_decision(&req["decision"]).map_err(|m| anyhow::anyhow!(m))?;
        (d.chat(), Some(d))
    } else {
        (latent0_sdk::openai::parse_chat(&req["chat"]).map_err(|m| anyhow::anyhow!(m))?, None)
    };
    ensure!(chat.image.is_none(), "the plaintext reference does not take images");
    let public = reference_model(model)?;
    let prompt = latent0_sdk::chat_prompt(model, &chat.model_messages());
    let schema = chat.schema().map(latent0_engine::constrain::Schema::new).transpose()?;
    let t = std::time::Instant::now();
    let (text, ids, stopped) = latent0_engine::daemon::reference_generate(&public, &prompt, chat.max_tokens, schema.as_ref())?;
    let mut out = serde_json::json!({"model": model, "text": text, "completion_tokens": ids.len(), "stopped": stopped, "wall_s": t.elapsed().as_secs_f64()});
    let (message, finish) = chat.message(&text, if stopped { "stop" } else { "length" });
    out["message"] = message;
    out["finish_reason"] = finish.into();
    if let Some(d) = decision {
        let v: serde_json::Value = serde_json::from_str(&text).unwrap_or_default();
        out["decision"] = v["decision"].clone();
        out["options"] = serde_json::json!(d.options);
    }
    println!("{out}");
    Ok(())
}

fn decide_cmd(creds: &Credentials, a: DecideArgs) -> Result<()> {
    let api = creds.inference_api()?;
    let mut req = serde_json::json!({"input": a.input, "options": a.options, "explain": a.explain});
    if let Some(i) = &a.instructions {
        req["instructions"] = i.clone().into();
    }
    if let Some(p) = &a.image {
        use base64::Engine;
        let bytes = std::fs::read(p).with_context(|| format!("read image {}", p.display()))?;
        let mime = if bytes.starts_with(b"\x89PNG") { "image/png" } else { "image/jpeg" };
        req["image"] = format!("data:{mime};base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes)).into();
    }
    let d = latent0_sdk::openai::parse_decision(&req).map_err(|m| anyhow::anyhow!(m))?;
    if !use_local_inference(a.local, a.hosted) {
        let chat = d.chat();
        let img_url = req["image"].as_str().map(str::to_owned);
        let mut msgs: Vec<serde_json::Value> = chat
            .model_messages()
            .into_iter()
            .map(|m| serde_json::json!({"role": m.role, "content": m.content}))
            .collect();
        if let Some(url) = img_url {
            if let Some(last_user) = msgs.iter_mut().rev().find(|m| m["role"] == "user") {
                let text = last_user["content"].as_str().unwrap_or("").to_owned();
                last_user["content"] = serde_json::json!([
                    {"type": "image_url", "image_url": {"url": url}},
                    {"type": "text", "text": text}
                ]);
            }
        }
        let mut body = serde_json::json!({
            "messages": msgs,
            "max_tokens": chat.max_tokens,
            "stream": false,
        });
        if let Some(schema) = chat.schema() {
            body["response_format"] = serde_json::json!({
                "type": "json_schema",
                "json_schema": {"name": "decision", "strict": true, "schema": schema}
            });
        }
        if let Some(m) = a.model.or_else(|| std::env::var("LATENT0_MODEL").ok().filter(|v| !v.is_empty())) {
            body["model"] = serde_json::json!(m);
        }
        let res = api.chat_completions_stream(&body, &mut |_| Ok(()))?;
        let comp = latent0_sdk::Completion {
            text: res.text,
            prompt_tokens: res.prompt_tokens as usize,
            completion_tokens: res.completion_tokens as usize,
            finish_reason: if res.finish_reason.is_empty() { "stop".into() } else { res.finish_reason },
            worker_usage: Vec::new(),
            wall_s: 0.0,
            report: res.latent0,
        };
        let r = d.response(&res.model, &comp);
        if a.json {
            println!("{}", serde_json::to_string_pretty(&r)?);
        } else {
            println!("{}", r["decision"].as_str().unwrap_or(""));
            if let Some(reason) = r["reason"].as_str() {
                eprintln!("reason: {reason}");
            }
        }
        return Ok(());
    }
    let (model, client) = prepare_client(&api, a.model.clone())?;
    let coordinator = creds.coordinator()?;
    match run_chat(&api, &coordinator, &client, &model, &d.chat(), &mut |_| Ok(()))? {
        Ok(c) => {
            let r = d.response(&model, &c);
            if a.json {
                println!("{}", serde_json::to_string_pretty(&r)?);
            } else {
                println!("{}", r["decision"].as_str().unwrap_or(""));
                if let Some(reason) = r["reason"].as_str() {
                    eprintln!("reason: {reason}");
                }
            }
            Ok(())
        }
        Err((_, body)) => bail!("{}", body["error"]["message"].as_str().unwrap_or("request refused")),
    }
}

fn do_cmd(creds: &Credentials, a: DoArgs) -> Result<()> {
    let api = creds.inference_api()?;
    let root = std::env::current_dir()?.canonicalize()?;
    let mut policy = agent::Policy { allow_write: a.allow_write || a.yes, allow_run: a.allow_run || a.yes, interactive: !a.non_interactive && std::io::IsTerminal::is_terminal(&std::io::stdin()) };
    let hosted = !use_local_inference(a.local, a.hosted) && !a.contribute.contribute;
    let model_override = a.model.clone().or_else(|| std::env::var("LATENT0_MODEL").ok().filter(|v| !v.is_empty()));
    let (model, local_state) = if hosted {
        let m = model_override.clone().unwrap_or_else(|| "default".into());
        (m, None)
    } else {
        let (m, client) = prepare_client(&api, a.model.clone())?;
        let coordinator = creds.coordinator()?;
        (m, Some((client, coordinator)))
    };
    let mut contributor = None;
    let mut spent_steps = 0usize;
    let mut generate = |messages: &[ChatMessage], schema: &serde_json::Value| -> Result<String> {
        spent_steps += 1;
        if let Some((ref client, ref coordinator)) = local_state {
            let prompt = client.prompt(messages, false);
            let mut start = || -> Result<()> {
                if contributor.is_none() {
                    start_background_contributor(creds, &a.contribute, &mut contributor, true)?;
                }
                Ok(())
            };
            let opts = RunOptions {
                model: Some(model.clone()),
                max_tokens: a.max_tokens,
                start_contributing: if a.contribute.contribute { Some(&mut start) } else { None },
                max_wait: a.contribute.max_wait,
                poll: Duration::from_secs(2),
                image: None,
                json_schema: Some(schema.clone()),
            };
            match latent0_sdk::run_prompt(&api, coordinator, client, &prompt, opts, &mut |e| if !matches!(e, RunEvent::Running { .. } | RunEvent::Settled { .. } | RunEvent::Balance { .. }) { print_run_event(e) }, &mut |_| Ok(()))? {
                RunOutcome::Completed { completion, .. } => Ok(completion.text),
                RunOutcome::InsufficientCredits { available, required, .. } => bail!("insufficient credits for the next step: {available} available, {required} required (add --contribute to earn them)"),
            }
        } else {
            let msgs: Vec<serde_json::Value> = messages
                .iter()
                .map(|m| serde_json::json!({"role": m.role, "content": m.content}))
                .collect();
            let mut body = serde_json::json!({
                "messages": msgs,
                "max_tokens": a.max_tokens,
                "stream": false,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "agent_step", "strict": true, "schema": schema}
                }
            });
            if let Some(ref m) = model_override {
                body["model"] = serde_json::json!(m);
            }
            let res = api.chat_completions_stream(&body, &mut |_| Ok(()))?;
            Ok(res.text)
        }
    };
    let mut ask = |what: &str| -> agent::Ask {
        eprint!("Allow: {what}? [y/N/a=always] ");
        let _ = std::io::stderr().flush();
        let mut l = String::new();
        if std::io::stdin().read_line(&mut l).is_err() {
            return agent::Ask::No;
        }
        match l.trim().to_ascii_lowercase().as_str() {
            "y" | "yes" => agent::Ask::Yes,
            "a" | "always" => agent::Ask::Always,
            _ => agent::Ask::No,
        }
    };
    let mut one = |task: &str, policy: &mut agent::Policy| -> Result<()> {
        eprintln!("Working on: {task}  (model {model}, in {})", root.display());
        let out = agent::run_task(&root, task, policy, a.max_steps, &mut generate, &mut ask, &mut |line| eprintln!("{line}..."))?;
        if out.finished {
            println!("✓ Task complete ({} steps)\n{}", out.steps, out.summary);
        } else {
            println!("✗ {}", out.summary);
        }
        Ok(())
    };
    match &a.task {
        Some(t) => one(t, &mut policy)?,
        None => {
            eprintln!("Interactive agent session in {}. Enter a task (Ctrl-D ends).", root.display());
            let stdin = std::io::stdin();
            loop {
                eprint!("task> ");
                let _ = std::io::stderr().flush();
                let mut l = String::new();
                if stdin.lock().read_line(&mut l)? == 0 {
                    break;
                }
                if !l.trim().is_empty() {
                    if let Err(e) = one(l.trim(), &mut policy) {
                        eprintln!("error: {e:#}");
                    }
                }
            }
        }
    }
    drop(generate);
    if let Some(c) = contributor {
        c.stop();
    }
    let _ = spent_steps;
    Ok(())
}

fn chat_cmd(creds: &Credentials, a: ChatArgs) -> Result<()> {
    if creds.inference_token.is_none() && creds.explicit_token.is_none() && !a.hosted && !a.contribute.contribute {
        let model_id = resolve_local_model_id(a.model.model.as_deref());
        let mut history: Vec<(String, String)> = Vec::new();
        eprintln!("Local verified chat (model: {model_id}, 0 credits). Ctrl-D ends.");
        let stdin = std::io::stdin();
        loop {
            eprint!("> ");
            std::io::stderr().flush()?;
            let mut line = String::new();
            if stdin.lock().read_line(&mut line)? == 0 {
                break;
            }
            let line = line.trim().to_owned();
            if line.is_empty() {
                continue;
            }
            history.push(("user".into(), line));
            match run_local_verified_turn(&model_id, &history, a.model.max_tokens, false) {
                Ok(reply) => history.push(("assistant".into(), reply)),
                Err(e) => {
                    history.pop();
                    eprintln!("Error: {e:#}");
                }
            }
        }
        return Ok(());
    }
    let api = creds.inference_api()?;
    if !use_local_inference(a.local, a.hosted) && !a.contribute.contribute {
        let model_override = a.model.model.or_else(|| std::env::var("LATENT0_MODEL").ok().filter(|v| !v.is_empty()));
        let draft_field = a.draft.hosted_field();
        let mut history: Vec<serde_json::Value> = Vec::new();
        eprintln!(
            "Chat via {} (model: {}). Ctrl-D ends.",
            creds.api_url,
            model_override.as_deref().unwrap_or("default")
        );
        let stdin = std::io::stdin();
        let mut out = std::io::stdout();
        let mut turn = 0usize;
        loop {
            eprint!("> ");
            std::io::stderr().flush()?;
            let mut line = String::new();
            if stdin.lock().read_line(&mut line)? == 0 {
                break;
            }
            let line = line.trim().to_owned();
            if line.is_empty() {
                continue;
            }
            turn += 1;
            history.push(serde_json::json!({"role": "user", "content": line}));
            let mut req = serde_json::json!({
                "messages": history,
                "max_tokens": a.model.max_tokens,
                "stream": true,
            });
            if let Some(ref m) = model_override {
                req["model"] = serde_json::json!(m);
            }
            if let Some(d) = draft_field {
                req["draft"] = serde_json::json!(d);
            }
            let t0 = std::time::Instant::now();
            match api.chat_completions_stream(&req, &mut |delta| {
                out.write_all(delta.as_bytes())?;
                out.flush()?;
                Ok(())
            }) {
                Ok(res) => {
                    println!();
                    if a.stats {
                        print_hosted_stats(&creds.api_url, &res, t0.elapsed().as_secs_f64());
                    }
                    if let Some(d) = &a.report_dir {
                        std::fs::create_dir_all(d)?;
                        let report = serde_json::json!({
                            "mode": "hosted",
                            "model": res.model,
                            "wall_s": t0.elapsed().as_secs_f64(),
                            "prompt_tokens": res.prompt_tokens,
                            "completion_tokens": res.completion_tokens,
                            "text": res.text,
                            "latent0": res.latent0,
                        });
                        std::fs::write(d.join(format!("turn{turn}.json")), serde_json::to_vec_pretty(&report)?)?;
                    }
                    history.push(serde_json::json!({"role": "assistant", "content": res.text}));
                }
                Err(e) => {
                    history.pop();
                    eprintln!("error: {e:#}");
                }
            }
        }
        return Ok(());
    }
    let (model, client) = prepare_client_with(&api, a.model.model, &a.draft)?;
    let mut contributor = None;
    let mut history: Vec<ChatMessage> = Vec::new();
    eprintln!("Chat with {model}. Each turn runs privately on this machine's client. Ctrl-D ends.");
    let stdin = std::io::stdin();
    loop {
        eprint!("> ");
        std::io::stderr().flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let line = line.trim().to_owned();
        if line.is_empty() {
            continue;
        }
        history.push(ChatMessage { role: "user".into(), content: line });
        let templated = latent0_sdk::chat_prompt(&model, &history);
        let report = a.report_dir.as_ref().map(|d| d.join(format!("turn{}.json", history.len() / 2 + 1)));
        if let Some(d) = &a.report_dir {
            std::fs::create_dir_all(d)?;
        }
        if let Some(answer) = run_once(creds, &api, &client, &model, &templated, a.model.max_tokens, &a.contribute, &mut contributor, a.stats, report.as_deref(), None)? {
            history.push(ChatMessage { role: "assistant".into(), content: answer });
        }
    }
    Ok(())
}

fn contribute_cmd(creds: &Credentials, a: ContributeArgs) -> Result<()> {
    // Collect one or more keys (comma-separated or repeated --key, or env vars, or logged-in token).
    let mut raw_keys: Vec<String> = a
        .key
        .iter()
        .flat_map(|s| s.split(','))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect();
    if raw_keys.is_empty() {
        for env_name in ["LATENT0_CONTRIBUTE_KEY", "LATENT0_POOL_CONTRIBUTION_TOKEN"] {
            if let Ok(v) = std::env::var(env_name) {
                for part in v.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    if !raw_keys.iter().any(|k| k == part) {
                        raw_keys.push(part.to_owned());
                    }
                }
                if !raw_keys.is_empty() {
                    break;
                }
            }
        }
    }
    if raw_keys.is_empty() {
        if let Some(tok) = creds.contribute_token.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            raw_keys.push(tok.to_owned());
        }
    }

    let mut target_pools: Vec<String> = a
        .pool
        .iter()
        .flat_map(|s| s.split(','))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect();
    if a.public && !target_pools.iter().any(|p| p.eq_ignore_ascii_case("public")) {
        target_pools.push("public".into());
    }

    let pool_keys: Vec<String> = raw_keys
        .iter()
        .filter(|k| k.starts_with("l0_pcontrib_"))
        .cloned()
        .collect();
    let account_auth_token: Option<String> = raw_keys
        .iter()
        .find(|k| !k.starts_with("l0_pcontrib_"))
        .cloned()
        .or_else(|| {
            creds
                .contribute_token
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty() && !s.starts_with("l0_pcontrib_"))
                .map(ToOwned::to_owned)
        });

    let count = a.workers.clamp(1, 16);
    let base_name = a.name.clone().unwrap_or_else(|| {
        std::env::var("HOSTNAME")
            .ok()
            .filter(|h| !h.is_empty())
            .unwrap_or_else(|| "worker".into())
    });
    let use_pool_enroll = !pool_keys.is_empty() || !target_pools.is_empty() || a.public;

    let (tx, rx) = std::sync::mpsc::channel();
    let mut contributors: Vec<(String, Contributor)> = Vec::with_capacity(count);
    let mut pinned_vk_for_loop = String::new();

    for idx in 0..count {
        let worker_name = if count == 1 {
            base_name.clone()
        } else {
            format!("{base_name}-{}", idx + 1)
        };
        let mut worker_args = a.clone();
        worker_args.name = Some(worker_name.clone());

        let mut effective_creds = creds.clone();
        if use_pool_enroll {
            let primary_target = target_pools.first().cloned().unwrap_or_default();
            let slug: String = worker_name
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '-' })
                .collect();
            let data_dir = latent0_sdk::config_dir().join("contributors").join(&slug);
            std::fs::create_dir_all(&data_dir)?;
            let identity_file = data_dir.join("identity.noise");
            if !identity_file.exists() {
                latent0_proto::noise::NoiseIdentity::generate()
                    .and_then(|i| i.save_to(&identity_file))
                    .map_err(|e| anyhow::anyhow!("create worker identity: {e}"))?;
            }
            let identity = latent0_proto::noise::NoiseIdentity::load_from(&identity_file)
                .map_err(|e| anyhow::anyhow!("load worker identity: {e}"))?;
            let pub_hex: String = identity.public.iter().map(|x| format!("{x:02x}")).collect();
            let worker_id = format!("{slug}-{}", &pub_hex[..10]);
            let _ = std::fs::write(data_dir.join("worker_id"), &worker_id);
            let nonce = uuid::Uuid::new_v4().to_string();
            let sig = latent0_platform::enrollment::enrollment_proof_digest(
                &worker_id,
                &pub_hex,
                &primary_target,
                &nonce,
            );
            let cores = std::thread::available_parallelism().map(|n| n.get() as u32).unwrap_or(2);
            let memory_mib = worker_args.memory_mib.unwrap_or_else(auto_memory_mib);
            let cache_mib = worker_args.cache_mib.unwrap_or_else(|| memory_mib.saturating_mul(2).max(4096));
            let policy = latent0_platform::enrollment::ContributionPolicy {
                enabled: true,
                public_enabled: a.public,
                only_when_idle: a.only_when_idle,
                max_cpu_percent: a.max_cpu_percent.clamp(1, 100),
                max_ram_bytes: memory_mib << 20,
                max_disk_bytes: cache_mib << 20,
                gpu_enabled: !matches!(a.gpu.as_deref(), Some("none" | "0" | "off" | "cpu")),
                local_demand_action: latent0_platform::enrollment::LocalDemandAction::Drain,
                target_pool_slugs: target_pools.clone(),
            };
            let first_token = pool_keys
                .first()
                .cloned()
                .or_else(|| account_auth_token.clone());
            let extra_tokens: Vec<String> = pool_keys.iter().skip(1).cloned().collect();
            let gpu_enabled = !matches!(a.gpu.as_deref(), Some("none" | "0" | "off" | "cpu"));
            let (det_gpus, det_vram, det_unified) =
                latent0_sdk::contributor::detect_gpu_inventory(gpu_enabled, memory_mib << 20);
            let enrolled_gpu_name = if det_unified && a.gpu.is_none() {
                Some("Apple Silicon (Unified)".into())
            } else if det_gpus > 0 {
                a.gpu.clone().or_else(|| Some("GPU".into()))
            } else {
                None
            };
            let req = latent0_platform::enrollment::WorkerEnrollmentRequest {
                worker_id: worker_id.clone(),
                display_name: worker_name.clone(),
                public_key: pub_hex,
                target_pool_slug: primary_target.clone(),
                enrollment_token: first_token,
                extra_enrollment_tokens: extra_tokens,
                challenge_nonce: nonce,
                signature_hex: sig,
                max_threads: a.threads.map(|t| t as u32).unwrap_or(cores),
                max_memory_bytes: memory_mib << 20,
                max_disk_bytes: cache_mib << 20,
                gpu_name: enrolled_gpu_name,
                gpu_memory_bytes: det_vram,
                region: a.region.clone().or_else(|| std::env::var("LATENT0_REGION").ok()),
                contribution_policy: policy,
            };
            let req_val = serde_json::to_value(&req)?;
            let resp: serde_json::Value = match account_auth_token.as_deref() {
                Some(auth_tok) => Api::new(&effective_creds.api_url, auth_tok)?
                    .enroll_worker(req_val)
                    .map_err(|e| anyhow::anyhow!("pool contribution join failed: {e}"))?,
                None => Api::enroll_worker_anonymous(&effective_creds.api_url, req_val)
                    .map_err(|e| anyhow::anyhow!("pool contribution join failed: {e}"))?,
            };
            let approved = resp["approved"].as_bool().unwrap_or(true);
            let resolved_pool = resp["primary_pool_slug"]
                .as_str()
                .or_else(|| resp["pool_slug"].as_str())
                .unwrap_or(&primary_target);
            let resolved_list: Vec<String> = resp["pool_slugs"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                        .collect()
                })
                .filter(|v: &Vec<String>| !v.is_empty())
                .unwrap_or_else(|| vec![resolved_pool.to_string()]);
            // Propagate primary pool (`group`) and additional connected pools (`pool`) into worker capabilities!
            if resolved_pool != "public" && !resolved_pool.is_empty() && worker_args.group.is_none() {
                worker_args.group = Some(resolved_pool.to_string());
            }
            worker_args.pool = resolved_list.clone();
            // The pool itself dictates whether this worker serves public network requests,
            // never the CLI `--public` / `--private` flag.
            let public_serving_allowed = resp["public_serving_allowed"]
                .as_bool()
                .unwrap_or(resolved_pool == "public");
            worker_args.private = !public_serving_allowed;
            let credited = resp["credited"].as_bool().unwrap_or(true);
            let pools_display = if resolved_list.len() > 1 {
                format!(
                    "{} (primary) + connected [{}]",
                    resolved_list[0],
                    resolved_list[1..].join(", ")
                )
            } else {
                resolved_pool.to_string()
            };
            eprintln!(
                "Joined pool(s) {} as {} (approved={}, public_serving={}, idle_first={}).",
                pools_display,
                resp["worker_id"].as_str().unwrap_or(&worker_id),
                approved,
                public_serving_allowed,
                a.only_when_idle,
            );
            if let Some(note) = resp["policy_note"].as_str().filter(|s| !s.is_empty()) {
                eprintln!("note: {note}");
            }
            if let Some(warn) = resp["warning"].as_str().filter(|s| !s.is_empty()) {
                eprintln!("⚠ WARNING: {warn}");
            } else if !credited {
                eprintln!(
                    "⚠ WARNING: Running --public without an account or contribution token: anyone on the public network can call this worker, and verified work CANNOT be credited to your account. Run `latent0 login` or pass `--key <token>` to earn credits."
                );
            } else if resolved_pool == "public" {
                if let Some(acct) = resp["credit_account"].as_str().filter(|s| !s.is_empty()) {
                    eprintln!("✓ Public Latent0 Network active — verified work earns credits for {acct}.");
                } else {
                    eprintln!("✓ Public Latent0 Network active — verified work earns credits for your account.");
                }
            }
            if !approved {
                eprintln!("Worker {worker_name} is pending pool admin approval.");
                continue;
            }
            if let Some(cred) = resp["worker_credential"].as_str().filter(|s| !s.is_empty()) {
                effective_creds.contribute_token = Some(cred.to_owned());
            } else {
                continue;
            }
        } else if let Some(k) = account_auth_token.as_ref() {
            effective_creds.contribute_token = Some(k.clone());
        }

        let cfg = contributor_config(&effective_creds, &worker_args)?;
        let pinned_vk_hex = cfg.registry_public_key.clone();
        let gpu_label = cfg.gpu.as_deref().unwrap_or("cpu");
        eprintln!(
            "[{}] • Starting worker {:?} ({} threads, {} MiB RAM, {} MiB disk cache, {} slot{}, gpu={}, public={}, auto_upgrade={})",
            log_ts(),
            cfg.name,
            cfg.threads,
            cfg.memory_limit_bytes >> 20,
            cfg.cache_limit_bytes >> 20,
            cfg.slots,
            if cfg.slots == 1 { "" } else { "s" },
            gpu_label,
            cfg.network_pool,
            cfg.auto_upgrade,
        );
        let auto_upgrade = !a.no_auto_upgrade && latent0_sdk::updater::auto_upgrade_enabled();
        let c = match Contributor::start(cfg, Some(tx.clone())) {
            Ok(c) => c,
            Err(err) => {
                if let Some(upg) = err.downcast_ref::<latent0_sdk::updater::UpgradeRequiredError>() {
                    eprintln!("! Outdated worker rejected from workloads: {}", upg.reason);
                    if auto_upgrade {
                        if let Some(dir) = &upg.directive {
                            let exe = std::env::current_exe().context("locate current latent0 executable")?;
                            let vk = latent0_sdk::updater::resolve_release_verifying_key(&pinned_vk_hex)?;
                            eprintln!("↓ Downloading and verifying signed latent0 {} upgrade...", dir.version);
                            let staged = latent0_sdk::updater::download_and_verify_upgrade(
                                dir,
                                &latent0_sdk::effective_version(),
                                &vk,
                                &exe,
                            )
                            .context("verify signed startup upgrade binary")?;
                            eprintln!("✓ Signature verified for latent0 {}; replacing binary and restarting...", dir.version);
                            // Stop any earlier workers started in this multi-worker loop before exec
                            for (_, prev) in &contributors {
                                prev.stop();
                            }
                            latent0_sdk::updater::install_staged_upgrade(&staged, &exe)?;
                            let restart_args: Vec<String> = std::env::args().skip(1).collect();
                            return latent0_sdk::updater::exec_restarted_binary(&exe, &restart_args);
                        }
                    } else {
                        if let Some(dir) = &upg.directive {
                            let url = dir
                                .artifact_for(&latent0_sdk::updater::current_platform())
                                .map(|art| art.url)
                                .unwrap_or_else(|| "<see coordinator release>".into());
                            eprintln!(
                                "! Auto-upgrade is disabled (--no-auto-upgrade / LATENT0_AUTO_UPGRADE=0). \
                                 This worker will receive NO workloads until you manually upgrade to latent0 {} ({url}).",
                                dir.version
                            );
                        } else {
                            eprintln!("! Auto-upgrade is disabled; this worker will receive NO workloads until manually upgraded.");
                        }
                    }
                    return Err(err);
                }
                return Err(err);
            }
        };
        contributors.push((worker_name, c));
        if pinned_vk_for_loop.is_empty() {
            pinned_vk_for_loop = pinned_vk_hex;
        }
    }

    if contributors.is_empty() {
        return Ok(());
    }
    drop(tx);
    eprintln!(
        "[{}] ✓ {} worker{} online against {} (heartbeats every 5s; Press Ctrl-C to stop).",
        log_ts(),
        contributors.len(),
        if contributors.len() == 1 { "" } else { "s" },
        creds.api_url
    );
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    {
        let stop = stop.clone();
        let _ = ctrlc::set_handler(move || stop.store(true, std::sync::atomic::Ordering::SeqCst));
    }
    let auto_upgrade = !a.no_auto_upgrade && latent0_sdk::updater::auto_upgrade_enabled();
    let mut staged_upgrade: Option<(PathBuf, PathBuf, String)> = None;
    while !stop.load(std::sync::atomic::Ordering::SeqCst) {
        match rx.recv_timeout(Duration::from_millis(500)) {
            Ok(ContributorEvent::UpgradeRequested(dir)) => {
                eprintln!("↑ Coordinator issued upgrade command -> latent0 {}", dir.version);
                if !auto_upgrade {
                    let url = dir
                        .artifact_for(&latent0_sdk::updater::current_platform())
                        .map(|art| art.url)
                        .unwrap_or_else(|| "<see coordinator release>".into());
                    eprintln!(
                        "! Auto-upgrade is disabled (--no-auto-upgrade / LATENT0_AUTO_UPGRADE=0). \
                         Upgrade manually to latent0 {} ({url}); outdated workers will receive NO workloads.",
                        dir.version
                    );
                    continue;
                }
                let exe = match std::env::current_exe() {
                    Ok(p) => p,
                    Err(e) => {
                        eprintln!("✗ Cannot determine executable path for self-upgrade: {e:#}");
                        continue;
                    }
                };
                let vk = match latent0_sdk::updater::resolve_release_verifying_key(&pinned_vk_for_loop) {
                    Ok(k) => k,
                    Err(e) => {
                        eprintln!("✗ Refusing upgrade (no pinned Ed25519 verifying key): {e:#}");
                        continue;
                    }
                };
                eprintln!("↓ Downloading and verifying signed latent0 {} binary while keeping workers running...", dir.version);
                match latent0_sdk::updater::download_and_verify_upgrade(
                    &dir,
                    &latent0_sdk::effective_version(),
                    &vk,
                    &exe,
                ) {
                    Ok(staged) => {
                        eprintln!("✓ Ed25519 signature & SHA-256 verified for latent0 {}; shutting down workers cleanly to restart...", dir.version);
                        staged_upgrade = Some((staged, exe, dir.version));
                        break;
                    }
                    Err(e) => {
                        eprintln!("✗ Upgrade to latent0 {} REJECTED (binary left untouched, continuing to run): {e:#}", dir.version);
                    }
                }
            }
            Ok(e) => print_contributor_event(e),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(_) => break,
        }
    }
    let mut total_started = 0u64;
    let mut total_ok = 0u64;
    let mut total_failed = 0u64;
    // Stop all contributors in parallel so idle relays cancel and offline heartbeats land in ~150ms.
    std::thread::scope(|s| {
        for (_, c) in &contributors {
            s.spawn(move || c.stop());
        }
    });
    for (_, c) in &contributors {
        let (s, o, f) = c.sessions();
        total_started += s;
        total_ok += o;
        total_failed += f;
    }
    eprintln!("Contribution stopped: {total_started} sessions ({total_ok} completed, {total_failed} failed).");
    if let Some((staged, exe, ver)) = staged_upgrade {
        eprintln!("↻ Applying verified latent0 {ver} binary and restarting worker process...");
        latent0_sdk::updater::install_staged_upgrade(&staged, &exe)?;
        let restart_args: Vec<String> = std::env::args().skip(1).collect();
        return latent0_sdk::updater::exec_restarted_binary(&exe, &restart_args);
    }
    Ok(())
}

/// `latent0 release-sign --binary <path> --version <semver> --url <url> --key <ed25519-key>
///   [--platform <os-arch>] [--min-version <semver>] [--force] [--notes <text>]
///   [--rollout] [--immediate] [--max-concurrent <n>] [--max-unavailable-percent <pct>]
///   [--wave-interval <secs>] [--promote-majority <pct>] [--inflight-timeout <secs>] [--no-auto-promote]
///   [--coordinator <url> --coordinator-token <tok>] [--worker-id <id>]`
fn cmd_release_sign(args: &[String]) -> Result<()> {
    let mut binary: Option<PathBuf> = None;
    let mut version: Option<String> = None;
    let mut url: Option<String> = None;
    let mut key_path: Option<PathBuf> = None;
    let mut platform = latent0_sdk::updater::current_platform();
    let mut min_version: Option<String> = None;
    let mut notes: Option<String> = None;
    let mut force = false;
    let mut coordinator: Option<String> = None;
    let mut coord_token: Option<String> = std::env::var("LATENT0_COORDINATOR_TOKEN").ok().filter(|s| !s.is_empty());
    let mut worker_ids: Vec<String> = Vec::new();
    let mut rollout = false;
    let mut immediate = false;
    let mut max_concurrent: Option<usize> = None;
    let mut max_unavailable_percent: Option<u8> = None;
    let mut wave_interval_secs: Option<u64> = None;
    let mut promote_majority_percent: Option<u8> = None;
    let mut inflight_timeout_secs: Option<u64> = None;
    let mut no_auto_promote = false;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |idx: &mut usize, flag: &str| -> Result<String> {
            *idx += 1;
            args.get(*idx).cloned().with_context(|| format!("missing value for {flag}"))
        };
        match a {
            "--binary" => binary = Some(PathBuf::from(next(&mut i, "--binary")?)),
            "--version" => version = Some(next(&mut i, "--version")?),
            "--url" => url = Some(next(&mut i, "--url")?),
            "--key" => key_path = Some(PathBuf::from(next(&mut i, "--key")?)),
            "--platform" => platform = next(&mut i, "--platform")?,
            "--min-version" => min_version = Some(next(&mut i, "--min-version")?),
            "--notes" => notes = Some(next(&mut i, "--notes")?),
            "--force" => force = true,
            "--rollout" => rollout = true,
            "--immediate" => immediate = true,
            "--max-concurrent" => {
                rollout = true;
                max_concurrent = Some(next(&mut i, "--max-concurrent")?.parse().context("--max-concurrent must be an integer")?);
            }
            "--max-unavailable-percent" => {
                rollout = true;
                max_unavailable_percent = Some(next(&mut i, "--max-unavailable-percent")?.parse().context("--max-unavailable-percent must be 1..=100")?);
            }
            "--wave-interval" => {
                rollout = true;
                wave_interval_secs = Some(next(&mut i, "--wave-interval")?.parse().context("--wave-interval must be integer seconds")?);
            }
            "--promote-majority" => {
                rollout = true;
                promote_majority_percent = Some(next(&mut i, "--promote-majority")?.parse().context("--promote-majority must be 1..=100")?);
            }
            "--inflight-timeout" => {
                rollout = true;
                inflight_timeout_secs = Some(next(&mut i, "--inflight-timeout")?.parse().context("--inflight-timeout must be integer seconds")?);
            }
            "--no-auto-promote" => {
                rollout = true;
                no_auto_promote = true;
            }
            "--coordinator" => coordinator = Some(next(&mut i, "--coordinator")?),
            "--coordinator-token" => coord_token = Some(next(&mut i, "--coordinator-token")?),
            "--worker-id" => worker_ids.push(next(&mut i, "--worker-id")?),
            "-h" | "--help" => {
                println!(
                    "Usage: latent0 release-sign --binary <PATH> --version <SEMVER> --url <URL> --key <ED25519_KEY> \\\n  \
                     [--platform <OS-ARCH>] [--min-version <SEMVER>] [--force] [--notes <TEXT>] \\\n  \
                     [--rollout] [--immediate] [--max-concurrent <N>] [--max-unavailable-percent <PCT>] \\\n  \
                     [--wave-interval <SECS>] [--promote-majority <PCT>] [--inflight-timeout <SECS>] [--no-auto-promote] \\\n  \
                     [--coordinator <URL> --coordinator-token <TOKEN>] [--worker-id <ID>...]"
                );
                return Ok(());
            }
            other => bail!("unknown release-sign flag: {other}"),
        }
        i += 1;
    }

    let binary = binary.context("--binary is required")?;
    let version = version.context("--version is required")?;
    let url = url.context("--url is required")?;
    let key_path = key_path.context("--key is required")?;

    latent0_sdk::updater::validate_upgrade_url(&url)?;
    let sk = latent0_sdk::updater::load_signing_key(&key_path)?;
    let artifact = latent0_sdk::updater::sign_binary(&binary, &version, &platform, &url, &sk)?;
    let mut artifacts = std::collections::BTreeMap::new();
    artifacts.insert(platform, artifact);

    let directive = latent0_sdk::updater::UpgradeDirective {
        version,
        min_version,
        artifacts,
        platform: None,
        url: None,
        sha256: None,
        size_bytes: None,
        signature: None,
        force,
        notes,
    };

    let mut payload = serde_json::to_value(&directive)?;
    if !worker_ids.is_empty() {
        payload["worker_ids"] = serde_json::json!(worker_ids);
    }
    if immediate {
        payload["immediate"] = serde_json::json!(true);
    } else if rollout {
        let mut r = serde_json::Map::new();
        if let Some(v) = max_concurrent {
            r.insert("max_concurrent".into(), serde_json::json!(v));
        }
        if let Some(v) = max_unavailable_percent {
            r.insert("max_unavailable_percent".into(), serde_json::json!(v));
        }
        if let Some(v) = wave_interval_secs {
            r.insert("wave_interval_secs".into(), serde_json::json!(v));
        }
        if let Some(v) = promote_majority_percent {
            r.insert("promote_majority_percent".into(), serde_json::json!(v));
        }
        if let Some(v) = inflight_timeout_secs {
            r.insert("inflight_timeout_secs".into(), serde_json::json!(v));
        }
        if no_auto_promote {
            r.insert("auto_promote_min_version".into(), serde_json::json!(false));
        }
        payload["rollout"] = serde_json::Value::Object(r);
    }

    if let Some(coord) = coordinator {
        let tok = coord_token.context("--coordinator-token or LATENT0_COORDINATOR_TOKEN is required when --coordinator is set")?;
        let endpoint = format!("{}/v1/admin/upgrade", coord.trim_end_matches('/'));
        let resp = ureq::post(&endpoint)
            .set("Authorization", &format!("Bearer {tok}"))
            .send_json(payload.clone())
            .with_context(|| format!("POST {endpoint}"))?;
        let text = resp.into_string().unwrap_or_default();
        println!("{text}");
    } else {
        println!("{}", serde_json::to_string_pretty(&payload)?);
    }
    Ok(())
}

// ------------------------------------------------------------------ contributor as a service

const SERVICE: &str = "latent0-contribute.service";

/// The systemd user manager reads `~/.config/systemd/user` (its own environment, not this
/// shell's `XDG_CONFIG_HOME`, which only locates the Latent0 profile and goes into the unit).
fn service_path() -> Result<PathBuf> {
    let home = std::env::var_os("HOME").context("HOME is not set")?;
    Ok(PathBuf::from(home).join(".config/systemd/user").join(SERVICE))
}

/// One ExecStart word, quoted for systemd (`"` C-style escapes; `%` and `$` are specifiers).
fn systemd_quote(w: &str) -> String {
    let mut o = String::from("\"");
    for c in w.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '%' => o.push_str("%%"),
            '$' => o.push_str("$$"),
            '\n' => o.push_str("\\n"),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// The unit file for `latent0 contribute <args>`: low CPU and I/O priority, graceful stop
/// (SIGINT lets the contributor send its offline heartbeat and usage attestations), restarts on
/// failure. Credentials stay in the 0600 profile; the unit holds no token.
fn service_unit(exe: &std::path::Path, workdir: &std::path::Path, contribute_args: &[String], env: &[(String, String)]) -> String {
    let mut exec = vec![systemd_quote(&exe.display().to_string()), systemd_quote("contribute")];
    exec.extend(contribute_args.iter().map(|a| systemd_quote(a)));
    let mut u = String::from("[Unit]\nDescription=Latent0 contributor (verified compute for the Latent0 network)\nAfter=network-online.target\nWants=network-online.target\n\n[Service]\nType=simple\n");
    // a bare absolute path (systemd does not unquote WorkingDirectory=); only specifiers escaped
    u += &format!("WorkingDirectory={}\n", workdir.display().to_string().replace('%', "%%"));
    for (k, v) in env {
        u += &format!("Environment={}\n", systemd_quote(&format!("{k}={v}")));
    }
    u += &format!("ExecStart={}\n", exec.join(" "));
    u += "KillSignal=SIGINT\nTimeoutStopSec=30\nRestart=on-failure\nRestartSec=10\nNice=10\nCPUWeight=20\nIOSchedulingClass=idle\nNoNewPrivileges=yes\n\n[Install]\nWantedBy=default.target\n";
    u
}

fn systemctl_user(args: &[&str]) -> Result<()> {
    let st = std::process::Command::new("systemctl").arg("--user").args(args).status().context("running systemctl --user")?;
    ensure!(st.success(), "systemctl --user {} failed", args.join(" "));
    Ok(())
}

fn install_service(explicit_token: &Option<String>, argv: &[String]) -> Result<()> {
    ensure!(cfg!(target_os = "linux"), "--install-service supports Linux (systemd) only; on other systems run `latent0 contribute` under your service manager");
    // a token on the command line would end up in a world-readable unit file
    ensure!(explicit_token.is_none() && !argv.iter().any(|a| a == "--token" || a.starts_with("--token=")), "--install-service must not receive --token on the command line (configure LATENT0_CONTRIBUTE_TOKEN in a systemd EnvironmentFile or use tokenless --pool enrollment)");
    // the contribute options as given, minus the install flag
    let pos = argv.iter().position(|a| a == "contribute").context("no contribute command")?;
    let rest: Vec<String> = argv[pos + 1..].iter().filter(|a| a.as_str() != "--install-service").cloned().collect();
    // global flags given before the subcommand (e.g. --api-url); clap accepts them after it too
    let global: Vec<String> = argv[1..pos].to_vec();
    let exe = std::env::current_exe()?.canonicalize()?;
    let workdir = std::env::current_dir()?;
    // the settings that locate this machine's profile, network and registry
    let env: Vec<(String, String)> = ["XDG_CONFIG_HOME", "LATENT0_API_URL", "LATENT0_COORDINATOR_URL", "LATENT0_COORDINATOR_PUBKEY", "LATENT0_REGISTRY_DIR", "LATENT0_CDN_DIR", "LATENT0_CDN_URL", "LATENT0_REGION", "LATENT0_WORKERS_ROOT"]
        .iter()
        .filter_map(|k| std::env::var(k).ok().filter(|v| !v.is_empty()).map(|v| ((*k).to_owned(), v)))
        .collect();
    let mut cargs = global;
    cargs.extend(rest);
    let unit = service_unit(&exe, &workdir, &cargs, &env);
    let path = service_path()?;
    std::fs::create_dir_all(path.parent().unwrap())?;
    std::fs::write(&path, &unit)?;
    ensure!(!workdir.display().to_string().contains('\n'), "the working directory name contains a newline");
    systemctl_user(&["daemon-reload"])?;
    if let Err(e) = systemctl_user(&["enable", "--now", SERVICE]) {
        // do not leave a broken unit enabled
        let _ = systemctl_user(&["disable", SERVICE]);
        let _ = std::fs::remove_file(&path);
        let _ = systemctl_user(&["daemon-reload"]);
        return Err(e.context("the service did not start; see journalctl --user -u latent0-contribute"));
    }
    println!("Installed {} and started it.", path.display());
    println!("Status: systemctl --user status {SERVICE}   Logs: journalctl --user -u {SERVICE} -f");
    let user = std::env::var("USER").unwrap_or_default();
    let linger = std::process::Command::new("loginctl").args(["show-user", &user, "-p", "Linger"]).output().map(|o| String::from_utf8_lossy(&o.stdout).contains("Linger=yes")).unwrap_or(false);
    if !linger {
        println!("To keep contributing while you are logged out (and at boot): sudo loginctl enable-linger {user}");
    }
    Ok(())
}

fn uninstall_service() -> Result<()> {
    let path = service_path()?;
    if !path.exists() {
        println!("No {SERVICE} installed.");
        return Ok(());
    }
    // stop first: SIGINT lets the contributor go offline cleanly
    let _ = systemctl_user(&["disable", "--now", SERVICE]);
    std::fs::remove_file(&path)?;
    systemctl_user(&["daemon-reload"])?;
    println!("Stopped and removed {}.", path.display());
    Ok(())
}

// ------------------------------------------------------------------ local OpenAI endpoint

#[allow(dead_code)]
fn serve_cmd(creds: &Credentials, bind: &str, model: Option<String>) -> Result<()> {
    let address: std::net::SocketAddr = bind.parse().context("--bind must be HOST:PORT")?;
    ensure!(address.ip().is_loopback(), "the local endpoint must bind a loopback address");
    let api = creds.inference_api()?;
    let (model, client) = prepare_client(&api, model)?;
    let coordinator = creds.coordinator()?;
    let key = local_api_key()?;
    let listener = std::net::TcpListener::bind(address)?;
    eprintln!("Latent0 private OpenAI-compatible endpoint: http://{address}/v1 (model {model}); prompts stay on this machine");
    eprintln!("API key (any request spends this account's credits): {}", latent0_sdk::config_dir().join("serve.key").display());
    let state = std::sync::Arc::new((api, client, coordinator, model, key));
    let active = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let connections = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        // connections are cheap until authenticated; generation slots are taken after auth
        let Some(conn) = Slot::take(&connections, MAX_LOCAL_CONNECTIONS) else {
            let _ = http_reply(stream, "429 Too Many Requests", &serde_json::json!({"error":{"message":"too many connections","type":"rate_limit_error"}}));
            continue;
        };
        let (state, active) = (state.clone(), active.clone());
        std::thread::spawn(move || {
            let _conn = conn;
            if let Err(e) = handle_http(stream, &state.0, &state.1, &state.2, &state.3, &state.4, &active) {
                eprintln!("request failed: {e:#}");
            }
        });
    }
    Ok(())
}

/// A counted slot, released on drop (also when a handler panics).
struct Slot(std::sync::Arc<std::sync::atomic::AtomicUsize>);

impl Slot {
    fn take(counter: &std::sync::Arc<std::sync::atomic::AtomicUsize>, max: usize) -> Option<Slot> {
        use std::sync::atomic::Ordering::SeqCst;
        let mut cur = counter.load(SeqCst);
        while cur < max {
            match counter.compare_exchange_weak(cur, cur + 1, SeqCst, SeqCst) {
                Ok(_) => return Some(Slot(counter.clone())),
                Err(next) => cur = next,
            }
        }
        None
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Concurrent connections (authenticating or running); idle ones time out after
/// [`HEADER_TIMEOUT`].
const MAX_LOCAL_CONNECTIONS: usize = 32;
const HEADER_TIMEOUT: Duration = Duration::from_secs(10);
/// A caller that stops reading a response for this long is dropped (and its generation ends).
const WRITE_TIMEOUT: Duration = Duration::from_secs(60);
const MAX_HEADER_LINE: u64 = 8192;
const MAX_LOCAL_REQUESTS: usize = 4;

/// The local endpoint's API key: `$LATENT0_LOCAL_API_KEY`, else a random key kept in
/// `<config>/serve.key` (0600). Without it, any web page could make the browser POST to the
/// loopback endpoint and spend the account's credits.
fn local_api_key() -> Result<String> {
    if let Ok(k) = std::env::var("LATENT0_LOCAL_API_KEY") {
        if k.len() >= 16 {
            return Ok(k);
        }
    }
    let path = latent0_sdk::config_dir().join("serve.key");
    if let Ok(k) = std::fs::read_to_string(&path) {
        if k.trim().len() >= 16 {
            return Ok(k.trim().to_owned());
        }
    }
    std::fs::create_dir_all(latent0_sdk::config_dir())?;
    let mut b = [0u8; 24];
    std::io::Read::read_exact(&mut std::fs::File::open("/dev/urandom")?, &mut b)?;
    let k = format!("l0_local_{}", b.iter().map(|x| format!("{x:02x}")).collect::<String>());
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o600);
    }
    o.open(&path)?.write_all(k.as_bytes())?;
    Ok(k)
}

fn http_reply(mut s: std::net::TcpStream, status: &str, body: &serde_json::Value) -> Result<()> {
    let b = serde_json::to_vec(body)?;
    write!(s, "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", b.len())?;
    s.write_all(&b)?;
    Ok(())
}

/// Minimal HTTP/1.1 handling for `GET /v1/models` and `POST /v1/chat/completions` (JSON or,
/// with `"stream": true`, server-sent events). Loopback only; any request may spend this
/// account's credits.
fn handle_http(stream: std::net::TcpStream, api: &Api, client: &PrivateClient, coordinator: &str, model: &str, key: &str, active: &std::sync::Arc<std::sync::atomic::AtomicUsize>) -> Result<()> {
    stream.set_read_timeout(Some(HEADER_TIMEOUT))?;
    stream.set_write_timeout(Some(WRITE_TIMEOUT))?;
    let mut reader = std::io::BufReader::new(stream.try_clone()?);
    // one bounded line: no unbounded growth from a header without a newline
    let read_line = |r: &mut std::io::BufReader<std::net::TcpStream>, out: &mut String| -> Result<bool> {
        let n = std::io::Read::take(&mut *r, MAX_HEADER_LINE).read_line(out)?;
        Ok(n as u64 >= MAX_HEADER_LINE && !out.ends_with('\n'))
    };
    let mut line = String::new();
    if read_line(&mut reader, &mut line)? {
        return http_reply(stream, "431 Request Header Fields Too Large", &serde_json::json!({"error":{"message":"request line too long","type":"invalid_request_error"}}));
    }
    let mut parts = line.split_whitespace();
    let (method, path) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
    let mut len: Option<usize> = None;
    let (mut origin, mut host, mut auth) = (false, String::new(), String::new());
    for _ in 0..100 {
        let mut h = String::new();
        if read_line(&mut reader, &mut h)? {
            return http_reply(stream, "431 Request Header Fields Too Large", &serde_json::json!({"error":{"message":"header line too long","type":"invalid_request_error"}}));
        }
        if h.trim().is_empty() {
            break;
        }
        let Some((name, value)) = h.split_once(':') else { continue };
        let (name, value) = (name.trim().to_ascii_lowercase(), value.trim());
        match name.as_str() {
            "content-length" => len = value.parse().ok(),
            // browsers always send Origin on cross-site requests; local tools and SDKs don't
            "origin" => origin = true,
            "host" => host = value.to_ascii_lowercase(),
            "authorization" => auth = value.to_owned(),
            _ => {}
        }
    }
    let host_name = host.rsplit_once(':').map_or(host.as_str(), |(h, _)| h);
    if origin || !matches!(host_name, "127.0.0.1" | "localhost" | "[::1]") {
        return http_reply(stream, "403 Forbidden", &serde_json::json!({"error":{"message":"browser-origin or non-loopback requests are refused","type":"invalid_request_error"}}));
    }
    let given = auth.strip_prefix("Bearer ").unwrap_or_default().as_bytes();
    let ok = given.len() == key.len() && given.iter().zip(key.as_bytes()).fold(0u8, |a, (x, y)| a | (x ^ y)) == 0;
    if !ok {
        return http_reply(stream, "401 Unauthorized", &serde_json::json!({"error":{"message":"missing or wrong API key (see <config>/latent0/serve.key)","type":"invalid_request_error"}}));
    }
    let len = match (method, len) {
        ("POST", None) => return http_reply(stream, "411 Length Required", &serde_json::json!({"error":{"message":"Content-Length is required (no chunked bodies)","type":"invalid_request_error"}})),
        (_, Some(n)) if n > 12 << 20 => return http_reply(stream, "413 Payload Too Large", &serde_json::json!({"error":{"message":"request body over 12 MiB","type":"invalid_request_error"}})),
        (_, n) => n.unwrap_or(0),
    };
    let mut body = vec![0u8; len];
    std::io::Read::read_exact(&mut reader, &mut body)?;
    match (method, path) {
        ("GET", "/v1/models") => http_reply(stream, "200 OK", &serde_json::json!({"object":"list","data":[{"id":model,"object":"model","owned_by":"latent0"}]})),
        ("POST", "/v1/chat/completions") => {
            let Ok(req) = serde_json::from_slice::<serde_json::Value>(&body) else {
                return http_reply(stream, "400 Bad Request", &serde_json::json!({"error":{"message":"invalid JSON body","type":"invalid_request_error"}}));
            };
            // bounded concurrency: each request runs a verified session (released on drop)
            let Some(_slot) = Slot::take(active, MAX_LOCAL_REQUESTS) else {
                return http_reply(stream, "429 Too Many Requests", &serde_json::json!({"error":{"message":"too many concurrent requests","type":"rate_limit_error"}}));
            };
            // generation may legitimately be silent for a while (prefill); only writes are bounded
            stream.set_read_timeout(None)?;
            let chat = match latent0_sdk::openai::parse_chat(&req) {
                Ok(c) => c,
                Err(m) => return http_reply(stream, "400 Bad Request", &serde_json::json!({"error":{"message":m,"type":"invalid_request_error"}})),
            };
            serve_chat(stream, api, coordinator, client, model, &chat)
        }
        ("POST", "/v1/decisions") => {
            let Ok(req) = serde_json::from_slice::<serde_json::Value>(&body) else {
                return http_reply(stream, "400 Bad Request", &serde_json::json!({"error":{"message":"invalid JSON body","type":"invalid_request_error"}}));
            };
            let Some(_slot) = Slot::take(active, MAX_LOCAL_REQUESTS) else {
                return http_reply(stream, "429 Too Many Requests", &serde_json::json!({"error":{"message":"too many concurrent requests","type":"rate_limit_error"}}));
            };
            stream.set_read_timeout(None)?;
            let d = match latent0_sdk::openai::parse_decision(&req) {
                Ok(d) => d,
                Err(m) => return http_reply(stream, "400 Bad Request", &serde_json::json!({"error":{"message":m,"type":"invalid_request_error"}})),
            };
            let chat = d.chat();
            match run_chat(api, coordinator, client, model, &chat, &mut |_| Ok(())) {
                Ok(Ok(c)) => http_reply(stream, "200 OK", &d.response(model, &c)),
                Ok(Err(reply)) => http_reply(stream, reply.0, &reply.1),
                Err(e) => http_reply(stream, "502 Bad Gateway", &serde_json::json!({"error":{"message":format!("{e:#}"),"type":"api_error"}})),
            }
        }
        _ => http_reply(stream, "404 Not Found", &serde_json::json!({"error":{"message":"not found"}})),
    }
}

type Reply = (&'static str, serde_json::Value);

/// Run one chat request (text, image, structured output or tools) with credits. `Ok(Err(..))`
/// is an HTTP error reply decided before generation (credits, bad image prompt).
fn run_chat(api: &Api, coordinator: &str, client: &PrivateClient, model: &str, chat: &latent0_sdk::openai::ChatRequest, on_text: &mut dyn FnMut(&str) -> Result<()>) -> Result<std::result::Result<latent0_sdk::Completion, Reply>> {
    if chat.image.is_some() && client.vision().is_none() {
        return Ok(Err(("400 Bad Request", serde_json::json!({"error":{"message":format!("{model} does not accept images; serve a vision-language model (e.g. --model HuggingFaceTB/SmolVLM-256M-Instruct)"),"type":"invalid_request_error"}}))));
    }
    let prompt = client.prompt(&chat.model_messages(), chat.image.is_some());
    let opts = RunOptions { model: Some(model.into()), max_tokens: chat.max_tokens, start_contributing: None, max_wait: Some(Duration::from_secs(60)), poll: Duration::from_secs(2), image: chat.image.clone(), json_schema: chat.schema() };
    match latent0_sdk::run_prompt(api, coordinator, client, &prompt, opts, &mut |_| {}, on_text)? {
        RunOutcome::Completed { completion, .. } => Ok(Ok(completion)),
        RunOutcome::InsufficientCredits { available, required, .. } => Ok(Err((
            "402 Payment Required",
            serde_json::json!({"error":{"message":format!("insufficient credits: {available} available, {required} required; run `latent0 contribute` or add credits"),"type":"insufficient_quota"}}),
        ))),
    }
}

/// `/v1/chat/completions`: JSON, or OpenAI-style streaming (`text/event-stream` of
/// `chat.completion.chunk`s, then `[DONE]`).
///
/// Streaming: headers go out with the first text delta (or at completion), so a credit
/// shortfall or a failure before any text is still an ordinary JSON error with its HTTP status.
/// After the headers, a failure is sent as an `error` event and the stream ends without
/// `[DONE]`. Tool calls are sent whole at the end (one `tool_calls` delta). The body is delimited
/// by closing the connection (`Connection: close`, no chunked encoding).
fn serve_chat(mut s: std::net::TcpStream, api: &Api, coordinator: &str, client: &PrivateClient, model: &str, chat: &latent0_sdk::openai::ChatRequest) -> Result<()> {
    use latent0_sdk::openai::OutputMode;
    if !chat.stream {
        return match run_chat(api, coordinator, client, model, chat, &mut |_| Ok(())) {
            Ok(Ok(c)) => http_reply(s, "200 OK", &chat.response(model, &c)),
            Ok(Err(reply)) => http_reply(s, reply.0, &reply.1),
            Err(e) => http_reply(s, "502 Bad Gateway", &serde_json::json!({"error":{"message":format!("{e:#}"),"type":"api_error"}})),
        };
    }
    let id = format!("chatcmpl-local-{}", latent0_sdk::openai::short_id());
    let created = latent0_sdk::openai::now_s();
    let chunk = |delta: serde_json::Value, finish: Option<&str>| serde_json::json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
    let event = |s: &mut std::net::TcpStream, v: &serde_json::Value| -> Result<()> {
        s.write_all(b"data: ")?;
        s.write_all(&serde_json::to_vec(v)?)?;
        s.write_all(b"\n\n")?;
        s.flush()?;
        Ok(())
    };
    let mut started = false;
    let mut start = |s: &mut std::net::TcpStream| -> Result<()> {
        if !started {
            started = true;
            s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")?;
            event(s, &chunk(serde_json::json!({"role": "assistant", "content": ""}), None))?;
        }
        Ok(())
    };
    let tools = matches!(chat.mode, OutputMode::Tools { .. });
    let mut out = s.try_clone()?;
    let result = run_chat(api, coordinator, client, model, chat, &mut |delta| {
        // tool calls are decided by the whole JSON: they are sent at the end
        if delta.is_empty() || tools {
            return Ok(());
        }
        start(&mut out)?;
        // a write error (the caller went away) aborts the generation
        event(&mut out, &chunk(serde_json::json!({"content": delta}), None))
    });
    match result {
        Ok(Ok(completion)) => {
            start(&mut s)?;
            let (message, finish) = chat.message(&completion.text, &completion.finish_reason);
            if tools {
                let mut delta = serde_json::json!({});
                if let Some(calls) = message["tool_calls"].as_array() {
                    delta["tool_calls"] = serde_json::Value::Array(calls.iter().enumerate().map(|(i, c)| { let mut c = c.clone(); c["index"] = i.into(); c }).collect());
                } else {
                    delta["content"] = message["content"].clone();
                }
                event(&mut s, &chunk(delta, None))?;
            }
            event(&mut s, &chunk(serde_json::json!({}), Some(&finish)))?;
            if chat.include_usage {
                event(&mut s, &serde_json::json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [], "usage": latent0_sdk::openai::usage(&completion), "latent0": latent0_sdk::openai::verification(&completion)}))?;
            }
            s.write_all(b"data: [DONE]\n\n")?;
            s.flush()?;
            Ok(())
        }
        Ok(Err(reply)) if !started => http_reply(s, reply.0, &reply.1),
        Ok(Err(reply)) => event(&mut s, &reply.1),
        Err(e) if !started => http_reply(s, "502 Bad Gateway", &serde_json::json!({"error":{"message":format!("{e:#}"),"type":"api_error"}})),
        Err(e) => {
            // best effort: the caller may be gone already
            let _ = event(&mut s, &serde_json::json!({"error": {"message": format!("{e:#}"), "type": "api_error"}}));
            Err(e)
        }
    }
}

// ------------------------------------------------------------------ legacy and experiment CLIs

#[derive(Parser)]
#[command(name = "latent0")]
struct Legacy {
    #[command(subcommand)]
    cmd: LegacyCmd,
}

#[derive(Subcommand)]
enum LegacyCmd {
    /// Configure and run a contributor from a config file (servers, schedules, limits)
    Worker {
        #[command(subcommand)]
        command: latent0_cli::WorkerCommand,
    },
    /// Account tokens (legacy; see signup/login/token)
    Auth {
        #[command(subcommand)]
        command: latent0_cli::AuthCommand,
    },
    /// Local OpenAI endpoint over this account's own workers (legacy; see serve)
    Api {
        #[command(subcommand)]
        command: latent0_cli::LocalApiCommand,
    },
}

fn legacy_main(args: Vec<String>) -> Result<()> {
    let first = args[1].as_str();
    if matches!(first, "worker" | "auth" | "api") && !(first == "worker" && args.iter().any(|a| a == "--id")) {
        return match Legacy::parse_from(&args).cmd {
            LegacyCmd::Worker { command } => latent0_cli::run(command),
            LegacyCmd::Auth { command } => latent0_cli::run_auth(command),
            LegacyCmd::Api { command } => latent0_cli::run_local_api(command),
        };
    }
    // experiment 1 (keyed transform) and the engine's experiments, in this process
    latent0::cli::main_with_args(args, &engine_main)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn durations_parse() {
        assert_eq!(parse_duration("30m").unwrap(), Duration::from_secs(1800));
        assert_eq!(parse_duration("90s").unwrap(), Duration::from_secs(90));
        assert_eq!(parse_duration("2h").unwrap(), Duration::from_secs(7200));
        assert_eq!(parse_duration("45").unwrap(), Duration::from_secs(45));
        assert!(parse_duration("5d").is_err());
        assert!(parse_duration("abc").is_err());
    }
}

#[cfg(test)]
mod service_tests {
    use super::*;

    #[test]
    fn terminal_and_guide_agree() {
        // the guide's command reference is exactly what the terminal prints
        assert!(GUIDE.contains(&format!("```text\nlatent0\n\n{REFERENCE}\n```")), "USERGUIDE.md 'Public Command Reference' must equal REFERENCE");
        // every command in the reference exists, and every public command is in the reference
        use clap::CommandFactory;
        let cmd = Cli::command();
        let names: Vec<String> = cmd.get_subcommands().filter(|c| !c.is_hide_set()).map(|c| c.get_name().to_owned()).collect();
        for line in REFERENCE.lines().filter(|l| l.starts_with("  ")) {
            let name = line.split_whitespace().next().unwrap();
            assert!(names.iter().any(|n| n == name), "{name} is in the guide but not a command");
        }
        for n in &names {
            assert!(REFERENCE.contains(&format!("  {n} ")), "{n} is a command but not in the guide's reference");
        }
        // every `latent0 <cmd>` example in the guide names a real command
        for w in GUIDE.split("latent0 ").skip(1) {
            let c = w.split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '-').next().unwrap_or("");
            if c.chars().all(|ch| ch.is_ascii_lowercase()) && !c.is_empty() && !["is", "can", "cannot", "starts", "keeps", "works", "uses", "says", "x", "and", "cli", "a", "the", "network", "with", "on"].contains(&c) {
                assert!(names.iter().any(|n| n == c), "the guide uses `latent0 {c}`, which is not a command");
            }
        }
        assert!(guide_sections(GUIDE, "token").contains("Scoped Tokens"));
    }

    #[test]
    fn slots_follow_memory() {
        assert_eq!(auto_slots(1024), 1);
        assert_eq!(auto_slots(2048), 1);
        assert_eq!(auto_slots(8192), 4);
        assert_eq!(auto_slots(1 << 20), 8);
    }

    #[test]
    fn one_product_version() {
        assert_eq!(latent0_sdk::VERSION, env!("CARGO_PKG_VERSION"), "apps/cli and crates/latent0-sdk must carry the same version");
        assert!(latent0_sdk::newer("0.10.0", "0.9.9") && !latent0_sdk::newer("0.2.0", "0.2.0") && !latent0_sdk::newer("x", "0.1.0"));
    }

    #[test]
    fn global_flag_values_are_not_commands() {
        let a = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(command_word(&a(&["latent0", "--token", "l0_x", "run", "hi"])).map(String::as_str), Some("run"));
        assert_eq!(command_word(&a(&["latent0", "--api-url", "http://127.0.0.1:1", "token", "list"])).map(String::as_str), Some("token"));
        assert_eq!(command_word(&a(&["latent0", "--token=l0_x", "whoami"])).map(String::as_str), Some("whoami"));
        assert_eq!(command_word(&a(&["latent0", "process", "a", "b"])).map(String::as_str), Some("process"));
    }

    #[test]
    fn unit_quotes_arguments_and_holds_no_secret() {
        assert_eq!(systemd_quote(r#"a "b" \ 50% $HOME"#), r#""a \"b\" \\ 50%% $$HOME""#);
        let u = service_unit(std::path::Path::new("/opt/l0/latent0"), std::path::Path::new("/srv/x y"), &["--name".into(), "Home GPU".into()], &[("LATENT0_API_URL".into(), "https://api.latent0.com".into())]);
        assert!(u.contains(r#"ExecStart="/opt/l0/latent0" "contribute" "--name" "Home GPU""#), "{u}");
        assert!(u.contains("WorkingDirectory=/srv/x y\n"));
        // systemd itself accepts the unit (where systemd-analyze exists)
        let dir = std::env::temp_dir().join(format!("l0-unit-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("latent0-contribute.service");
        std::fs::write(&f, service_unit(std::path::Path::new("/bin/true"), std::path::Path::new("/tmp"), &["--name".into(), "a b".into()], &[])).unwrap();
        if let Ok(o) = std::process::Command::new("systemd-analyze").args(["--user", "verify"]).arg(&f).output() {
            let err = String::from_utf8_lossy(&o.stderr);
            assert!(o.status.success() && !err.contains("latent0-contribute.service:"), "systemd-analyze: {err}");
        }
        let _ = std::fs::remove_dir_all(&dir);
        assert!(u.contains(r#"Environment="LATENT0_API_URL=https://api.latent0.com""#));
        assert!(u.contains("KillSignal=SIGINT"));
        assert!(!u.contains("l0_"), "no token in the unit");
    }
}

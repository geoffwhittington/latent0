import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowRight,
  Check,
  Code2,
  Copy,
  Download,
  Github,
  Laptop,
  Network,
  Server,
  ShieldCheck,
  Terminal,
} from 'lucide-react';

function CopyBlock({ title, code }) {
  const [copied, setCopied] = useState(false);
  const copy = () => {
    navigator.clipboard?.writeText(code).catch(() => {});
    setCopied(true);
    setTimeout(() => setCopied(false), 1600);
  };
  return (
    <div style={{ marginTop: 10 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
        <span style={{ fontSize: '0.76rem', fontWeight: 700, color: 'var(--ink-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
          {title}
        </span>
        <button type="button" className="btn btn-ghost btn-sm" onClick={copy}>
          {copied ? <Check size={13} color="var(--mint)" /> : <Copy size={13} />}
          {copied ? 'Copied' : 'Copy'}
        </button>
      </div>
      <pre className="code-block" style={{ margin: 0, overflowX: 'auto' }}>
        {code}
      </pre>
    </div>
  );
}

export default function HowToRunPage() {
  const [tab, setTab] = useState('local');

  return (
    <section className="section">
      <div className="container" style={{ maxWidth: 960 }}>
        {/* Header */}
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 14, marginBottom: 22 }}>
          <div>
            <div className="eyebrow">Quickstart · CLI, Desktop &amp; Self-Hosted</div>
            <h1 className="hero-title" style={{ marginBottom: 8 }}>How to Run Latent0</h1>
            <p className="lead" style={{ marginBottom: 0, maxWidth: '64ch' }}>
              Build from source with Cargo or install the CLI or native Linux Desktop app. Own
              hardware always runs free at 0 credits.
            </p>
          </div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <a
              href="https://github.com/latent0ai/latent0"
              target="_blank"
              rel="noopener noreferrer"
              className="btn btn-primary btn-sm"
            >
              <Github size={14} /> View Source
            </a>
            <Link to="/worker-security" className="btn btn-secondary btn-sm">
              <ShieldCheck size={14} /> Worker Safety
            </Link>
          </div>
        </div>

        {/* Two Primary Runtime Cards: CLI vs Desktop */}
        <div className="grid-2" style={{ gap: 18, marginBottom: 24 }}>
          <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <Terminal size={19} color="var(--purple)" />
                <h2 style={{ fontSize: '1.15rem', margin: 0 }}>CLI &amp; Local Server</h2>
              </div>
              <span className="badge badge-green">Linux · macOS · Win</span>
            </div>
            <p style={{ margin: 0, fontSize: '0.88rem', color: 'var(--ink-muted)', flex: 1 }}>
              One Rust binary embeds the local OpenAI-compatible API (<code>127.0.0.1:8080/v1</code>),
              dashboard, private client (<code>latent0 run</code>), and contributor worker host.
            </p>
            <pre className="code-block" style={{ margin: 0, fontSize: '0.76rem', padding: '8px 10px' }}>
              {`cargo run --release -p latent0-cli`}
            </pre>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginTop: 4 }}>
              <Link to="/cli" className="btn btn-primary btn-sm">
                <Download size={14} /> CLI Downloads &amp; Guide <ArrowRight size={14} />
              </Link>
              <Link to="/harnesses" className="btn btn-ghost btn-sm">
                <Code2 size={14} /> OpenCode / Codex / Pi →
              </Link>
            </div>
          </div>

          <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <Laptop size={19} color="var(--purple)" />
                <h2 style={{ fontSize: '1.15rem', margin: 0 }}>Native Desktop App</h2>
              </div>
              <span className="badge badge-purple">Rust + GPUI</span>
            </div>
            <p style={{ margin: 0, fontSize: '0.88rem', color: 'var(--ink-muted)', flex: 1 }}>
              System-tray GUI for choosing private or community pools, setting RAM/CPU/cache caps,
              configuring active schedules, and running the local OpenAI endpoint. Download Linux
              binaries or run directly from source with Cargo on Linux, macOS, or Windows.
            </p>
            <pre className="code-block" style={{ margin: 0, fontSize: '0.74rem', padding: '8px 10px', overflowX: 'auto' }}>
              {`cargo run --locked --release --manifest-path apps/desktop/Cargo.toml`}
            </pre>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginTop: 4 }}>
              <Link to="/desktop" className="btn btn-primary btn-sm">
                <Laptop size={14} /> Desktop App &amp; Screenshots <ArrowRight size={14} />
              </Link>
              <Link to="/worker-security" className="btn btn-ghost btn-sm">
                Uninstall &amp; Safety →
              </Link>
            </div>
          </div>
        </div>

        {/* Quick Examples Switcher */}
        <div className="card" style={{ marginBottom: 22 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 14 }}>
            <h2 style={{ fontSize: '1.18rem', margin: 0 }}>Quick Examples</h2>
            <div className="tabs" role="tablist" aria-label="Quick start examples">
              <button type="button" role="tab" aria-selected={tab === 'local'} className={`tab-btn${tab === 'local' ? ' active' : ''}`} onClick={() => setTab('local')}>
                Cargo (CLI &amp; Desktop)
              </button>
              <button type="button" role="tab" aria-selected={tab === 'private'} className={`tab-btn${tab === 'private' ? ' active' : ''}`} onClick={() => setTab('private')}>
                Private Client
              </button>
              <button type="button" role="tab" aria-selected={tab === 'lan'} className={`tab-btn${tab === 'lan' ? ' active' : ''}`} onClick={() => setTab('lan')}>
                LAN Pool
              </button>
              <button type="button" role="tab" aria-selected={tab === 'contribute'} className={`tab-btn${tab === 'contribute' ? ' active' : ''}`} onClick={() => setTab('contribute')}>
                Contribute Worker
              </button>
            </div>
          </div>

          {tab === 'local' && (
            <>
              <p style={{ margin: '0 0 8px', fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
                Build and run either the CLI or the native Desktop app straight from source with Cargo (Linux, macOS Apple Silicon/Intel, Windows). Local mode starts on <code>127.0.0.1:8080</code> and never joins the public network automatically.
              </p>
              <CopyBlock
                title="1. Clone & run the CLI (local server, private client & worker)"
                code={`git clone https://github.com/latent0ai/latent0.git && cd latent0
# Optional: build the embedded web dashboard UI
(cd services/web && npm ci && npm run build)
# Run directly with Cargo (or build ./target/release/latent0):
cargo run --release -p latent0-cli
# Run any CLI subcommand via Cargo:
cargo run --release -p latent0-cli -- run --local "What is the capital of Finland?"`}
              />
              <CopyBlock
                title="2. Run the Native Desktop App from source with Cargo"
                code={`# Builds and launches the native Rust + GPUI desktop app (Linux, macOS, Windows)
cargo run --locked --release --manifest-path apps/desktop/Cargo.toml

# Or compile the release binary without launching immediately:
cargo build --locked --release --manifest-path apps/desktop/Cargo.toml
./apps/desktop/target/release/latent0-desktop`}
              />
              <CopyBlock
                title="3. Call the local OpenAI-compatible API"
                code={`curl -fsS http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \\
  -d '{"model":"HuggingFaceTB/SmolLM2-135M-Instruct","messages":[{"role":"user","content":"What is the capital of Finland?"}],"max_tokens":48,"temperature":0}'`}
              />
            </>
          )}

          {tab === 'private' && (
            <>
              <p style={{ margin: '0 0 8px', fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
                Run verified secret-shared inference where prompts never leave your machine and your client downloads <code>0 B</code> of weight shards.
              </p>
              <CopyBlock
                title="Sign in and run a verified prompt"
                code={`latent0 login
latent0 run --local --stats \\
  --model HuggingFaceTB/SmolLM2-135M-Instruct \\
  "Explain Shamir secret sharing in two sentences."`}
              />
            </>
          )}

          {tab === 'lan' && (
            <>
              <p style={{ margin: '0 0 8px', fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
                Combine office or home machines into a private pool over direct pinned Noise-NK LAN links at 0 credits.
              </p>
              <CopyBlock
                title="Controller + additional worker machine"
                code={`# Controller machine:
latent0 serve --bind 0.0.0.0:8080
latent0 pools create "Home Lab"
latent0 pools routing home-lab --mode own_first --public-enabled false
latent0 pools token create home-lab --label "Workstation-1"

# Second machine:
latent0 contribute --api-url http://<CONTROLLER_LAN_IP>:8080 --key l0_pcontrib_... --memory-mib 8192`}
              />
            </>
          )}

          {tab === 'contribute' && (
            <>
              <p style={{ margin: '0 0 8px', fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
                Read <Link to="/worker-security">Before You Run a Worker</Link> first (covers listening ports, OS isolation via <code>systemd-run</code> / Docker, and complete uninstall).
              </p>
              <CopyBlock
                title="Contribute idle compute (strict outbound-only, explicit caps)"
                code={`latent0 login
LATENT0_AUTO_DIRECT=0 latent0 contribute \\
  --public --only-when-idle --no-auto-upgrade \\
  --memory-mib 4096 --cache-mib 16384 --threads 4`}
              />
            </>
          )}
        </div>

        {/* Footer cards to deeper pages */}
        <div className="grid-3" style={{ gap: 14 }}>
          <Link to="/self-hosted" className="card-flat" style={{ textDecoration: 'none', color: 'inherit' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 7, marginBottom: 4 }}>
              <Server size={16} color="var(--purple)" />
              <strong style={{ fontSize: '0.92rem' }}>Full Self-Hosted Stack →</strong>
            </div>
            <div style={{ fontSize: '0.82rem', color: 'var(--ink-muted)' }}>
              Postgres, Redis, standalone coordinator &amp; signed model registry.
            </div>
          </Link>
          <Link to="/benchmark" className="card-flat" style={{ textDecoration: 'none', color: 'inherit' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 7, marginBottom: 4 }}>
              <Network size={16} color="var(--purple)" />
              <strong style={{ fontSize: '0.92rem' }}>Measured Benchmarks →</strong>
            </div>
            <div style={{ fontSize: '0.82rem', color: 'var(--ink-muted)' }}>
              Local ceilings, 104 ms WAN runs &amp; downloadable raw JSON traces.
            </div>
          </Link>
          <Link to="/security" className="card-flat" style={{ textDecoration: 'none', color: 'inherit' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 7, marginBottom: 4 }}>
              <ShieldCheck size={16} color="var(--mint)" />
              <strong style={{ fontSize: '0.92rem' }}>Security Model →</strong>
            </div>
            <div style={{ fontSize: '0.82rem', color: 'var(--ink-muted)' }}>
              Exact Shamir, DPF-PIR &amp; Freivalds assumptions and limitations.
            </div>
          </Link>
        </div>
      </div>
    </section>
  );
}

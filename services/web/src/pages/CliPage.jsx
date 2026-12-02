import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowRight,
  Check,
  Code2,
  Copy,
  Cpu,
  Download,
  FileCheck2,
  Github,
  Globe2,
  Lock,
  Server,
  ShieldCheck,
  Wifi,
} from 'lucide-react';
import TerminalWalkthrough from '../components/TerminalWalkthrough';
import { RELEASES } from '../data/releases';

const AUTH_MODES = [
  {
    mode: 'Your own computer (Local)',
    auth: 'Zero setup — just run `latent0`',
    detail: 'Starts your private OpenAI API and dashboard at http://127.0.0.1:8080 automatically.',
  },
  {
    mode: 'Private team or multiple pools',
    auth: '--key l0_pcontrib_a,l0_pcontrib_b (or --pool a,b)',
    detail: 'Pass comma-separated keys or pool slugs (first = primary home pool, rest = connected). Pools dictate public policy; add `--workers 3` to launch multiple workers at once.',
  },
  {
    mode: 'Public network (earning credits)',
    auth: 'latent0 login && latent0 contribute --public',
    detail: 'Anyone on the public network can call your idle worker and verified work credits your account.',
  },
  {
    mode: 'Public network (anonymous volunteer)',
    auth: 'latent0 contribute --public (no token)',
    detail: 'Allowed with zero setup — prints a clear warning that verified work cannot be credited without signing in.',
  },
];

export default function CliPage() {
  const [copied, setCopied] = useState(false);
  const installCmd = `curl -fsSL ${RELEASES.installCliScript} | sh`;

  const copyInstall = async () => {
    try {
      await navigator.clipboard.writeText(installCmd);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // ignore
    }
  };

  return (
    <section className="section">
      <div className="container">
        <div style={{ maxWidth: 820, marginBottom: 24 }}>
          <div className="eyebrow">Latent0 CLI &amp; Local Server · {RELEASES.tag}</div>
          <h1 className="hero-title" style={{ marginBottom: 12 }}>
            One binary. <span className="accent">Everything built in.</span>
          </h1>
          <p className="lead" style={{ marginBottom: 20 }}>
            Run <code>latent0</code> on Linux (x86_64 / ARM64) or Windows (x86_64) to start a local
            OpenAI-compatible AI server &amp; dashboard, connect office hardware over zero-STUN LAN,
            run client-aided secret-shared inference, or contribute spare compute to one or multiple pools.
          </p>
          <div className="cta-row">
            <a href={RELEASES.cli.linuxX64.url} className="btn btn-primary">
              <Download size={16} />
              Download CLI {RELEASES.tag} (Linux x64)
            </a>
            <a
              href="https://github.com/latent0ai/latent0"
              target="_blank"
              rel="noopener noreferrer"
              className="btn btn-secondary"
            >
              <Github size={16} />
              Source on GitHub (AGPLv3)
            </a>
            <Link to="/self-hosted" className="btn btn-ghost">
              <Server size={16} />
              Self-Hosted Guide
            </Link>
            <Link to="/harnesses" className="btn btn-ghost">
              <Code2 size={16} />
              OpenCode / Codex / Pi Guide
            </Link>
          </div>
        </div>

        {/* Quick Install & Direct CDN Downloads */}
        <div className="card" style={{ marginBottom: 32, background: '#fbfaff', borderColor: 'var(--purple-border)' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 12 }}>
            <div>
              <h2 style={{ fontSize: '1.15rem', margin: 0 }}>CLI Install Guide ({RELEASES.tag})</h2>
              <div style={{ fontSize: '0.84rem', color: 'var(--ink-muted)', marginTop: 2 }}>
                Hosted on <code>cdn.latent0.com</code> with automatic SHA-256 verification.
              </div>
            </div>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
              <button type="button" className="btn btn-primary btn-sm" onClick={copyInstall}>
                {copied ? <Check size={14} /> : <Copy size={14} />}
                {copied ? 'Copied' : 'Copy One-Line Install'}
              </button>
              <a href={RELEASES.checksums} className="btn btn-ghost btn-sm">
                <FileCheck2 size={14} /> SHA256SUMS.txt
              </a>
            </div>
          </div>

          <pre className="code-block" style={{ margin: '0 0 14px', fontSize: '0.82rem' }}>{`# Linux (x86_64 & ARM64) — downloads from CDN, verifies SHA-256, installs to ~/.local/bin/latent0
${installCmd}
latent0 --version

# Windows (PowerShell) — download portable zip & run latent0.exe
Invoke-WebRequest -Uri "${RELEASES.cli.windowsX64.url}" -OutFile "latent0.zip"
Expand-Archive -Path "latent0.zip" -DestinationPath ".\\latent0" -Force
.\\latent0\\latent0.exe --version

# Build & run CLI from source with Cargo (Linux, macOS Apple Silicon, Windows — GNU AGPLv3)
git clone https://github.com/latent0ai/latent0.git && cd latent0
(cd services/web && npm ci && npm run build)
cargo build --release -p latent0-cli
./target/release/latent0                     # Local dashboard & OpenAI API on 127.0.0.1:8080
# Or run any CLI command directly via Cargo:
cargo run --release -p latent0-cli -- --help
cargo run --release -p latent0-cli -- contribute --public

# Or launch the native Desktop app from source with Cargo:
cargo run --locked --release --manifest-path apps/desktop/Cargo.toml`}</pre>

          <div className="grid-4" style={{ gap: 10 }}>
            {[RELEASES.cli.linuxX64, RELEASES.cli.linuxArm64, RELEASES.cli.windowsX64, RELEASES.server.linuxX64].map((item) => (
              <a
                key={item.filename}
                href={item.url}
                className="card-flat"
                style={{
                  padding: '12px 14px',
                  background: '#fff',
                  textDecoration: 'none',
                  color: 'inherit',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 4,
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
                  <strong style={{ fontSize: '0.88rem' }}>{item.label}</strong>
                  <Download size={14} color="var(--purple)" />
                </div>
                <div style={{ fontSize: '0.76rem', color: 'var(--ink-muted)' }}>{item.sub}</div>
                <div className="mono" style={{ fontSize: '0.7rem', color: 'var(--purple)', marginTop: 2, wordBreak: 'break-all' }}>
                  {item.filename}
                </div>
              </a>
            ))}
          </div>
        </div>

        {/* Live Animated Terminal Walkthrough */}
        <div style={{ marginBottom: 38 }}>
          <TerminalWalkthrough />
        </div>

        {/* Everyday commands */}
        <div style={{ marginBottom: 32 }}>
          <h2 style={{ fontSize: '1.45rem', marginBottom: 16 }}>Everyday commands</h2>
          <div className="grid-3">
            <div className="card">
              <div className="badge badge-green" style={{ marginBottom: 10 }}>1. Start locally</div>
              <h3 style={{ fontSize: '1.08rem', marginBottom: 8 }}>Free AI on your own machine</h3>
              <p style={{ fontSize: '0.9rem', color: 'var(--ink-muted)', marginBottom: 12 }}>
                Starts your local dashboard, OpenAI API, and worker on localhost. Zero credits ever spent.
              </p>
              <pre className="code-block" style={{ fontSize: '0.78rem' }}>{`latent0
latent0 status
latent0 run "Explain Shamir secret sharing"`}</pre>
            </div>

            <div className="card">
              <div className="badge badge-purple" style={{ marginBottom: 10 }}>2. Pool your team</div>
              <h3 style={{ fontSize: '1.08rem', marginBottom: 8 }}>Office laptops = virtual data centre</h3>
              <p style={{ fontSize: '0.9rem', color: 'var(--ink-muted)', marginBottom: 12 }}>
                Connect machines with one pool contribution key — auto-detects local LAN with zero STUN.
              </p>
              <pre className="code-block" style={{ fontSize: '0.78rem' }}>{`latent0 pools create "Acme Eng"
latent0 pools token create acme-eng --label "Lab"
latent0 contribute --key l0_pcontrib_a,l0_pcontrib_b --workers 3`}</pre>
            </div>

            <div className="card">
              <div className="badge badge-amber" style={{ marginBottom: 10 }}>3. Share idle power</div>
              <h3 style={{ fontSize: '1.08rem', marginBottom: 8 }}>Support OSS or earn credits</h3>
              <p style={{ fontSize: '0.9rem', color: 'var(--ink-muted)', marginBottom: 12 }}>
                Own &amp; connected pools always run first. Public work only uses idle capacity.
              </p>
              <pre className="code-block" style={{ fontSize: '0.78rem' }}>{`latent0 login
latent0 contribute --public --only-when-idle
latent0 contribute --pool oss-code-assistant`}</pre>
            </div>
          </div>
        </div>

        {/* Auth modes */}
        <div className="card" style={{ marginBottom: 32 }}>
          <h2 style={{ fontSize: '1.2rem', marginBottom: 14 }}>
            <Lock size={17} style={{ verticalAlign: 'middle', marginRight: 8, color: 'var(--purple)' }} />
            Clean, pool-governed access modes
          </h2>
          <div className="grid-2" style={{ gap: 12 }}>
            {AUTH_MODES.map((row) => (
              <div key={row.mode} className="card-flat">
                <div style={{ fontWeight: 700, marginBottom: 4 }}>{row.mode}</div>
                <div className="mono" style={{ fontSize: '0.8rem', color: 'var(--purple)', marginBottom: 6 }}>
                  {row.auth}
                </div>
                <div style={{ fontSize: '0.84rem', color: 'var(--ink-muted)' }}>{row.detail}</div>
              </div>
            ))}
          </div>
        </div>

        {/* Advanced deployment */}
        <div className="card-flat">
          <h2 style={{ fontSize: '1.15rem', marginBottom: 8 }}>
            <Server size={17} style={{ verticalAlign: 'middle', marginRight: 8, color: 'var(--purple)' }} />
            Advanced: self-host &amp; scale services independently
          </h2>
          <p style={{ fontSize: '0.9rem', color: 'var(--ink-muted)', marginBottom: 12 }}>
            Running on company infrastructure? The same <code>latent0</code> binary supports standalone
            service roles, gradual rolling upgrades (opt out via <code>--no-auto-upgrade</code>), and
            automatic 30-minute reconnect backoff across coordinator restarts:
          </p>
          <pre className="code-block" style={{ fontSize: '0.8rem' }}>{`latent0 serve --role coordinator --bind 127.0.0.1:8787
latent0 serve --role api --bind 127.0.0.1:8788
latent0 contribute --key l0_pcontrib_... --no-auto-upgrade`}</pre>
          <div style={{ display: 'flex', gap: 16, flexWrap: 'wrap', marginTop: 12, fontSize: '0.86rem' }}>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6, color: 'var(--ink-muted)' }}>
              <Wifi size={15} color="var(--mint)" /> Zero-STUN direct LAN detection
            </span>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6, color: 'var(--ink-muted)' }}>
              <ShieldCheck size={15} color="var(--mint)" /> Freivalds-verified external jobs
            </span>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6, color: 'var(--ink-muted)' }}>
              <Cpu size={15} color="var(--purple)" /> Free on your own hardware
            </span>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6, color: 'var(--ink-muted)' }}>
              <Globe2 size={15} color="var(--purple)" /> Pool-dictated public policies
            </span>
          </div>
        </div>
      </div>
    </section>
  );
}

import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Check,
  Copy,
  Database,
  Github,
  HardDrive,
  Laptop,
  Network,
  Scale,
  ShieldCheck,
  Terminal,
} from 'lucide-react';

function CopyBlock({ code, title }) {
  const [copied, setCopied] = useState(false);
  const copy = () => {
    if (typeof navigator !== 'undefined' && navigator.clipboard) {
      navigator.clipboard.writeText(code).catch(() => {});
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    }
  };
  return (
    <div style={{ marginTop: 10 }}>
      {title && (
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
          <span style={{ fontSize: '0.78rem', fontWeight: 700, color: 'var(--ink-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
            {title}
          </span>
          <button type="button" className="btn btn-ghost btn-sm" onClick={copy}>
            {copied ? <Check size={13} color="var(--mint)" /> : <Copy size={13} />}
            {copied ? 'Copied' : 'Copy'}
          </button>
        </div>
      )}
      <pre className="code-block" style={{ margin: 0, overflowX: 'auto' }}>
        {code}
      </pre>
    </div>
  );
}

export default function SelfHostedPage() {
  const [mode, setMode] = useState('local');

  return (
    <section className="section">
      <div className="container" style={{ maxWidth: 940 }}>
        {/* Header */}
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 14, marginBottom: 22 }}>
          <div>
            <div className="eyebrow">GNU AGPLv3 · Self-Hosting Guide</div>
            <h1 className="hero-title" style={{ marginBottom: 8 }}>
              Run Latent0 Locally or Across Your Team
            </h1>
            <p className="lead" style={{ marginBottom: 0, maxWidth: '64ch' }}>
              Pick your deployment mode below — from a single binary on <code>127.0.0.1:8080</code>{' '}
              to a multi-machine LAN pool or full self-hosted control plane.
            </p>
          </div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <a
              href="https://github.com/latent0ai/latent0"
              target="_blank"
              rel="noopener noreferrer"
              className="btn btn-primary btn-sm"
            >
              <Github size={14} /> GitHub
            </a>
            <Link to="/worker-security" className="btn btn-secondary btn-sm">
              Worker Safety
            </Link>
            <Link to="/benchmark" className="btn btn-ghost btn-sm">
              Benchmarks →
            </Link>
          </div>
        </div>

        {/* Mode Tabs */}
        <div className="tabs" role="tablist" aria-label="Self-hosting deployment modes" style={{ marginBottom: 18 }}>
          <button type="button" role="tab" aria-selected={mode === 'local'} className={`tab-btn${mode === 'local' ? ' active' : ''}`} onClick={() => setMode('local')}>
            <Laptop size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
            1. Single-Binary Local
          </button>
          <button type="button" role="tab" aria-selected={mode === 'lan'} className={`tab-btn${mode === 'lan' ? ' active' : ''}`} onClick={() => setMode('lan')}>
            <Network size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
            2. Multi-Machine LAN Pool
          </button>
          <button type="button" role="tab" aria-selected={mode === 'stack'} className={`tab-btn${mode === 'stack' ? ' active' : ''}`} onClick={() => setMode('stack')}>
            <Database size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
            3. Full Control Plane
          </button>
          <button type="button" role="tab" aria-selected={mode === 'registry'} className={`tab-btn${mode === 'registry' ? ' active' : ''}`} onClick={() => setMode('registry')}>
            <HardDrive size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
            4. Signed Registry
          </button>
        </div>

        {mode === 'local' && (
          <div className="card" style={{ marginBottom: 20 }}>
            <h2 style={{ fontSize: '1.18rem', margin: '0 0 8px', display: 'flex', alignItems: 'center', gap: 8 }}>
              <Terminal size={18} color="var(--purple)" /> Build &amp; Run Locally From Source
            </h2>
            <p style={{ margin: '0 0 12px', fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
              Requires Rust (stable) and Node.js 20+. Binds strictly to <code>127.0.0.1:8080</code>,
              never joins the public network automatically, and never downloads models until enabled.
            </p>
            <CopyBlock
              title="Clone, build, and start"
              code={`git clone https://github.com/latent0ai/latent0.git && cd latent0
(cd services/web && npm ci && npm run build)
cargo build --release -p latent0-cli
./target/release/latent0`}
            />
            <CopyBlock
              title="Expected startup output"
              code={`Dashboard: http://127.0.0.1:8080
API:       http://127.0.0.1:8080/v1
Pool:      personal (0 credits spent on your own hardware)`}
            />
            <CopyBlock
              title="First verified private request & stats"
              code={`./target/release/latent0 run --local --stats \\
  --model HuggingFaceTB/SmolLM2-135M-Instruct "The capital of Finland is"

# Or via OpenAI-compatible HTTP:
curl -fsS http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \\
  -d '{"model":"HuggingFaceTB/SmolLM2-135M-Instruct","messages":[{"role":"user","content":"What is the capital of Finland?"}],"max_tokens":48,"temperature":0}'`}
            />
          </div>
        )}

        {mode === 'lan' && (
          <div className="card" style={{ marginBottom: 20 }}>
            <h2 style={{ fontSize: '1.18rem', margin: '0 0 8px', display: 'flex', alignItems: 'center', gap: 8 }}>
              <Network size={18} color="var(--purple)" /> Pool Office or Home Machines Over LAN
            </h2>
            <p style={{ margin: '0 0 12px', fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
              Run the controller on one host, disable public overflow, and attach workers with
              scoped contribution keys (<code>l0_pcontrib_*</code>) over direct Noise-NK LAN links.
            </p>
            <CopyBlock
              title="1. On the LAN controller"
              code={`./target/release/latent0 serve --bind 0.0.0.0:8080
./target/release/latent0 pools create "Home Lab"
./target/release/latent0 pools routing home-lab --mode own_first --public-enabled false
./target/release/latent0 pools token create home-lab --label "Workstation-1"`}
            />
            <CopyBlock
              title="2. On each additional machine"
              code={`latent0 contribute \\
  --api-url http://<CONTROLLER_LAN_IP>:8080 \\
  --key l0_pcontrib_... \\
  --memory-mib 8192 --cache-mib 32768`}
            />
          </div>
        )}

        {mode === 'stack' && (
          <div className="card" style={{ marginBottom: 20 }}>
            <h2 style={{ fontSize: '1.18rem', margin: '0 0 8px', display: 'flex', alignItems: 'center', gap: 8 }}>
              <Database size={18} color="var(--purple)" /> Full Multi-User Control Plane (Postgres + Redis)
            </h2>
            <p style={{ margin: '0 0 12px', fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
              Migrations apply automatically on startup. Account auth uses email-first password +
              mandatory TOTP 2FA (no SMTP/email server required).
            </p>
            <CopyBlock
              title="Start backing services & launch coordinator + API"
              code={`docker compose up -d
cargo build --release --manifest-path services/api/Cargo.toml
cargo build --release --manifest-path services/coordinator/Cargo.toml

./services/coordinator/target/release/latent0-coordinator --bind 0.0.0.0:9000

DATABASE_URL=postgres://latent0:latent0@127.0.0.1:5432/latent0 \\
REDIS_URL=redis://127.0.0.1:6379 \\
LATENT0_WEB_DIR=./services/web/build \\
LATENT0_SIGNUP_GRANT_CREDITS=10000 \\
./services/api/target/release/latent0-api --bind 0.0.0.0:8080`}
            />
          </div>
        )}

        {mode === 'registry' && (
          <div className="card" style={{ marginBottom: 20 }}>
            <h2 style={{ fontSize: '1.18rem', margin: '0 0 8px', display: 'flex', alignItems: 'center', gap: 8 }}>
              <HardDrive size={18} color="var(--purple)" /> Quantize, Sign &amp; Serve Your Own Models
            </h2>
            <p style={{ margin: '0 0 12px', fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
              Every shard is SHA-256 content-addressed and Ed25519-signed with your{' '}
              <code>coordinator.pub</code> key. Workers refuse unsigned or tampered shards.
            </p>
            <CopyBlock
              title="Register & serve a signed model registry"
              code={`./target/release/latent0 engine registry register \\
  --model HuggingFaceTB/SmolLM2-135M-Instruct \\
  --registry-dir ./.latent0-registry

./target/release/latent0 serve --role registry \\
  --registry-dir ./.latent0-registry --bind 0.0.0.0:8090`}
            />
          </div>
        )}

        {/* Compact Security + License Footer */}
        <div className="grid-2" style={{ gap: 16 }}>
          <div className="card-flat">
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
              <ShieldCheck size={16} color="var(--mint)" />
              <strong style={{ fontSize: '0.92rem' }}>Single-Host Trust Note</strong>
            </div>
            <p style={{ margin: 0, fontSize: '0.83rem', color: 'var(--ink-muted)', lineHeight: 1.5 }}>
              Multiple worker processes on one host share one physical trust domain — true
              multi-party privacy requires separate physical operators. See{' '}
              <Link to="/security">Security Model</Link>.
            </p>
          </div>
          <div className="card-flat">
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
              <Scale size={16} color="var(--purple)" />
              <strong style={{ fontSize: '0.92rem' }}>GNU AGPLv3</strong>
            </div>
            <p style={{ margin: 0, fontSize: '0.83rem', color: 'var(--ink-muted)', lineHeight: 1.5 }}>
              Free to self-host, audit, and modify under <strong>AGPL-3.0-only</strong> (network
              modifications must offer Corresponding Source per Section 13).
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}

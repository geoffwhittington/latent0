import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowRight,
  Calendar,
  Check,
  Copy,
  Download,
  FileCheck2,
  HeartHandshake,
  Monitor,
  ShieldCheck,
  Sliders,
  Terminal,
  Wifi,
} from 'lucide-react';
import DesktopShowcase from '../components/DesktopShowcase';
import { RELEASES } from '../data/releases';

export default function DesktopPage() {
  const [copied, setCopied] = useState('');
  const installCmd = `curl -fsSL ${RELEASES.installDesktopScript} | sh`;
  const cargoDesktopCmd = `git clone https://github.com/latent0ai/latent0.git && cd latent0\ncargo run --locked --release --manifest-path apps/desktop/Cargo.toml`;

  const copyCmd = async (text, key) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(key);
      setTimeout(() => setCopied(''), 1800);
    } catch {
      // ignore
    }
  };

  return (
    <section className="section">
      <div className="container">
        {/* Hero */}
        <div style={{ textAlign: 'center', maxWidth: 780, margin: '0 auto 36px' }}>
          <div className="eyebrow">Latent0 Desktop {RELEASES.tag} · Native Rust + GPUI</div>
          <h1 className="hero-title" style={{ marginBottom: 12 }}>
            Sign in. Pick a pool. <span className="accent">Start contributing.</span>
          </h1>
          <p className="lead" style={{ maxWidth: '62ch', marginInline: 'auto', marginBottom: 22 }}>
            Built natively in Rust + GPUI. Connect your machine in 30 seconds, select one or
            multiple pools, set custom schedules and hardware limits right in the GUI, and let it
            run quietly in your system tray.
          </p>
          <div className="cta-row" style={{ justifyContent: 'center' }}>
            <a href={RELEASES.desktop.linuxX64.url} className="btn btn-primary hero-cta-lg">
              <Download size={17} />
              Download Desktop {RELEASES.tag} (Linux x64)
            </a>
            <Link to="/cli" className="btn btn-secondary hero-cta-lg">
              <Terminal size={16} />
              CLI Downloads (Linux / Win)
            </Link>
            <Link to="/pools" className="btn btn-ghost hero-cta-lg">
              <HeartHandshake size={17} />
              Contribute to a Pool
            </Link>
          </div>
          <div style={{ marginTop: 10, fontSize: '0.82rem', color: 'var(--ink-muted)' }}>
            Release <strong>{RELEASES.tag}</strong> ·{' '}
            <a href={RELEASES.checksums} style={{ color: 'var(--purple)' }}>SHA256SUMS.txt</a> ·{' '}
            <a href={RELEASES.latestJson} style={{ color: 'var(--purple)' }}>latest.json</a> ·{' '}
            Build &amp; run directly with Cargo on Linux, macOS (Apple Silicon / Intel), or Windows below.
          </div>
        </div>

        {/* Interactive Real Screenshots Gallery */}
        <div style={{ marginBottom: 42 }}>
          <DesktopShowcase />
        </div>

        {/* 3-Step Visual Summary */}
        <div className="grid-3" style={{ marginBottom: 34 }}>
          <div className="card">
            <div className="badge badge-purple" style={{ marginBottom: 10 }}>Step 1 · 15 seconds</div>
            <h2 style={{ fontSize: '1.12rem', marginBottom: 8 }}>Sign in or volunteer publicly</h2>
            <p style={{ margin: 0, fontSize: '0.9rem', color: 'var(--ink-muted)' }}>
              Approve your device in one click via browser login, paste a team pool key (<code>l0_pcontrib_*</code>),
              or click <strong>Run Public</strong> to volunteer anonymously (with a clear notice that credits require sign-in).
            </p>
          </div>

          <div className="card">
            <div className="badge badge-green" style={{ marginBottom: 10 }}>Step 2 · Multi-pool &amp; pool-governed</div>
            <h2 style={{ fontSize: '1.12rem', marginBottom: 8 }}>Choose one or more pools</h2>
            <p style={{ margin: 0, fontSize: '0.9rem', color: 'var(--ink-muted)' }}>
              Select your company pool, open-source community pools, or the Public Latent0 Network
              at once, and pick your <strong>Primary (1st)</strong> pool. Each pool dictates its own
              public serving &amp; routing policy — never overridden by client flags.
            </p>
          </div>

          <div className="card">
            <div className="badge badge-amber" style={{ marginBottom: 10 }}>Step 3 · Set &amp; forget</div>
            <h2 style={{ fontSize: '1.12rem', marginBottom: 8 }}>Schedule &amp; hardware caps</h2>
            <p style={{ margin: 0, fontSize: '0.9rem', color: 'var(--ink-muted)' }}>
              Pick 24/7, Nights, Evenings, or Weekends, cap CPU/RAM/cache, and enable idle-only mode.
              Close the window and Latent0 stays quietly in your menu bar or system tray.
            </p>
          </div>
        </div>

        {/* Technical Highlights */}
        <div className="grid-3" style={{ marginBottom: 34 }}>
          <div className="card-flat">
            <Wifi size={20} color="var(--mint)" style={{ marginBottom: 10 }} />
            <h3 style={{ fontSize: '1.05rem', marginBottom: 6 }}>Zero-STUN local LAN speed</h3>
            <p style={{ margin: 0, fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
              Machines on the same office or home network automatically connect directly over local
              LAN with pinned Noise-NK encryption — skipping STUN and cloud relays.
            </p>
          </div>

          <div className="card-flat">
            <ShieldCheck size={20} color="var(--purple)" style={{ marginBottom: 10 }} />
            <h3 style={{ fontSize: '1.05rem', marginBottom: 6 }}>Own pool always first</h3>
            <p style={{ margin: 0, fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
              Both the adaptive residency planner and task scheduler prioritize your own pool and
              connected partner pools first — public workloads only use spare idle capacity.
            </p>
          </div>

          <div className="card-flat">
            <Calendar size={20} color="var(--purple)" style={{ marginBottom: 10 }} />
            <h3 style={{ fontSize: '1.05rem', marginBottom: 6 }}>Signed auto-upgrades</h3>
            <p style={{ margin: 0, fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
              Optional Ed25519-verified automatic upgrades roll out gradually across the fleet, with
              a single toggle in the Resources tab if you prefer manual updates.
            </p>
          </div>
        </div>

        {/* Desktop App Install Guide card */}
        <div className="card" style={{ background: '#fbfaff', borderColor: 'var(--purple-border)' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12, marginBottom: 12 }}>
            <div>
              <h2 style={{ fontSize: '1.15rem', margin: 0, display: 'flex', alignItems: 'center', gap: 8 }}>
                <Monitor size={18} color="var(--purple)" />
                Desktop App Install Guide ({RELEASES.tag})
              </h2>
              <p style={{ margin: '4px 0 0', fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
                Installs the verified binary to <code>~/.local/bin/latent0-desktop</code> plus an application menu icon and launcher.
              </p>
            </div>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
              <button type="button" className="btn btn-primary btn-sm" onClick={() => copyCmd(installCmd, 'install')}>
                {copied === 'install' ? <Check size={14} /> : <Copy size={14} />}
                {copied === 'install' ? 'Copied command' : 'Copy Install Command'}
              </button>
              <button type="button" className="btn btn-secondary btn-sm" onClick={() => copyCmd(cargoDesktopCmd, 'cargo')}>
                {copied === 'cargo' ? <Check size={14} /> : <Copy size={14} />}
                {copied === 'cargo' ? 'Copied Cargo' : 'Copy Cargo Command'}
              </button>
              <a href={RELEASES.desktop.linuxX64.url} className="btn btn-secondary btn-sm">
                <Download size={14} /> Direct .tar.gz
              </a>
              <a href={RELEASES.checksums} className="btn btn-ghost btn-sm">
                <FileCheck2 size={14} /> SHA-256
              </a>
            </div>
          </div>

          <pre className="code-block" style={{ margin: '0 0 12px', fontSize: '0.82rem' }}>{`# 1. One-line install on Linux x86_64 (downloads from CDN & verifies SHA-256)
${installCmd}
latent0-desktop

# 2. Or build & run directly from source with Cargo (Linux, macOS Apple Silicon/Intel, Windows — Rust 1.95+)
git clone https://github.com/latent0ai/latent0.git && cd latent0
cargo run --locked --release --manifest-path apps/desktop/Cargo.toml

# Build release binary only (outputs apps/desktop/target/release/latent0-desktop):
cargo build --locked --release --manifest-path apps/desktop/Cargo.toml

# Manual Linux tarball install (alternative)
curl -fsSLO ${RELEASES.desktop.linuxX64.url}
tar -xzf ${RELEASES.desktop.linuxX64.filename}
./latent0-desktop`}</pre>

          <div style={{ display: 'flex', gap: 16, flexWrap: 'wrap', fontSize: '0.84rem', color: 'var(--ink-muted)' }}>
            <span className="check-item"><Check size={14} color="var(--mint)" /> Built-in local OpenAI API at <code>http://127.0.0.1:8080/v1</code> (<Link to="/harnesses" style={{ color: 'var(--purple)', fontWeight: 600 }}>OpenCode, Codex, Pi &amp; more</Link>)</span>
            <span className="check-item"><Check size={14} color="var(--mint)" /> Quiet menu-bar / system tray background mode</span>
            <span className="check-item"><Sliders size={14} color="var(--purple)" /> Local web dashboard remains <Link to="/cli" style={{ color: 'var(--purple)', fontWeight: 600 }}>CLI-only</Link></span>
          </div>
        </div>
      </div>
    </section>
  );
}

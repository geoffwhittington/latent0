import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import {
  AlertTriangle,
  ArrowRight,
  Check,
  CheckCircle2,
  ChevronDown,
  Copy,
  FileCheck2,
  Github,
  Lock,
  ShieldAlert,
  ShieldCheck,
  Terminal,
  Trash2,
} from 'lucide-react';
import { RELEASES } from '../data/releases';

function CopyPre({ title, code }) {
  const [copied, setCopied] = useState(false);
  const handleCopy = () => {
    navigator.clipboard?.writeText(code).catch(() => {});
    setCopied(true);
    setTimeout(() => setCopied(false), 1600);
  };
  return (
    <div style={{ marginTop: 10 }}>
      {title && (
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6, gap: 8 }}>
          <span style={{ fontSize: '0.78rem', fontWeight: 700, color: 'var(--ink-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
            {title}
          </span>
          <button type="button" className="btn btn-ghost btn-sm" onClick={handleCopy}>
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

const GH = 'https://github.com/latent0ai/latent0/blob/main';

const WORKER_QA = [
  {
    q: '1. What software am I installing?',
    a: 'A single compiled Rust binary (`latent0` CLI, or `latent0-desktop` native Rust GPUI tray app). Source code is published under GNU AGPLv3 at github.com/latent0ai/latent0. You can compile directly with `cargo build --release -p latent0-cli` instead of downloading a prebuilt binary.',
    sources: [
      { label: 'apps/cli/src/main.rs#L1-L40', href: `${GH}/apps/cli/src/main.rs#L1-L40` },
      { label: 'apps/desktop/Cargo.toml#L1-L34', href: `${GH}/apps/desktop/Cargo.toml#L1-L34` },
    ],
  },
  {
    q: '2. What executes on my machine?',
    a: 'Only fixed Rust numeric routines: finite-field and 32-bit ring quantized matrix-vector multiplication (`QMatrix`, `Q4Matrix`, `Ring32` AVX2, and optional exact `u32` WGSL GPU shaders when `--gpu auto` is enabled), Noise NK frame encryption/decryption, SHA-256 shard verification, and Ed25519 receipt signing. No Python interpreter, no Torch/pickle loader, no container runtime, and no scripting engine are embedded.',
    sources: [
      { label: 'crates/latent0-kernel/src/lib.rs#L148-L162', href: `${GH}/crates/latent0-kernel/src/lib.rs#L148-L162` },
      { label: 'crates/latent0-kernel/src/q4.rs#L1238-L1250', href: `${GH}/crates/latent0-kernel/src/q4.rs#L1238-L1250` },
    ],
  },
  {
    q: '3. Can other users execute arbitrary code?',
    a: 'There is no code-execution, plugin, or arbitrary-graph evaluation path in the protocol: workers only accept typed numeric job messages referencing a registered model digest and tensor range. Residual risk: as an unaudited native binary, parser/dependency bugs remain theoretically possible. Cryptographic secret sharing protects user prompts, NOT your host OS against binary bugs.',
    sources: [
      { label: 'crates/latent0-worker/src/worker.rs#L45-L60', href: `${GH}/crates/latent0-worker/src/worker.rs#L45-L60` },
    ],
  },
  {
    q: '4. Are downloaded model artifacts trusted?',
    a: 'Model manifests are signed with the pinned Ed25519 registry public key (`DEFAULT_COORDINATOR_PUBKEY`, hex `6418db98...`). Shards contain static quantized integer matrices and scales — never executable code or Python pickle files.',
    sources: [
      { label: 'crates/latent0-sdk/src/profile.rs#L12-L15', href: `${GH}/crates/latent0-sdk/src/profile.rs#L12-L15` },
    ],
  },
  {
    q: '5. Are model files verified before use?',
    a: 'Yes. Every shard is SHA-256 verified against the Ed25519-signed manifest when downloaded into the content-addressed cache AND re-verified before loading/mmapping (`read_verified_mapped`). Unsigned, corrupted, or mismatched digests are refused and deleted.',
    sources: [
      { label: 'crates/latent0-worker/src/cache.rs#L235-L270', href: `${GH}/crates/latent0-worker/src/cache.rs#L235-L270` },
      { label: 'crates/latent0-worker/src/cache.rs#L628-L636', href: `${GH}/crates/latent0-worker/src/cache.rs#L628-L636` },
    ],
  },
  {
    q: '6. What filesystem permissions does the worker need?',
    a: 'Only read/write access inside `$XDG_CONFIG_HOME/latent0/` (default `~/.config/latent0/`), storing `account.json` with mode `0600` inside a `0700` directory, worker identity keys and shard cache under `~/.config/latent0/contributors/<slug>/`, plus `~/.config/systemd/user/latent0-contribute.service` only if you run `--install-service`. No root/sudo privileges are needed.',
    sources: [
      { label: 'crates/latent0-sdk/src/profile.rs#L51-L91', href: `${GH}/crates/latent0-sdk/src/profile.rs#L51-L91` },
    ],
  },
  {
    q: '7. Which outbound network connections are required?',
    a: 'Three outbound HTTPS/WSS endpoints: (1) `https://api.latent0.com`, (2) `wss://coord.latent0.com` / `wss://relay.latent0.com` (blind WebSocket relay + optional authenticated STUN UDP/3478), and (3) `https://registry.latent0.com` (signed model shards). Optional: `https://cdn.latent0.com` checks for Ed25519-signed upgrades unless `--no-auto-upgrade` (`LATENT0_AUTO_UPGRADE=0`) is set.',
    sources: [
      { label: 'crates/latent0-sdk/src/profile.rs#L12-L15', href: `${GH}/crates/latent0-sdk/src/profile.rs#L12-L15` },
      { label: 'crates/latent0-sdk/src/updater.rs#L392-L398', href: `${GH}/crates/latent0-sdk/src/updater.rs#L392-L398` },
      { label: 'apps/cli/src/main.rs#L2344-L2380', href: `${GH}/apps/cli/src/main.rs#L2344-L2380` },
    ],
  },
  {
    q: '8. Does the worker expose listening ports?',
    a: 'By default, `latent0 contribute` binds an ephemeral TCP port (`0.0.0.0:0`) to accept optional zero-STUN direct LAN Noise-NK connections from same-pool peers (the API strips RFC1918 addresses across unrelated users). Set `LATENT0_AUTO_DIRECT=0` for strictly 100% outbound-only operation with zero listening sockets.',
    sources: [
      { label: 'crates/latent0-sdk/src/contributor.rs#L254-L270', href: `${GH}/crates/latent0-sdk/src/contributor.rs#L254-L270` },
    ],
  },
  {
    q: '9. Is worker execution sandboxed?',
    a: 'NO — NOT INSIDE THE BINARY YET. Today, `latent0 contribute` runs as a regular unprivileged user process without built-in Linux seccomp/Landlock or macOS App Sandbox enforcement. Use the hardened `systemd-run` or read-only Docker commands in the "Build & OS Isolation" tab for kernel-level isolation today.',
  },
  {
    q: '10. Can it access my personal files?',
    a: 'By design the worker only reads/writes inside `$XDG_CONFIG_HOME/latent0/` (and `--shared-cache-dir` if passed). Because the binary does not yet enforce an OS sandbox, it inherits your OS user permissions — run under a dedicated user or container if you want kernel-enforced isolation from `$HOME`.',
    sources: [
      { label: 'crates/latent0-sdk/src/profile.rs#L51-L62', href: `${GH}/crates/latent0-sdk/src/profile.rs#L51-L62` },
    ],
  },
  {
    q: '11. What happens when a worker receives malicious or malformed data?',
    a: 'Every peer channel requires a pinned Noise NK handshake (`Noise_NK_25519_ChaChaPoly_BLAKE2s`). Unauthenticated, replayed, oversized, or malformed frames fail deserialization and immediately drop the session. Jobs referencing unknown or mismatched model digests are refused before loading.',
    sources: [
      { label: 'crates/latent0-engine/src/channel.rs#L24', href: `${GH}/crates/latent0-engine/src/channel.rs#L24` },
      { label: 'crates/latent0-engine/src/channel.rs#L120-L150', href: `${GH}/crates/latent0-engine/src/channel.rs#L120-L150` },
    ],
  },
  {
    q: '12. How do I limit CPU, GPU, RAM, disk, and active hours?',
    a: 'CLI flags enforce explicit caps: `--memory-mib <MiB>`, `--cache-mib <MiB>`, `--threads <N>`, `--max-cpu-percent <1..100>`, `--gpu none|auto`, and `--only-when-idle`. The native Desktop app also provides visual schedules (24/7, Nights, Evenings, Weekends) and a pause button.',
    sources: [
      { label: 'apps/cli/src/main.rs#L540-L570', href: `${GH}/apps/cli/src/main.rs#L540-L570` },
    ],
  },
  {
    q: '13. How do I pause or stop participation?',
    a: 'Foreground CLI: press `Ctrl+C`. Linux systemd user service: `systemctl --user stop latent0-contribute`. Desktop tray app: click Pause or Quit.',
  },
  {
    q: '14. How do I uninstall everything and remove downloaded models?',
    a: 'Run `latent0 contribute --uninstall-service`, delete `~/.local/bin/latent0` (and `latent0-desktop`), and remove `~/.config/latent0`. Exact copyable commands for Linux, macOS, and Windows are in the "Complete Uninstall" tab.',
  },
];

export default function WorkerSecurityPage() {
  const [tab, setTab] = useState('qa');
  const [openIdx, setOpenIdx] = useState(7); // Default open: listening ports & sandbox

  return (
    <section className="section">
      <div className="container" style={{ maxWidth: 960 }}>
        {/* Header */}
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 14, marginBottom: 22 }}>
          <div>
            <div className="eyebrow">Contributor Security &amp; Host Safety · Code-Verified</div>
            <h1 className="hero-title" style={{ marginBottom: 8 }}>Before You Run a Worker</h1>
            <p className="lead" style={{ marginBottom: 0, maxWidth: '66ch' }}>
              Every answer below is verified directly against the Rust source code — including what
              is <strong>not</strong> sandboxed yet, which ports open by default, and how to remove
              everything cleanly.
            </p>
          </div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <a
              href="https://github.com/latent0ai/latent0"
              target="_blank"
              rel="noopener noreferrer"
              className="btn btn-primary btn-sm"
            >
              <Github size={14} /> Source (AGPLv3)
            </a>
            <a
              href="https://github.com/latent0ai/latent0/blob/main/SECURITY.md"
              target="_blank"
              rel="noopener noreferrer"
              className="btn btn-secondary btn-sm"
            >
              SECURITY.md
            </a>
            <Link to="/security" className="btn btn-ghost btn-sm">
              Protocol Security →
            </Link>
          </div>
        </div>

        {/* 10-Second Host Safety Audit Table */}
        <div
          className="card"
          style={{
            marginBottom: 22,
            borderColor: 'rgba(245, 158, 11, 0.45)',
            background: 'linear-gradient(135deg, rgba(124, 58, 237, 0.03) 0%, rgba(245, 158, 11, 0.05) 100%)',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 12 }}>
            <AlertTriangle size={18} color="var(--amber)" />
            <strong style={{ fontSize: '1rem' }}>10-Second Host Safety Audit (Code-Verified)</strong>
          </div>

          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Host Property</th>
                  <th>Actual Behavior Today</th>
                  <th>Source</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td><strong>Arbitrary Code Execution</strong></td>
                  <td>None by design — fixed Rust <code>QMatrix</code> numeric kernels only (no Python, pickle, or eval)</td>
                  <td className="mono" style={{ fontSize: '0.76rem' }}>
                    <a href={`${GH}/crates/latent0-kernel/src/lib.rs#L148-L162`} target="_blank" rel="noopener noreferrer">
                      latent0-kernel/src/lib.rs#L148-L162
                    </a>
                  </td>
                </tr>
                <tr>
                  <td><strong>Built-in OS Sandbox</strong></td>
                  <td><strong style={{ color: 'var(--amber)' }}>Not yet implemented</strong> (runs as your OS user; use <code>systemd-run</code> or Docker in the Build &amp; Isolation tab)</td>
                  <td className="mono" style={{ fontSize: '0.76rem' }}>
                    <button type="button" className="btn btn-ghost btn-sm" style={{ padding: '2px 6px' }} onClick={() => setTab('isolate')}>
                      Isolation →
                    </button>
                  </td>
                </tr>
                <tr>
                  <td><strong>Listening Ports</strong></td>
                  <td>Binds ephemeral <code>0.0.0.0:0</code> for LAN Noise-NK by default; set <code>LATENT0_AUTO_DIRECT=0</code> for 100% outbound-only</td>
                  <td className="mono" style={{ fontSize: '0.76rem' }}>
                    <a href={`${GH}/crates/latent0-sdk/src/contributor.rs#L254-L270`} target="_blank" rel="noopener noreferrer">
                      contributor.rs#L254-L270
                    </a>
                  </td>
                </tr>
                <tr>
                  <td><strong>Shard Verification</strong></td>
                  <td>Ed25519 manifest signature + SHA-256 verified on download and before load/mmap</td>
                  <td className="mono" style={{ fontSize: '0.76rem' }}>
                    <a href={`${GH}/crates/latent0-worker/src/cache.rs#L235-L270`} target="_blank" rel="noopener noreferrer">
                      cache.rs#L235-L270
                    </a>
                  </td>
                </tr>
                <tr>
                  <td><strong>Filesystem &amp; Auto-Upgrade</strong></td>
                  <td><code>~/.config/latent0/</code> (mode <code>0600</code>); Ed25519 auto-upgrade on by default (opt out: <code>--no-auto-upgrade</code>); <strong>not yet externally audited</strong></td>
                  <td className="mono" style={{ fontSize: '0.76rem', display: 'flex', flexDirection: 'column', gap: 2 }}>
                    <a href={`${GH}/crates/latent0-sdk/src/profile.rs#L51-L91`} target="_blank" rel="noopener noreferrer">
                      profile.rs#L51-L91
                    </a>
                    <a href={`${GH}/crates/latent0-sdk/src/updater.rs#L392-L398`} target="_blank" rel="noopener noreferrer">
                      updater.rs#L392-L398
                    </a>
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        {/* Clean 3-Tab Switcher */}
        <div className="tabs" role="tablist" aria-label="Worker security sections" style={{ marginBottom: 16 }}>
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'qa'}
            className={`tab-btn${tab === 'qa' ? ' active' : ''}`}
            onClick={() => setTab('qa')}
          >
            <ShieldCheck size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
            14 Security Q&amp;As
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'isolate'}
            className={`tab-btn${tab === 'isolate' ? ' active' : ''}`}
            onClick={() => setTab('isolate')}
          >
            <Lock size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
            Build &amp; OS Isolation
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'uninstall'}
            className={`tab-btn${tab === 'uninstall' ? ' active' : ''}`}
            onClick={() => setTab('uninstall')}
          >
            <Trash2 size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
            Complete Uninstall
          </button>
        </div>

        {/* Tab 1: Collapsible 14 Q&As + Existing vs Planned */}
        {tab === 'qa' && (
          <>
            <div className="card" style={{ marginBottom: 18 }}>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                {WORKER_QA.map((item, idx) => {
                  const isOpen = openIdx === idx;
                  return (
                    <div
                      key={item.q}
                      className="card-flat"
                      style={{
                        padding: 0,
                        overflow: 'hidden',
                        borderColor: isOpen ? 'var(--purple-border)' : 'var(--border)',
                      }}
                    >
                      <button
                        type="button"
                        aria-expanded={isOpen}
                        onClick={() => setOpenIdx(isOpen ? -1 : idx)}
                        style={{
                          width: '100%',
                          textAlign: 'left',
                          background: isOpen ? 'var(--surface-soft)' : 'transparent',
                          border: 'none',
                          padding: '12px 15px',
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'space-between',
                          gap: 12,
                          cursor: 'pointer',
                          color: 'var(--ink)',
                          fontWeight: 600,
                          fontSize: '0.92rem',
                        }}
                      >
                        <span>{item.q}</span>
                        <ChevronDown
                          size={15}
                          color="var(--ink-muted)"
                          style={{
                            flexShrink: 0,
                            transform: isOpen ? 'rotate(180deg)' : 'rotate(0deg)',
                            transition: 'transform 0.16s',
                          }}
                        />
                      </button>
                      {isOpen && (
                        <div
                          style={{
                            padding: '11px 15px 13px',
                            borderTop: '1px solid var(--border)',
                            fontSize: '0.86rem',
                            color: 'var(--ink-muted)',
                            lineHeight: 1.6,
                          }}
                        >
                          <div>{item.a}</div>
                          {item.sources && item.sources.length > 0 && (
                            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginTop: 9 }}>
                              {item.sources.map((src) => (
                                <a
                                  key={src.href}
                                  href={src.href}
                                  target="_blank"
                                  rel="noopener noreferrer"
                                  className="badge badge-purple mono"
                                  style={{ fontSize: '0.72rem', textDecoration: 'none' }}
                                >
                                  {src.label} ↗
                                </a>
                              ))}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>

            <div className="grid-2" style={{ gap: 16 }}>
              <div className="card-flat" style={{ borderColor: 'rgba(16, 185, 129, 0.35)' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8 }}>
                  <CheckCircle2 size={16} color="var(--mint)" />
                  <strong style={{ fontSize: '0.96rem' }}>Existing Protections</strong>
                </div>
                <ul style={{ margin: 0, paddingLeft: 18, fontSize: '0.84rem', color: 'var(--ink-muted)', lineHeight: 1.6 }}>
                  <li>Fixed Rust matmul kernels only (no Python/pickle/eval)</li>
                  <li>Ed25519 manifest + SHA-256 shard verification before load</li>
                  <li>Pinned Noise NK peer transport; explicit RAM/disk/CPU caps</li>
                  <li>Opt-outs: <code>LATENT0_AUTO_DIRECT=0</code> &amp; <code>--no-auto-upgrade</code></li>
                </ul>
              </div>
              <div className="card-flat" style={{ borderColor: 'rgba(245, 158, 11, 0.4)' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8 }}>
                  <ShieldAlert size={16} color="var(--amber)" />
                  <strong style={{ fontSize: '0.96rem' }}>Planned Improvements</strong>
                </div>
                <ul style={{ margin: 0, paddingLeft: 18, fontSize: '0.84rem', color: 'var(--ink-muted)', lineHeight: 1.6 }}>
                  <li>Built-in OS sandboxing (Linux Landlock + seccomp-bpf; macOS profile)</li>
                  <li>Independent external cryptographic &amp; systems security audit</li>
                  <li>SLSA provenance attestations &amp; signed macOS/Windows desktop builds</li>
                </ul>
              </div>
            </div>
          </>
        )}

        {/* Tab 2: Build From Source & OS Isolation */}
        {tab === 'isolate' && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
            <div className="card">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 8 }}>
                <h2 style={{ fontSize: '1.14rem', margin: 0, display: 'flex', alignItems: 'center', gap: 8 }}>
                  <Terminal size={17} color="var(--purple)" /> Build From Source &amp; Verify Checksums
                </h2>
                <a href={RELEASES.checksums} className="btn btn-secondary btn-sm">
                  <FileCheck2 size={14} /> SHA256SUMS.txt ({RELEASES.tag})
                </a>
              </div>
              <CopyPre
                title="Compile from source (strict outbound-only, no auto-upgrade)"
                code={`git clone https://github.com/latent0ai/latent0.git && cd latent0
(cd services/web && npm ci && npm run build)
cargo build --release -p latent0-cli

LATENT0_AUTO_DIRECT=0 ./target/release/latent0 contribute \\
  --public --only-when-idle --no-auto-upgrade \\
  --memory-mib 4096 --cache-mib 16384 --threads 4`}
              />
              <CopyPre
                title="Verify prebuilt Linux x86_64 tarball"
                code={`curl -fsSLO ${RELEASES.cli.linuxX64.url}
curl -fsSLO ${RELEASES.checksums}
sha256sum --ignore-missing -c SHA256SUMS.txt`}
              />
            </div>

            <div className="card">
              <h2 style={{ fontSize: '1.14rem', margin: '0 0 8px', display: 'flex', alignItems: 'center', gap: 8 }}>
                <Lock size={17} color="var(--purple)" /> Recommended OS Isolation (Until Native Sandbox Ships)
              </h2>
              <CopyPre
                title="Linux systemd-run (home directory inaccessible, read-only system)"
                code={`mkdir -p /tmp/latent0-sandbox-cfg
systemd-run --user --wait --pty \\
  -p ProtectHome=yes -p ProtectSystem=strict -p PrivateTmp=yes -p NoNewPrivileges=yes \\
  -p ReadWritePaths=/tmp/latent0-sandbox-cfg -p MemoryMax=6G \\
  -E XDG_CONFIG_HOME=/tmp/latent0-sandbox-cfg -E LATENT0_AUTO_DIRECT=0 \\
  "$HOME/.local/bin/latent0" contribute --public --no-auto-upgrade --memory-mib 4096 --cache-mib 12288`}
              />
              <CopyPre
                title="Docker (unprivileged, read-only rootfs, dropped capabilities)"
                code={`docker run --rm --init \\
  --read-only --cap-drop=ALL --security-opt=no-new-privileges \\
  --memory=6g --cpus=4 \\
  -v latent0-cache:/var/lib/latent0 -e XDG_CONFIG_HOME=/var/lib/latent0 -e LATENT0_AUTO_DIRECT=0 \\
  -v "$HOME/.local/bin/latent0:/usr/local/bin/latent0:ro" \\
  debian:bookworm-slim /usr/local/bin/latent0 contribute --public --no-auto-upgrade --memory-mib 4096 --cache-mib 12288`}
              />
            </div>
          </div>
        )}

        {/* Tab 3: Complete Uninstall */}
        {tab === 'uninstall' && (
          <div className="card">
            <h2 style={{ fontSize: '1.14rem', margin: '0 0 8px', display: 'flex', alignItems: 'center', gap: 8 }}>
              <Trash2 size={17} color="var(--purple)" /> Complete Uninstall &amp; Model Cleanup
            </h2>
            <p style={{ margin: '0 0 10px', fontSize: '0.86rem', color: 'var(--ink-muted)' }}>
              Zero root services or kernel modules are installed. Run these commands to remove every
              binary, user service, key, and downloaded model shard.
            </p>
            <CopyPre
              title="Linux"
              code={`latent0 contribute --uninstall-service 2>/dev/null || true
systemctl --user stop latent0-contribute 2>/dev/null || true
rm -f ~/.config/systemd/user/latent0-contribute.service
rm -f ~/.local/bin/latent0 ~/.local/bin/latent0-desktop ~/.local/share/applications/latent0-desktop.desktop
rm -rf "\${XDG_CONFIG_HOME:-$HOME/.config}/latent0"`}
            />
            <CopyPre
              title="macOS"
              code={`pkill -x latent0 2>/dev/null || true
rm -f ~/.local/bin/latent0
rm -rf "\${XDG_CONFIG_HOME:-$HOME/.config}/latent0"`}
            />
            <CopyPre
              title="Windows (PowerShell)"
              code={`Stop-Process -Name latent0 -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force .\\latent0, "$env:USERPROFILE\\.config\\latent0" -ErrorAction SilentlyContinue`}
            />
          </div>
        )}
      </div>
    </section>
  );
}

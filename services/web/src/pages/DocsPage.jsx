import React from 'react';
import { Link } from 'react-router-dom';
import {
  Activity,
  ArrowRight,
  BookOpen,
  Github,
  KeyRound,
  Layers,
  ShieldCheck,
  Sparkles,
  Terminal,
  Wifi,
} from 'lucide-react';
import CodeTabs from '../components/CodeTabs';

export default function DocsPage() {
  return (
    <section className="section">
      <div className="container">
        <div className="eyebrow">Documentation</div>
        <h1 className="hero-title" style={{ marginBottom: 10 }}>
          Start simple. Go as deep as you want.
        </h1>
        <p className="lead" style={{ maxWidth: '66ch', marginBottom: 18 }}>
          Whether you want to build locally from source with Cargo, audit the worker threat model,
          inspect measured local/WAN benchmarks, or read the exact cryptographic assumptions behind
          split-compute verification — it&apos;s all linked directly below.
        </p>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, marginBottom: 28 }}>
          <Link to="/try" className="btn btn-primary btn-sm">How One Prompt Runs</Link>
          <Link to="/benchmarks" className="btn btn-secondary btn-sm">Measured Benchmarks</Link>
          <Link to="/security" className="btn btn-secondary btn-sm">What Latent0 Guarantees</Link>
          <Link to="/worker-security" className="btn btn-secondary btn-sm">Before You Run a Worker</Link>
          <Link to="/self-hosted" className="btn btn-secondary btn-sm">Self-Hosted Guide</Link>
        </div>

        {/* Basics */}
        <div className="card" style={{ marginBottom: 24 }}>
          <div className="badge badge-green" style={{ marginBottom: 10 }}>Basics · 30-second setup</div>
          <h2 style={{ fontSize: '1.22rem', marginBottom: 10, display: 'flex', alignItems: 'center', gap: 8 }}>
            <Sparkles size={18} color="var(--mint)" /> Run Latent0 on your hardware
          </h2>
          <p style={{ marginTop: 0, fontSize: '0.93rem', color: 'var(--ink-muted)' }}>
            Use the native <Link to="/desktop" style={{ color: 'var(--purple)', fontWeight: 600 }}>Latent0 Desktop App</Link> to
            connect your machine to one or more pools with GUI schedules and hardware caps, or run{' '}
            <code>latent0</code> in a terminal to start your local OpenAI-compatible server and
            dashboard at <code>http://127.0.0.1:8080</code> (local dashboard hosting is CLI-only).
            Own-device and own-pool inference always costs zero credits.
          </p>
          <pre className="code-block">{`# Install Latent0 CLI v0.3.0 (Linux x86_64 & ARM64, SHA-256 verified)
curl -fsSL https://cdn.latent0.com/install.sh | sh

# Or install the native Desktop GUI (Linux x86_64)
curl -fsSL https://cdn.latent0.com/install-desktop.sh | sh

# Start your local AI server & dashboard at http://127.0.0.1:8080 (CLI-only)
latent0

# Or contribute to the public network (sign in to earn credits!)
latent0 login
latent0 contribute --public --only-when-idle`}</pre>
        </div>

        {/* Developers & Teams */}
        <div style={{ marginBottom: 10 }}>
          <div className="badge badge-purple" style={{ marginBottom: 8 }}>Pools, Policies &amp; Community Badges</div>
        </div>
        <div className="grid-2" style={{ gap: 18, marginBottom: 24 }}>
          <div className="card">
            <h2 style={{ fontSize: '1.12rem', marginBottom: 10, display: 'flex', alignItems: 'center', gap: 8 }}>
              <Terminal size={18} color="var(--purple)" /> Pool-Dictated Public Policy
            </h2>
            <p style={{ marginTop: 0, fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
              Pools themselves dictate whether requests can overflow to the public network
              (<code>public_network_enabled</code>) and whether pool workers may serve public
              requests when idle (<code>allow_public_serving</code>) — never overridden by CLI or Desktop flags.
            </p>
            <pre className="code-block">{`# Create a private team pool and contribution key
latent0 pools create "Acme Eng"
latent0 pools token create acme-eng --label "Workstation-1"

# Attach 3 workers to one or multiple pools (comma-separated keys or slugs)
latent0 contribute --key l0_pcontrib_a,l0_pcontrib_b --workers 3
latent0 contribute --pool acme-eng,oss-code-assistant

# Opt out of automatic signed upgrades if desired
latent0 contribute --key l0_pcontrib_... --no-auto-upgrade`}</pre>
          </div>

          <div className="card">
            <h2 style={{ fontSize: '1.12rem', marginBottom: 10, display: 'flex', alignItems: 'center', gap: 8 }}>
              <Github size={18} color="var(--purple)" /> Community-Powered AI &amp; GitHub Badges
            </h2>
            <p style={{ marginTop: 0, fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
              Embed a live SVG badge in any repository README. Clicking it opens an OAuth-style
              permission screen where supporters pick which of their pools donates idle compute:
            </p>
            <pre className="code-block">{`[![Contribute AI Compute](https://api.latent0.com/v1/badges/pool/<slug>.svg)](https://latent0.com/contribute/<slug>)

# Styles: ?style=violet (default), ?style=dark, ?style=compact`}</pre>
            <div style={{ marginTop: 10, display: 'flex', gap: 10, flexWrap: 'wrap' }}>
              <Link to="/community" className="btn btn-secondary btn-sm">
                Open Badge Builder <ArrowRight size={14} />
              </Link>
              <Link to="/pools" className="btn btn-ghost btn-sm">
                Preview Consent Flow →
              </Link>
            </div>
          </div>
        </div>

        <div className="card" style={{ marginBottom: 28 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 12 }}>
            <h2 style={{ fontSize: '1.15rem', margin: 0, display: 'flex', alignItems: 'center', gap: 8 }}>
              <BookOpen size={18} color="var(--purple)" /> Drop-in OpenAI-Compatible API
            </h2>
            <Link to="/harnesses" className="btn btn-secondary btn-sm">
              OpenCode, Codex, Pi &amp; Claude Code Guide <ArrowRight size={14} />
            </Link>
          </div>
          <CodeTabs />
          <div className="card-flat" style={{ marginTop: 14, background: 'var(--surface-soft)', fontSize: '0.85rem', color: 'var(--ink-muted)', lineHeight: 1.55 }}>
            <strong style={{ color: 'var(--ink)' }}>Adaptive execution &amp; fail-closed privacy policies:</strong>{' '}
            Pass optional <code>security_mode</code> (<code>shamir</code> default, <code>ring32</code> fast 2-party tier,{' '}
            <code>ring32-gpu</code> client-aided WGSL GPU, <code>tee</code>, or <code>hybrid</code>) and{' '}
            <code>privacy_policy</code> (<code>crypto_only</code>, <code>tee_attested</code>, or <code>any_approved</code>)
            on <code>POST /v1/chat/completions</code> or <code>POST /v1/sessions</code>. Automatic placement never
            silently weakens policy — contradictory combinations (e.g., <code>crypto_only</code> + <code>tee</code>) fail closed with{' '}
            <code>HTTP 400</code>.
          </div>
        </div>

        {/* Deep Dive */}
        <div style={{ marginBottom: 10 }}>
          <div className="badge badge-gray" style={{ marginBottom: 8 }}>Deep Dive · Security Model &amp; Honest Threat Boundaries</div>
        </div>

        {/* Prominent Local vs Hosted Privacy Boundary Callout */}
        <div
          className="card"
          style={{
            marginBottom: 18,
            borderColor: 'rgba(245, 158, 11, 0.45)',
            background: 'linear-gradient(135deg, rgba(16, 185, 129, 0.05) 0%, rgba(245, 158, 11, 0.07) 100%)',
          }}
        >
          <h3 style={{ fontSize: '1.08rem', margin: '0 0 10px' }}>
            Crucial Distinction: Local Private Client vs. Hosted <code>/v1</code> Gateway
          </h3>
          <div className="grid-2" style={{ gap: 14 }}>
            <div className="card-flat" style={{ borderColor: 'rgba(16, 185, 129, 0.35)' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
                <span className="badge badge-green">End-to-end prompt privacy</span>
                <strong style={{ fontSize: '0.92rem' }}>Local Private Client</strong>
              </div>
              <p style={{ margin: 0, fontSize: '0.86rem', color: 'var(--ink-muted)', lineHeight: 1.5 }}>
                When you run <code>latent0 run</code>, the local server (<code>http://127.0.0.1:8080/v1</code>),
                or Latent0 Desktop, your prompt, embeddings, KV cache, non-linearities, and logits{' '}
                <strong>never leave your device</strong>. Workers receive only finite-field secret
                shares over pinned Noise NK links.
              </p>
            </div>
            <div className="card-flat" style={{ borderColor: 'rgba(245, 158, 11, 0.45)' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
                <span className="badge badge-amber">Gateway sees plaintext</span>
                <strong style={{ fontSize: '0.92rem' }}>Hosted <code>/v1</code> Gateway</strong>
              </div>
              <p style={{ margin: 0, fontSize: '0.86rem', color: 'var(--ink-muted)', lineHeight: 1.5 }}>
                Calling <code>https://api.latent0.com/v1/chat/completions</code> (or the browser
                demo) runs the client <strong>on our gateway server</strong>. The gateway sees your
                plaintext prompt and response—just like any hosted LLM API—while downstream workers
                still see only secret shares. <strong>Use the local client</strong> whenever
                confidentiality from the gateway operator matters.
              </p>
            </div>
          </div>
        </div>

        <div className="grid-2" style={{ gap: 18, marginBottom: 18 }}>
          <div className="card-flat">
            <h3 style={{ fontSize: '1.05rem', marginBottom: 8, display: 'flex', alignItems: 'center', gap: 8 }}>
              <ShieldCheck size={17} color="var(--purple)" /> What Is Verified (and Exact Assumptions)
            </h3>
            <ul style={{ margin: 0, paddingLeft: 18, fontSize: '0.88rem', color: 'var(--ink-muted)', lineHeight: 1.55 }}>
              <li>
                <strong>Outsourced linear layers (Freivalds):</strong> Checks only the outsourced
                matrix-vector multiplications over <code>F_P</code> (<code>P = 2⁶¹−1</code>, or
                repeated independent compact <code>M31</code>/<code>M19</code> challenges). Under{' '}
                <em>independently sampled secret client challenges</em> and exact non-wrapping
                finite-field arithmetic (<code>|W_q x_q| &lt; P/2</code>), a tampered linear output
                passes a single check over <code>F_P</code> with probability ≤ <code>1/P ≈ 2⁻⁶¹</code>.
              </li>
              <li>
                <strong>Authenticated weights:</strong> Polynomial consistency alone does not prove
                workers ran the registered weights. Distributed Freivalds (<code>n ≥ t+2</code>{' '}
                independent operators) binds checks to coordinator-signed per-tensor weight
                fingerprints <code>SHA256(sᵀ W mod P)</code> (catching non-adaptive substitution
                even across all <code>n</code> workers; defending adaptive <code>n</code>-of-<code>n</code>{' '}
                collusion requires <code>--verify-mode centralized</code>).
              </li>
              <li>
                <strong>Ed25519 receipts = attribution, not correctness:</strong> Signed receipts
                bind a worker key to <code>(job_id, round, layer, blake3(payload))</code> for
                cheater quarantine and credit settlement; they do <em>not</em> by themselves prove
                the math was correct.
              </li>
              <li>
                <strong>Non-linearities &amp; embeddings:</strong> RMSNorm, RoPE, SiLU, softmax, KV
                cache, and sampling run locally on the client (never outsourced). Remote embeddings
                use 3-party collusion-private BGI-15 DPF-PIR.
              </li>
            </ul>
          </div>
          <div className="card-flat">
            <h3 style={{ fontSize: '1.05rem', marginBottom: 8, display: 'flex', alignItems: 'center', gap: 8 }}>
              <Layers size={17} color="var(--amber)" /> Trust Assumptions &amp; What Is NOT Hidden
            </h3>
            <ul style={{ margin: 0, paddingLeft: 18, fontSize: '0.88rem', color: 'var(--ink-muted)', lineHeight: 1.55 }}>
              <li>
                <strong>Threshold non-collusion &amp; Ring32:</strong> Shamir secret sharing (
                <code>t=2, n=4</code> or <code>t=1, n=3</code>) hides activations while at most{' '}
                <code>t</code> operators collude; the faster 2-party <code>ring32</code> /{' '}
                <code>ring32-gpu</code> tiers hide activations while the 2 parties do not collude.
                Per-worker AMD SEV-SNP TEE attestation is supported in code and strictly enforced by
                the API, but has not yet been verified on physical SEV-SNP silicon.
              </li>
              <li>
                <strong>Sybil / operator independence:</strong> Distinct authenticated accounts on an
                open public network do not cryptographically prove independent real-world entities.
                Use private or known-operator pools when guaranteed trust-domain isolation is required.
              </li>
              <li>
                <strong>Metadata &amp; PRG shares:</strong> Model ID, approximate token counts,
                session timing, and public model weights remain visible. Seed-compressed shares rely
                on ChaCha20 computational security (set <code>LATENT0_SS_FULL_SHARES=1</code> for
                full information-theoretic vector shares).
              </li>
            </ul>
          </div>
        </div>
        <div className="grid-2" style={{ gap: 18 }}>
          <div className="card-flat">
            <h3 style={{ fontSize: '1.05rem', marginBottom: 8, display: 'flex', alignItems: 'center', gap: 8 }}>
              <Activity size={17} color="var(--purple)" /> Adaptive Self-Learning Residency Planner
            </h3>
            <p style={{ margin: 0, fontSize: '0.9rem', color: 'var(--ink-muted)' }}>
              The coordinator forecasts hourly, daily, and weekly model demand with lightweight EWMA
              + Holt seasonal forecasting, preloads complete ready-to-execute model paths onto reliable
              idle workers, strictly prioritizes <strong>own pool → connected pools → public</strong>,
              and persists learned state across restarts.
            </p>
          </div>
          <div className="card-flat">
            <h3 style={{ fontSize: '1.05rem', marginBottom: 8, display: 'flex', alignItems: 'center', gap: 8 }}>
              <Wifi size={17} color="var(--mint)" /> Zero-STUN LAN &amp; Non-Transitive Pools
            </h3>
            <p style={{ margin: 0, fontSize: '0.9rem', color: 'var(--ink-muted)' }}>
              Workers automatically advertise direct RFC1918 LAN endpoints to same-pool peers so
              same-network clients connect via pinned Noise-NK WebSockets without touching STUN or
              relays. Local mode starts with a <code>personal</code> pool; hosted accounts create
              pools explicitly with bilateral opt-in, non-transitive grants, and an idempotent credit
              ledger. <KeyRound size={13} style={{ verticalAlign: 'middle' }} />{' '}
              <Link to="/developers" style={{ color: 'var(--purple)', fontWeight: 600 }}>See full REST API →</Link>
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}

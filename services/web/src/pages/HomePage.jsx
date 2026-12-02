import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Activity,
  ArrowRight,
  BarChart3,
  Cpu,
  Github,
  HeartHandshake,
  HelpCircle,
  Server,
  ShieldCheck,
  Terminal,
} from 'lucide-react';
import PublicPromptTester from '../components/PublicPromptTester';
import HeroAdStage from '../components/HeroAdStage';
import {
  getNetworkSummary,
  getPoolBadgeUrl,
  getPublicStats,
} from '../utils/api';

function shortModel(id) {
  return String(id || '').split('/').pop();
}

export default function HomePage() {
  const [telemetry, setTelemetry] = useState({
    loading: true,
    error: false,
    summary: null,
    publicStats: null,
  });

  useEffect(() => {
    let cancelled = false;
    Promise.allSettled([getNetworkSummary(), getPublicStats()]).then(([sumRes, pubRes]) => {
      if (cancelled) return;
      const summary = sumRes.status === 'fulfilled' ? sumRes.value : null;
      const publicStats = pubRes.status === 'fulfilled' ? pubRes.value : null;
      setTelemetry({
        loading: false,
        error: !summary && !publicStats,
        summary,
        publicStats,
      });
    });
    return () => {
      cancelled = true;
    };
  }, []);

  const connectedWorkers =
    telemetry.publicStats?.total_workers ??
    telemetry.summary?.workers?.connected ??
    telemetry.summary?.warm_goal?.connected_nodes ??
    null;
  const completedJobs = telemetry.summary?.cumulative?.completed_requests ?? null;
  const availableModels = Array.isArray(telemetry.publicStats?.available_models)
    ? telemetry.publicStats.available_models
    : [];
  const registeredModels = telemetry.summary?.models?.registered ?? (availableModels.length || null);

  return (
    <>
      {/* ── 1. HERO WITH FIRST-CLASS LIVE PROMPT RUNNER ── */}
      <section className="hero-section hero-ad-section">
        <div className="container">
          <div className="hero-ad-grid">
            <div className="hero-ad-copy">
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center', marginBottom: 14 }}>
                <a
                  href="https://github.com/latent0ai/latent0"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="badge badge-purple"
                  style={{ display: 'inline-flex', alignItems: 'center', gap: 6, textDecoration: 'none' }}
                >
                  <Github size={13} /> Open Source · GNU AGPLv3
                </a>
                <span className="badge badge-gray">Share compute. Not data.</span>
              </div>

              <h1 className="hero-ad-title">
                Run AI models across computers <span className="hero-ad-accent">you already own.</span>
              </h1>

              <p className="hero-ad-lead">
                Latent0 is an open-source distributed inference network in Rust. Pool machines into
                private or public compute pools, run supported models with 0 B client weights over
                Shamir or the Ring32 fast tier (CPU &amp; GPU), and verify outsourced math with
                Freivalds checks.
              </p>

              <div className="cta-row hero-ad-ctas" style={{ marginBottom: 14 }}>
                <Link to="/install" className="btn btn-primary hero-cta-lg">
                  <Terminal size={17} />
                  Run Locally
                  <ArrowRight size={15} />
                </Link>
                <a
                  href="https://github.com/latent0ai/latent0"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="btn btn-secondary hero-cta-lg"
                  title="Inspect open-source repository on GitHub (GNU AGPLv3)"
                >
                  <Github size={18} />
                  View Source
                </a>
              </div>

              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 16, fontSize: '0.88rem' }}>
                <Link to="/worker-security" style={{ color: 'var(--purple)', fontWeight: 600, display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                  <ShieldCheck size={14} /> Before You Run a Worker
                </Link>
                <Link to="/benchmark" style={{ color: 'var(--ink-muted)', fontWeight: 600, display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                  <BarChart3 size={14} /> Benchmarks
                </Link>
                <Link to="/faq" style={{ color: 'var(--ink-muted)', fontWeight: 600, display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                  <HelpCircle size={14} /> FAQ
                </Link>
              </div>
            </div>

            {/* First-class live prompt runner right in the hero (popup dialog + optional /run link) */}
            <div className="hero-ad-visual">
              <PublicPromptTester hero modalResult onlineNodes={connectedWorkers} />
            </div>
          </div>

          {/* 4-cell live proof strip */}
          <div className="proof-strip proof-strip-4" aria-label="Live network telemetry and measured performance">
            <div className="proof-cell">
              <div className="proof-label">Connected Workers</div>
              <div className="proof-val mono">
                {telemetry.loading ? '…' : telemetry.error || connectedWorkers == null ? 'Unavailable' : connectedWorkers}
              </div>
              <div className="proof-scope">Live public pool · <Link to="/stats">stats</Link></div>
            </div>

            <div className="proof-cell">
              <div className="proof-label">Verified Jobs</div>
              <div className="proof-val mono">
                {telemetry.loading ? '…' : telemetry.error || completedJobs == null ? 'Unavailable' : completedJobs.toLocaleString()}
              </div>
              <div className="proof-scope">Cumulative public API counter</div>
            </div>

            <div className="proof-cell">
              <div className="proof-label">Signed Models</div>
              <div className="proof-val mono">
                {telemetry.loading ? '…' : telemetry.error || registeredModels == null ? 'Unavailable' : registeredModels}
              </div>
              <div className="proof-scope"><Link to="/models">135M to 72B manifests</Link></div>
            </div>

            <div className="proof-cell">
              <div className="proof-label">Measured WAN Decode</div>
              <div className="proof-val mono" style={{ color: 'var(--purple)' }}>7.01 tok/s</div>
              <div className="proof-scope">SmolLM2-135M · 104 ms RTT · <Link to="/benchmark">benchmarks</Link></div>
            </div>
          </div>
        </div>
      </section>

      {/* ── 2. INTERACTIVE ROUTING ANIMATION (AFTER PROOF STRIP) ── */}
      <section className="section" style={{ paddingTop: 26, paddingBottom: 34 }}>
        <div className="container">
          <div className="hero-code-split" style={{ gap: 36 }}>
            <div>
              <div className="eyebrow">Your Hardware · Your Policy</div>
              <h2 style={{ fontSize: '1.78rem', marginBottom: 10 }}>
                Own devices first. Private pools next. Public network only when you opt in.
              </h2>
              <p style={{ color: 'var(--ink-muted)', margin: '0 0 12px', fontSize: '0.94rem', lineHeight: 1.6 }}>
                Run locally on <code>127.0.0.1:8080/v1</code> for free, pool office or home
                machines over pinned Noise-NK LAN links, or split linear layers across independent
                operators using Shamir (<code>t=2, n=4</code>), the faster 2-party{' '}
                <code>ring32</code> tier, or client-aided GPU (<code>ring32-gpu</code>) — all
                checked with Freivalds verification and fail-closed <code>privacy_policy</code>{' '}
                enforcement.
              </p>
              <div
                className="card-flat"
                style={{
                  padding: '12px 14px',
                  marginBottom: 14,
                  borderColor: 'rgba(139, 92, 246, 0.32)',
                  background: 'rgba(139, 92, 246, 0.06)',
                  fontSize: '0.84rem',
                  lineHeight: 1.55,
                  color: 'var(--ink-muted)',
                }}
              >
                <div style={{ fontWeight: 700, color: 'var(--ink)', marginBottom: 4, display: 'flex', alignItems: 'center', gap: 6 }}>
                  <Terminal size={14} color="var(--purple)" /> Why run the client locally instead of the hosted web demo?
                </div>
                <div>
                  <strong style={{ color: 'var(--ink)' }}>True end-to-end privacy:</strong> prompts,
                  tokens, and KV cache never leave your device — not even{' '}
                  <code>api.latent0.com</code> sees them.
                </div>
                <div style={{ marginTop: 3 }}>
                  <strong style={{ color: 'var(--ink)' }}>Cuts out a tonne of networking wait:</strong>{' '}
                  skips the hosted gateway hop and talks straight to your own or LAN workers (~1 ms
                  RTT instead of dozens of WAN round-trips per pass).{' '}
                  <Link to="/install" style={{ color: 'var(--purple)', fontWeight: 600 }}>
                    Run Locally →
                  </Link>
                </div>
              </div>
              <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
                <Link to="/try" className="btn btn-primary btn-sm">
                  How One Prompt Runs <ArrowRight size={14} />
                </Link>
                <Link to="/security" className="btn btn-secondary btn-sm">
                  <ShieldCheck size={14} /> Security Model
                </Link>
                <Link to="/stats" className="btn btn-ghost btn-sm">
                  <Activity size={14} /> Live Network →
                </Link>
              </div>
            </div>

            <div>
              <HeroAdStage />
            </div>
          </div>
        </div>
      </section>

      {/* ── 3. MODELS & COMMUNITY POOLS DIRECTLY ── */}
      <section className="section" style={{ paddingTop: 6, paddingBottom: 48 }}>
        <div className="container grid-2" style={{ gap: 20 }}>
          {/* Registered Models (Live) */}
          <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
              <div>
                <div className="eyebrow" style={{ marginBottom: 4 }}>Signed Model Catalog</div>
                <h2 style={{ fontSize: '1.24rem', margin: 0 }}>Models Ready on the Registry</h2>
              </div>
              <Link to="/models" className="btn btn-secondary btn-sm">
                <Cpu size={14} /> All Models →
              </Link>
            </div>
            <p style={{ margin: 0, fontSize: '0.86rem', color: 'var(--ink-muted)' }}>
              Every model is quantized, SHA-256 content-addressed, and Ed25519-signed. Clients
              download <code>0 B</code> of weight shards via 3-party DPF-PIR.
            </p>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 7 }}>
              {(availableModels.length > 0
                ? availableModels
                : [
                    'HuggingFaceTB/SmolLM2-135M-Instruct',
                    'HuggingFaceTB/SmolLM2-360M-Instruct',
                    'Qwen/Qwen2.5-1.5B-Instruct',
                    'Qwen/Qwen2.5-7B-Instruct',
                    'Qwen/Qwen2.5-72B-Instruct',
                  ]
              ).map((modelId) => (
                <Link
                  key={modelId}
                  to={`/models/${encodeURIComponent(modelId)}`}
                  className="card-flat"
                  style={{
                    padding: '9px 12px',
                    textDecoration: 'none',
                    color: 'inherit',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: 8,
                  }}
                >
                  <span className="mono" style={{ fontSize: '0.82rem', fontWeight: 600 }}>
                    {shortModel(modelId)}
                  </span>
                  <span style={{ fontSize: '0.76rem', color: 'var(--purple)', fontWeight: 600 }}>
                    Details →
                  </span>
                </Link>
              ))}
            </div>
            <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', fontSize: '0.84rem', marginTop: 'auto', paddingTop: 4 }}>
              <Link to="/benchmark" style={{ color: 'var(--purple)', fontWeight: 600 }}>
                <BarChart3 size={13} style={{ verticalAlign: 'middle', marginRight: 4 }} />
                Measured Benchmarks →
              </Link>
              <Link to="/self-hosted" style={{ color: 'var(--ink-muted)', fontWeight: 600 }}>
                <Server size={13} style={{ verticalAlign: 'middle', marginRight: 4 }} />
                Register Your Own Model →
              </Link>
            </div>
          </div>

          {/* Community Compute Pools */}
          <div
            className="card"
            style={{
              display: 'flex',
              flexDirection: 'column',
              gap: 12,
              background: 'linear-gradient(135deg, #fbfaff 0%, #f4eeff 100%)',
              borderColor: 'var(--purple-border)',
            }}
          >
            <div>
              <div className="eyebrow" style={{ marginBottom: 4 }}>Community Compute Pools</div>
              <h2 style={{ fontSize: '1.24rem', margin: 0 }}>
                Support open-source projects with computing power instead of money.
              </h2>
            </div>
            <p style={{ margin: 0, fontSize: '0.88rem', color: 'var(--ink-muted)', lineHeight: 1.55 }}>
              Create a dedicated compute pool, embed a live SVG badge in your GitHub README, and
              let supporters authorize spare idle capacity through an OAuth-style consent page.
              Own-pool work always runs first at 0 credits; paid public overflow allocates 80% of
              settled credits to verified workers.
            </p>

            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              {[
                { slug: 'oss-code-assistant', label: 'OSS Code Assistant (example)', style: 'violet' },
                { slug: 'public', label: 'Public Latent0 Network', style: 'compact' },
              ].map((b) => (
                <Link
                  key={b.slug}
                  to={`/contribute/${encodeURIComponent(b.slug)}`}
                  className="card-flat"
                  style={{
                    padding: '10px 12px',
                    background: '#fff',
                    textDecoration: 'none',
                    color: 'inherit',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: 10,
                    flexWrap: 'wrap',
                  }}
                >
                  <span style={{ fontSize: '0.82rem', fontWeight: 600 }}>{b.label}</span>
                  <img
                    src={getPoolBadgeUrl(b.slug, b.style)}
                    alt={`Contribute AI Compute to ${b.label}`}
                    style={{ maxHeight: 24, maxWidth: '100%', height: 'auto', display: 'block' }}
                  />
                </Link>
              ))}
            </div>

            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginTop: 'auto', paddingTop: 4 }}>
              <Link to="/community" className="btn btn-primary btn-sm">
                <HeartHandshake size={14} /> Community Pools &amp; Badge Builder
              </Link>
              <Link to="/pools" className="btn btn-secondary btn-sm">
                Preview Consent Flow
              </Link>
            </div>
          </div>
        </div>
      </section>
    </>
  );
}

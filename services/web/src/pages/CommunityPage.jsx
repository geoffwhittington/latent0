import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowRight,
  Check,
  CheckCircle2,
  Coins,
  Copy,
  Github,
  HeartHandshake,
  Laptop,
  Layers,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { getPoolBadgeUrl } from '../utils/api';

export default function CommunityPage() {
  const { isAuthenticated } = useAuth();
  const [badgeSlug, setBadgeSlug] = useState('oss-code-assistant');
  const [badgeStyle, setBadgeStyle] = useState('violet');
  const [copied, setCopied] = useState('');

  const cleanSlug = (badgeSlug.trim() || 'my-project').toLowerCase().replace(/[^a-z0-9-]/g, '-');
  const badgeUrl = getPoolBadgeUrl(cleanSlug, badgeStyle);
  const targetUrl = `https://latent0.com/contribute/${encodeURIComponent(cleanSlug)}`;
  const mdSnippet = `[![Contribute AI Compute](${badgeUrl})](${targetUrl})`;
  const htmlSnippet = `<a href="${targetUrl}"><img src="${badgeUrl}" alt="Contribute AI Compute" /></a>`;

  const copyText = async (text, key) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(key);
      setTimeout(() => setCopied(''), 1800);
    } catch {
      // ignore clipboard errors
    }
  };

  return (
    <section className="section">
      <div className="container" style={{ maxWidth: 1020 }}>
        {/* Header + Honest Credit & Policy Card (zero mocked earnings numbers) */}
        <div className="hero-grid" style={{ marginBottom: 38 }}>
          <div>
            <div className="eyebrow">Community Compute Pools · Open Source (GNU AGPLv3)</div>
            <h1 className="hero-title" style={{ marginBottom: 12 }}>
              Support open-source projects with <span className="accent">computing power</span> instead of money.
            </h1>
            <p className="lead" style={{ marginBottom: 18 }}>
              Pool idle hardware from maintainers and community members into a shared pool governed
              by explicit access, overflow, and credit rules—or contribute to the public network.
            </p>

            <div className="grid-2" style={{ gap: 10, marginBottom: 22 }}>
              <span className="check-item">
                <Check size={16} color="var(--purple)" /> Own pool prioritized first (tier 0)
              </span>
              <span className="check-item">
                <Check size={16} color="var(--purple)" /> Connected community pools next (tier 1)
              </span>
              <span className="check-item">
                <Check size={16} color="var(--purple)" /> Live GitHub README SVG badges
              </span>
              <span className="check-item">
                <Check size={16} color="var(--purple)" /> Pool-governed overflow &amp; caps
              </span>
            </div>

            <div className="cta-row">
              <Link
                to={isAuthenticated ? '/dashboard' : '/register'}
                className="btn btn-primary"
              >
                {isAuthenticated ? 'Create a community pool' : 'Create a pool'}
                <ArrowRight size={16} />
              </Link>
              <Link to="/pools" className="btn btn-secondary">
                <HeartHandshake size={16} /> Contribute Compute
              </Link>
              <Link to="/worker-security" className="btn btn-ghost">
                <ShieldCheck size={16} /> Before You Run a Worker
              </Link>
            </div>
          </div>

          <div className="card">
            <div className="eyebrow" style={{ marginBottom: 6 }}>How Credit Allocation Works (Code-Verified)</div>
            <h2 style={{ fontSize: '1.14rem', margin: '0 0 10px', display: 'flex', alignItems: 'center', gap: 8 }}>
              <Coins size={18} color="var(--purple)" /> 80% Contributor Credit Split &amp; Scope
            </h2>
            <p style={{ margin: '0 0 12px', fontSize: '0.86rem', color: 'var(--ink-muted)', lineHeight: 1.55 }}>
              Implemented in{' '}
              <a
                href="https://github.com/latent0ai/latent0/blob/main/services/api/src/credits.rs"
                target="_blank"
                rel="noopener noreferrer"
              >
                <code>services/api/src/credits.rs</code>
              </a>
              . Credits are plain accounting units for inference—no cryptocurrency or blockchain.
            </p>
            <ul style={{ margin: '0 0 12px', paddingLeft: 18, fontSize: '0.84rem', color: 'var(--ink-muted)', lineHeight: 1.6 }}>
              <li>
                <strong>Own pool &amp; direct contributions ($0):</strong> Running inference on your
                own workers or inside your own pool costs <strong>0 credits</strong>.
              </li>
              <li>
                <strong>80% contributor share (paid public overflow):</strong> When a paid public
                session settles, <strong>80%</strong> of the settled charge goes to the workers that
                returned client-verified replies (proportional to verified work, including a modest
                anchor-party responsiveness weight drawn from the same 80% worker pool so the
                caller&apos;s charge does not change). The remaining 20% covers control-plane / relay
                overhead.
              </li>
              <li>
                <strong>Restrictions:</strong> Credits are never minted simply for being idle online.
                Anonymous <code>--public</code> workers (not signed in) earn 0 credits. Credits are
                internal compute accounting units for inference and are not cash payouts.
              </li>
            </ul>
            <div className="card-flat" style={{ padding: 10, fontSize: '0.8rem', color: 'var(--ink-muted)' }}>
              <strong>Pool operator controls:</strong> Pool admins control member roles, scoped
              contribution keys (<code>l0_pcontrib_*</code>), whether outbound public overflow is
              permitted (<code>public_network_enabled</code>), and whether pool workers may serve
              public requests when idle (<code>allow_public_serving</code>).
            </div>
          </div>
        </div>

        {/* Functional Today vs Proposed Community Uses */}
        <div className="grid-2" style={{ gap: 18, marginBottom: 28 }}>
          <div className="card-flat" style={{ borderColor: 'rgba(16, 185, 129, 0.35)' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8 }}>
              <CheckCircle2 size={17} color="var(--mint)" />
              <h2 style={{ fontSize: '1.05rem', margin: 0 }}>Operational Today</h2>
            </div>
            <ul style={{ margin: 0, paddingLeft: 18, fontSize: '0.85rem', color: 'var(--ink-muted)', lineHeight: 1.6 }}>
              <li>Create private or community pools with explicit routing policies &amp; API keys</li>
              <li>Embeddable live SVG README badges (<code>/v1/badges/pool/&lt;slug&gt;.svg</code>)</li>
              <li>OAuth-style compute-consent page (<code>/contribute/&lt;slug&gt;</code>) to authorize a supporter&apos;s idle pool capacity</li>
              <li>Multi-pool worker priority: <strong>own pool → connected pools → public</strong></li>
              <li>OpenAI-compatible <code>/v1/chat/completions</code> endpoint scoped to any pool</li>
            </ul>
          </div>

          <div className="card-flat" style={{ borderColor: 'var(--purple-border)' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8 }}>
              <Sparkles size={17} color="var(--purple)" />
              <h2 style={{ fontSize: '1.05rem', margin: 0 }}>Proposed Community Use Cases (Built on Pool API)</h2>
            </div>
            <ul style={{ margin: 0, paddingLeft: 18, fontSize: '0.85rem', color: 'var(--ink-muted)', lineHeight: 1.6 }}>
              <li><strong>Open-source coding assistants:</strong> maintainers &amp; contributors pool idle machines to back OpenCode / Codex / Cline workflows</li>
              <li><strong>Documentation Q&amp;A:</strong> interactive docs search powered by readers donating spare compute</li>
              <li><strong>Educational &amp; research groups:</strong> university labs sharing existing workstations without centralizing prompts</li>
              <li><strong>Public opt-in directory (planned):</strong> currently pools are shared via direct opt-in <code>/contribute/&lt;slug&gt;</code> links &amp; badges; a searchable opt-in directory is planned next</li>
            </ul>
          </div>
        </div>

        {/* Interactive GitHub Badge Builder for Open-Source Projects */}
        <div
          className="card"
          style={{
            marginBottom: 30,
            background: '#fbfaff',
            borderColor: 'var(--purple-border)',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12, flexWrap: 'wrap', marginBottom: 14 }}>
            <div>
              <div className="eyebrow" style={{ marginBottom: 4 }}>Working Today · Live SVG Endpoint + OAuth Compute Consent</div>
              <h2 style={{ fontSize: '1.3rem', margin: 0, display: 'flex', alignItems: 'center', gap: 8 }}>
                <Github size={20} color="var(--purple)" />
                GitHub README &ldquo;Contribute AI Compute&rdquo; Badge Builder
              </h2>
            </div>
            <Link to={`/contribute/${encodeURIComponent(cleanSlug)}`} className="btn btn-primary btn-sm">
              Preview Consent Page <ArrowRight size={14} />
            </Link>
          </div>
          <p style={{ margin: '0 0 16px', fontSize: '0.9rem', color: 'var(--ink-muted)' }}>
            Embed a live badge in your repository README. Supporters click it, inspect the pool&apos;s
            policy, pick which of their pools shares idle compute, and can revoke authorization at
            any time from their dashboard.
          </p>

          <div className="grid-2" style={{ gap: 16, marginBottom: 16 }}>
            <div className="field" style={{ marginBottom: 0 }}>
              <label htmlFor="badgeSlugInput">Your Pool Slug</label>
              <input
                id="badgeSlugInput"
                className="input"
                value={badgeSlug}
                onChange={(e) => setBadgeSlug(e.target.value)}
                placeholder="e.g. oss-code-assistant"
              />
            </div>
            <div className="field" style={{ marginBottom: 0 }}>
              <label htmlFor="badgeStyleSelect">Badge Style</label>
              <select
                id="badgeStyleSelect"
                className="select"
                value={badgeStyle}
                onChange={(e) => setBadgeStyle(e.target.value)}
              >
                <option value="violet">Latent0 Violet — Contribute AI Compute</option>
                <option value="dark">Dark Ink — Don&apos;t just donate. Compute.</option>
                <option value="compact">Compact — Community AI</option>
              </select>
            </div>
          </div>

          <div
            className="card-flat"
            style={{
              padding: 16,
              background: '#fff',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: 14,
              flexWrap: 'wrap',
              marginBottom: 12,
            }}
          >
            <div>
              <div style={{ fontSize: '0.78rem', color: 'var(--ink-muted)', marginBottom: 6 }}>
                Live Preview (click to inspect permission screen):
              </div>
              <Link to={`/contribute/${encodeURIComponent(cleanSlug)}`} style={{ display: 'inline-block', maxWidth: '100%' }}>
                <img src={badgeUrl} alt="Contribute AI Compute" style={{ maxHeight: 28, maxWidth: '100%', height: 'auto', display: 'block' }} />
              </Link>
            </div>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
              <button type="button" className="btn btn-secondary btn-sm" onClick={() => copyText(mdSnippet, 'md')}>
                <Copy size={13} /> {copied === 'md' ? 'Copied Markdown' : 'Copy Markdown'}
              </button>
              <button type="button" className="btn btn-ghost btn-sm" onClick={() => copyText(htmlSnippet, 'html')}>
                <Copy size={13} /> {copied === 'html' ? 'Copied HTML' : 'Copy HTML'}
              </button>
            </div>
          </div>

          <div
            style={{
              padding: '10px 12px',
              borderRadius: 10,
              background: '#0b071f',
              color: '#e9d5ff',
              fontSize: '0.8rem',
              overflowX: 'auto',
            }}
          >
            <code>{mdSnippet}</code>
          </div>
        </div>

        {/* 3-Step Contributor Flow */}
        <div className="grid-3" style={{ marginBottom: 24 }}>
          <div className="card-flat">
            <Laptop size={20} color="var(--purple)" style={{ marginBottom: 8 }} />
            <h3 style={{ fontSize: '1.02rem', marginBottom: 6 }}>1. Review safety &amp; install</h3>
            <p style={{ margin: 0, fontSize: '0.87rem', color: 'var(--ink-muted)' }}>
              Read <Link to="/worker-security">Before You Run a Worker</Link> first, then compile
              with Cargo or install the SHA-256 verified CLI / Linux Desktop app.
            </p>
          </div>
          <div className="card-flat">
            <Layers size={20} color="var(--purple)" style={{ marginBottom: 8 }} />
            <h3 style={{ fontSize: '1.02rem', marginBottom: 6 }}>2. Pick pools &amp; hardware caps</h3>
            <p style={{ margin: 0, fontSize: '0.87rem', color: 'var(--ink-muted)' }}>
              Sign in (<code>latent0 login</code>) and attach with explicit{' '}
              <code>--memory-mib</code>, <code>--cache-mib</code>, <code>--threads</code>, and{' '}
              <code>--only-when-idle</code> limits (or use the Desktop GUI schedules).
            </p>
          </div>
          <div className="card-flat">
            <ShieldCheck size={20} color="var(--purple)" style={{ marginBottom: 8 }} />
            <h3 style={{ fontSize: '1.02rem', marginBottom: 6 }}>3. Pause or uninstall anytime</h3>
            <p style={{ margin: 0, fontSize: '0.87rem', color: 'var(--ink-muted)' }}>
              Press <code>Ctrl+C</code>, toggle Pause in the Desktop tray, or run the exact cleanup
              commands on <Link to="/worker-security">Worker Safety</Link> to remove all shards and keys.
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}

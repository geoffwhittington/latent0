import React from 'react';
import { Link } from 'react-router-dom';
import { ArrowRight, Check, KeyRound, Terminal } from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import CodeTabs from '../components/CodeTabs';
import { TechnicalArchitectureDiagram } from '../components/ArchitectureDiagrams';

const ENDPOINTS = [
  {
    method: 'POST /v1/chat/completions',
    auth: 'API Key',
    desc: 'OpenAI-compatible chat completions with SSE streaming. Supports optional security_mode (shamir, ring32, ring32-gpu, tee, hybrid) and fail-closed privacy_policy (crypto_only, tee_attested, any_approved).',
  },
  {
    method: 'POST /v1/sessions',
    auth: 'API Key',
    desc: 'Schedules a verified secret-sharing or attested quorum for the local private client — respects security_mode & privacy_policy while the API never sees your prompt.',
  },
  {
    method: 'GET /v1/pools & PUT /v1/pools/{slug}/routing',
    auth: 'User Token',
    desc: 'Manage compute pools, outbound public overflow, and inbound public serving policies live across workers.',
  },
  {
    method: 'POST /v1/pools/{slug}/authorize-contributor',
    auth: 'User Token',
    desc: 'OAuth-style consent API linking a user’s pool to donate idle compute to a community or open pool.',
  },
  {
    method: 'GET /v1/badges/pool/{slug}.svg',
    auth: 'Public',
    desc: 'Live shields-style SVG GitHub README badge showing pool status and active contributor count.',
  },
  {
    method: 'GET /v1/network/planner',
    auth: 'Public',
    desc: 'Adaptive residency planner telemetry: predicted demand, warm paths, cache hit rates, and shortage alerts.',
  },
];

export default function DevelopersPage() {
  const { isAuthenticated, session } = useAuth();

  return (
    <section className="section">
      <div className="container">
        <div className="hero-grid" style={{ marginBottom: 42 }}>
          <div>
            <div className="eyebrow">Developers</div>
            <h1 className="hero-title">
              Build with <span className="accent">Latent0</span>
            </h1>
            <p className="lead">
              A drop-in, OpenAI-compatible API for distributed private AI inference. Keep your
              existing SDKs and point <code>base_url</code> at your local server or pool gateway.
            </p>
            <p style={{ fontSize: '0.88rem', color: 'var(--ink-muted)', marginTop: 8 }}>
              <strong>Privacy note:</strong> Using the local private client via the{' '}
              <Link to="/cli" style={{ color: 'var(--purple)', fontWeight: 600 }}>Latent0 CLI</Link> or{' '}
              <Link to="/desktop" style={{ color: 'var(--purple)', fontWeight: 600 }}>Desktop App</Link>{' '}
              keeps plaintext prompts strictly on your device — external workers only ever see
              Shamir secret shares.
            </p>

            <div className="cta-row">
              <Link
                to={isAuthenticated ? '/dashboard' : '/register'}
                className="btn btn-primary"
              >
                <KeyRound size={17} />
                {isAuthenticated ? 'Manage Pool API Keys' : 'Get API key'}
                <ArrowRight size={16} />
              </Link>
              {isAuthenticated && (
                <Link to="/playground" className="btn btn-secondary">
                  <Terminal size={16} />
                  Open Playground
                </Link>
              )}
            </div>

            <div className="check-row">
              <span className="check-item">
                <Check size={16} color="var(--purple)" />
                OpenAI-compatible
              </span>
              <span className="check-item">
                <Check size={16} color="var(--purple)" />
                SSE streaming
              </span>
              <span className="check-item">
                <Check size={16} color="var(--purple)" />
                Freivalds-verified receipts
              </span>
            </div>
          </div>

          <CodeTabs apiKey={session?.apiToken} />
        </div>

        <div className="card" style={{ marginBottom: 24 }}>
          <h2 style={{ fontSize: '1.25rem', marginBottom: 16 }}>3-minute quickstart</h2>
          <div className="grid-3">
            <div className="card-flat">
              <div className="badge badge-purple" style={{ marginBottom: 8 }}>Step 1</div>
              <h3 style={{ fontSize: '1rem', marginBottom: 6 }}>Create a compute pool</h3>
              <p style={{ margin: 0, fontSize: '0.9rem', color: 'var(--ink-muted)' }}>
                Sign up, create a personal or team pool, and mint a scoped pool API key.
              </p>
            </div>
            <div className="card-flat">
              <div className="badge badge-purple" style={{ marginBottom: 8 }}>Step 2</div>
              <h3 style={{ fontSize: '1rem', marginBottom: 6 }}>Attach your hardware</h3>
              <p style={{ margin: 0, fontSize: '0.9rem', color: 'var(--ink-muted)' }}>
                Connect laptops or servers via Desktop or <code>latent0 contribute --key ...</code> —
                same-network machines auto-connect over zero-STUN LAN.
              </p>
            </div>
            <div className="card-flat">
              <div className="badge badge-purple" style={{ marginBottom: 8 }}>Step 3</div>
              <h3 style={{ fontSize: '1rem', marginBottom: 6 }}>Call the standard API</h3>
              <p style={{ margin: 0, fontSize: '0.9rem', color: 'var(--ink-muted)' }}>
                Point OpenAI Python, TypeScript, or cURL at <code>/v1</code> and pick any registered
                model from the catalog.
              </p>
            </div>
          </div>
        </div>

        <div style={{ marginBottom: 24 }}>
          <TechnicalArchitectureDiagram />
        </div>

        <div className="card">
          <h2 style={{ fontSize: '1.25rem', marginBottom: 14 }}>REST API Reference</h2>
          <div className="grid-3">
            {ENDPOINTS.map((ep) => (
              <div key={ep.method} className="card-flat">
                <div
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: 8,
                    marginBottom: 8,
                    flexWrap: 'wrap',
                  }}
                >
                  <code className="mono" style={{ fontSize: '0.78rem', fontWeight: 700, color: 'var(--purple)' }}>
                    {ep.method}
                  </code>
                  <span className="badge badge-gray">{ep.auth}</span>
                </div>
                <p style={{ margin: 0, fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
                  {ep.desc}
                </p>
              </div>
            ))}
          </div>
        </div>

        <div className="card" style={{ marginTop: 24 }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 12, marginBottom: 12 }}>
            <h2 style={{ fontSize: '1.25rem', margin: 0 }}>Release Signing Public Key (Ed25519)</h2>
            <a href="/release-signing.pub" className="btn btn-secondary" download>
              Download release-signing.pub
            </a>
          </div>
          <p style={{ marginTop: 0, marginBottom: 12, fontSize: '0.9rem', color: 'var(--ink-muted)' }}>
            Every official release binary, model manifest, and coordinator auto-upgrade directive is
            verified against this pinned Ed25519 key.
          </p>
          <pre
            className="mono"
            style={{
              margin: 0,
              padding: '12px 14px',
              borderRadius: 8,
              background: 'var(--bg-subtle, #f6f7f9)',
              fontSize: '0.82rem',
              overflowX: 'auto',
            }}
          >{`-----BEGIN PUBLIC KEY-----
MCowBQYDK2VwAyEAJQtk5aqY5eSiWB0ot3gLsmZ6Y+iekRMqSfpa3vDijh8=
-----END PUBLIC KEY-----`}</pre>
        </div>
      </div>
    </section>
  );
}

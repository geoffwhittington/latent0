import React, { useEffect, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import {
  ArrowLeftRight,
  ArrowRight,
  Check,
  CheckCircle2,
  Copy,
  Cpu,
  HeartHandshake,
  Laptop,
  Lock,
  PlusCircle,
  ShieldCheck,
  Sparkles,
  Terminal,
  Users,
  XCircle,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { useDeployment } from '../context/DeploymentContext';
import {
  authorizePoolContributor,
  getPoolBadgeUrl,
  getPublicPoolInfo,
  listPublicPools,
} from '../utils/api';

export default function ContributeAuthorizePage() {
  const { slug } = useParams();
  const { isAuthenticated, session } = useAuth();
  const { pools } = useDeployment();

  const [publicPools, setPublicPools] = useState([]);
  const [directoryLoading, setDirectoryLoading] = useState(!slug);
  const [directoryError, setDirectoryError] = useState('');
  const [targetPool, setTargetPool] = useState(null);
  const [loading, setLoading] = useState(Boolean(slug));
  const [selectedSource, setSelectedSource] = useState('this-device');
  const [submitting, setSubmitting] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [copied, setCopied] = useState('');

  // Auto-select the user's first pool when authenticated
  useEffect(() => {
    if (isAuthenticated && pools.length > 0 && selectedSource === 'this-device') {
      setSelectedSource(pools[0].slug);
    }
  }, [isAuthenticated, pools, selectedSource]);

  useEffect(() => {
    let active = true;
    if (!slug) {
      setTargetPool(null);
      setLoading(false);
      setDirectoryLoading(true);
      setDirectoryError('');
      listPublicPools()
        .then((data) => {
          if (active) {
            setPublicPools(Array.isArray(data?.pools) ? data.pools : []);
          }
        })
        .catch((err) => {
          if (active) {
            setPublicPools([]);
            setDirectoryError(err?.message || 'Could not load public contribution pools.');
          }
        })
        .finally(() => {
          if (active) setDirectoryLoading(false);
        });
      return () => {
        active = false;
      };
    }
    setLoading(true);
    setError('');
    setResult(null);
    getPublicPoolInfo(slug)
      .then((data) => {
        if (active) setTargetPool(data);
      })
      .catch(() => {
        if (!active) return;
        setTargetPool(null);
        setError('Pool not found or not open for public contributions.');
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [slug]);

  const copyText = async (text, key) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(key);
      setTimeout(() => setCopied(''), 1800);
    } catch {
      // ignore clipboard errors
    }
  };

  const handleAuthorize = async () => {
    if (!targetPool) return;
    setSubmitting(true);
    setError('');
    try {
      if (isAuthenticated && session?.token && !targetPool.isExample) {
        const src = selectedSource === 'this-device' ? null : selectedSource;
        const res = await authorizePoolContributor(session.token, targetPool.slug, src);
        setResult(res);
      } else {
        setResult({
          authorized: true,
          target_pool_slug: targetPool.slug,
          target_pool_name: targetPool.name,
          source_pool_slug: selectedSource === 'this-device' ? null : selectedSource,
          workers_linked: 0,
          priority: 'own_pool_first',
          cli_command:
            targetPool.slug === 'public'
              ? 'latent0 contribute --public'
              : `latent0 contribute --pool ${targetPool.slug}`,
          demo: Boolean(targetPool.isExample),
        });
      }
    } catch (err) {
      setError(err.message || 'Could not authorize compute contribution.');
    } finally {
      setSubmitting(false);
    }
  };

  // Directory picker view when visiting `/pools` without a slug
  if (!slug) {
    return (
      <section className="section">
        <div className="container" style={{ maxWidth: 880 }}>
          <div style={{ textAlign: 'center', marginBottom: 28 }}>
            <div className="eyebrow">LATENT0 / POOLS</div>
            <h1 className="hero-title" style={{ marginBottom: 10 }}>
              Join a pool — or <span className="accent">create your own.</span>
            </h1>
            <p className="lead" style={{ maxWidth: '60ch', marginInline: 'auto', marginBottom: 18 }}>
              Contribute idle hardware to public or community pools, or spin up your own private or
              public compute pool for your home devices, team, or open-source project.
            </p>
            <div style={{ display: 'flex', justifyContent: 'center', gap: 10, flexWrap: 'wrap' }}>
              <Link
                to={isAuthenticated ? '/dashboard/pools/new' : '/register'}
                className="btn btn-primary btn-sm"
              >
                <PlusCircle size={14} /> Create a Public or Private Pool <ArrowRight size={14} />
              </Link>
              <Link to="/install" className="btn btn-secondary btn-sm">
                <Terminal size={14} /> Install a Node
              </Link>
              <Link to="/worker-security" className="btn btn-ghost btn-sm">
                <ShieldCheck size={14} /> Worker Safety
              </Link>
            </div>
          </div>

          {/* Create Your Own Public or Private Pool Card */}
          <div
            className="card"
            style={{
              marginBottom: 24,
              borderColor: 'rgba(139, 92, 246, 0.35)',
              background: 'rgba(139, 92, 246, 0.05)',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 14 }}>
              <div>
                <div className="eyebrow" style={{ marginBottom: 4 }}>Build Your Own Pool</div>
                <h2 style={{ fontSize: '1.18rem', margin: 0 }}>Create a Private or Public Pool</h2>
              </div>
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                <Link
                  to={isAuthenticated ? '/dashboard/pools/new' : '/register'}
                  className="btn btn-primary btn-sm"
                >
                  <PlusCircle size={14} /> {isAuthenticated ? 'New Pool' : 'Create Free Pool'} <ArrowRight size={14} />
                </Link>
                {!isAuthenticated && (
                  <Link to="/login" className="btn btn-secondary btn-sm">
                    Sign In
                  </Link>
                )}
              </div>
            </div>

            <div className="grid-2" style={{ gap: 14 }}>
              <div className="card-flat" style={{ padding: '12px 14px', background: 'var(--surface)' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 7, fontWeight: 700, marginBottom: 5 }}>
                  <Lock size={15} color="var(--purple)" /> Private Pool
                  <span className="badge badge-gray" style={{ marginLeft: 'auto', fontSize: '0.7rem' }}>0 credits</span>
                </div>
                <p style={{ margin: 0, fontSize: '0.85rem', color: 'var(--ink-muted)', lineHeight: 1.5 }}>
                  Pool your own laptops, desktops, or office servers over direct LAN / Noise-NK links.
                  Prompts stay strictly inside your pool (never routed to the public network unless you
                  explicitly opt in).
                </p>
              </div>

              <div className="card-flat" style={{ padding: '12px 14px', background: 'var(--surface)' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 7, fontWeight: 700, marginBottom: 5 }}>
                  <Users size={15} color="var(--mint)" /> Public / Community Pool
                  <span className="badge badge-purple" style={{ marginLeft: 'auto', fontSize: '0.7rem' }}>Shareable link</span>
                </div>
                <p style={{ margin: 0, fontSize: '0.85rem', color: 'var(--ink-muted)', lineHeight: 1.5 }}>
                  Let users and contributors donate idle hardware to power your open-source project or
                  app with a dedicated <code className="mono">/pools/&lt;your-slug&gt;</code> consent page
                  and README badge (<Link to="/community">Badge Builder →</Link>).
                </p>
              </div>
            </div>
          </div>

          <div style={{ marginBottom: 12, display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
            <div>
              <div className="eyebrow" style={{ marginBottom: 2 }}>Open for Public Contributions</div>
              <h2 style={{ fontSize: '1.18rem', margin: 0 }}>Live Community Pools</h2>
            </div>
            {!directoryLoading && (
              <span className="badge badge-gray">
                {publicPools.length} {publicPools.length === 1 ? 'pool' : 'pools'} open
              </span>
            )}
          </div>

          {directoryLoading ? (
            <div className="card-flat" style={{ padding: 28, textAlign: 'center', color: 'var(--ink-muted)' }}>
              Loading pools open for public contribution…
            </div>
          ) : directoryError ? (
            <div className="card-flat" style={{ padding: 20, color: 'var(--ink-muted)' }}>
              {directoryError}
            </div>
          ) : publicPools.length === 0 ? (
            <div className="card-flat" style={{ padding: 28, textAlign: 'center', color: 'var(--ink-muted)' }}>
              <div style={{ fontWeight: 700, color: 'var(--ink)', marginBottom: 6 }}>
                No community pools are open for public contributions yet
              </div>
              <p style={{ margin: '0 auto 14px', maxWidth: '52ch', fontSize: '0.88rem' }}>
                Be the first — create a community pool and enable public contributions so anyone can
                join and share idle hardware with your project.
              </p>
              <Link
                to={isAuthenticated ? '/dashboard/pools/new' : '/register'}
                className="btn btn-primary btn-sm"
              >
                <PlusCircle size={14} /> Create the First Public Pool <ArrowRight size={14} />
              </Link>
            </div>
          ) : (
            <div className="grid-2" style={{ gap: 16 }}>
              {publicPools.map((p) => (
                <Link
                  key={p.slug}
                  to={`/pools/${encodeURIComponent(p.slug)}`}
                  className="card"
                  style={{ textDecoration: 'none', color: 'inherit', display: 'flex', flexDirection: 'column', gap: 10 }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
                    <div style={{ fontWeight: 700, fontSize: '1.08rem' }}>{p.name}</div>
                    <span className={`badge ${p.online_workers > 0 ? 'badge-green' : 'badge-purple'}`}>
                      {p.online_workers > 0
                        ? `${p.online_workers} live ${p.online_workers === 1 ? 'worker' : 'workers'}`
                        : 'Open pool'}
                    </span>
                  </div>
                  <p style={{ margin: 0, fontSize: '0.9rem', color: 'var(--ink-muted)' }}>
                    {p.description || 'Community compute pool open for public hardware contributions.'}
                  </p>
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginTop: 'auto', paddingTop: 6 }}>
                    <span className="mono" style={{ fontSize: '0.78rem', color: 'var(--ink-subtle)' }}>
                      /pools/{p.slug}
                    </span>
                    <span style={{ color: 'var(--purple)', fontWeight: 600, fontSize: '0.86rem', display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                      Join &amp; contribute <ArrowRight size={14} />
                    </span>
                  </div>
                </Link>
              ))}
            </div>
          )}
        </div>
      </section>
    );
  }

  const badgeUrl = getPoolBadgeUrl(slug, 'violet');
  const contribUrl = `https://latent0.com/pools/${encodeURIComponent(slug)}`;
  const badgeMarkdown = `[![Contribute AI Compute](${badgeUrl})](${contribUrl})`;
  const cliCmd =
    slug === 'public' ? 'latent0 contribute --public' : `latent0 contribute --pool ${slug}`;

  return (
    <section className="section">
      <div className="container" style={{ maxWidth: 640 }}>
        {loading ? (
          <div className="card" style={{ textAlign: 'center', padding: 40 }}>
            Loading pool authorization details...
          </div>
        ) : targetPool ? (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
            {/* OAuth-style Consent Card */}
            <div
              className="card"
              style={{
                padding: 28,
                border: '1px solid var(--purple-border)',
                boxShadow: '0 14px 36px rgba(118, 40, 245, 0.08)',
              }}
            >
              {/* OAuth Icon Handshake Header */}
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 14, marginBottom: 18 }}>
                <div
                  style={{
                    width: 48,
                    height: 48,
                    borderRadius: 14,
                    background: 'var(--purple)',
                    color: '#fff',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    fontWeight: 800,
                    fontSize: '1.05rem',
                  }}
                >
                  L0
                </div>
                <ArrowLeftRight size={20} color="var(--ink-subtle)" />
                <div
                  style={{
                    width: 48,
                    height: 48,
                    borderRadius: 14,
                    background: 'var(--surface-soft)',
                    border: '1px solid var(--border)',
                    color: 'var(--purple)',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                  }}
                >
                  <HeartHandshake size={24} />
                </div>
              </div>

              <div style={{ textAlign: 'center', marginBottom: 22 }}>
                <div style={{ display: 'inline-flex', gap: 8, alignItems: 'center', marginBottom: 8 }}>
                  <span className={`badge ${targetPool.kind === 'public' ? 'badge-green' : 'badge-purple'}`}>
                    {targetPool.kind === 'public' ? 'Public Latent0 Network' : 'Community-Powered AI'}
                  </span>
                  {targetPool.online_workers > 0 && (
                    <span className="badge badge-green">{targetPool.online_workers} live workers</span>
                  )}
                </div>
                <h1 style={{ fontSize: '1.55rem', margin: '0 0 6px' }}>
                  Authorize compute for {targetPool.name}
                </h1>
                <p style={{ margin: 0, fontSize: '0.92rem', color: 'var(--ink-muted)' }}>
                  {targetPool.description || 'Contribute idle computing power to help power this project.'}
                </p>
              </div>

              {error && (
                <div
                  style={{
                    padding: '10px 14px',
                    borderRadius: 10,
                    background: '#fee2e2',
                    color: '#b91c1c',
                    fontSize: '0.86rem',
                    marginBottom: 16,
                  }}
                >
                  {error}
                </div>
              )}

              {result ? (
                /* ── SUCCESS STATE ── */
                <div
                  style={{
                    padding: 20,
                    borderRadius: 14,
                    background: '#f0fdf4',
                    border: '1px solid #86efac',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 14,
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: 10, color: '#15803d', fontWeight: 700, fontSize: '1.05rem' }}>
                    <CheckCircle2 size={22} />
                    Authorization active for {result.target_pool_name}
                  </div>
                  <p style={{ margin: 0, fontSize: '0.9rem', color: '#166534' }}>
                    {result.source_pool_slug
                      ? `Pool "${result.source_pool_slug}" is now authorized to donate idle compute (${result.workers_linked} worker${result.workers_linked === 1 ? '' : 's'} linked). Your own pool always runs first — community work only uses spare idle capacity.`
                      : `Run the command below or open Latent0 Desktop to start powering ${result.target_pool_name} from this device.`}
                  </p>
                  <div
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      gap: 8,
                      padding: '10px 12px',
                      borderRadius: 10,
                      background: '#0b071f',
                      color: '#f8f5fc',
                    }}
                  >
                    <code style={{ fontSize: '0.85rem', overflowX: 'auto' }}>{result.cli_command}</code>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => copyText(result.cli_command, 'cli')}
                    >
                      <Copy size={13} /> {copied === 'cli' ? 'Copied' : 'Copy'}
                    </button>
                  </div>
                  <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
                    <Link to="/dashboard" className="btn btn-primary btn-sm">
                      Open Pool Dashboard <ArrowRight size={14} />
                    </Link>
                    <Link to="/desktop" className="btn btn-secondary btn-sm">
                      <Laptop size={14} /> Open Desktop App
                    </Link>
                  </div>
                </div>
              ) : (
                <>
                  {/* OAuth Scopes Granted vs Never Granted */}
                  <div
                    className="card-flat"
                    style={{ padding: 16, marginBottom: 18, background: '#fbfaff' }}
                  >
                    <div style={{ fontWeight: 700, fontSize: '0.88rem', marginBottom: 10, display: 'flex', alignItems: 'center', gap: 6 }}>
                      <ShieldCheck size={16} color="var(--purple)" />
                      Permissions requested
                    </div>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 8, fontSize: '0.86rem' }}>
                      <div style={{ display: 'flex', gap: 8, alignItems: 'flex-start' }}>
                        <Check size={16} color="var(--mint)" style={{ flexShrink: 0, marginTop: 2 }} />
                        <span>
                          <strong>Share idle verified compute</strong> with <strong>{targetPool.name}</strong> (own pool &amp; connected pools are always prioritized first).
                        </span>
                      </div>
                      <div style={{ display: 'flex', gap: 8, alignItems: 'flex-start' }}>
                        <Check size={16} color="var(--mint)" style={{ flexShrink: 0, marginTop: 2 }} />
                        <span>
                          <strong>Confidential execution only:</strong> workers compute secret-shared shards with zero visibility into user prompts.
                        </span>
                      </div>
                      <div style={{ display: 'flex', gap: 8, alignItems: 'flex-start' }}>
                        <Check size={16} color="var(--mint)" style={{ flexShrink: 0, marginTop: 2 }} />
                        <span>
                          <strong>Revoke anytime</strong> in one click from your Pool Settings or Desktop app.
                        </span>
                      </div>
                      <div style={{ display: 'flex', gap: 8, alignItems: 'flex-start', color: 'var(--ink-muted)', paddingTop: 4, borderTop: '1px solid var(--border)' }}>
                        <XCircle size={16} color="var(--ink-subtle)" style={{ flexShrink: 0, marginTop: 2 }} />
                        <span>
                          <strong>Never grants</strong> access to your files, prompts, API keys, or credit balance.
                        </span>
                      </div>
                    </div>
                  </div>

                  {/* Select Which Pool / Device Contributes */}
                  <div style={{ marginBottom: 20 }}>
                    <div style={{ fontWeight: 700, fontSize: '0.88rem', marginBottom: 8 }}>
                      Choose which pool or device will contribute
                    </div>

                    {isAuthenticated ? (
                      <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                        {pools.map((p) => {
                          const active = selectedSource === p.slug;
                          return (
                            <label
                              key={p.slug}
                              style={{
                                display: 'flex',
                                alignItems: 'center',
                                justifyContent: 'space-between',
                                gap: 10,
                                padding: '11px 14px',
                                borderRadius: 11,
                                cursor: 'pointer',
                                border: active ? '1.5px solid var(--purple)' : '1px solid var(--border)',
                                background: active ? '#f5f0ff' : '#fff',
                              }}
                            >
                              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                                <input
                                  type="radio"
                                  name="source-pool"
                                  checked={active}
                                  onChange={() => setSelectedSource(p.slug)}
                                />
                                <div>
                                  <div style={{ fontWeight: 600, fontSize: '0.92rem' }}>{p.name}</div>
                                  <div style={{ fontSize: '0.78rem', color: 'var(--ink-muted)' }}>
                                    Pool <span className="mono">{p.slug}</span> · donates spare idle capacity when your pool is quiet
                                  </div>
                                </div>
                              </div>
                              <span className="badge badge-purple">Your Pool</span>
                            </label>
                          );
                        })}

                        <label
                          style={{
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'space-between',
                            gap: 10,
                            padding: '11px 14px',
                            borderRadius: 11,
                            cursor: 'pointer',
                            border: selectedSource === 'this-device' ? '1.5px solid var(--purple)' : '1px solid var(--border)',
                            background: selectedSource === 'this-device' ? '#f5f0ff' : '#fff',
                          }}
                        >
                          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                            <input
                              type="radio"
                              name="source-pool"
                              checked={selectedSource === 'this-device'}
                              onChange={() => setSelectedSource('this-device')}
                            />
                            <div>
                              <div style={{ fontWeight: 600, fontSize: '0.92rem' }}>Connect this computer via CLI / Desktop</div>
                              <div style={{ fontSize: '0.78rem', color: 'var(--ink-muted)' }}>
                                Get the 1-line command to contribute directly from your laptop or workstation
                              </div>
                            </div>
                          </div>
                          <Terminal size={16} color="var(--purple)" />
                        </label>
                      </div>
                    ) : (
                      <div className="card-flat" style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 10 }}>
                        <div style={{ fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
                          Sign in to link one of your existing compute pools in 1 click, or start immediately
                          from your terminal:
                        </div>
                        <div
                          style={{
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'space-between',
                            gap: 8,
                            padding: '9px 12px',
                            borderRadius: 9,
                            background: '#0b071f',
                            color: '#f8f5fc',
                          }}
                        >
                          <code style={{ fontSize: '0.83rem' }}>{cliCmd}</code>
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            onClick={() => copyText(cliCmd, 'anon-cli')}
                          >
                            <Copy size={13} /> {copied === 'anon-cli' ? 'Copied' : 'Copy'}
                          </button>
                        </div>
                        {slug === 'public' && (
                          <div style={{ fontSize: '0.79rem', color: '#b45309' }}>
                            Note: Running <code>--public</code> without signing in works, but verified work cannot earn credits until you sign in or pass a token.
                          </div>
                        )}
                      </div>
                    )}
                  </div>

                  {/* Primary OAuth CTA Buttons */}
                  <div style={{ display: 'flex', gap: 10, justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap' }}>
                    <Link to="/community" className="btn btn-ghost btn-sm">
                      Cancel
                    </Link>
                    <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
                      {!isAuthenticated && (
                        <Link to="/login" className="btn btn-secondary">
                          Sign in to select a pool
                        </Link>
                      )}
                      <button
                        type="button"
                        className="btn btn-primary"
                        disabled={submitting}
                        onClick={handleAuthorize}
                      >
                        <Sparkles size={15} />
                        {submitting ? 'Authorizing…' : `Authorize & Contribute to ${targetPool.name}`}
                      </button>
                    </div>
                  </div>
                </>
              )}
            </div>

            {/* Embeddable GitHub Badge Card */}
            <div className="card-flat" style={{ padding: 18 }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, flexWrap: 'wrap', marginBottom: 10 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 700, fontSize: '0.92rem' }}>
                  <Github size={16} />
                  GitHub README Badge for {targetPool.name}
                </div>
                <img
                  src={badgeUrl}
                  alt={`Contribute AI Compute to ${targetPool.name}`}
                  style={{ height: 28, display: 'block' }}
                />
              </div>
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: 8,
                  padding: '8px 11px',
                  borderRadius: 9,
                  background: '#0b071f',
                  color: '#e9d5ff',
                  fontSize: '0.78rem',
                }}
              >
                <code style={{ overflowX: 'auto', whiteSpace: 'nowrap' }}>{badgeMarkdown}</code>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => copyText(badgeMarkdown, 'md')}
                >
                  <Copy size={13} /> {copied === 'md' ? 'Copied' : 'Copy MD'}
                </button>
              </div>
            </div>
          </div>
        ) : null}
      </div>
    </section>
  );
}

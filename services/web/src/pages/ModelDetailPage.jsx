import React, { useEffect, useMemo, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import {
  ArrowLeft,
  ArrowRight,
  Check,
  Copy,
  Cpu,
  Eye,
  FolderKanban,
  Layers,
  Lock,
  ShieldCheck,
  Sparkles,
  Terminal,
} from 'lucide-react';
import { MODELS_META, findModelMeta, formatContextLength } from '../data/modelsMeta';
import { listCatalogModels } from '../utils/api';

function upsertMeta(selector, attrs) {
  if (typeof document === 'undefined') return null;
  let el = document.head.querySelector(selector);
  const created = !el;
  const prev = {};
  if (!el) {
    const tag = selector.startsWith('link') ? 'link' : 'meta';
    el = document.createElement(tag);
    document.head.appendChild(el);
  }
  Object.entries(attrs).forEach(([k, v]) => {
    prev[k] = el.getAttribute(k);
    el.setAttribute(k, v);
  });
  return () => {
    if (created) {
      el.remove();
    } else {
      Object.entries(prev).forEach(([k, v]) => {
        if (v === null) el.removeAttribute(k);
        else el.setAttribute(k, v);
      });
    }
  };
}

export default function ModelDetailPage() {
  const { slug } = useParams();
  const staticMeta = useMemo(() => findModelMeta(slug), [slug]);

  const [liveEntry, setLiveEntry] = useState(null);
  const [loadingLive, setLoadingLive] = useState(true);
  const [codeTab, setCodeTab] = useState('cli');
  const [copiedId, setCopiedId] = useState('');

  useEffect(() => {
    let active = true;
    setLoadingLive(true);
    listCatalogModels(null)
      .then((res) => {
        if (!active) return;
        const list = res?.data || [];
        const target = decodeURIComponent(String(slug || '')).toLowerCase();
        const found = list.find(
          (m) =>
            (m.key || '').toLowerCase() === target ||
            (m.model_id || '').toLowerCase() === target
        );
        setLiveEntry(found || null);
      })
      .catch(() => {
        if (active) setLiveEntry(null);
      })
      .finally(() => {
        if (active) setLoadingLive(false);
      });
    return () => {
      active = false;
    };
  }, [slug]);

  // Merge static SEO metadata with live registry fields
  const model = useMemo(() => {
    if (!staticMeta && !liveEntry) return null;
    const base = staticMeta || {
      key: liveEntry.key || slug,
      model_id: liveEntry.model_id,
      display_name: liveEntry.display_name || liveEntry.model_id,
      provider: (liveEntry.model_id || '').split('/')[0] || 'Latent0',
      architecture: liveEntry.architecture || 'Transformer',
      parameter_count: liveEntry.parameter_count || 'Unknown',
      active_parameters: liveEntry.parameter_count || 'Unknown',
      quantization: liveEntry.quantization || 'int16-exact',
      context_length: liveEntry.context_length || 8192,
      modalities: (liveEntry.capabilities || []).includes('vision') ? ['Text', 'Image'] : ['Text'],
      capabilities: liveEntry.capabilities || ['text', 'verified'],
      min_worker_memory_gib: liveEntry.min_worker_memory_bytes
        ? Math.max(1, Math.round((liveEntry.min_worker_memory_bytes / 2 ** 30) * 10) / 10)
        : 2,
      recommended_pieces: liveEntry.recommended_pieces || 1,
      recommended_parties: liveEntry.recommended_parties || 3,
      tagline: `Run ${liveEntry.display_name || liveEntry.model_id} privately with verified distributed inference on Latent0.`,
      summary: `${liveEntry.display_name || liveEntry.model_id} is registered on Latent0 for private, mathematically verified distributed inference across your own pools or the public network.`,
      best_for: ['Private AI inference', 'Verified distributed execution', 'OpenAI-compatible API'],
      faq: [],
    };
    return {
      ...base,
      display_name: liveEntry?.display_name || base.display_name,
      parameter_count:
        liveEntry?.parameter_count && liveEntry.parameter_count !== 'Unknown'
          ? liveEntry.parameter_count
          : base.parameter_count,
      context_length: liveEntry?.context_length || base.context_length,
      quantization: liveEntry?.quantization || base.quantization,
      recommended_pieces: liveEntry?.recommended_pieces || base.recommended_pieces,
      recommended_parties: liveEntry?.recommended_parties || base.recommended_parties,
      manifest_digest: liveEntry?.manifest_digest || null,
      pricing: liveEntry?.pricing_milli_credits || null,
      state: liveEntry?.state || 'available',
    };
  }, [staticMeta, liveEntry, slug]);

  // Dynamic SEO title, meta tags, canonical URL & JSON-LD structured data
  useEffect(() => {
    if (!model) return undefined;
    const prevTitle = document.title;
    const pageTitle = `${model.display_name} — Private AI Inference | Latent0`;
    const description = `${model.tagline} Run ${model.display_name} (${model.parameter_count}, ${formatContextLength(
      model.context_length
    )}) privately via OpenAI-compatible API or your own compute pool on Latent0.`;
    const canonicalUrl = `https://latent0.com/models/${encodeURIComponent(model.key)}`;

    document.title = pageTitle;
    const cleanups = [
      upsertMeta('meta[name="description"]', { name: 'description', content: description }),
      upsertMeta('link[rel="canonical"]', { rel: 'canonical', href: canonicalUrl }),
      upsertMeta('meta[property="og:title"]', { property: 'og:title', content: pageTitle }),
      upsertMeta('meta[property="og:description"]', { property: 'og:description', content: description }),
      upsertMeta('meta[property="og:type"]', { property: 'og:type', content: 'website' }),
      upsertMeta('meta[property="og:url"]', { property: 'og:url', content: canonicalUrl }),
      upsertMeta('meta[name="twitter:card"]', { name: 'twitter:card', content: 'summary' }),
      upsertMeta('meta[name="twitter:title"]', { name: 'twitter:title', content: pageTitle }),
      upsertMeta('meta[name="twitter:description"]', { name: 'twitter:description', content: description }),
    ];

    const ldScript = document.createElement('script');
    ldScript.type = 'application/ld+json';
    ldScript.id = 'latent0-model-jsonld';
    const ldGraph = [
      {
        '@context': 'https://schema.org',
        '@type': 'SoftwareApplication',
        name: `${model.display_name} on Latent0`,
        applicationCategory: 'DeveloperApplication',
        operatingSystem: 'Linux, macOS, Windows, Web',
        url: canonicalUrl,
        description,
        offers: {
          '@type': 'Offer',
          price: '0',
          priceCurrency: 'USD',
          description: '0 credits on your own Latent0 compute pool; pay-as-you-go on the public network.',
        },
      },
      {
        '@context': 'https://schema.org',
        '@type': 'BreadcrumbList',
        itemListElement: [
          { '@type': 'ListItem', position: 1, name: 'Latent0', item: 'https://latent0.com/' },
          { '@type': 'ListItem', position: 2, name: 'Models', item: 'https://latent0.com/models' },
          { '@type': 'ListItem', position: 3, name: model.display_name, item: canonicalUrl },
        ],
      },
    ];
    if (model.faq && model.faq.length > 0) {
      ldGraph.push({
        '@context': 'https://schema.org',
        '@type': 'FAQPage',
        mainEntity: model.faq.map((item) => ({
          '@type': 'Question',
          name: item.q,
          acceptedAnswer: { '@type': 'Answer', text: item.a },
        })),
      });
    }
    ldScript.textContent = JSON.stringify(ldGraph);
    document.head.appendChild(ldScript);

    return () => {
      document.title = prevTitle;
      cleanups.forEach((fn) => fn && fn());
      ldScript.remove();
    };
  }, [model]);

  const copyText = async (text, id) => {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId((prev) => (prev === id ? '' : prev)), 1600);
    } catch {
      // ignore clipboard errors
    }
  };

  if (!model && loadingLive) {
    return (
      <section className="section">
        <div className="container">
          <p style={{ color: 'var(--ink-muted)' }}>Loading model details…</p>
        </div>
      </section>
    );
  }

  if (!model) {
    return (
      <section className="section">
        <div className="container" style={{ maxWidth: 620 }}>
          <Link to="/models" style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: '0.9rem', color: 'var(--ink-muted)', marginBottom: 16 }}>
            <ArrowLeft size={14} /> Back to all models
          </Link>
          <div className="card" style={{ padding: 28 }}>
            <h1 style={{ fontSize: '1.5rem', marginBottom: 8 }}>Model not found</h1>
            <p style={{ color: 'var(--ink-muted)', marginBottom: 18 }}>
              We couldn’t find a registered model matching <code className="mono">{slug}</code>.
            </p>
            <Link to="/models" className="btn btn-primary btn-sm">
              Browse available models
            </Link>
          </div>
        </div>
      </section>
    );
  }

  const hasVision = (model.capabilities || []).includes('vision');
  const isMoe = (model.capabilities || []).includes('moe');

  const snippets = {
    cli: `# Run privately with your pool API key
latent0 run --model ${model.model_id} \\
  --token l0_api_your_pool_key \\
  "Summarize the key tradeoffs of distributed inference."

# Or start an interactive chat
latent0 chat --model ${model.model_id}`,
    curl: `curl https://api.latent0.com/v1/chat/completions \\
  -H "Authorization: Bearer l0_api_your_pool_key" \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "${model.model_id}",
    "messages": [
      {"role": "user", "content": "Hello from Latent0!"}
    ]
  }'`,
    python: `from openai import OpenAI

client = OpenAI(
    base_url="https://api.latent0.com/v1",
    api_key="l0_api_your_pool_key",
)

response = client.chat.completions.create(
    model="${model.model_id}",
    messages=[{"role": "user", "content": "Hello from Latent0!"}],
)
print(response.choices[0].message.content)`,
  };

  const otherModels = MODELS_META.filter((m) => m.key !== model.key);

  return (
    <div>
      {/* HERO SECTION */}
      <section className="section" style={{ paddingTop: 32, paddingBottom: 32 }}>
        <div className="container">
          <nav aria-label="Breadcrumb" style={{ marginBottom: 18 }}>
            <Link
              to="/models"
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 6,
                fontSize: '0.88rem',
                color: 'var(--ink-muted)',
              }}
            >
              <ArrowLeft size={14} /> All Models
            </Link>
          </nav>

          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'flex-start',
              flexWrap: 'wrap',
              gap: 20,
            }}
          >
            <div style={{ maxWidth: 680 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap', marginBottom: 12 }}>
                <span className="badge badge-green">Available</span>
                <span className="badge badge-gray">{model.provider}</span>
                {model.parameter_count && model.parameter_count !== 'Unknown' && (
                  <span className="badge badge-gray">{model.parameter_count}</span>
                )}
                {isMoe && (
                  <span className="badge badge-purple" style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                    <Sparkles size={12} /> Mixture of Experts
                  </span>
                )}
                {hasVision && (
                  <span className="badge badge-purple" style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                    <Eye size={12} /> Vision
                  </span>
                )}
                <span className="badge badge-purple" style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                  <ShieldCheck size={12} /> Verified
                </span>
              </div>

              <h1 className="hero-title" style={{ marginBottom: 10, fontSize: 'clamp(1.9rem, 3.6vw, 2.75rem)' }}>
                {model.display_name}
              </h1>

              <p style={{ fontSize: '1.08rem', color: 'var(--ink-muted)', margin: '0 0 16px', lineHeight: 1.55 }}>
                {model.tagline}
              </p>

              <div
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 8,
                  padding: '6px 10px 6px 12px',
                  borderRadius: 10,
                  background: 'var(--surface-soft)',
                  border: '1px solid var(--border)',
                }}
              >
                <span className="mono" style={{ fontSize: '0.84rem', color: 'var(--ink)' }}>
                  {model.model_id}
                </span>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  style={{ padding: '2px 7px', fontSize: '0.76rem' }}
                  onClick={() => copyText(model.model_id, 'model-id')}
                >
                  {copiedId === 'model-id' ? <Check size={13} color="var(--mint)" /> : <Copy size={13} />}
                  {copiedId === 'model-id' ? 'Copied' : 'Copy ID'}
                </button>
              </div>
            </div>

            <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center', paddingTop: 4 }}>
              <Link to="/dashboard" className="btn btn-primary">
                <FolderKanban size={16} /> Run in Your Pool
              </Link>
              <a href="#run-model" className="btn btn-secondary">
                <Terminal size={15} /> Quickstart
              </a>
            </div>
          </div>

          {/* 4 KEY METRICS STRIP */}
          <div className="grid-4" style={{ gap: 12, marginTop: 28 }}>
            <div className="card-flat" style={{ padding: '16px 18px' }}>
              <div style={{ fontSize: '0.78rem', color: 'var(--ink-subtle)', marginBottom: 4 }}>Parameters</div>
              <div style={{ fontSize: '1.18rem', fontWeight: 700 }}>{model.parameter_count}</div>
              {isMoe && (
                <div style={{ fontSize: '0.78rem', color: 'var(--ink-muted)', marginTop: 2 }}>
                  {model.active_parameters} active
                </div>
              )}
            </div>

            <div className="card-flat" style={{ padding: '16px 18px' }}>
              <div style={{ fontSize: '0.78rem', color: 'var(--ink-subtle)', marginBottom: 4 }}>Context Window</div>
              <div style={{ fontSize: '1.18rem', fontWeight: 700 }}>
                {formatContextLength(model.context_length)}
              </div>
              <div style={{ fontSize: '0.78rem', color: 'var(--ink-muted)', marginTop: 2 }}>
                {(model.modalities || ['Text']).join(' + ')}
              </div>
            </div>

            <div className="card-flat" style={{ padding: '16px 18px' }}>
              <div style={{ fontSize: '0.78rem', color: 'var(--ink-subtle)', marginBottom: 4 }}>Worker Memory</div>
              <div style={{ fontSize: '1.18rem', fontWeight: 700 }}>
                {model.min_worker_memory_gib} GiB+
              </div>
              <div style={{ fontSize: '0.78rem', color: 'var(--ink-muted)', marginTop: 2 }}>
                {model.recommended_pieces} shard{model.recommended_pieces === 1 ? '' : 's'} · {model.recommended_parties} parties
              </div>
            </div>

            <div className="card-flat" style={{ padding: '16px 18px' }}>
              <div style={{ fontSize: '0.78rem', color: 'var(--ink-subtle)', marginBottom: 4 }}>Your Pool Cost</div>
              <div style={{ fontSize: '1.18rem', fontWeight: 700, color: 'var(--purple)' }}>0 credits</div>
              <div style={{ fontSize: '0.78rem', color: 'var(--ink-muted)', marginTop: 2 }}>
                Free on your own machines
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* MAIN CONTENT: ABOUT + QUICKSTART | SPECS + POOL CTA */}
      <section className="section" style={{ paddingTop: 12, paddingBottom: 48 }}>
        <div className="container">
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))',
              gap: 24,
              alignItems: 'start',
            }}
          >
            {/* LEFT COLUMN */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
              <div className="card" style={{ padding: 24 }}>
                <h2 style={{ fontSize: '1.22rem', marginTop: 0, marginBottom: 10 }}>
                  About {model.display_name}
                </h2>
                <p style={{ color: 'var(--ink-muted)', lineHeight: 1.65, margin: '0 0 18px' }}>
                  {model.summary}
                </p>

                <div style={{ fontSize: '0.84rem', fontWeight: 700, marginBottom: 10 }}>Best for</div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                  {(model.best_for || []).map((item) => (
                    <span
                      key={item}
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: 6,
                        padding: '6px 11px',
                        borderRadius: 999,
                        background: 'var(--surface-soft)',
                        border: '1px solid var(--border)',
                        fontSize: '0.83rem',
                        color: 'var(--ink)',
                      }}
                    >
                      <Check size={13} color="var(--mint)" /> {item}
                    </span>
                  ))}
                </div>
              </div>

              {/* QUICKSTART CODE CARD */}
              <div id="run-model" className="card" style={{ padding: 24 }}>
                <div
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    flexWrap: 'wrap',
                    gap: 10,
                    marginBottom: 14,
                  }}
                >
                  <h2 style={{ fontSize: '1.22rem', margin: 0 }}>Run {model.display_name}</h2>
                  <div className="tabs" style={{ marginBottom: 0 }}>
                    {[
                      ['cli', 'CLI'],
                      ['curl', 'cURL'],
                      ['python', 'Python'],
                    ].map(([id, label]) => (
                      <button
                        key={id}
                        type="button"
                        className={`tab-btn${codeTab === id ? ' active' : ''}`}
                        onClick={() => setCodeTab(id)}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>

                <div style={{ position: 'relative' }}>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    style={{ position: 'absolute', top: 10, right: 10, zIndex: 1 }}
                    onClick={() => copyText(snippets[codeTab], `code-${codeTab}`)}
                  >
                    {copiedId === `code-${codeTab}` ? <Check size={13} color="var(--mint)" /> : <Copy size={13} />}
                    {copiedId === `code-${codeTab}` ? 'Copied' : 'Copy'}
                  </button>
                  <pre className="code-block" style={{ margin: 0, paddingRight: 96, fontSize: '0.82rem' }}>
                    {snippets[codeTab]}
                  </pre>
                </div>
              </div>
            </div>

            {/* RIGHT COLUMN */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
              <div className="card" style={{ padding: 24 }}>
                <h2 style={{ fontSize: '1.15rem', marginTop: 0, marginBottom: 14, display: 'flex', alignItems: 'center', gap: 8 }}>
                  <Cpu size={17} color="var(--purple)" /> Model Specifications
                </h2>
                <dl style={{ margin: 0, display: 'flex', flexDirection: 'column', gap: 10 }}>
                  {[
                    ['Model ID', model.model_id, true],
                    ['Provider', model.provider],
                    ['Architecture', model.architecture],
                    ['Parameters', model.parameter_count],
                    ['Context Window', formatContextLength(model.context_length)],
                    ['Modalities', (model.modalities || ['Text']).join(', ')],
                    ['Quantization', model.quantization, true],
                    ['Min Worker RAM', `${model.min_worker_memory_gib} GiB`],
                    ['Recommended Layout', `${model.recommended_pieces} piece(s) × ${model.recommended_parties} parties`],
                    ['Verification', 'Verified shards + per-layer checks'],
                    ...(model.manifest_digest
                      ? [['Registry Digest', `${model.manifest_digest.slice(0, 20)}…`, true]]
                      : []),
                  ].map(([label, value, isMono]) => (
                    <div
                      key={label}
                      style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        alignItems: 'baseline',
                        gap: 12,
                        paddingBottom: 9,
                        borderBottom: '1px solid var(--border)',
                        fontSize: '0.88rem',
                      }}
                    >
                      <dt style={{ color: 'var(--ink-muted)' }}>{label}</dt>
                      <dd
                        className={isMono ? 'mono' : undefined}
                        style={{
                          margin: 0,
                          fontWeight: 600,
                          textAlign: 'right',
                          wordBreak: 'break-word',
                          fontSize: isMono ? '0.8rem' : '0.88rem',
                        }}
                      >
                        {value}
                      </dd>
                    </div>
                  ))}
                </dl>
              </div>

              {/* OWN POOL CTA */}
              <div
                className="card-flat"
                style={{
                  padding: 22,
                  background: '#fbfaff',
                  border: '1px solid var(--purple-border)',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8 }}>
                  <Layers size={18} color="var(--purple)" />
                  <h3 style={{ fontSize: '1.05rem', margin: 0 }}>Run on your own pool for 0 credits</h3>
                </div>
                <p style={{ fontSize: '0.88rem', color: 'var(--ink-muted)', margin: '0 0 14px', lineHeight: 1.55 }}>
                  Create a pool in seconds, copy its contribution key, and attach your own laptops or
                  servers with one command. {model.display_name} is enabled out of the box.
                </p>
                <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                  <Link to="/dashboard" className="btn btn-primary btn-sm">
                    Create a Pool <ArrowRight size={14} />
                  </Link>
                  <Link to="/docs" className="btn btn-secondary btn-sm">
                    Read Docs
                  </Link>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* DARK PURPLE PRIVACY & VERIFICATION BAND */}
      <section
        style={{
          background: 'linear-gradient(135deg, #1b1033 0%, #2d1659 60%, #1c1238 100%)',
          color: '#f8f7ff',
          padding: '54px 0',
        }}
      >
        <div className="container">
          <div style={{ maxWidth: 740 }}>
            <div
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 6,
                fontSize: '0.78rem',
                fontWeight: 700,
                letterSpacing: '0.08em',
                textTransform: 'uppercase',
                color: '#c4b5fd',
                marginBottom: 10,
              }}
            >
              <Lock size={13} /> Private &amp; Verified by Design
            </div>
            <h2 style={{ color: '#fff', fontSize: '1.65rem', marginTop: 0, marginBottom: 12 }}>
              How {model.display_name} runs without exposing your prompt
            </h2>
            <p style={{ color: 'rgba(248, 247, 255, 0.82)', fontSize: '0.98rem', lineHeight: 1.65, margin: '0 0 24px' }}>
              Before your prompt leaves your device, the Latent0 client splits activations using Shamir
              or 2-party Ring32 secret sharing across independent workers (CPU or client-aided GPU).
              Each worker only computes on meaningless shares over verified model shards, and every
              layer is checked with Freivalds verification and signed receipts before your device
              reconstructs the final tokens.
            </p>
          </div>

          <div className="grid-3" style={{ gap: 14 }}>
            {[
              {
                title: 'Zero plaintext on workers',
                body: 'No single worker ever sees your prompt, intermediate hidden states, or generated output.',
              },
              {
                title: 'Signed shard integrity',
                body: 'Workers download content-addressed, signed model shards so weights cannot be tampered with.',
              },
              {
                title: 'Mathematical verification',
                body: 'Every matrix multiplication is verified per layer; faulty or dishonest workers are rejected automatically.',
              },
            ].map((item) => (
              <div
                key={item.title}
                style={{
                  padding: 18,
                  borderRadius: 12,
                  background: 'rgba(255, 255, 255, 0.06)',
                  border: '1px solid rgba(196, 181, 253, 0.2)',
                }}
              >
                <div style={{ fontWeight: 700, color: '#fff', marginBottom: 6 }}>{item.title}</div>
                <div style={{ fontSize: '0.88rem', color: 'rgba(248, 247, 255, 0.78)', lineHeight: 1.5 }}>
                  {item.body}
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* FAQ + OTHER MODELS (GREAT FOR SEO & INTERNAL LINKING) */}
      <section className="section" style={{ paddingTop: 48, paddingBottom: 56 }}>
        <div className="container">
          {model.faq && model.faq.length > 0 && (
            <div style={{ marginBottom: 44 }}>
              <h2 style={{ fontSize: '1.35rem', marginBottom: 16 }}>
                Frequently asked questions about {model.display_name}
              </h2>
              <div className="grid-2" style={{ gap: 14 }}>
                {model.faq.map((item) => (
                  <div key={item.q} className="card-flat" style={{ padding: 18 }}>
                    <h3 style={{ fontSize: '0.98rem', marginTop: 0, marginBottom: 8 }}>{item.q}</h3>
                    <p style={{ margin: 0, fontSize: '0.88rem', color: 'var(--ink-muted)', lineHeight: 1.6 }}>
                      {item.a}
                    </p>
                  </div>
                ))}
              </div>
            </div>
          )}

          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
              <h2 style={{ fontSize: '1.25rem', margin: 0 }}>Explore other models on Latent0</h2>
              <Link to="/models" style={{ fontSize: '0.88rem', color: 'var(--purple)', fontWeight: 600 }}>
                View all models →
              </Link>
            </div>
            <div className="grid-3" style={{ gap: 12 }}>
              {otherModels.map((m) => (
                <Link
                  key={m.key}
                  to={`/models/${encodeURIComponent(m.key)}`}
                  className="card-flat"
                  style={{ display: 'block', padding: '16px 18px', textDecoration: 'none' }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, marginBottom: 6 }}>
                    <strong style={{ color: 'var(--ink)' }}>{m.display_name || m.model_id}</strong>
                    <span className="badge badge-gray">{m.parameter_count}</span>
                  </div>
                  <div style={{ fontSize: '0.83rem', color: 'var(--ink-muted)', lineHeight: 1.45 }}>
                    {m.tagline}
                  </div>
                </Link>
              ))}
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}

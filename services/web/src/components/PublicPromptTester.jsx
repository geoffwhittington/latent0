import React, { useEffect, useRef, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import {
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  Clock,
  Cpu,
  Download,
  ExternalLink,
  Layers,
  Lock,
  Play,
  Server,
  ShieldCheck,
  Sparkles,
  Square,
  Terminal,
  X,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import {
  getPublicDemoConfig,
  listPools,
  streamOpenAiTestCompletion,
} from '../utils/api';

const SAMPLE_PROMPTS = [
  'What is the capital of Finland?',
  'Explain Shamir secret sharing in two short sentences.',
  'Write a haiku about distributed computing.',
  'Why does verifiable inference matter for shared compute?',
];

const TURNSTILE_SCRIPT_SRC =
  'https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit';

let turnstileScriptPromise = null;

function loadTurnstileScript() {
  if (typeof window === 'undefined') return Promise.reject(new Error('No browser window'));
  if (window.turnstile) return Promise.resolve(window.turnstile);
  if (turnstileScriptPromise) return turnstileScriptPromise;
  turnstileScriptPromise = new Promise((resolve, reject) => {
    const existing = document.querySelector(`script[src="${TURNSTILE_SCRIPT_SRC}"]`);
    if (existing) {
      existing.addEventListener('load', () => resolve(window.turnstile), { once: true });
      existing.addEventListener('error', () => reject(new Error('Failed to load Cloudflare Turnstile')), { once: true });
      return;
    }
    const script = document.createElement('script');
    script.src = TURNSTILE_SCRIPT_SRC;
    script.async = true;
    script.defer = true;
    script.onload = () => {
      if (window.turnstile) resolve(window.turnstile);
      else reject(new Error('Cloudflare Turnstile loaded without window.turnstile'));
    };
    script.onerror = () => reject(new Error('Failed to load Cloudflare Turnstile script'));
    document.head.appendChild(script);
  });
  return turnstileScriptPromise;
}

function shortModel(id) {
  return String(id || '').split('/').pop();
}

const MODAL_STAGES = [
  {
    key: 'queued',
    label: 'Queue & Workers',
    note: 'Waiting for free workers to become available and locking them for your prompt.',
    icon: Terminal,
  },
  {
    key: 'connecting_workers',
    label: 'Loading Model',
    note: 'Connecting to workers — downloading model weights if cold, or reusing them from RAM if warm.',
    icon: Download,
  },
  {
    key: 'prefilling',
    label: 'Reading Prompt',
    note: 'Processing your prompt over encrypted secret shares so no worker sees your text.',
    icon: Server,
  },
  {
    key: 'generating',
    label: 'Writing Reply',
    note: 'Generating your answer token by token and verifying every worker’s math.',
    icon: ShieldCheck,
  },
  {
    key: 'completed',
    label: 'Complete',
    note: 'All worker math verified and reply complete.',
    icon: CheckCircle2,
  },
];

function phaseLabel(phase) {
  switch (phase) {
    case 'queued':
      return 'Waiting in queue';
    case 'scheduling':
      return 'Locking workers';
    case 'downloading_shards':
      return 'Downloading model weights';
    case 'connecting_workers':
      return 'Connecting to workers';
    case 'loading_shards':
      return 'Loading model';
    case 'freivalds_setup':
      return 'Preparing math checks';
    case 'prefilling':
      return 'Reading prompt';
    case 'generating':
    case 'streaming':
      return 'Writing reply';
    case 'completed':
      return 'Verified & complete';
    case 'failed':
      return 'Failed';
    default:
      return phase || 'Working';
  }
}

function phaseToModalStage(phase) {
  switch (phase) {
    case 'queued':
    case 'scheduling':
      return 0;
    case 'downloading_shards':
    case 'connecting_workers':
    case 'loading_shards':
    case 'freivalds_setup':
      return 1;
    case 'prefilling':
      return 2;
    case 'generating':
    case 'streaming':
      return 3;
    case 'completed':
      return 4;
    default:
      return 0;
  }
}

export default function PublicPromptTester({
  compact = false,
  hero = false,
  redirectToRun = false,
  modalResult = false,
  onlineNodes = null,
}) {
  const navigate = useNavigate();
  const { isAuthenticated, session } = useAuth();
  const authToken = isAuthenticated ? (session?.apiToken || session?.userToken || null) : null;

  const [config, setConfig] = useState(null);
  const [configError, setConfigError] = useState('');
  const [pools, setPools] = useState([]);
  const [selectedPool, setSelectedPool] = useState('public');
  const [prompt, setPrompt] = useState(SAMPLE_PROMPTS[0]);
  const [model, setModel] = useState('');
  const [turnstileToken, setTurnstileToken] = useState('');
  const [turnstileError, setTurnstileError] = useState('');
  const [running, setRunning] = useState(false);
  const [phase, setPhase] = useState('');
  const [output, setOutput] = useState('');
  const [resultMeta, setResultMeta] = useState(null);
  const [runError, setRunError] = useState('');
  const [modalOpen, setModalOpen] = useState(false);
  const [modalStage, setModalStage] = useState(0);
  const [liveStatus, setLiveStatus] = useState(null);
  const [statusLog, setStatusLog] = useState([]);
  const [elapsedMs, setElapsedMs] = useState(0);
  const [chunkCount, setChunkCount] = useState(0);
  const [activePromptText, setActivePromptText] = useState('');

  const widgetContainerRef = useRef(null);
  const widgetIdRef = useRef(null);
  const abortRef = useRef(null);
  const runStartRef = useRef(0);

  useEffect(() => {
    let cancelled = false;
    getPublicDemoConfig()
      .then((cfg) => {
        if (cancelled) return;
        setConfig(cfg);
        if (cfg?.default_model) {
          setModel((prev) => prev || cfg.default_model);
        }
      })
      .catch((err) => {
        if (!cancelled) setConfigError(err.message || 'Could not load tester config');
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // Logged-in users can pick any pool they belong to (plus Public Network) without Turnstile
  useEffect(() => {
    if (!isAuthenticated || !session?.userToken) {
      setPools([]);
      setSelectedPool('public');
      return;
    }
    let cancelled = false;
    listPools(session.userToken)
      .then((res) => {
        if (cancelled) return;
        const list = Array.isArray(res?.data)
          ? res.data
          : Array.isArray(res?.pools)
            ? res.pools
            : Array.isArray(res)
              ? res
              : [];
        setPools(list);
      })
      .catch(() => {
        if (!cancelled) setPools([]);
      });
    return () => {
      cancelled = true;
    };
  }, [isAuthenticated, session?.userToken]);

  // Mount Cloudflare Turnstile ONLY when user is NOT logged in
  useEffect(() => {
    if (isAuthenticated) {
      setTurnstileToken('');
      setTurnstileError('');
      return;
    }
    const siteKey = config?.turnstile_site_key;
    if (!siteKey || !widgetContainerRef.current) return;
    let active = true;
    setTurnstileError('');

    loadTurnstileScript()
      .then((ts) => {
        if (!active || !widgetContainerRef.current || !ts) return;
        if (widgetIdRef.current != null) {
          try {
            ts.remove(widgetIdRef.current);
          } catch {
            /* ignore */
          }
          widgetIdRef.current = null;
        }
        widgetIdRef.current = ts.render(widgetContainerRef.current, {
          sitekey: siteKey,
          theme: 'auto',
          callback: (token) => {
            if (!active) return;
            setTurnstileToken(token || '');
            setTurnstileError('');
          },
          'expired-callback': () => {
            if (!active) return;
            setTurnstileToken('');
          },
          'error-callback': () => {
            if (!active) return;
            setTurnstileToken('');
            setTurnstileError(
              'Human verification challenge failed to load. Please refresh or disable blockers for challenges.cloudflare.com.'
            );
          },
        });
      })
      .catch((err) => {
        if (active) setTurnstileError(err.message || 'Could not load Cloudflare Turnstile');
      });

    return () => {
      active = false;
      if (widgetIdRef.current != null && window.turnstile) {
        try {
          window.turnstile.remove(widgetIdRef.current);
        } catch {
          /* ignore */
        }
        widgetIdRef.current = null;
      }
    };
  }, [isAuthenticated, config?.turnstile_site_key]);

  useEffect(() => {
    return () => {
      if (abortRef.current) abortRef.current.abort();
    };
  }, []);

  // Elapsed timer + live stage progression while modal is open & running
  useEffect(() => {
    if (!modalOpen || !running) return undefined;
    const id = setInterval(() => {
      setElapsedMs(Date.now() - runStartRef.current);
    }, 100);
    return () => {
      clearInterval(id);
    };
  }, [modalOpen, running]);

  // Close popup on Escape key only after the prompt has finished (prevents accidental loss)
  useEffect(() => {
    if (!modalOpen) return undefined;
    const onKey = (ev) => {
      if (ev.key === 'Escape' && !running) {
        setModalOpen(false);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [modalOpen, running]);

  const closeModal = () => {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    setRunning(false);
    setModalOpen(false);
  };

  const openInRunPage = () => {
    const trimmed = prompt.trim();
    if (!trimmed) {
      setRunError('Enter a prompt to test the live network.');
      return;
    }
    if (!isAuthenticated && config?.turnstile_required && !turnstileToken) {
      setRunError('Please complete the Cloudflare Turnstile verification first (or sign in to select your pool).');
      return;
    }
    setRunError('');
    navigate('/run', {
      state: {
        prompt: trimmed,
        model: model || config?.default_model || 'HuggingFaceTB/SmolLM2-135M-Instruct',
        pool: isAuthenticated ? selectedPool : 'public',
        isAuthenticated,
        authToken,
        turnstileToken: isAuthenticated ? null : turnstileToken,
        maxTokens: isAuthenticated ? 128 : Math.min(48, config?.max_tokens || 64),
      },
    });
  };

  const resetTurnstile = () => {
    setTurnstileToken('');
    if (widgetIdRef.current != null && window.turnstile) {
      try {
        window.turnstile.reset(widgetIdRef.current);
      } catch {
        /* ignore */
      }
    }
  };

  const handleStop = () => {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    setRunning(false);
    setPhase('');
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (running) return;
    const trimmed = prompt.trim();
    if (!trimmed) {
      setRunError('Enter a prompt to test the live network.');
      return;
    }
    if (!isAuthenticated && config?.turnstile_required && !turnstileToken) {
      setRunError('Please complete the Cloudflare Turnstile verification first (or sign in to select your pool).');
      return;
    }

    if (redirectToRun) {
      openInRunPage();
      return;
    }

    setRunError('');
    setOutput('');
    setResultMeta(null);
    setChunkCount(0);
    setElapsedMs(0);
    setModalStage(0);
    setLiveStatus(null);
    setStatusLog([]);
    setActivePromptText(trimmed);
    runStartRef.current = Date.now();
    if (modalResult) {
      setModalOpen(true);
    }
    setRunning(true);
    setPhase(
      isAuthenticated
        ? `Submitting prompt to pool "${selectedPool}"…`
        : 'Verifying Cloudflare Turnstile & submitting prompt…'
    );

    const ctrl = new AbortController();
    abortRef.current = ctrl;

    try {
      await streamOpenAiTestCompletion({
        prompt: trimmed,
        model: model || config?.default_model,
        max_tokens: isAuthenticated ? 128 : Math.min(48, config?.max_tokens || 64),
        token: authToken,
        pool: isAuthenticated ? selectedPool : null,
        turnstile_token: isAuthenticated ? null : turnstileToken,
        signal: ctrl.signal,
        onStatus: (st) => {
          setLiveStatus(st);
          if (st?.detail) {
            setPhase(st.detail);
          }
          if (st?.phase) {
            setModalStage(phaseToModalStage(st.phase));
          }
          setStatusLog((prev) => {
            const last = prev[prev.length - 1];
            if (last && last.phase === st?.phase && last.detail === st?.detail) return prev;
            return [...prev.slice(-11), { ...st, elapsed_s: ((Date.now() - runStartRef.current) / 1000).toFixed(1) }];
          });
        },
        onToken: (_tok, full) => {
          setPhase((cur) => (cur && cur.toLowerCase().includes('stream') ? cur : 'Streaming verified tokens…'));
          setModalStage(3);
          setChunkCount((c) => c + 1);
          setOutput(full);
          setElapsedMs(Date.now() - runStartRef.current);
        },
        onDone: (meta, full) => {
          setOutput(full);
          setResultMeta(meta);
          setModalStage(4);
          setPhase('Verified & complete');
          setElapsedMs(Date.now() - runStartRef.current);
        },
      });
    } catch (err) {
      if (err.name !== 'AbortError') {
        setRunError(err.message || 'Live network test failed.');
        setPhase('Execution stopped');
      }
      setElapsedMs(Date.now() - runStartRef.current);
    } finally {
      abortRef.current = null;
      setRunning(false);
      if (!isAuthenticated) {
        resetTurnstile();
      }
    }
  };

  const maxChars = isAuthenticated ? 2000 : (config?.max_prompt_chars ?? 500);
  const models = Array.isArray(config?.models) ? config.models : [];
  const fleetReady = onlineNodes != null ? onlineNodes >= 2 : Boolean(config?.fleet_ready);
  const turnstileMissing =
    !isAuthenticated && config && !config.enabled && config.reason === 'turnstile_not_configured';
  const ver = resultMeta?.verification || null;

  // Deduplicate user pools and always keep Public Network available
  const poolOptions = [
    { slug: 'public', label: 'Public Network (public)' },
    ...pools
      .filter((p) => p?.slug && p.slug !== 'public')
      .map((p) => ({
        slug: p.slug,
        label: `${p.name || p.slug} (${p.slug})`,
      })),
  ];

  return (
    <div
      id={hero ? 'try-hero' : 'try'}
      className={hero ? 'card hero-prompt-card' : 'card'}
      style={{ marginBottom: compact ? 22 : 0, padding: hero ? '20px 20px 16px' : undefined }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 10, marginBottom: hero ? 10 : 14 }}>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 3, flexWrap: 'wrap' }}>
            <Sparkles size={15} color="var(--purple)" />
            <span style={{ fontSize: '0.72rem', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.07em', color: 'var(--purple)' }}>
              {isAuthenticated
                ? 'Live /v1 API · Pool Selector'
                : 'Live /v1 API · Turnstile Protected'}
            </span>
          </div>
          <h2 style={{ fontSize: hero ? '1.08rem' : '1.16rem', margin: '0 0 3px', fontFamily: 'Sora' }}>
            {hero ? 'Run a Prompt Live' : 'Test a Prompt Live on the Network'}
          </h2>
          {!hero && (
            <p style={{ margin: 0, fontSize: '0.84rem', color: 'var(--ink-muted)', maxWidth: 700 }}>
              {isAuthenticated
                ? 'You are signed in—pick your pool (or the Public Network) and submit directly to POST /v1/chat/completions with no Turnstile needed.'
                : 'Submit directly to POST /v1/chat/completions without logging in by passing Cloudflare Turnstile—or sign in to choose one of your own compute pools.'}
            </p>
          )}
        </div>
        <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap' }}>
          <span className={`badge ${fleetReady ? 'badge-green' : 'badge-amber'}`}>
            <span className="live-dot" style={{ background: fleetReady ? 'var(--mint)' : 'var(--amber)' }} />
            {fleetReady ? 'Quorum ready' : 'Waiting for workers'}
          </span>
          {!isAuthenticated && (
            <Link to="/login" className="btn btn-secondary btn-sm">
              {hero ? 'Sign in' : 'Sign in to pick pool'}
            </Link>
          )}
        </div>
      </div>

      {configError && (
        <div className="alert alert-error" style={{ marginBottom: 12 }}>
          {configError}
        </div>
      )}

      {turnstileMissing && (
        <div
          className="card-flat"
          style={{
            marginBottom: 14,
            borderColor: 'rgba(245, 158, 11, 0.35)',
            background: 'rgba(245, 158, 11, 0.06)',
            fontSize: '0.84rem',
            color: 'var(--ink-muted)',
          }}
        >
          <strong style={{ color: 'var(--ink)' }}>Cloudflare Turnstile keys pending:</strong> set{' '}
          <code className="mono">LATENT0_TURNSTILE_SITE_KEY</code> and{' '}
          <code className="mono">LATENT0_TURNSTILE_SECRET_KEY</code> on the API server to enable anonymous Turnstile prompts—or{' '}
          <Link to="/login">sign in</Link> now to test on your own pool.
        </div>
      )}

      {/* Sample prompt chips */}
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: hero ? 10 : 12 }}>
        {(hero ? SAMPLE_PROMPTS.slice(0, 2) : SAMPLE_PROMPTS).map((sample) => (
          <button
            key={sample}
            type="button"
            className="btn btn-ghost btn-sm"
            disabled={running}
            onClick={() => setPrompt(sample)}
            style={{
              fontSize: '0.77rem',
              padding: '4px 10px',
              border: '1px solid var(--border)',
              borderRadius: 999,
            }}
          >
            {sample}
          </button>
        ))}
      </div>

      <form onSubmit={handleSubmit}>
        <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1fr)', gap: 12 }}>
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6, gap: 10, flexWrap: 'wrap' }}>
              <label htmlFor="public-demo-prompt" style={{ fontSize: '0.82rem', fontWeight: 600 }}>
                Prompt
              </label>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                {isAuthenticated && (
                  <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: '0.8rem', color: 'var(--ink-muted)' }}>
                    <Layers size={13} color="var(--purple)" />
                    <span>Pool:</span>
                    <select
                      aria-label="Compute pool"
                      value={selectedPool}
                      onChange={(e) => setSelectedPool(e.target.value)}
                      disabled={running}
                      style={{
                        fontSize: '0.8rem',
                        padding: '4px 10px',
                        borderRadius: 8,
                        border: '1px solid var(--border)',
                        background: 'var(--surface)',
                        color: 'var(--ink)',
                      }}
                    >
                      {poolOptions.map((p) => (
                        <option key={p.slug} value={p.slug}>
                          {p.label}
                        </option>
                      ))}
                    </select>
                  </label>
                )}
                {models.length > 0 && (
                  <select
                    aria-label="Model"
                    value={model}
                    onChange={(e) => setModel(e.target.value)}
                    disabled={running}
                    style={{
                      fontSize: '0.8rem',
                      padding: '4px 10px',
                      borderRadius: 8,
                      border: '1px solid var(--border)',
                      background: 'var(--surface)',
                      color: 'var(--ink)',
                    }}
                  >
                    {models.map((m) => (
                      <option key={m} value={m}>
                        {shortModel(m)}
                      </option>
                    ))}
                  </select>
                )}
                <span className="mono" style={{ fontSize: '0.75rem', color: 'var(--ink-muted)' }}>
                  {prompt.length}/{maxChars}
                </span>
              </div>
            </div>
            <textarea
              id="public-demo-prompt"
              rows={3}
              maxLength={maxChars}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              disabled={running || turnstileMissing}
              placeholder="Ask a quick question to watch the distributed workers respond..."
              style={{
                width: '100%',
                padding: '10px 12px',
                borderRadius: 10,
                border: '1px solid var(--border)',
                background: 'var(--surface)',
                color: 'var(--ink)',
                fontSize: '0.92rem',
                resize: 'vertical',
                boxSizing: 'border-box',
              }}
            />
          </div>

          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12 }}>
            <div>
              {!isAuthenticated && config?.turnstile_site_key && (
                <div ref={widgetContainerRef} aria-label="Cloudflare Turnstile human verification" />
              )}
              {isAuthenticated && (
                <div style={{ fontSize: '0.8rem', color: 'var(--ink-muted)' }}>
                  Routing via <code className="mono">POST /v1/chat/completions</code> → pool{' '}
                  <strong className="mono">{selectedPool}</strong>
                </div>
              )}
              {turnstileError && (
                <div style={{ fontSize: '0.78rem', color: '#dc2626', marginTop: 4 }}>{turnstileError}</div>
              )}
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
              {modalResult && !running && (
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={openInRunPage}
                  disabled={
                    turnstileMissing ||
                    !prompt.trim() ||
                    (!isAuthenticated && Boolean(config?.turnstile_required) && !turnstileToken)
                  }
                  style={{ fontSize: '0.78rem', padding: '5px 8px' }}
                  title="Run in the full-screen /run execution view"
                >
                  Open in /run <ExternalLink size={12} />
                </button>
              )}
              {running ? (
                <button type="button" className="btn btn-secondary" onClick={handleStop}>
                  <Square size={14} /> Stop
                </button>
              ) : (
                <button
                  type="submit"
                  className="btn btn-primary"
                  disabled={
                    turnstileMissing ||
                    !prompt.trim() ||
                    (!isAuthenticated && Boolean(config?.turnstile_required) && !turnstileToken)
                  }
                >
                  <Play size={14} /> {isAuthenticated ? `Run on ${selectedPool}` : 'Run Live on Network'}
                </button>
              )}
            </div>
          </div>
        </div>
      </form>

      {!modalResult && runError && (
        <div className="alert alert-error" style={{ marginTop: 14, display: 'flex', alignItems: 'flex-start', gap: 8 }}>
          <AlertCircle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>{runError}</div>
        </div>
      )}

      {!modalResult && (running || output || resultMeta) && (
        <div
          className="card-flat"
          style={{
            marginTop: 16,
            background: 'var(--surface-soft)',
            borderColor: ver?.verified ? 'rgba(16, 185, 129, 0.4)' : 'var(--border)',
          }}
        >
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8, marginBottom: 8 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: '0.8rem', fontWeight: 700 }}>
              {ver?.verified ? (
                <CheckCircle2 size={15} color="#10b981" />
              ) : (
                <Cpu size={15} color="var(--purple)" />
              )}
              <span>{phase || 'Response'}</span>
            </div>
            {(resultMeta?.model || model) && (
              <span className="mono" style={{ fontSize: '0.75rem', color: 'var(--ink-muted)' }}>
                {shortModel(resultMeta?.model || model)}
              </span>
            )}
          </div>

          <div
            style={{
              whiteSpace: 'pre-wrap',
              fontSize: '0.94rem',
              lineHeight: 1.55,
              minHeight: 32,
              color: 'var(--ink)',
            }}
          >
            {output || (running ? 'Waiting for first verified token…' : '')}
          </div>

          {ver && (
            <div
              style={{
                marginTop: 12,
                paddingTop: 10,
                borderTop: '1px solid var(--border)',
                display: 'flex',
                flexWrap: 'wrap',
                gap: 8,
                alignItems: 'center',
                fontSize: '0.77rem',
              }}
            >
              <span className="badge badge-green">
                <ShieldCheck size={12} /> Verified ({ver.receipts_verified ?? 0} receipts · {ver.receipts_rejected ?? 0} rejected)
              </span>
              {ver.workers_used != null && (
                <span className="badge badge-gray">{ver.workers_used} workers</span>
              )}
              {ver.round_trips != null && (
                <span className="badge badge-gray">{ver.round_trips} rounds</span>
              )}
              {ver.decode_tok_per_s != null && Number(ver.decode_tok_per_s) > 0 && (
                <span className="badge badge-gray">{Number(ver.decode_tok_per_s).toFixed(2)} tok/s decode</span>
              )}
              {ver.wall_s != null && (
                <span className="badge badge-gray">{Number(ver.wall_s).toFixed(2)}s wall</span>
              )}
            </div>
          )}
        </div>
      )}

      <div
        className="card-flat"
        style={{
          display: 'flex',
          alignItems: 'flex-start',
          gap: 8,
          marginTop: 12,
          padding: hero ? '9px 11px' : undefined,
          fontSize: hero ? '0.75rem' : '0.79rem',
          color: 'var(--ink-muted)',
          lineHeight: 1.48,
          borderColor: 'rgba(139, 92, 246, 0.35)',
          background: 'rgba(139, 92, 246, 0.06)',
        }}
      >
        <Terminal size={14} color="var(--purple)" style={{ marginTop: 2, flexShrink: 0 }} />
        <span>
          <strong style={{ color: 'var(--ink)' }}>Hosted web demo vs. running locally:</strong>{' '}
          {hero ? (
            <>
              this web runner routes through <code className="mono">api.latent0.com</code> (gateway
              sees prompts and adds WAN round-trips; workers still see only secret shares).{' '}
              <strong style={{ color: 'var(--ink)' }}>Running locally</strong> gives you{' '}
              <strong style={{ color: 'var(--ink)' }}>true end-to-end privacy</strong> and{' '}
              <strong style={{ color: 'var(--ink)' }}>cuts out a tonne of networking wait</strong>{' '}
              by talking directly to workers (<Link to="/install">Run Locally</Link> ·{' '}
              <Link to="/self-hosted">Self-Hosted</Link>).
            </>
          ) : (
            <>
              calling <code className="mono">https://api.latent0.com/v1/chat/completions</code> runs the client on our
              hosted gateway, so <strong>the gateway sees plaintext prompts and adds WAN round-trips</strong> (downstream
              workers still receive only secret shares; unauthenticated calls require Turnstile and are capped at{' '}
              {config?.rate_limit_per_ip_per_hour ?? 6}/hr per IP, {config?.max_tokens ?? 64} max tokens).{' '}
              <strong style={{ color: 'var(--ink)' }}>Run locally</strong> with{' '}
              <code className="mono">latent0 run</code> or the Desktop app for{' '}
              <strong style={{ color: 'var(--ink)' }}>true end-to-end privacy</strong> (prompts never leave your device)
              and to <strong style={{ color: 'var(--ink)' }}>cut out a tonne of networking wait</strong> over direct
              local/LAN worker links (<Link to="/install">Run Locally</Link> ·{' '}
              <Link to="/self-hosted">Self-Hosted Guide</Link>).
            </>
          )}
        </span>
      </div>

      {/* Execution Popup Dialog (when modalResult=true on homepage) */}
      {modalResult && modalOpen && (
        <div
          className="prompt-modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Live inference execution"
          onClick={(e) => {
            if (e.target === e.currentTarget && !running) closeModal();
          }}
        >
          <div className="prompt-modal-card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10, flexWrap: 'wrap', marginBottom: 14 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                {running ? (
                  <span className="live-dot" style={{ width: 9, height: 9, background: 'var(--purple)' }} />
                ) : ver?.verified ? (
                  <CheckCircle2 size={17} color="var(--mint)" />
                ) : runError ? (
                  <AlertCircle size={17} color="var(--amber)" />
                ) : (
                  <Cpu size={17} color="var(--purple)" />
                )}
                <strong style={{ fontSize: '1.02rem' }}>{phase || 'Running on Latent0'}</strong>
                <span className="badge badge-purple">
                  <Clock size={12} /> {(elapsedMs / 1000).toFixed(1)}s
                </span>
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <span className="mono" style={{ fontSize: '0.76rem', color: 'var(--ink-muted)' }}>
                  {shortModel(resultMeta?.model || model || config?.default_model)} · pool{' '}
                  <strong>{isAuthenticated ? selectedPool : 'public'}</strong>
                </span>
                {running ? (
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={closeModal}
                    aria-label="Stop prompt and close dialog"
                  >
                    <Square size={12} /> Stop &amp; Close
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={closeModal}
                    aria-label="Close execution dialog"
                  >
                    <X size={16} />
                  </button>
                )}
              </div>
            </div>

            {/* Live 5-Stage Progress Strip */}
            <div className="flow-strip" style={{ marginBottom: 10 }}>
              {MODAL_STAGES.map((st, idx) => {
                const Icon = st.icon;
                const isDone = idx < modalStage || (!running && !runError && Boolean(output));
                const isCurrent = idx === modalStage && running;
                return (
                  <React.Fragment key={st.label}>
                    <div
                      className={`flow-node${isCurrent ? ' active' : ''}`}
                      style={{
                        padding: '8px 10px',
                        minWidth: 112,
                        borderColor: isDone ? 'rgba(16, 185, 129, 0.45)' : undefined,
                      }}
                    >
                      <div className="flow-node-head" style={{ fontSize: '0.78rem' }}>
                        <Icon size={14} color={isDone ? 'var(--mint)' : isCurrent ? 'var(--purple)' : 'var(--ink-muted)'} />
                        <strong>{st.label}</strong>
                      </div>
                    </div>
                    {idx < MODAL_STAGES.length - 1 && (
                      <div className="flow-arrow" aria-hidden="true">
                        <ArrowRight size={13} />
                      </div>
                    )}
                  </React.Fragment>
                );
              })}
            </div>

            {/* Plain-language Live Status Banner */}
            <div
              className="card-flat"
              style={{
                padding: '10px 12px',
                marginBottom: 12,
                fontSize: '0.84rem',
                lineHeight: 1.5,
                borderColor:
                  liveStatus?.phase === 'downloading_shards'
                    ? 'rgba(245, 158, 11, 0.45)'
                    : liveStatus?.phase === 'queued'
                      ? 'rgba(139, 92, 246, 0.35)'
                      : 'var(--border)',
                background:
                  liveStatus?.phase === 'downloading_shards'
                    ? 'rgba(245, 158, 11, 0.08)'
                    : 'var(--surface-soft)',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 7, flexWrap: 'wrap', marginBottom: 3 }}>
                {liveStatus?.phase === 'downloading_shards' ? (
                  <Download size={14} color="var(--amber)" />
                ) : liveStatus?.phase === 'queued' ? (
                  <Clock size={14} color="var(--purple)" />
                ) : (
                  <Cpu size={14} color="var(--purple)" />
                )}
                <strong style={{ color: 'var(--ink)' }}>
                  {liveStatus?.phase ? phaseLabel(liveStatus.phase) : MODAL_STAGES[modalStage]?.label}
                </strong>
                {liveStatus?.phase === 'downloading_shards' && (
                  <span className="badge badge-amber" style={{ fontSize: '0.71rem' }}>
                    Cold start · downloading once
                  </span>
                )}
                {liveStatus?.queue_position > 0 && liveStatus?.phase === 'queued' && (
                  <span className="badge badge-amber" style={{ fontSize: '0.71rem' }}>
                    Queue #{liveStatus.queue_position}
                  </span>
                )}
                {liveStatus?.shares > 0 && (
                  <span className="badge badge-purple" style={{ fontSize: '0.71rem' }}>
                    {liveStatus.workers || liveStatus.shares} workers · t={liveStatus.threshold}, n={liveStatus.shares}
                  </span>
                )}
              </div>
              <div style={{ color: 'var(--ink-muted)' }}>
                {liveStatus?.detail || MODAL_STAGES[modalStage]?.note}
              </div>
            </div>

            {statusLog.length > 0 && (
              <div
                className="mono"
                style={{
                  fontSize: '0.74rem',
                  color: 'var(--ink-muted)',
                  background: 'var(--surface-soft)',
                  border: '1px solid var(--border)',
                  borderRadius: 8,
                  padding: '8px 10px',
                  marginBottom: 12,
                  maxHeight: 110,
                  overflowY: 'auto',
                }}
              >
                {statusLog.map((entry, idx) => (
                  <div key={`${entry.phase}-${idx}`} style={{ lineHeight: 1.5 }}>
                    <span style={{ opacity: 0.65 }}>[{entry.elapsed_s}s]</span>{' '}
                    <span style={{ color: 'var(--purple)', fontWeight: 600 }}>{phaseLabel(entry.phase)}</span>:{' '}
                    {entry.detail}
                  </div>
                ))}
              </div>
            )}

            {/* Prompt & Streamed Response */}
            <div className="card-flat" style={{ padding: '10px 12px', marginBottom: 12, background: 'var(--surface-soft)', fontSize: '0.88rem' }}>
              <span style={{ fontSize: '0.72rem', fontWeight: 700, textTransform: 'uppercase', color: 'var(--ink-muted)', display: 'block', marginBottom: 3 }}>
                Prompt
              </span>
              {activePromptText}
            </div>

            {runError ? (
              <div className="alert alert-error" style={{ marginBottom: 12, display: 'flex', alignItems: 'flex-start', gap: 8 }}>
                <AlertCircle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                <div>
                  <div>{runError}</div>
                  <div style={{ marginTop: 8 }}>
                    <Link to="/try" onClick={closeModal} style={{ color: 'var(--purple)', fontWeight: 600 }}>
                      Inspect a real recorded verified trace →
                    </Link>
                  </div>
                </div>
              </div>
            ) : (
              <div
                className="card-flat"
                style={{
                  minHeight: 110,
                  padding: '13px 15px',
                  marginBottom: 12,
                  background: 'var(--surface-soft)',
                  borderColor: ver?.verified ? 'rgba(16, 185, 129, 0.45)' : 'var(--border)',
                  whiteSpace: 'pre-wrap',
                  fontSize: '0.95rem',
                  lineHeight: 1.6,
                }}
              >
                {output || (
                  <span style={{ color: 'var(--ink-muted)' }}>
                    Waiting for first verified token from distributed workers…
                  </span>
                )}
              </div>
            )}

            {/* Verification & Telemetry Badges */}
            {(ver || chunkCount > 0) && (
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 7, marginBottom: 14 }}>
                {ver && (
                  <span className="badge badge-green">
                    <ShieldCheck size={12} /> Verified ({ver.receipts_verified ?? 0} receipts · {ver.receipts_rejected ?? 0} rejected)
                  </span>
                )}
                {ver?.workers_used != null && (
                  <span className="badge badge-gray">{ver.workers_used} workers</span>
                )}
                {ver?.round_trips != null && (
                  <span className="badge badge-gray">{ver.round_trips} rounds</span>
                )}
                {ver?.decode_tok_per_s != null && Number(ver.decode_tok_per_s) > 0 && (
                  <span className="badge badge-purple">{Number(ver.decode_tok_per_s).toFixed(2)} tok/s decode</span>
                )}
                {ver?.wall_s != null && (
                  <span className="badge badge-gray">{Number(ver.wall_s).toFixed(2)}s wall</span>
                )}
                {!ver && chunkCount > 0 && (
                  <span className="badge badge-gray">{chunkCount} chunks streamed</span>
                )}
              </div>
            )}

            {/* Local E2E Privacy & Speed Callout */}
            <div
              className="card-flat"
              style={{
                display: 'flex',
                alignItems: 'flex-start',
                gap: 8,
                padding: '9px 12px',
                marginBottom: 14,
                fontSize: '0.78rem',
                color: 'var(--ink-muted)',
                lineHeight: 1.48,
                borderColor: 'rgba(139, 92, 246, 0.32)',
                background: 'rgba(139, 92, 246, 0.06)',
              }}
            >
              <Terminal size={14} color="var(--purple)" style={{ marginTop: 2, flexShrink: 0 }} />
              <span>
                <strong style={{ color: 'var(--ink)' }}>Faster &amp; fully private locally:</strong>{' '}
                this web demo routes through <code className="mono">api.latent0.com</code>, adding
                WAN round-trips per layer. Running <code className="mono">latent0</code> locally
                gives you <strong style={{ color: 'var(--ink)' }}>true end-to-end privacy</strong>{' '}
                (prompts never leave your device) and{' '}
                <strong style={{ color: 'var(--ink)' }}>cuts out a tonne of networking wait</strong>{' '}
                — <Link to="/install" onClick={closeModal} style={{ color: 'var(--purple)', fontWeight: 600 }}>Run Locally →</Link>
              </span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
              <div style={{ fontSize: '0.78rem', color: 'var(--ink-muted)' }}>
                <Link to="/try" onClick={closeModal} style={{ color: 'var(--purple)', fontWeight: 600 }}>
                  Full architecture &amp; fault recovery →
                </Link>
              </div>
              <div style={{ display: 'flex', gap: 8 }}>
                {running ? (
                  <>
                    <button type="button" className="btn btn-secondary btn-sm" onClick={handleStop}>
                      <Square size={13} /> Stop
                    </button>
                    <button type="button" className="btn btn-ghost btn-sm" onClick={closeModal}>
                      <X size={14} /> Stop &amp; Close
                    </button>
                  </>
                ) : (
                  <button type="button" className="btn btn-primary btn-sm" onClick={closeModal}>
                    Close &amp; Run Another
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

import React, { useEffect, useRef, useState } from 'react';
import { Link, Navigate, useLocation, useNavigate } from 'react-router-dom';
import {
  AlertCircle,
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  Clock,
  Cpu,
  Download,
  Lock,
  Server,
  ShieldCheck,
  Square,
  Terminal,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { streamOpenAiTestCompletion } from '../utils/api';

const PIPELINE_STAGES = [
  {
    id: 'queued',
    label: 'Queue & Workers',
    sub: 'Wait for & lock workers',
    icon: Terminal,
  },
  {
    id: 'connecting_workers',
    label: 'Loading Model',
    sub: 'Download if cold / RAM if warm',
    icon: Download,
  },
  {
    id: 'prefilling',
    label: 'Reading Prompt',
    sub: 'Encrypted secret shares',
    icon: Server,
  },
  {
    id: 'generating',
    label: 'Writing Reply',
    sub: 'Verified token by token',
    icon: ShieldCheck,
  },
  {
    id: 'completed',
    label: 'Complete',
    sub: 'Verified output ready',
    icon: CheckCircle2,
  },
];

function formatPhaseName(phase) {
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

function phaseToPipelineStage(phase) {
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

const EXPLAINER_CARDS = [
  {
    stageIdx: 0,
    title: '1. Zero model weights on the client',
    body: 'Instead of downloading gigabytes of weights, the client fetches token embeddings via 3-party collusion-private BGI-15 DPF-PIR and uses a remote LM head. Only 2–8 MB of static metadata is needed for 135M–7B models.',
  },
  {
    stageIdx: 1,
    title: '2. Pinned Noise NK channels across workers',
    body: 'The coordinator schedules operator-distinct workers and connects the client over pinned Noise NK encrypted channels (direct LAN when local, UDP hole-punching, or blind WebSocket relay).',
  },
  {
    stageIdx: 2,
    title: '3. Secret-shared linear projections (t=2, n=4)',
    body: 'Non-linearities (RMSNorm, RoPE, SiLU, softmax, KV cache) stay on the client. Linear layer inputs are Shamir secret-shared over F_(2^61−1): any 2 shares reveal nothing, while 3 active workers compute and the 4th stands by as a lazy spare.',
  },
  {
    stageIdx: 3,
    title: '4. Freivalds math verification + signed receipts',
    body: 'Every outsourced matrix-vector product is checked with fresh client-random Freivalds challenges (≤ 2^-61 cheat pass per F_p check) bound to signed weight fingerprints. Ed25519 receipts attribute any faulty reply so cheaters are quarantined and replaced mid-run.',
  },
  {
    stageIdx: 4,
    title: '5. Reconstruction & streaming (2–4 RTTs/layer)',
    body: 'Verified shares are interpolated locally to recover each layer output and sample the next token. Each token takes ~2L+2 network round trips (fused), which is why distributed inference trades raw speed for multi-machine pooling and verifiability.',
  },
];

function shortModel(id) {
  return String(id || '').split('/').pop();
}

export default function RunExecutionPage() {
  const location = useLocation();
  const navigate = useNavigate();
  const { isAuthenticated, session } = useAuth();

  // One-time payload passed via router state (never in URL or localStorage)
  const runSpec = location.state && location.state.prompt ? location.state : null;

  const [status, setStatus] = useState('starting'); // starting | scheduling | streaming | done | stopped | error
  const [phaseLabel, setPhaseLabel] = useState('Submitting prompt to Latent0…');
  const [activeStage, setActiveStage] = useState(0);
  const [liveStatus, setLiveStatus] = useState(null);
  const [statusLog, setStatusLog] = useState([]);
  const [selectedExplainer, setSelectedExplainer] = useState(0);
  const [manualExplainer, setManualExplainer] = useState(false);

  const [output, setOutput] = useState('');
  const [tokenCount, setTokenCount] = useState(0);
  const [elapsedMs, setElapsedMs] = useState(0);
  const [resultMeta, setResultMeta] = useState(null);
  const [runError, setRunError] = useState('');

  const abortRef = useRef(null);
  const startedRef = useRef(false);
  const startTimeRef = useRef(Date.now());

  // Elapsed timer while running
  useEffect(() => {
    if (!runSpec) return undefined;
    if (status === 'done' || status === 'stopped' || status === 'error') return undefined;
    const id = setInterval(() => {
      setElapsedMs(Date.now() - startTimeRef.current);
    }, 100);
    return () => clearInterval(id);
  }, [runSpec, status]);

  // Stage progression is driven strictly by real server-side task status events (no fake timers).

  // Execute the live streaming completion once on mount
  useEffect(() => {
    if (!runSpec || startedRef.current) return undefined;
    startedRef.current = true;
    startTimeRef.current = Date.now();

    const authToken =
      runSpec.authToken ||
      (isAuthenticated ? session?.apiToken || session?.userToken || null : null);

    setStatus('scheduling');
    setPhaseLabel(
      runSpec.isAuthenticated
        ? `Scheduling verified workers on pool "${runSpec.pool || 'public'}"…`
        : 'Verifying Cloudflare Turnstile & scheduling public workers…'
    );

    const ctrl = new AbortController();
    abortRef.current = ctrl;

    streamOpenAiTestCompletion({
      prompt: runSpec.prompt,
      model: runSpec.model,
      max_tokens: runSpec.maxTokens || (runSpec.isAuthenticated ? 128 : 48),
      token: authToken,
      pool: runSpec.isAuthenticated ? runSpec.pool || 'public' : null,
      turnstile_token: runSpec.isAuthenticated ? null : runSpec.turnstileToken || null,
      signal: ctrl.signal,
      onStatus: (st) => {
        setLiveStatus(st);
        if (st?.detail) {
          setPhaseLabel(st.detail);
        }
        if (st?.phase) {
          const stageIdx = phaseToPipelineStage(st.phase);
          setActiveStage(stageIdx);
          if (!manualExplainer) setSelectedExplainer(stageIdx);
        }
        setStatusLog((prev) => {
          const last = prev[prev.length - 1];
          if (last && last.phase === st?.phase && last.detail === st?.detail) return prev;
          return [...prev.slice(-15), { ...st, elapsed_s: ((Date.now() - startTimeRef.current) / 1000).toFixed(1) }];
        });
      },
      onToken: (_tok, full) => {
        setStatus('streaming');
        setPhaseLabel((cur) => (cur && cur.toLowerCase().includes('stream') ? cur : 'Streaming verified tokens…'));
        setActiveStage(3);
        if (!manualExplainer) setSelectedExplainer(3);
        setOutput(full);
        setTokenCount((c) => c + 1);
        setElapsedMs(Date.now() - startTimeRef.current);
      },
      onDone: (meta, full) => {
        setOutput(full);
        setResultMeta(meta);
        setStatus('done');
        setPhaseLabel('Verified & complete');
        setActiveStage(4);
        setElapsedMs(Date.now() - startTimeRef.current);
      },
    }).catch((err) => {
      if (err.name === 'AbortError') {
        setStatus('stopped');
        setPhaseLabel('Stopped by user');
      } else {
        setStatus('error');
        setRunError(err.message || 'Live inference request failed.');
        setPhaseLabel('Execution stopped');
      }
      setElapsedMs(Date.now() - startTimeRef.current);
    });

    return () => {
      ctrl.abort();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Redirect back to homepage if /run is opened directly without a prompt
  if (!runSpec) {
    return <Navigate to="/" replace />;
  }

  const handleStop = () => {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    setStatus('stopped');
    setPhaseLabel('Stopped');
  };

  const isRunning = status === 'starting' || status === 'scheduling' || status === 'streaming';
  const ver = resultMeta?.verification || null;
  const elapsedSec = (elapsedMs / 1000).toFixed(1);

  return (
    <section className="section" style={{ paddingTop: 32, paddingBottom: 56 }}>
      <div className="container" style={{ maxWidth: 1060 }}>
        {/* Top bar: back to homepage + run status */}
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            flexWrap: 'wrap',
            gap: 12,
            marginBottom: 18,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => navigate('/')}
            >
              <ArrowLeft size={14} /> New Prompt
            </button>
            <span className="mono" style={{ fontSize: '0.8rem', color: 'var(--ink-muted)' }}>
              {shortModel(resultMeta?.model || runSpec.model)} · pool{' '}
              <strong>{runSpec.isAuthenticated ? runSpec.pool || 'public' : 'public'}</strong>
            </span>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
            <span
              className={`badge ${
                status === 'done'
                  ? 'badge-green'
                  : status === 'error'
                    ? 'badge-amber'
                    : 'badge-purple'
              }`}
            >
              <Clock size={12} /> {elapsedSec}s · {status === 'done' ? 'Verified' : isRunning ? 'Live' : status}
            </span>
            {isRunning && (
              <button type="button" className="btn btn-secondary btn-sm" onClick={handleStop}>
                <Square size={13} /> Stop
              </button>
            )}
          </div>
        </div>

        {/* Live 5-Stage Network Execution Bar (matches refined homepage execution dialog) */}
        <div
          className="card"
          style={{
            marginBottom: 18,
            padding: '18px 20px',
            boxShadow: '0 10px 28px rgba(15, 23, 42, 0.05)',
          }}
        >
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 12 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
              {isRunning ? (
                <span className="live-dot" style={{ width: 9, height: 9, background: 'var(--purple)' }} />
              ) : status === 'done' ? (
                <CheckCircle2 size={17} color="var(--mint)" />
              ) : status === 'error' ? (
                <AlertCircle size={17} color="var(--amber)" />
              ) : (
                <Cpu size={17} color="var(--purple)" />
              )}
              <strong style={{ fontSize: '1.02rem' }}>{phaseLabel}</strong>
              <span className="badge badge-purple">
                <Clock size={12} /> {elapsedSec}s
              </span>
            </div>
            <span style={{ fontSize: '0.78rem', color: 'var(--ink-muted)' }}>
              Click any stage to inspect what happens on the network
            </span>
          </div>

          <div className="flow-strip" role="list" aria-label="Live prompt execution pipeline" style={{ marginBottom: 12 }}>
            {PIPELINE_STAGES.map((stage, idx) => {
              const Icon = stage.icon;
              const isCurrent = idx === activeStage && isRunning;
              const isDone = idx < activeStage || status === 'done';
              const isSelected = idx === selectedExplainer;
              return (
                <React.Fragment key={stage.id}>
                  <button
                    type="button"
                    className={`flow-node${isCurrent || isSelected ? ' active' : ''}`}
                    style={{
                      textAlign: 'left',
                      cursor: 'pointer',
                      padding: '8px 11px',
                      borderColor: isDone
                        ? 'rgba(16, 185, 129, 0.45)'
                        : isCurrent
                          ? 'var(--purple)'
                          : undefined,
                    }}
                    onClick={() => {
                      setSelectedExplainer(idx);
                      setManualExplainer(true);
                    }}
                  >
                    <div className="flow-node-head" style={{ fontSize: '0.8rem' }}>
                      <Icon
                        size={14}
                        color={isDone ? 'var(--mint)' : isCurrent ? 'var(--purple)' : 'var(--ink-muted)'}
                      />
                      <strong>{stage.label}</strong>
                    </div>
                    <span style={{ fontSize: '0.73rem' }}>{stage.sub}</span>
                  </button>
                  {idx < PIPELINE_STAGES.length - 1 && (
                    <div className="flow-arrow" aria-hidden="true">
                      <ArrowRight size={13} />
                    </div>
                  )}
                </React.Fragment>
              );
            })}
          </div>

          {/* Plain-language Live Status Banner (same visual language as homepage modal) */}
          <div
            className="card-flat"
            style={{
              padding: '10px 12px',
              marginBottom: statusLog.length > 0 ? 10 : 0,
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
                {liveStatus?.phase ? formatPhaseName(liveStatus.phase) : PIPELINE_STAGES[activeStage]?.label}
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
              {liveStatus?.task_id && (
                <span className="mono" style={{ fontSize: '0.72rem', color: 'var(--ink-subtle)', marginLeft: 'auto' }}>
                  task {String(liveStatus.task_id).slice(0, 8)}
                </span>
              )}
            </div>
            <div style={{ color: 'var(--ink-muted)' }}>
              {liveStatus?.detail || phaseLabel}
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
                maxHeight: 112,
                overflowY: 'auto',
              }}
            >
              {statusLog.map((entry, idx) => (
                <div key={`${entry.phase}-${idx}`} style={{ lineHeight: 1.5 }}>
                  <span style={{ opacity: 0.65 }}>[{entry.elapsed_s}s]</span>{' '}
                  <span style={{ color: 'var(--purple)', fontWeight: 600 }}>{formatPhaseName(entry.phase)}</span>:{' '}
                  {entry.detail}
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Main 2-Column Split: Output + Telemetry (Left) | While You Wait Explainer (Right) */}
        <div className="grid-2" style={{ gap: 20, alignItems: 'start' }}>
          {/* Left: Prompt + Live Streamed Output + Telemetry */}
          <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
            <div>
              <div style={{ fontSize: '0.74rem', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.06em', color: 'var(--ink-muted)', marginBottom: 5 }}>
                Your Prompt
              </div>
              <div
                className="card-flat"
                style={{ padding: '10px 12px', background: 'var(--surface-soft)', fontSize: '0.92rem' }}
              >
                {runSpec.prompt}
              </div>
            </div>

            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                <span style={{ fontSize: '0.74rem', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.06em', color: 'var(--ink-muted)' }}>
                  Network Response
                </span>
                {tokenCount > 0 && (
                  <span className="mono" style={{ fontSize: '0.74rem', color: 'var(--ink-muted)' }}>
                    {tokenCount} chunks streamed
                  </span>
                )}
              </div>

              {runError ? (
                <div className="alert alert-error" style={{ margin: 0, display: 'flex', alignItems: 'flex-start', gap: 8 }}>
                  <AlertCircle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                  <div>
                    <div>{runError}</div>
                    <div style={{ marginTop: 8, display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                      <Link to="/" className="btn btn-secondary btn-sm">
                        ← Back to Homepage
                      </Link>
                      <Link to="/try" className="btn btn-ghost btn-sm">
                        Inspect Recorded Real Trace →
                      </Link>
                    </div>
                  </div>
                </div>
              ) : (
                <div
                  className="card-flat"
                  style={{
                    minHeight: 140,
                    padding: '14px 16px',
                    background: 'var(--surface-soft)',
                    borderColor: ver?.verified ? 'rgba(16, 185, 129, 0.45)' : 'var(--border)',
                    whiteSpace: 'pre-wrap',
                    fontSize: '0.96rem',
                    lineHeight: 1.6,
                  }}
                >
                  {output || (
                    <span style={{ color: 'var(--ink-muted)' }}>
                      {isRunning
                        ? 'Waiting for first verified token from distributed workers…'
                        : 'No output received.'}
                    </span>
                  )}
                </div>
              )}
            </div>

            {/* Verification & Telemetry Badges */}
            {ver && (
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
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
                  <span className="badge badge-purple">{Number(ver.decode_tok_per_s).toFixed(2)} tok/s decode</span>
                )}
                {ver.wall_s != null && (
                  <span className="badge badge-gray">{Number(ver.wall_s).toFixed(2)}s wall</span>
                )}
              </div>
            )}

            {/* Honest Hosted Gateway vs Local E2E Privacy & Speed Callout */}
            <div
              className="card-flat"
              style={{
                display: 'flex',
                alignItems: 'flex-start',
                gap: 8,
                padding: '10px 12px',
                fontSize: '0.79rem',
                color: 'var(--ink-muted)',
                borderColor: 'rgba(139, 92, 246, 0.35)',
                background: 'rgba(139, 92, 246, 0.06)',
                lineHeight: 1.5,
              }}
            >
              <Terminal size={14} color="var(--purple)" style={{ marginTop: 2, flexShrink: 0 }} />
              <span>
                <strong style={{ color: 'var(--ink)' }}>Faster &amp; fully private locally:</strong>{' '}
                this web demo routes through <code className="mono">api.latent0.com</code>, adding
                WAN round-trips per layer (workers still see only secret shares). Running{' '}
                <code className="mono">latent0</code> locally gives you{' '}
                <strong style={{ color: 'var(--ink)' }}>true end-to-end privacy</strong> (prompts
                never leave your device) and{' '}
                <strong style={{ color: 'var(--ink)' }}>cuts out a tonne of networking wait</strong>{' '}
                — <Link to="/install" style={{ color: 'var(--purple)', fontWeight: 600 }}>Install &amp; Run Locally →</Link>
              </span>
            </div>

            {!isRunning && (
              <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
                <button type="button" className="btn btn-primary btn-sm" onClick={() => navigate('/')}>
                  <ArrowLeft size={14} /> Run Another Prompt
                </button>
                <Link to="/benchmark" className="btn btn-secondary btn-sm">
                  View Benchmarks
                </Link>
                <Link to="/security" className="btn btn-ghost btn-sm">
                  Security Model →
                </Link>
              </div>
            )}
          </div>

          {/* Right: While You Wait — How This Prompt Executes Across the Network */}
          <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
              <div>
                <div className="eyebrow" style={{ marginBottom: 2 }}>While You Wait</div>
                <h2 style={{ fontSize: '1.12rem', margin: 0, display: 'flex', alignItems: 'center', gap: 7 }}>
                  <Cpu size={17} color="var(--purple)" /> How This Runs Across the Network
                </h2>
              </div>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              {EXPLAINER_CARDS.map((card, idx) => {
                const active = idx === selectedExplainer;
                return (
                  <button
                    key={card.title}
                    type="button"
                    onClick={() => {
                      setSelectedExplainer(idx);
                      setManualExplainer(true);
                    }}
                    className="card-flat"
                    style={{
                      textAlign: 'left',
                      cursor: 'pointer',
                      padding: '11px 13px',
                      background: active ? 'var(--surface-tint)' : 'var(--surface)',
                      borderColor: active ? 'var(--purple)' : 'var(--border)',
                      transition: 'border-color 0.15s, background 0.15s',
                    }}
                  >
                    <div style={{ fontWeight: 700, fontSize: '0.88rem', color: active ? 'var(--purple)' : 'var(--ink)', marginBottom: active ? 5 : 0 }}>
                      {card.title}
                    </div>
                    {active && (
                      <div style={{ fontSize: '0.83rem', color: 'var(--ink-muted)', lineHeight: 1.55 }}>
                        {card.body}
                      </div>
                    )}
                  </button>
                );
              })}
            </div>

            <div style={{ paddingTop: 6, fontSize: '0.82rem', color: 'var(--ink-muted)', display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8 }}>
              <Link to="/try" style={{ color: 'var(--purple)', fontWeight: 600 }}>
                Inspect full trace &amp; fault recovery →
              </Link>
              <Link to="/worker-security" style={{ color: 'var(--ink-muted)', fontWeight: 600 }}>
                Before You Run a Worker →
              </Link>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}

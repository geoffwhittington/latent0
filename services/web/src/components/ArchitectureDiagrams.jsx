import React, { useEffect, useMemo, useRef, useState } from 'react';
import { geoNaturalEarth1, geoPath } from 'd3-geo';
import { feature } from 'topojson-client';
import countries110m from 'world-atlas/countries-110m.json';
import {
  ArrowLeftRight,
  ArrowRight,
  CheckCircle2,
  Cpu,
  Globe,
  Laptop,
  Monitor,
  Pause,
  Play,
  RotateCcw,
  Server,
  ShieldCheck,
  Shuffle,
  Sparkles,
} from 'lucide-react';

const MAP_W = 900;
const MAP_H = 380;

const STAGES = [
  {
    id: 1,
    key: 'request',
    label: '1. Request',
    durationMs: 2400,
    caption: 'Your app sends an AI request.',
  },
  {
    id: 2,
    key: 'schedule',
    label: '2. Schedule',
    durationMs: 2600,
    caption: 'Latent0 distributes the model across available computers.',
  },
  {
    id: 3,
    key: 'execute',
    label: '3. Execute',
    durationMs: 4500,
    caption: 'Protected computation runs across independent workers.',
  },
  {
    id: 4,
    key: 'verify',
    label: '4. Verify',
    durationMs: 2500,
    caption: 'Cryptographic checks verify the computation.',
  },
  {
    id: 5,
    key: 'response',
    label: '5. Response',
    durationMs: 2500,
    caption: 'Your app receives a verified response.',
  },
];

const PIECE_DEFS = [
  { id: 'A', title: 'Piece A', subtitle: 'Early layers' },
  { id: 'B', title: 'Piece B', subtitle: 'Middle layers' },
  { id: 'C', title: 'Piece C', subtitle: 'Final layers' },
];

const GLOBAL_WORKERS = {
  A: [
    { party: 1, label: 'Home PC', region: 'EU North', hw: 'desktop' },
    { party: 2, label: 'GPU Server', region: 'US East', hw: 'server' },
    { party: 3, label: 'Mac Studio', region: 'Asia East', hw: 'laptop' },
  ],
  B: [
    { party: 1, label: 'Datacenter Node', region: 'EU West', hw: 'server' },
    { party: 2, label: 'Home PC', region: 'EU Central', hw: 'desktop' },
    { party: 3, label: 'GPU Server', region: 'US East', hw: 'server' },
  ],
  C: [
    { party: 1, label: 'Mac Studio', region: 'EU West', hw: 'laptop' },
    { party: 2, label: 'Datacenter Node', region: 'Asia East', hw: 'server' },
    { party: 3, label: 'Home PC', region: 'EU North', hw: 'desktop' },
  ],
};

const EU_WORKERS = {
  A: [
    { party: 1, label: 'Home PC', region: 'EU North', hw: 'desktop' },
    { party: 2, label: 'GPU Server', region: 'EU Central', hw: 'server' },
    { party: 3, label: 'Mac Studio', region: 'EU West', hw: 'laptop' },
  ],
  B: [
    { party: 1, label: 'Datacenter Node', region: 'EU West', hw: 'server' },
    { party: 2, label: 'Home PC', region: 'EU Central', hw: 'desktop' },
    { party: 3, label: 'GPU Server', region: 'EU North', hw: 'server' },
  ],
  C: [
    { party: 1, label: 'Mac Studio', region: 'EU Central', hw: 'laptop' },
    { party: 2, label: 'Datacenter Node', region: 'EU North', hw: 'server' },
    { party: 3, label: 'Home PC', region: 'EU West', hw: 'desktop' },
  ],
};

const MAP_REGIONS = [
  { id: 'us', label: 'US East', coords: [-78, 39], eu: false },
  { id: 'eu-west', label: 'EU West', coords: [-2, 51], eu: true },
  { id: 'eu-central', label: 'EU Central', coords: [11, 50], eu: true },
  { id: 'eu-north', label: 'EU North', coords: [24, 60], eu: true },
  { id: 'asia', label: 'Asia East', coords: [137, 36], eu: false },
];

function HardwareIcon({ kind }) {
  if (kind === 'server') return <Server size={14} color="#7628f5" aria-hidden="true" />;
  if (kind === 'laptop') return <Laptop size={14} color="#7628f5" aria-hidden="true" />;
  return <Monitor size={14} color="#7628f5" aria-hidden="true" />;
}

export function SimpleFlowDiagram() {
  const containerRef = useRef(null);
  const [regionLimit, setRegionLimit] = useState('global');
  const [stageIndex, setStageIndex] = useState(0); // 0..4
  const [execPieceIdx, setExecPieceIdx] = useState(0); // 0..2 (A, B, C)
  const [inView, setInView] = useState(true);
  const [reducedMotion, setReducedMotion] = useState(false);
  const [playing, setPlaying] = useState(true);
  const [userPaused, setUserPaused] = useState(false);

  // Respect prefers-reduced-motion
  useEffect(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return;
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    const apply = () => {
      setReducedMotion(mq.matches);
      if (mq.matches) {
        setPlaying(false);
      }
    };
    apply();
    mq.addEventListener?.('change', apply);
    return () => mq.removeEventListener?.('change', apply);
  }, []);

  // Pause automatically when outside viewport
  useEffect(() => {
    const el = containerRef.current;
    if (!el || typeof IntersectionObserver === 'undefined') return;
    const obs = new IntersectionObserver(
      (entries) => {
        const visible = entries[0]?.isIntersecting ?? true;
        setInView(visible);
      },
      { threshold: 0.15 }
    );
    obs.observe(el);
    return () => obs.disconnect();
  }, []);

  // Auto-advance stages (~14.5s full cycle)
  useEffect(() => {
    if (!playing || !inView || reducedMotion) return;
    const current = STAGES[stageIndex];
    const timer = setTimeout(() => {
      setStageIndex((prev) => (prev + 1) % STAGES.length);
    }, current.durationMs);
    return () => clearTimeout(timer);
  }, [stageIndex, playing, inView, reducedMotion]);

  // Cycle active piece A -> B -> C during Stage 3 (Execution)
  useEffect(() => {
    if (stageIndex !== 2) {
      setExecPieceIdx(0);
      return;
    }
    if (!playing || !inView || reducedMotion) return;
    setExecPieceIdx(0);
    const t1 = setTimeout(() => setExecPieceIdx(1), 1500);
    const t2 = setTimeout(() => setExecPieceIdx(2), 3000);
    return () => {
      clearTimeout(t1);
      clearTimeout(t2);
    };
  }, [stageIndex, playing, inView, reducedMotion]);

  const { landPaths, regionPts } = useMemo(() => {
    const geo = feature(countries110m, countries110m.objects.countries);
    const filtered = {
      ...geo,
      features: geo.features.filter((f) => String(f.id) !== '010'),
    };
    const projection = geoNaturalEarth1().fitExtent(
      [
        [16, 16],
        [MAP_W - 16, MAP_H - 16],
      ],
      filtered
    );
    const pathGen = geoPath(projection);
    return {
      landPaths: filtered.features.map((f, idx) => ({
        id: f.id || idx,
        d: pathGen(f) || '',
      })),
      regionPts: MAP_REGIONS.map((r) => {
        const [x, y] = projection(r.coords);
        return { ...r, x, y };
      }),
    };
  }, []);

  const currentStage = STAGES[stageIndex];
  const workersByPiece = regionLimit === 'eu' ? EU_WORKERS : GLOBAL_WORKERS;
  const activeExecPiece = PIECE_DEFS[execPieceIdx]?.id || 'A';

  const handleTogglePlay = () => {
    setPlaying((p) => {
      const next = !p;
      setUserPaused(!next);
      return next;
    });
  };

  const handleReplay = () => {
    setStageIndex(0);
    setExecPieceIdx(0);
    setUserPaused(false);
    if (!reducedMotion) {
      setPlaying(true);
    }
  };

  const handleSelectStage = (idx) => {
    setStageIndex(idx);
    if (idx === 2) setExecPieceIdx(0);
  };

  const isScheduled = stageIndex >= 1;
  const isExecuting = stageIndex === 2;
  const isVerified = stageIndex >= 3;
  const isResponse = stageIndex === 4;

  return (
    <div ref={containerRef} className="exec-demo">
      <div className="exec-header">
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap', marginBottom: 8 }}>
            <span className="eyebrow" style={{ marginBottom: 0 }}>
              How Latent0 works
            </span>
            <span className="badge badge-gray">Illustrative network</span>
          </div>
          <h2 style={{ fontSize: '1.6rem', marginBottom: 6 }}>
            One AI model. Many computers.
          </h2>
          <p style={{ margin: 0, color: 'var(--ink-muted)', maxWidth: '62ch', fontSize: '0.95rem' }}>
            Latent0 brings independent computers together to run AI models through protected,
            verifiable computation.
          </p>
        </div>

        <div className="exec-controls">
          <div className="tabs" role="tablist" aria-label="Worker region placement">
            <button
              type="button"
              role="tab"
              aria-selected={regionLimit === 'global'}
              className={`tab-btn${regionLimit === 'global' ? ' active' : ''}`}
              onClick={() => setRegionLimit('global')}
            >
              <Globe size={13} style={{ verticalAlign: 'middle', marginRight: 5 }} />
              Global
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={regionLimit === 'eu'}
              className={`tab-btn${regionLimit === 'eu' ? ' active' : ''}`}
              onClick={() => setRegionLimit('eu')}
            >
              Europe-only
            </button>
          </div>

          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={handleTogglePlay}
            aria-label={playing && !userPaused ? 'Pause demonstration' : 'Play demonstration'}
          >
            {playing && !userPaused ? <Pause size={14} /> : <Play size={14} />}
            {playing && !userPaused ? 'Pause' : 'Play'}
          </button>

          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={handleReplay}
            aria-label="Replay demonstration"
          >
            <RotateCcw size={14} />
            Replay
          </button>
        </div>
      </div>

      <div className="exec-stage-panel">
        {/* Subtle low-contrast world map background (hidden on mobile) */}
        <div className="exec-map-backdrop" aria-hidden="true">
          <svg
            viewBox={`0 0 ${MAP_W} ${MAP_H}`}
            style={{ width: '100%', height: '100%', objectFit: 'cover' }}
          >
            <g fill="#dfd5f7" stroke="#f6f2ff" strokeWidth="0.6">
              {landPaths.map((c) => (
                <path key={c.id} d={c.d} />
              ))}
            </g>
            {regionPts.map((r) => {
              const eligible = regionLimit === 'global' || r.eu;
              const isAppRegion = r.id === 'us';
              return (
                <g key={r.id} opacity={eligible ? 0.9 : isAppRegion ? 0.65 : 0.2}>
                  <circle
                    cx={r.x}
                    cy={r.y}
                    r={eligible ? 5.5 : 4}
                    fill={eligible ? '#7628f5' : '#94a3b8'}
                  />
                  <text
                    x={r.x}
                    y={r.y + 15}
                    textAnchor="middle"
                    fontSize="10"
                    fontWeight="600"
                    fill="#5b586b"
                    fontFamily="Inter, sans-serif"
                  >
                    {r.label}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>

        <div className="exec-workspace">
          {/* Left column: Application & Client Orchestrator */}
          <div className="exec-client-col">
            <div
              className={`exec-app-card${stageIndex === 0 ? ' active' : ''}${
                isResponse ? ' done' : ''
              }`}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
                <span style={{ fontSize: '0.74rem', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.06em', color: '#7628f5' }}>
                  Application
                </span>
                <span className="badge badge-gray" style={{ fontSize: '0.7rem' }}>
                  {regionLimit === 'eu' ? 'App: US East' : 'Anywhere'}
                </span>
              </div>
              <div style={{ fontWeight: 700, fontSize: '1.02rem', marginTop: 6 }}>
                Your App
              </div>
              <div style={{ fontSize: '0.82rem', color: 'var(--ink-muted)', marginTop: 4 }}>
                {stageIndex === 0
                  ? 'Sending AI inference request…'
                  : isResponse
                  ? 'Verified response received.'
                  : 'Waiting for verified result'}
              </div>
              {isResponse && (
                <div className="badge badge-green" style={{ marginTop: 10 }}>
                  <CheckCircle2 size={13} /> Verified response
                </div>
              )}
            </div>

            <div style={{ display: 'flex', justifyContent: 'center' }}>
              <span className={`exec-flow-pill${isVerified ? ' verified' : ''}`}>
                {stageIndex === 0 && (
                  <>
                    <ArrowRight size={13} /> Sending request
                  </>
                )}
                {stageIndex === 1 && (
                  <>
                    <Shuffle size={13} /> Splitting into 3 pieces
                  </>
                )}
                {stageIndex === 2 && (
                  <>
                    <ArrowLeftRight size={13} /> Client ↔ Piece {activeExecPiece}
                  </>
                )}
                {stageIndex === 3 && (
                  <>
                    <ShieldCheck size={13} /> Checks passed
                  </>
                )}
                {stageIndex === 4 && (
                  <>
                    <CheckCircle2 size={13} /> Returning result
                  </>
                )}
              </span>
            </div>

            <div className={`exec-coord-box${stageIndex === 1 || stageIndex === 2 ? ' active' : ''}`}>
              <div style={{ fontSize: '0.72rem', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.06em', color: '#c4b5fd' }}>
                Orchestration
              </div>
              <div style={{ fontWeight: 700, fontSize: '0.96rem', marginTop: 4 }}>
                Latent0 Client &amp; Scheduler
              </div>
              <div style={{ fontSize: '0.78rem', color: '#d4d0e6', marginTop: 4, lineHeight: 1.45 }}>
                {regionLimit === 'eu'
                  ? 'Workers restricted to Europe-only independent operators.'
                  : 'Selects 3 independent operators per piece. Workers never talk directly.'}
              </div>
            </div>
          </div>

          {/* Right: 3x3 Execution Grid (3 Model Pieces x 3 Protected Parties = 9 Workers) */}
          <div className="exec-grid-shell">
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                flexWrap: 'wrap',
                gap: 8,
                marginBottom: 12,
              }}
            >
              <div style={{ fontSize: '0.84rem', fontWeight: 700, color: 'var(--ink)' }}>
                3 Model Pieces × 3 Protected Parties (9 Independent Workers)
              </div>
              <div style={{ fontSize: '0.76rem', color: 'var(--ink-muted)' }}>
                Each worker holds only its assigned piece
              </div>
            </div>

            <div className="exec-grid-cols">
              {PIECE_DEFS.map((piece) => {
                const pieceActive = isExecuting && activeExecPiece === piece.id;
                const pieceVerified =
                  isVerified ||
                  (isExecuting &&
                    PIECE_DEFS.findIndex((p) => p.id === activeExecPiece) >
                      PIECE_DEFS.findIndex((p) => p.id === piece.id));
                const workers = workersByPiece[piece.id];

                return (
                  <div
                    key={piece.id}
                    className={`exec-piece-col${pieceActive ? ' active' : ''}${
                      pieceVerified && !pieceActive ? ' verified' : ''
                    }`}
                  >
                    <div className="exec-piece-head">
                      <div>
                        <div style={{ fontWeight: 700, fontSize: '0.9rem', color: 'var(--ink)' }}>
                          {piece.title}
                        </div>
                        <div style={{ fontSize: '0.72rem', color: 'var(--ink-muted)' }}>
                          {piece.subtitle}
                        </div>
                      </div>
                      {pieceActive ? (
                        <span className="badge badge-purple" style={{ fontSize: '0.7rem' }}>
                          Active
                        </span>
                      ) : pieceVerified ? (
                        <span className="badge badge-green" style={{ fontSize: '0.7rem' }}>
                          <ShieldCheck size={12} /> Verified
                        </span>
                      ) : (
                        <span className="badge badge-gray" style={{ fontSize: '0.7rem' }}>
                          {isScheduled ? 'Ready' : 'Idle'}
                        </span>
                      )}
                    </div>

                    {workers.map((w) => (
                      <div
                        key={`${piece.id}-${w.party}`}
                        className={`exec-worker-card${isScheduled ? ' scheduled' : ''}${
                          pieceActive ? ' active' : ''
                        }${pieceVerified ? ' verified' : ''}`}
                      >
                        <div className="exec-worker-top">
                          <span className="exec-worker-name">
                            <HardwareIcon kind={w.hw} />
                            <span>{w.label}</span>
                          </span>
                          <span
                            style={{
                              fontSize: '0.68rem',
                              fontWeight: 700,
                              color: pieceVerified
                                ? '#047857'
                                : pieceActive
                                ? '#7628f5'
                                : 'var(--ink-muted)',
                            }}
                          >
                            Party {w.party}
                          </span>
                        </div>
                        <div className="exec-worker-meta">
                          <span>{w.region}</span>
                          <span>
                            {piece.title} · Share {w.party}
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </div>

      {/* Bottom: Stage caption & interactive 5-step timeline */}
      <div className="exec-timeline">
        <div className="exec-caption-row">
          <div style={{ fontWeight: 700, fontSize: '0.98rem', color: 'var(--ink)' }}>
            {currentStage.caption}
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
            <span className="badge badge-purple">No machine holds the full model</span>
            <span className="badge badge-gray">Client-orchestrated &amp; verified</span>
          </div>
        </div>

        <div className="exec-steps-bar" role="tablist" aria-label="Demonstration stages">
          {STAGES.map((st, idx) => {
            const isCurrent = idx === stageIndex;
            const isPassed = idx < stageIndex;
            return (
              <button
                key={st.id}
                type="button"
                role="tab"
                aria-selected={isCurrent}
                className={`exec-step-btn${isCurrent ? ' active' : isPassed ? ' passed' : ''}`}
                onClick={() => handleSelectStage(idx)}
              >
                {st.label}
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}

const TECH_PIECES = [
  { id: 'A', label: 'Piece A', range: 'Layers 0–13' },
  { id: 'B', label: 'Piece B', range: 'Layers 14–26' },
  { id: 'C', label: 'Piece C', range: 'Layers 27–head' },
];

const PARTIES = [1, 2, 3];

export function TechnicalArchitectureDiagram() {
  const [activePiece, setActivePiece] = useState('A');

  return (
    <div id="architecture" className="diagram-card">
      <div
        style={{
          display: 'flex',
          alignItems: 'flex-start',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
          gap: 14,
        }}
      >
        <div>
          <div className="eyebrow" style={{ marginBottom: 6 }}>
            Technical architecture
          </div>
          <h2 style={{ fontSize: '1.4rem', marginBottom: 6 }}>
            Sharded Shamir execution &amp; client orchestration
          </h2>
          <p style={{ margin: 0, color: 'var(--ink-muted)', maxWidth: '64ch', fontSize: '0.92rem' }}>
            Models are partitioned by layer range across pieces. Workers never communicate with
            each other — the client drives each piece round and verifies every linear map.
          </p>
        </div>

        <div className="tabs" role="tablist" aria-label="Select active layer piece">
          {TECH_PIECES.map((p) => (
            <button
              key={p.id}
              type="button"
              className={`tab-btn${activePiece === p.id ? ' active' : ''}`}
              onClick={() => setActivePiece(p.id)}
            >
              {p.label} ({p.range})
            </button>
          ))}
        </div>
      </div>

      <div className="grid-3" style={{ gap: 12, marginTop: 18 }}>
        {TECH_PIECES.map((p) => (
          <div
            key={p.id}
            className="card-flat"
            style={{
              padding: 14,
              borderColor: activePiece === p.id ? 'var(--purple-bright)' : 'var(--border)',
              background: activePiece === p.id ? 'var(--surface-tint)' : 'var(--surface-soft)',
            }}
          >
            <div style={{ fontWeight: 700, fontSize: '0.94rem', color: 'var(--ink)' }}>
              {p.label} = {p.range}
            </div>
            <div style={{ fontSize: '0.8rem', color: 'var(--ink-muted)', marginTop: 2 }}>
              {activePiece === p.id
                ? 'Active step: only these 3 workers compute this round'
                : 'Inactive during this layer range'}
            </div>
          </div>
        ))}
      </div>

      <div className="diagram-flow" style={{ marginTop: 18 }}>
        <div className="diagram-client-box">
          <div style={{ fontSize: '0.75rem', textTransform: 'uppercase', letterSpacing: '0.07em', color: '#c4b5fd', fontWeight: 700 }}>
            Orchestrator
          </div>
          <div style={{ fontWeight: 700, fontSize: '1.02rem', marginTop: 4 }}>
            Client / Gateway
          </div>
          <div style={{ fontSize: '0.8rem', color: '#d4d0e6', marginTop: 6 }}>
            Holds Shamir shares, executes non-linearities &amp; runs Freivalds checks
          </div>
        </div>

        <div className="diagram-arrow" aria-hidden="true">
          <span>→</span>
        </div>

        <div className="diagram-parties-stack">
          {PARTIES.map((party) => (
            <div key={party} className="diagram-party-row">
              <div className="diagram-party-label">
                Party {party}
                <div style={{ fontSize: '0.72rem', fontWeight: 500, color: 'var(--ink-subtle)' }}>
                  Isolated domain
                </div>
              </div>
              <div className="diagram-pieces-row">
                {TECH_PIECES.map((piece) => {
                  const isActive = activePiece === piece.id;
                  return (
                    <button
                      key={piece.id}
                      type="button"
                      onClick={() => setActivePiece(piece.id)}
                      className={`diagram-piece${isActive ? ' active' : ''}`}
                      style={{ cursor: 'pointer' }}
                    >
                      <span className="mono">
                        {piece.id}
                        {party}
                      </span>
                      <div style={{ fontSize: '0.72rem', fontWeight: 500, marginTop: 2 }}>
                        {piece.range}
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          ))}
        </div>

        <div className="diagram-arrow" aria-hidden="true">
          <span>→</span>
        </div>

        <div className="diagram-verify-box">
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontWeight: 700, fontSize: '0.9rem' }}>
            <CheckCircle2 size={17} />
            Per-Step Checks
          </div>
          <ul style={{ margin: '8px 0 0', paddingLeft: 16, fontSize: '0.78rem', lineHeight: 1.5 }}>
            <li>Freivalds proof</li>
            <li>Signed receipt</li>
            <li>Spare failover</li>
          </ul>
        </div>
      </div>

      <div className="grid-4" style={{ gap: 12, marginTop: 18 }}>
        <div className="card-flat" style={{ padding: 14 }}>
          <div style={{ fontWeight: 700, fontSize: '0.88rem', display: 'flex', alignItems: 'center', gap: 6 }}>
            <Shuffle size={15} color="var(--purple)" /> No worker-to-worker links
          </div>
          <p style={{ margin: '6px 0 0', fontSize: '0.8rem', color: 'var(--ink-muted)' }}>
            Workers only talk to the client/orchestrator, never directly to each other.
          </p>
        </div>
        <div className="card-flat" style={{ padding: 14 }}>
          <div style={{ fontWeight: 700, fontSize: '0.88rem', display: 'flex', alignItems: 'center', gap: 6 }}>
            <ShieldCheck size={15} color="var(--purple)" /> Operator isolation
          </div>
          <p style={{ margin: '6px 0 0', fontSize: '0.8rem', color: 'var(--ink-muted)' }}>
            Scheduler enforces pairwise-distinct operators for every quorum.
          </p>
        </div>
        <div className="card-flat" style={{ padding: 14 }}>
          <div style={{ fontWeight: 700, fontSize: '0.88rem', display: 'flex', alignItems: 'center', gap: 6 }}>
            <Cpu size={15} color="var(--purple)" /> Warm shard reuse
          </div>
          <p style={{ margin: '6px 0 0', fontSize: '0.8rem', color: 'var(--ink-muted)' }}>
            Scheduler prefers workers with warm shard digests already cached in RAM.
          </p>
        </div>
        <div className="card-flat" style={{ padding: 14 }}>
          <div style={{ fontWeight: 700, fontSize: '0.88rem', display: 'flex', alignItems: 'center', gap: 6 }}>
            <Sparkles size={15} color="var(--purple)" /> Spare failover
          </div>
          <p style={{ margin: '6px 0 0', fontSize: '0.8rem', color: 'var(--ink-muted)' }}>
            Failed or cheating workers are replaced from spare capacity automatically.
          </p>
        </div>
      </div>
    </div>
  );
}

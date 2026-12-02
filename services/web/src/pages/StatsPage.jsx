import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Activity,
  Check,
  CheckCircle2,
  Copy,
  Cpu,
  Download,
  HardDrive,
  Layers,
  Monitor,
  RefreshCw,
  Server,
  Shield,
  Sparkles,
  Users,
  Zap,
} from 'lucide-react';
import ResidencyPlannerCard from '../components/ResidencyPlannerCard';
import PublicPromptTester from '../components/PublicPromptTester';
import { RELEASES } from '../data/releases';
import {
  getNetworkHistory,
  getNetworkMetrics,
  getNetworkSummary,
  getNetworkWorkers,
  getPublicStats,
  networkStreamUrl,
} from '../utils/api';

/**
 * Public Network Stats page (/stats) — Section 18.
 *
 * STRICT PRIVACY INVARIANT:
 * Displays ONLY anonymous worker status blocks (available, busy, other) with an accessible
 * legend and safe network-wide aggregate metrics (including summed hardware capacity).
 * NEVER renders worker names, worker IDs, slot IDs, per-worker hardware specs, model caches,
 * workload tooltips, hover inspectors, per-worker transitions, or fabricated preview data.
 */

const RANGES = ['1h', '24h', '7d', '30d'];
const FALLBACK_NODE_GOAL = 4;
const FALLBACK_REF_NODE_RAM = 8 * 2 ** 30;

const BLOCK_STATES = [
  { key: 'available', label: 'Available', color: '#10b981' },
  { key: 'busy', label: 'Busy', color: '#7c3aed' },
  { key: 'other', label: 'Other', color: '#94a3b8' },
];

function fmtInt(n) {
  return n == null ? '—' : Number(n).toLocaleString();
}

function fmtRate(n) {
  if (n == null || Number.isNaN(Number(n))) return '0.00';
  const v = Number(n);
  return v >= 100 ? v.toFixed(1) : v.toFixed(2);
}

function fmtBytes(bytes) {
  if (bytes == null || Number.isNaN(Number(bytes)) || Number(bytes) <= 0) return '0 GiB';
  const b = Number(bytes);
  const tib = b / 2 ** 40;
  if (tib >= 1) return `${tib >= 10 ? tib.toFixed(1) : tib.toFixed(2)} TiB`;
  const gib = b / 2 ** 30;
  if (gib >= 1) return `${gib >= 100 ? gib.toFixed(0) : gib >= 10 ? gib.toFixed(1) : gib.toFixed(2)} GiB`;
  const mib = b / 2 ** 20;
  return `${mib >= 10 ? mib.toFixed(0) : mib.toFixed(1)} MiB`;
}

function detectPlatformDownload() {
  if (typeof navigator === 'undefined') {
    return { label: `Download CLI (${RELEASES.tag})`, href: RELEASES.cli.linuxX64.url, isDirect: true };
  }
  const ua = `${navigator.userAgent || ''} ${navigator.platform || ''}`.toLowerCase();
  if (ua.includes('win')) {
    return { label: `Download for Windows (${RELEASES.tag})`, href: RELEASES.cli.windowsX64.url, isDirect: true };
  }
  if (ua.includes('mac') || ua.includes('darwin')) {
    return { label: `Download for macOS (${RELEASES.tag})`, href: '/cli', isDirect: false };
  }
  if (ua.includes('aarch64') || ua.includes('arm64')) {
    return { label: `Download CLI ARM64 (${RELEASES.tag})`, href: RELEASES.cli.linuxArm64.url, isDirect: true };
  }
  return { label: `Download CLI (${RELEASES.tag})`, href: RELEASES.cli.linuxX64.url, isDirect: true };
}

function Metric({ icon: Icon, label, value, note }) {
  return (
    <div className="card-flat" style={{ display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, color: 'var(--ink-muted)' }}>
        <Icon size={16} color="var(--purple)" />
        <span style={{ fontSize: '0.84rem', fontWeight: 600, letterSpacing: '0.01em' }}>{label}</span>
      </div>
      <div style={{ fontSize: '1.65rem', fontWeight: 800, fontFamily: 'Sora', marginTop: 10, lineHeight: 1.15 }}>
        {value}
      </div>
      {note && <div style={{ fontSize: '0.8rem', color: 'var(--ink-muted)', marginTop: 6 }}>{note}</div>}
    </div>
  );
}

function formatSeriesValue(field, value, withUnit = false) {
  const v = Number(value) || 0;
  if (field === 'tokens_per_s') {
    const num = v >= 100 ? v.toFixed(1) : v >= 10 ? v.toFixed(1) : v.toFixed(2);
    return withUnit ? `${num} tok/s` : num;
  }
  const intStr = Math.round(v).toLocaleString();
  if (!withUnit) return intStr;
  if (field === 'workers') return `${intStr} ${Math.round(v) === 1 ? 'node' : 'nodes'}`;
  if (field === 'sessions') return `${intStr} active`;
  return intStr;
}

function formatChartTime(ts, range) {
  const ms = ts > 1e12 ? ts : ts * 1000;
  const d = new Date(ms);
  if (Number.isNaN(d.getTime())) return '';
  if (range === '7d' || range === '30d') {
    return d.toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
  }
  return d.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit', hour12: false });
}

function formatTooltipTime(ts) {
  const ms = ts > 1e12 ? ts : ts * 1000;
  const d = new Date(ms);
  if (Number.isNaN(d.getTime())) return '';
  return d.toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
  });
}

function LineChart({ points, field, range, label }) {
  const [hoverIdx, setHoverIdx] = useState(null);
  const width = 760;
  const height = 240;
  const padLeft = 58;
  const padRight = 24;
  const padTop = 22;
  const padBottom = 34;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;
  const vals = points.map((p) => (typeof p[field] === 'number' ? p[field] : 0));

  if (points.length < 2) {
    return (
      <div style={{ padding: '40px 0', textAlign: 'center', color: 'var(--ink-muted)' }}>
        Not enough recorded telemetry yet for this range.
      </div>
    );
  }

  const isIntSeries = field !== 'tokens_per_s';
  const rawMax = Math.max(0, ...vals);
  const rawMin = Math.min(...vals);
  const latestVal = vals[vals.length - 1];
  const avgVal = vals.reduce((a, b) => a + b, 0) / vals.length;

  let maxVal;
  if (isIntSeries) {
    // Round up to a clean multiple of 3 so 4 Y-axis ticks (0, 1/3, 2/3, max) are exact integers
    const base = Math.max(3, Math.ceil(rawMax * 1.15));
    maxVal = Math.ceil(base / 3) * 3;
  } else {
    maxVal = rawMax <= 0 ? 1 : rawMax * 1.15;
  }

  const t0 = points[0].t;
  const t1 = points[points.length - 1].t;
  const coords = points.map((p, i) => ({
    x: padLeft + ((p.t - t0) / Math.max(1, t1 - t0)) * plotW,
    y: padTop + plotH - (vals[i] / maxVal) * plotH,
    v: vals[i],
    t: p.t,
  }));

  const line = coords.map((c, i) => `${i === 0 ? 'M' : 'L'} ${c.x.toFixed(1)} ${c.y.toFixed(1)}`).join(' ');
  const area = `${line} L ${coords[coords.length - 1].x.toFixed(1)} ${padTop + plotH} L ${coords[0].x.toFixed(1)} ${padTop + plotH} Z`;

  const yTicks = [0, 1 / 3, 2 / 3, 1].map((frac) => ({
    val: maxVal * frac,
    y: padTop + plotH - frac * plotH,
  }));

  const xTickIndices = [
    0,
    Math.floor((points.length - 1) * 0.25),
    Math.floor((points.length - 1) * 0.5),
    Math.floor((points.length - 1) * 0.75),
    points.length - 1,
  ].filter((v, i, arr) => arr.indexOf(v) === i);

  const activeIdx = hoverIdx != null && hoverIdx >= 0 && hoverIdx < coords.length ? hoverIdx : null;
  const activePt = activeIdx != null ? coords[activeIdx] : coords[coords.length - 1];

  const handleMouseMove = (e) => {
    const svg = e.currentTarget;
    const rect = svg.getBoundingClientRect();
    if (!rect.width) return;
    const relX = ((e.clientX - rect.left) / rect.width) * width;
    let best = 0;
    let bestDist = Infinity;
    for (let i = 0; i < coords.length; i += 1) {
      const d = Math.abs(coords[i].x - relX);
      if (d < bestDist) {
        bestDist = d;
        best = i;
      }
    }
    setHoverIdx(best);
  };

  return (
    <div>
      {/* Numeric summary strip */}
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 12,
          marginBottom: 10,
          padding: '8px 12px',
          borderRadius: 10,
          background: 'var(--surface-soft)',
          border: '1px solid var(--border)',
          fontSize: '0.82rem',
        }}
      >
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 16, alignItems: 'center' }}>
          <span>
            <span style={{ color: 'var(--ink-muted)' }}>{activeIdx != null ? 'Point: ' : 'Latest: '}</span>
            <strong className="mono" style={{ color: 'var(--purple)', fontSize: '0.92rem' }}>
              {formatSeriesValue(field, activePt.v, true)}
            </strong>
            {activeIdx != null && (
              <span className="mono" style={{ color: 'var(--ink-subtle)', marginLeft: 6, fontSize: '0.75rem' }}>
                ({formatTooltipTime(activePt.t)})
              </span>
            )}
          </span>
          <span>
            <span style={{ color: 'var(--ink-muted)' }}>Peak: </span>
            <strong className="mono">{formatSeriesValue(field, rawMax, true)}</strong>
          </span>
          <span>
            <span style={{ color: 'var(--ink-muted)' }}>Avg: </span>
            <strong className="mono">{formatSeriesValue(field, avgVal, true)}</strong>
          </span>
          <span>
            <span style={{ color: 'var(--ink-muted)' }}>Min: </span>
            <strong className="mono">{formatSeriesValue(field, rawMin, true)}</strong>
          </span>
        </div>
        <span style={{ fontSize: '0.74rem', color: 'var(--ink-subtle)' }}>
          Hover chart for exact point values
        </span>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{ width: '100%', height: 'auto', display: 'block', cursor: 'crosshair' }}
        role="img"
        aria-label={label}
        onMouseMove={handleMouseMove}
        onMouseLeave={() => setHoverIdx(null)}
      >
        {/* Horizontal Y-axis gridlines and numeric tick labels */}
        {yTicks.map((tick, idx) => (
          <g key={idx}>
            <line
              x1={padLeft}
              y1={tick.y}
              x2={width - padRight}
              y2={tick.y}
              stroke="var(--border)"
              strokeDasharray={idx === 0 ? undefined : '3 4'}
              strokeWidth="1"
            />
            <text
              x={padLeft - 8}
              y={tick.y + 4}
              textAnchor="end"
              fontSize="11"
              fill="var(--ink-muted)"
              fontFamily="JetBrains Mono, ui-monospace, monospace"
            >
              {formatSeriesValue(field, tick.val, false)}
            </text>
          </g>
        ))}

        {/* X-axis time tick labels */}
        {xTickIndices.map((idx, pos) => {
          const c = coords[idx];
          const anchor = pos === 0 ? 'start' : pos === xTickIndices.length - 1 ? 'end' : 'middle';
          return (
            <text
              key={idx}
              x={c.x}
              y={height - 10}
              textAnchor={anchor}
              fontSize="11"
              fill="var(--ink-muted)"
              fontFamily="JetBrains Mono, ui-monospace, monospace"
            >
              {formatChartTime(c.t, range)}
            </text>
          );
        })}

        {/* Area fill & line */}
        <path d={area} fill="rgba(124, 58, 237, 0.10)" />
        <path d={line} fill="none" stroke="var(--purple)" strokeWidth="2.5" strokeLinejoin="round" />

        {/* Hover crosshair or latest-point marker */}
        {activeIdx != null && (
          <line
            x1={activePt.x}
            y1={padTop}
            x2={activePt.x}
            y2={padTop + plotH}
            stroke="var(--purple)"
            strokeOpacity="0.35"
            strokeDasharray="3 3"
            strokeWidth="1.2"
          />
        )}
        <circle
          cx={activePt.x}
          cy={activePt.y}
          r={activeIdx != null ? 5 : 4}
          fill="var(--purple)"
          stroke="var(--surface)"
          strokeWidth="2"
        />

        {/* Value callout right next to the active / latest point */}
        {(() => {
          const text = formatSeriesValue(field, activePt.v, true);
          const nearRight = activePt.x > width - 130;
          const labelX = nearRight ? activePt.x - 10 : activePt.x + 10;
          const labelY = Math.max(padTop + 12, activePt.y - 8);
          return (
            <text
              x={labelX}
              y={labelY}
              textAnchor={nearRight ? 'end' : 'start'}
              fontSize="11.5"
              fontWeight="700"
              fill="var(--purple)"
              fontFamily="JetBrains Mono, ui-monospace, monospace"
            >
              {text}
            </text>
          );
        })()}
      </svg>
    </div>
  );
}

export default function StatsPage() {
  const [pubStats, setPubStats] = useState(null);
  const [summary, setSummary] = useState(null);
  const [blocksSnap, setBlocksSnap] = useState(null);
  const [metricsSnap, setMetricsSnap] = useState(null);
  const [range, setRange] = useState('24h');
  const [series, setSeries] = useState('tokens_per_s');
  const [history, setHistory] = useState(null);
  const [live, setLive] = useState(false);
  const [stale, setStale] = useState(false);
  const [lastUpdatedAt, setLastUpdatedAt] = useState(null);
  const [error, setError] = useState('');
  const [copiedCmd, setCopiedCmd] = useState(false);
  const pollRef = useRef(null);
  const pubRefreshTimerRef = useRef(null);

  const platformDl = useMemo(() => detectPlatformDownload(), []);
  const contributeCmd = `curl -fsSL ${RELEASES.installCliScript} | sh && latent0 contribute --public`;

  const copyContributeCmd = () => {
    if (typeof navigator !== 'undefined' && navigator.clipboard) {
      navigator.clipboard.writeText(contributeCmd).catch(() => {});
      setCopiedCmd(true);
      setTimeout(() => setCopiedCmd(false), 1800);
    }
  };

  const refreshPubStats = async () => {
    try {
      const pub = await getPublicStats();
      if (pub) setPubStats(pub);
    } catch {
      /* ignore transient */
    }
  };

  const schedulePubRefresh = () => {
    if (pubRefreshTimerRef.current) return;
    pubRefreshTimerRef.current = setTimeout(() => {
      pubRefreshTimerRef.current = null;
      refreshPubStats();
    }, 300);
  };

  const refresh = async () => {
    try {
      const [pub, sum, blk, met] = await Promise.all([
        getPublicStats().catch(() => null),
        getNetworkSummary().catch(() => null),
        getNetworkWorkers().catch(() => null),
        getNetworkMetrics().catch(() => null),
      ]);
      if (pub) setPubStats(pub);
      if (sum) {
        setSummary(sum);
        setStale(Boolean(sum.stale));
      }
      if (blk) setBlocksSnap(blk);
      if (met) setMetricsSnap(met);
      if (!pub && !sum && !blk) {
        setError('Network telemetry is currently unavailable.');
      } else {
        setError('');
        setLastUpdatedAt(Date.now());
      }
    } catch (err) {
      setError(err.message);
    }
  };

  useEffect(() => {
    refresh();
    let es;
    const startPolling = () => {
      if (!pollRef.current) pollRef.current = setInterval(refresh, 2500);
    };
    const stopPolling = () => {
      if (pollRef.current) {
        clearInterval(pollRef.current);
        pollRef.current = null;
      }
    };
    if (typeof EventSource !== 'undefined') {
      es = new EventSource(networkStreamUrl());
      es.addEventListener('summary', (ev) => {
        try {
          const data = JSON.parse(ev.data);
          setSummary(data);
          setStale(Boolean(data.stale));
          setLive(true);
          setError('');
          setLastUpdatedAt(Date.now());
          stopPolling();
          schedulePubRefresh();
        } catch {
          /* ignore */
        }
      });
      es.addEventListener('workers', (ev) => {
        try {
          setBlocksSnap(JSON.parse(ev.data));
          setLive(true);
          setError('');
          setLastUpdatedAt(Date.now());
          stopPolling();
          schedulePubRefresh();
        } catch {
          /* ignore */
        }
      });
      es.addEventListener('metrics', (ev) => {
        try {
          setMetricsSnap(JSON.parse(ev.data));
          setLive(true);
          setError('');
          setLastUpdatedAt(Date.now());
          stopPolling();
        } catch {
          /* ignore */
        }
      });
      es.onerror = () => {
        setLive(false);
        startPolling();
      };
    } else {
      startPolling();
    }
    return () => {
      if (es) es.close();
      stopPolling();
      if (pubRefreshTimerRef.current) clearTimeout(pubRefreshTimerRef.current);
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    getNetworkHistory(range, 'all')
      .then((h) => !cancelled && setHistory(h))
      .catch(() => !cancelled && setHistory({ points: [] }));
    return () => {
      cancelled = true;
    };
  }, [range]);

  // Anonymous worker blocks strictly containing only `{ key, state }`
  const blocks = useMemo(() => {
    if (Array.isArray(blocksSnap?.blocks)) return blocksSnap.blocks;
    if (Array.isArray(pubStats?.blocks) && pubStats.blocks.length > 0) return pubStats.blocks;
    return [];
  }, [pubStats, blocksSnap]);

  const availableCount =
    summary?.workers?.available ??
    blocksSnap?.counts?.available ??
    pubStats?.available_workers ??
    blocks.filter((b) => b.state === 'available').length;
  const busyCount =
    summary?.workers?.busy ??
    blocksSnap?.counts?.busy ??
    pubStats?.busy_workers ??
    blocks.filter((b) => b.state === 'busy').length;
  const totalCount =
    summary?.workers?.connected ??
    blocksSnap?.total ??
    pubStats?.total_workers ??
    blocks.length;
  const otherCount =
    blocksSnap?.counts?.other ??
    pubStats?.other_workers ??
    Math.max(0, totalCount - availableCount - busyCount);

  const warmGoal = summary?.warm_goal || null;
  const targetNodes = warmGoal?.target_nodes ?? summary?.workers?.community_goal ?? FALLBACK_NODE_GOAL;
  const refNodeRam = warmGoal?.ref_node_ram_bytes ?? FALLBACK_REF_NODE_RAM;
  const warmGoalShares = warmGoal?.shares ?? 4;
  const totalWarmRam = warmGoal?.total_warm_ram_bytes ?? 0;
  const totalWeightBytes = warmGoal?.total_weight_bytes ?? 0;
  const warmGoalStatus = warmGoal?.status || 'building';
  const capacityReached = Boolean(warmGoal?.capacity_reached);
  const allModelsWarm = Boolean(warmGoal?.all_models_warm);
  const warmReplicasPossible = warmGoal?.warm_replicas_possible ?? 0;
  const nextTierReplicas = warmGoal?.next_tier_replicas ?? 2;
  const nextTierRam = warmGoal?.next_tier_ram_bytes ?? totalWarmRam * 2;
  const nextTierNodes = warmGoal?.next_tier_nodes ?? targetNodes * 2;
  const spareRam = warmGoal?.spare_ram_bytes ?? 0;
  const frontierHeadroomLabel = warmGoal?.frontier_headroom_label || '';
  const warmGoalModels = Array.isArray(warmGoal?.models) ? warmGoal.models : [];

  const activeRequests = summary?.sessions_active ?? summary?.activity?.sessions_active ?? pubStats?.active_requests ?? 0;
  const cumulativeCompletedRequests =
    summary?.cumulative?.completed_requests ??
    pubStats?.completed_requests ??
    summary?.last_hour?.tasks_verified ??
    0;
  const cumulativeInputTokens =
    summary?.cumulative?.input_tokens ??
    metricsSnap?.total?.input_tokens_24h ??
    0;
  const cumulativeOutputTokens =
    summary?.cumulative?.output_tokens ??
    summary?.cumulative?.tokens_generated ??
    metricsSnap?.total?.output_tokens_24h ??
    summary?.last_hour?.tokens_verified ??
    0;
  const cumulativeTotalTokens =
    summary?.cumulative?.total_tokens ?? (cumulativeInputTokens + cumulativeOutputTokens);

  const registeredModels =
    warmGoal?.registered_models ??
    summary?.models?.registered ??
    summary?.models?.offered ??
    (Array.isArray(pubStats?.available_models) ? pubStats.available_models.length : 0);
  const readyModels = warmGoal?.ready_models ?? summary?.models?.ready ?? 0;
  const warmModels = warmGoal?.warm_models ?? summary?.models?.warm ?? 0;

  const tps = metricsSnap?.total?.tokens_per_s ?? pubStats?.tokens_per_second ?? 0;

  const totalCores = summary?.capacity?.cpu_threads_advertised ?? pubStats?.hardware?.cores ?? 0;
  const availCores = summary?.capacity?.cpu_threads_available;
  const totalMem = summary?.capacity?.memory_bytes_advertised ?? pubStats?.hardware?.memory_bytes ?? 0;
  const availMem = summary?.capacity?.memory_bytes_available;
  const totalGpus = summary?.capacity?.gpus_connected ?? pubStats?.hardware?.gpus ?? 0;
  const totalVram = summary?.capacity?.vram_bytes_advertised ?? pubStats?.hardware?.vram_bytes ?? 0;
  const unifiedGpus = summary?.capacity?.unified_gpus_connected ?? pubStats?.hardware?.unified_gpus ?? 0;
  const totalDisk = summary?.capacity?.disk_bytes_advertised ?? pubStats?.hardware?.disk_bytes ?? 0;

  const authAccounts =
    summary?.lightweight_client?.authenticated_operator_accounts ??
    summary?.lightweight_client?.independent_operators ??
    0;
  const anonWorkers = summary?.lightweight_client?.anonymous_workers ?? 0;

  // Dynamic progress: tracks RAM coverage toward 1x full-catalog warm residency while building,
  // then automatically advances to the next parallel-replica tier (2x, 3x, 5x, 10x...) once reached.
  const ramPct = totalWarmRam > 0 ? Math.min(100, Math.round((totalMem / totalWarmRam) * 100)) : 0;
  const nextTierPct = nextTierRam > 0 ? Math.min(100, Math.round((totalMem / nextTierRam) * 100)) : 100;
  const activeGoalPct = capacityReached ? nextTierPct : ramPct;
  const nodesRemaining = Math.max(0, targetNodes - totalCount);
  const ramRemaining = Math.max(0, totalWarmRam - totalMem);
  const shortModelName = (id) => String(id || '').split('/').pop().replace(/-Instruct$/i, '');

  return (
    <section className="section">
      <div className="container">
        {/* Page Header + Compact Warm Fleet Goal Side-by-Side */}
        <div className="stats-top-grid" style={{ marginBottom: 22 }}>
          <div style={{ display: 'flex', flexDirection: 'column', justifyContent: 'space-between', gap: 12 }}>
            <div>
              <div className="eyebrow">Public network telemetry</div>
              <h1 className="hero-title" style={{ marginBottom: 6 }}>Public Network</h1>
              <p className="lead" style={{ marginBottom: 0, maxWidth: 520, fontSize: '0.96rem' }}>
                Live aggregate throughput, hardware capacity, model readiness, and anonymous node availability.
              </p>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
              <span
                className={`badge ${!error && !stale ? 'badge-green' : 'badge-amber'}`}
                title={lastUpdatedAt ? `Last update: ${new Date(lastUpdatedAt).toLocaleTimeString()}` : ''}
              >
                <span className="live-dot" style={{ background: !error && !stale ? 'var(--mint)' : 'var(--amber)' }} />
                {error ? 'Unavailable' : stale ? 'Stale' : live ? 'Live stream' : 'Polling'}
              </span>
              <button type="button" className="btn btn-secondary btn-sm" onClick={refresh}>
                <RefreshCw size={14} /> Refresh
              </button>
              <Link to="/models" className="btn btn-ghost btn-sm">
                Models →
              </Link>
              {platformDl.isDirect ? (
                <a href={platformDl.href} className="btn btn-primary btn-sm">
                  <Download size={14} /> {platformDl.label}
                </a>
              ) : (
                <Link to={platformDl.href} className="btn btn-primary btn-sm">
                  <Download size={14} /> {platformDl.label}
                </Link>
              )}
            </div>
          </div>

          {/* Compact Warm Fleet Goal card up top next to Public Network */}
          <div
            className="card"
            style={{
              padding: '14px 16px',
              background: capacityReached
                ? 'linear-gradient(135deg, rgba(16, 185, 129, 0.1) 0%, rgba(124, 58, 237, 0.06) 100%)'
                : 'linear-gradient(135deg, rgba(124, 58, 237, 0.07) 0%, rgba(16, 185, 129, 0.05) 100%)',
              borderColor: capacityReached ? 'rgba(16, 185, 129, 0.4)' : 'rgba(124, 58, 237, 0.26)',
              display: 'flex',
              flexDirection: 'column',
              gap: 9,
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap' }}>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: '0.72rem', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.06em', color: capacityReached ? '#059669' : 'var(--purple)' }}>
                <Sparkles size={13} />
                {capacityReached
                  ? `Warm Fleet · ${fmtInt(Math.max(1, warmReplicasPossible))}× Capacity`
                  : `Warm Fleet Goal · ${fmtInt(registeredModels)} Models`}
              </span>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                style={{ padding: '2px 7px', fontSize: '0.74rem' }}
                onClick={copyContributeCmd}
                title={contributeCmd}
              >
                {copiedCmd ? <Check size={12} color="var(--mint)" /> : <Copy size={12} />}
                {copiedCmd ? 'Copied CLI' : 'Copy CLI'}
              </button>
            </div>

            <div style={{ display: 'flex', alignItems: 'baseline', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap' }}>
              <strong className="mono" style={{ fontSize: '0.98rem' }}>
                {fmtInt(totalCount)} / {fmtInt(capacityReached ? nextTierNodes : targetNodes)} nodes
              </strong>
              <span className="mono" style={{ fontSize: '0.82rem', color: 'var(--ink-muted)' }}>
                {fmtBytes(totalMem)} / {fmtBytes(capacityReached ? nextTierRam : totalWarmRam)} ({activeGoalPct}%)
              </span>
            </div>

            <div
              role="progressbar"
              aria-valuenow={activeGoalPct}
              aria-valuemin={0}
              aria-valuemax={100}
              aria-label={`Warm fleet RAM progress: ${activeGoalPct}%`}
              style={{
                width: '100%',
                height: 7,
                borderRadius: 999,
                background: 'rgba(148, 163, 184, 0.24)',
                overflow: 'hidden',
              }}
            >
              <div
                style={{
                  width: `${Math.max(totalCount > 0 ? 2 : 0, activeGoalPct)}%`,
                  height: '100%',
                  borderRadius: 999,
                  background: capacityReached
                    ? 'linear-gradient(90deg, #10b981 0%, var(--purple) 100%)'
                    : 'linear-gradient(90deg, var(--purple) 0%, #10b981 100%)',
                  transition: 'width 350ms ease',
                }}
              />
            </div>

            {warmGoalModels.length > 0 && (
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5 }}>
                {warmGoalModels.map((m) => {
                  const dotColor = m.warm ? '#10b981' : m.ready ? 'var(--purple)' : '#94a3b8';
                  return (
                    <span
                      key={m.model}
                      title={`${m.model}: ${fmtBytes(m.weight_bytes)} weights · ${m.pieces_per_party}p × ${fmtInt(warmGoalShares)} = ${fmtInt(m.nodes_needed)} nodes`}
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: 5,
                        padding: '2px 8px',
                        borderRadius: 999,
                        fontSize: '0.72rem',
                        background: 'var(--surface)',
                        border: '1px solid var(--border)',
                      }}
                    >
                      <span style={{ width: 6, height: 6, borderRadius: '50%', background: dotColor }} />
                      <span style={{ fontWeight: 600 }}>{shortModelName(m.model)}</span>
                      <span style={{ color: 'var(--ink-muted)' }}>{fmtInt(m.nodes_needed)}n</span>
                    </span>
                  );
                })}
              </div>
            )}
          </div>
        </div>

        {error && <div className="alert alert-error" style={{ marginBottom: 18 }}>{error}</div>}

        {/* Row 1: Activity, Cumulative Usage & Model Readiness */}
        <div style={{ marginBottom: 10, fontSize: '0.78rem', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.07em', color: 'var(--ink-muted)' }}>
          Network Activity &amp; Models
        </div>
        <div className="grid-4" style={{ marginBottom: 22 }}>
          <Metric
            icon={Users}
            label="Connected Nodes"
            value={fmtInt(totalCount)}
            note={`Available: ${fmtInt(availableCount)} · Busy: ${fmtInt(busyCount)} · Other: ${fmtInt(otherCount)}`}
          />
          <Metric
            icon={Zap}
            label="Cumulative Tokens (In / Out)"
            value={fmtInt(cumulativeTotalTokens)}
            note={`Input: ${fmtInt(cumulativeInputTokens)} · Output: ${fmtInt(cumulativeOutputTokens)} · Live: ${fmtRate(tps)} tok/s`}
          />
          <Metric
            icon={CheckCircle2}
            label="Completed Requests"
            value={fmtInt(cumulativeCompletedRequests)}
            note={`Active sessions now: ${fmtInt(activeRequests)}`}
          />
          <Metric
            icon={Layers}
            label="Models Ready / Registered"
            value={`${fmtInt(readyModels)} / ${fmtInt(registeredModels)}`}
            note={`Registered: ${fmtInt(registeredModels)} · Ready now: ${fmtInt(readyModels)} · Warm: ${fmtInt(warmModels)}`}
          />
        </div>

        {/* Row 2: Aggregate Hardware Capacity */}
        <div style={{ marginBottom: 10, fontSize: '0.78rem', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.07em', color: 'var(--ink-muted)' }}>
          Connected Hardware Capacity (Aggregate Totals)
        </div>
        <div className="grid-4" style={{ marginBottom: 22 }}>
          <Metric
            icon={Cpu}
            label="Total CPU Cores"
            value={fmtInt(totalCores)}
            note={availCores != null ? `Available now: ${fmtInt(availCores)} cores` : 'Aggregate worker compute threads'}
          />
          <Metric
            icon={Server}
            label="Total Memory"
            value={fmtBytes(totalMem)}
            note={availMem != null ? `Available now: ${fmtBytes(availMem)}` : 'Aggregate advertised RAM'}
          />
          <Metric
            icon={Monitor}
            label="GPUs & Video Memory"
            value={totalGpus > 0 ? `${fmtInt(totalGpus)} · ${fmtBytes(totalVram)}` : '0 GPUs'}
            note={
              unifiedGpus > 0
                ? `Includes ${fmtInt(unifiedGpus)} Apple Silicon unified GPU${unifiedGpus === 1 ? '' : 's'} (shared w/ RAM)`
                : totalGpus > 0
                  ? 'Aggregate connected GPUs & VRAM'
                  : 'CPU-only nodes currently connected'
            }
          />
          <Metric
            icon={HardDrive}
            label="Total Disk Storage"
            value={fmtBytes(totalDisk)}
            note="Aggregate shard cache capacity"
          />
        </div>

        {/* Row 3: Honest Operator Independence & Verification Transparency */}
        {summary?.lightweight_client && (
          <div className="card-flat" style={{ marginBottom: 22 }}>
            <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'flex-start', justifyContent: 'space-between', gap: 12 }}>
              <div style={{ display: 'flex', alignItems: 'flex-start', gap: 10, flex: '1 1 380px' }}>
                <Shield size={18} color="var(--purple)" style={{ marginTop: 2, flexShrink: 0 }} />
                <div>
                  <div style={{ fontWeight: 700, fontSize: '0.95rem', marginBottom: 4 }}>
                    Lightweight Verification &amp; Operator Diversity
                  </div>
                  <div style={{ fontSize: '0.82rem', color: 'var(--ink-muted)', lineHeight: 1.45 }}>
                    Default client path uses remote DPF-PIR embeddings, remote LM head, and distributed Freivalds verification
                    (<code style={{ fontSize: '0.78rem' }}>t=2, n=4</code>).{' '}
                    <strong>Important:</strong> distinct authenticated operator accounts are <em>not</em> cryptographic proof of
                    genuinely independent real-world operators—multiple accounts run by one party do not establish independent trust domains.
                  </div>
                </div>
              </div>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center' }}>
                <span className={`badge ${authAccounts >= 4 ? 'badge-green' : 'badge-amber'}`}>
                  {fmtInt(authAccounts)} authenticated operator account{authAccounts === 1 ? '' : 's'}
                </span>
                {anonWorkers > 0 && (
                  <span className="badge badge-gray">
                    {fmtInt(anonWorkers)} anonymous volunteer{anonWorkers === 1 ? '' : 's'}
                  </span>
                )}
                <span className="badge badge-gray">Independence: unverified self-attested accounts</span>
              </div>
            </div>
          </div>
        )}

        {/* Live Turnstile-Protected Prompt Tester (right above live node blocks) */}
        <PublicPromptTester compact onlineNodes={totalCount} />

        {/* Anonymous worker status blocks (Section 18) */}
        <div className="card" style={{ marginBottom: 22 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12, marginBottom: 14 }}>
            <div>
              <h2 style={{ fontSize: '1.12rem', marginBottom: 4 }}>Anonymous Node Availability</h2>
              <div style={{ fontSize: '0.85rem', color: 'var(--ink-muted)' }}>
                Each block represents one public node&apos;s current availability state. No per-node identities, hardware specs, or workload details are exposed.
              </div>
            </div>
            <div className="anon-legend" role="list" aria-label="Worker status legend">
              {BLOCK_STATES.map((st) => {
                const count = st.key === 'available' ? availableCount : st.key === 'busy' ? busyCount : otherCount;
                return (
                  <span key={st.key} role="listitem" className="anon-legend-item">
                    <span className="anon-swatch" style={{ background: st.color }} aria-hidden="true" />
                    <span>{st.label}: <strong>{fmtInt(count)}</strong></span>
                  </span>
                );
              })}
            </div>
          </div>

          {blocks.length === 0 ? (
            <div style={{ padding: '28px 16px', textAlign: 'center', color: 'var(--ink-muted)', background: 'var(--surface-soft)', borderRadius: 12 }}>
              No public nodes currently online. Connect a node to help warm-load all {fmtInt(registeredModels)} registered models!
            </div>
          ) : (
            <div className="anon-blocks-grid" role="img" aria-label={`Public network worker status grid: ${availableCount} available, ${busyCount} busy, ${otherCount} other`}>
              {blocks.map((block) => (
                <span
                  key={block.key}
                  className={`anon-block state-${block.state}`}
                  aria-hidden="true"
                />
              ))}
            </div>
          )}

          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginTop: 14, fontSize: '0.8rem', color: 'var(--ink-subtle)' }}>
            <Shield size={14} color="var(--purple)" />
            <span>Privacy-preserving projection: blocks carry zero durable node IDs, per-node hardware specs, or workload metadata.</span>
          </div>
        </div>

        {/* Aggregate historical chart */}
        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12, marginBottom: 14 }}>
            <h2 style={{ fontSize: '1.1rem', margin: 0 }}>Aggregate Network History</h2>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
              <div className="tabs">
                {[
                  { key: 'tokens_per_s', label: 'Tokens/s' },
                  { key: 'workers', label: 'Nodes' },
                  { key: 'sessions', label: 'Active requests' },
                ].map((s) => (
                  <button
                    key={s.key}
                    type="button"
                    className={`tab-btn${series === s.key ? ' active' : ''}`}
                    onClick={() => setSeries(s.key)}
                  >
                    {s.label}
                  </button>
                ))}
              </div>
              <div className="tabs">
                {RANGES.map((r) => (
                  <button
                    key={r}
                    type="button"
                    className={`tab-btn${range === r ? ' active' : ''}`}
                    onClick={() => setRange(r)}
                  >
                    {r}
                  </button>
                ))}
              </div>
            </div>
          </div>
          <LineChart points={history?.points || []} field={series} range={range} label={`Aggregate ${series} over ${range}`} />
        </div>

        {/* Live Adaptive Self-Learning Residency Planner Telemetry */}
        <div style={{ marginTop: 22 }}>
          <ResidencyPlannerCard />
        </div>
      </div>
    </section>
  );
}

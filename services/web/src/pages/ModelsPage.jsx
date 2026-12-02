import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Activity,
  ArrowRight,
  Check,
  CheckCircle2,
  Copy,
  Download,
  Eye,
  Flame,
  PauseCircle,
  RefreshCw,
  Trash2,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { useDeployment } from '../context/DeploymentContext';
import {
  disableCatalogModel,
  enableCatalogModel,
  getNetworkPlanner,
  getNetworkSummary,
  listCatalogModels,
  listModelJobs,
  removeCatalogModel,
} from '../utils/api';
import DashboardLayout from '../components/DashboardLayout';

function fmtBytesCompact(bytes) {
  if (!bytes || bytes <= 0) return '0 B';
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
  let n = bytes;
  let u = 0;
  while (n >= 1024 && u < units.length - 1) {
    n /= 1024;
    u += 1;
  }
  return `${n >= 10 || u <= 1 ? Math.round(n) : n.toFixed(1)} ${units[u]}`;
}

function statusPill(m) {
  if (m.state === 'preparing') return { cls: 'badge-amber', label: 'Preparing' };
  if (m.state === 'failed') return { cls: 'badge-red', label: 'Failed' };
  if (m.state === 'disabled') return { cls: 'badge-gray', label: 'Disabled' };
  if (m.local_available || m.public_available || m.state === 'available' || m.state === 'registered') {
    return { cls: 'badge-green', label: 'Available' };
  }
  return { cls: 'badge-gray', label: 'Unavailable' };
}

/**
 * Clean, minimal Models list backed by the live registry (`/v1/catalog/models`).
 * Shows only what is actually available, keeping details deliberately lightweight.
 */
export default function ModelsPage({ embeddedInDashboard = false }) {
  const { session } = useAuth();
  const { isLocal, isDesktop, selectedPoolSlug } = useDeployment();
  // On hosted, all registered models are ready in the CDN (toggled per pool under Pools -> Models).
  // Local/Desktop manage local disk preparation and removal here.
  const canManage = isLocal || isDesktop;

  const [models, setModels] = useState([]);
  const [jobs, setJobs] = useState([]);
  const [netSummary, setNetSummary] = useState(null);
  const [planner, setPlanner] = useState(null);
  const [search, setSearch] = useState('');
  const [loading, setLoading] = useState(true);
  const [busyModel, setBusyModel] = useState('');
  const [copiedId, setCopiedId] = useState('');
  const [error, setError] = useState('');

  const load = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const [res, sumRes, planRes] = await Promise.all([
        listCatalogModels(
          session?.userToken || null,
          canManage ? selectedPoolSlug || 'personal' : undefined
        ),
        !canManage ? getNetworkSummary().catch(() => null) : Promise.resolve(null),
        !canManage ? getNetworkPlanner().catch(() => null) : Promise.resolve(null),
      ]);
      setModels(res?.data || []);
      if (sumRes) setNetSummary(sumRes);
      if (planRes) setPlanner(planRes);
      if (canManage) {
        const jRes = await listModelJobs(session?.userToken || null).catch(() => null);
        if (jRes?.data) setJobs(jRes.data);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, [session?.userToken, canManage, selectedPoolSlug]);

  useEffect(() => {
    load();
  }, [load]);

  const handleEnable = async (modelId) => {
    setBusyModel(modelId);
    setError('');
    try {
      await enableCatalogModel(session?.userToken || null, modelId, selectedPoolSlug || 'personal');
      await load();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusyModel('');
    }
  };

  const handleDisable = async (modelId) => {
    setBusyModel(modelId);
    setError('');
    try {
      await disableCatalogModel(session?.userToken || null, modelId, selectedPoolSlug || 'personal');
      await load();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusyModel('');
    }
  };

  const handleRemove = async (modelId) => {
    if (!window.confirm(`Remove ${modelId} from this pool?`)) return;
    setBusyModel(modelId);
    setError('');
    try {
      await removeCatalogModel(session?.userToken || null, modelId);
      await load();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusyModel('');
    }
  };

  const copyModel = (id) => {
    if (navigator.clipboard) {
      navigator.clipboard.writeText(id).catch(() => {});
    }
    setCopiedId(id);
    setTimeout(() => setCopiedId(''), 1400);
  };

  const filtered = models.filter((m) => {
    if (!search.trim()) return true;
    const q = search.toLowerCase();
    return (
      (m.display_name || '').toLowerCase().includes(q) ||
      (m.model_id || '').toLowerCase().includes(q) ||
      (m.key || '').toLowerCase().includes(q)
    );
  });

  const activeJobs = jobs.filter(
    (j) => j.state && !['completed', 'failed'].includes(j.state)
  );

  // Build per-model warmed-node map from live /v1/network/summary + /v1/network/planner
  const warmByModel = useMemo(() => {
    const map = {};
    const goalModels = Array.isArray(netSummary?.warm_goal?.models) ? netSummary.warm_goal.models : [];
    for (const gm of goalModels) {
      map[gm.model] = {
        nodesNeeded: gm.nodes_needed || 4,
        piecesPerParty: gm.pieces_per_party || 1,
        warmedNodes: 0,
        diskCachedNodes: 0,
        isWarm: Boolean(gm.warm),
        isReady: Boolean(gm.ready),
      };
    }
    const planModels = Array.isArray(planner?.models) ? planner.models : [];
    for (const pm of planModels) {
      const mid = pm?.key?.model_id;
      if (!mid) continue;
      if (!map[mid]) {
        map[mid] = {
          nodesNeeded: 4,
          piecesPerParty: 1,
          warmedNodes: 0,
          diskCachedNodes: 0,
          isWarm: false,
          isReady: false,
        };
      }
      const t = pm?.tiers || {};
      const ramOrReady = Math.max(t.ram_resident || 0, t.execution_ready || 0, t.gpu_resident || 0);
      const diskOrDl = Math.max(t.disk_cached || 0, t.downloaded || 0);
      map[mid].warmedNodes += ramOrReady;
      map[mid].diskCachedNodes += diskOrDl;
    }
    return map;
  }, [netSummary, planner]);

  const connectedNodes = netSummary?.workers?.connected ?? netSummary?.warm_goal?.connected_nodes ?? null;
  const targetNodes = netSummary?.warm_goal?.target_nodes ?? netSummary?.workers?.community_goal ?? null;
  const warmModelsCount = netSummary?.models?.warm ?? netSummary?.warm_goal?.warm_models ?? 0;
  const regModelsCount = netSummary?.models?.registered ?? models.length;
  const memOnline = netSummary?.capacity?.memory_bytes_advertised ?? 0;
  const memTarget = netSummary?.warm_goal?.total_warm_ram_bytes ?? 0;
  const completedReqs = netSummary?.cumulative?.completed_requests ?? null;
  const fleetPct = memTarget > 0 ? Math.min(100, Math.round((memOnline / memTarget) * 100)) : 0;

  const content = (
    <>
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'flex-start',
          flexWrap: 'wrap',
          gap: 14,
          marginBottom: 18,
        }}
      >
        <div style={{ minWidth: 0 }}>
          <div className="eyebrow">Signed Model Registry</div>
          <h1 style={{ fontSize: embeddedInDashboard ? '1.5rem' : '2.1rem', marginBottom: 6 }}>
            Models
          </h1>
          <p style={{ margin: 0, color: 'var(--ink-muted)', fontSize: '0.94rem', maxWidth: '44ch' }}>
            {models.length > 0
              ? `${models.length} signed models ready to run locally or on the Latent0 network.`
              : 'Models currently registered on Latent0.'}
          </p>
        </div>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap', paddingTop: 4 }}>
          {!embeddedInDashboard && (
            <Link to="/stats" className="btn btn-primary btn-sm">
              <Activity size={14} /> Live Network Stats <ArrowRight size={13} />
            </Link>
          )}
          <input
            type="text"
            className="input"
            style={{ width: 170, padding: '7px 12px' }}
            placeholder="Filter models..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={load}
            disabled={loading}
          >
            <RefreshCw size={14} /> Refresh
          </button>
        </div>
      </div>

      {/* Compact Live Network Stats Strip up top (hosted view) */}
      {!canManage && !embeddedInDashboard && (
        <div
          className="proof-strip proof-strip-4"
          style={{ marginTop: 0, marginBottom: 20 }}
          aria-label="Live network model readiness"
        >
          <div className="proof-cell" style={{ padding: '11px 14px' }}>
            <div className="proof-label">Connected Nodes</div>
            <div className="proof-val mono" style={{ fontSize: '1.15rem' }}>
              {connectedNodes == null ? '—' : `${connectedNodes}${targetNodes ? ` / ${targetNodes}` : ''}`}
            </div>
            <div className="proof-scope">
              Live public fleet · <Link to="/stats">full stats</Link>
            </div>
          </div>
          <div className="proof-cell" style={{ padding: '11px 14px' }}>
            <div className="proof-label">Warm Models</div>
            <div className="proof-val mono" style={{ fontSize: '1.15rem', color: warmModelsCount > 0 ? 'var(--mint)' : undefined }}>
              {`${warmModelsCount} / ${regModelsCount}`}
            </div>
            <div className="proof-scope">Full quorum loaded in RAM</div>
          </div>
          <div className="proof-cell" style={{ padding: '11px 14px' }}>
            <div className="proof-label">Warm Fleet RAM</div>
            <div className="proof-val mono" style={{ fontSize: '1.15rem', color: 'var(--purple)' }}>
              {memTarget > 0 ? `${fleetPct}%` : '—'}
            </div>
            <div className="proof-scope">
              {memTarget > 0 ? `${fmtBytesCompact(memOnline)} / ${fmtBytesCompact(memTarget)}` : 'Live capacity'}
            </div>
          </div>
          <div className="proof-cell" style={{ padding: '11px 14px' }}>
            <div className="proof-label">Verified Requests</div>
            <div className="proof-val mono" style={{ fontSize: '1.15rem' }}>
              {completedReqs == null ? '—' : completedReqs.toLocaleString()}
            </div>
            <div className="proof-scope">
              <Link to="/benchmark">Measured benchmarks →</Link>
            </div>
          </div>
        </div>
      )}

      {error && <div className="alert alert-error">{error}</div>}

      {activeJobs.length > 0 && (
        <div className="card-flat" style={{ marginBottom: 16 }}>
          <div style={{ fontSize: '0.88rem', fontWeight: 700, marginBottom: 8 }}>Preparing</div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
            {activeJobs.slice(0, 4).map((j) => (
              <div
                key={j.id}
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  gap: 12,
                  fontSize: '0.85rem',
                }}
              >
                <span className="mono">{j.model_id}</span>
                <span className="badge badge-amber">
                  {j.stage} ({j.progress_percent}%)
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {loading ? (
        <p style={{ color: 'var(--ink-muted)' }}>Loading models…</p>
      ) : filtered.length === 0 ? (
        <div className="card-flat" style={{ color: 'var(--ink-muted)', fontSize: '0.92rem' }}>
          No matching models found.
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          {filtered.map((m) => {
            const pill = statusPill(m);
            const hasVision = (m.capabilities || []).includes('vision');
            const wm = warmByModel[m.model_id];
            const nodesNeeded = wm?.nodesNeeded ?? (m.recommended_parties || 4) * (m.recommended_pieces || 1);
            const warmedNodes = wm?.warmedNodes ?? 0;
            const diskCached = wm?.diskCachedNodes ?? 0;
            const warmPct = nodesNeeded > 0 ? Math.min(100, Math.round((warmedNodes / nodesNeeded) * 100)) : 0;
            return (
              <div
                key={m.model_id}
                className="card-flat"
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  flexWrap: 'wrap',
                  gap: 12,
                  padding: '16px 20px',
                }}
              >
                <div style={{ minWidth: 220 }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                    <Link
                      to={`/models/${encodeURIComponent(m.key || m.model_id)}`}
                      style={{ fontSize: '1.03rem', fontWeight: 700, color: 'var(--ink)', textDecoration: 'none' }}
                    >
                      {m.display_name}
                    </Link>
                    {m.parameter_count && m.parameter_count !== 'Unknown' && (
                      <span className="badge badge-gray">{m.parameter_count}</span>
                    )}
                    {hasVision && (
                      <span
                        className="badge badge-purple"
                        style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}
                      >
                        <Eye size={12} /> Vision
                      </span>
                    )}
                  </div>
                  <div
                    style={{
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: 8,
                      marginTop: 4,
                    }}
                  >
                    <span className="mono" style={{ fontSize: '0.8rem', color: 'var(--ink-subtle)' }}>
                      {m.model_id}
                    </span>
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      style={{ padding: '2px 6px', fontSize: '0.75rem' }}
                      onClick={() => copyModel(m.model_id)}
                      title="Copy model ID"
                    >
                      {copiedId === m.model_id ? (
                        <Check size={12} color="var(--mint)" />
                      ) : (
                        <Copy size={12} />
                      )}
                    </button>
                  </div>
                </div>

                <div style={{ display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
                  {!canManage && (
                    <div
                      title={`${warmedNodes} of ${nodesNeeded} nodes currently have a shard of ${m.display_name} warmed in RAM (${warmPct}%)${diskCached > warmedNodes ? ` · ${diskCached} cached on disk` : ''}`}
                      style={{
                        display: 'flex',
                        flexDirection: 'column',
                        gap: 4,
                        minWidth: 148,
                      }}
                    >
                      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8, fontSize: '0.76rem' }}>
                        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4, color: warmPct >= 100 ? 'var(--mint)' : warmPct > 0 ? 'var(--purple)' : 'var(--ink-muted)', fontWeight: 600 }}>
                          <Flame size={12} />
                          {warmedNodes} / {nodesNeeded} warmed
                        </span>
                        <span className="mono" style={{ fontWeight: 700, color: warmPct >= 100 ? 'var(--mint)' : warmPct > 0 ? 'var(--purple)' : 'var(--ink-subtle)' }}>
                          {warmPct}%
                        </span>
                      </div>
                      <div
                        style={{
                          width: '100%',
                          height: 5,
                          borderRadius: 999,
                          background: 'rgba(148, 163, 184, 0.24)',
                          overflow: 'hidden',
                        }}
                      >
                        <div
                          style={{
                            width: `${warmPct}%`,
                            height: '100%',
                            borderRadius: 999,
                            background: warmPct >= 100 ? 'var(--mint)' : 'var(--purple)',
                            transition: 'width 250ms ease',
                          }}
                        />
                      </div>
                    </div>
                  )}

                  <span className={`badge ${pill.cls}`}>{pill.label}</span>
                  <Link
                    to={`/models/${encodeURIComponent(m.key || m.model_id)}`}
                    className="btn btn-ghost btn-sm"
                  >
                    Details <ArrowRight size={13} />
                  </Link>

                  {canManage && m.state !== 'available' && m.state !== 'preparing' && (
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      disabled={busyModel === m.model_id}
                      onClick={() => handleEnable(m.model_id)}
                    >
                      <Download size={13} />
                      {busyModel === m.model_id ? 'Enabling…' : 'Enable'}
                    </button>
                  )}

                  {canManage && m.state === 'available' && (
                    <>
                      <span
                        className="badge badge-green"
                        style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}
                      >
                        <CheckCircle2 size={12} /> Enabled
                      </span>
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        disabled={busyModel === m.model_id}
                        onClick={() => handleDisable(m.model_id)}
                      >
                        <PauseCircle size={13} /> Disable
                      </button>
                    </>
                  )}

                  {canManage && m.local_available && (
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      disabled={busyModel === m.model_id}
                      onClick={() => handleRemove(m.model_id)}
                    >
                      <Trash2 size={13} />
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}

      {!canManage && !embeddedInDashboard && (
        <div
          className="card-flat"
          style={{
            marginTop: 22,
            background: 'linear-gradient(135deg, #fbfaff 0%, #f5f3ff 100%)',
            borderColor: 'var(--purple-border)',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            flexWrap: 'wrap',
            gap: 16,
            padding: '16px 20px',
          }}
        >
          <div style={{ flex: '1 1 360px', minWidth: 0 }}>
            <div className="eyebrow" style={{ marginBottom: 4 }}>
              Growing With the Network
            </div>
            <h2 style={{ fontSize: '1.08rem', margin: '0 0 6px' }}>
              More models unlock as more nodes join
            </h2>
            <p style={{ margin: 0, fontSize: '0.88rem', color: 'var(--ink-muted)', lineHeight: 1.55 }}>
              Every signed model is split across independent contributor nodes so no single machine
              needs to fit the whole checkpoint. As aggregate network RAM and node count grow, we
              will keep adding larger open-weight checkpoints — including 4-bit quantized dense and
              frontier open-weight MoE models.
            </p>
          </div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', flexShrink: 0 }}>
            <Link to="/pools" className="btn btn-primary btn-sm">
              Contribute a Node <ArrowRight size={14} />
            </Link>
            <Link to="/stats" className="btn btn-secondary btn-sm">
              <Activity size={14} /> Fleet Progress
            </Link>
          </div>
        </div>
      )}
    </>
  );

  if (embeddedInDashboard) {
    return <DashboardLayout>{content}</DashboardLayout>;
  }
  return (
    <section className="section">
      <div className="container" style={{ maxWidth: 960 }}>{content}</div>
    </section>
  );
}

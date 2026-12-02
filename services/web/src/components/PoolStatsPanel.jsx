import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Activity,
  Cpu,
  HardDrive,
  Layers,
  RefreshCw,
  Server,
  SlidersHorizontal,
  X,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { useDeployment } from '../context/DeploymentContext';
import { getPoolStats, networkStreamUrl } from '../utils/api';

function fmtGiB(bytes) {
  if (bytes == null) return '—';
  const b = Number(bytes);
  if (b <= 0) return '0 GiB';
  const tib = b / 2 ** 40;
  if (tib >= 1) return `${tib >= 10 ? tib.toFixed(1) : tib.toFixed(2)} TiB`;
  const gib = b / 2 ** 30;
  if (gib >= 1) return `${gib >= 10 ? gib.toFixed(1) : gib.toFixed(2)} GiB`;
  const mib = b / 2 ** 20;
  return `${mib >= 10 ? mib.toFixed(0) : mib.toFixed(1)} MiB`;
}

function stateBadge(online, state) {
  if (!online) return { cls: 'badge-gray', label: 'Offline' };
  if (state === 'available') return { cls: 'badge-green', label: 'Available' };
  if (state === 'busy') return { cls: 'badge-purple', label: 'Busy' };
  return { cls: 'badge-amber', label: 'Other' };
}

/**
 * Embedded Pool Stats Tab Panel — renders live permission-filtered pool telemetry,
 * detailed worker cards, filtering, sorting, pagination, and worker detail modal
 * directly inside the Pool Workspace.
 */
export default function PoolStatsPanel({ slug }) {
  const { session } = useAuth();
  const { isHosted } = useDeployment();

  const [stats, setStats] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [selectedWorker, setSelectedWorker] = useState(null);

  // Filters, sorting, pagination
  const [statusFilter, setStatusFilter] = useState('');
  const [capabilityFilter, setCapabilityFilter] = useState('');
  const [ownershipFilter, setOwnershipFilter] = useState('');
  const [modelFilter, setModelFilter] = useState('');
  const [sortBy, setSortBy] = useState('name');
  const [page, setPage] = useState(1);
  const pageSize = 24;

  const refreshTimerRef = useRef(null);

  const load = useCallback(
    async (opts = {}) => {
      if (!slug) return;
      const silent = Boolean(opts && opts.silent);
      if (!silent) {
        setLoading(true);
        setError('');
      }
      try {
        const data = await getPoolStats(session?.userToken || null, slug, {
          status: statusFilter,
          capability: capabilityFilter,
          ownership: ownershipFilter,
          model: modelFilter,
          sort_by: sortBy,
          page,
          page_size: pageSize,
        });
        setStats(data);
        if (silent) setError('');
      } catch (err) {
        if (!silent) setError(err.message);
      } finally {
        if (!silent) setLoading(false);
      }
    },
    [session?.userToken, slug, statusFilter, capabilityFilter, ownershipFilter, modelFilter, sortBy, page]
  );

  useEffect(() => {
    setPage(1);
    setSelectedWorker(null);
  }, [slug]);

  useEffect(() => {
    load();
    const triggerSilent = () => {
      if (refreshTimerRef.current) return;
      refreshTimerRef.current = setTimeout(() => {
        refreshTimerRef.current = null;
        if (typeof document === 'undefined' || document.visibilityState !== 'hidden') {
          load({ silent: true });
        }
      }, 250);
    };
    const timer = setInterval(() => {
      if (typeof document === 'undefined' || document.visibilityState !== 'hidden') {
        load({ silent: true });
      }
    }, 3000);
    let es;
    if (typeof EventSource !== 'undefined') {
      es = new EventSource(networkStreamUrl());
      es.addEventListener('workers', triggerSilent);
      es.addEventListener('summary', triggerSilent);
      es.addEventListener('metrics', triggerSilent);
    }
    return () => {
      clearInterval(timer);
      if (es) es.close();
      if (refreshTimerRef.current) {
        clearTimeout(refreshTimerRef.current);
        refreshTimerRef.current = null;
      }
    };
  }, [load]);

  const totalPages = Math.max(1, Math.ceil((stats?.total_matching_workers || 0) / pageSize));

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
        <div style={{ fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
          {stats ? (
            <>
              <strong>{stats.total_workers}</strong> workers ·{' '}
              <strong style={{ color: 'var(--mint)' }}>{stats.available_workers}</strong> available ·{' '}
              <strong style={{ color: 'var(--purple)' }}>{stats.busy_workers}</strong> busy
            </>
          ) : (
            'Loading live pool telemetry…'
          )}
        </div>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
          {isHosted && (
            <Link to="/stats" className="btn btn-ghost btn-sm">
              Public Network Stats
            </Link>
          )}
          <button type="button" className="btn btn-secondary btn-sm" onClick={() => load()} disabled={loading}>
            <RefreshCw size={14} /> Refresh
          </button>
        </div>
      </div>

      {error && <div className="alert alert-error">{error}</div>}

      {stats && (
        <>
          <div className="grid-4">
            <div className="card-flat">
              <div className="summary-tile-label">Workers (Online / Total)</div>
              <div className="dash-metric-value">
                {stats.online_workers} / {stats.total_workers}
              </div>
              <div style={{ fontSize: '0.8rem', color: 'var(--ink-muted)' }}>
                Utilization: {Math.round(stats.compute_utilization_pct || 0)}%
              </div>
            </div>
            <div className="card-flat">
              <div className="summary-tile-label">Active / Queued</div>
              <div className="dash-metric-value">
                {stats.active_requests} / {stats.queued_requests}
              </div>
              <div style={{ fontSize: '0.8rem', color: 'var(--ink-muted)' }}>
                Completed: {stats.completed_requests} · Failed: {stats.failed_requests}
              </div>
            </div>
            <div className="card-flat">
              <div className="summary-tile-label">Throughput</div>
              <div className="dash-metric-value">
                {Number(stats.tokens_per_second || 0).toFixed(2)} tok/s
              </div>
              <div style={{ fontSize: '0.8rem', color: 'var(--ink-muted)' }}>
                Latency: {stats.avg_latency_ms != null ? `${stats.avg_latency_ms.toFixed(1)} ms` : '—'}
              </div>
            </div>
            <div className="card-flat">
              <div className="summary-tile-label">Models &amp; Credits</div>
              <div className="dash-metric-value">{stats.available_models?.length ?? 0} models</div>
              <div style={{ fontSize: '0.8rem', color: 'var(--ink-muted)' }}>
                {stats.credit_balance != null
                  ? `Credits: ${Number(stats.credit_balance).toLocaleString()}`
                  : 'Financials restricted'}
              </div>
            </div>
          </div>

          {stats.hardware && (
            <div className="grid-4">
              <div className="card-flat">
                <div className="summary-tile-label">Total CPU Cores</div>
                <div className="dash-metric-value">
                  {Number(stats.hardware.cores || 0).toLocaleString()}
                </div>
                <div style={{ fontSize: '0.8rem', color: 'var(--ink-muted)' }}>
                  Across online pool workers
                </div>
              </div>
              <div className="card-flat">
                <div className="summary-tile-label">Total Memory</div>
                <div className="dash-metric-value">
                  {fmtGiB(stats.hardware.memory_bytes || 0)}
                </div>
                <div style={{ fontSize: '0.8rem', color: 'var(--ink-muted)' }}>
                  Advertised worker RAM
                </div>
              </div>
              <div className="card-flat">
                <div className="summary-tile-label">GPUs &amp; Video Memory</div>
                <div className="dash-metric-value">
                  {stats.hardware.gpus > 0
                    ? `${Number(stats.hardware.gpus).toLocaleString()} · ${fmtGiB(stats.hardware.vram_bytes || 0)}`
                    : '0 GPUs'}
                </div>
                <div style={{ fontSize: '0.8rem', color: 'var(--ink-muted)' }}>
                  {stats.hardware.unified_gpus > 0
                    ? `Incl. ${Number(stats.hardware.unified_gpus).toLocaleString()} Apple Silicon unified`
                    : stats.hardware.gpus > 0
                      ? 'Dedicated + unified VRAM'
                      : 'CPU workers connected'}
                </div>
              </div>
              <div className="card-flat">
                <div className="summary-tile-label">Total Disk Storage</div>
                <div className="dash-metric-value">
                  {fmtGiB(stats.hardware.disk_bytes || 0)}
                </div>
                <div style={{ fontSize: '0.8rem', color: 'var(--ink-muted)' }}>
                  Shard cache capacity
                </div>
              </div>
            </div>
          )}

          {/* Filters & sorting bar */}
          <div className="card-flat">
            <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
              <span
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 6,
                  fontWeight: 600,
                  fontSize: '0.86rem',
                  color: 'var(--ink-muted)',
                }}
              >
                <SlidersHorizontal size={15} /> Filters:
              </span>
              <select
                className="select"
                style={{ width: 'auto' }}
                value={statusFilter}
                onChange={(e) => {
                  setStatusFilter(e.target.value);
                  setPage(1);
                }}
              >
                <option value="">All statuses</option>
                <option value="available">Available</option>
                <option value="busy">Busy</option>
                <option value="offline">Offline</option>
              </select>
              <select
                className="select"
                style={{ width: 'auto' }}
                value={capabilityFilter}
                onChange={(e) => {
                  setCapabilityFilter(e.target.value);
                  setPage(1);
                }}
              >
                <option value="">CPU &amp; GPU</option>
                <option value="gpu">GPU only</option>
                <option value="cpu">CPU only</option>
              </select>
              <select
                className="select"
                style={{ width: 'auto' }}
                value={ownershipFilter}
                onChange={(e) => {
                  setOwnershipFilter(e.target.value);
                  setPage(1);
                }}
              >
                <option value="">All ownership</option>
                <option value="owned">Owned</option>
                <option value="contributed">Contributed</option>
              </select>
              <input
                type="text"
                className="input"
                style={{ width: 190, padding: '7px 10px' }}
                placeholder="Filter by model..."
                value={modelFilter}
                onChange={(e) => {
                  setModelFilter(e.target.value);
                  setPage(1);
                }}
              />
              <select
                className="select"
                style={{ width: 'auto', marginLeft: 'auto' }}
                value={sortBy}
                onChange={(e) => setSortBy(e.target.value)}
              >
                <option value="name">Sort: Name</option>
                <option value="status">Sort: Status</option>
                <option value="jobs">Sort: Active jobs</option>
                <option value="ram">Sort: RAM</option>
              </select>
            </div>
          </div>

          {/* Detailed permission-filtered worker cards */}
          {stats.workers.length === 0 ? (
            <div className="card-flat" style={{ textAlign: 'center', padding: '32px 20px', color: 'var(--ink-muted)' }}>
              <Server size={26} color="var(--purple)" style={{ marginBottom: 10 }} />
              <div>No visible workers match the current filters (or your role has aggregate-only stats access).</div>
            </div>
          ) : (
            <div className="grid-3" style={{ gap: 14 }}>
              {stats.workers.map((w) => {
                const badge = stateBadge(w.online, w.state);
                return (
                  <button
                    key={w.worker_id}
                    type="button"
                    className="card-flat worker-detail-card"
                    onClick={() => setSelectedWorker(w)}
                    style={{ textAlign: 'left', cursor: 'pointer' }}
                  >
                    <div
                      style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        alignItems: 'center',
                        gap: 8,
                        marginBottom: 10,
                      }}
                    >
                      <strong style={{ fontSize: '1rem' }}>{w.display_name}</strong>
                      <span className={`badge ${badge.cls}`}>{badge.label}</span>
                    </div>

                    <div className="worker-card-meta">
                      {w.cpu_cores != null && (
                        <div>
                          <Cpu size={13} /> CPU: <strong>{w.cpu_cores} cores</strong>
                        </div>
                      )}
                      {w.ram_total_bytes != null && (
                        <div>
                          <Activity size={13} /> RAM:{' '}
                          <strong>
                            {fmtGiB(w.ram_used_bytes)} / {fmtGiB(w.ram_total_bytes)}
                          </strong>
                        </div>
                      )}
                      {w.cpu_cores != null && (
                        <div>
                          <HardDrive size={13} /> GPU: <strong>{w.gpu_name || 'None'}</strong>
                        </div>
                      )}
                      {w.models_ready != null && (
                        <div>
                          <Layers size={13} /> Models: <strong>{w.models_ready.length} ready</strong>
                        </div>
                      )}
                      {w.current_work != null && (
                        <div>
                          Current work: <strong>{w.current_work}</strong>
                          {w.active_jobs ? ` (${w.active_jobs} active)` : ''}
                        </div>
                      )}
                    </div>

                    <div
                      style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        alignItems: 'center',
                        marginTop: 10,
                        paddingTop: 8,
                        borderTop: '1px solid var(--border)',
                        fontSize: '0.78rem',
                        color: 'var(--ink-subtle)',
                      }}
                    >
                      <span>{w.ownership === 'owned' ? 'Owned worker' : `Contributed (${w.contribution_source})`}</span>
                      {w.can_manage && (
                        <span className="badge badge-purple" style={{ fontSize: '0.72rem' }}>
                          Manageable
                        </span>
                      )}
                    </div>
                  </button>
                );
              })}
            </div>
          )}

          {totalPages > 1 && (
            <div style={{ display: 'flex', justifyContent: 'center', alignItems: 'center', gap: 12 }}>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={page <= 1}
                onClick={() => setPage((p) => p - 1)}
              >
                Previous
              </button>
              <span style={{ fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
                Page {page} of {totalPages}
              </span>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={page >= totalPages}
                onClick={() => setPage((p) => p + 1)}
              >
                Next
              </button>
            </div>
          )}
        </>
      )}

      {/* Authorized Worker Detail Drawer */}
      {selectedWorker && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label={`Worker details for ${selectedWorker.display_name}`}
        >
          <div className="card modal-card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
              <div>
                <h2 style={{ fontSize: '1.2rem' }}>{selectedWorker.display_name}</h2>
                <div className="mono" style={{ fontSize: '0.82rem', color: 'var(--ink-muted)' }}>
                  {selectedWorker.worker_id}
                </div>
              </div>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => setSelectedWorker(null)}
                aria-label="Close"
              >
                <X size={16} />
              </button>
            </div>
            <div className="worker-card-meta" style={{ gap: 8 }}>
              <div>
                Ownership: <strong>{selectedWorker.ownership}</strong> ({selectedWorker.contribution_source})
              </div>
              <div>
                Status: <strong>{selectedWorker.online ? selectedWorker.state : 'offline'}</strong>
              </div>
              {selectedWorker.cpu_cores != null && (
                <div>
                  CPU: <strong>{selectedWorker.cpu_cores} cores</strong>
                </div>
              )}
              {selectedWorker.ram_total_bytes != null && (
                <div>
                  RAM:{' '}
                  <strong>
                    {fmtGiB(selectedWorker.ram_used_bytes)} / {fmtGiB(selectedWorker.ram_total_bytes)}
                  </strong>
                </div>
              )}
              {selectedWorker.gpu_name && (
                <div>
                  GPU: <strong>{selectedWorker.gpu_name}</strong> ({fmtGiB(selectedWorker.gpu_memory_bytes)})
                </div>
              )}
              {selectedWorker.disk_total_bytes != null && (
                <div>
                  Disk:{' '}
                  <strong>
                    {fmtGiB(selectedWorker.disk_used_bytes)} / {fmtGiB(selectedWorker.disk_total_bytes)}
                  </strong>
                </div>
              )}
              {selectedWorker.active_jobs != null && (
                <div>
                  Slots / Jobs:{' '}
                  <strong>
                    {selectedWorker.reserved_slots}/{selectedWorker.total_slots} slots · {selectedWorker.active_jobs} active
                  </strong>
                </div>
              )}
              {selectedWorker.completed_jobs != null && (
                <div>
                  Completed jobs: <strong>{selectedWorker.completed_jobs}</strong>
                </div>
              )}
              {selectedWorker.avg_latency_ms != null && (
                <div>
                  Avg latency: <strong>{selectedWorker.avg_latency_ms.toFixed(1)} ms</strong>
                </div>
              )}
              {selectedWorker.credits_earned != null && (
                <div>
                  Credits earned: <strong>{selectedWorker.credits_earned}</strong>
                </div>
              )}
              {selectedWorker.models_ready && (
                <div>
                  Models ready:{' '}
                  <strong>
                    {selectedWorker.models_ready.length > 0 ? selectedWorker.models_ready.join(', ') : 'None yet'}
                  </strong>
                </div>
              )}
            </div>
            {!selectedWorker.can_manage && (
              <p style={{ marginTop: 14, fontSize: '0.82rem', color: 'var(--ink-muted)' }}>
                Read-only view based on your pool permissions and the contributor&apos;s disclosure policy.
              </p>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

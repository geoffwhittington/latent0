import React from 'react';
import { Link } from 'react-router-dom';
import { Activity, ArrowRight } from 'lucide-react';

function fmtBytes(bytes) {
  if (bytes == null || Number(bytes) <= 0) return '0 GiB';
  const b = Number(bytes);
  const tib = b / 2 ** 40;
  if (tib >= 1) return `${tib >= 10 ? tib.toFixed(1) : tib.toFixed(2)} TiB`;
  const gib = b / 2 ** 30;
  if (gib >= 1) return `${gib >= 10 ? gib.toFixed(1) : gib.toFixed(2)} GiB`;
  return `${(b / 2 ** 20).toFixed(0)} MiB`;
}

/**
 * Compact statistics summary card embedded on every pool dashboard (Section 20).
 * Reused across personal pools, team pools, community pools, local server, and desktop.
 */
export default function PoolStatsSummaryCard({ summary, loading, onOpenStats }) {
  if (loading && !summary) {
    return (
      <div className="card-flat" style={{ marginBottom: 18 }}>
        <div style={{ color: 'var(--ink-muted)', fontSize: '0.9rem' }}>Loading pool telemetry…</div>
      </div>
    );
  }
  if (!summary) return null;

  const statusColor =
    summary.status === 'healthy'
      ? 'var(--mint)'
      : summary.status === 'busy'
      ? 'var(--purple)'
      : 'var(--amber)';

  return (
    <div className="card-flat" style={{ marginBottom: 18 }}>
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 12,
          marginBottom: 14,
          flexWrap: 'wrap',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <Activity size={17} color="var(--purple)" />
          <h2 style={{ fontSize: '1.06rem', margin: 0 }}>{summary.pool_name || summary.pool_slug}</h2>
          <span className="badge badge-gray mono">{summary.pool_slug}</span>
        </div>
        {onOpenStats ? (
          <button type="button" onClick={onOpenStats} className="btn btn-secondary btn-sm">
            View Stats <ArrowRight size={14} />
          </button>
        ) : (
          <Link
            to={`/dashboard/pools/${encodeURIComponent(summary.pool_slug)}?tab=stats`}
            className="btn btn-secondary btn-sm"
          >
            View Stats <ArrowRight size={14} />
          </Link>
        )}
      </div>

      <div className="grid-3" style={{ gap: 12 }}>
        <div className="summary-tile">
          <div className="summary-tile-label">Workers</div>
          <div className="summary-tile-value">{summary.workers_online ?? summary.workers_total ?? 0}</div>
        </div>
        <div className="summary-tile">
          <div className="summary-tile-label">Available</div>
          <div className="summary-tile-value" style={{ color: 'var(--mint)' }}>{summary.workers_available ?? 0}</div>
        </div>
        <div className="summary-tile">
          <div className="summary-tile-label">Active Jobs</div>
          <div className="summary-tile-value">{summary.active_jobs ?? 0}</div>
        </div>
        <div className="summary-tile">
          <div className="summary-tile-label">Credits</div>
          <div className="summary-tile-value">
            {summary.credits_available != null ? Number(summary.credits_available).toLocaleString() : '—'}
          </div>
        </div>
        <div className="summary-tile">
          <div className="summary-tile-label">Models</div>
          <div className="summary-tile-value">{summary.enabled_models ?? 0}</div>
        </div>
        <div className="summary-tile">
          <div className="summary-tile-label">Status</div>
          <div className="summary-tile-value" style={{ fontSize: '1.1rem', textTransform: 'capitalize', color: statusColor }}>
            {summary.status || 'Unknown'}
          </div>
        </div>
      </div>

      {summary.hardware && (
        <div className="grid-4" style={{ gap: 12, marginTop: 12 }}>
          <div className="summary-tile">
            <div className="summary-tile-label">CPU Cores</div>
            <div className="summary-tile-value" style={{ fontSize: '1.05rem' }}>
              {Number(summary.hardware.cores || 0).toLocaleString()}
            </div>
          </div>
          <div className="summary-tile">
            <div className="summary-tile-label">Memory</div>
            <div className="summary-tile-value" style={{ fontSize: '1.05rem' }}>
              {fmtBytes(summary.hardware.memory_bytes)}
            </div>
          </div>
          <div className="summary-tile">
            <div className="summary-tile-label">GPUs &amp; VRAM</div>
            <div className="summary-tile-value" style={{ fontSize: '1.05rem' }}>
              {summary.hardware.gpus > 0
                ? `${Number(summary.hardware.gpus).toLocaleString()} · ${fmtBytes(summary.hardware.vram_bytes)}`
                : '0 GPUs'}
            </div>
            {summary.hardware.unified_gpus > 0 && (
              <div style={{ fontSize: '0.72rem', color: 'var(--ink-muted)', marginTop: 2 }}>
                incl. {Number(summary.hardware.unified_gpus).toLocaleString()} unified
              </div>
            )}
          </div>
          <div className="summary-tile">
            <div className="summary-tile-label">Disk Storage</div>
            <div className="summary-tile-value" style={{ fontSize: '1.05rem' }}>
              {fmtBytes(summary.hardware.disk_bytes)}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

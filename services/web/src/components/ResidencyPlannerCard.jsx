import React from 'react';
import { Activity, AlertTriangle, ArrowDownToLine, Cpu, Flame, Layers, ShieldCheck } from 'lucide-react';

function fmtNum(n, digits = 1) {
  if (n == null || Number.isNaN(Number(n))) return '0';
  return Number(n).toFixed(digits);
}

function fmtGb(bytes) {
  if (!bytes) return '0.0 GB';
  return `${(Number(bytes) / 1e9).toFixed(2)} GB`;
}

function readinessBadgeClass(state) {
  if (state === 'ready') return 'badge badge-green';
  if (state === 'warming' || state === 'preloading') return 'badge badge-purple';
  return 'badge badge-gray';
}

/**
 * Live Adaptive Residency Planner observability panel for the Dashboard.
 * Displays:
 * - Predicted demand & available warm inference capacity
 * - Target vs actual complete ready replicas & 5-stage shard residency tiers
 * - Cache hit rate, cold-start frequency, and wasted speculative downloads
 * - Impending capacity shortage alerts
 * - Upcoming preload operations and human-readable placement/eviction reasons
 */
export default function ResidencyPlannerCard({ planner }) {
  if (!planner) return null;

  const models = Array.isArray(planner.models) ? planner.models : [];
  const upcoming = Array.isArray(planner.upcoming_preloads) ? planner.upcoming_preloads : [];
  const alerts = Array.isArray(planner.shortage_alerts) ? planner.shortage_alerts : [];
  const decisions = Array.isArray(planner.recent_decisions) ? planner.recent_decisions : [];

  return (
    <div className="card-flat" style={{ marginBottom: 18 }}>
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          gap: 12,
          flexWrap: 'wrap',
          marginBottom: 14,
        }}
      >
        <div>
          <h2 style={{ fontSize: '1.08rem', marginBottom: 3, display: 'flex', alignItems: 'center', gap: 8 }}>
            <Layers size={17} color="var(--purple)" />
            Adaptive Residency Planner
          </h2>
          <div style={{ fontSize: '0.83rem', color: 'var(--ink-muted)' }}>
            Path-complete seasonal forecasting · Churn EWMA:{' '}
            <strong className="mono">{fmtNum((planner.observed_churn_rate || 0) * 100, 2)}%</strong> · Workers:{' '}
            <strong className="mono">
              {planner.idle_workers ?? 0} idle / {planner.busy_workers ?? 0} busy / {planner.healthy_workers ?? 0} healthy
            </strong>
          </div>
        </div>
        <span className="badge badge-green" style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
          <ShieldCheck size={13} /> Zero-interruption · Operator-isolated
        </span>
      </div>

      {/* Top KPI Grid */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))',
          gap: 10,
          marginBottom: 16,
        }}
      >
        <div style={{ padding: '10px 12px', border: '1px solid var(--border)', borderRadius: 10 }}>
          <div style={{ fontSize: '0.78rem', color: 'var(--ink-muted)' }}>Predicted Demand</div>
          <div className="mono" style={{ fontSize: '1.2rem', fontWeight: 700, marginTop: 4 }}>
            {fmtNum(planner.total_predicted_demand_rpm, 1)} rpm
          </div>
        </div>
        <div style={{ padding: '10px 12px', border: '1px solid var(--border)', borderRadius: 10 }}>
          <div style={{ fontSize: '0.78rem', color: 'var(--ink-muted)' }}>Warm Capacity</div>
          <div className="mono" style={{ fontSize: '1.2rem', fontWeight: 700, marginTop: 4 }}>
            {fmtNum(planner.total_warm_capacity_rpm, 1)} rpm
          </div>
        </div>
        <div style={{ padding: '10px 12px', border: '1px solid var(--border)', borderRadius: 10 }}>
          <div style={{ fontSize: '0.78rem', color: 'var(--ink-muted)' }}>Warm Requests / Cache Hit</div>
          <div className="mono" style={{ fontSize: '1.2rem', fontWeight: 700, marginTop: 4 }}>
            {fmtNum(planner.overall_warm_request_pct, 1)}% / {fmtNum(planner.overall_cache_hit_rate_pct, 1)}%
          </div>
        </div>
        <div style={{ padding: '10px 12px', border: '1px solid var(--border)', borderRadius: 10 }}>
          <div style={{ fontSize: '0.78rem', color: 'var(--ink-muted)' }}>Cold Starts</div>
          <div className="mono" style={{ fontSize: '1.2rem', fontWeight: 700, marginTop: 4 }}>
            {planner.total_cold_starts ?? 0}
          </div>
        </div>
        <div style={{ padding: '10px 12px', border: '1px solid var(--border)', borderRadius: 10 }}>
          <div style={{ fontSize: '0.78rem', color: 'var(--ink-muted)' }}>Wasted Speculative</div>
          <div className="mono" style={{ fontSize: '1.2rem', fontWeight: 700, marginTop: 4 }}>
            {planner.total_wasted_speculative_downloads ?? 0}{' '}
            <span style={{ fontSize: '0.82rem', fontWeight: 500, color: 'var(--ink-muted)' }}>
              ({fmtNum(planner.wasted_speculative_pct, 1)}% · {fmtGb(planner.wasted_speculative_bytes)})
            </span>
          </div>
        </div>
      </div>

      {/* Capacity Shortage Early Warnings */}
      {alerts.length > 0 && (
        <div style={{ marginBottom: 14, display: 'flex', flexDirection: 'column', gap: 8 }}>
          {alerts.map((a, idx) => (
            <div
              key={`${a.key?.model_id}-${idx}`}
              className="alert alert-error"
              style={{ margin: 0, display: 'flex', alignItems: 'flex-start', gap: 8, fontSize: '0.85rem' }}
            >
              <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
              <div>
                <strong>
                  [{String(a.severity || 'warning').toUpperCase()}] {a.key?.model_id} ({a.key?.region}/{a.key?.pool_id}) —{' '}
                  {a.horizon_minutes}m horizon:
                </strong>{' '}
                {a.reason}
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Per-Model Readiness & Target vs Actual Replicas */}
      <div style={{ marginBottom: 14 }}>
        <div style={{ fontSize: '0.85rem', fontWeight: 700, marginBottom: 8, display: 'flex', alignItems: 'center', gap: 6 }}>
          <Cpu size={14} color="var(--purple)" /> Model Readiness &amp; Complete Execution Paths
        </div>
        {models.length === 0 ? (
          <div style={{ fontSize: '0.84rem', color: 'var(--ink-muted)', padding: '8px 0' }}>
            No demand history recorded yet. Send inference requests to start learning hourly, daily, and weekly patterns.
          </div>
        ) : (
          <div style={{ overflowX: 'auto' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.82rem' }}>
              <thead>
                <tr style={{ textAlign: 'left', borderBottom: '1px solid var(--border)', color: 'var(--ink-muted)' }}>
                  <th style={{ padding: '6px 8px' }}>Model / Scope</th>
                  <th style={{ padding: '6px 8px' }}>Readiness</th>
                  <th style={{ padding: '6px 8px' }}>Pred. Demand</th>
                  <th style={{ padding: '6px 8px' }}>Warm Cap</th>
                  <th style={{ padding: '6px 8px' }}>Replicas (Actual / Target)</th>
                  <th style={{ padding: '6px 8px' }}>Shards (DL / Disk / RAM / GPU / Ready)</th>
                  <th style={{ padding: '6px 8px' }}>Hit % / Cold</th>
                </tr>
              </thead>
              <tbody>
                {models.map((m, i) => {
                  const t = m.tiers || {};
                  return (
                    <tr key={`${m.key?.model_id}-${m.key?.region}-${i}`} style={{ borderBottom: '1px solid var(--border)' }}>
                      <td style={{ padding: '7px 8px' }}>
                        <div className="mono" style={{ fontWeight: 600 }}>{m.key?.model_id}</div>
                        <div style={{ fontSize: '0.75rem', color: 'var(--ink-muted)' }}>
                          {m.key?.backend} · {m.key?.region} · {m.key?.pool_id}
                        </div>
                      </td>
                      <td style={{ padding: '7px 8px' }}>
                        <span className={readinessBadgeClass(m.readiness_state)}>{m.readiness_state}</span>
                      </td>
                      <td className="mono" style={{ padding: '7px 8px' }}>
                        {fmtNum(m.predicted_demand_rpm, 1)} rpm
                        <div style={{ fontSize: '0.73rem', color: 'var(--ink-muted)' }}>
                          15m ×{fmtNum(m.seasonal_factor_next_15m, 2)} · upper {fmtNum(m.predicted_upper_rpm, 1)}
                        </div>
                      </td>
                      <td className="mono" style={{ padding: '7px 8px' }}>
                        {fmtNum(m.warm_inference_capacity_rpm, 1)} rpm
                      </td>
                      <td className="mono" style={{ padding: '7px 8px' }}>
                        <strong>{m.actual_ready_replicas}</strong> / {m.target_replicas}
                        {m.partial_replicas_in_progress > 0 && (
                          <span style={{ color: 'var(--ink-muted)' }}> (+{m.partial_replicas_in_progress} partial)</span>
                        )}
                      </td>
                      <td className="mono" style={{ padding: '7px 8px' }}>
                        {t.downloaded ?? 0} / {t.disk_cached ?? 0} / {t.ram_resident ?? 0} / {t.gpu_resident ?? 0} /{' '}
                        <strong>{t.execution_ready ?? 0}</strong>
                      </td>
                      <td className="mono" style={{ padding: '7px 8px' }}>
                        {fmtNum(m.cache_hit_rate_pct, 1)}% · {m.cold_starts} cold
                        {m.cold_start_ms_avg > 0 && ` (${fmtNum(m.cold_start_ms_avg, 0)}ms)`}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Upcoming Preload Operations & Recent Placement/Eviction Decision Reasons */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: 14 }}>
        <div>
          <div style={{ fontSize: '0.84rem', fontWeight: 700, marginBottom: 6, display: 'flex', alignItems: 'center', gap: 6 }}>
            <ArrowDownToLine size={14} color="var(--purple)" /> Upcoming Preload Operations ({upcoming.length})
          </div>
          {upcoming.length === 0 ? (
            <div style={{ fontSize: '0.82rem', color: 'var(--ink-muted)' }}>Fleet residency is balanced; no queued preloads.</div>
          ) : (
            <ul style={{ margin: 0, paddingLeft: 16, fontSize: '0.8rem', display: 'flex', flexDirection: 'column', gap: 5 }}>
              {upcoming.slice(0, 6).map((a) => (
                <li key={a.action_id}>
                  <span className="mono" style={{ fontWeight: 600 }}>
                    [{a.kind}] {a.model_id} P{a.piece_index} → {a.worker_id}
                  </span>
                  <div style={{ color: 'var(--ink-muted)', fontSize: '0.76rem' }}>{a.reason}</div>
                </li>
              ))}
            </ul>
          )}
        </div>

        <div>
          <div style={{ fontSize: '0.84rem', fontWeight: 700, marginBottom: 6, display: 'flex', alignItems: 'center', gap: 6 }}>
            <Activity size={14} color="var(--purple)" /> Placement &amp; Eviction Reasons ({decisions.length})
          </div>
          {decisions.length === 0 ? (
            <div style={{ fontSize: '0.82rem', color: 'var(--ink-muted)' }}>No placement or eviction actions recorded yet.</div>
          ) : (
            <ul style={{ margin: 0, paddingLeft: 16, fontSize: '0.8rem', display: 'flex', flexDirection: 'column', gap: 5 }}>
              {decisions.slice(0, 6).map((d, i) => (
                <li key={`${d.at_unix_s}-${d.worker_id}-${i}`}>
                  <span className="mono" style={{ fontWeight: 600 }}>
                    {d.kind === 'evict' ? <Flame size={11} style={{ verticalAlign: 'middle' }} /> : null} [{d.kind}]{' '}
                    {d.model_id} P{d.piece_index} ({d.region})
                  </span>
                  <div style={{ color: 'var(--ink-muted)', fontSize: '0.76rem' }}>{d.reason}</div>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </div>
  );
}

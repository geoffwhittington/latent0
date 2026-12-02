import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { ArrowRight, FolderKanban, RefreshCw, Server } from 'lucide-react';
import DashboardLayout from '../components/DashboardLayout';
import { useAuth } from '../context/AuthContext';
import { listWorkerGroups, listWorkers, networkStreamUrl, updateWorker } from '../utils/api';

function stateBadge(state) {
  switch (state) {
    case 'available':
    case 'online':
      return 'badge-green';
    case 'busy':
      return 'badge-purple';
    case 'paused':
      return 'badge-amber';
    default:
      return 'badge-gray';
  }
}

function fmtSeen(ts) {
  if (!ts) return 'never';
  const diffS = Math.max(0, Math.round((Date.now() - new Date(ts).getTime()) / 1000));
  if (diffS < 5) return 'just now';
  if (diffS < 60) return `${diffS}s ago`;
  if (diffS < 3600) return `${Math.floor(diffS / 60)}m ago`;
  return `${Math.floor(diffS / 3600)}h ago`;
}

export default function WorkersPage() {
  const { session } = useAuth();
  const [searchParams, setSearchParams] = useSearchParams();
  const tab = searchParams.get('tab') === 'groups' ? 'groups' : 'workers';
  const [workers, setWorkers] = useState([]);
  const [groups, setGroups] = useState([]);
  const [loading, setLoading] = useState(true);
  const [live, setLive] = useState(false);
  const [error, setError] = useState('');
  const refreshTimerRef = useRef(null);

  const loadData = useCallback(async (opts = {}) => {
    if (!session?.userToken) return;
    const silent = Boolean(opts && opts.silent);
    if (!silent) {
      setLoading(true);
      setError('');
    }
    try {
      const [wRes, gRes] = await Promise.all([
        listWorkers(session.userToken),
        listWorkerGroups(session.userToken),
      ]);
      setWorkers(wRes?.data || []);
      setGroups(gRes?.data || []);
      if (silent) setError('');
    } catch (err) {
      if (!silent) setError(err.message);
    } finally {
      if (!silent) setLoading(false);
    }
  }, [session?.userToken]);

  useEffect(() => {
    loadData();
    const triggerSilent = () => {
      if (refreshTimerRef.current) return;
      refreshTimerRef.current = setTimeout(() => {
        refreshTimerRef.current = null;
        if (typeof document === 'undefined' || document.visibilityState !== 'hidden') {
          loadData({ silent: true });
        }
      }, 200);
    };
    const poll = setInterval(() => {
      if (typeof document === 'undefined' || document.visibilityState !== 'hidden') {
        loadData({ silent: true });
      }
    }, 3000);
    let es;
    if (typeof EventSource !== 'undefined') {
      es = new EventSource(networkStreamUrl());
      const onEv = () => {
        setLive(true);
        triggerSilent();
      };
      es.addEventListener('workers', onEv);
      es.addEventListener('summary', onEv);
      es.onerror = () => setLive(false);
    }
    return () => {
      clearInterval(poll);
      if (es) es.close();
      if (refreshTimerRef.current) {
        clearTimeout(refreshTimerRef.current);
        refreshTimerRef.current = null;
      }
    };
  }, [loadData]);

  const handleAssignGroup = async (wId, nextGroupId) => {
    setError('');
    try {
      await updateWorker(session.userToken, wId, { group_id: nextGroupId });
      await loadData();
    } catch (err) {
      setError(err.message);
    }
  };

  return (
    <DashboardLayout>
      <div className="dash-status-header">
        <div>
          <h1 style={{ fontSize: '1.5rem' }}>Workers</h1>
          <div style={{ fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
            Manage your compute workers and group assignments.
          </div>
        </div>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
          <div style={{ display: 'inline-flex', padding: 3, borderRadius: 10, background: 'var(--surface-soft)', border: '1px solid var(--border)' }}>
            <button
              type="button"
              className={`btn btn-sm ${tab === 'workers' ? 'btn-primary' : 'btn-ghost'}`}
              onClick={() => setSearchParams({})}
            >
              Workers ({workers.length})
            </button>
            <button
              type="button"
              className={`btn btn-sm ${tab === 'groups' ? 'btn-primary' : 'btn-ghost'}`}
              onClick={() => setSearchParams({ tab: 'groups' })}
            >
              Groups ({groups.length})
            </button>
          </div>
          <span className={`badge ${live ? 'badge-green' : 'badge-gray'}`}>
            <span className="live-dot" style={{ background: live ? 'var(--mint)' : 'var(--ink-subtle)' }} />
            {live ? 'Live' : 'Auto-refresh'}
          </span>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => loadData()}
            disabled={loading}
          >
            <RefreshCw size={14} /> Refresh
          </button>
        </div>
      </div>

      {error && <div className="alert alert-error">{error}</div>}

      {loading ? (
        <p style={{ color: 'var(--ink-muted)' }}>Loading...</p>
      ) : tab === 'groups' ? (
        groups.length === 0 ? (
          <div className="card" style={{ textAlign: 'center', padding: '40px 24px' }}>
            <FolderKanban size={30} color="var(--purple)" style={{ marginBottom: 12 }} />
            <h2 style={{ fontSize: '1.2rem', marginBottom: 8 }}>No groups yet</h2>
            <p style={{ color: 'var(--ink-muted)', maxWidth: '46ch', margin: '0 auto 20px' }}>
              Pass <code>--group &quot;My Group&quot;</code> when running{' '}
              <code>latent0 contribute</code> in the CLI to automatically group machines together.
            </p>
            <Link to="/cli" className="btn btn-primary">
              See CLI options
            </Link>
          </div>
        ) : (
          <div className="grid-2" style={{ gap: 14 }}>
            {groups.map((g) => (
              <div key={g.id} className="card-flat">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                  <strong style={{ fontSize: '1.02rem' }}>{g.name}</strong>
                  <span className="badge badge-purple">{g.summary?.total_workers ?? 0} workers</span>
                </div>
                {g.description && (
                  <p style={{ margin: '0 0 8px', fontSize: '0.86rem', color: 'var(--ink-muted)' }}>
                    {g.description}
                  </p>
                )}
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '0.82rem', color: 'var(--ink-muted)' }}>
                  <span>
                    {g.summary?.online_workers ?? 0} online · {g.summary?.busy_workers ?? 0} busy ·{' '}
                    {g.summary?.total_session_slots ?? 0} slots
                  </span>
                  <Link
                    to={`/dashboard/groups/${g.id}`}
                    style={{ color: 'var(--purple)', fontWeight: 600 }}
                  >
                    Details <ArrowRight size={13} style={{ verticalAlign: 'middle' }} />
                  </Link>
                </div>
              </div>
            ))}
          </div>
        )
      ) : workers.length === 0 ? (
        <div className="card" style={{ textAlign: 'center', padding: '40px 24px' }}>
          <Server size={30} color="var(--purple)" style={{ marginBottom: 12 }} />
          <h2 style={{ fontSize: '1.2rem', marginBottom: 8 }}>No workers connected yet</h2>
          <p style={{ color: 'var(--ink-muted)', maxWidth: '46ch', margin: '0 auto 20px' }}>
            Machines appear here automatically when you run <code>latent0 contribute</code> in the CLI
            or turn on sharing in the Desktop app.
          </p>
          <div style={{ display: 'flex', gap: 10, justifyContent: 'center', flexWrap: 'wrap' }}>
            <Link to="/cli" className="btn btn-primary">
              Use the CLI
            </Link>
            <Link to="/desktop" className="btn btn-secondary">
              Desktop App
            </Link>
          </div>
        </div>
      ) : (
        <div className="grid-2" style={{ gap: 14 }}>
          {workers.map((w) => (
            <div key={w.worker_id} className="card-flat">
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: 10,
                  marginBottom: 8,
                }}
              >
                <Link
                  to={`/dashboard/workers/${encodeURIComponent(w.worker_id)}`}
                  style={{ fontWeight: 700, fontSize: '1.02rem' }}
                >
                  {w.display_name || w.worker_id}
                </Link>
                <span className={`badge ${stateBadge(w.state)}`}>{w.state}</span>
              </div>

              <div style={{ fontSize: '0.82rem', color: 'var(--ink-muted)', marginBottom: 10 }}>
                <span className="mono">{w.worker_id}</span>
                {w.session_slots != null ? ` · ${w.active_sessions ?? 0}/${w.session_slots} slots` : ''}
                {w.last_seen_at ? ` · seen ${fmtSeen(w.last_seen_at)}` : ' · Awaiting connection'}
              </div>
              {Array.isArray(w.warm_models) && w.warm_models.length > 0 && (
                <div style={{ fontSize: '0.78rem', color: 'var(--ink-subtle)', marginBottom: 10 }}>
                  Cached: {w.warm_models.slice(0, 2).map((m) => m.model).join(', ')}
                </div>
              )}

              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: 10,
                  flexWrap: 'wrap',
                  paddingTop: 10,
                  borderTop: '1px solid var(--border)',
                }}
              >
                <select
                  aria-label={`Group for ${w.display_name || w.worker_id}`}
                  className="select"
                  style={{ width: 'auto', minWidth: 140, padding: '6px 10px', fontSize: '0.84rem' }}
                  value={w.group_id || ''}
                  onChange={(e) => handleAssignGroup(w.worker_id, e.target.value)}
                >
                  <option value="">Ungrouped</option>
                  {groups.map((g) => (
                    <option key={g.id} value={g.id}>
                      {g.name}
                    </option>
                  ))}
                </select>

                <Link
                  to={`/dashboard/workers/${encodeURIComponent(w.worker_id)}`}
                  className="btn btn-secondary btn-sm"
                >
                  Open <ArrowRight size={13} />
                </Link>
              </div>
            </div>
          ))}
        </div>
      )}
    </DashboardLayout>
  );
}

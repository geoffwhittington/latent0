import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { ArrowLeft, Check, Copy, KeyRound, Pause, Play, RefreshCw, RotateCw } from 'lucide-react';
import DashboardLayout from '../components/DashboardLayout';
import SecretTokenField, { maskSecret } from '../components/SecretTokenField';
import { useAuth } from '../context/AuthContext';
import {
  getWorker,
  listWorkerGroups,
  networkStreamUrl,
  rotateWorkerToken,
  updateWorker,
} from '../utils/api';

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

export default function WorkerDetailPage() {
  const { id } = useParams();
  const { session } = useAuth();

  const [worker, setWorker] = useState(null);
  const [groups, setGroups] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [copiedCmd, setCopiedCmd] = useState(false);
  const [revealToken, setRevealToken] = useState(false);
  const [rotating, setRotating] = useState(false);
  const refreshTimerRef = useRef(null);

  const loadWorker = useCallback(async (opts = {}) => {
    if (!session?.userToken || !id) return;
    const silent = Boolean(opts && opts.silent);
    if (!silent) {
      setLoading(true);
      setError('');
    }
    try {
      const [wData, gData] = await Promise.all([
        getWorker(session.userToken, id),
        listWorkerGroups(session.userToken),
      ]);
      setWorker(wData);
      setGroups(gData?.data || []);
      if (silent) setError('');
    } catch (err) {
      if (!silent) setError(err.message);
    } finally {
      if (!silent) setLoading(false);
    }
  }, [session?.userToken, id]);

  useEffect(() => {
    loadWorker();
    const triggerSilent = () => {
      if (refreshTimerRef.current) return;
      refreshTimerRef.current = setTimeout(() => {
        refreshTimerRef.current = null;
        if (typeof document === 'undefined' || document.visibilityState !== 'hidden') {
          loadWorker({ silent: true });
        }
      }, 250);
    };
    const poll = setInterval(() => {
      if (typeof document === 'undefined' || document.visibilityState !== 'hidden') {
        loadWorker({ silent: true });
      }
    }, 3000);
    let es;
    if (typeof EventSource !== 'undefined') {
      es = new EventSource(networkStreamUrl());
      es.addEventListener('workers', triggerSilent);
      es.addEventListener('summary', triggerSilent);
    }
    return () => {
      clearInterval(poll);
      if (es) es.close();
      if (refreshTimerRef.current) {
        clearTimeout(refreshTimerRef.current);
        refreshTimerRef.current = null;
      }
    };
  }, [loadWorker]);

  const handleGroupChange = async (nextGroupId) => {
    setError('');
    try {
      await updateWorker(session.userToken, worker.worker_id, { group_id: nextGroupId });
      await loadWorker();
    } catch (err) {
      setError(err.message);
    }
  };

  const handleTogglePause = async () => {
    setError('');
    const nextState = worker.state === 'paused' ? 'available' : 'paused';
    try {
      await updateWorker(session.userToken, worker.worker_id, { state: nextState });
      await loadWorker();
    } catch (err) {
      setError(err.message);
    }
  };

  const handleRotateToken = async () => {
    setError('');
    setRotating(true);
    try {
      await rotateWorkerToken(session.userToken, worker.worker_id);
      setRevealToken(false);
      await loadWorker();
    } catch (err) {
      setError(err.message);
    } finally {
      setRotating(false);
    }
  };

  return (
    <DashboardLayout>
      <div style={{ marginBottom: 14 }}>
        <Link
          to="/dashboard/workers"
          style={{
            fontSize: '0.88rem',
            color: 'var(--ink-muted)',
            display: 'inline-flex',
            alignItems: 'center',
            gap: 6,
          }}
        >
          <ArrowLeft size={14} /> Back to Workers
        </Link>
      </div>

      {error && <div className="alert alert-error">{error}</div>}

      {worker && worker.state === 'offline' && !worker.endpoint_url && (
        <div className="alert alert-info">
          <strong>Waiting for connection:</strong> Copy your contributor token below and run the
          command on your machine to bring this worker online.
        </div>
      )}

      {loading && !worker ? (
        <p style={{ color: 'var(--ink-muted)' }}>Loading worker...</p>
      ) : worker ? (
        <>
          <div className="dash-status-header">
            <div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
                <h1 style={{ fontSize: '1.55rem' }}>
                  {worker.display_name || worker.worker_id}
                </h1>
                <span className={`badge ${stateBadge(worker.state)}`}>{worker.state}</span>
              </div>
              <div className="mono" style={{ fontSize: '0.84rem', color: 'var(--ink-muted)', marginTop: 4 }}>
                {worker.worker_id}
              </div>
            </div>

            <div style={{ display: 'flex', gap: 8 }}>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={handleTogglePause}
              >
                {worker.state === 'paused' ? <Play size={14} /> : <Pause size={14} />}
                {worker.state === 'paused' ? 'Resume' : 'Pause'}
              </button>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={loadWorker}
                disabled={loading}
              >
                <RefreshCw size={14} /> Refresh
              </button>
            </div>
          </div>

          <div className="grid-2" style={{ gap: 16, marginBottom: 18 }}>
            <div className="card-flat">
              <div style={{ fontSize: '0.82rem', color: 'var(--ink-muted)', fontWeight: 600, marginBottom: 8 }}>
                Group Assignment
              </div>
              <select
                className="select"
                value={worker.group_id || ''}
                onChange={(e) => handleGroupChange(e.target.value)}
              >
                <option value="">Ungrouped</option>
                {groups.map((g) => (
                  <option key={g.id} value={g.id}>
                    {g.name}
                  </option>
                ))}
              </select>
              {worker.group_id && (
                <div style={{ marginTop: 8 }}>
                  <Link
                    to={`/dashboard/groups/${worker.group_id}`}
                    style={{ fontSize: '0.84rem', color: 'var(--purple)', fontWeight: 600 }}
                  >
                    Open group summary →
                  </Link>
                </div>
              )}
            </div>

            <div className="card-flat">
              <div style={{ fontSize: '0.82rem', color: 'var(--ink-muted)', fontWeight: 600, marginBottom: 8 }}>
                Connection &amp; Capacity
              </div>
              <div style={{ fontSize: '0.88rem', marginBottom: 4 }}>
                Endpoint:{' '}
                {worker.endpoint_url ? (
                  <code className="mono">{worker.endpoint_url}</code>
                ) : (
                  <span style={{ color: 'var(--ink-muted)' }}>Awaiting CLI/app connection</span>
                )}
              </div>
              <div style={{ fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
                Sessions: {worker.active_sessions} / {worker.session_slots}
              </div>
            </div>
          </div>

          <div className="card-flat" style={{ marginBottom: 18 }}>
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: 10,
                flexWrap: 'wrap',
                marginBottom: 10,
              }}
            >
              <h2 style={{ fontSize: '1.08rem', display: 'flex', alignItems: 'center', gap: 8 }}>
                <KeyRound size={17} color="var(--purple)" />
                Worker Contributor Token
              </h2>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={handleRotateToken}
                disabled={rotating}
              >
                <RotateCw size={13} />
                {rotating ? 'Rotating...' : 'Rotate token'}
              </button>
            </div>

            {worker.contributor_token ? (
              <>
                <SecretTokenField
                  value={worker.contributor_token}
                  copyLabel="Copy Token"
                  revealed={revealToken}
                  onToggleReveal={setRevealToken}
                  style={{ marginBottom: 12 }}
                />
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                  <div style={{ fontSize: '0.84rem', color: 'var(--ink-muted)' }}>
                    Run this worker node with the unified <code>latent0</code> binary:
                  </div>
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={async () => {
                      const cmd = `LATENT0_CONTRIBUTE_TOKEN=${worker.contributor_token} \\\nlatent0 contribute --name "${worker.display_name || worker.worker_id}"`;
                      try {
                        await navigator.clipboard.writeText(cmd);
                        setCopiedCmd(true);
                        setTimeout(() => setCopiedCmd(false), 1600);
                      } catch {
                        // ignore
                      }
                    }}
                  >
                    {copiedCmd ? <Check size={13} color="var(--mint)" /> : <Copy size={13} />}
                    {copiedCmd ? 'Copied' : 'Copy command'}
                  </button>
                </div>
                <pre className="code-box" style={{ marginTop: 0 }}>
                  <code>{`LATENT0_CONTRIBUTE_TOKEN=${revealToken ? worker.contributor_token : maskSecret(worker.contributor_token)} \\
latent0 contribute --name "${worker.display_name || worker.worker_id}"`}</code>
                </pre>
              </>
            ) : (
              <div style={{ fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
                No token stored for this worker (it was registered before per-worker tokens were
                enabled). Click <strong>Rotate token</strong> above to generate one.
              </div>
            )}
          </div>

          {Array.isArray(worker.warm_models) && worker.warm_models.length > 0 && (
            <div className="card-flat">
              <h2 style={{ fontSize: '1.05rem', marginBottom: 10 }}>Warm Model Shards</h2>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                {worker.warm_models.map((m, idx) => (
                  <div key={idx} style={{ fontSize: '0.86rem', color: 'var(--ink-muted)' }}>
                    <strong style={{ color: 'var(--ink)' }}>{m.model}</strong> · layers{' '}
                    {m.piece_start}..{m.piece_end}
                  </div>
                ))}
              </div>
            </div>
          )}
        </>
      ) : null}
    </DashboardLayout>
  );
}

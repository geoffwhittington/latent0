import React, { useCallback, useEffect, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { ArrowLeft, Pause, Play, Plus, RefreshCw, UserMinus } from 'lucide-react';
import DashboardLayout from '../components/DashboardLayout';
import { useAuth } from '../context/AuthContext';
import { getWorkerGroup, listWorkers, updateWorker } from '../utils/api';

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

export default function GroupDetailPage() {
  const { id } = useParams();
  const { session } = useAuth();

  const [group, setGroup] = useState(null);
  const [allWorkers, setAllWorkers] = useState([]);
  const [selectedWorker, setSelectedWorker] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const loadGroup = useCallback(async () => {
    if (!session?.userToken || !id) return;
    setLoading(true);
    setError('');
    try {
      const [gData, wData] = await Promise.all([
        getWorkerGroup(session.userToken, id),
        listWorkers(session.userToken),
      ]);
      setGroup(gData);
      setAllWorkers(wData?.data || []);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, [session?.userToken, id]);

  useEffect(() => {
    loadGroup();
  }, [loadGroup]);

  const availableToAdd = allWorkers.filter((w) => w.group_id !== id);

  const handleAddWorker = async (e) => {
    e.preventDefault();
    if (!selectedWorker) return;
    setError('');
    try {
      await updateWorker(session.userToken, selectedWorker, { group_id: id });
      setSelectedWorker('');
      await loadGroup();
    } catch (err) {
      setError(err.message);
    }
  };

  const handleRemoveFromGroup = async (workerId) => {
    setError('');
    try {
      await updateWorker(session.userToken, workerId, { group_id: '' });
      await loadGroup();
    } catch (err) {
      setError(err.message);
    }
  };

  const handleTogglePause = async (worker) => {
    setError('');
    const nextState = worker.state === 'paused' ? 'available' : 'paused';
    try {
      await updateWorker(session.userToken, worker.worker_id, { state: nextState });
      await loadGroup();
    } catch (err) {
      setError(err.message);
    }
  };

  return (
    <DashboardLayout>
      <div style={{ marginBottom: 14 }}>
        <Link
          to="/dashboard/groups"
          style={{
            fontSize: '0.88rem',
            color: 'var(--ink-muted)',
            display: 'inline-flex',
            alignItems: 'center',
            gap: 6,
          }}
        >
          <ArrowLeft size={14} /> Back to Groups
        </Link>
      </div>

      {error && <div className="alert alert-error">{error}</div>}

      {loading && !group ? (
        <p style={{ color: 'var(--ink-muted)' }}>Loading group summary...</p>
      ) : group ? (
        <>
          <div className="dash-status-header">
            <div>
              <h1 style={{ fontSize: '1.55rem' }}>{group.name}</h1>
              {group.description && (
                <div style={{ fontSize: '0.9rem', color: 'var(--ink-muted)', marginTop: 2 }}>
                  {group.description}
                </div>
              )}
            </div>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={loadGroup}
              disabled={loading}
            >
              <RefreshCw size={14} /> Refresh
            </button>
          </div>

          <div className="grid-4" style={{ marginBottom: 20 }}>
            <div className="card-flat">
              <div style={{ fontSize: '0.8rem', color: 'var(--ink-muted)', fontWeight: 600 }}>
                Total Workers
              </div>
              <div className="dash-metric-value">{group.summary.total_workers}</div>
            </div>
            <div className="card-flat">
              <div style={{ fontSize: '0.8rem', color: 'var(--ink-muted)', fontWeight: 600 }}>
                Online / Available
              </div>
              <div className="dash-metric-value" style={{ color: 'var(--mint)' }}>
                {group.summary.online_workers}
              </div>
            </div>
            <div className="card-flat">
              <div style={{ fontSize: '0.8rem', color: 'var(--ink-muted)', fontWeight: 600 }}>
                Busy / Paused
              </div>
              <div className="dash-metric-value">
                {group.summary.busy_workers} / {group.summary.paused_workers}
              </div>
            </div>
            <div className="card-flat">
              <div style={{ fontSize: '0.8rem', color: 'var(--ink-muted)', fontWeight: 600 }}>
                Session Capacity
              </div>
              <div className="dash-metric-value">
                {group.summary.active_sessions}/{group.summary.total_session_slots}
              </div>
            </div>
          </div>

          <div className="card-flat" style={{ marginBottom: 20 }}>
            <h2 style={{ fontSize: '1.02rem', marginBottom: 10 }}>Add worker to this group</h2>
            <form
              onSubmit={handleAddWorker}
              style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}
            >
              <select
                className="select"
                style={{ flex: 1, minWidth: 220 }}
                value={selectedWorker}
                onChange={(e) => setSelectedWorker(e.target.value)}
              >
                <option value="">Select an existing worker...</option>
                {availableToAdd.map((w) => (
                  <option key={w.worker_id} value={w.worker_id}>
                    {w.display_name || w.worker_id}
                    {w.group_name ? ` (currently in ${w.group_name})` : ' (ungrouped)'}
                  </option>
                ))}
              </select>
              <button
                type="submit"
                className="btn btn-primary btn-sm"
                disabled={!selectedWorker}
              >
                <Plus size={14} /> Add to group
              </button>
            </form>
          </div>

          <h2 style={{ fontSize: '1.1rem', marginBottom: 12 }}>
            Workers in {group.name} ({group.workers.length})
          </h2>

          {group.workers.length === 0 ? (
            <div className="card-flat" style={{ color: 'var(--ink-muted)' }}>
              No workers assigned to this group yet. Select one above or assign workers from the{' '}
              <Link to="/dashboard/workers" style={{ color: 'var(--purple)', fontWeight: 600 }}>
                Devices
              </Link>{' '}
              page.
            </div>
          ) : (
            <div className="grid-2" style={{ gap: 12 }}>
              {group.workers.map((w) => (
                <div key={w.worker_id} className="card-flat">
                  <div
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      marginBottom: 8,
                    }}
                  >
                    <div>
                      <Link
                        to={`/dashboard/workers/${encodeURIComponent(w.worker_id)}`}
                        style={{ fontWeight: 700 }}
                      >
                        {w.display_name || w.worker_id}
                      </Link>
                      {w.display_name && (
                        <div className="mono" style={{ fontSize: '0.78rem', color: 'var(--ink-muted)' }}>
                          {w.worker_id}
                        </div>
                      )}
                    </div>
                    <span className={`badge ${stateBadge(w.state)}`}>{w.state}</span>
                  </div>

                  <div style={{ fontSize: '0.82rem', color: 'var(--ink-muted)', marginBottom: 8 }}>
                    Slots: {w.active_sessions}/{w.session_slots} ·{' '}
                    {w.endpoint_url ? (
                      <code className="mono">{w.endpoint_url}</code>
                    ) : (
                      'Awaiting connection'
                    )}
                  </div>

                  {Array.isArray(w.warm_models) && w.warm_models.length > 0 && (
                    <div style={{ fontSize: '0.8rem', color: 'var(--ink-muted)', marginBottom: 8 }}>
                      Warm shards: {w.warm_models.map((m) => m.model).join(', ')}
                    </div>
                  )}

                  <div
                    style={{
                      display: 'flex',
                      justifyContent: 'flex-end',
                      gap: 8,
                      paddingTop: 8,
                      borderTop: '1px solid var(--border)',
                    }}
                  >
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => handleTogglePause(w)}
                    >
                      {w.state === 'paused' ? <Play size={13} /> : <Pause size={13} />}
                      {w.state === 'paused' ? 'Resume' : 'Pause'}
                    </button>
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      onClick={() => handleRemoveFromGroup(w.worker_id)}
                    >
                      <UserMinus size={13} /> Remove
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </>
      ) : null}
    </DashboardLayout>
  );
}

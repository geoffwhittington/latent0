import React, { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowRight, FolderKanban, Plus, RefreshCw, Trash2 } from 'lucide-react';
import DashboardLayout from '../components/DashboardLayout';
import { useAuth } from '../context/AuthContext';
import {
  createWorkerGroup,
  deleteWorkerGroup,
  listWorkerGroups,
} from '../utils/api';

export default function GroupsPage() {
  const { session } = useAuth();
  const [groups, setGroups] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const [creating, setCreating] = useState(false);

  const loadGroups = useCallback(async () => {
    if (!session?.userToken) return;
    setLoading(true);
    setError('');
    try {
      const res = await listWorkerGroups(session.userToken);
      setGroups(res?.data || []);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, [session?.userToken]);

  useEffect(() => {
    loadGroups();
  }, [loadGroups]);

  const handleCreate = async (e) => {
    e.preventDefault();
    setError('');
    if (!name.trim()) {
      setError('Group name is required.');
      return;
    }
    setCreating(true);
    try {
      await createWorkerGroup(session.userToken, {
        name: name.trim(),
        description: description.trim(),
      });
      setName('');
      setDescription('');
      await loadGroups();
    } catch (err) {
      setError(err.message);
    } finally {
      setCreating(false);
    }
  };

  const handleDelete = async (id, groupName) => {
    if (!window.confirm(`Delete group "${groupName}"? Workers in it will become ungrouped.`)) {
      return;
    }
    setError('');
    try {
      await deleteWorkerGroup(session.userToken, id);
      await loadGroups();
    } catch (err) {
      setError(err.message);
    }
  };

  return (
    <DashboardLayout>
      <div className="dash-status-header">
        <div>
          <h1 style={{ fontSize: '1.5rem' }}>Worker Groups</h1>
          <div style={{ fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
            Organize workers into pools and inspect group-level summaries.
          </div>
        </div>
        <button
          type="button"
          className="btn btn-secondary btn-sm"
          onClick={loadGroups}
          disabled={loading}
        >
          <RefreshCw size={14} /> Refresh
        </button>
      </div>

      {error && <div className="alert alert-error">{error}</div>}

      <div className="card-flat" style={{ marginBottom: 22 }}>
        <h2 style={{ fontSize: '1.08rem', marginBottom: 12 }}>Create a group</h2>
        <form onSubmit={handleCreate}>
          <div className="grid-2" style={{ gap: 12 }}>
            <div className="field" style={{ marginBottom: 8 }}>
              <label htmlFor="groupName">Group Name *</label>
              <input
                id="groupName"
                type="text"
                className="input"
                placeholder="e.g. Helsinki Cluster"
                value={name}
                onChange={(e) => setName(e.target.value)}
              />
            </div>
            <div className="field" style={{ marginBottom: 8 }}>
              <label htmlFor="groupDesc">Description (optional)</label>
              <input
                id="groupDesc"
                type="text"
                className="input"
                placeholder="e.g. Home lab + office GPU boxes"
                value={description}
                onChange={(e) => setDescription(e.target.value)}
              />
            </div>
          </div>
          <button type="submit" className="btn btn-primary btn-sm" disabled={creating}>
            <Plus size={15} />
            {creating ? 'Creating...' : 'Create group'}
          </button>
        </form>
      </div>

      {loading ? (
        <p style={{ color: 'var(--ink-muted)' }}>Loading groups...</p>
      ) : groups.length === 0 ? (
        <div className="card-flat" style={{ color: 'var(--ink-muted)' }}>
          No worker groups yet. Create one above to start grouping your devices.
        </div>
      ) : (
        <div className="grid-2" style={{ gap: 14 }}>
          {groups.map((g) => (
            <div key={g.id} className="card-flat">
              <div
                style={{
                  display: 'flex',
                  alignItems: 'flex-start',
                  justifyContent: 'space-between',
                  gap: 10,
                  marginBottom: 8,
                }}
              >
                <div>
                  <Link
                    to={`/dashboard/groups/${g.id}`}
                    style={{
                      fontWeight: 700,
                      fontSize: '1.05rem',
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: 7,
                      color: 'var(--ink)',
                    }}
                  >
                    <FolderKanban size={17} color="var(--purple)" />
                    {g.name}
                  </Link>
                  {g.description && (
                    <div style={{ fontSize: '0.84rem', color: 'var(--ink-muted)', marginTop: 3 }}>
                      {g.description}
                    </div>
                  )}
                </div>
                <span className="badge badge-purple">{g.summary.total_workers} workers</span>
              </div>

              <div
                style={{
                  display: 'flex',
                  flexWrap: 'wrap',
                  gap: 8,
                  margin: '12px 0',
                  fontSize: '0.82rem',
                }}
              >
                <span className="badge badge-green">{g.summary.online_workers} online</span>
                <span className="badge badge-purple">{g.summary.busy_workers} busy</span>
                <span className="badge badge-amber">{g.summary.paused_workers} paused</span>
                <span className="badge badge-gray">{g.summary.offline_workers} offline</span>
              </div>

              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  paddingTop: 10,
                  borderTop: '1px solid var(--border)',
                }}
              >
                <span style={{ fontSize: '0.82rem', color: 'var(--ink-muted)' }}>
                  Slots: {g.summary.active_sessions}/{g.summary.total_session_slots} active
                </span>
                <div style={{ display: 'flex', gap: 8 }}>
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={() => handleDelete(g.id, g.name)}
                    aria-label={`Delete ${g.name}`}
                  >
                    <Trash2 size={14} color="var(--danger)" />
                  </button>
                  <Link to={`/dashboard/groups/${g.id}`} className="btn btn-secondary btn-sm">
                    Summary <ArrowRight size={14} />
                  </Link>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}
    </DashboardLayout>
  );
}

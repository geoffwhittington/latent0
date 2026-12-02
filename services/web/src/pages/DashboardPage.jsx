import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowRight, Cpu, FolderKanban, Monitor, Power, RefreshCw, Shield } from 'lucide-react';
import DashboardLayout from '../components/DashboardLayout';
import PoolStatsSummaryCard from '../components/PoolStatsSummaryCard';
import ResidencyPlannerCard from '../components/ResidencyPlannerCard';
import { useAuth } from '../context/AuthContext';
import { useDeployment } from '../context/DeploymentContext';
import {
  getLocalRuntimeStatus,
  getNetworkPlanner,
  getPoolSummary,
  listPools,
  listWorkers,
  networkStreamUrl,
  updateContributionPolicy,
  updateLocalRuntime,
} from '../utils/api';

export default function DashboardPage() {
  const { session, me } = useAuth();
  const { isLocal, isDesktop, selectedPoolSlug, setSelectedPoolSlug } = useDeployment();

  const [pools, setPools] = useState([]);
  const [summary, setSummary] = useState(null);
  const [workers, setWorkers] = useState([]);
  const [runtime, setRuntime] = useState(null);
  const [planner, setPlanner] = useState(null);
  const [loading, setLoading] = useState(true);
  const [live, setLive] = useState(false);
  const [error, setError] = useState('');
  const refreshTimerRef = useRef(null);

  const loadData = useCallback(async (opts = {}) => {
    const silent = Boolean(opts && opts.silent);
    if (!silent) {
      setLoading(true);
      setError('');
    }
    try {
      const [pRes, wRes, rtRes, plRes] = await Promise.all([
        listPools(session?.userToken || null).catch(() => ({ data: [] })),
        listWorkers(session?.userToken || null).catch(() => ({ data: [] })),
        isLocal || isDesktop ? getLocalRuntimeStatus(session?.userToken || null).catch(() => null) : Promise.resolve(null),
        getNetworkPlanner().catch(() => null),
      ]);
      const poolList = pRes?.data || [];
      setPools(poolList);
      setWorkers(wRes?.data || []);
      if (rtRes) setRuntime(rtRes);
      if (plRes) setPlanner(plRes);

      const slug = selectedPoolSlug && poolList.some((p) => p.slug === selectedPoolSlug)
        ? selectedPoolSlug
        : poolList[0]?.slug || (isLocal || isDesktop ? 'personal' : '');
      if (slug) {
        setSelectedPoolSlug(slug);
        const sum = await getPoolSummary(session?.userToken || null, slug).catch(() => null);
        setSummary(sum);
      } else {
        setSelectedPoolSlug('');
        setSummary(null);
      }
      if (silent) setError('');
    } catch (err) {
      if (!silent) setError(err.message);
    } finally {
      if (!silent) setLoading(false);
    }
  }, [session?.userToken, isLocal, isDesktop, selectedPoolSlug, setSelectedPoolSlug]);

  useEffect(() => {
    loadData();
    const triggerSilent = () => {
      if (refreshTimerRef.current) return;
      refreshTimerRef.current = setTimeout(() => {
        refreshTimerRef.current = null;
        if (typeof document === 'undefined' || document.visibilityState !== 'hidden') {
          loadData({ silent: true });
        }
      }, 250);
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
      es.addEventListener('metrics', onEv);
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

  const onlineWorkers = workers.filter((w) => w.state === 'available' || w.state === 'online' || w.state === 'busy').length;
  const busyWorkers = workers.filter((w) => w.state === 'busy').length;

  const toggleLocalWorker = async () => {
    if (!runtime) return;
    try {
      const updated = await updateLocalRuntime(session?.userToken || null, {
        worker_running: !runtime.worker_running,
      });
      setRuntime(updated);
      await loadData();
    } catch (err) {
      setError(err.message);
    }
  };

  const toggleContribution = async (field) => {
    if (!runtime?.contribution_policy) return;
    const next = {
      ...runtime.contribution_policy,
      [field]: !runtime.contribution_policy[field],
    };
    try {
      await updateContributionPolicy(session?.userToken || null, next);
      await loadData();
    } catch (err) {
      setError(err.message);
    }
  };

  return (
    <DashboardLayout>
      <div className="dash-status-header">
        <div>
          <h1 style={{ fontSize: '1.45rem' }}>
            {isLocal || isDesktop ? 'Local Latent0 Dashboard' : 'Account Dashboard'}
          </h1>
          <div style={{ fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
            {me?.email ? `${me.email} · ` : ''}
            Pool: <strong className="mono">{selectedPoolSlug || 'personal'}</strong>
            {runtime?.api_endpoint ? ` · API: ${runtime.api_endpoint}` : ''}
          </div>
        </div>

        <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
          {pools.length > 0 && (
            <select
              aria-label="Select pool"
              className="select"
              style={{ width: 'auto', padding: '6px 10px', fontSize: '0.86rem' }}
              value={selectedPoolSlug || pools[0].slug}
              onChange={(e) => setSelectedPoolSlug(e.target.value)}
            >
              {pools.map((p) => (
                <option key={p.id} value={p.slug}>
                  {p.name} ({p.slug})
                </option>
              ))}
            </select>
          )}
          <span className={`badge ${live ? 'badge-green' : 'badge-gray'}`}>
            <span className="live-dot" style={{ background: live ? 'var(--mint)' : 'var(--ink-subtle)' }} />
            {live ? 'Live' : 'Auto-refresh'}
          </span>
          <button type="button" className="btn btn-secondary btn-sm" onClick={() => loadData()} disabled={loading}>
            <RefreshCw size={14} /> Refresh
          </button>
        </div>
      </div>

      {error && <div className="alert alert-error">{error}</div>}

      {/* Explicit pool onboarding when a hosted user hasn't created a pool yet */}
      {!loading && pools.length === 0 && !isLocal && !isDesktop ? (
        <div className="card" style={{ marginBottom: 18 }}>
          <h2 style={{ fontSize: '1.15rem', marginBottom: 6 }}>Create your first pool to get started</h2>
          <p style={{ margin: '0 0 14px', fontSize: '0.9rem', color: 'var(--ink-muted)' }}>
            Each pool is an isolated workspace with its own workers, stats, credits, contribution keys,
            and enabled models.
          </p>
          <Link to="/dashboard/pools" className="btn btn-primary btn-sm">
            <FolderKanban size={14} /> Create a Pool <ArrowRight size={14} />
          </Link>
        </div>
      ) : (
        <PoolStatsSummaryCard summary={summary} loading={loading} />
      )}

      {/* Adaptive Self-Learning Residency Planner telemetry */}
      <ResidencyPlannerCard planner={planner} />

      {/* Local & Desktop Runtime & Idle-First Contribution Controls (Sections 4, 10, 23) */}
      {(isLocal || isDesktop) && runtime && (
        <div className="card-flat" style={{ marginBottom: 18 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, flexWrap: 'wrap', marginBottom: 12 }}>
            <div>
              <h2 style={{ fontSize: '1.05rem', marginBottom: 4 }}>Local Runtime &amp; Contribution</h2>
              <div style={{ fontSize: '0.84rem', color: 'var(--ink-muted)' }}>
                Registry: <span className="mono">{runtime.registry_dir}</span> · Network: <strong>{runtime.network_mode}</strong>
              </div>
            </div>
            <button type="button" className={`btn btn-sm ${runtime.worker_running ? 'btn-secondary' : 'btn-primary'}`} onClick={toggleLocalWorker}>
              <Power size={14} /> {runtime.worker_running ? 'Stop Local Worker' : 'Start Local Worker'}
            </button>
          </div>

          {runtime.contribution_policy && (
            <div style={{ display: 'flex', gap: 16, flexWrap: 'wrap', fontSize: '0.86rem', paddingTop: 10, borderTop: '1px solid var(--border)' }}>
              <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                <input
                  type="checkbox"
                  checked={Boolean(runtime.contribution_policy.enabled)}
                  onChange={() => toggleContribution('enabled')}
                />
                Contribution enabled
              </label>
              <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                <input
                  type="checkbox"
                  checked={Boolean(runtime.contribution_policy.only_when_idle)}
                  onChange={() => toggleContribution('only_when_idle')}
                />
                Only when idle
              </label>
              <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                <input
                  type="checkbox"
                  checked={Boolean(runtime.contribution_policy.public_enabled)}
                  onChange={() => toggleContribution('public_enabled')}
                />
                Public network contribution (opt-in)
              </label>
              <span style={{ color: 'var(--ink-muted)' }}>
                Limits: {runtime.contribution_policy.max_cpu_percent}% CPU · {Math.round((runtime.contribution_policy.max_ram_bytes || 0) / 2 ** 30)} GiB RAM
              </span>
            </div>
          )}
        </div>
      )}

      {/* Quick navigation cards */}
      <div className="grid-3" style={{ gap: 14 }}>
        <Link to="/dashboard/models" className="card-flat" style={{ display: 'block' }}>
          <Cpu size={19} color="var(--purple)" style={{ marginBottom: 8 }} />
          <div style={{ fontWeight: 700, marginBottom: 4 }}>Models</div>
          <div style={{ fontSize: '0.84rem', color: 'var(--ink-muted)' }}>
            Enable, prepare, and manage local or pool models <ArrowRight size={12} style={{ verticalAlign: 'middle' }} />
          </div>
        </Link>

        <Link to="/dashboard/pools" className="card-flat" style={{ display: 'block' }}>
          <FolderKanban size={19} color="var(--purple)" style={{ marginBottom: 8 }} />
          <div style={{ fontWeight: 700, marginBottom: 4 }}>Pools &amp; Routing</div>
          <div style={{ fontSize: '0.84rem', color: 'var(--ink-muted)' }}>
            Create pools, set routing rules &amp; cross-pool grants <ArrowRight size={12} style={{ verticalAlign: 'middle' }} />
          </div>
        </Link>

        <Link to="/dashboard/workers" className="card-flat" style={{ display: 'block' }}>
          <Monitor size={19} color="var(--purple)" style={{ marginBottom: 8 }} />
          <div style={{ fontWeight: 700, marginBottom: 4 }}>
            Workers ({onlineWorkers} online / {workers.length} total{busyWorkers > 0 ? ` · ${busyWorkers} busy` : ''})
          </div>
          <div style={{ fontSize: '0.84rem', color: 'var(--ink-muted)' }}>
            Inspect nodes, resource limits &amp; pool assignments <ArrowRight size={12} style={{ verticalAlign: 'middle' }} />
          </div>
        </Link>
      </div>

      <div style={{ marginTop: 18, fontSize: '0.82rem', color: 'var(--ink-subtle)', display: 'flex', alignItems: 'center', gap: 6 }}>
        <Shield size={14} color="var(--purple)" />
        <span>Own-worker inference consumes 0 network credits. External compute requires explicit pool routing authorization.</span>
      </div>
    </DashboardLayout>
  );
}

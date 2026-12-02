import React, { createContext, useCallback, useContext, useEffect, useState } from 'react';
import { getDeploymentContext, getPoolSummary, getPublicStats, listPools, networkStreamUrl } from '../utils/api';
import { useAuth } from './AuthContext';

const DeploymentContext = createContext(null);

const DEFAULT_CTX = {
  mode: 'hosted',
  local_setup_required: false,
  default_pool_slug: null,
  version: '0.2.0',
  features: {
    marketing: true,
    docs: true,
    pricing: true,
    local_runtime_controls: false,
    public_stats: true,
    pool_stats: true,
    model_management: true,
  },
};

export function DeploymentProvider({ children }) {
  const { session, isAuthenticated } = useAuth();
  const [ctx, setCtx] = useState(DEFAULT_CTX);
  const [loaded, setLoaded] = useState(false);
  const [pools, setPools] = useState([]);
  const [poolsLoaded, setPoolsLoaded] = useState(false);
  const [selectedPoolSlug, setSelectedPoolSlug] = useState('');
  const [headerStatus, setHeaderStatus] = useState({
    available: false,
    live: false,
    scope: 'public',
    label: 'Status unavailable',
    workersOnline: 0,
    workersAvailable: 0,
    statsPath: '/stats',
  });

  const refreshContext = useCallback(async () => {
    try {
      const data = await getDeploymentContext();
      if (data && data.mode) {
        setCtx({ ...DEFAULT_CTX, ...data, features: { ...DEFAULT_CTX.features, ...(data.features || {}) } });
        if (data.default_pool_slug) {
          setSelectedPoolSlug((prev) => prev || data.default_pool_slug);
        }
      }
    } catch {
      // Static hosted dev fallback keeps hosted mode safely without fabricating telemetry
    } finally {
      setLoaded(true);
    }
  }, []);

  useEffect(() => {
    refreshContext();
  }, [refreshContext]);

  const isLocal = ctx.mode === 'local';
  const isDesktop = ctx.mode === 'desktop';
  const isHosted = ctx.mode === 'hosted';

  const refreshPools = useCallback(async () => {
    const canFetch = isLocal || isDesktop || Boolean(session?.userToken);
    if (!canFetch) {
      setPools([]);
      setSelectedPoolSlug('');
      setPoolsLoaded(true);
      return [];
    }
    try {
      const res = await listPools(session?.userToken || null);
      const list = res?.data || [];
      setPools(list);
      setSelectedPoolSlug((prev) => {
        if (prev && list.some((p) => p.slug === prev)) return prev;
        return list[0]?.slug || '';
      });
      return list;
    } catch {
      return [];
    } finally {
      setPoolsLoaded(true);
    }
  }, [isLocal, isDesktop, session?.userToken]);

  useEffect(() => {
    if (!loaded) return;
    if (isLocal || isDesktop || isAuthenticated) {
      refreshPools();
    } else {
      setPools([]);
      setSelectedPoolSlug('');
      setPoolsLoaded(true);
    }
  }, [loaded, isLocal, isDesktop, isAuthenticated, refreshPools]);

  const refreshHeaderStatus = useCallback(async () => {
    try {
      if (isLocal || isDesktop) {
        const summary = await getPoolSummary(session?.userToken || null, selectedPoolSlug || 'personal');
        setHeaderStatus({
          available: true,
          live: true,
          scope: `pool:${summary.pool_slug}`,
          label: `${summary.pool_name || 'Local'}`,
          workersOnline: summary.workers_online ?? 0,
          workersAvailable: summary.workers_available ?? 0,
          statsPath: `/dashboard/pools/${encodeURIComponent(summary.pool_slug)}?tab=stats`,
        });
      } else {
        const pub = await getPublicStats();
        setHeaderStatus({
          available: true,
          live: true,
          scope: 'public',
          label: 'Public Network',
          workersOnline: pub.total_workers ?? 0,
          workersAvailable: pub.available_workers ?? 0,
          statsPath: '/stats',
        });
      }
    } catch {
      setHeaderStatus((prev) => ({
        ...prev,
        available: false,
        live: false,
        label: 'Status unavailable',
        statsPath: isLocal || isDesktop ? `/dashboard/pools/${encodeURIComponent(selectedPoolSlug || 'personal')}?tab=stats` : '/stats',
      }));
    }
  }, [isLocal, isDesktop, session?.userToken, selectedPoolSlug]);

  useEffect(() => {
    if (!loaded) return undefined;
    refreshHeaderStatus();
    const timer = setInterval(refreshHeaderStatus, 4000);
    let es;
    if (!isLocal && !isDesktop && typeof EventSource !== 'undefined') {
      es = new EventSource(networkStreamUrl());
      es.addEventListener('summary', (ev) => {
        try {
          const data = JSON.parse(ev.data);
          if (data?.workers) {
            setHeaderStatus({
              available: true,
              live: true,
              scope: 'public',
              label: 'Public Network',
              workersOnline: data.workers.connected ?? 0,
              workersAvailable: data.workers.available ?? 0,
              statsPath: '/stats',
            });
          }
        } catch {
          /* ignore */
        }
      });
      es.addEventListener('workers', (ev) => {
        try {
          const data = JSON.parse(ev.data);
          if (data?.counts) {
            setHeaderStatus((prev) => ({
              ...prev,
              available: true,
              live: true,
              workersOnline: data.total ?? prev.workersOnline,
              workersAvailable: data.counts.available ?? prev.workersAvailable,
            }));
          }
        } catch {
          /* ignore */
        }
      });
    }
    return () => {
      clearInterval(timer);
      if (es) es.close();
    };
  }, [loaded, isLocal, isDesktop, refreshHeaderStatus]);

  return (
    <DeploymentContext.Provider
      value={{
        ...ctx,
        loaded,
        isLocal,
        isDesktop,
        isHosted,
        pools,
        poolsLoaded,
        refreshPools,
        selectedPoolSlug,
        setSelectedPoolSlug,
        headerStatus,
        refreshContext,
        refreshHeaderStatus,
      }}
    >
      {children}
    </DeploymentContext.Provider>
  );
}

export function useDeployment() {
  const value = useContext(DeploymentContext);
  if (!value) throw new Error('useDeployment must be used inside DeploymentProvider');
  return value;
}

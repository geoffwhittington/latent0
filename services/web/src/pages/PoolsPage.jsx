import React, { useCallback, useEffect, useState } from 'react';
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom';
import {
  Activity,
  ArrowRight,
  Check,
  Coins,
  Copy,
  Cpu,
  FolderKanban,
  KeyRound,
  Play,
  Plus,
  Power,
  RefreshCw,
  RotateCw,
  Shield,
  Sliders,
  Trash2,
  UserPlus,
  Users,
} from 'lucide-react';
import DashboardLayout from '../components/DashboardLayout';
import PoolStatsPanel from '../components/PoolStatsPanel';
import PoolStatsSummaryCard from '../components/PoolStatsSummaryCard';
import RoutingModePicker from '../components/RoutingModePicker';
import SecretTokenField, { maskSecret } from '../components/SecretTokenField';
import { useAuth } from '../context/AuthContext';
import { useDeployment } from '../context/DeploymentContext';
import {
  addPoolMember,
  createPoolApiKey,
  createPoolGrant,
  disableCatalogModel,
  dryRunPoolRouting,
  enableCatalogModel,
  getLocalRuntimeStatus,
  getPool,
  getPoolBadgeUrl,
  getPoolCredits,
  getPoolStats,
  getPoolSummary,
  listCatalogModels,
  listPoolApiKeys,
  listPoolMembers,
  removePoolMember,
  revokePoolApiKey,
  rotatePoolContributionKey,
  transferPoolCredits,
  updateLocalRuntime,
  updatePoolMember,
  updatePoolRouting,
} from '../utils/api';

const POOL_TABS = [
  { id: 'overview', label: 'Overview', icon: FolderKanban },
  { id: 'stats', label: 'Stats', icon: Activity },
  { id: 'members', label: 'Members', icon: Users },
  { id: 'api-keys', label: 'API Keys', icon: KeyRound },
  { id: 'models', label: 'Models', icon: Cpu },
  { id: 'credits', label: 'Credits', icon: Coins },
  { id: 'settings', label: 'Settings', icon: Sliders },
];

const MEMBER_ROLES = [
  { value: 'developer', label: 'Developer — Run inference & mint pool API keys' },
  { value: 'operator', label: 'Operator — Manage workers & models' },
  { value: 'administrator', label: 'Administrator — Full pool & member management' },
  { value: 'viewer', label: 'Viewer — View aggregate stats only' },
];

/**
 * Pool-First Workspace:
 * Pools are the main object in Latent0. Every pool has:
 * - One built-in Contribution Key so any worker can join with `latent0 contribute --key <key>`
 * - Its own API Keys for running inference on the pool
 * - Its own Workers, Stats, Models, Credits, and Routing rules
 */
export default function PoolsPage() {
  const { session } = useAuth();
  const {
    pools,
    poolsLoaded,
    refreshPools,
    selectedPoolSlug,
    setSelectedPoolSlug,
    isLocal,
    isDesktop,
  } = useDeployment();
  const { slug: routeSlug } = useParams();
  const [searchParams, setSearchParams] = useSearchParams();
  const navigate = useNavigate();

  const initialTab = searchParams.get('tab');
  const [activeTab, setActiveTab] = useState(
    POOL_TABS.some((t) => t.id === initialTab) ? initialTab : 'overview'
  );

  // Active pool state
  const [activeDetail, setActiveDetail] = useState(null);
  const [poolSummary, setPoolSummary] = useState(null);
  const [poolStats, setPoolStats] = useState(null);
  const [poolCredits, setPoolCredits] = useState(null);
  const [apiKeys, setApiKeys] = useState([]);
  const [poolModels, setPoolModels] = useState([]);
  const [poolMembers, setPoolMembers] = useState([]);
  const [canManageMembers, setCanManageMembers] = useState(false);
  const [runtime, setRuntime] = useState(null);

  // Member management form
  const [newMemberIdent, setNewMemberIdent] = useState('');
  const [newMemberRole, setNewMemberRole] = useState('developer');
  const [addingMember, setAddingMember] = useState(false);

  const [loading, setLoading] = useState(false);
  const [rotatingKey, setRotatingKey] = useState(false);
  const [copiedId, setCopiedId] = useState('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');

  // Pool API key creation & secret visibility (always masked by default)
  const [apiKeyLabel, setApiKeyLabel] = useState('');
  const [createdApiKey, setCreatedApiKey] = useState('');
  const [revealContribKey, setRevealContribKey] = useState(false);
  const [revealCreatedApiKey, setRevealCreatedApiKey] = useState(false);

  // Transfer credits form
  const [xferTarget, setXferTarget] = useState('');
  const [xferAmount, setXferAmount] = useState('');
  const [xferNote, setXferNote] = useState('');

  // Routing & grants (pool-controlled public policy)
  const [routingMode, setRoutingMode] = useState('local_only');
  const [publicEnabled, setPublicEnabled] = useState(false);
  const [allowPublicServing, setAllowPublicServing] = useState(false);
  const [maxDailySpend, setMaxDailySpend] = useState('0');
  const [dryRunResult, setDryRunResult] = useState(null);
  const [grantPoolSlug, setGrantPoolSlug] = useState('');
  const [grantPerms, setGrantPerms] = useState({
    contribute_compute: false,
    use_compute: true,
    spend_credits: false,
    view_stats: true,
  });
  const [grantDailyCap, setGrantDailyCap] = useState('');

  const token = session?.userToken || null;

  // Sync ?new=1 (redirects to dedicated Create Pool page) and ?tab=<id> query params
  useEffect(() => {
    const requestedTab = searchParams.get('tab');
    if (requestedTab && POOL_TABS.some((t) => t.id === requestedTab)) {
      setActiveTab(requestedTab);
    }
    if (searchParams.get('new') === '1') {
      navigate('/dashboard/pools/new', { replace: true });
    }
  }, [searchParams, navigate]);

  // Sync /dashboard/pools/:slug route param into selectedPoolSlug
  useEffect(() => {
    if (routeSlug && routeSlug !== selectedPoolSlug) {
      setSelectedPoolSlug(routeSlug);
    }
  }, [routeSlug, selectedPoolSlug, setSelectedPoolSlug]);

  const effectiveSlug =
    (routeSlug && pools.some((p) => p.slug === routeSlug) && routeSlug) ||
    (selectedPoolSlug && pools.some((p) => p.slug === selectedPoolSlug) && selectedPoolSlug) ||
    pools[0]?.slug ||
    '';

  const loadPoolData = useCallback(
    async (slug) => {
      if (!slug) {
        setActiveDetail(null);
        setPoolSummary(null);
        setPoolStats(null);
        setPoolCredits(null);
        setApiKeys([]);
        setPoolModels([]);
        setPoolMembers([]);
        setCanManageMembers(false);
        return;
      }
      setLoading(true);
      setError('');
      setCreatedApiKey('');
      setDryRunResult(null);
      try {
        const [detail, sum, stats, cred, keys, mods, mems, rt] = await Promise.all([
          getPool(token, slug).catch(() => null),
          getPoolSummary(token, slug).catch(() => null),
          getPoolStats(token, slug).catch(() => null),
          getPoolCredits(token, slug).catch(() => null),
          listPoolApiKeys(token, slug).catch(() => ({ data: [] })),
          listCatalogModels(token, slug).catch(() => ({ data: [] })),
          listPoolMembers(token, slug).catch(() => ({ members: [], can_manage: false })),
          isLocal || isDesktop ? getLocalRuntimeStatus(token).catch(() => null) : Promise.resolve(null),
        ]);
        setActiveDetail(detail);
        setPoolSummary(sum);
        setPoolStats(stats);
        setPoolCredits(cred);
        setApiKeys(keys?.data || []);
        setPoolModels(mods?.data || []);
        setPoolMembers(mems?.members || []);
        setCanManageMembers(Boolean(mems?.can_manage));
        if (rt) setRuntime(rt);
        if (detail?.pool) {
          const rp = detail.pool.routing_policy || {};
          const cp = detail.pool.contribution_policy || {};
          const isPersonal = detail.pool.kind === 'personal';
          setRoutingMode(rp.mode || (isPersonal ? 'own_then_public' : 'local_only'));
          setPublicEnabled(
            typeof rp.public_network_enabled === 'boolean'
              ? rp.public_network_enabled
              : isPersonal
          );
          setAllowPublicServing(
            detail.pool.kind === 'public' ||
              (typeof cp.allow_public_serving === 'boolean' ? cp.allow_public_serving : isPersonal)
          );
          setMaxDailySpend(rp.max_external_spend_daily != null ? String(rp.max_external_spend_daily) : '');
        }
      } catch (err) {
        setError(err.message);
      } finally {
        setLoading(false);
      }
    },
    [token, isLocal, isDesktop]
  );

  useEffect(() => {
    if (!poolsLoaded) return;
    if (effectiveSlug) {
      if (effectiveSlug !== selectedPoolSlug) {
        setSelectedPoolSlug(effectiveSlug);
      }
      loadPoolData(effectiveSlug);
    } else {
      loadPoolData('');
    }
  }, [poolsLoaded, effectiveSlug, selectedPoolSlug, setSelectedPoolSlug, loadPoolData]);

  const activePool = activeDetail?.pool || pools.find((p) => p.slug === effectiveSlug) || null;
  const contributionKey = activeDetail?.contribution_key || '';
  const otherPools = pools.filter((p) => p.slug !== activePool?.slug);

  useEffect(() => {
    setRevealContribKey(false);
  }, [effectiveSlug, contributionKey]);

  useEffect(() => {
    setRevealCreatedApiKey(false);
  }, [createdApiKey]);

  const copyText = async (text, id) => {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId((prev) => (prev === id ? '' : prev)), 1800);
    } catch {
      // ignore clipboard errors
    }
  };

  const handleAddMember = async (e) => {
    e.preventDefault();
    if (!activePool || !newMemberIdent.trim()) return;
    setError('');
    setNotice('');
    setAddingMember(true);
    try {
      const added = await addPoolMember(token, activePool.slug, {
        identifier: newMemberIdent.trim(),
        role: newMemberRole,
      });
      setNewMemberIdent('');
      setNotice(`Added ${added.email || added.user_id} as ${added.role}.`);
      const mems = await listPoolMembers(token, activePool.slug);
      setPoolMembers(mems?.members || []);
      setCanManageMembers(Boolean(mems?.can_manage));
    } catch (err) {
      setError(err.message);
    } finally {
      setAddingMember(false);
    }
  };

  const handleUpdateMemberRole = async (userId, nextRole) => {
    if (!activePool) return;
    setError('');
    setNotice('');
    try {
      await updatePoolMember(token, activePool.slug, userId, nextRole);
      setNotice(`Updated member role to ${nextRole}.`);
      const mems = await listPoolMembers(token, activePool.slug);
      setPoolMembers(mems?.members || []);
    } catch (err) {
      setError(err.message);
    }
  };

  const handleRemoveMember = async (member) => {
    if (!activePool) return;
    setError('');
    setNotice('');
    try {
      await removePoolMember(token, activePool.slug, member.user_id);
      setNotice(
        member.is_self
          ? `You left ${activePool.name}.`
          : `Removed ${member.email || member.user_id} from ${activePool.name}.`
      );
      if (member.is_self) {
        await refreshPools();
        navigate('/dashboard');
      } else {
        const mems = await listPoolMembers(token, activePool.slug);
        setPoolMembers(mems?.members || []);
      }
    } catch (err) {
      setError(err.message);
    }
  };

  const handleRotateContributionKey = async () => {
    if (!activePool) return;
    setRotatingKey(true);
    setError('');
    setNotice('');
    try {
      const res = await rotatePoolContributionKey(token, activePool.slug);
      setActiveDetail((prev) => (prev ? { ...prev, contribution_key: res.contribution_key } : prev));
      setNotice('Rotated pool contribution key. Previous key can no longer enroll new workers.');
    } catch (err) {
      setError(err.message);
    } finally {
      setRotatingKey(false);
    }
  };

  const handleCreateApiKey = async (e) => {
    e.preventDefault();
    if (!activePool) return;
    setError('');
    setNotice('');
    try {
      const created = await createPoolApiKey(token, activePool.slug, apiKeyLabel.trim());
      setCreatedApiKey(created.token || '');
      setApiKeyLabel('');
      setNotice(`Created API key for "${activePool.name}". Copy it now — it is shown once.`);
      const keys = await listPoolApiKeys(token, activePool.slug).catch(() => ({ data: [] }));
      setApiKeys(keys?.data || []);
    } catch (err) {
      setError(err.message);
    }
  };

  const handleRevokeApiKey = async (tokenId) => {
    if (!activePool) return;
    setError('');
    try {
      await revokePoolApiKey(token, activePool.slug, tokenId);
      setNotice('Revoked API key.');
      const keys = await listPoolApiKeys(token, activePool.slug).catch(() => ({ data: [] }));
      setApiKeys(keys?.data || []);
    } catch (err) {
      setError(err.message);
    }
  };

  const handleToggleModel = async (modelId, currentlyEnabled) => {
    if (!activePool) return;
    setError('');
    try {
      if (currentlyEnabled) {
        await disableCatalogModel(token, modelId, activePool.slug);
      } else {
        await enableCatalogModel(token, modelId, activePool.slug);
      }
      await loadPoolData(activePool.slug);
    } catch (err) {
      setError(err.message);
    }
  };

  const handleTransferCredits = async (e) => {
    e.preventDefault();
    if (!activePool || !xferTarget || !Number(xferAmount)) return;
    setError('');
    setNotice('');
    try {
      const res = await transferPoolCredits(token, activePool.slug, {
        target_pool_slug: xferTarget,
        amount: Number(xferAmount),
        note: xferNote.trim(),
      });
      setXferAmount('');
      setXferNote('');
      setNotice(`Transferred ${res.amount} credits to ${res.target_pool}.`);
      await loadPoolData(activePool.slug);
    } catch (err) {
      setError(err.message);
    }
  };

  const handleSaveRouting = async (e) => {
    e.preventDefault();
    if (!activePool) return;
    setError('');
    setNotice('');
    try {
      await updatePoolRouting(token, activePool.slug, {
        mode: routingMode,
        priority: [],
        allowed_pool_ids: activePool.routing_policy?.allowed_pool_ids || [],
        public_network_enabled: publicEnabled,
        allow_public_serving: allowPublicServing,
        allow_hybrid: routingMode !== 'local_only',
        fallback: { action: routingMode === 'local_only' ? 'reject' : 'try_next_pool' },
        max_external_spend_daily: maxDailySpend === '' ? null : Number(maxDailySpend),
        revocation_policy: 'cancel_and_settle_completed',
      });
      setNotice(`Saved pool public & routing policy for "${activePool.name}".`);
      await loadPoolData(activePool.slug);
    } catch (err) {
      setError(err.message);
    }
  };

  const handleDryRun = async () => {
    if (!activePool) return;
    setError('');
    try {
      const res = await dryRunPoolRouting(token, activePool.slug, {
        model_id: poolModels[0]?.model_id || 'HuggingFaceTB/SmolLM2-135M-Instruct',
        estimated_tokens: 256,
      });
      setDryRunResult(res);
    } catch (err) {
      setError(err.message);
    }
  };

  const handleCreateGrant = async (e) => {
    e.preventDefault();
    if (!activePool || !grantPoolSlug.trim()) return;
    const permissions = Object.entries(grantPerms).filter(([, v]) => v).map(([k]) => k);
    if (permissions.length === 0) return;
    setError('');
    setNotice('');
    try {
      await createPoolGrant(token, activePool.slug, {
        target: { type: 'named_pool', pool_slug: grantPoolSlug.trim() },
        permissions,
        quotas: {
          daily_credit_limit: grantDailyCap ? Number(grantDailyCap) : null,
          allow_public_network: false,
        },
        note: `Cross-pool grant to ${grantPoolSlug.trim()}`,
      });
      setGrantPoolSlug('');
      setGrantDailyCap('');
      setNotice('Cross-pool grant added.');
      await loadPoolData(activePool.slug);
    } catch (err) {
      setError(err.message);
    }
  };

  const toggleLocalWorker = async () => {
    if (!runtime) return;
    try {
      const updated = await updateLocalRuntime(token, { worker_running: !runtime.worker_running });
      setRuntime(updated);
      if (activePool) await loadPoolData(activePool.slug);
    } catch (err) {
      setError(err.message);
    }
  };

  const contributeCmd = contributionKey
    ? `latent0 contribute --key ${contributionKey}`
    : '';
  const contributeMultiCmd = contributionKey
    ? `latent0 contribute --key ${contributionKey} --workers 3`
    : '';

  return (
    <DashboardLayout>
      {error && <div className="alert alert-error">{error}</div>}
      {notice && <div className="alert alert-success">{notice}</div>}

      {/* FIRST-TIME EMPTY STATE: Send user to dedicated Create Pool page */}
      {poolsLoaded && pools.length === 0 && (
        <div className="card" style={{ maxWidth: 560, margin: '24px auto', padding: 28 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 10 }}>
            <FolderKanban size={22} color="var(--purple)" />
            <h1 style={{ fontSize: '1.4rem', margin: 0 }}>Create your first pool</h1>
          </div>
          <p style={{ margin: '0 0 18px', fontSize: '0.92rem', color: 'var(--ink-muted)' }}>
            Everything in Latent0 lives inside a pool — its contribution key for workers, API keys
            for apps, members, enabled models, routing policy, stats, and credits.
          </p>
          <Link to="/dashboard/pools/new" className="btn btn-primary">
            <Plus size={15} /> Create a Compute Pool <ArrowRight size={14} />
          </Link>
        </div>
      )}

      {/* ACTIVE POOL WORKSPACE */}
      {activePool && (
        <div>
          {/* Pool Header */}
          <div className="dash-status-header" style={{ marginBottom: 14 }}>
            <div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                <h1 style={{ fontSize: '1.5rem', margin: 0 }}>{activePool.name}</h1>
                <span
                  className={`badge ${
                    activePool.contribution_policy?.allow_public_contributions ? 'badge-green' : 'badge-purple'
                  }`}
                >
                  {activePool.contribution_policy?.allow_public_contributions ? 'Open pool' : 'Private pool'}
                </span>
              </div>
              <div className="mono" style={{ fontSize: '0.8rem', color: 'var(--ink-subtle)', marginTop: 3 }}>
                {activePool.slug}
              </div>
            </div>

            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
              {(isLocal || isDesktop) && runtime && (
                <button
                  type="button"
                  className={`btn btn-sm ${runtime.worker_running ? 'btn-secondary' : 'btn-primary'}`}
                  onClick={toggleLocalWorker}
                >
                  <Power size={14} /> {runtime.worker_running ? 'Stop Local Worker' : 'Start Local Worker'}
                </button>
              )}
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => loadPoolData(activePool.slug)}
                disabled={loading}
                title="Refresh"
              >
                <RefreshCw size={14} />
              </button>
            </div>
          </div>

          {/* Pool Tabs */}
          <div className="tabs" style={{ marginBottom: 18 }}>
            {POOL_TABS.map((t) => {
              const Icon = t.icon;
              return (
                <button
                  key={t.id}
                  type="button"
                  className={`tab-btn${activeTab === t.id ? ' active' : ''}`}
                  onClick={() => {
                    setActiveTab(t.id);
                    const next = new URLSearchParams(searchParams);
                    if (t.id === 'overview') {
                      next.delete('tab');
                    } else {
                      next.set('tab', t.id);
                    }
                    setSearchParams(next, { replace: true });
                  }}
                  style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}
                >
                  <Icon size={14} />
                  {t.label}
                  {t.id === 'members' && poolMembers.length > 0 && (
                    <span style={{ fontSize: '0.72rem', opacity: 0.75 }}>({poolMembers.length})</span>
                  )}
                </button>
              );
            })}
          </div>

          {/* TAB 1: OVERVIEW (Stats + Built-In Contribution Key + Workers) */}
          {activeTab === 'overview' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
              <PoolStatsSummaryCard
                summary={poolSummary}
                loading={loading}
                onOpenStats={() => {
                  setActiveTab('stats');
                  const next = new URLSearchParams(searchParams);
                  next.set('tab', 'stats');
                  setSearchParams(next, { replace: true });
                }}
              />

              {/* Built-In Pool Contribution Key — masked by default with Reveal & Copy */}
              {contributionKey && (
                <div
                  className="card-flat"
                  style={{
                    background: '#fbfaff',
                    border: '1px solid var(--purple-border)',
                    padding: 18,
                  }}
                >
                  <div
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      flexWrap: 'wrap',
                      gap: 10,
                      marginBottom: 10,
                    }}
                  >
                    <div>
                      <h2 style={{ fontSize: '1.02rem', margin: 0 }}>Pool Contribution Key</h2>
                      <div style={{ fontSize: '0.84rem', color: 'var(--ink-muted)', marginTop: 2 }}>
                        Share this key with any computer you want contributing workers to <strong>{activePool.name}</strong>.
                      </div>
                    </div>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => {
                        setRevealContribKey(false);
                        handleRotateContributionKey();
                      }}
                      disabled={rotatingKey}
                      title="Generate a new key and disable the old one"
                    >
                      <RotateCw size={14} /> {rotatingKey ? 'Rotating...' : 'Rotate'}
                    </button>
                  </div>

                  <SecretTokenField
                    value={contributionKey}
                    copyLabel="Copy Key"
                    copiedLabel="Copied key"
                    revealed={revealContribKey}
                    onToggleReveal={setRevealContribKey}
                    style={{ marginBottom: 12 }}
                  />

                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                    <span style={{ fontSize: '0.8rem', fontWeight: 600, color: 'var(--ink-muted)' }}>
                      Run on any machine to join this pool:
                    </span>
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      style={{ padding: '3px 8px', fontSize: '0.78rem' }}
                      onClick={() => copyText(contributeCmd, 'contrib-cmd')}
                    >
                      {copiedId === 'contrib-cmd' ? <Check size={13} /> : <Copy size={13} />}
                      {copiedId === 'contrib-cmd' ? 'Copied' : 'Copy command'}
                    </button>
                  </div>
                  <pre className="code-block" style={{ margin: 0, fontSize: '0.79rem' }}>{`latent0 contribute --key ${revealContribKey ? contributionKey : maskSecret(contributionKey)}

# Or launch 3 workers at once:
latent0 contribute --key ${revealContribKey ? contributionKey : maskSecret(contributionKey)} --workers 3`}</pre>
                </div>
              )}

              {/* Live GitHub README Badge + OAuth Compute Consent Link */}
              {activePool && (
                <div className="card-flat" style={{ padding: 16 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 8 }}>
                    <div>
                      <h2 style={{ fontSize: '0.98rem', margin: 0 }}>Community Compute Badge (GitHub README)</h2>
                      <div style={{ fontSize: '0.82rem', color: 'var(--ink-muted)', marginTop: 2 }}>
                        Embed this badge so supporters can authorize idle compute for <strong>{activePool.name}</strong> in 1 click.
                      </div>
                    </div>
                    <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
                      <Link to={`/contribute/${encodeURIComponent(activePool.slug)}`} className="btn btn-ghost btn-sm">
                        Open Consent Page <ArrowRight size={13} />
                      </Link>
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() =>
                          copyText(
                            `[![Contribute AI Compute](${getPoolBadgeUrl(activePool.slug, 'violet')})](https://latent0.com/contribute/${encodeURIComponent(activePool.slug)})`,
                            'pool-badge-md'
                          )
                        }
                      >
                        {copiedId === 'pool-badge-md' ? <Check size={13} /> : <Copy size={13} />}
                        {copiedId === 'pool-badge-md' ? 'Copied Markdown' : 'Copy Badge MD'}
                      </button>
                    </div>
                  </div>
                  <Link to={`/contribute/${encodeURIComponent(activePool.slug)}`}>
                    <img
                      src={getPoolBadgeUrl(activePool.slug, 'violet')}
                      alt={`Contribute AI Compute to ${activePool.name}`}
                      style={{ height: 28, display: 'block' }}
                    />
                  </Link>
                </div>
              )}

              {/* Workers in this pool */}
              <div className="card-flat">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
                  <h2 style={{ fontSize: '1.02rem', margin: 0 }}>
                    Workers ({poolStats?.workers?.length || 0})
                  </h2>
                </div>
                {poolStats?.workers?.length > 0 ? (
                  <div className="grid-2" style={{ gap: 10 }}>
                    {poolStats.workers.map((w) => (
                      <div
                        key={w.worker_id}
                        style={{
                          padding: '10px 12px',
                          borderRadius: 10,
                          background: 'var(--surface-soft)',
                          border: '1px solid var(--border)',
                        }}
                      >
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                          <strong>{w.display_name || w.worker_id}</strong>
                          <span
                            className={`badge ${
                              w.state === 'available'
                                ? 'badge-green'
                                : w.state === 'busy'
                                ? 'badge-purple'
                                : 'badge-gray'
                            }`}
                          >
                            {w.state}
                          </span>
                        </div>
                        <div className="mono" style={{ fontSize: '0.75rem', color: 'var(--ink-subtle)', marginTop: 4 }}>
                          {w.worker_id}
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p style={{ margin: 0, fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
                    No workers connected yet. Run the command above on any computer to start contributing.
                  </p>
                )}
              </div>
            </div>
          )}

          {/* TAB 2: STATS (Integrated Live Pool Stats & Worker Telemetry) */}
          {activeTab === 'stats' && <PoolStatsPanel slug={activePool.slug} />}

          {/* TAB 3: MEMBERS (Add Users, Assign Roles, Remove) */}
          {activeTab === 'members' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
              {canManageMembers && (
                <div className="card-flat" style={{ background: '#fbfaff', borderColor: 'var(--purple-border)' }}>
                  <h2 style={{ fontSize: '1.05rem', marginBottom: 4, display: 'flex', alignItems: 'center', gap: 8 }}>
                    <UserPlus size={16} color="var(--purple)" />
                    Add User to {activePool.name}
                  </h2>
                  <p style={{ marginTop: 0, marginBottom: 12, fontSize: '0.86rem', color: 'var(--ink-muted)' }}>
                    Add an existing Latent0 user by their email address or user UUID and pick their pool role.
                  </p>
                  <form
                    onSubmit={handleAddMember}
                    style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}
                  >
                    <input
                      className="input"
                      style={{ flex: '1 1 240px', maxWidth: 340 }}
                      placeholder="teammate@company.com or user UUID"
                      value={newMemberIdent}
                      onChange={(e) => setNewMemberIdent(e.target.value)}
                      required
                    />
                    <select
                      className="select"
                      style={{ flex: '0 1 280px' }}
                      value={newMemberRole}
                      onChange={(e) => setNewMemberRole(e.target.value)}
                    >
                      {MEMBER_ROLES.map((r) => (
                        <option key={r.value} value={r.value}>
                          {r.label}
                        </option>
                      ))}
                    </select>
                    <button type="submit" className="btn btn-primary btn-sm" disabled={addingMember}>
                      <UserPlus size={14} /> {addingMember ? 'Adding…' : 'Add Member'}
                    </button>
                  </form>
                </div>
              )}

              <div className="card-flat">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
                  <h2 style={{ fontSize: '1.05rem', margin: 0 }}>
                    Pool Members ({poolMembers.length})
                  </h2>
                </div>
                {poolMembers.length === 0 ? (
                  <p style={{ margin: 0, fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
                    No members listed yet.
                  </p>
                ) : (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                    {poolMembers.map((m) => (
                      <div
                        key={m.user_id}
                        style={{
                          display: 'flex',
                          justifyContent: 'space-between',
                          alignItems: 'center',
                          flexWrap: 'wrap',
                          gap: 10,
                          padding: '10px 12px',
                          borderRadius: 10,
                          background: 'var(--surface-soft)',
                          border: '1px solid var(--border)',
                        }}
                      >
                        <div>
                          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                            <strong>{m.email || m.user_id}</strong>
                            {m.is_self && <span className="badge badge-gray">You</span>}
                            <span
                              className={`badge ${
                                m.role === 'owner' || m.role === 'administrator'
                                  ? 'badge-purple'
                                  : m.role === 'operator'
                                  ? 'badge-green'
                                  : 'badge-gray'
                              }`}
                            >
                              {m.role}
                            </span>
                          </div>
                          <div className="mono" style={{ fontSize: '0.74rem', color: 'var(--ink-subtle)', marginTop: 3 }}>
                            {m.user_id}
                          </div>
                        </div>

                        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                          {canManageMembers && !m.is_owner && (
                            <select
                              className="select"
                              style={{ width: 'auto', padding: '5px 8px', fontSize: '0.82rem' }}
                              value={m.role}
                              aria-label={`Role for ${m.email || m.user_id}`}
                              onChange={(e) => handleUpdateMemberRole(m.user_id, e.target.value)}
                            >
                              <option value="administrator">Administrator</option>
                              <option value="operator">Operator</option>
                              <option value="developer">Developer</option>
                              <option value="viewer">Viewer</option>
                            </select>
                          )}
                          {!m.is_owner && (canManageMembers || m.is_self) && (
                            <button
                              type="button"
                              className="btn btn-ghost btn-sm"
                              style={{ color: 'var(--red)' }}
                              onClick={() => handleRemoveMember(m)}
                            >
                              <Trash2 size={14} /> {m.is_self ? 'Leave' : 'Remove'}
                            </button>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}

          {/* TAB 4: POOL API KEYS */}
          {activeTab === 'api-keys' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
              <div
                className="card-flat"
                style={{ background: '#fbfaff', borderColor: 'var(--purple-border)', padding: '14px 16px' }}
              >
                <div style={{ fontWeight: 700, fontSize: '0.88rem', marginBottom: 8 }}>
                  Which key do I need?
                </div>
                <div className="grid-3" style={{ gap: 10, fontSize: '0.8rem', color: 'var(--ink-muted)' }}>
                  <div>
                    <strong style={{ color: 'var(--ink)' }}>Pool API / Inference Key</strong> (<code>l0_api_*</code>)
                    <div style={{ marginTop: 2 }}>
                      Calls models on this pool from OpenAI SDKs, cURL, or <code>latent0 run</code>. Scoped only to inference on this pool.
                    </div>
                  </div>
                  <div>
                    <strong style={{ color: 'var(--ink)' }}>Contribution Key</strong> (<code>l0_pcontrib_*</code>)
                    <div style={{ marginTop: 2 }}>
                      Attaches worker machines to this pool (<code>latent0 contribute --key ...</code>). Cannot call inference or edit settings. Found on Overview.
                    </div>
                  </div>
                  <div>
                    <strong style={{ color: 'var(--ink)' }}>Account Token</strong> (<code>l0_user_*</code>)
                    <div style={{ marginTop: 2 }}>
                      Your personal login session (from <code>latent0 login</code>) for managing pools, members, and credits.
                    </div>
                  </div>
                </div>
              </div>

              <div className="card-flat">
                <h2 style={{ fontSize: '1.05rem', marginBottom: 4 }}>API / Inference Keys for {activePool.name}</h2>
                <p style={{ marginTop: 0, marginBottom: 14, fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
                  Use an API key (<code>l0_api_*</code>) to run inference against this pool from the CLI or any OpenAI-compatible SDK.
                </p>

              <form onSubmit={handleCreateApiKey} style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginBottom: 16 }}>
                <input
                  className="input"
                  style={{ flex: 1, minWidth: 220 }}
                  placeholder="Optional label (e.g. Production app)"
                  value={apiKeyLabel}
                  onChange={(e) => setApiKeyLabel(e.target.value)}
                />
                <button type="submit" className="btn btn-primary btn-sm">
                  <Plus size={14} /> Create API Key
                </button>
              </form>

              {createdApiKey && (
                <div
                  style={{
                    marginBottom: 16,
                    padding: 14,
                    borderRadius: 10,
                    background: '#fbfaff',
                    border: '1px solid var(--purple-border)',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                    <strong style={{ fontSize: '0.88rem' }}>Your new API key (shown once):</strong>
                  </div>
                  <SecretTokenField
                    value={createdApiKey}
                    copyLabel="Copy Key"
                    copiedLabel="Copied"
                    revealed={revealCreatedApiKey}
                    onToggleReveal={setRevealCreatedApiKey}
                    style={{ marginBottom: 10 }}
                  />
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                    <span style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--ink-muted)' }}>
                      Quick CLI test:
                    </span>
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      style={{ padding: '3px 8px', fontSize: '0.76rem' }}
                      onClick={() =>
                        copyText(`latent0 run "The capital of Finland is" --token ${createdApiKey}`, 'new-api-cmd')
                      }
                    >
                      {copiedId === 'new-api-cmd' ? <Check size={13} /> : <Copy size={13} />}
                      {copiedId === 'new-api-cmd' ? 'Copied' : 'Copy command'}
                    </button>
                  </div>
                  <pre className="code-block" style={{ margin: 0, fontSize: '0.78rem' }}>{`latent0 run "The capital of Finland is" --token ${revealCreatedApiKey ? createdApiKey : maskSecret(createdApiKey)}`}</pre>
                </div>
              )}

              {apiKeys.length > 0 ? (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                  {apiKeys.map((k) => (
                    <div
                      key={k.id || k.token_id}
                      style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        alignItems: 'center',
                        padding: '10px 12px',
                        borderRadius: 10,
                        background: 'var(--surface-soft)',
                        fontSize: '0.86rem',
                      }}
                    >
                      <div>
                        <strong>{k.label}</strong>
                        <div className="mono" style={{ fontSize: '0.75rem', color: 'var(--ink-subtle)', marginTop: 2 }}>
                          {k.id || k.token_id}
                        </div>
                      </div>
                      <button
                        type="button"
                        className="btn btn-ghost btn-sm"
                        onClick={() => handleRevokeApiKey(k.id || k.token_id)}
                      >
                        <Trash2 size={14} /> Revoke
                      </button>
                    </div>
                  ))}
                </div>
              ) : (
                <p style={{ margin: 0, fontSize: '0.86rem', color: 'var(--ink-muted)' }}>
                  No API keys in this pool yet. Click <strong>Create API Key</strong> above to generate one.
                </p>
              )}
              </div>
            </div>
          )}

          {/* TAB 5: MODELS (all enabled by default, simple toggle on/off for this pool) */}
          {activeTab === 'models' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              <p style={{ marginTop: 0, fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
                Toggle which models are enabled in <strong>{activePool.name}</strong>.
              </p>
              {poolModels.map((m) => {
                const enabled = m.state !== 'disabled';
                return (
                  <div
                    key={m.model_id}
                    className="card-flat"
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      flexWrap: 'wrap',
                      gap: 10,
                      padding: '12px 16px',
                    }}
                  >
                    <div>
                      <strong style={{ marginRight: 8 }}>{m.display_name}</strong>
                      {m.parameter_count && m.parameter_count !== 'Unknown' && (
                        <span className="badge badge-gray">{m.parameter_count}</span>
                      )}
                      <div className="mono" style={{ fontSize: '0.78rem', color: 'var(--ink-subtle)', marginTop: 2 }}>
                        {m.model_id}
                      </div>
                    </div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                      <span className={`badge ${enabled ? 'badge-green' : 'badge-gray'}`}>
                        {enabled ? 'Enabled' : 'Disabled'}
                      </span>
                      <button
                        type="button"
                        className={`btn btn-sm ${enabled ? 'btn-secondary' : 'btn-primary'}`}
                        onClick={() => handleToggleModel(m.model_id, enabled)}
                      >
                        {enabled ? 'Disable' : 'Enable'}
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          {/* TAB 4: CREDITS (strictly isolated to this pool) */}
          {activeTab === 'credits' && (
            <div className="grid-2" style={{ gap: 16 }}>
              <div className="card-flat">
                <h2 style={{ fontSize: '1.02rem', marginBottom: 12 }}>{activePool.name} Credits</h2>
                <div className="grid-3" style={{ gap: 10, marginBottom: 16 }}>
                  <div className="summary-tile">
                    <div className="summary-tile-label">Available</div>
                    <div className="summary-tile-value" style={{ color: 'var(--purple)' }}>
                      {poolCredits?.available ?? 0}
                    </div>
                  </div>
                  <div className="summary-tile">
                    <div className="summary-tile-label">Total</div>
                    <div className="summary-tile-value">{poolCredits?.balance ?? 0}</div>
                  </div>
                  <div className="summary-tile">
                    <div className="summary-tile-label">Held</div>
                    <div className="summary-tile-value">{poolCredits?.held ?? 0}</div>
                  </div>
                </div>

                {otherPools.length > 0 && (
                  <form onSubmit={handleTransferCredits} style={{ paddingTop: 12, borderTop: '1px solid var(--border)' }}>
                    <h3 style={{ fontSize: '0.92rem', marginBottom: 10 }}>Transfer to another pool</h3>
                    <div className="field">
                      <label>Destination pool</label>
                      <select
                        className="select"
                        value={xferTarget}
                        onChange={(e) => setXferTarget(e.target.value)}
                        required
                      >
                        <option value="">Select pool…</option>
                        {otherPools.map((p) => (
                          <option key={p.id} value={p.slug}>
                            {p.name} ({p.slug})
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="field">
                      <label>Amount (credits)</label>
                      <input
                        className="input"
                        type="number"
                        min="1"
                        placeholder="e.g. 500"
                        value={xferAmount}
                        onChange={(e) => setXferAmount(e.target.value)}
                        required
                      />
                    </div>
                    <div className="field">
                      <label>Note (optional)</label>
                      <input
                        className="input"
                        placeholder="e.g. Monthly budget"
                        value={xferNote}
                        onChange={(e) => setXferNote(e.target.value)}
                      />
                    </div>
                    <button type="submit" className="btn btn-primary btn-sm">
                      Transfer credits
                    </button>
                  </form>
                )}
              </div>

              <div className="card-flat">
                <h2 style={{ fontSize: '1.02rem', marginBottom: 10 }}>Ledger</h2>
                {poolCredits?.ledger?.length > 0 ? (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                    {poolCredits.ledger.map((row) => (
                      <div
                        key={row.id}
                        style={{
                          display: 'flex',
                          justifyContent: 'space-between',
                          alignItems: 'center',
                          padding: '8px 10px',
                          borderRadius: 8,
                          background: 'var(--surface-soft)',
                          fontSize: '0.84rem',
                        }}
                      >
                        <div>
                          <strong>{row.kind}</strong>
                          <div style={{ fontSize: '0.78rem', color: 'var(--ink-muted)' }}>{row.note}</div>
                        </div>
                        <strong style={{ color: row.amount >= 0 ? 'var(--mint)' : 'var(--danger)' }}>
                          {row.amount >= 0 ? `+${row.amount}` : row.amount}
                        </strong>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p style={{ fontSize: '0.86rem', color: 'var(--ink-muted)', margin: 0 }}>
                    No credit transactions in this pool yet. Running on your own pool workers always costs 0 credits.
                  </p>
                )}
              </div>
            </div>
          )}

          {/* TAB 7: SETTINGS (Visual Routing & Public Policy + Cross-Pool Grants) */}
          {activeTab === 'settings' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
              <div className="card-flat">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8, marginBottom: 14 }}>
                  <div>
                    <h2 style={{ fontSize: '1.08rem', margin: 0 }}>Compute Routing &amp; Public Policy</h2>
                    <div style={{ fontSize: '0.84rem', color: 'var(--ink-muted)', marginTop: 2 }}>
                      Click any mode to switch immediately, then save. Changes apply live to connected workers and inference calls.
                    </div>
                  </div>
                </div>

                <form onSubmit={handleSaveRouting} style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
                  <RoutingModePicker
                    routingMode={routingMode}
                    onChangeMode={setRoutingMode}
                    publicEnabled={publicEnabled}
                    onChangePublicEnabled={setPublicEnabled}
                    allowPublicServing={allowPublicServing}
                    onChangeAllowPublicServing={setAllowPublicServing}
                    maxDailySpend={maxDailySpend}
                    onChangeMaxDailySpend={setMaxDailySpend}
                  />

                  <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', paddingTop: 6, borderTop: '1px solid var(--border)' }}>
                    <button type="submit" className="btn btn-primary btn-sm">
                      Save Routing &amp; Policy
                    </button>
                    <button type="button" className="btn btn-secondary btn-sm" onClick={handleDryRun}>
                      <Play size={13} /> Dry-Run Routing
                    </button>
                  </div>
                </form>

                {dryRunResult && (
                  <div style={{ marginTop: 12, padding: 12, borderRadius: 10, background: 'var(--surface-soft)', fontSize: '0.84rem' }}>
                    <span className={`badge ${dryRunResult.authorized ? 'badge-green' : 'badge-amber'}`}>
                      {dryRunResult.authorized ? 'Authorized' : 'Rejected'}
                    </span>
                    <div style={{ marginTop: 6 }}>{dryRunResult.summary}</div>
                  </div>
                )}
              </div>

              <div className="card-flat">
                <h2 style={{ fontSize: '1.02rem', marginBottom: 4, display: 'flex', alignItems: 'center', gap: 6 }}>
                  <Shield size={15} color="var(--purple)" /> Cross-Pool Access Grants
                </h2>
                <p style={{ marginTop: 0, marginBottom: 12, fontSize: '0.84rem', color: 'var(--ink-muted)' }}>
                  Explicitly share capacity with another trusted pool. Grants are bilateral and non-transitive.
                </p>
                <form onSubmit={handleCreateGrant} style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  <div className="grid-2" style={{ gap: 10 }}>
                    <div className="field" style={{ marginBottom: 0 }}>
                      <label>Target pool slug</label>
                      <input
                        className="input"
                        placeholder="e.g. partner-team"
                        value={grantPoolSlug}
                        onChange={(e) => setGrantPoolSlug(e.target.value)}
                      />
                    </div>
                    <div className="field" style={{ marginBottom: 0 }}>
                      <label>Daily credit limit (optional)</label>
                      <input
                        className="input"
                        type="number"
                        min="0"
                        placeholder="No cap"
                        value={grantDailyCap}
                        onChange={(e) => setGrantDailyCap(e.target.value)}
                      />
                    </div>
                  </div>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 14, fontSize: '0.85rem' }}>
                    {[
                      ['contribute_compute', 'Contribute compute'],
                      ['use_compute', 'Use compute'],
                      ['spend_credits', 'Spend credits'],
                      ['view_stats', 'View stats'],
                    ].map(([key, lbl]) => (
                      <label key={key} style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                        <input
                          type="checkbox"
                          checked={Boolean(grantPerms[key])}
                          onChange={(e) => setGrantPerms((prev) => ({ ...prev, [key]: e.target.checked }))}
                        />
                        {lbl}
                      </label>
                    ))}
                  </div>
                  <div>
                    <button type="submit" className="btn btn-primary btn-sm">
                      Add cross-pool grant
                    </button>
                  </div>
                </form>
              </div>
            </div>
          )}
        </div>
      )}
    </DashboardLayout>
  );
}

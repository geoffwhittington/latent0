import React, { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { ArrowLeft, Globe2, Lock, Plus, Users } from 'lucide-react';
import DashboardLayout from '../components/DashboardLayout';
import RoutingModePicker from '../components/RoutingModePicker';
import { useAuth } from '../context/AuthContext';
import { useDeployment } from '../context/DeploymentContext';
import { createPool } from '../utils/api';

function previewSlug(name) {
  return name
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');
}

/**
 * Dedicated Create New Pool page (/dashboard/pools/new).
 * Lets users define pool identity, access type (Private vs Community),
 * initial routing mode, and public-serving policy up front.
 */
export default function CreatePoolPage() {
  const { session } = useAuth();
  const { refreshPools, setSelectedPoolSlug } = useDeployment();
  const navigate = useNavigate();

  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const [poolType, setPoolType] = useState('team'); // 'team' | 'community'
  const [routingMode, setRoutingMode] = useState('own_first');
  const [publicEnabled, setPublicEnabled] = useState(false);
  const [allowPublicServing, setAllowPublicServing] = useState(false);
  const [maxDailySpend, setMaxDailySpend] = useState('0');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');

  const slug = previewSlug(name);

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!name.trim()) return;
    setError('');
    setSubmitting(true);
    try {
      const created = await createPool(session?.userToken || null, {
        name: name.trim(),
        description: description.trim(),
        kind: poolType,
        allow_public_contributions: poolType === 'community',
        allow_public_serving: allowPublicServing,
        routing_policy: {
          mode: routingMode,
          public_network_enabled: publicEnabled,
          max_external_spend_daily:
            maxDailySpend && Number(maxDailySpend) > 0 ? Number(maxDailySpend) : null,
        },
      });
      await refreshPools();
      setSelectedPoolSlug(created.slug);
      navigate(`/dashboard/pools/${encodeURIComponent(created.slug)}`);
    } catch (err) {
      setError(err.message);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <DashboardLayout>
      <div style={{ maxWidth: 820 }}>
        <div style={{ marginBottom: 14 }}>
          <Link
            to="/dashboard"
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 6,
              fontSize: '0.86rem',
              color: 'var(--ink-muted)',
              textDecoration: 'none',
            }}
          >
            <ArrowLeft size={14} /> Back to pools
          </Link>
        </div>

        <h1 style={{ fontSize: '1.55rem', marginBottom: 6 }}>Create a Compute Pool</h1>
        <p style={{ marginTop: 0, marginBottom: 20, fontSize: '0.92rem', color: 'var(--ink-muted)' }}>
          A pool groups your machines, team members, API keys, credits, and routing policy into one
          isolated boundary. You can change any of these settings later.
        </p>

        {error && (
          <div className="alert alert-error" style={{ marginBottom: 16 }}>
            {error}
          </div>
        )}

        <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
          {/* Step 1: Identity */}
          <div className="card-flat" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            <h2 style={{ fontSize: '1.04rem', margin: 0 }}>1. Pool Identity</h2>
            <div className="field" style={{ marginBottom: 0 }}>
              <label>Pool name</label>
              <input
                className="input"
                placeholder="e.g. Acme Engineering, Lab GPUs, OSS Code Assistant"
                value={name}
                onChange={(e) => setName(e.target.value)}
                required
                autoFocus
              />
              {slug && (
                <div style={{ fontSize: '0.78rem', color: 'var(--ink-subtle)', marginTop: 4 }}>
                  Slug: <code className="mono">{slug}</code>
                </div>
              )}
            </div>
            <div className="field" style={{ marginBottom: 0 }}>
              <label>Description (optional)</label>
              <input
                className="input"
                placeholder="What workloads or hardware live in this pool?"
                value={description}
                onChange={(e) => setDescription(e.target.value)}
              />
            </div>
          </div>

          {/* Step 2: Pool Access */}
          <div className="card-flat" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            <h2 style={{ fontSize: '1.04rem', margin: 0 }}>2. Who Can Contribute Hardware</h2>
            <div className="grid-2" style={{ gap: 10 }}>
              <button
                type="button"
                onClick={() => setPoolType('team')}
                style={{
                  textAlign: 'left',
                  cursor: 'pointer',
                  padding: '14px 15px',
                  borderRadius: 12,
                  border: poolType === 'team' ? '2px solid var(--purple)' : '1px solid var(--border)',
                  background: poolType === 'team' ? '#f6f2ff' : '#fff',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 7, fontWeight: 700, fontSize: '0.92rem' }}>
                  <Lock size={15} color={poolType === 'team' ? 'var(--purple)' : 'var(--ink-muted)'} />
                  Private Team Pool
                </div>
                <div style={{ fontSize: '0.8rem', color: 'var(--ink-muted)', marginTop: 5, lineHeight: 1.45 }}>
                  Only machines with your pool contribution key (<code>l0_pcontrib_*</code>) or explicit members can join.
                </div>
              </button>

              <button
                type="button"
                onClick={() => setPoolType('community')}
                style={{
                  textAlign: 'left',
                  cursor: 'pointer',
                  padding: '14px 15px',
                  borderRadius: 12,
                  border: poolType === 'community' ? '2px solid var(--purple)' : '1px solid var(--border)',
                  background: poolType === 'community' ? '#f6f2ff' : '#fff',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 7, fontWeight: 700, fontSize: '0.92rem' }}>
                  <Globe2 size={15} color={poolType === 'community' ? 'var(--purple)' : 'var(--ink-muted)'} />
                  Open Community Pool
                </div>
                <div style={{ fontSize: '0.8rem', color: 'var(--ink-muted)', marginTop: 5, lineHeight: 1.45 }}>
                  Supporters can donate idle compute via your live GitHub README badge and OAuth consent link.
                </div>
              </button>
            </div>
          </div>

          {/* Step 3: Routing & Public Policy */}
          <div className="card-flat">
            <h2 style={{ fontSize: '1.04rem', marginTop: 0, marginBottom: 4 }}>
              3. Routing &amp; Public Network Policy
            </h2>
            <p style={{ marginTop: 0, marginBottom: 14, fontSize: '0.84rem', color: 'var(--ink-muted)' }}>
              Defaults to <strong>Own pool, then partners</strong> ($0, strictly private). Choose
              hybrid overflow or public-only if you want immediate capacity before attaching hardware.
            </p>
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
          </div>

          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12, flexWrap: 'wrap' }}>
            <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: '0.82rem', color: 'var(--ink-muted)' }}>
              <Users size={14} color="var(--purple)" />
              A pool contribution key is generated automatically — you can add members and API keys right after.
            </div>
            <div style={{ display: 'flex', gap: 8 }}>
              <Link to="/dashboard" className="btn btn-secondary">
                Cancel
              </Link>
              <button type="submit" className="btn btn-primary" disabled={submitting || !name.trim()}>
                <Plus size={15} /> {submitting ? 'Creating pool…' : 'Create Pool'}
              </button>
            </div>
          </div>
        </form>
      </div>
    </DashboardLayout>
  );
}

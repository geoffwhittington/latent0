import React, { useCallback, useEffect, useState } from 'react';
import { KeyRound, Plus, Trash2 } from 'lucide-react';
import DashboardLayout from '../components/DashboardLayout';
import SecretTokenField from '../components/SecretTokenField';
import { useAuth } from '../context/AuthContext';
import { createApiToken, listApiTokens, revokeApiToken } from '../utils/api';

export default function TokensPage() {
  const { session, refreshMe, setActiveApiToken } = useAuth();

  const [tokens, setTokens] = useState([]);
  const [loading, setLoading] = useState(true);
  const [tokenLabel, setTokenLabel] = useState('');
  const [minting, setMinting] = useState(false);
  const [error, setError] = useState('');
  const [mintedToken, setMintedToken] = useState(null);

  const loadTokens = useCallback(async () => {
    if (!session?.userToken) return;
    setLoading(true);
    setError('');
    try {
      const res = await listApiTokens(session.userToken);
      setTokens(res?.data || []);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, [session?.userToken]);

  useEffect(() => {
    loadTokens();
  }, [loadTokens]);

  const handleMint = async (e) => {
    e.preventDefault();
    setError('');
    const label = tokenLabel.trim() || 'api-key';
    setMinting(true);
    try {
      const created = await createApiToken(session.userToken, label);
      setMintedToken(created);
      setTokenLabel('');
      setActiveApiToken(created.token);
      await Promise.all([loadTokens(), refreshMe()]);
    } catch (err) {
      setError(err.message);
    } finally {
      setMinting(false);
    }
  };

  const handleRevoke = async (id, label) => {
    if (!window.confirm(`Revoke API key "${label}"?`)) return;
    setError('');
    try {
      await revokeApiToken(session.userToken, id);
      await Promise.all([loadTokens(), refreshMe()]);
    } catch (err) {
      setError(err.message);
    }
  };

  return (
    <DashboardLayout>
      <div className="dash-status-header">
        <div>
          <h1 style={{ fontSize: '1.5rem' }}>API Keys</h1>
          <div style={{ fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
            Create and revoke API keys for <code>/v1/chat/completions</code> and SDKs.
          </div>
        </div>
      </div>

      {error && <div className="alert alert-error">{error}</div>}

      <div className="card-flat" style={{ marginBottom: 20 }}>
        <h2 style={{ fontSize: '1.08rem', marginBottom: 12, display: 'flex', alignItems: 'center', gap: 8 }}>
          <KeyRound size={17} color="var(--purple)" />
          Create API Key
        </h2>

        <form
          onSubmit={handleMint}
          style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}
        >
          <input
            type="text"
            className="input"
            style={{ flex: 1, minWidth: 220 }}
            placeholder="Key label (e.g. production-app)"
            maxLength={80}
            value={tokenLabel}
            onChange={(e) => setTokenLabel(e.target.value)}
          />
          <button type="submit" className="btn btn-primary btn-sm" disabled={minting}>
            <Plus size={15} />
            {minting ? 'Creating...' : 'Create API key'}
          </button>
        </form>

        {mintedToken && (
          <div className="alert alert-success" style={{ marginTop: 14, marginBottom: 0 }}>
            <div style={{ fontWeight: 600, marginBottom: 6 }}>
              API key &ldquo;{mintedToken.label}&rdquo; created — copy it now (it won&apos;t be shown again):
            </div>
            <SecretTokenField value={mintedToken.token} copyLabel="Copy Key" />
          </div>
        )}
      </div>

      <div className="card-flat">
        <h2 style={{ fontSize: '1.08rem', marginBottom: 12 }}>Active API Keys ({tokens.length})</h2>
        {loading ? (
          <p style={{ color: 'var(--ink-muted)', margin: 0 }}>Loading keys...</p>
        ) : tokens.length === 0 ? (
          <p style={{ color: 'var(--ink-muted)', margin: 0 }}>No active API keys.</p>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            {tokens.map((t) => (
              <div
                key={t.id}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: 12,
                  padding: '10px 14px',
                  borderRadius: 10,
                  background: 'var(--surface-soft)',
                  border: '1px solid var(--border)',
                }}
              >
                <div>
                  <div style={{ fontWeight: 600, fontSize: '0.94rem' }}>{t.label}</div>
                  <div style={{ fontSize: '0.8rem', color: 'var(--ink-muted)' }}>
                    Created {new Date(t.created_at).toLocaleString()}
                  </div>
                </div>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={() => handleRevoke(t.id, t.label)}
                  aria-label={`Revoke ${t.label}`}
                >
                  <Trash2 size={14} color="var(--danger)" /> Revoke
                </button>
              </div>
            ))}
          </div>
        )}
      </div>
    </DashboardLayout>
  );
}

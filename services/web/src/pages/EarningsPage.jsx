import React, { useCallback, useEffect, useState } from 'react';
import { Check, Coins, Landmark, RefreshCw } from 'lucide-react';
import DashboardLayout from '../components/DashboardLayout';
import { useAuth } from '../context/AuthContext';
import { getEarnings, getPayoutAccount, savePayoutAccount } from '../utils/api';

function formatEur(cents) {
  return `€${((cents || 0) / 100).toFixed(2)}`;
}

function DailyEarningsChart({ daily }) {
  const width = 760;
  const height = 210;
  const padX = 24;
  const padY = 24;
  const innerW = width - padX * 2;
  const innerH = height - padY * 2;
  const maxCents = Math.max(100, ...daily.map((d) => d.amount_cents || 0));
  const barGap = 4;
  const barW = Math.max(4, innerW / Math.max(1, daily.length) - barGap);

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      style={{ width: '100%', height: 'auto', display: 'block' }}
      role="img"
      aria-label="Daily earnings chart"
    >
      {[0.25, 0.5, 0.75, 1].map((t) => {
        const y = height - padY - t * innerH;
        return (
          <line
            key={t}
            x1={padX}
            y1={y}
            x2={width - padX}
            y2={y}
            stroke="#ebe7f3"
            strokeWidth="1"
          />
        );
      })}
      {daily.map((d, idx) => {
        const ratio = (d.amount_cents || 0) / maxCents;
        const barH = Math.max(3, ratio * innerH);
        const x = padX + idx * (barW + barGap);
        const y = height - padY - barH;
        return (
          <g key={d.day}>
            <rect
              x={x}
              y={y}
              width={barW}
              height={barH}
              rx={Math.min(4, barW / 2)}
              fill={d.amount_cents > 0 ? '#7c3aed' : '#e5dcf9'}
            >
              <title>
                {d.day}: {formatEur(d.amount_cents)} ({d.verified_rounds} rounds)
              </title>
            </rect>
          </g>
        );
      })}
    </svg>
  );
}

export default function EarningsPage() {
  const { session } = useAuth();

  const [days, setDays] = useState(30);
  const [earnings, setEarnings] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const [accountHolder, setAccountHolder] = useState('');
  const [iban, setIban] = useState('');
  const [bic, setBic] = useState('');
  const [bankName, setBankName] = useState('');
  const [savingBank, setSavingBank] = useState(false);
  const [bankSaved, setBankSaved] = useState(false);
  const [bankErr, setBankErr] = useState('');

  const loadAll = useCallback(async () => {
    if (!session?.userToken) return;
    setLoading(true);
    setError('');
    try {
      const [eRes, bankRes] = await Promise.all([
        getEarnings(session.userToken, days),
        getPayoutAccount(session.userToken),
      ]);
      setEarnings(eRes);
      if (bankRes) {
        setAccountHolder(bankRes.account_holder || '');
        setIban(bankRes.iban || '');
        setBic(bankRes.bic || '');
        setBankName(bankRes.bank_name || '');
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, [session?.userToken, days]);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const handleSaveBank = async (e) => {
    e.preventDefault();
    setBankErr('');
    setBankSaved(false);
    if (!accountHolder.trim() || !iban.trim()) {
      setBankErr('Account holder name and IBAN are required.');
      return;
    }
    setSavingBank(true);
    try {
      const saved = await savePayoutAccount(session.userToken, {
        account_holder: accountHolder.trim(),
        iban: iban.trim(),
        bic: bic.trim(),
        bank_name: bankName.trim(),
      });
      setAccountHolder(saved.account_holder);
      setIban(saved.iban);
      setBic(saved.bic);
      setBankName(saved.bank_name);
      setBankSaved(true);
      setTimeout(() => setBankSaved(false), 2500);
    } catch (err) {
      setBankErr(err.message || 'Could not save bank account');
    } finally {
      setSavingBank(false);
    }
  };

  const dailyList = [...(earnings?.daily || [])].reverse();

  return (
    <DashboardLayout>
      <div className="dash-status-header">
        <div>
          <h1 style={{ fontSize: '1.5rem' }}>Earnings &amp; Payouts</h1>
          <div style={{ fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
            Track daily verified compute earnings and configure your payout bank account.
          </div>
        </div>
        <button
          type="button"
          className="btn btn-secondary btn-sm"
          onClick={loadAll}
          disabled={loading}
        >
          <RefreshCw size={14} /> Refresh
        </button>
      </div>

      {error && <div className="alert alert-error">{error}</div>}

      <div className="grid-3" style={{ marginBottom: 20 }}>
        <div className="card-flat">
          <div style={{ fontSize: '0.84rem', color: 'var(--ink-muted)', fontWeight: 600 }}>
            Today&apos;s earnings
          </div>
          <div className="dash-metric-value">{formatEur(earnings?.today_cents)}</div>
        </div>
        <div className="card-flat">
          <div style={{ fontSize: '0.84rem', color: 'var(--ink-muted)', fontWeight: 600 }}>
            This month
          </div>
          <div className="dash-metric-value">{formatEur(earnings?.month_cents)}</div>
        </div>
        <div className="card-flat">
          <div style={{ fontSize: '0.84rem', color: 'var(--ink-muted)', fontWeight: 600 }}>
            Total earned
          </div>
          <div className="dash-metric-value">{formatEur(earnings?.total_cents)}</div>
        </div>
      </div>

      <div className="card-flat" style={{ marginBottom: 20 }}>
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: 10,
            marginBottom: 14,
          }}
        >
          <h2 style={{ fontSize: '1.08rem', display: 'flex', alignItems: 'center', gap: 8 }}>
            <Coins size={17} color="var(--purple)" />
            Daily Earnings
          </h2>
          <div className="tabs">
            {[7, 14, 30].map((d) => (
              <button
                key={d}
                type="button"
                className={`tab-btn${days === d ? ' active' : ''}`}
                onClick={() => setDays(d)}
              >
                {d}d
              </button>
            ))}
          </div>
        </div>

        <DailyEarningsChart daily={earnings?.daily || []} />
      </div>

      <div className="grid-2" style={{ gap: 18, alignItems: 'start' }}>
        <div className="card-flat">
          <h2
            style={{
              fontSize: '1.08rem',
              marginBottom: 8,
              display: 'flex',
              alignItems: 'center',
              gap: 8,
            }}
          >
            <Landmark size={17} color="var(--purple)" />
            Payout Bank Account
          </h2>
          <p style={{ fontSize: '0.88rem', color: 'var(--ink-muted)', marginTop: 0 }}>
            Set the bank account where we pay out your verified compute earnings.
          </p>

          {bankErr && <div className="alert alert-error">{bankErr}</div>}
          {bankSaved && (
            <div className="alert alert-success" style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <Check size={16} /> Payout bank account saved.
            </div>
          )}

          <form onSubmit={handleSaveBank}>
            <div className="field">
              <label htmlFor="accountHolder">Account Holder *</label>
              <input
                id="accountHolder"
                type="text"
                className="input"
                placeholder="Full name or company"
                value={accountHolder}
                onChange={(e) => setAccountHolder(e.target.value)}
              />
            </div>

            <div className="field">
              <label htmlFor="iban">IBAN *</label>
              <input
                id="iban"
                type="text"
                className="input mono"
                placeholder="FI21 1234 5600 0007 85"
                value={iban}
                onChange={(e) => setIban(e.target.value)}
              />
            </div>

            <div className="grid-2" style={{ gap: 10 }}>
              <div className="field">
                <label htmlFor="bic">BIC / SWIFT (optional)</label>
                <input
                  id="bic"
                  type="text"
                  className="input mono"
                  placeholder="NDEAFIHH"
                  value={bic}
                  onChange={(e) => setBic(e.target.value)}
                />
              </div>
              <div className="field">
                <label htmlFor="bankName">Bank Name (optional)</label>
                <input
                  id="bankName"
                  type="text"
                  className="input"
                  placeholder="Nordea"
                  value={bankName}
                  onChange={(e) => setBankName(e.target.value)}
                />
              </div>
            </div>

            <button type="submit" className="btn btn-primary btn-sm" disabled={savingBank}>
              {savingBank ? 'Saving...' : 'Save payout account'}
            </button>
          </form>
        </div>

        <div className="card-flat">
          <h2 style={{ fontSize: '1.08rem', marginBottom: 12 }}>Daily Breakdown</h2>
          <div style={{ maxHeight: 380, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: 6 }}>
            {dailyList.map((row) => (
              <div
                key={row.day}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  padding: '8px 12px',
                  borderRadius: 10,
                  background: 'var(--surface-soft)',
                  fontSize: '0.88rem',
                }}
              >
                <div>
                  <span className="mono" style={{ fontWeight: 600 }}>
                    {row.day}
                  </span>
                  <span style={{ color: 'var(--ink-muted)', marginLeft: 10, fontSize: '0.8rem' }}>
                    {row.verified_rounds} rounds
                  </span>
                </div>
                <strong style={{ color: row.amount_cents > 0 ? 'var(--purple)' : 'var(--ink-muted)' }}>
                  {formatEur(row.amount_cents)}
                </strong>
              </div>
            ))}
          </div>
        </div>
      </div>
    </DashboardLayout>
  );
}

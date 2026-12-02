import React, { useState } from 'react';
import {
  Check,
  ChevronDown,
  ChevronUp,
  Coins,
  Gauge,
  Globe2,
  Handshake,
  Lock,
  ShieldCheck,
  Sparkles,
  Zap,
} from 'lucide-react';

export const PRIMARY_ROUTING_MODES = [
  {
    value: 'own_first',
    title: 'Own pool, then partners',
    badge: 'Recommended · $0',
    badgeCls: 'badge-green',
    icon: ShieldCheck,
    usesPublic: false,
    desc: 'Runs on your pool’s workers first, then approved partner pools. Stays 100% private with zero credit spend.',
  },
  {
    value: 'local_only',
    title: 'This pool only',
    badge: '$0 · Strict',
    badgeCls: 'badge-purple',
    icon: Lock,
    usesPublic: false,
    desc: 'Strictly confined to workers enrolled in this pool. Rejects requests rather than leaving your hardware.',
  },
  {
    value: 'own_then_public',
    title: 'Own pool + public overflow',
    badge: 'Hybrid · Overflow',
    badgeCls: 'badge-amber',
    icon: Zap,
    usesPublic: true,
    desc: 'Runs free on your own workers first; overflows to verified public workers when your pool is busy or offline.',
  },
  {
    value: 'public_only',
    title: 'Public network only',
    badge: 'No hardware needed',
    badgeCls: 'badge-gray',
    icon: Globe2,
    usesPublic: true,
    desc: 'Routes directly to verified public network quorums using this pool’s credit balance.',
  },
];

export const ADVANCED_ROUTING_MODES = [
  {
    value: 'specific_pools_only',
    title: 'Approved partner pools only',
    badge: 'Partners only',
    badgeCls: 'badge-purple',
    icon: Handshake,
    usesPublic: false,
    desc: 'Only dispatches to explicitly granted partner pools; ignores public workers.',
  },
  {
    value: 'partner_then_public',
    title: 'Partners first, then public',
    badge: 'Hybrid',
    badgeCls: 'badge-amber',
    icon: Sparkles,
    usesPublic: true,
    desc: 'Tries approved partner pools first, then overflows to the public network.',
  },
  {
    value: 'cost_optimized',
    title: 'Cost optimized',
    badge: 'Lowest cost',
    badgeCls: 'badge-green',
    icon: Coins,
    usesPublic: true,
    desc: 'Always prefers zero-cost own/partner workers first, then the cheapest eligible public quorums.',
  },
  {
    value: 'latency_optimized',
    title: 'Latency optimized',
    badge: 'Fastest RTT',
    badgeCls: 'badge-purple',
    icon: Gauge,
    usesPublic: true,
    desc: 'Picks the lowest-latency eligible warm execution path across your pool, partners, and public network.',
  },
];

export const ALL_ROUTING_MODES = [...PRIMARY_ROUTING_MODES, ...ADVANCED_ROUTING_MODES];

/**
 * Reusable visual routing & public-policy selector shared by CreatePoolPage and Pool Settings.
 */
export default function RoutingModePicker({
  routingMode,
  onChangeMode,
  publicEnabled,
  onChangePublicEnabled,
  allowPublicServing,
  onChangeAllowPublicServing,
  maxDailySpend,
  onChangeMaxDailySpend,
}) {
  const isAdvancedSelected = ADVANCED_ROUTING_MODES.some((m) => m.value === routingMode);
  const [showAdvanced, setShowAdvanced] = useState(isAdvancedSelected);

  const handleSelectMode = (modeObj) => {
    onChangeMode(modeObj.value);
    if (onChangePublicEnabled) {
      onChangePublicEnabled(Boolean(modeObj.usesPublic));
    }
  };

  const renderModeCard = (m) => {
    const Icon = m.icon;
    const active = routingMode === m.value;
    return (
      <button
        key={m.value}
        type="button"
        onClick={() => handleSelectMode(m)}
        style={{
          textAlign: 'left',
          cursor: 'pointer',
          padding: '14px 15px',
          borderRadius: 12,
          border: active ? '2px solid var(--purple)' : '1px solid var(--border)',
          background: active ? '#f6f2ff' : '#fff',
          display: 'flex',
          flexDirection: 'column',
          gap: 6,
          transition: 'border-color 0.15s ease, background 0.15s ease',
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 7, fontWeight: 700, fontSize: '0.92rem', color: 'var(--ink)' }}>
            <Icon size={15} color={active ? 'var(--purple)' : 'var(--ink-muted)'} />
            {m.title}
          </span>
          <span className={`badge ${m.badgeCls}`} style={{ fontSize: '0.7rem', flexShrink: 0 }}>
            {active ? <Check size={11} style={{ marginRight: 3, verticalAlign: '-1px' }} /> : null}
            {m.badge}
          </span>
        </div>
        <div style={{ fontSize: '0.8rem', color: 'var(--ink-muted)', lineHeight: 1.45 }}>
          {m.desc}
        </div>
      </button>
    );
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      <div>
        <div style={{ fontWeight: 700, fontSize: '0.92rem', marginBottom: 8 }}>
          Inference routing mode
        </div>
        <div className="grid-2" style={{ gap: 10 }}>
          {PRIMARY_ROUTING_MODES.map(renderModeCard)}
        </div>

        <div style={{ marginTop: 10 }}>
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={() => setShowAdvanced((v) => !v)}
            style={{ paddingLeft: 4, fontSize: '0.82rem', color: 'var(--ink-muted)' }}
          >
            {showAdvanced ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
            {showAdvanced ? 'Hide advanced routing modes' : 'Show 4 advanced routing modes (partner-only, cost, latency)'}
          </button>
          {showAdvanced && (
            <div className="grid-2" style={{ gap: 10, marginTop: 8 }}>
              {ADVANCED_ROUTING_MODES.map(renderModeCard)}
            </div>
          )}
        </div>
      </div>

      {/* Pool-governed public network policies */}
      <div className="grid-2" style={{ gap: 10 }}>
        <label
          style={{
            display: 'flex',
            alignItems: 'flex-start',
            gap: 10,
            padding: '12px 14px',
            borderRadius: 10,
            border: publicEnabled ? '1.5px solid var(--purple-border)' : '1px solid var(--border)',
            background: publicEnabled ? '#fbfaff' : 'var(--surface-soft)',
            cursor: 'pointer',
          }}
        >
          <input
            type="checkbox"
            checked={Boolean(publicEnabled)}
            onChange={(e) => onChangePublicEnabled(e.target.checked)}
            style={{ marginTop: 3 }}
          />
          <div>
            <div style={{ fontWeight: 600, fontSize: '0.86rem' }}>
              Outbound public overflow
            </div>
            <div style={{ fontSize: '0.78rem', color: 'var(--ink-muted)', marginTop: 2, lineHeight: 1.4 }}>
              Allow API keys in this pool to overflow requests onto Public Network workers when needed (spends pool credits).
            </div>
          </div>
        </label>

        <label
          style={{
            display: 'flex',
            alignItems: 'flex-start',
            gap: 10,
            padding: '12px 14px',
            borderRadius: 10,
            border: allowPublicServing ? '1.5px solid var(--mint)' : '1px solid var(--border)',
            background: allowPublicServing ? '#f3fdf8' : 'var(--surface-soft)',
            cursor: 'pointer',
          }}
        >
          <input
            type="checkbox"
            checked={Boolean(allowPublicServing)}
            onChange={(e) => onChangeAllowPublicServing(e.target.checked)}
            style={{ marginTop: 3 }}
          />
          <div>
            <div style={{ fontWeight: 600, fontSize: '0.86rem' }}>
              Serve public jobs when idle (earn credits)
            </div>
            <div style={{ fontSize: '0.78rem', color: 'var(--ink-muted)', marginTop: 2, lineHeight: 1.4 }}>
              Allow idle workers in this pool to accept Public Network jobs after own &amp; connected pools. Enforced by the pool — CLI/Desktop flags cannot override it.
            </div>
          </div>
        </label>
      </div>

      {publicEnabled && (
        <div
          style={{
            padding: '12px 14px',
            borderRadius: 10,
            background: 'var(--surface-soft)',
            border: '1px solid var(--border)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: 12,
          }}
        >
          <div>
            <div style={{ fontWeight: 600, fontSize: '0.86rem' }}>Daily external spend cap (credits)</div>
            <div style={{ fontSize: '0.78rem', color: 'var(--ink-muted)' }}>
              Maximum credits this pool may spend per day on public overflow (leave 0 for no cap).
            </div>
          </div>
          <input
            className="input"
            type="number"
            min="0"
            style={{ width: 140 }}
            value={maxDailySpend}
            onChange={(e) => onChangeMaxDailySpend(e.target.value)}
          />
        </div>
      )}
    </div>
  );
}

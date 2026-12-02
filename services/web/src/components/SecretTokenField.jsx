import React, { useEffect, useState } from 'react';
import { Check, Copy, Eye, EyeOff } from 'lucide-react';

/**
 * Mask a token or secret for safe on-screen display so screenshots, screen-shares,
 * and shoulder-surfing do not leak live credentials.
 *
 * Preserves only a non-sensitive key prefix (e.g. `l0_api_`, `l0_pcontrib_`) and
 * the final 4 characters when long enough, replacing the secret body with bullets.
 */
export function maskSecret(value, { preservePrefix = true } = {}) {
  const s = String(value || '');
  if (!s) return '';
  if (preservePrefix) {
    const m = s.match(/^(l[t0]?_[a-z]+_)(.+)$/i);
    if (m && m[2].length > 8) {
      return `${m[1]}••••••••••••${m[2].slice(-4)}`;
    }
    if (m) {
      return `${m[1]}••••••••••••`;
    }
  }
  if (s.length <= 8) return '••••••••';
  return `${'•'.repeat(12)}${s.slice(-4)}`;
}

/**
 * Masked-by-default token display with explicit Reveal / Hide and Copy controls.
 * Copying always copies the real unmasked value (never the masked placeholder).
 */
export default function SecretTokenField({
  value,
  displayFormatter,
  label,
  copyLabel = 'Copy',
  copiedLabel = 'Copied',
  revealLabel = 'Reveal',
  hideLabel = 'Hide',
  preservePrefix = true,
  revealed: controlledRevealed,
  onToggleReveal,
  extraActions,
  style,
  valueStyle,
}) {
  const [internalRevealed, setInternalRevealed] = useState(false);
  const [copied, setCopied] = useState(false);

  const isControlled = typeof controlledRevealed === 'boolean';
  const revealed = isControlled ? controlledRevealed : internalRevealed;

  // Automatically re-mask whenever the underlying secret changes (e.g. pool switch or rotation)
  useEffect(() => {
    if (!isControlled) setInternalRevealed(false);
    setCopied(false);
  }, [value, isControlled]);

  const toggleReveal = () => {
    if (isControlled) {
      onToggleReveal?.(!controlledRevealed);
    } else {
      setInternalRevealed((prev) => !prev);
    }
  };

  const handleCopy = async () => {
    if (!value) return;
    try {
      await navigator.clipboard.writeText(value);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      // ignore clipboard errors
    }
  };

  const shownText = revealed
    ? (displayFormatter ? displayFormatter(value) : value)
    : maskSecret(value, { preservePrefix });

  return (
    <div style={style}>
      {label && (
        <div style={{ fontSize: '0.82rem', fontWeight: 600, marginBottom: 5, color: 'var(--ink-muted)' }}>
          {label}
        </div>
      )}
      <div className="token-row" style={{ flexWrap: 'wrap' }}>
        <span
          className="token-value mono"
          style={{
            flex: '1 1 220px',
            minWidth: 0,
            letterSpacing: revealed ? undefined : '0.04em',
            userSelect: revealed ? 'all' : 'none',
            ...valueStyle,
          }}
          aria-label={revealed ? 'Revealed secret value' : 'Masked secret value'}
        >
          {shownText}
        </span>
        <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6, flexShrink: 0, flexWrap: 'wrap' }}>
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={toggleReveal}
            aria-pressed={revealed}
            aria-label={revealed ? `${hideLabel} token` : `${revealLabel} token`}
          >
            {revealed ? <EyeOff size={14} /> : <Eye size={14} />}
            {revealed ? hideLabel : revealLabel}
          </button>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={handleCopy}
          >
            {copied ? <Check size={14} color="var(--mint)" /> : <Copy size={14} />}
            {copied ? copiedLabel : copyLabel}
          </button>
          {extraActions}
        </div>
      </div>
    </div>
  );
}

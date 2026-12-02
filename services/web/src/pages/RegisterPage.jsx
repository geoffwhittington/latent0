import React, { useEffect, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import QRCode from 'qrcode';
import {
  ArrowLeft,
  ArrowRight,
  Check,
  Copy,
  KeyRound,
  Mail,
  ShieldAlert,
  ShieldCheck,
  Smartphone,
  Sparkles,
} from 'lucide-react';
import { completeTotpRegistration, startTotpRegistration } from '../utils/api';
import { useAuth } from '../context/AuthContext';
import SecretTokenField from '../components/SecretTokenField';

function TokenCopyRow({ label, value }) {
  return (
    <SecretTokenField
      label={label}
      value={value}
      copyLabel="Copy"
      style={{ marginBottom: 12 }}
    />
  );
}

function formatSecretGroups(secret) {
  return String(secret || '').replace(/(.{4})/g, '$1 ').trim();
}

export default function RegisterPage() {
  const { loginWithTokens } = useAuth();
  const navigate = useNavigate();

  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [pending, setPending] = useState(null);
  const [qrDataUrl, setQrDataUrl] = useState('');
  const [totpCode, setTotpCode] = useState('');
  const [copiedSecret, setCopiedSecret] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');
  const [created, setCreated] = useState(null);

  useEffect(() => {
    let active = true;
    if (!pending?.otpauth_uri) {
      setQrDataUrl('');
      return () => {
        active = false;
      };
    }
    QRCode.toDataURL(pending.otpauth_uri, {
      width: 210,
      margin: 2,
      color: { dark: '#111827', light: '#ffffff' },
    })
      .then((url) => {
        if (active) setQrDataUrl(url);
      })
      .catch(() => {
        if (active) setQrDataUrl('');
      });
    return () => {
      active = false;
    };
  }, [pending?.otpauth_uri]);

  const handleStartRegistration = async (e) => {
    e.preventDefault();
    setError('');
    if (!email.trim()) {
      setError('Please enter your email address.');
      return;
    }
    if (password.length < 10) {
      setError('Password must be at least 10 characters long.');
      return;
    }
    if (password.length > 128) {
      setError('Password must be at most 128 characters long.');
      return;
    }
    if (password !== confirmPassword) {
      setError('Passwords do not match.');
      return;
    }
    setSubmitting(true);
    try {
      const res = await startTotpRegistration(email.trim(), password);
      setPending(res);
      setPassword('');
      setConfirmPassword('');
      setTotpCode('');
    } catch (err) {
      setError(err.message || 'Could not start account registration');
    } finally {
      setSubmitting(false);
    }
  };

  const handleCompleteTotp = async (e) => {
    e.preventDefault();
    setError('');
    const clean = totpCode.replace(/\D/g, '');
    if (clean.length !== 6) {
      setError('Enter the 6-digit code shown in your authenticator app.');
      return;
    }
    setSubmitting(true);
    try {
      const account = await completeTotpRegistration(pending.registration_id, clean);
      await loginWithTokens({
        userToken: account.user_token,
        apiToken: account.api_token,
        contributorToken: account.contributor_token,
      });
      setCreated({ ...account, email: account.email || pending.email });
    } catch (err) {
      setError(err.message || 'Invalid authenticator code');
    } finally {
      setSubmitting(false);
    }
  };

  const copySecret = async () => {
    if (!pending?.secret) return;
    try {
      await navigator.clipboard.writeText(pending.secret);
      setCopiedSecret(true);
      setTimeout(() => setCopiedSecret(false), 1600);
    } catch {
      // ignore
    }
  };

  return (
    <section className="section">
      <div className="container" style={{ maxWidth: 560 }}>
        <div className="card">
          <div className="eyebrow">
            {created ? 'Account active' : pending ? 'Step 2 of 2 · Authenticator 2FA' : 'Step 1 of 2 · Get started'}
          </div>
          <h1 style={{ fontSize: '1.75rem', marginBottom: 8 }}>
            {created
              ? 'Your Latent0 account is ready'
              : pending
                ? 'Configure 2-Factor Authentication'
                : 'Create a Latent0 account'}
          </h1>

          {!pending && !created && (
            <>
              <p style={{ color: 'var(--ink-muted)', marginTop: 0, marginBottom: 20 }}>
                No email confirmation is required. Choose your email and password below, then
                configure a TOTP authenticator app (Google Authenticator, 1Password, Authy, Apple
                Passwords, or Bitwarden) as your second factor to activate your account.
              </p>

              {error && <div className="alert alert-error">{error}</div>}

              <form onSubmit={handleStartRegistration}>
                <div className="field">
                  <label htmlFor="registerEmail">Email address</label>
                  <input
                    id="registerEmail"
                    type="email"
                    className="input"
                    placeholder="you@example.com"
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    autoComplete="email"
                    autoFocus
                  />
                </div>

                <div className="field">
                  <label htmlFor="registerPassword">Password (min 10 characters)</label>
                  <input
                    id="registerPassword"
                    type="password"
                    className="input"
                    placeholder="Choose a strong password"
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    autoComplete="new-password"
                    minLength={10}
                    maxLength={128}
                  />
                </div>

                <div className="field">
                  <label htmlFor="registerConfirmPassword">Confirm password</label>
                  <input
                    id="registerConfirmPassword"
                    type="password"
                    className="input"
                    placeholder="Re-enter your password"
                    value={confirmPassword}
                    onChange={(e) => setConfirmPassword(e.target.value)}
                    autoComplete="new-password"
                    minLength={10}
                    maxLength={128}
                  />
                </div>

                <button
                  type="submit"
                  className="btn btn-primary"
                  style={{ width: '100%' }}
                  disabled={submitting}
                >
                  <Smartphone size={16} />
                  {submitting ? 'Preparing 2FA setup...' : 'Continue to 2FA Setup'}
                </button>
              </form>

              <div
                style={{
                  marginTop: 20,
                  paddingTop: 18,
                  borderTop: '1px solid var(--border)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  fontSize: '0.9rem',
                }}
              >
                <span style={{ color: 'var(--ink-muted)' }}>Already have an account?</span>
                <Link
                  to="/login"
                  style={{
                    color: 'var(--purple)',
                    fontWeight: 600,
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: 4,
                  }}
                >
                  <KeyRound size={14} /> Sign in <ArrowRight size={14} />
                </Link>
              </div>
            </>
          )}

          {pending && !created && (
            <>
              <p style={{ color: 'var(--ink-muted)', marginTop: 0, marginBottom: 18, fontSize: '0.93rem' }}>
                Scan this QR code with your authenticator app for <strong>{pending.email}</strong>{' '}
                (or enter the setup key manually), then enter the 6-digit code to finish creating
                your account.
              </p>

              {error && <div className="alert alert-error">{error}</div>}

              <div
                style={{
                  display: 'flex',
                  flexDirection: 'column',
                  alignItems: 'center',
                  gap: 14,
                  padding: '18px 16px',
                  borderRadius: 12,
                  background: 'var(--surface-soft)',
                  border: '1px solid var(--border)',
                  marginBottom: 18,
                }}
              >
                {qrDataUrl ? (
                  <img
                    src={qrDataUrl}
                    alt={`TOTP QR code for ${pending.email}`}
                    width={210}
                    height={210}
                    style={{ borderRadius: 8, background: '#fff', padding: 6 }}
                  />
                ) : (
                  <div style={{ padding: 24, color: 'var(--ink-muted)', fontSize: '0.86rem' }}>
                    Generating QR code…
                  </div>
                )}

                <div style={{ width: '100%' }}>
                  <div style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--ink-muted)', marginBottom: 6, textAlign: 'center' }}>
                    Manual setup key (SHA-1 · 6 digits · 30s)
                  </div>
                  <SecretTokenField
                    value={pending.secret}
                    displayFormatter={formatSecretGroups}
                    preservePrefix={false}
                    copyLabel="Copy"
                    valueStyle={{ letterSpacing: '0.06em', fontSize: '0.86rem' }}
                  />
                </div>
              </div>

              <form onSubmit={handleCompleteTotp}>
                <div className="field">
                  <label htmlFor="totpCode">6-digit authenticator code</label>
                  <input
                    id="totpCode"
                    type="text"
                    inputMode="numeric"
                    autoComplete="one-time-code"
                    className="input mono"
                    placeholder="123456"
                    maxLength={7}
                    value={totpCode}
                    onChange={(e) => setTotpCode(e.target.value.replace(/[^\d\s-]/g, ''))}
                    style={{ fontSize: '1.25rem', letterSpacing: '0.25em', textAlign: 'center' }}
                    autoFocus
                  />
                </div>

                <div style={{ display: 'flex', gap: 10 }}>
                  <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={() => {
                      setPending(null);
                      setTotpCode('');
                      setError('');
                    }}
                    disabled={submitting}
                  >
                    <ArrowLeft size={15} /> Back
                  </button>
                  <button
                    type="submit"
                    className="btn btn-primary"
                    style={{ flex: 1 }}
                    disabled={submitting}
                  >
                    <ShieldCheck size={16} />
                    {submitting ? 'Verifying 2FA...' : 'Verify 2FA & Create Account'}
                  </button>
                </div>
              </form>
            </>
          )}

          {created && (
            <>
              <div className="alert alert-info" style={{ display: 'flex', gap: 10, alignItems: 'flex-start' }}>
                <ShieldAlert size={18} style={{ flexShrink: 0, marginTop: 2 }} />
                <span>
                  Your password and TOTP 2FA are active, and your tokens are ready (only hashes are
                  stored on the server). Sign in anytime with <strong>{created.email}</strong>, your
                  password, and your 6-digit authenticator code—no confirmation email needed.
                </span>
              </div>

              <div style={{ fontSize: '0.84rem', color: 'var(--ink-muted)', marginBottom: 14 }}>
                <Mail size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
                Account: <strong>{created.email}</strong> &middot;{' '}
                <code className="mono">{created.user_id}</code>
              </div>

              <TokenCopyRow label="API Token (for /v1/chat/completions & SDKs)" value={created.api_token} />
              <TokenCopyRow label="Contributor Token (for running worker nodes)" value={created.contributor_token} />
              <TokenCopyRow label="User Token (for CLI & API automation)" value={created.user_token} />

              <div style={{ display: 'flex', gap: 10, marginTop: 20, flexWrap: 'wrap' }}>
                <button
                  type="button"
                  className="btn btn-primary"
                  style={{ flex: 1 }}
                  onClick={() => navigate('/dashboard')}
                >
                  <Sparkles size={15} /> Go to Dashboard <ArrowRight size={15} />
                </button>
                <button
                  type="button"
                  className="btn btn-secondary"
                  style={{ flex: 1 }}
                  onClick={() => navigate('/playground')}
                >
                  Open Playground
                </button>
              </div>
            </>
          )}
        </div>
      </div>
    </section>
  );
}

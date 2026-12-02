import React, { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { ArrowLeft, ArrowRight, KeyRound, Lock, Mail, ShieldCheck } from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { discoverAuth, loginWithPassword, verifyLogin2fa } from '../utils/api';

export default function LoginPage() {
  const { loginWithTokens } = useAuth();
  const navigate = useNavigate();

  // Steps: 'email' -> 'password' -> '2fa'
  const [step, setStep] = useState('email');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [challengeId, setChallengeId] = useState('');
  const [totpCode, setTotpCode] = useState('');

  const [error, setError] = useState('');
  const [info, setInfo] = useState('');
  const [submitting, setSubmitting] = useState(false);

  const resetToEmail = () => {
    setStep('email');
    setPassword('');
    setChallengeId('');
    setTotpCode('');
    setError('');
    setInfo('');
  };

  const handleDiscoverEmail = async (e) => {
    e.preventDefault();
    setError('');
    setInfo('');
    const trimmed = email.trim();
    if (!trimmed) {
      setError('Please enter your email address.');
      return;
    }
    setSubmitting(true);
    try {
      const res = await discoverAuth(trimmed);
      if (res?.email) setEmail(res.email);
      if (res?.method === 'saml') {
        if (res.sso_url) {
          window.location.assign(res.sso_url);
          return;
        }
        setInfo(
          `Your organization uses SAML SSO${res.sso_provider ? ` (${res.sso_provider})` : ''}. ` +
            'Contact your workspace administrator to finish SAML IdP configuration.'
        );
        return;
      }
      setPassword('');
      setStep('password');
    } catch (err) {
      setError(err.message || 'Please enter a valid email address.');
    } finally {
      setSubmitting(false);
    }
  };

  const handlePasswordSubmit = async (e) => {
    e.preventDefault();
    setError('');
    setInfo('');
    if (!password) {
      setError('Please enter your password.');
      return;
    }
    setSubmitting(true);
    try {
      const res = await loginWithPassword(email.trim(), password);
      if (res?.status === 'requires_2fa' && res?.challenge_id) {
        setChallengeId(res.challenge_id);
        setPassword('');
        setTotpCode('');
        setStep('2fa');
        return;
      }
      if (res?.status === 'authenticated' && res?.user_token) {
        await loginWithTokens({ userToken: res.user_token });
        navigate('/dashboard');
        return;
      }
      setError('Unexpected response from authentication server.');
    } catch (err) {
      if (err.status === 401) {
        setError('Invalid email or password.');
      } else {
        setError(err.message || 'Could not sign in.');
      }
    } finally {
      setSubmitting(false);
    }
  };

  const handle2faSubmit = async (e) => {
    e.preventDefault();
    setError('');
    const clean = totpCode.replace(/\D/g, '');
    if (clean.length !== 6) {
      setError('Enter the 6-digit code from your authenticator app.');
      return;
    }
    setSubmitting(true);
    try {
      const res = await verifyLogin2fa(challengeId, clean);
      await loginWithTokens({ userToken: res.user_token });
      navigate('/dashboard');
    } catch (err) {
      if (err.status === 401) {
        setError(
          err.message ||
            'Invalid or already-used 6-digit authenticator code. Wait for the next code and try again.'
        );
      } else {
        setError(err.message || 'Could not verify 2FA code.');
      }
    } finally {
      setSubmitting(false);
    }
  };

  const eyebrowText =
    step === '2fa'
      ? 'Two-factor verification'
      : step === 'password'
        ? 'Password sign-in'
        : 'Account access';

  const headingText =
    step === '2fa'
      ? 'Enter your 2FA code'
      : step === 'password'
        ? 'Enter your password'
        : 'Sign in to Latent0';

  return (
    <section className="section">
      <div className="container" style={{ maxWidth: 480 }}>
        <div className="card">
          <div className="eyebrow">{eyebrowText}</div>
          <h1 style={{ fontSize: '1.75rem', marginBottom: 12 }}>{headingText}</h1>

          {error && <div className="alert alert-error">{error}</div>}
          {info && <div className="alert alert-info">{info}</div>}

          {step === 'email' && (
            <form onSubmit={handleDiscoverEmail}>
              <p style={{ color: 'var(--ink-muted)', marginTop: 0, fontSize: '0.92rem' }}>
                Enter your email address to continue. Password + authenticator 2FA and organization
                SAML SSO are routed automatically.
              </p>
              <div className="field">
                <label htmlFor="loginEmail">Email address</label>
                <input
                  id="loginEmail"
                  type="email"
                  className="input"
                  placeholder="you@example.com"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  autoComplete="username"
                  autoFocus
                />
              </div>
              <button
                type="submit"
                className="btn btn-primary"
                style={{ width: '100%' }}
                disabled={submitting}
              >
                <Mail size={16} />
                {submitting ? 'Continuing...' : 'Continue'}
                <ArrowRight size={15} />
              </button>
            </form>
          )}

          {step === 'password' && (
            <form onSubmit={handlePasswordSubmit}>
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: 10,
                  padding: '10px 12px',
                  borderRadius: 10,
                  background: 'var(--surface-soft)',
                  border: '1px solid var(--border)',
                  marginBottom: 16,
                  fontSize: '0.88rem',
                }}
              >
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8, minWidth: 0 }}>
                  <Mail size={14} color="var(--ink-muted)" style={{ flexShrink: 0 }} />
                  <strong style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>{email}</strong>
                </span>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={resetToEmail}
                  disabled={submitting}
                >
                  Change
                </button>
              </div>

              <div className="field">
                <label htmlFor="loginPassword">Password</label>
                <input
                  id="loginPassword"
                  type="password"
                  className="input"
                  placeholder="Enter your password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  autoComplete="current-password"
                  autoFocus
                />
              </div>

              <button
                type="submit"
                className="btn btn-primary"
                style={{ width: '100%' }}
                disabled={submitting}
              >
                <Lock size={16} />
                {submitting ? 'Checking password...' : 'Continue'}
                <ArrowRight size={15} />
              </button>
            </form>
          )}

          {step === '2fa' && (
            <form onSubmit={handle2faSubmit}>
              <p style={{ color: 'var(--ink-muted)', marginTop: 0, fontSize: '0.92rem' }}>
                Password verified for <strong>{email}</strong>. Enter the 6-digit code from your
                authenticator app to finish signing in.
              </p>

              <div className="field">
                <label htmlFor="loginTotp">6-digit authenticator code</label>
                <input
                  id="loginTotp"
                  type="text"
                  inputMode="numeric"
                  autoComplete="one-time-code"
                  className="input mono"
                  placeholder="123456"
                  maxLength={7}
                  value={totpCode}
                  onChange={(e) => setTotpCode(e.target.value.replace(/[^\d\s-]/g, ''))}
                  style={{ fontSize: '1.25rem', letterSpacing: '0.24em', textAlign: 'center' }}
                  autoFocus
                />
              </div>

              <div style={{ display: 'flex', gap: 10 }}>
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={resetToEmail}
                  disabled={submitting}
                >
                  <ArrowLeft size={15} /> Start over
                </button>
                <button
                  type="submit"
                  className="btn btn-primary"
                  style={{ flex: 1 }}
                  disabled={submitting}
                >
                  <ShieldCheck size={16} />
                  {submitting ? 'Verifying...' : 'Verify & Sign in'}
                </button>
              </div>
            </form>
          )}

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
            <span style={{ color: 'var(--ink-muted)' }}>New to Latent0?</span>
            <Link
              to="/register"
              style={{
                color: 'var(--purple)',
                fontWeight: 600,
                display: 'inline-flex',
                alignItems: 'center',
                gap: 4,
              }}
            >
              <KeyRound size={14} /> Create account <ArrowRight size={14} />
            </Link>
          </div>
        </div>
      </div>
    </section>
  );
}

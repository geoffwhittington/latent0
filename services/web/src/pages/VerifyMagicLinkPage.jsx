import React, { useEffect, useState } from 'react';
import { Link, useNavigate, useSearchParams } from 'react-router-dom';
import { CheckCircle2, XCircle } from 'lucide-react';
import { verifyMagicLink } from '../utils/api';
import { useAuth } from '../context/AuthContext';

export default function VerifyMagicLinkPage() {
  const [params] = useSearchParams();
  const { loginWithTokens } = useAuth();
  const navigate = useNavigate();

  const token = params.get('token') || '';
  const [status, setStatus] = useState(token ? 'verifying' : 'error');
  const [error, setError] = useState(token ? '' : 'Missing login token in URL.');

  useEffect(() => {
    if (!token) return;
    let cancelled = false;
    verifyMagicLink(token)
      .then(async (res) => {
        if (cancelled) return;
        await loginWithTokens({ userToken: res.user_token });
        setStatus('done');
        setTimeout(() => {
          navigate('/dashboard', { replace: true });
        }, 700);
      })
      .catch((err) => {
        if (cancelled) return;
        setStatus('error');
        setError(err.message || 'Magic link is invalid or expired.');
      });
    return () => {
      cancelled = true;
    };
  }, [token, loginWithTokens, navigate]);

  return (
    <section className="section">
      <div className="container" style={{ maxWidth: 460 }}>
        <div className="card" style={{ textAlign: 'center' }}>
          {status === 'verifying' && (
            <>
              <div className="eyebrow">Passwordless sign in</div>
              <h1 style={{ fontSize: '1.5rem', marginBottom: 8 }}>Verifying your link...</h1>
              <p style={{ color: 'var(--ink-muted)', margin: 0 }}>
                Signing you in to your Latent0 account.
              </p>
            </>
          )}

          {status === 'done' && (
            <>
              <CheckCircle2 size={36} color="var(--mint)" style={{ marginBottom: 10 }} />
              <h1 style={{ fontSize: '1.5rem', marginBottom: 8 }}>Signed in</h1>
              <p style={{ color: 'var(--ink-muted)', margin: 0 }}>
                Redirecting to your dashboard...
              </p>
            </>
          )}

          {status === 'error' && (
            <>
              <XCircle size={36} color="var(--danger)" style={{ marginBottom: 10 }} />
              <h1 style={{ fontSize: '1.5rem', marginBottom: 8 }}>Link invalid or expired</h1>
              <p style={{ color: 'var(--ink-muted)', marginBottom: 20 }}>{error}</p>
              <Link to="/login" className="btn btn-primary">
                Back to Sign in
              </Link>
            </>
          )}
        </div>
      </div>
    </section>
  );
}

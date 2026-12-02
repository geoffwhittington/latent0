import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import QRCode from 'qrcode';
import { AlertTriangle, Lock, LogOut, Mail, ShieldCheck, Smartphone, Trash2, User } from 'lucide-react';
import DashboardLayout from '../components/DashboardLayout';
import SecretTokenField from '../components/SecretTokenField';
import { useAuth } from '../context/AuthContext';
import {
  changePassword,
  confirmTotp,
  deleteAccount,
  getDeleteAccountPreview,
  setupTotp,
} from '../utils/api';

function formatSecretGroups(secret) {
  return String(secret || '').replace(/(.{4})/g, '$1 ').trim();
}

export default function SettingsPage() {
  const { me, session, logout, refreshMe } = useAuth();
  const navigate = useNavigate();

  const [totpSetup, setTotpSetup] = useState(null);
  const [qrDataUrl, setQrDataUrl] = useState('');
  const [code, setCode] = useState('');
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState('');
  const [err, setErr] = useState('');

  const [currentPassword, setCurrentPassword] = useState('');
  const [newPassword, setNewPassword] = useState('');
  const [confirmNewPassword, setConfirmNewPassword] = useState('');
  const [pwBusy, setPwBusy] = useState(false);
  const [pwMsg, setPwMsg] = useState('');
  const [pwErr, setPwErr] = useState('');

  // Danger Zone — Delete Account
  const [deleteOpen, setDeleteOpen] = useState(false);
  const [deletePreview, setDeletePreview] = useState(null);
  const [deletePreviewLoading, setDeletePreviewLoading] = useState(false);
  const [deleteConfirm, setDeleteConfirm] = useState('');
  const [deletePassword, setDeletePassword] = useState('');
  const [deleteBusy, setDeleteBusy] = useState(false);
  const [deleteErr, setDeleteErr] = useState('');

  useEffect(() => {
    let active = true;
    if (!totpSetup?.otpauth_uri) {
      setQrDataUrl('');
      return () => {
        active = false;
      };
    }
    QRCode.toDataURL(totpSetup.otpauth_uri, {
      width: 196,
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
  }, [totpSetup?.otpauth_uri]);

  const handleLogout = () => {
    logout();
    navigate('/');
  };

  const handleStartTotp = async () => {
    setErr('');
    setMsg('');
    setBusy(true);
    try {
      const res = await setupTotp(session?.userToken);
      setTotpSetup(res);
      setCode('');
    } catch (e) {
      setErr(e.message || 'Could not start 2FA setup');
    } finally {
      setBusy(false);
    }
  };

  const handleConfirmTotp = async (e) => {
    e.preventDefault();
    setErr('');
    setMsg('');
    const clean = code.replace(/\D/g, '');
    if (clean.length !== 6) {
      setErr('Enter the 6-digit code from your authenticator app.');
      return;
    }
    setBusy(true);
    try {
      await confirmTotp(session?.userToken, totpSetup.secret, clean);
      setTotpSetup(null);
      setCode('');
      setMsg('TOTP 2-Factor Authentication is now active on your account.');
      if (refreshMe) await refreshMe();
    } catch (e) {
      setErr(e.message || 'Invalid 6-digit authenticator code');
    } finally {
      setBusy(false);
    }
  };

  const handleChangePassword = async (e) => {
    e.preventDefault();
    setPwErr('');
    setPwMsg('');
    if (me?.has_password && !currentPassword) {
      setPwErr('Enter your current password.');
      return;
    }
    if (newPassword.length < 10) {
      setPwErr('New password must be at least 10 characters long.');
      return;
    }
    if (newPassword.length > 128) {
      setPwErr('New password must be at most 128 characters long.');
      return;
    }
    if (newPassword !== confirmNewPassword) {
      setPwErr('New passwords do not match.');
      return;
    }
    setPwBusy(true);
    try {
      await changePassword(
        session?.userToken,
        me?.has_password ? currentPassword : null,
        newPassword
      );
      setCurrentPassword('');
      setNewPassword('');
      setConfirmNewPassword('');
      setPwMsg(me?.has_password ? 'Password updated.' : 'Password set on your account.');
      if (refreshMe) await refreshMe();
    } catch (e2) {
      setPwErr(e2.message || 'Could not update password');
    } finally {
      setPwBusy(false);
    }
  };

  const openDeletePanel = async () => {
    setDeleteOpen(true);
    setDeleteErr('');
    setDeleteConfirm('');
    setDeletePassword('');
    if (!session?.userToken) return;
    setDeletePreviewLoading(true);
    try {
      const preview = await getDeleteAccountPreview(session.userToken);
      setDeletePreview(preview);
    } catch (e) {
      setDeleteErr(e.message || 'Could not load pool impact preview.');
    } finally {
      setDeletePreviewLoading(false);
    }
  };

  const handleDeleteAccount = async (e) => {
    e.preventDefault();
    setDeleteErr('');
    if (deleteConfirm.trim() !== 'DELETE') {
      setDeleteErr('Type DELETE to confirm permanent account deletion.');
      return;
    }
    if (me?.has_password && !deletePassword) {
      setDeleteErr('Enter your current password to confirm account deletion.');
      return;
    }
    setDeleteBusy(true);
    try {
      await deleteAccount(session?.userToken, {
        confirm: deleteConfirm.trim(),
        password: me?.has_password ? deletePassword : undefined,
      });
      logout();
      navigate('/', { replace: true });
    } catch (e2) {
      setDeleteErr(e2.message || 'Could not delete account.');
    } finally {
      setDeleteBusy(false);
    }
  };

  return (
    <DashboardLayout>
      <div className="dash-status-header">
        <div>
          <h1 style={{ fontSize: '1.5rem' }}>Account Settings</h1>
          <div style={{ fontSize: '0.88rem', color: 'var(--ink-muted)' }}>
            Manage your Latent0 account, TOTP 2-Factor Authentication, and browser session.
          </div>
        </div>
      </div>

      <div style={{ display: 'flex', flexDirection: 'column', gap: 18, maxWidth: 560 }}>
        <div className="card-flat">
          <div style={{ marginBottom: 16 }}>
            <div style={{ fontSize: '0.82rem', color: 'var(--ink-muted)', marginBottom: 4 }}>
              <Mail size={13} style={{ verticalAlign: 'middle', marginRight: 5 }} />
              Email Address
            </div>
            <div style={{ fontWeight: 600 }}>{me?.email || 'No email linked (token-only account)'}</div>
          </div>

          <div style={{ marginBottom: 20 }}>
            <div style={{ fontSize: '0.82rem', color: 'var(--ink-muted)', marginBottom: 4 }}>
              <User size={13} style={{ verticalAlign: 'middle', marginRight: 5 }} />
              User ID
            </div>
            <code className="mono" style={{ fontSize: '0.86rem' }}>
              {me?.user_id || session?.userId}
            </code>
          </div>

          <button type="button" className="btn btn-secondary btn-sm" onClick={handleLogout}>
            <LogOut size={14} /> Sign out of this browser
          </button>
        </div>

        <div className="card-flat">
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, marginBottom: 10 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <Lock size={17} color="var(--purple)" />
              <h2 style={{ fontSize: '1.05rem', margin: 0 }}>Password</h2>
            </div>
            <span className={`badge ${me?.has_password ? 'badge-green' : 'badge-amber'}`}>
              {me?.has_password ? 'Configured' : 'Not set'}
            </span>
          </div>

          <p style={{ fontSize: '0.86rem', color: 'var(--ink-muted)', marginTop: 0, marginBottom: 14 }}>
            Your password is the primary sign-in factor, paired with your 6-digit authenticator 2FA
            code. Stored as a salted PBKDF2-HMAC-SHA256 hash.
          </p>

          {pwMsg && <div className="alert alert-success" style={{ marginBottom: 12 }}>{pwMsg}</div>}
          {pwErr && <div className="alert alert-error" style={{ marginBottom: 12 }}>{pwErr}</div>}

          <form onSubmit={handleChangePassword}>
            {me?.has_password && (
              <div className="field">
                <label htmlFor="settingsCurrentPassword">Current password</label>
                <input
                  id="settingsCurrentPassword"
                  type="password"
                  className="input"
                  value={currentPassword}
                  onChange={(e) => setCurrentPassword(e.target.value)}
                  autoComplete="current-password"
                />
              </div>
            )}
            <div className="field">
              <label htmlFor="settingsNewPassword">
                {me?.has_password ? 'New password' : 'Set password'} (min 10 characters)
              </label>
              <input
                id="settingsNewPassword"
                type="password"
                className="input"
                value={newPassword}
                onChange={(e) => setNewPassword(e.target.value)}
                autoComplete="new-password"
                minLength={10}
                maxLength={128}
              />
            </div>
            <div className="field">
              <label htmlFor="settingsConfirmNewPassword">Confirm new password</label>
              <input
                id="settingsConfirmNewPassword"
                type="password"
                className="input"
                value={confirmNewPassword}
                onChange={(e) => setConfirmNewPassword(e.target.value)}
                autoComplete="new-password"
                minLength={10}
                maxLength={128}
              />
            </div>
            <button type="submit" className="btn btn-primary btn-sm" disabled={pwBusy}>
              <Lock size={14} />
              {pwBusy ? 'Saving...' : me?.has_password ? 'Update Password' : 'Set Password'}
            </button>
          </form>
        </div>

        <div className="card-flat">
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, marginBottom: 10 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <ShieldCheck size={17} color="var(--purple)" />
              <h2 style={{ fontSize: '1.05rem', margin: 0 }}>2-Factor Authentication (TOTP)</h2>
            </div>
            <span className={`badge ${me?.totp_enabled ? 'badge-green' : 'badge-amber'}`}>
              {me?.totp_enabled ? 'Enabled' : 'Not configured'}
            </span>
          </div>

          <p style={{ fontSize: '0.86rem', color: 'var(--ink-muted)', marginTop: 0, marginBottom: 14 }}>
            Use an authenticator app (Google Authenticator, 1Password, Authy, Apple Passwords, or
            Bitwarden) as your second factor after entering your password.
          </p>

          {msg && <div className="alert alert-success" style={{ marginBottom: 12 }}>{msg}</div>}
          {err && <div className="alert alert-error" style={{ marginBottom: 12 }}>{err}</div>}

          {!totpSetup ? (
            <button type="button" className="btn btn-primary btn-sm" onClick={handleStartTotp} disabled={busy}>
              <Smartphone size={14} />
              {busy ? 'Generating...' : me?.totp_enabled ? 'Rotate TOTP Secret' : 'Configure TOTP 2FA'}
            </button>
          ) : (
            <div>
              <div
                style={{
                  display: 'flex',
                  flexDirection: 'column',
                  alignItems: 'center',
                  gap: 12,
                  padding: 14,
                  borderRadius: 10,
                  background: 'var(--surface-soft)',
                  border: '1px solid var(--border)',
                  marginBottom: 14,
                }}
              >
                {qrDataUrl && (
                  <img
                    src={qrDataUrl}
                    alt="TOTP QR code"
                    width={196}
                    height={196}
                    style={{ borderRadius: 8, background: '#fff', padding: 6 }}
                  />
                )}
                <SecretTokenField
                  value={totpSetup.secret}
                  displayFormatter={formatSecretGroups}
                  preservePrefix={false}
                  copyLabel="Copy Secret"
                  style={{ width: '100%' }}
                  valueStyle={{ fontSize: '0.84rem', letterSpacing: '0.06em' }}
                />
              </div>

              <form onSubmit={handleConfirmTotp}>
                <div className="field">
                  <label htmlFor="settingsTotpCode">6-digit authenticator code</label>
                  <input
                    id="settingsTotpCode"
                    type="text"
                    inputMode="numeric"
                    className="input mono"
                    placeholder="123456"
                    maxLength={7}
                    value={code}
                    onChange={(e) => setCode(e.target.value.replace(/[^\d\s-]/g, ''))}
                    style={{ textAlign: 'center', letterSpacing: '0.2em', fontSize: '1.15rem' }}
                  />
                </div>
                <div style={{ display: 'flex', gap: 8 }}>
                  <button type="submit" className="btn btn-primary btn-sm" disabled={busy}>
                    <ShieldCheck size={14} /> {busy ? 'Verifying...' : 'Verify & Activate'}
                  </button>
                  <button type="button" className="btn btn-secondary btn-sm" onClick={() => setTotpSetup(null)} disabled={busy}>
                    Cancel
                  </button>
                </div>
              </form>
            </div>
          )}
        </div>

        {/* Danger Zone — Delete Account */}
        <div
          className="card-flat"
          style={{
            borderColor: 'rgba(220, 38, 38, 0.35)',
            background: '#fffafa',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, marginBottom: 8 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <AlertTriangle size={17} color="var(--danger)" />
              <h2 style={{ fontSize: '1.05rem', margin: 0, color: 'var(--danger)' }}>Delete Account</h2>
            </div>
            <span className="badge badge-red">Irreversible</span>
          </div>

          <p style={{ fontSize: '0.86rem', color: 'var(--ink-muted)', marginTop: 0, marginBottom: 14 }}>
            Permanently deletes your account, API tokens, worker registrations, and{' '}
            <strong>every pool where you are the last user with owner rights</strong>. Pools that
            have another owner remain active and are transferred automatically.
          </p>

          {!deleteOpen ? (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              style={{ color: 'var(--danger)', borderColor: 'rgba(220, 38, 38, 0.4)' }}
              onClick={openDeletePanel}
            >
              <Trash2 size={14} /> Delete my account…
            </button>
          ) : (
            <form onSubmit={handleDeleteAccount} style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              {deletePreviewLoading ? (
                <div style={{ fontSize: '0.84rem', color: 'var(--ink-muted)' }}>
                  Checking pools owned by your account…
                </div>
              ) : deletePreview ? (
                <div
                  style={{
                    padding: '10px 12px',
                    borderRadius: 8,
                    background: '#fff',
                    border: '1px solid var(--border)',
                    fontSize: '0.82rem',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 8,
                  }}
                >
                  <div>
                    <strong style={{ color: 'var(--danger)' }}>
                      Pools that will be permanently deleted ({deletePreview.pools_to_delete?.length || 0}):
                    </strong>
                    {deletePreview.pools_to_delete?.length > 0 ? (
                      <ul style={{ margin: '4px 0 0', paddingLeft: 18, color: 'var(--ink)' }}>
                        {deletePreview.pools_to_delete.map((p) => (
                          <li key={p.id}>
                            <strong>{p.name}</strong> (<code className="mono">{p.slug}</code>) — last owner
                          </li>
                        ))}
                      </ul>
                    ) : (
                      <span style={{ color: 'var(--ink-muted)', marginLeft: 6 }}>None</span>
                    )}
                  </div>

                  {deletePreview.pools_to_transfer?.length > 0 && (
                    <div>
                      <strong style={{ color: 'var(--ink)' }}>
                        Pools transferred to another owner ({deletePreview.pools_to_transfer.length}):
                      </strong>
                      <ul style={{ margin: '4px 0 0', paddingLeft: 18, color: 'var(--ink-muted)' }}>
                        {deletePreview.pools_to_transfer.map((p) => (
                          <li key={p.id}>
                            <strong>{p.name}</strong> (<code className="mono">{p.slug}</code>)
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {deletePreview.pools_leaving?.length > 0 && (
                    <div style={{ color: 'var(--ink-muted)' }}>
                      You will also be removed from {deletePreview.pools_leaving.length} shared{' '}
                      {deletePreview.pools_leaving.length === 1 ? 'pool' : 'pools'} where you are a member.
                    </div>
                  )}
                </div>
              ) : null}

              {deleteErr && <div className="alert alert-error" style={{ margin: 0 }}>{deleteErr}</div>}

              {me?.has_password && (
                <div className="field" style={{ marginBottom: 0 }}>
                  <label htmlFor="deleteAccountPassword">Current password</label>
                  <input
                    id="deleteAccountPassword"
                    type="password"
                    className="input"
                    value={deletePassword}
                    onChange={(e) => setDeletePassword(e.target.value)}
                    autoComplete="current-password"
                    placeholder="Enter your password"
                  />
                </div>
              )}

              <div className="field" style={{ marginBottom: 0 }}>
                <label htmlFor="deleteAccountConfirm">
                  Type <code className="mono">DELETE</code> to confirm
                </label>
                <input
                  id="deleteAccountConfirm"
                  type="text"
                  className="input mono"
                  value={deleteConfirm}
                  onChange={(e) => setDeleteConfirm(e.target.value)}
                  placeholder="DELETE"
                  autoComplete="off"
                />
              </div>

              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                <button
                  type="submit"
                  className="btn btn-sm"
                  style={{
                    background: 'var(--danger)',
                    color: '#fff',
                    border: 'none',
                    opacity: deleteBusy || deleteConfirm.trim() !== 'DELETE' ? 0.6 : 1,
                  }}
                  disabled={deleteBusy || deleteConfirm.trim() !== 'DELETE'}
                >
                  <Trash2 size={14} />
                  {deleteBusy ? 'Deleting account…' : 'Permanently Delete Account'}
                </button>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => {
                    setDeleteOpen(false);
                    setDeleteErr('');
                  }}
                  disabled={deleteBusy}
                >
                  Cancel
                </button>
              </div>
            </form>
          )}
        </div>
      </div>
    </DashboardLayout>
  );
}

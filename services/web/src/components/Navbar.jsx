import React, { useEffect, useState } from 'react';
import { Link, NavLink, useNavigate } from 'react-router-dom';
import { Menu, X, LogOut, LayoutDashboard, User, Github } from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { useDeployment } from '../context/DeploymentContext';
import { getNetworkSummary } from '../utils/api';

export function LogoMark({ size = 24 }) {
  return (
    <img
      src="/brand/latent0-zero-primary-transparent.svg"
      alt=""
      aria-hidden="true"
      width={size}
      height={size}
      style={{ display: 'block', objectFit: 'contain' }}
    />
  );
}

export default function Navbar() {
  const { isAuthenticated, logout } = useAuth();
  const { isHosted, isLocal, isDesktop, selectedPoolSlug } = useDeployment();
  const [open, setOpen] = useState(false);
  const [netStats, setNetStats] = useState(null);
  const navigate = useNavigate();

  useEffect(() => {
    if (!isHosted) return undefined;
    let cancelled = false;
    const pull = () => {
      getNetworkSummary()
        .then((res) => {
          if (!cancelled && res) setNetStats(res);
        })
        .catch(() => {});
    };
    pull();
    const timer = setInterval(pull, 30000);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [isHosted]);

  const liveNodes = netStats?.workers?.connected ?? null;
  const liveReqs = netStats?.cumulative?.completed_requests ?? null;

  const handleLogout = () => {
    logout();
    setOpen(false);
    navigate('/');
  };

  const navClass = ({ isActive }) => `nav-link${isActive ? ' active' : ''}`;
  const localStatsPath = `/dashboard/pools/${encodeURIComponent(selectedPoolSlug || 'personal')}?tab=stats`;

  return (
    <header className="navbar">
      <div className="container navbar-inner">
        <Link to="/" className="brand" onClick={() => setOpen(false)}>
          <img
            src="/brand/latent0-wordmark-primary-transparent.svg"
            alt="Latent0"
            style={{ height: 28, width: 'auto', display: 'block' }}
          />
          {(isLocal || isDesktop) && (
            <span className="badge badge-purple" style={{ fontSize: '0.72rem', padding: '2px 8px' }}>
              {isDesktop ? 'Desktop' : 'Local'}
            </span>
          )}
        </Link>

        {/* Hosted navigation: Stats, Models, Docs, Pricing.
            Local/Desktop navigation: ONLY Stats and Account (Section 4). */}
        <nav className="nav-links" aria-label="Primary">
          {isHosted ? (
            <>
              <NavLink to="/models" className={navClass}>
                Models
              </NavLink>
              <NavLink to="/install" className={navClass}>
                Install
              </NavLink>
              <NavLink to="/pools" className={navClass}>
                Join a Pool
              </NavLink>
              <NavLink to="/faq" className={navClass}>
                FAQ
              </NavLink>
            </>
          ) : (
            <>
              <NavLink to={localStatsPath} className={navClass}>
                Stats
              </NavLink>
              <NavLink to="/dashboard" className={navClass}>
                Account
              </NavLink>
            </>
          )}
        </nav>

        <div className="nav-actions">
          {isHosted ? (
            <>
              <Link
                to="/stats"
                className="nav-live-pill"
                title="Live Public Network telemetry — click to view /stats"
              >
                <span
                  className="live-dot"
                  style={{
                    background: liveNodes > 0 ? 'var(--mint)' : 'var(--purple)',
                    width: 7,
                    height: 7,
                  }}
                />
                <span className="mono">
                  {liveNodes == null
                    ? 'Live stats'
                    : `${liveNodes} ${liveNodes === 1 ? 'node' : 'nodes'}${liveReqs != null ? ` · ${Number(liveReqs).toLocaleString()} runs` : ''}`}
                </span>
              </Link>
              <a
                href="https://github.com/latent0ai/latent0"
                target="_blank"
                rel="noopener noreferrer"
                className="btn btn-ghost btn-sm"
                title="Open Source on GitHub (GNU AGPLv3)"
              >
                <Github size={15} />
                GitHub
              </a>
              {isAuthenticated ? (
                <>
                  <Link to="/dashboard" className="btn btn-primary btn-sm">
                    <LayoutDashboard size={15} />
                    Dashboard
                  </Link>
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={handleLogout}
                    title="Sign out"
                  >
                    <LogOut size={15} />
                  </button>
                </>
              ) : (
                <>
                  <Link to="/login" className="btn btn-secondary btn-sm">
                    Sign in
                  </Link>
                  <Link to="/register" className="btn btn-primary btn-sm">
                    Dashboard
                  </Link>
                </>
              )}
            </>
          ) : (
            <Link to="/dashboard" className="btn btn-primary btn-sm">
              <User size={15} />
              Account
            </Link>
          )}
        </div>

        <button
          type="button"
          className="mobile-menu-btn"
          aria-label="Toggle menu"
          onClick={() => setOpen((v) => !v)}
        >
          {open ? <X size={20} /> : <Menu size={20} />}
        </button>
      </div>

      <div className={`mobile-drawer${open ? ' open' : ''}`}>
        {isHosted ? (
          <>
            <NavLink to="/models" className={navClass} onClick={() => setOpen(false)}>Models</NavLink>
            <NavLink to="/install" className={navClass} onClick={() => setOpen(false)}>Install</NavLink>
            <NavLink to="/pools" className={navClass} onClick={() => setOpen(false)}>Join a Pool</NavLink>
            <NavLink to="/faq" className={navClass} onClick={() => setOpen(false)}>FAQ</NavLink>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, marginTop: 6, paddingTop: 10, borderTop: '1px solid var(--border)' }}>
              <Link
                to="/stats"
                className="nav-live-pill"
                style={{ flex: 1, justifyContent: 'center', minHeight: 38 }}
                onClick={() => setOpen(false)}
              >
                <span
                  className="live-dot"
                  style={{
                    background: liveNodes > 0 ? 'var(--mint)' : 'var(--purple)',
                    width: 7,
                    height: 7,
                  }}
                />
                <span className="mono">
                  {liveNodes == null
                    ? 'Live stats'
                    : `${liveNodes} ${liveNodes === 1 ? 'node' : 'nodes'}${liveReqs != null ? ` · ${Number(liveReqs).toLocaleString()} runs` : ''}`}
                </span>
              </Link>
              <a
                href="https://github.com/latent0ai/latent0"
                target="_blank"
                rel="noopener noreferrer"
                className="btn btn-secondary btn-sm"
                style={{ minHeight: 38 }}
                onClick={() => setOpen(false)}
              >
                <Github size={15} />
                GitHub
              </a>
            </div>
            {isAuthenticated ? (
              <div style={{ display: 'flex', gap: 10, marginTop: 6 }}>
                <Link to="/dashboard" className="btn btn-primary" style={{ flex: 1 }} onClick={() => setOpen(false)}>
                  <LayoutDashboard size={15} /> Dashboard
                </Link>
                <button type="button" className="btn btn-secondary" onClick={handleLogout}>
                  <LogOut size={15} /> Sign out
                </button>
              </div>
            ) : (
              <div style={{ display: 'flex', gap: 10, marginTop: 6 }}>
                <Link to="/login" className="btn btn-secondary" style={{ flex: 1 }} onClick={() => setOpen(false)}>
                  Sign in
                </Link>
                <Link to="/register" className="btn btn-primary" style={{ flex: 1 }} onClick={() => setOpen(false)}>
                  Dashboard
                </Link>
              </div>
            )}
          </>
        ) : (
          <>
            <NavLink to={localStatsPath} className={navClass} onClick={() => setOpen(false)}>Stats</NavLink>
            <NavLink to="/dashboard" className={navClass} onClick={() => setOpen(false)}>Account</NavLink>
          </>
        )}
      </div>
    </header>
  );
}

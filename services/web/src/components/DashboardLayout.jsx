import React from 'react';
import { NavLink, useLocation, useNavigate } from 'react-router-dom';
import { FolderKanban, Plus, Settings } from 'lucide-react';
import { useDeployment } from '../context/DeploymentContext';

/**
 * Pool-first dashboard sidebar:
 * Your pools are the main workspace — click any pool to manage its contribution key,
 * workers, API keys, models, credits, and settings.
 */
export default function DashboardLayout({ children, onRequestNewPool }) {
  const { pools, selectedPoolSlug, setSelectedPoolSlug } = useDeployment();
  const navigate = useNavigate();
  const location = useLocation();

  const onSettingsPage = location.pathname.startsWith('/dashboard/settings');
  const onNewPoolPage = location.pathname === '/dashboard/pools/new';
  const navClass = ({ isActive }) => `dash-nav-item${isActive ? ' active' : ''}`;

  const handleSelectPool = (slug) => {
    setSelectedPoolSlug(slug);
    navigate(`/dashboard/pools/${encodeURIComponent(slug)}`);
  };

  const handleNewPool = () => {
    if (onRequestNewPool) {
      onRequestNewPool();
    } else {
      navigate('/dashboard/pools/new');
    }
  };

  return (
    <section className="section" style={{ paddingTop: 28, paddingBottom: 48 }}>
      <div className="container">
        <div className="dash-window">
          <aside className="dash-sidebar" aria-label="Pools navigation">
            <div
              style={{
                fontSize: '0.72rem',
                fontWeight: 700,
                textTransform: 'uppercase',
                letterSpacing: '0.07em',
                color: 'var(--ink-subtle)',
                padding: '6px 12px 4px',
              }}
            >
              Your Pools
            </div>

            {pools.length === 0 ? (
              <div style={{ padding: '6px 12px 10px', fontSize: '0.82rem', color: 'var(--ink-muted)' }}>
                No pools yet
              </div>
            ) : (
              pools.map((p) => {
                const isActive = !onSettingsPage && !onNewPoolPage && selectedPoolSlug === p.slug;
                return (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => handleSelectPool(p.slug)}
                    className={`dash-nav-item${isActive ? ' active' : ''}`}
                    style={{
                      width: '100%',
                      border: 'none',
                      background: isActive ? undefined : 'transparent',
                      textAlign: 'left',
                      cursor: 'pointer',
                    }}
                  >
                    <FolderKanban size={15} style={{ flexShrink: 0 }} />
                    <span
                      style={{
                        overflow: 'hidden',
                        textOverflow: 'ellipsis',
                        whiteSpace: 'nowrap',
                      }}
                    >
                      {p.name}
                    </span>
                  </button>
                );
              })
            )}

            <button
              type="button"
              onClick={handleNewPool}
              className="dash-nav-item"
              style={{
                width: '100%',
                border: '1px dashed var(--border-strong)',
                background: 'transparent',
                textAlign: 'left',
                cursor: 'pointer',
                marginTop: 4,
                color: 'var(--purple)',
                fontWeight: 600,
              }}
            >
              <Plus size={15} />
              New Pool
            </button>

            <div style={{ margin: '14px 0 8px', borderTop: '1px solid var(--border)' }} />

            <NavLink to="/dashboard/settings" className={navClass}>
              <Settings size={15} />
              Account
            </NavLink>
          </aside>

          <main className="dash-main">{children}</main>
        </div>
      </div>
    </section>
  );
}

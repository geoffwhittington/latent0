import React from 'react';
import { Link } from 'react-router-dom';
import { Github } from 'lucide-react';

export default function Footer() {
  return (
    <footer className="footer">
      <div className="container">
        <div className="footer-grid">
          {/* Brand & honest summary */}
          <div className="footer-brand-col">
            <Link to="/" className="brand" style={{ marginBottom: 10, display: 'inline-flex' }}>
              <img
                src="/brand/latent0-wordmark-primary-transparent.svg"
                alt="Latent0"
                style={{ height: 24, width: 'auto', display: 'block' }}
              />
            </Link>
            <p className="footer-desc">
              Open-source distributed AI inference in Rust. Pool machines you own, run models with
              zero local weights on the client, and verify outsourced math with Freivalds checks.
            </p>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginTop: 12 }}>
              <a
                href="https://github.com/latent0ai/latent0"
                target="_blank"
                rel="noopener noreferrer"
                className="btn btn-secondary btn-sm"
              >
                <Github size={14} /> GitHub
              </a>
              <a
                href="https://github.com/latent0ai/latent0/blob/main/LICENSE"
                target="_blank"
                rel="noopener noreferrer"
                className="btn btn-ghost btn-sm"
              >
                GNU AGPLv3
              </a>
            </div>
          </div>

          {/* Column 1: Explore */}
          <div className="footer-col">
            <div className="footer-col-title">Explore</div>
            <Link to="/try">How One Prompt Runs</Link>
            <Link to="/benchmark">Benchmarks</Link>
            <Link to="/stats">Live Network Stats</Link>
            <Link to="/models">Registered Models</Link>
            <Link to="/pools">Join or Create a Pool</Link>
            <Link to="/community">Community Badges</Link>
          </div>

          {/* Column 2: Run & Build */}
          <div className="footer-col">
            <div className="footer-col-title">Run &amp; Build</div>
            <Link to="/install">Install</Link>
            <Link to="/cli">CLI Reference</Link>
            <Link to="/desktop">Desktop App</Link>
            <Link to="/self-hosted">Self-Hosted Stack</Link>
            <Link to="/harnesses">Coding Harnesses</Link>
          </div>

          {/* Column 3: Trust & Docs */}
          <div className="footer-col">
            <div className="footer-col-title">Trust &amp; Docs</div>
            <Link to="/security">Security Model</Link>
            <Link to="/worker-security">Before You Run a Worker</Link>
            <Link to="/faq">Technical FAQ</Link>
            <Link to="/docs">Documentation</Link>
            <Link to="/developers">REST API</Link>
          </div>
        </div>

        <div className="footer-bottom">
          <span>
            © 2026 Latent0 Contributors · Open source under GNU AGPLv3 · Not yet externally audited.
          </span>
          <div className="footer-bottom-links">
            <a
              href="https://github.com/latent0ai/latent0/blob/main/SECURITY.md"
              target="_blank"
              rel="noopener noreferrer"
            >
              SECURITY.md
            </a>
            <a
              href="https://github.com/latent0ai/latent0/issues"
              target="_blank"
              rel="noopener noreferrer"
            >
              Issues
            </a>
            <Link to="/privacy">Privacy</Link>
            <Link to="/terms">Terms</Link>
          </div>
        </div>
      </div>
    </footer>
  );
}

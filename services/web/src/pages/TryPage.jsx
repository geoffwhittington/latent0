import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { Activity, BarChart3, ShieldCheck, Terminal } from 'lucide-react';
import HowOnePromptRuns from '../components/HowOnePromptRuns';
import { getNetworkSummary } from '../utils/api';

export default function TryPage() {
  const [connected, setConnected] = useState(null);

  useEffect(() => {
    getNetworkSummary()
      .then((s) => setConnected(s?.workers?.connected ?? s?.warm_goal?.connected_nodes ?? 0))
      .catch(() => {});
  }, []);

  return (
    <section className="section">
      <div className="container" style={{ maxWidth: 980 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 14, marginBottom: 22 }}>
          <div>
            <div className="eyebrow">Interactive Architecture &amp; Live Inference</div>
            <h1 className="hero-title" style={{ marginBottom: 8 }}>How One Prompt Runs</h1>
            <p className="lead" style={{ marginBottom: 0, maxWidth: 680 }}>
              Inspect the real 7-step Shamir + Freivalds execution flow, submit a live prompt
              through <code>POST /v1/chat/completions</code> (protected by Cloudflare Turnstile when
              logged out), or inspect a real prerecorded JSON trace.
            </p>
          </div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <Link to="/stats" className="btn btn-secondary btn-sm">
              <Activity size={14} /> Live Network
            </Link>
            <Link to="/benchmarks" className="btn btn-secondary btn-sm">
              <BarChart3 size={14} /> Benchmarks
            </Link>
            <Link to="/security" className="btn btn-secondary btn-sm">
              <ShieldCheck size={14} /> Security Model
            </Link>
            <Link to="/self-hosted" className="btn btn-primary btn-sm">
              <Terminal size={14} /> Run Locally
            </Link>
          </div>
        </div>

        <HowOnePromptRuns onlineNodes={connected} />
      </div>
    </section>
  );
}

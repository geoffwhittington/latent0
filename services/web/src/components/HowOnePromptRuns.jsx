import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Cpu,
  FileJson,
  FlaskConical,
  Lock,
  Play,
  Server,
  ShieldAlert,
  ShieldCheck,
  Terminal,
} from 'lucide-react';
import PublicPromptTester from './PublicPromptTester';

const PIPELINE_NODES = [
  {
    id: 'client-in',
    label: 'Private Client',
    sub: 'Prompt + DPF-PIR + non-linear ops',
    icon: Terminal,
    tone: 'var(--mint)',
  },
  {
    id: 'links',
    label: 'Encrypted Links',
    sub: 'Pinned Noise NK (LAN / UDP / Relay)',
    icon: Lock,
    tone: 'var(--purple)',
  },
  {
    id: 'workers',
    label: 'Workers (Shamir / Ring32)',
    sub: 'Shares over F_(2^61-1) or Z_(2^32)',
    icon: Server,
    tone: 'var(--purple)',
  },
  {
    id: 'verify',
    label: 'Verification',
    sub: 'Freivalds + fingerprints + Ed25519',
    icon: ShieldCheck,
    tone: 'var(--mint)',
  },
  {
    id: 'client-out',
    label: 'Private Client',
    sub: 'Reconstructs logits & samples token',
    icon: CheckCircle2,
    tone: 'var(--mint)',
  },
];

const EXECUTION_STEPS = [
  {
    num: '1',
    activeNode: 'client-in',
    title: 'Prompt stays on the private client',
    where: 'Local device',
    onWire: 'Nothing sent yet (prompt plaintext stays in local client RAM)',
    detail:
      'The local private client tokenizes the prompt. In local mode (`latent0 run` or `http://127.0.0.1:8080/v1`), prompt text never leaves your device. In hosted `/v1` demo mode, the client runs on the gateway server (which sees plaintext).',
  },
  {
    num: '2',
    activeNode: 'client-in',
    title: 'Local preprocessing, embeddings & non-linearities',
    where: 'Local device + 3-party DPF-PIR',
    onWire: '3-party BGI-15 DPF-PIR keys (0 B local embedding weights downloaded)',
    detail:
      'Token embeddings are fetched via 3-party collusion-private BGI-15 DPF-PIR so clients need only 2–8 MB of static artifacts (0 B model weights for 135M–7B). RMSNorm, RoPE, SiLU, softmax, KV cache, and sampling execute locally on the client.',
  },
  {
    num: '3',
    activeNode: 'links',
    title: 'Supported linear inputs are secret-shared',
    where: 'Local device → Noise NK channels',
    onWire: 'Fresh Shamir shares in F_p (p = 2^61−1) over pinned Noise NK links',
    detail:
      'Before each outsourced linear projection, quantized activations are split with threshold Shamir secret sharing (`t=2, n=4` default). Any 2 shares reveal information-theoretically zero; 3 shares reconstruct the result. Lazy spare dispatch sends active work to t+1=3 workers and holds the 4th in reserve.',
  },
  {
    num: '4',
    activeNode: 'workers',
    title: 'Independent workers compute linear shares',
    where: 'n=4 workers (3 active + 1 lazy spare)',
    onWire: 'Worker output shares + Ed25519-signed receipts over output digest',
    detail:
      'Operator-distinct workers compute exact quantized matrix-vector products (`QMatrix`) on their share using SHA-256 / Ed25519 verified shards. Each worker signs a receipt binding its key to `(job_id, round, layer, blake3(payload))` for attribution.',
  },
  {
    num: '5',
    activeNode: 'verify',
    title: 'Client checks every linear round with Freivalds',
    where: 'Local device',
    onWire: 'Local check: r^T·y == (r^T·W)·x mod P (secret challenge r never leaves client)',
    detail:
      'Every outsourced linear layer is checked with fresh, independently sampled secret client challenges bound to coordinator-signed weight fingerprints `SHA256(s^T W mod P)`. Under exact non-wrapping arithmetic (`|W_q x_q| < P/2`), a tampered linear reply passes a single F_p check with probability <= 2^-61.',
  },
  {
    num: '6',
    activeNode: 'client-out',
    title: 'Client reconstructs & advances generation',
    where: 'Local device',
    onWire: 'Lagrange interpolation locally → next layer (2 rounds/layer fused)',
    detail:
      'Verified shares are interpolated locally to recover the layer output, run the next local non-linearity, and repeat across layers until the remote LM head yields next-token logits and the client samples the next token.',
  },
  {
    num: '7',
    activeNode: 'client-out',
    title: 'Completed response + job-level telemetry',
    where: 'Local device / API',
    onWire: 'Aggregated counters only (zero prompt text, shares, or private IDs exposed)',
    detail:
      'The completed response streams alongside job telemetry: model, workers used, operator-independence status, verified vs rejected receipts, rounds, latency, decode tok/s, and any worker replacements.',
  },
];

// Grounded directly from results/e2e_live_runs/135m_i16_t2n4_opt.json & results/e2e_live_benchmarks.md (2026-11-30)
const RECORDED_TRACES = [
  {
    id: 'local-135m',
    label: 'Recorded Local Trace · SmolLM2-135M (i16)',
    scope: 'Single 8-core x86_64 AVX2 host (4 local worker processes — NOT independent physical operators)',
    commit: '1ce301e',
    date: '2026-11-30',
    sourceUrl: 'https://github.com/latent0ai/latent0/blob/main/results/e2e_live_runs/135m_i16_t2n4_opt.json',
    model: 'HuggingFaceTB/SmolLM2-135M-Instruct (i16)',
    workersUsed: 4,
    operatorIndependence: 'Unverified (4 local processes on 1 physical host)',
    rounds: 1488,
    verifiedReceipts: '4,500 verified / 0 rejected (report)',
    badFrames: 0,
    replacements: 0,
    prefillS: '0.31 s',
    decodeTps: '9.75 tok/s (102.6 ms/tok)',
    wallS: '5.52 s (24 tokens total)',
    clientRam: '81.8 MB VmHWM (0 B weight shards)',
    wireBytes: '29.2 MB up · 131.6 MB down',
    prompt: 'The capital of Finland is',
    output: ' Helsinki.\n\nThe capital of Sweden is Stockholm.\n\nThe capital of Norway is Oslo.',
    opBreakdown: [
      { op: 'round_a (QKV + gate/up fused)', rounds: 690, wall: '1.07 s', compute: '0.79 s' },
      { op: 'round_b (O + down fused)', rounds: 667, wall: '0.92 s', compute: '0.65 s' },
      { op: 'lm_head (remote vocab 49k)', rounds: 23, wall: '0.22 s', compute: '0.15 s' },
    ],
  },
  {
    id: 'wan-135m',
    label: 'Recorded Live WAN Trace · SmolLM2-135M (104 ms RTT)',
    scope: 'Local private client via live api.latent0.com (1 local anchor + 3 transatlantic wss://coord.latent0.com relay workers, 104 ms RTT)',
    commit: '7518a61',
    date: '2026-11-30',
    sourceUrl: 'https://github.com/latent0ai/latent0/blob/main/results/e2e_live_benchmarks.md',
    model: 'HuggingFaceTB/SmolLM2-135M-Instruct (i16)',
    workersUsed: 4,
    operatorIndependence: '4 distinct accounts on 1 bench host (operator_independence_verified: false)',
    rounds: 1984,
    verifiedReceipts: '0 rejected receipts (100% verified)',
    badFrames: 0,
    replacements: 0,
    prefillS: '0.14 s (+ 192 ms 3-party DPF-PIR)',
    decodeTps: '7.01 tok/s (143 ms/tok)',
    wallS: '7.90 s (32 generated tokens)',
    clientRam: '2.2 MB static client DL (0 B weight shards)',
    wireBytes: '15.16 MB one-time dist_fv prep',
    prompt: 'Write two short sentences about the ocean.',
    output: 'Executed live against api.latent0.com with seed-party prefetching and lazy spare dispatch (4.6× speedup over initial live baseline).',
    opBreakdown: [
      { op: '3-party BGI-15 DPF-PIR embeddings', rounds: 1, wall: '192.0 ms', compute: '0 B local embed table' },
      { op: 'dist_fv preprocessing (batch=1)', rounds: 1, wall: '0.36 s', compute: '15.16 MB up+down' },
      { op: '32-token verified decode (prefetched)', rounds: 1984, wall: '4.56 s', compute: '143 ms/tok over 104 ms RTT' },
    ],
  },
];

export default function HowOnePromptRuns({ onlineNodes = null, compact = false }) {
  const [activeTab, setActiveTab] = useState('live');
  const [selectedStep, setSelectedStep] = useState(0);
  const [showFault, setShowFault] = useState(false);
  const [traceIdx, setTraceIdx] = useState(0);

  const step = EXECUTION_STEPS[selectedStep];
  const trace = RECORDED_TRACES[traceIdx];

  return (
    <div className="how-prompt-shell">
      {/* Architecture Flow Diagram */}
      <div className="card" style={{ marginBottom: 16 }}>
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            flexWrap: 'wrap',
            gap: 10,
            marginBottom: 14,
          }}
        >
          <div>
            <div className="eyebrow" style={{ marginBottom: 4 }}>
              Execution Pipeline (Shamir / Ring32 + Distributed Freivalds)
            </div>
            <h3 style={{ fontSize: '1.1rem', margin: 0 }}>
              Private Client → Encrypted Links → Workers → Verification → Private Client
            </h3>
          </div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
            <button
              type="button"
              className={`btn btn-sm ${showFault ? 'btn-primary' : 'btn-secondary'}`}
              onClick={() => {
                setShowFault((v) => !v);
                if (!showFault) setSelectedStep(4);
              }}
            >
              <FlaskConical size={14} />
              {showFault ? 'Hide Fault-Injection Case' : 'Cheating-Worker Recovery'}
            </button>
            <Link to="/security" className="btn btn-ghost btn-sm">
              Security details →
            </Link>
          </div>
        </div>

        {/* Visual Flow Strip (synced to selected step) */}
        <div className="flow-strip" role="list" aria-label="Distributed inference data flow">
          {PIPELINE_NODES.map((node, i) => {
            const Icon = node.icon;
            const isActive = step.activeNode === node.id;
            const isFaultNode = showFault && (node.id === 'workers' || node.id === 'verify');
            return (
              <React.Fragment key={node.id}>
                <button
                  type="button"
                  className={`flow-node${isActive ? ' active' : ''}${isFaultNode ? ' fault' : ''}`}
                  style={{ textAlign: 'left', cursor: 'pointer' }}
                  onClick={() => {
                    const idx = EXECUTION_STEPS.findIndex((s) => s.activeNode === node.id);
                    if (idx >= 0) setSelectedStep(idx);
                  }}
                >
                  <div className="flow-node-head">
                    <Icon size={16} color={isFaultNode ? 'var(--amber)' : node.tone} />
                    <strong>{node.label}</strong>
                  </div>
                  <span>{node.sub}</span>
                </button>
                {i < PIPELINE_NODES.length - 1 && (
                  <div className="flow-arrow" aria-hidden="true">
                    <ArrowRight size={16} />
                  </div>
                )}
              </React.Fragment>
            );
          })}
        </div>

        {/* Interactive 7-step selector (full mode shows all 7 pills; compact mode uses clean Prev/Next stepper) */}
        {!compact && (
          <div className="step-pills" role="tablist" aria-label="Prompt execution steps">
            {EXECUTION_STEPS.map((st, idx) => (
              <button
                key={st.num}
                type="button"
                role="tab"
                aria-selected={selectedStep === idx}
                className={`step-pill${selectedStep === idx ? ' active' : ''}`}
                onClick={() => setSelectedStep(idx)}
              >
                <span className="step-pill-num">{st.num}</span>
                <span className="step-pill-label">{st.title}</span>
              </button>
            ))}
          </div>
        )}

        {/* Selected Step Detail + Prev/Next controls */}
        <div className="card-flat" style={{ marginTop: 12, background: 'var(--surface-soft)' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, flexWrap: 'wrap', marginBottom: 6 }}>
            <strong style={{ fontSize: '0.98rem' }}>
              Step {step.num} of 7: {step.title}
            </strong>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
              <span className="badge badge-purple">{step.where}</span>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                disabled={selectedStep === 0}
                onClick={() => setSelectedStep((s) => Math.max(0, s - 1))}
                aria-label="Previous step"
              >
                <ChevronLeft size={14} /> Prev
              </button>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                disabled={selectedStep === EXECUTION_STEPS.length - 1}
                onClick={() => setSelectedStep((s) => Math.min(EXECUTION_STEPS.length - 1, s + 1))}
                aria-label="Next step"
              >
                Next <ChevronRight size={14} />
              </button>
            </div>
          </div>
          <p style={{ margin: '0 0 8px', fontSize: '0.9rem', color: 'var(--ink-muted)', lineHeight: 1.55 }}>
            {step.detail}
          </p>
          <div className="mono" style={{ fontSize: '0.78rem', color: 'var(--ink)', padding: '7px 10px', borderRadius: 8, background: 'var(--surface)', border: '1px solid var(--border)' }}>
            <strong>On the wire at step {step.num}:</strong> {step.onWire}
          </div>
        </div>

        {/* Real Fault-Injection Case Drawer (grounded in verified.rs & experiment6.md) */}
        {showFault && (
          <div
            className="card-flat"
            style={{
              marginTop: 12,
              borderColor: 'rgba(245, 158, 11, 0.5)',
              background: 'rgba(245, 158, 11, 0.06)',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 8, marginBottom: 8 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <ShieldAlert size={17} color="var(--amber)" />
                <strong style={{ fontSize: '0.94rem' }}>
                  Real Fault-Injection Record: Modified Weights With Valid Ed25519 Receipts
                </strong>
              </div>
              <a
                href="https://github.com/latent0ai/latent0/blob/main/crates/latent0-engine/tests/verified.rs#L170"
                target="_blank"
                rel="noopener noreferrer"
                className="badge badge-purple"
                style={{ textDecoration: 'none' }}
              >
                verified.rs#L170 →
              </a>
            </div>
            <p style={{ margin: '0 0 8px', fontSize: '0.85rem', color: 'var(--ink-muted)', lineHeight: 1.55 }}>
              In <code>definition_of_done_cold_warm_and_malicious_weights</code> (recorded in{' '}
              <a
                href="https://github.com/latent0ai/latent0/blob/main/results/experiment6.md"
                target="_blank"
                rel="noopener noreferrer"
              >
                results/experiment6.md
              </a>
              ), worker slot 1 runs deliberately modified model weights while still signing valid
              Ed25519 receipts over its output digests:
            </p>
            <ol style={{ margin: '0 0 8px', paddingLeft: 20, fontSize: '0.84rem', color: 'var(--ink)', lineHeight: 1.55 }}>
              <li>Per-party Freivalds check fails immediately on the first active round (<code>0 / 2,000</code> false acceptance across randomized wrong outputs in <code>freivalds_false_acceptance_trials</code>).</li>
              <li>The signed receipt cryptographically attributes the bad reply to slot 1&apos;s identity key; slot 1 is blocked in the exposure ledger and quarantined.</li>
              <li>A fresh replacement worker loads verified shards (<code>6.3 s</code> cold cache preload in the 135M run) and the round finishes from verified shares with <strong>bit-identical honest logits</strong> and zero session restart.</li>
            </ol>
            <div className="mono" style={{ fontSize: '0.76rem', color: 'var(--ink-muted)' }}>
              Reproduce: cargo test --release -p latent0-engine --test verified malicious_workers_are_rejected_and_replaced -- --nocapture
            </div>
          </div>
        )}
      </div>

      {/* Explicit Local vs Hosted Confidentiality Comparison (shown on full /try view; PublicPromptTester already has its own compact notice) */}
      {!compact && (
        <div
          className="card-flat"
          style={{
            marginBottom: 14,
            display: 'flex',
            alignItems: 'flex-start',
            gap: 10,
            borderColor: 'rgba(245, 158, 11, 0.45)',
            background: 'rgba(245, 158, 11, 0.05)',
            fontSize: '0.84rem',
            color: 'var(--ink-muted)',
            lineHeight: 1.5,
          }}
        >
          <AlertTriangle size={17} color="var(--amber)" style={{ flexShrink: 0, marginTop: 2 }} />
          <span>
            <strong style={{ color: 'var(--ink)' }}>Execution Mode Distinction:</strong> The browser
            runner below calls the <strong>hosted gateway</strong> (<code>https://api.latent0.com/v1/chat/completions</code>),
            which runs the client on our server and therefore sees plaintext prompts (workers still
            see only secret shares). To keep prompts strictly on your own device, run{' '}
            <code>latent0 run --local</code> locally (<Link to="/self-hosted">Self-Hosted Guide</Link>).
          </span>
        </div>
      )}

      {/* Switcher: Live Runner vs Real Prerecorded Trace */}
      <div className="tabs" style={{ marginBottom: 14 }}>
        <button
          type="button"
          className={`tab-btn${activeTab === 'live' ? ' active' : ''}`}
          onClick={() => setActiveTab('live')}
        >
          <Play size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
          Run Live Request (Hosted Gateway)
        </button>
        <button
          type="button"
          className={`tab-btn${activeTab === 'trace' ? ' active' : ''}`}
          onClick={() => setActiveTab('trace')}
        >
          <FileJson size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
          Inspect Real Recorded Trace (JSON)
        </button>
      </div>

      {activeTab === 'live' ? (
        <PublicPromptTester redirectToRun onlineNodes={onlineNodes} />
      ) : (
        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 12, marginBottom: 14 }}>
            <div>
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center', marginBottom: 6 }}>
                <span className="badge badge-amber">Prerecorded real execution trace (not live traffic)</span>
                <span className="badge badge-gray mono">commit {trace.commit} · {trace.date}</span>
              </div>
              <h3 style={{ fontSize: '1.12rem', margin: '0 0 4px' }}>{trace.label}</h3>
              <p style={{ margin: 0, fontSize: '0.84rem', color: 'var(--ink-muted)' }}>{trace.scope}</p>
            </div>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
              {RECORDED_TRACES.map((t, idx) => (
                <button
                  key={t.id}
                  type="button"
                  className={`btn btn-sm ${traceIdx === idx ? 'btn-primary' : 'btn-secondary'}`}
                  onClick={() => setTraceIdx(idx)}
                >
                  {idx === 0 ? 'Local 135M Trace' : 'WAN 104ms Trace'}
                </button>
              ))}
              <a
                href={trace.sourceUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="btn btn-ghost btn-sm"
              >
                Raw Source File →
              </a>
            </div>
          </div>

          <div className="grid-4" style={{ gap: 10, marginBottom: 14 }}>
            <div className="card-flat" style={{ padding: 12 }}>
              <div style={{ fontSize: '0.75rem', color: 'var(--ink-muted)' }}>Decode Throughput</div>
              <div className="mono" style={{ fontWeight: 700, fontSize: '0.96rem', color: 'var(--purple)' }}>
                {trace.decodeTps}
              </div>
            </div>
            <div className="card-flat" style={{ padding: 12 }}>
              <div style={{ fontSize: '0.75rem', color: 'var(--ink-muted)' }}>Prefill / Wall</div>
              <div className="mono" style={{ fontWeight: 700, fontSize: '0.96rem' }}>
                {trace.prefillS} / {trace.wallS}
              </div>
            </div>
            <div className="card-flat" style={{ padding: 12 }}>
              <div style={{ fontSize: '0.75rem', color: 'var(--ink-muted)' }}>Verification</div>
              <div className="mono" style={{ fontWeight: 700, fontSize: '0.88rem', color: 'var(--mint)' }}>
                {trace.verifiedReceipts}
              </div>
            </div>
            <div className="card-flat" style={{ padding: 12 }}>
              <div style={{ fontSize: '0.75rem', color: 'var(--ink-muted)' }}>Workers &amp; Recovery</div>
              <div className="mono" style={{ fontWeight: 700, fontSize: '0.88rem' }}>
                {trace.workersUsed} workers · {trace.replacements} replacements
              </div>
            </div>
          </div>

          <div className="grid-2" style={{ gap: 14, marginBottom: 14 }}>
            <div className="card-flat" style={{ background: 'var(--surface-soft)' }}>
              <div style={{ fontSize: '0.76rem', fontWeight: 700, textTransform: 'uppercase', color: 'var(--ink-muted)', marginBottom: 6 }}>
                Job Metadata &amp; Independence Disclosure
              </div>
              <ul style={{ margin: 0, paddingLeft: 18, fontSize: '0.84rem', color: 'var(--ink-muted)', lineHeight: 1.6 }}>
                <li><strong>Model:</strong> <code className="mono">{trace.model}</code></li>
                <li><strong>Operator independence:</strong> {trace.operatorIndependence}</li>
                <li><strong>Client footprint:</strong> {trace.clientRam}</li>
                <li><strong>Wire / prep traffic:</strong> {trace.wireBytes} ({trace.rounds.toLocaleString()} rounds, {trace.badFrames} bad frames)</li>
              </ul>
            </div>

            <div className="card-flat" style={{ background: 'var(--surface-soft)' }}>
              <div style={{ fontSize: '0.76rem', fontWeight: 700, textTransform: 'uppercase', color: 'var(--ink-muted)', marginBottom: 6 }}>
                Sample Output &amp; Op Breakdown
              </div>
              <div style={{ fontSize: '0.84rem', marginBottom: 8 }}>
                <strong>Prompt:</strong> &ldquo;{trace.prompt}&rdquo;
                <div className="mono" style={{ fontSize: '0.8rem', color: 'var(--ink)', marginTop: 4, whiteSpace: 'pre-wrap' }}>
                  {trace.output}
                </div>
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: '0.78rem', color: 'var(--ink-muted)' }}>
                {trace.opBreakdown.map((row) => (
                  <div key={row.op} className="mono" style={{ display: 'flex', justifyContent: 'space-between', gap: 8 }}>
                    <span>{row.op}</span>
                    <span>{row.wall} ({row.compute})</span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, fontSize: '0.82rem', color: 'var(--ink-muted)' }}>
            <span>
              <Cpu size={14} style={{ verticalAlign: 'middle', marginRight: 5 }} />
              Reproduce locally: <code className="mono">latent0 run --local --stats --model HuggingFaceTB/SmolLM2-135M-Instruct &quot;The capital of Finland is&quot;</code>
            </span>
            <Link to="/benchmarks" style={{ color: 'var(--purple)', fontWeight: 600 }}>
              See all 6 model scales &amp; raw JSON traces →
            </Link>
          </div>
        </div>
      )}
    </div>
  );
}

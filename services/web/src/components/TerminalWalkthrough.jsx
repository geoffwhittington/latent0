import React, { useEffect, useState } from 'react';
import {
  CheckCircle2,
  Coins,
  Cpu,
  Laptop,
  Lock,
  Pause,
  Play,
  RotateCcw,
  ShieldCheck,
  Terminal,
  Wifi,
} from 'lucide-react';

const SCENARIOS = [
  {
    id: 'lan',
    label: '1. Pool office hardware',
    pill: 'Zero-STUN LAN',
    icon: Wifi,
    summary: 'Turn laptops and workstations on the same network into one fast virtual AI data centre — automatically skipping STUN and cloud relays.',
    steps: [
      { title: 'Join your pool with one key', desc: 'Cryptographic worker identity created automatically — no API key needed.' },
      { title: 'Auto-detect local LAN', desc: 'Workers advertise direct LAN endpoints with pinned Noise-NK encryption.' },
      { title: 'Warm path prepared', desc: 'Adaptive residency planner preloads your team’s models in the background.' },
    ],
    lines: [
      { kind: 'cmd', text: '$ latent0 contribute --key l0_pcontrib_acme...,l0_pcontrib_oss... --workers 3', step: 0 },
      { kind: 'muted', text: '  enrolling cryptographic Noise-NK identities with api.latent0.com…', step: 0 },
      { kind: 'ok', text: '✓ Joined pool(s) acme-eng (primary) + connected [oss-code-assistant] (public_serving=false)', step: 0 },
      { kind: 'info', text: '  LAN listener bound on 0.0.0.0:51822 → advertising direct:ws://192.168.1.42:51822', step: 1 },
      { kind: 'ok', text: '✓ Same-network peers detected: direct local LAN Noise-NK (sub-ms RTT · 0 STUN packets)', step: 1 },
      { kind: 'info', text: '  [planner] own pool tier-0 demand for Qwen2.5-7B-Instruct → preloading warm path', step: 2 },
      { kind: 'ok', text: '✓ 3/3 workers execution-ready in RAM · own pool runs first · cost: 0 credits', step: 2 },
    ],
  },
  {
    id: 'private',
    label: '2. Run private AI',
    pill: 'Share compute, not data',
    icon: ShieldCheck,
    summary: 'The local client keeps your prompt, embeddings, KV cache, and non-linearities on-device while workers compute Freivalds-verified secret shares.',
    steps: [
      { title: 'Prompt stays on your device', desc: 'Tokenizer, embeddings, KV cache, and secret sharing (Shamir t=2/n=4 or Ring32 2-party) run strictly locally.' },
      { title: 'Verified distributed compute', desc: 'Distinct operators process secret shares over F_(2^61-1) or Z_(2^32); Freivalds checks every linear map.' },
      { title: 'Exact output, honest threat model', desc: 'Client reconstructs logits locally. Privacy holds whenever ≤ t operators collude.' },
    ],
    lines: [
      { kind: 'cmd', text: '$ latent0 run --model qwen2.5-7b "Summarize our Q4 product roadmap"', step: 0 },
      { kind: 'info', text: '  routing policy: acme-eng (own pool first · public overflow: off)', step: 0 },
      { kind: 'ok', text: '✓ Connected to distinct operators over direct LAN Noise-NK (pinned identity keys)', step: 0 },
      { kind: 'muted', text: '  splitting activations: Shamir / Ring32 secret shares · prompt & KV cache stay local', step: 1 },
      { kind: 'ok', text: '✓ Warm residency hit · 28 layers (58 rounds) verified via Freivalds + Ed25519 receipts', step: 1 },
      { kind: 'answer', text: '→ Q4 focuses on three milestones: team pools, zero-STUN LAN links, and OSS compute badges.', step: 2 },
      { kind: 'ok', text: '✓ Done · 0 verification failures · 0 credits spent (own pool)', step: 2 },
    ],
  },
  {
    id: 'earn',
    label: '3. Share idle & earn',
    pill: 'Own pool first',
    icon: Coins,
    summary: 'When your own pool and connected pools are quiet, spare hardware serves verified public workloads and earns compute credits automatically.',
    steps: [
      { title: 'Connect to Public Network', desc: 'Sign in to credit your account — or volunteer anonymously with an explicit uncredited warning.' },
      { title: 'Own & connected pools first', desc: 'Planner & scheduler serve own pool (tier 0) → connected pools (tier 1) → public (tier 2).' },
      { title: 'Verified replies earn credits', desc: '80% of public network credit charges go to workers in proportion to verified replies.' },
    ],
    lines: [
      { kind: 'cmd', text: '$ latent0 contribute --public --only-when-idle', step: 0 },
      { kind: 'ok', text: '✓ Joined pool(s) public as studio-mac-a91c (credited account: alex@acme.dev)', step: 0 },
      { kind: 'info', text: '  priority order: 1. own pool → 2. connected pools → 3. public network (idle only)', step: 1 },
      { kind: 'muted', text: '  [idle] local pool quiet · serving verified public session #84f2 (Shamir party 2/3)', step: 1 },
      { kind: 'ok', text: '✓ Compute task completed (verified by requester client · Ed25519 receipts signed)', step: 2 },
      { kind: 'ok', text: '✓ Earned +142 credits (available balance: 4,820 credits)', step: 2 },
      { kind: 'warn', text: '  note: --public without sign-in is allowed, with a warning that work cannot be credited.', step: 2 },
    ],
  },
];

export default function TerminalWalkthrough() {
  const [scenarioIdx, setScenarioIdx] = useState(0);
  const [visibleLines, setVisibleLines] = useState(1);
  const [playing, setPlaying] = useState(true);

  const scenario = SCENARIOS[scenarioIdx];

  useEffect(() => {
    setVisibleLines(1);
  }, [scenarioIdx]);

  useEffect(() => {
    if (!playing) return undefined;
    if (visibleLines >= scenario.lines.length) {
      const pauseTimer = setTimeout(() => {
        setScenarioIdx((prev) => (prev + 1) % SCENARIOS.length);
      }, 4200);
      return () => clearTimeout(pauseTimer);
    }
    const delay = visibleLines === 1 ? 650 : 780;
    const t = setTimeout(() => {
      setVisibleLines((n) => Math.min(n + 1, scenario.lines.length));
    }, delay);
    return () => clearTimeout(t);
  }, [playing, visibleLines, scenario.lines.length]);

  const currentStep =
    scenario.lines[Math.max(0, Math.min(visibleLines - 1, scenario.lines.length - 1))]?.step ?? 0;

  return (
    <div className="term-walkthrough">
      {/* Top Scenario Switcher */}
      <div className="term-walkthrough-bar">
        <div className="term-scenario-tabs" role="tablist" aria-label="Interactive Latent0 scenarios">
          {SCENARIOS.map((sc, idx) => {
            const Icon = sc.icon;
            const active = idx === scenarioIdx;
            return (
              <button
                key={sc.id}
                type="button"
                role="tab"
                aria-selected={active}
                className={`term-scenario-tab${active ? ' active' : ''}`}
                onClick={() => {
                  setScenarioIdx(idx);
                  setVisibleLines(1);
                  setPlaying(true);
                }}
              >
                <Icon size={15} />
                <span>{sc.label}</span>
                <span className="term-scenario-pill">{sc.pill}</span>
              </button>
            );
          })}
        </div>
        <div className="term-controls">
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={() => setPlaying((p) => !p)}
            aria-label={playing ? 'Pause animation' : 'Play animation'}
          >
            {playing ? <Pause size={14} /> : <Play size={14} />}
            {playing ? 'Pause' : 'Play'}
          </button>
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={() => {
              setVisibleLines(1);
              setPlaying(true);
            }}
            aria-label="Replay scenario"
          >
            <RotateCcw size={14} />
            Replay
          </button>
        </div>
      </div>

      {/* Main Split: Animated Terminal (Left) + Live Plain-English Steps (Right) */}
      <div className="term-walkthrough-grid">
        <div className="term-window">
          <div className="term-chrome">
            <div className="term-dots" aria-hidden="true">
              <span className="dot-r" />
              <span className="dot-y" />
              <span className="dot-g" />
            </div>
            <div className="term-title mono">
              <Terminal size={13} />
              <span>latent0 — {scenario.pill.toLowerCase()}</span>
            </div>
            <div className="term-badge-live">
              <span className="live-dot" style={{ width: 7, height: 7, background: '#34d399' }} />
              example trace
            </div>
          </div>

          <div className="term-body mono" aria-live="polite">
            {scenario.lines.slice(0, visibleLines).map((line, i) => (
              <div key={`${scenario.id}-${i}`} className={`term-line kind-${line.kind}`}>
                {line.text}
              </div>
            ))}
            {visibleLines < scenario.lines.length && (
              <div className="term-cursor" aria-hidden="true">
                ▍
              </div>
            )}
          </div>
        </div>

        <div className="term-steps-panel">
          <div className="term-steps-summary">{scenario.summary}</div>
          <div className="term-steps-list">
            {scenario.steps.map((st, idx) => {
              const done = idx < currentStep || visibleLines >= scenario.lines.length;
              const active = idx === currentStep && visibleLines < scenario.lines.length;
              return (
                <div
                  key={st.title}
                  className={`term-step-card${active ? ' active' : ''}${done ? ' done' : ''}`}
                  onClick={() => {
                    const lastLineForStep = scenario.lines.reduce(
                      (acc, l, i) => (l.step <= idx ? i + 1 : acc),
                      1
                    );
                    setVisibleLines(lastLineForStep);
                    setPlaying(false);
                  }}
                >
                  <div className="term-step-icon">
                    {done ? (
                      <CheckCircle2 size={17} color="var(--mint)" />
                    ) : active ? (
                      <Cpu size={17} color="var(--purple)" />
                    ) : (
                      <Lock size={15} color="var(--ink-subtle)" />
                    )}
                  </div>
                  <div>
                    <div className="term-step-title">{st.title}</div>
                    <div className="term-step-desc">{st.desc}</div>
                  </div>
                </div>
              );
            })}
          </div>
          <div className="term-steps-foot">
            <Laptop size={14} color="var(--purple)" />
            <span>Every command runs identically from the CLI or native Latent0 Desktop app.</span>
          </div>
        </div>
      </div>
    </div>
  );
}

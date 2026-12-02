import React, { useEffect, useState } from 'react';
import {
  CheckCircle2,
  Coins,
  Globe2,
  Laptop,
  Lock,
  MessageSquare,
  ShieldCheck,
  Users,
} from 'lucide-react';

const MODES = [
  {
    id: 'own',
    label: 'Your machine',
    shortTag: 'Local · $0',
    tagTone: 'mint',
    prompt: '"Summarize my meeting notes"',
    routeLabel: 'Local private client (127.0.0.1)',
    cards: {
      own: { active: true, status: 'Running locally' },
      pool: { active: false, status: 'Standby' },
      public: { active: false, status: 'Off' },
    },
    outcomeIcon: CheckCircle2,
    outcomeTone: 'mint',
    outcomeTitle: 'Local-first & zero credits.',
    outcomeBody: 'Runs on your own machine on 127.0.0.1:8080. Prompts never leave your device.',
  },
  {
    id: 'pool',
    label: 'Private pool',
    shortTag: 'LAN · $0',
    tagTone: 'purple',
    prompt: '"Review our Q4 architecture doc"',
    routeLabel: 'Private pool (pinned Noise NK)',
    cards: {
      own: { active: false, status: 'Busy' },
      pool: { active: true, status: 'Active quorum' },
      public: { active: false, status: 'Off' },
    },
    outcomeIcon: ShieldCheck,
    outcomeTone: 'purple',
    outcomeTitle: 'Pool machines you control or trust.',
    outcomeBody: 'Combine office laptops, Macs, or servers into a private pool with explicit routing policy.',
  },
  {
    id: 'public',
    label: 'Public pool',
    shortTag: 'Shamir + FV',
    tagTone: 'amber',
    prompt: '"Explain Shamir secret sharing"',
    routeLabel: 'Secret-shared linear layers (t=2, n=4)',
    cards: {
      own: { active: false, status: 'No weights' },
      pool: { active: false, status: 'No quorum' },
      public: { active: true, status: 'Verified shares' },
    },
    outcomeIcon: Coins,
    outcomeTone: 'amber',
    outcomeTitle: '0 B client weights, verified math.',
    outcomeBody: 'Local private client splits activations across operator-distinct workers and checks linear layers with Freivalds. Privacy requires non-collusion (<= t operators).',
  },
];

/**
 * 70-20-10 Hero Showcase (built for the 70% — zero jargon, understood in 3 seconds).
 */
export default function HeroAdStage() {
  const [activeIdx, setActiveIdx] = useState(0);
  const [paused, setPaused] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(false);

  useEffect(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return undefined;
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    setReducedMotion(mq.matches);
    const onChange = (e) => setReducedMotion(e.matches);
    mq.addEventListener?.('change', onChange);
    return () => mq.removeEventListener?.('change', onChange);
  }, []);

  useEffect(() => {
    if (reducedMotion || paused) return undefined;
    const id = setInterval(() => {
      setActiveIdx((prev) => (prev + 1) % MODES.length);
    }, 4800);
    return () => clearInterval(id);
  }, [reducedMotion, paused]);

  const mode = MODES[activeIdx];
  const OutcomeIcon = mode.outcomeIcon;

  const activeTargetX = mode.id === 'own' ? 16.66 : mode.id === 'pool' ? 50 : 83.33;
  const activeStroke =
    mode.id === 'own' ? '#10b981' : mode.id === 'pool' ? '#7c3aed' : '#f59e0b';

  return (
    <div
      className="hero-ad-stage"
      onMouseEnter={() => setPaused(true)}
      onMouseLeave={() => setPaused(false)}
    >
      {/* Simple 3-way switcher */}
      <div className="hero-ad-top">
        <div className="hero-ad-tabs" role="tablist" aria-label="Pick where your AI runs">
          {MODES.map((m, idx) => (
            <button
              key={m.id}
              type="button"
              role="tab"
              aria-selected={idx === activeIdx}
              className={`hero-ad-tab${idx === activeIdx ? ` active tone-${m.tagTone}` : ''}`}
              onClick={() => {
                setActiveIdx(idx);
                setPaused(true);
              }}
            >
              <span>{m.label}</span>
              <span className={`hero-ad-tab-pill tone-${m.tagTone}`}>{m.shortTag}</span>
            </button>
          ))}
        </div>
      </div>

      {/* Visual flow */}
      <div className="hero-ad-canvas">
        <div className="hero-ad-source">
          <div className="hero-ad-app-pill">
            <span className="hero-ad-app-icon">
              <MessageSquare size={15} />
            </span>
            <div className="hero-ad-app-text">
              <strong>You ask AI</strong>
              <span>{mode.prompt}</span>
            </div>
          </div>
        </div>

        <div className="hero-ad-stem" aria-hidden="true">
          <div className="hero-ad-stem-line" style={{ '--beam-color': activeStroke }} />
          {!reducedMotion && (
            <span
              key={`stem-${mode.id}`}
              className="hero-ad-packet-down"
              style={{ background: activeStroke }}
            />
          )}
        </div>

        <div className="hero-ad-hub-wrap">
          <div className={`hero-ad-hub tone-${mode.tagTone}`}>
            <span className="hero-ad-hub-mark">0</span>
            <div>
              <div className="hero-ad-hub-title">Latent0</div>
              <div className="hero-ad-hub-sub">{mode.routeLabel}</div>
            </div>
            <span className="hero-ad-lock">
              <Lock size={13} /> Your rules
            </span>
          </div>
        </div>

        <svg
          className="hero-ad-branches"
          viewBox="0 0 100 32"
          preserveAspectRatio="none"
          aria-hidden="true"
        >
          <path d="M 50 0 C 50 18, 16.66 12, 16.66 32" className="hero-ad-branch-base" />
          <path d="M 50 0 L 50 32" className="hero-ad-branch-base" />
          <path d="M 50 0 C 50 18, 83.33 12, 83.33 32" className="hero-ad-branch-base" />
          <path
            key={`branch-${mode.id}`}
            d={
              mode.id === 'pool'
                ? 'M 50 0 L 50 32'
                : `M 50 0 C 50 18, ${activeTargetX} 12, ${activeTargetX} 32`
            }
            className="hero-ad-branch-active"
            style={{ stroke: activeStroke }}
          />
        </svg>

        <div className="hero-ad-targets">
          <button
            type="button"
            className={`hero-ad-target tone-mint${mode.cards.own.active ? ' active' : ''}`}
            onClick={() => {
              setActiveIdx(0);
              setPaused(true);
            }}
          >
            <div className="hero-ad-target-head">
              <span className="hero-ad-target-icon tone-mint">
                <Laptop size={16} />
              </span>
              <span className="hero-ad-cost tone-mint">Free</span>
            </div>
            <div className="hero-ad-target-title">Your Devices</div>
            <div className="hero-ad-target-sub">Laptop or home PC</div>
            <div className="hero-ad-target-state">{mode.cards.own.status}</div>
          </button>

          <button
            type="button"
            className={`hero-ad-target tone-purple${mode.cards.pool.active ? ' active' : ''}`}
            onClick={() => {
              setActiveIdx(1);
              setPaused(true);
            }}
          >
            <div className="hero-ad-target-head">
              <span className="hero-ad-target-icon tone-purple">
                <Users size={16} />
              </span>
              <span className="hero-ad-cost tone-purple">Private</span>
            </div>
            <div className="hero-ad-target-title">Your Group</div>
            <div className="hero-ad-target-sub">Friends or team</div>
            <div className="hero-ad-target-state">{mode.cards.pool.status}</div>
          </button>

          <button
            type="button"
            className={`hero-ad-target tone-amber${mode.cards.public.active ? ' active' : ''}`}
            onClick={() => {
              setActiveIdx(2);
              setPaused(true);
            }}
          >
            <div className="hero-ad-target-head">
              <span className="hero-ad-target-icon tone-amber">
                <Globe2 size={16} />
              </span>
              <span className="hero-ad-cost tone-amber">Credits</span>
            </div>
            <div className="hero-ad-target-title">Extra Power</div>
            <div className="hero-ad-target-sub">Latent0 network</div>
            <div className="hero-ad-target-state">{mode.cards.public.status}</div>
          </button>
        </div>
      </div>

      <div className={`hero-ad-outcome tone-${mode.outcomeTone}`}>
        <OutcomeIcon size={18} className="hero-ad-outcome-icon" />
        <div>
          <strong>{mode.outcomeTitle}</strong>{' '}
          <span>{mode.outcomeBody}</span>
        </div>
      </div>
    </div>
  );
}

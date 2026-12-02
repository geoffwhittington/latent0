import React, { useState } from 'react';
import { Calendar, Check, Cpu, Laptop, LogIn, Sliders, Sparkles } from 'lucide-react';

const SCREENS = [
  {
    id: 'onboarding',
    tab: '1. Sign In',
    icon: LogIn,
    src: '/screenshots/desktop-onboarding.png',
    title: 'Connect in 30 seconds — zero terminal required',
    caption:
      'Sign in with one click via browser device login, paste a pool contribution key (l0_pcontrib_*), or jump straight onto the Public Network without signing in.',
    bullets: [
      '1-click Browser Sign-In or paste comma-separated Pool Keys (l0_pcontrib_a,l0_pcontrib_b)',
      'Optional anonymous "Run Public" mode (with clear uncredited notice)',
      'Native Rust + GPUI app for macOS & Linux (Windows experimental)',
    ],
  },
  {
    id: 'contribute',
    tab: '2. Pick Pools',
    icon: Sparkles,
    src: '/screenshots/desktop-contribute.png',
    title: 'Select one or multiple pools with clear priority',
    caption:
      'Check as many pools as you want — your Primary pool always runs first, connected pools use idle capacity next, and each pool card shows its live server-governed policy.',
    bullets: [
      'Multi-select checkboxes + 1-click "Set 1st" to pick your Primary (own-first) pool',
      'Pool cards display server-dictated policy (pool-only vs public serving)',
      'Live credits, active/completed tasks, Start/Pause button & quiet system tray mode',
    ],
  },
  {
    id: 'schedule',
    tab: '3. Schedule',
    icon: Calendar,
    src: '/screenshots/desktop-schedule.png',
    title: 'Set exact days, overnight hours, and idle-only rules',
    caption:
      'Never interrupt your workday. Pick one-click presets (24/7, Nights, Evenings, Weekends) or customize active days and start/end windows right in the GUI.',
    bullets: [
      'One-click presets: 24/7, Nights (22:00–07:00), Evenings, Weekends',
      'Interactive Mon–Sun day pills + 30m/1h time steppers with overnight support',
      'Live "Window Open / Outside Window" status & Idle-Only protection',
    ],
  },
  {
    id: 'resources',
    tab: '4. Hardware',
    icon: Sliders,
    src: '/screenshots/desktop-resources.png',
    title: 'Full control over CPU, RAM, Disk Cache, GPU & Local API',
    caption:
      'Dial in exactly how much compute your machine offers with one-click RAM and shard-cache presets, GPU toggle, automatic signed upgrades, and the local OpenAI API endpoint for coding agents.',
    bullets: [
      'CPU thread stepper + 1-click RAM (2–32 GiB) & Disk Cache (4–64 GiB) presets',
      'Local OpenAI API endpoint (http://127.0.0.1:8080/v1) for OpenCode, Codex, Pi & Aider',
      'Toggle GPU acceleration & Ed25519-verified upgrades (local web dashboard stays CLI-only)',
    ],
  },
];

export default function DesktopShowcase({ compact = false }) {
  const [activeIdx, setActiveIdx] = useState(1); // Start on Contribute & Pool Picker!
  const screen = SCREENS[activeIdx];

  return (
    <div className={`desktop-showcase${compact ? ' is-compact' : ''}`}>
      <div className="desktop-showcase-tabs" role="tablist" aria-label="Latent0 Desktop screenshots">
        {SCREENS.map((s, idx) => {
          const Icon = s.icon;
          const active = idx === activeIdx;
          return (
            <button
              key={s.id}
              type="button"
              role="tab"
              aria-selected={active}
              className={`desktop-tab-btn${active ? ' active' : ''}`}
              onClick={() => setActiveIdx(idx)}
            >
              <Icon size={15} />
              <span>{s.tab}</span>
            </button>
          );
        })}
      </div>

      <div className="desktop-showcase-grid">
        <div className="desktop-frame">
          <div className="desktop-frame-chrome" aria-hidden="true">
            <span className="dot-r" />
            <span className="dot-y" />
            <span className="dot-g" />
            <span className="desktop-frame-title">Latent0 Desktop</span>
          </div>
          <div className="desktop-frame-img-wrap">
            <img
              src={screen.src}
              alt={`Latent0 Desktop — ${screen.title}`}
              className="desktop-frame-img"
              loading="lazy"
            />
          </div>
        </div>

        <div className="desktop-showcase-copy">
          <div className="eyebrow" style={{ marginBottom: 6 }}>
            <Laptop size={13} style={{ verticalAlign: 'middle', marginRight: 6 }} />
            Real native Rust GPUI desktop app
          </div>
          <h3 style={{ fontSize: '1.45rem', marginBottom: 10 }}>{screen.title}</h3>
          <p style={{ margin: '0 0 16px', color: 'var(--ink-muted)', fontSize: '0.95rem' }}>
            {screen.caption}
          </p>
          <ul className="pricing-list" style={{ marginBottom: 18 }}>
            {screen.bullets.map((b) => (
              <li key={b}>
                <Check size={15} color="var(--purple)" /> {b}
              </li>
            ))}
          </ul>
          <div className="desktop-thumbs">
            {SCREENS.map((s, idx) => (
              <button
                key={s.id}
                type="button"
                className={`desktop-thumb${idx === activeIdx ? ' active' : ''}`}
                onClick={() => setActiveIdx(idx)}
                title={s.title}
              >
                <img src={s.src} alt={s.tab} />
                <span>{s.tab}</span>
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

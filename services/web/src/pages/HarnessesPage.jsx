import React, { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowRight,
  Check,
  Code2,
  Copy,
  Eye,
  EyeOff,
  Globe2,
  KeyRound,
  Lock,
  Search,
  Sparkles,
  Terminal,
  Wrench,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { maskSecret } from '../components/SecretTokenField';

const RECOMMENDED_MODELS = [
  { id: 'Qwen/Qwen2.5-7B-Instruct', label: 'Qwen 2.5 7B Instruct (coding & general)' },
  { id: 'Qwen/Qwen2.5-1.5B-Instruct', label: 'Qwen 2.5 1.5B Instruct (fast on small pools)' },
  { id: 'Qwen/Qwen2.5-72B-Instruct', label: 'Qwen 2.5 72B Instruct (heavy reasoning)' },
  { id: 'HuggingFaceTB/SmolLM2-360M-Instruct', label: 'SmolLM2 360M Instruct (lightweight CPU)' },
  { id: 'HuggingFaceTB/SmolLM2-135M-Instruct', label: 'SmolLM2 135M Instruct (instant smoke test)' },
];

function buildHarnesses({ baseUrl, apiKey, model, isLocal }) {
  return [
    {
      id: 'opencode',
      name: 'OpenCode',
      category: 'cli',
      categoryLabel: 'Terminal Agent',
      shortBadge: 'Native',
      dotColor: '#10b981',
      badge: 'Native OpenAI-compatible',
      badgeCls: 'badge-green',
      summary:
        'Add Latent0 as a custom OpenAI-compatible provider in opencode.json (project root or ~/.config/opencode/opencode.json).',
      steps: [
        isLocal
          ? 'Keep Latent0 Desktop open or run `latent0` CLI locally (both expose http://127.0.0.1:8080/v1).'
          : 'Mint a Pool API Key (`l0_api_*`) from your Pool → API Keys tab.',
        'Save the config below to `~/.config/opencode/opencode.json`.',
        'Run `opencode` and pick `latent0 / ' + model + '` from `/models`.',
      ],
      filename: '~/.config/opencode/opencode.json',
      code: `{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "latent0": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Latent0",
      "options": {
        "baseURL": "${baseUrl}",
        "apiKey": "${apiKey}"
      },
      "models": {
        "${model}": {
          "name": "${model}"
        }
      }
    }
  },
  "model": "latent0/${model}"
}`,
      runCmd: `LATENT0_API_KEY="${apiKey}" opencode`,
    },
    {
      id: 'codex',
      name: 'OpenAI Codex CLI',
      category: 'cli',
      categoryLabel: 'Terminal Agent',
      shortBadge: 'Native',
      dotColor: '#10b981',
      badge: 'Native Chat Completions',
      badgeCls: 'badge-green',
      summary:
        'Configure a custom Latent0 model provider in ~/.codex/config.toml using wire_api = "chat" so Codex talks to Latent0’s /v1/chat/completions endpoint.',
      steps: [
        isLocal
          ? 'Keep Latent0 Desktop or `latent0` CLI running locally so http://127.0.0.1:8080/v1 is listening.'
          : 'Export your Pool API Key (`l0_api_*`) in `LATENT0_API_KEY`.',
        'Add the `[model_providers.latent0]` block to `~/.codex/config.toml`.',
        'Launch Codex with the `latent0` profile.',
      ],
      filename: '~/.codex/config.toml',
      code: `model = "${model}"
model_provider = "latent0"

[model_providers.latent0]
name = "Latent0"
base_url = "${baseUrl}"
env_key = "LATENT0_API_KEY"
wire_api = "chat"

[profiles.latent0]
model_provider = "latent0"
model = "${model}"`,
      runCmd: `export LATENT0_API_KEY="${apiKey}"
codex --profile latent0`,
    },
    {
      id: 'pi',
      name: 'Pi Coding Agent (pi)',
      category: 'cli',
      categoryLabel: 'Terminal Agent',
      shortBadge: 'Native',
      dotColor: '#10b981',
      badge: 'Native OpenAI-completions',
      badgeCls: 'badge-green',
      summary:
        'Register Latent0 as a custom openai-completions provider in ~/.pi/agent/models.json for @mariozechner/pi-coding-agent.',
      steps: [
        'Add the `latent0` provider block to `~/.pi/agent/models.json`.',
        'Export `LATENT0_API_KEY` in your shell.',
        'Start `pi` targeting the `latent0` provider and model.',
      ],
      filename: '~/.pi/agent/models.json',
      code: `{
  "providers": {
    "latent0": {
      "baseUrl": "${baseUrl}",
      "apiKey": "LATENT0_API_KEY",
      "api": "openai-completions",
      "models": [
        {
          "id": "${model}",
          "name": "${model}",
          "reasoning": false,
          "input": ["text"],
          "contextWindow": 32768,
          "maxTokens": 4096
        }
      ]
    }
  }
}`,
      runCmd: `export LATENT0_API_KEY="${apiKey}"
pi --provider latent0 --model "${model}"`,
    },
    {
      id: 'claude',
      name: 'Claude Code',
      category: 'cli',
      categoryLabel: 'Terminal Agent',
      shortBadge: 'Local bridge',
      dotColor: '#f59e0b',
      badge: 'Via local Anthropic→OpenAI bridge',
      badgeCls: 'badge-amber',
      summary:
        'Claude Code speaks the Anthropic Messages API (/v1/messages), while Latent0 exposes OpenAI Chat Completions (/v1/chat/completions). Run a tiny local translator (LiteLLM or claude-code-router) on localhost so prompts stay local.',
      steps: [
        'Start a local LiteLLM proxy that translates Anthropic `/v1/messages` to Latent0’s `/v1/chat/completions`.',
        'Point Claude Code at the local proxy via `ANTHROPIC_BASE_URL=http://127.0.0.1:4000`.',
        'Run `claude` — tool calls and streaming flow through your Latent0 pool.',
      ],
      filename: 'litellm-latent0.yaml + terminal',
      code: `# 1. Save as litellm-latent0.yaml
model_list:
  - model_name: claude-sonnet-4-5
    litellm_params:
      model: openai/${model}
      api_base: ${baseUrl}
      api_key: ${apiKey}

# 2. Start the local Anthropic-compatible bridge
pip install 'litellm[proxy]'
litellm --config litellm-latent0.yaml --port 4000`,
      runCmd: `# 3. Launch Claude Code against your local bridge
ANTHROPIC_BASE_URL="http://127.0.0.1:4000" \\
ANTHROPIC_AUTH_TOKEN="${apiKey}" \\
claude --model claude-sonnet-4-5`,
    },
    {
      id: 'aider',
      name: 'Aider',
      category: 'cli',
      categoryLabel: 'Terminal Agent',
      shortBadge: 'Native',
      dotColor: '#10b981',
      badge: 'Native OpenAI-compatible',
      badgeCls: 'badge-green',
      summary:
        'Pass Latent0’s base URL and API key directly to Aider via environment variables or flags.',
      steps: [
        'Export `OPENAI_API_BASE` and `OPENAI_API_KEY`.',
        'Prefix the Latent0 model ID with `openai/` when invoking `aider`.',
      ],
      filename: 'Terminal',
      code: `export OPENAI_API_BASE="${baseUrl}"
export OPENAI_API_KEY="${apiKey}"
aider --model "openai/${model}"`,
      runCmd: '',
    },
    {
      id: 'cline',
      name: 'Cline / Roo Code',
      category: 'ide',
      categoryLabel: 'VS Code Extension',
      shortBadge: 'Native',
      dotColor: '#10b981',
      badge: 'Native OpenAI-compatible',
      badgeCls: 'badge-green',
      summary:
        'Point Cline or Roo Code directly at Latent0 in the extension settings panel — zero extra tools required.',
      steps: [
        'Open Cline / Roo Code settings → API Provider → select "OpenAI Compatible".',
        `Set Base URL to ${baseUrl}`,
        `Set API Key to ${apiKey}`,
        `Set Model ID to ${model}`,
      ],
      filename: 'Extension Settings',
      code: `API Provider: OpenAI Compatible
Base URL:     ${baseUrl}
API Key:      ${apiKey}
Model ID:     ${model}`,
      runCmd: '',
    },
    {
      id: 'continue',
      name: 'Continue.dev',
      category: 'ide',
      categoryLabel: 'VS Code / JetBrains',
      shortBadge: 'Native',
      dotColor: '#10b981',
      badge: 'Native OpenAI-compatible',
      badgeCls: 'badge-green',
      summary:
        'Add Latent0 to ~/.continue/config.yaml for private chat and edit workflows inside VS Code or JetBrains IDEs.',
      steps: [
        'Open `~/.continue/config.yaml`.',
        'Add the model entry below and reload Continue.',
      ],
      filename: '~/.continue/config.yaml',
      code: `name: Latent0 Private Pool
version: 1.0.0
schema: v1
models:
  - name: Latent0 (${model})
    provider: openai
    model: ${model}
    apiBase: ${baseUrl}
    apiKey: ${apiKey}
    roles:
      - chat
      - edit
      - apply`,
      runCmd: '',
    },
    {
      id: 'cursor',
      name: 'Cursor',
      category: 'ide',
      categoryLabel: 'AI Editor',
      shortBadge: 'HTTPS override',
      dotColor: '#7c3aed',
      badge: 'OpenAI Base URL Override',
      badgeCls: 'badge-purple',
      summary:
        'Use Cursor’s OpenAI Base URL override to route custom model calls to your hosted Latent0 pool gateway (Cursor routes through its own backend, so use the HTTPS gateway URL).',
      steps: [
        'Open Cursor Settings → Models → OpenAI API Key.',
        'Enable "Override OpenAI Base URL" and paste `https://api.latent0.com/v1`.',
        `Paste your Pool API Key (${apiKey}) and add custom model \`${model}\`.`,
      ],
      filename: 'Cursor Settings → Models',
      code: `OpenAI API Key:         ${apiKey}
Override OpenAI Base URL: https://api.latent0.com/v1
Custom Model Name:      ${model}`,
      runCmd: '',
    },
  ];
}

export default function HarnessesPage() {
  const { session } = useAuth();
  const [mode, setMode] = useState('local'); // 'local' | 'hosted'
  const [model, setModel] = useState(RECOMMENDED_MODELS[0].id);
  const [customKey, setCustomKey] = useState(session?.apiToken || '');
  const [revealKey, setRevealKey] = useState(false);
  const [category, setCategory] = useState('all'); // 'all' | 'cli' | 'ide'
  const [query, setQuery] = useState('');
  const [activeId, setActiveId] = useState('opencode');
  const [copiedId, setCopiedId] = useState('');

  const isLocal = mode === 'local';
  const baseUrl = isLocal ? 'http://127.0.0.1:8080/v1' : 'https://api.latent0.com/v1';
  const hasRealKey = Boolean(customKey.trim());
  const apiKey = customKey.trim() || (isLocal ? 'l0_local_dev' : 'l0_api_your_pool_key');
  const displayApiKey = hasRealKey && !revealKey ? maskSecret(apiKey) : apiKey;

  const harnesses = useMemo(
    () => buildHarnesses({ baseUrl, apiKey, model, isLocal }),
    [baseUrl, apiKey, model, isLocal]
  );

  const displayHarnesses = useMemo(
    () => buildHarnesses({ baseUrl, apiKey: displayApiKey, model, isLocal }),
    [baseUrl, displayApiKey, model, isLocal]
  );

  const filteredHarnesses = useMemo(() => {
    const q = query.trim().toLowerCase();
    return harnesses.filter((h) => {
      if (category !== 'all' && h.category !== category) return false;
      if (!q) return true;
      return (
        h.name.toLowerCase().includes(q) ||
        h.categoryLabel.toLowerCase().includes(q) ||
        h.badge.toLowerCase().includes(q) ||
        h.summary.toLowerCase().includes(q)
      );
    });
  }, [harnesses, category, query]);

  const active =
    filteredHarnesses.find((h) => h.id === activeId) ||
    filteredHarnesses[0] ||
    harnesses[0];

  const activeDisplay =
    displayHarnesses.find((h) => h.id === active.id) || active;

  const cliCount = harnesses.filter((h) => h.category === 'cli').length;
  const ideCount = harnesses.filter((h) => h.category === 'ide').length;

  const copyText = async (text, id) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId((prev) => (prev === id ? '' : prev)), 1800);
    } catch {
      // ignore
    }
  };

  return (
    <section className="section">
      <div className="container">
        <div style={{ maxWidth: 820, marginBottom: 28 }}>
          <div className="eyebrow">AI Coding Harnesses &amp; Agents</div>
          <h1 className="hero-title" style={{ marginBottom: 12 }}>
            Connect <span className="accent">OpenCode, Codex, Pi, Claude Code</span> &amp; more.
          </h1>
          <p className="lead" style={{ marginBottom: 0 }}>
            Latent0 exposes a standard OpenAI-compatible <code>/v1/chat/completions</code> API on
            both your local private client and your hosted pool gateway. Pick your endpoint and model
            below — every snippet updates live.
          </p>
        </div>

        {/* Interactive Endpoint & Model Bar */}
        <div className="card" style={{ marginBottom: 26, background: '#fbfaff', borderColor: 'var(--purple-border)' }}>
          <div className="grid-2" style={{ gap: 14, marginBottom: 16 }}>
            <button
              type="button"
              className="harness-mode-btn"
              onClick={() => setMode('local')}
              style={{
                border: isLocal ? '2px solid var(--purple)' : '1px solid var(--border)',
                background: isLocal ? '#f4eeff' : '#fff',
              }}
            >
              <div className="harness-mode-head">
                <strong style={{ display: 'inline-flex', alignItems: 'center', gap: 7, fontSize: '0.94rem' }}>
                  <Lock size={15} color={isLocal ? 'var(--purple)' : 'var(--ink-muted)'} />
                  Local Private Client (Desktop App or CLI)
                </strong>
                <span className="badge badge-green">Prompts stay on-device</span>
              </div>
              <div className="mono" style={{ fontSize: '0.78rem', color: 'var(--purple)', marginTop: 4 }}>
                http://127.0.0.1:8080/v1
              </div>
              <div style={{ fontSize: '0.8rem', color: 'var(--ink-muted)', marginTop: 4 }}>
                Works automatically with <strong>Latent0 Desktop</strong> or the <code>latent0</code> CLI — prompts are secret-shared on your device before leaving localhost.
              </div>
            </button>

            <button
              type="button"
              className="harness-mode-btn"
              onClick={() => setMode('hosted')}
              style={{
                border: !isLocal ? '2px solid var(--purple)' : '1px solid var(--border)',
                background: !isLocal ? '#f4eeff' : '#fff',
              }}
            >
              <div className="harness-mode-head">
                <strong style={{ display: 'inline-flex', alignItems: 'center', gap: 7, fontSize: '0.94rem' }}>
                  <Globe2 size={15} color={!isLocal ? 'var(--purple)' : 'var(--ink-muted)'} />
                  Hosted Pool Gateway
                </strong>
                <span className="badge badge-amber">Gateway sees prompts</span>
              </div>
              <div className="mono" style={{ fontSize: '0.78rem', color: 'var(--purple)', marginTop: 4 }}>
                https://api.latent0.com/v1
              </div>
              <div style={{ fontSize: '0.8rem', color: 'var(--ink-muted)', marginTop: 4 }}>
                Zero local install—use any Pool API Key (<code>l0_api_*</code>).{' '}
                <strong>Not end-to-end private from the gateway:</strong> our server runs the client
                and sees plaintext prompts (workers still see only secret shares). Pick{' '}
                <strong>Local Private Client</strong> for end-to-end privacy.
              </div>
            </button>
          </div>

          <div className="grid-2" style={{ gap: 12 }}>
            <div className="field" style={{ marginBottom: 0 }}>
              <label style={{ fontSize: '0.82rem' }}>Model</label>
              <select className="select" value={model} onChange={(e) => setModel(e.target.value)}>
                {RECOMMENDED_MODELS.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </select>
            </div>
            <div className="field" style={{ marginBottom: 0 }}>
              <label style={{ fontSize: '0.82rem' }}>
                {isLocal ? 'Local API Key (Desktop → Resources → Copy Key, or CLI pool key)' : 'Pool API Key (l0_api_*)'}
              </label>
              <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                <input
                  type={revealKey ? 'text' : 'password'}
                  className="input mono"
                  style={{ fontSize: '0.84rem', flex: 1, minWidth: 0 }}
                  placeholder={isLocal ? 'l0_local_dev' : 'l0_api_...'}
                  value={customKey}
                  onChange={(e) => setCustomKey(e.target.value)}
                  autoComplete="off"
                />
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => setRevealKey((v) => !v)}
                  aria-pressed={revealKey}
                  aria-label={revealKey ? 'Hide API key' : 'Reveal API key'}
                >
                  {revealKey ? <EyeOff size={14} /> : <Eye size={14} />}
                  {revealKey ? 'Hide' : 'Reveal'}
                </button>
                {hasRealKey && (
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => copyText(customKey.trim(), 'harness-api-key')}
                  >
                    {copiedId === 'harness-api-key' ? <Check size={14} color="var(--mint)" /> : <Copy size={14} />}
                    {copiedId === 'harness-api-key' ? 'Copied' : 'Copy'}
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>

        {/* Filter & Search Bar (scales cleanly as more harnesses are added) */}
        <div className="harness-controls-bar">
          <div className="harness-filter-pills" role="tablist" aria-label="Filter harnesses by category">
            {[
              { id: 'all', label: `All (${harnesses.length})` },
              { id: 'cli', label: `Terminal Agents (${cliCount})` },
              { id: 'ide', label: `IDE Extensions (${ideCount})` },
            ].map((f) => (
              <button
                key={f.id}
                type="button"
                role="tab"
                aria-selected={category === f.id}
                className={`harness-filter-pill${category === f.id ? ' active' : ''}`}
                onClick={() => setCategory(f.id)}
              >
                {f.label}
              </button>
            ))}
          </div>

          <div className="harness-search-wrap">
            <Search
              size={14}
              color="var(--ink-subtle)"
              style={{ position: 'absolute', left: 11, top: '50%', transform: 'translateY(-50%)', pointerEvents: 'none' }}
            />
            <input
              type="search"
              className="harness-search-input"
              aria-label="Filter coding harnesses"
              placeholder="Search OpenCode, Codex, Cursor…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </div>
        </div>

        {/* Mobile Quick Picker (<600px) */}
        <div className="harness-mobile-select-wrap">
          <label htmlFor="harness-mobile-select" style={{ display: 'block', fontSize: '0.78rem', fontWeight: 700, color: 'var(--ink-muted)', marginBottom: 6 }}>
            Select Coding Harness
          </label>
          <select
            id="harness-mobile-select"
            className="select"
            value={active.id}
            onChange={(e) => setActiveId(e.target.value)}
          >
            {filteredHarnesses.map((h) => (
              <option key={h.id} value={h.id}>
                {h.name} — {h.categoryLabel} ({h.shortBadge})
              </option>
            ))}
          </select>
        </div>

        {/* Scalable Responsive Master-Detail Layout */}
        <div className="harness-layout">
          <aside className="harness-sidebar" aria-label="Supported coding harnesses">
            {filteredHarnesses.length === 0 ? (
              <div className="card-flat" style={{ fontSize: '0.84rem', color: 'var(--ink-muted)', textAlign: 'center' }}>
                No harnesses match &ldquo;{query}&rdquo;.
              </div>
            ) : (
              filteredHarnesses.map((h) => {
                const isSelected = active.id === h.id;
                return (
                  <button
                    key={h.id}
                    type="button"
                    className={`harness-item${isSelected ? ' active' : ''}`}
                    aria-current={isSelected ? 'true' : undefined}
                    onClick={() => setActiveId(h.id)}
                  >
                    <div className="harness-item-head">
                      <span className="harness-item-name">{h.name}</span>
                      <span
                        className="harness-status-dot"
                        style={{ background: h.dotColor }}
                        title={h.badge}
                        aria-hidden="true"
                      />
                    </div>
                    <div className="harness-item-meta">
                      <span>{h.categoryLabel}</span>
                      <span style={{ fontWeight: 600, color: isSelected ? 'var(--purple)' : 'var(--ink-subtle)' }}>
                        {h.shortBadge}
                      </span>
                    </div>
                  </button>
                );
              })
            )}
          </aside>

          {/* Active Harness Detail Card */}
          <div className="card harness-detail">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 12, marginBottom: 14 }}>
              <div style={{ minWidth: 0, flex: '1 1 280px' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap', marginBottom: 6 }}>
                  <h2 style={{ fontSize: '1.3rem', margin: 0 }}>{active.name}</h2>
                  <span className={`badge ${active.badgeCls}`}>{active.badge}</span>
                </div>
                <p style={{ margin: 0, fontSize: '0.92rem', color: 'var(--ink-muted)', maxWidth: '72ch' }}>
                  {active.summary}
                </p>
              </div>
              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={() => copyText(active.code, `code-${active.id}`)}
              >
                {copiedId === `code-${active.id}` ? <Check size={14} /> : <Copy size={14} />}
                {copiedId === `code-${active.id}` ? 'Copied config' : 'Copy Config'}
              </button>
            </div>

            <ol style={{ margin: '0 0 16px', paddingLeft: 20, fontSize: '0.88rem', color: 'var(--ink-muted)', lineHeight: 1.65 }}>
              {activeDisplay.steps.map((s) => (
                <li key={s}>{s}</li>
              ))}
            </ol>

            <div style={{ marginBottom: active.runCmd ? 14 : 0 }}>
              <div style={{ fontSize: '0.78rem', fontWeight: 700, color: 'var(--ink-subtle)', marginBottom: 6 }}>
                {active.filename}
              </div>
              <pre className="code-block" style={{ margin: 0, fontSize: '0.82rem' }}>{activeDisplay.code}</pre>
            </div>

            {active.runCmd && (
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                  <span style={{ fontSize: '0.78rem', fontWeight: 700, color: 'var(--ink-subtle)' }}>
                    Run command
                  </span>
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={() => copyText(active.runCmd, `cmd-${active.id}`)}
                  >
                    {copiedId === `cmd-${active.id}` ? <Check size={13} /> : <Copy size={13} />}
                    {copiedId === `cmd-${active.id}` ? 'Copied' : 'Copy'}
                  </button>
                </div>
                <pre className="code-block" style={{ margin: 0, fontSize: '0.82rem' }}>{activeDisplay.runCmd}</pre>
              </div>
            )}
          </div>
        </div>

        {/* Quick next steps */}
        <div className="grid-3">
          <div className="card-flat">
            <Terminal size={19} color="var(--purple)" style={{ marginBottom: 8 }} />
            <h3 style={{ fontSize: '1.02rem', marginBottom: 6 }}>Need the local CLI?</h3>
            <p style={{ margin: '0 0 12px', fontSize: '0.86rem', color: 'var(--ink-muted)' }}>
              Install the <code>latent0</code> binary from our CDN to run the private client at <code>127.0.0.1:8080</code>.
            </p>
            <Link to="/cli" className="btn btn-secondary btn-sm">
              CLI Install Guide <ArrowRight size={14} />
            </Link>
          </div>

          <div className="card-flat">
            <KeyRound size={19} color="var(--purple)" style={{ marginBottom: 8 }} />
            <h3 style={{ fontSize: '1.02rem', marginBottom: 6 }}>Need a Pool API Key?</h3>
            <p style={{ margin: '0 0 12px', fontSize: '0.86rem', color: 'var(--ink-muted)' }}>
              Open any pool in your dashboard and click <strong>API Keys → Create API Key</strong> to mint an <code>l0_api_*</code> key.
            </p>
            <Link to="/dashboard" className="btn btn-secondary btn-sm">
              Open Pool Dashboard <ArrowRight size={14} />
            </Link>
          </div>

          <div className="card-flat">
            <Wrench size={19} color="var(--mint)" style={{ marginBottom: 8 }} />
            <h3 style={{ fontSize: '1.02rem', marginBottom: 6 }}>Verify with cURL</h3>
            <p style={{ margin: '0 0 12px', fontSize: '0.86rem', color: 'var(--ink-muted)' }}>
              Check available models at any time with <code>curl {baseUrl}/models</code> before launching your agent.
            </p>
            <Link to="/docs" className="btn btn-ghost btn-sm">
              <Sparkles size={14} /> Full Docs
            </Link>
          </div>
        </div>
      </div>
    </section>
  );
}

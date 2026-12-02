import React, { useEffect, useState } from 'react';
import { KeyRound, Play, Send, Trash2 } from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { chatCompletion, createApiToken, listModels } from '../utils/api';

export default function PlaygroundPage() {
  const { session, setActiveApiToken, refreshMe } = useAuth();
  const apiToken = session?.apiToken || '';

  const [models, setModels] = useState(['latent0-default']);
  const [model, setModel] = useState('latent0-default');
  const [maxTokens, setMaxTokens] = useState(64);
  const [stream, setStream] = useState(true);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [running, setRunning] = useState(false);
  const [error, setError] = useState('');
  const [minting, setMinting] = useState(false);

  useEffect(() => {
    if (!apiToken) return;
    listModels(apiToken)
      .then((res) => {
        const ids = (res?.data || []).map((m) => m.id).filter(Boolean);
        if (ids.length > 0) {
          setModels(ids);
          setModel(ids[0]);
        }
      })
      .catch(() => {});
  }, [apiToken]);

  const handleMintKey = async () => {
    setError('');
    setMinting(true);
    try {
      const created = await createApiToken(session.userToken, 'web-playground');
      setActiveApiToken(created.token);
      await refreshMe();
    } catch (err) {
      setError(err.message);
    } finally {
      setMinting(false);
    }
  };

  const handleSend = async (e) => {
    e.preventDefault();
    if (!input.trim() || !apiToken || running) return;
    setError('');

    const userMsg = { role: 'user', content: input.trim() };
    const history = [...messages, userMsg];
    setMessages([...history, { role: 'assistant', content: '' }]);
    setInput('');
    setRunning(true);

    try {
      if (stream) {
        await chatCompletion(
          apiToken,
          { model, messages: history, max_tokens: maxTokens, stream: true },
          (_delta, full) => {
            setMessages([...history, { role: 'assistant', content: full }]);
          }
        );
      } else {
        const res = await chatCompletion(apiToken, {
          model,
          messages: history,
          max_tokens: maxTokens,
          stream: false,
        });
        const content = res?.choices?.[0]?.message?.content || '';
        setMessages([...history, { role: 'assistant', content }]);
      }
    } catch (err) {
      setError(err.message);
      setMessages(history);
    } finally {
      setRunning(false);
    }
  };

  return (
    <section className="section">
      <div className="container">
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: 12,
            marginBottom: 20,
          }}
        >
          <div>
            <div className="eyebrow">Inference playground</div>
            <h1 style={{ fontSize: '1.9rem' }}>Chat Completions</h1>
          </div>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => setMessages([])}
            disabled={messages.length === 0 || running}
          >
            <Trash2 size={14} /> Clear chat
          </button>
        </div>

        {!apiToken ? (
          <div className="card" style={{ maxWidth: 520 }}>
            <h2 style={{ fontSize: '1.2rem', marginBottom: 8 }}>API Key Required</h2>
            <p style={{ color: 'var(--ink-muted)', marginTop: 0 }}>
              The Playground calls <code>POST /v1/chat/completions</code> using an API token.
              Generate one for this browser session in one click.
            </p>
            {error && <div className="alert alert-error">{error}</div>}
            <button
              type="button"
              className="btn btn-primary"
              onClick={handleMintKey}
              disabled={minting}
            >
              <KeyRound size={16} />
              {minting ? 'Generating...' : 'Generate Playground API key'}
            </button>
          </div>
        ) : (
          <div className="chat-shell">
            <aside className="card">
              <h2 style={{ fontSize: '1.05rem', marginBottom: 14 }}>Parameters</h2>

              <div className="field">
                <label htmlFor="modelSelect">Model</label>
                <select
                  id="modelSelect"
                  className="select"
                  value={model}
                  onChange={(e) => setModel(e.target.value)}
                >
                  {models.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              </div>

              <div className="field">
                <label htmlFor="maxTokensRange">Max tokens: {maxTokens}</label>
                <input
                  id="maxTokensRange"
                  type="range"
                  min={8}
                  max={128}
                  step={8}
                  value={maxTokens}
                  onChange={(e) => setMaxTokens(Number(e.target.value))}
                  style={{ accentColor: 'var(--purple)' }}
                />
              </div>

              <label
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 8,
                  fontSize: '0.9rem',
                  fontWeight: 600,
                  cursor: 'pointer',
                }}
              >
                <input
                  type="checkbox"
                  checked={stream}
                  onChange={(e) => setStream(e.target.checked)}
                  style={{ accentColor: 'var(--purple)' }}
                />
                Stream response (SSE)
              </label>

              <div
                style={{
                  marginTop: 16,
                  paddingTop: 14,
                  borderTop: '1px solid var(--border)',
                  fontSize: '0.8rem',
                  color: 'var(--ink-muted)',
                }}
              >
                Greedy decoding (<code>temperature: 0</code>) is enforced by the API.
              </div>
            </aside>

            <div className="card">
              {error && <div className="alert alert-error">{error}</div>}

              <div className="chat-messages">
                {messages.length === 0 ? (
                  <div
                    style={{
                      margin: 'auto',
                      textAlign: 'center',
                      color: 'var(--ink-subtle)',
                      fontSize: '0.94rem',
                    }}
                  >
                    <Play size={24} color="var(--purple)" style={{ marginBottom: 8 }} />
                    <div>Send a prompt to run distributed inference on Latent0.</div>
                  </div>
                ) : (
                  messages.map((m, idx) => (
                    <div
                      key={idx}
                      className={`msg-bubble ${m.role === 'user' ? 'msg-user' : 'msg-assistant'}`}
                    >
                      {m.content || (running && idx === messages.length - 1 ? '...' : '')}
                    </div>
                  ))
                )}
              </div>

              <form
                onSubmit={handleSend}
                style={{ display: 'flex', gap: 10, alignItems: 'center' }}
              >
                <input
                  type="text"
                  className="input"
                  placeholder="Type a message..."
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  disabled={running}
                />
                <button
                  type="submit"
                  className="btn btn-primary"
                  disabled={running || !input.trim()}
                >
                  <Send size={16} />
                  {running ? 'Sending...' : 'Send'}
                </button>
              </form>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}

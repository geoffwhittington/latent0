import React, { useState } from 'react';
import { Check, Copy, Eye, EyeOff } from 'lucide-react';
import { getApiBaseDisplay } from '../utils/api';
import { maskSecret } from './SecretTokenField';

function buildSnippets(baseUrl, keyValue) {
  return {
    python: `from openai import OpenAI

client = OpenAI(
    base_url="${baseUrl}",
    api_key="${keyValue}",
)

resp = client.chat.completions.create(
    model="latent0-default",
    temperature=0,
    messages=[{"role": "user", "content": "Hello from Latent0"}],
)
print(resp.choices[0].message.content)`,
    typescript: `import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "${baseUrl}",
  apiKey: "${keyValue}",
});

const resp = await client.chat.completions.create({
  model: "latent0-default",
  temperature: 0,
  messages: [{ role: "user", content: "Hello from Latent0" }],
});
console.log(resp.choices[0].message.content);`,
    curl: `curl -X POST "${baseUrl}/chat/completions" \\
  -H "Authorization: Bearer ${keyValue}" \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "latent0-default",
    "temperature": 0,
    "messages": [{"role": "user", "content": "Hello from Latent0"}]
  }'`,
  };
}

export default function CodeTabs({ apiKey }) {
  const [lang, setLang] = useState('python');
  const [copied, setCopied] = useState(false);
  const [revealed, setRevealed] = useState(false);

  const baseUrl = getApiBaseDisplay();
  const hasRealKey = Boolean(apiKey && String(apiKey).trim());
  const copyKey = hasRealKey ? apiKey : 'l0_api_your_pool_key';
  const displayKey = hasRealKey ? (revealed ? apiKey : maskSecret(apiKey)) : 'l0_api_your_pool_key';

  const displaySnippets = buildSnippets(baseUrl, displayKey);
  const copySnippets = buildSnippets(baseUrl, copyKey);

  const copyCode = async () => {
    try {
      await navigator.clipboard.writeText(copySnippets[lang]);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      // ignore clipboard denial
    }
  };

  return (
    <div className="card">
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 10,
          flexWrap: 'wrap',
        }}
      >
        <div className="tabs" role="tablist">
          <button
            type="button"
            className={`tab-btn${lang === 'python' ? ' active' : ''}`}
            onClick={() => setLang('python')}
          >
            Python
          </button>
          <button
            type="button"
            className={`tab-btn${lang === 'typescript' ? ' active' : ''}`}
            onClick={() => setLang('typescript')}
          >
            TypeScript
          </button>
          <button
            type="button"
            className={`tab-btn${lang === 'curl' ? ' active' : ''}`}
            onClick={() => setLang('curl')}
          >
            cURL
          </button>
        </div>

        <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
          {hasRealKey && (
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={() => setRevealed((v) => !v)}
              aria-pressed={revealed}
              aria-label={revealed ? 'Hide API key' : 'Reveal API key'}
            >
              {revealed ? <EyeOff size={14} /> : <Eye size={14} />}
              {revealed ? 'Hide key' : 'Reveal key'}
            </button>
          )}
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={copyCode}
            aria-label="Copy code snippet"
          >
            {copied ? <Check size={15} color="var(--mint)" /> : <Copy size={15} />}
            {copied ? 'Copied' : 'Copy'}
          </button>
        </div>
      </div>

      <pre className="code-box">
        <code>{displaySnippets[lang]}</code>
      </pre>
    </div>
  );
}

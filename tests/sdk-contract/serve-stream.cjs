// Check `latent0 serve` streaming with the official OpenAI SDK against a running local stack:
//   LATENT0_SERVE_URL=http://127.0.0.1:18790/v1 LATENT0_LOCAL_API_KEY=... node serve-stream.cjs
// Streamed text must equal the non-streamed text; finish_reason and usage must be present; the
// server must survive a client that aborts mid-stream.
const OpenAI = require('openai').default || require('openai');
(async () => {
  const c = new OpenAI({ baseURL: process.env.LATENT0_SERVE_URL || 'http://127.0.0.1:18790/v1', apiKey: process.env.LATENT0_LOCAL_API_KEY });
  const model = (await c.models.list()).data[0].id;
  const messages = [{ role: 'user', content: 'Name three colors.' }];
  const t0 = Date.now(); let first = null, text = '', chunks = 0, finish = null, usage = null;
  const s = await c.chat.completions.create({ model, messages, max_tokens: 16, stream: true, stream_options: { include_usage: true } });
  for await (const ch of s) {
    if (ch.usage) usage = ch.usage;
    const d = ch.choices[0]?.delta?.content; if (d) { if (first === null) first = Date.now() - t0; text += d; chunks++; }
    if (ch.choices[0]?.finish_reason) finish = ch.choices[0].finish_reason;
  }
  const total = Date.now() - t0;
  const full = await c.chat.completions.create({ model, messages, max_tokens: 16 });
  const out = { stream: { text, chunks, first_delta_ms: first, total_ms: total, finish, usage }, nonstream: { text: full.choices[0].message.content, finish: full.choices[0].finish_reason, usage: full.usage }, identical: text === full.choices[0].message.content };
  console.log(JSON.stringify(out, null, 1));
  // disconnect mid-stream: abort after the first delta; the server must survive
  const ac = new AbortController();
  const s2 = await c.chat.completions.create({ model, messages, max_tokens: 64, stream: true }, { signal: ac.signal });
  try { for await (const ch of s2) { if (ch.choices[0]?.delta?.content) { ac.abort(); } } } catch (e) { console.log('aborted:', e.name); }
  const m = await c.models.list(); console.log('server alive after abort:', m.data[0].id);
  process.exit(out.identical && finish && usage ? 0 : 1);
})().catch(e => { console.error(e); process.exit(2); });

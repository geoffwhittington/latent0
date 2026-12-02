// Typed (schema-safe) use of `latent0 serve` through the Vercel AI SDK and zod.
//
//   LATENT0_SERVE_URL=http://127.0.0.1:18790/v1 LATENT0_LOCAL_API_KEY=... node typed.mjs [--vision]
//
// Checks: generateObject (zod schema -> response_format json_schema; the AI SDK validates the
// object against the zod schema), streamObject, generateText with a forced zod tool (typed tool
// input), tools with toolChoice auto, streamText, the typed /v1/decisions endpoint, and with
// --vision an image part (served model must be a VLM). Prints one JSON report; exit 1 on failure.
import { createOpenAI } from '@ai-sdk/openai';
import { generateObject, streamObject, generateText, streamText, tool } from 'ai';
import { z } from 'zod';
import zlib from 'node:zlib';

const baseURL = process.env.LATENT0_SERVE_URL || 'http://127.0.0.1:18790/v1';
const apiKey = process.env.LATENT0_LOCAL_API_KEY;
const vision = process.argv.includes('--vision');
const provider = createOpenAI({ baseURL, apiKey });
const models = await (await fetch(`${baseURL}/models`, { headers: { Authorization: `Bearer ${apiKey}` } })).json();
const modelId = models.data[0].id;
const model = provider.chat(modelId);
const report = { model: modelId, checks: {} };
const check = async (name, fn) => {
  const t0 = Date.now();
  try {
    const r = await fn();
    report.checks[name] = { ok: true, ms: Date.now() - t0, ...r };
  } catch (e) {
    report.checks[name] = { ok: false, ms: Date.now() - t0, error: String(e?.message || e).slice(0, 600) };
  }
};

if (!vision) {
  const City = z.object({ city: z.string(), country: z.string(), population_millions: z.number(), capital: z.boolean() });
  await check('generateObject', async () => {
    const { object } = await generateObject({ model, schema: City, prompt: 'Describe the city of Helsinki.', maxOutputTokens: 96 });
    City.parse(object); // already validated by the SDK; asserted again here
    return { object };
  });
  await check('streamObject', async () => {
    const r = streamObject({ model, schema: z.object({ colors: z.array(z.enum(['red', 'green', 'blue'])).max(3) }), prompt: 'Name some colors.', maxOutputTokens: 64 });
    let partials = 0;
    for await (const _ of r.partialObjectStream) partials++;
    const object = await r.object;
    return { object, partials };
  });
  const weather = tool({ description: 'Get the weather for a city', inputSchema: z.object({ city: z.string(), unit: z.enum(['C', 'F']) }) });
  await check('toolCall', async () => {
    const r = await generateText({ model, tools: { weather }, toolChoice: { type: 'tool', toolName: 'weather' }, prompt: 'What is the weather in Oslo?', maxOutputTokens: 64 });
    const call = r.toolCalls[0];
    if (!call || call.toolName !== 'weather') throw new Error('no weather tool call');
    z.object({ city: z.string(), unit: z.enum(['C', 'F']) }).parse(call.input);
    return { input: call.input, finishReason: r.finishReason };
  });
  await check('toolsAuto', async () => {
    const r = await generateText({ model, tools: { weather }, prompt: 'Say hello.', maxOutputTokens: 64 });
    return { text: r.text, toolCalls: r.toolCalls.length, finishReason: r.finishReason };
  });
  await check('streamText', async () => {
    const r = streamText({ model, prompt: 'Count to three.', maxOutputTokens: 16 });
    let deltas = 0, text = '';
    for await (const d of r.textStream) { deltas++; text += d; }
    return { text, deltas, usage: await r.usage };
  });
}
await check('decision', async () => {
  const body = vision
    ? { input: [{ role: 'user', content: [{ type: 'text', text: 'Is this image mostly dark or mostly light?' }, { type: 'image_url', image_url: { url: grid() } }] }], options: ['dark', 'light'] }
    : { input: 'A robot faces a wall to its north and an open corridor to its east. Where should it move?', options: ['north', 'east', 'south', 'west'], explain: true };
  const res = await fetch(`${baseURL}/decisions`, { method: 'POST', headers: { Authorization: `Bearer ${apiKey}`, 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const d = await res.json();
  const Decision = z.object({ object: z.literal('decision'), decision: z.enum(body.options), options: z.array(z.string()), latent0: z.object({ verified: z.literal(true) }) });
  Decision.parse(d);
  return { decision: d.decision, reason: d.reason };
});
if (vision) {
  await check('imageText', async () => {
    const r = await generateText({ model, maxOutputTokens: 24, messages: [{ role: 'user', content: [{ type: 'text', text: 'Describe this image briefly.' }, { type: 'image', image: grid(), mediaType: 'image/png' }] }] });
    if (!r.text) throw new Error('empty answer');
    return { text: r.text };
  });
  await check('imageObject', async () => {
    const { object } = await generateObject({ model, schema: z.object({ shapes: z.boolean(), main_color: z.enum(['black', 'white', 'gray', 'other']) }), maxOutputTokens: 48, messages: [{ role: 'user', content: [{ type: 'text', text: 'Describe the image.' }, { type: 'image', image: grid(), mediaType: 'image/png' }] }] });
    return { object };
  });
}
report.ok = Object.values(report.checks).every((c) => c.ok);
console.log(JSON.stringify(report, null, 1));
process.exit(report.ok ? 0 : 1);

// A synthetic 64x64 black/white checkerboard PNG (no real-world data), as a data URL.
function grid() {
  const w = 64, h = 64, raw = Buffer.alloc((w * 3 + 1) * h);
  for (let y = 0; y < h; y++) {
    raw[y * (w * 3 + 1)] = 0;
    for (let x = 0; x < w; x++) {
      const v = ((x >> 3) + (y >> 3)) % 2 ? 255 : 0;
      raw.fill(v, y * (w * 3 + 1) + 1 + x * 3, y * (w * 3 + 1) + 4 + x * 3);
    }
  }
  const crc = (b) => { let c, t = []; for (let n = 0; n < 256; n++) { c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; } let r = 0xffffffff; for (const x of b) r = t[(r ^ x) & 255] ^ (r >>> 8); return (r ^ 0xffffffff) >>> 0; };
  const chunk = (type, data) => { const l = Buffer.alloc(4); l.writeUInt32BE(data.length); const td = Buffer.concat([Buffer.from(type), data]); const c = Buffer.alloc(4); c.writeUInt32BE(crc(td)); return Buffer.concat([l, td, c]); };
  const ihdr = Buffer.alloc(13); ihdr.writeUInt32BE(w, 0); ihdr.writeUInt32BE(h, 4); ihdr[8] = 8; ihdr[9] = 2;
  const png = Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr), chunk('IDAT', zlib.deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]);
  return 'data:image/png;base64,' + png.toString('base64');
}

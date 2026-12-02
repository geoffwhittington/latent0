// Latent0 lab runner: executes a research task file against running `latent0 serve` endpoints
// and compares every answer with the plaintext reference (`latent0 reference`).
//
//   node tests/lab/run.mjs <task.json> <out-dir>
//
// Env: LAB_ENDPOINTS = JSON {"<model id>": "http://127.0.0.1:<port>/v1"}, LAB_KEY (serve API
// key), LAB_LATENT0 (path to the latent0 binary, for the plaintext reference),
// LAB_REGISTRY_DIR. Started by scripts/lab.sh, which also brings the stack up and down.
// Writes <out-dir>/report.json and <out-dir>/report.md. Exit 1 when an expectation fails.
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { execFileSync } from 'node:child_process';
import http from 'node:http';

const [taskPath, outDir] = process.argv.slice(2);
const task = JSON.parse(fs.readFileSync(taskPath, 'utf8'));
const endpoints = JSON.parse(process.env.LAB_ENDPOINTS || '{}');
const key = process.env.LAB_KEY;
const bin = process.env.LAB_LATENT0 || 'latent0';
const defaults = { repeat: 1, compare_plaintext: true, max_tokens: 64, ...(task.defaults || {}) };
const testsCatalog = fs.existsSync('tests.json') ? JSON.parse(fs.readFileSync('tests.json', 'utf8')).tests : [];
fs.mkdirSync(outDir, { recursive: true });

const median = (xs) => { const s = [...xs].sort((a, b) => a - b); return s.length ? s[Math.floor((s.length - 1) / 2)] : null; };
const p90 = (xs) => { const s = [...xs].sort((a, b) => a - b); return s.length ? s[Math.min(s.length - 1, Math.ceil(0.9 * s.length) - 1)] : null; };

// synthetic images only (no real-world data)
function syntheticImage(kind) {
  const w = 64, h = 64, raw = Buffer.alloc((w * 3 + 1) * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let rgb;
      if (kind === 'checkerboard') { const v = ((x >> 3) + (y >> 3)) % 2 ? 255 : 0; rgb = [v, v, v]; }
      else if (kind === 'red') rgb = [220, 20, 20];
      else if (kind === 'gradient') rgb = [x * 4, y * 4, 128];
      else if (kind === 'circle') { const d = (x - 32) ** 2 + (y - 32) ** 2; rgb = d < 400 ? [20, 20, 220] : [255, 255, 255]; }
      else throw new Error(`unknown synthetic image ${kind} (checkerboard, red, gradient, circle)`);
      raw.set(rgb, y * (w * 3 + 1) + 1 + x * 3);
    }
  }
  const crcT = []; for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; crcT[n] = c >>> 0; }
  const crc = (b) => { let r = 0xffffffff; for (const x of b) r = crcT[(r ^ x) & 255] ^ (r >>> 8); return (r ^ 0xffffffff) >>> 0; };
  const chunk = (type, data) => { const l = Buffer.alloc(4); l.writeUInt32BE(data.length); const td = Buffer.concat([Buffer.from(type), data]); const c = Buffer.alloc(4); c.writeUInt32BE(crc(td)); return Buffer.concat([l, td, c]); };
  const ihdr = Buffer.alloc(13); ihdr.writeUInt32BE(w, 0); ihdr.writeUInt32BE(h, 4); ihdr[8] = 8; ihdr[9] = 2;
  return 'data:image/png;base64,' + Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr), chunk('IDAT', zlib.deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]).toString('base64');
}

// `latent0 do` on a synthetic project: write the fixture, run the agent, then the check command
// (exit 0 = the task was really done, whatever the agent claimed)
function runAgent(c, workdir) {
  fs.rmSync(workdir, { recursive: true, force: true });
  for (const [f, text] of Object.entries(c.fixture || {})) {
    const p = path.join(workdir, f);
    if (!p.startsWith(workdir + path.sep)) throw new Error(`fixture path ${f} leaves the work dir`);
    fs.mkdirSync(path.dirname(p), { recursive: true });
    fs.writeFileSync(p, text);
  }
  const env = { ...process.env, ...JSON.parse(process.env.LAB_CLI_ENV || '{}') };
  const args = ['do', c.task, '--model', c.model, '--max-steps', String(c.max_steps ?? 12), '--non-interactive', ...(c.flags || ['--yes'])];
  const t0 = performance.now();
  let out = '', ok = true;
  try { out = execFileSync(bin, args, { cwd: workdir, env, timeout: (c.timeout_s ?? 1800) * 1000, stdio: ['ignore', 'pipe', 'pipe'] }).toString(); }
  catch (e) { ok = false; out = String(e.stdout || '') + String(e.stderr || e.message); }
  const wall_ms = performance.now() - t0;
  let checkOk = null, checkOut = '';
  if (c.check) {
    // the agent must not pass by editing the test: restore the protected files first
    for (const f of c.check_files || []) fs.writeFileSync(path.join(workdir, f), c.fixture[f]);
    try { checkOut = execFileSync('sh', ['-c', c.check], { cwd: workdir, timeout: 120000 }).toString(); checkOk = true; }
    catch (e) { checkOk = false; checkOut = String(e.stdout || '') + String(e.stderr || ''); }
  }
  const claimed = /✓ Task complete/.test(out);
  return { wall_ms, agent_exit_ok: ok, claimed_done: claimed, check_passed: checkOk, steps: (out.match(/\((\d+) steps\)/) || [])[1] ?? null, transcript: out.slice(-1500), check_output: checkOut.slice(-500) };
}

// a case -> {endpoint path, request body}
function build(c) {
  if (c.kind === 'tests.json') {
    const t = testsCatalog.find((x) => x.id === c.test);
    if (!t) throw new Error(`tests.json has no test ${c.test}`);
    if (t.modality !== 'text') throw new Error(`tests.json test ${c.test} is ${t.modality}: not runnable on this stack yet`);
    c = { ...c, kind: 'chat', prompt: t.inputs.prompt, messages: t.inputs.messages, max_tokens: t.generation.max_tokens, expect: { receipts_rejected: t.assertions.rejected_receipts, identical_to_plaintext: t.assertions.match_plaintext, ...(c.expect || {}) } };
  }
  if (c.kind === 'decision') {
    const body = { input: c.input, options: c.options, explain: !!c.explain, instructions: c.instructions, max_tokens: c.max_tokens };
    if (c.image) body.image = c.image.startsWith('synthetic:') ? syntheticImage(c.image.slice(10)) : c.image;
    return { c, path: '/decisions', body, ref: { decision: { input: c.input, options: c.options, explain: !!c.explain, instructions: c.instructions, max_tokens: c.max_tokens } } };
  }
  let messages = c.messages || [{ role: 'user', content: c.prompt }];
  if (c.image) {
    const url = c.image.startsWith('synthetic:') ? syntheticImage(c.image.slice(10)) : c.image;
    messages = messages.map((m, i) => (i === messages.findIndex((x) => x.role === 'user') ? { ...m, content: [{ type: 'text', text: typeof m.content === 'string' ? m.content : '' }, { type: 'image_url', image_url: { url } }] } : m));
  }
  const body = { messages, max_tokens: c.max_tokens ?? defaults.max_tokens, stream: !!c.stream };
  for (const k of ['response_format', 'tools', 'tool_choice']) if (c[k] !== undefined) body[k] = c[k];
  if (c.stream) body.stream_options = { include_usage: true };
  return { c, path: '/chat/completions', body, ref: c.image ? null : { chat: { ...body, stream: false } } };
}

// node:http without timeouts: big swapped models can take many minutes before the first byte
// (fetch/undici gives up after 300 s without response headers)
function post(url, body) {
  return new Promise((resolve, reject) => {
    const u = new URL(url);
    const data = JSON.stringify(body);
    const req = http.request({ hostname: u.hostname, port: u.port, path: u.pathname, method: 'POST', timeout: 0, headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(data) } }, (res) => {
      resolve({ ok: res.statusCode >= 200 && res.statusCode < 300, status: res.statusCode, body: res, json: () => new Promise((ok, bad) => { let t = ''; res.setEncoding('utf8'); res.on('data', (c) => (t += c)); res.on('end', () => { try { ok(JSON.parse(t)); } catch (e) { bad(new Error(`bad JSON: ${t.slice(0, 200)}`)); } }); }), text: () => new Promise((ok) => { let t = ''; res.setEncoding('utf8'); res.on('data', (c) => (t += c)); res.on('end', () => ok(t)); }) });
    });
    req.on('error', reject);
    req.write(data);
    req.end();
  });
}

async function call(base, p, body) {
  const t0 = performance.now();
  const res = await post(base + p, body);
  if (!body.stream) {
    const j = await res.json();
    if (!res.ok) throw new Error(`HTTP ${res.status}: ${JSON.stringify(j.error || j)}`);
    return { json: j, wall_ms: performance.now() - t0, first_ms: null };
  }
  if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  let first = null, text = '', usage = null, finish = null, toolCalls = null, l0 = null;
  const dec = new TextDecoder();
  let buf = '';
  for await (const chunk of res.body) {
    buf += dec.decode(chunk, { stream: true });
    let i;
    while ((i = buf.indexOf('\n\n')) >= 0) {
      const ev = buf.slice(0, i); buf = buf.slice(i + 2);
      if (!ev.startsWith('data: ')) continue;
      const data = ev.slice(6);
      if (data === '[DONE]') continue;
      const j = JSON.parse(data);
      if (j.error) throw new Error(JSON.stringify(j.error));
      const d = j.choices?.[0]?.delta;
      if (d?.content) { if (first === null) first = performance.now() - t0; text += d.content; }
      if (d?.tool_calls) toolCalls = d.tool_calls;
      if (j.choices?.[0]?.finish_reason) finish = j.choices[0].finish_reason;
      if (j.usage) { usage = j.usage; l0 = j.latent0; }
    }
  }
  return { json: { choices: [{ message: { content: toolCalls ? null : text, tool_calls: toolCalls }, finish_reason: finish }], usage, latent0: l0 }, wall_ms: performance.now() - t0, first_ms: first };
}

const answerOf = (path, j) => path === '/decisions' ? JSON.stringify({ decision: j.decision, reason: j.reason }) : JSON.stringify(j.choices?.[0]?.message?.tool_calls ? j.choices[0].message.tool_calls.map((t) => ({ name: t.function.name, arguments: t.function.arguments })) : j.choices?.[0]?.message?.content);
const refAnswer = (path, r) => path === '/decisions' ? JSON.stringify({ decision: r.decision, reason: JSON.parse(r.text || '{}').reason }) : JSON.stringify(r.message?.tool_calls ? r.message.tool_calls.map((t) => ({ name: t.function.name, arguments: t.function.arguments })) : r.message?.content);

const report = { task: task.name, goal: task.goal, started: new Date().toISOString(), stack: task.stack, cases: [] };
let failures = 0;
for (const raw of task.cases) {
  const c0 = { ...raw, model: raw.model || task.models?.[0] };
  const entry = { id: c0.id, kind: c0.kind, model: c0.model, runs: [], checks: {} };
  try {
    if (c0.kind === 'do') {
      const repeat = c0.repeat ?? defaults.repeat;
      for (let r = 0; r < repeat; r++) entry.runs.push(runAgent(c0, path.join(path.resolve(outDir), 'work', `${c0.id}-${r}`)));
      entry.wall_ms = { median: Math.round(median(entry.runs.map((x) => x.wall_ms))), p90: Math.round(p90(entry.runs.map((x) => x.wall_ms))) };
      entry.success_rate = entry.runs.filter((x) => x.check_passed).length / entry.runs.length;
      entry.false_claims = entry.runs.filter((x) => x.claimed_done && x.check_passed === false).length;
      const e = c0.expect || {};
      if (e.min_success_rate !== undefined) { const ok = entry.success_rate >= e.min_success_rate; entry.checks.min_success_rate = { ok, detail: entry.success_rate }; if (!ok) failures++; }
      for (const x of entry.runs) x.answer = `${x.check_passed ? 'PASS' : 'FAIL'} (claimed ${x.claimed_done ? 'done' : 'not done'}, ${x.steps ?? '?'} steps)`;
      report.cases.push(entry);
      process.stderr.write(`${Object.values(entry.checks).every((x) => x.ok) ? 'ok   ' : 'FAIL '} ${entry.id} success ${entry.success_rate}\n`);
      continue;
    }
    const { c, path: p, body, ref } = build(c0);
    const base = endpoints[c.model];
    if (!base) throw new Error(`no endpoint for model ${c.model} (list it in the task's "models")`);
    const repeat = c.repeat ?? defaults.repeat;
    for (let r = 0; r < repeat; r++) {
      const out = await call(base, p, body);
      const j = out.json;
      const completion = j.usage?.completion_tokens ?? null;
      entry.runs.push({ wall_ms: Math.round(out.wall_ms), first_delta_ms: out.first_ms && Math.round(out.first_ms), completion_tokens: completion, tok_per_s: completion && out.wall_ms ? +(completion / (out.wall_ms / 1000)).toFixed(2) : null, finish: j.choices?.[0]?.finish_reason, answer: answerOf(p, j), latent0: j.latent0 });
    }
    const answers = entry.runs.map((x) => x.answer);
    entry.deterministic = answers.every((a) => a === answers[0]);
    entry.wall_ms = { median: median(entry.runs.map((x) => x.wall_ms)), p90: p90(entry.runs.map((x) => x.wall_ms)) };
    entry.receipts_rejected = entry.runs.reduce((s, x) => s + (x.latent0?.receipts_rejected || 0), 0);
    entry.receipts_verified = entry.runs.reduce((s, x) => s + (x.latent0?.receipts_verified || 0), 0);
    if ((c.compare_plaintext ?? defaults.compare_plaintext) && ref) {
      const r = JSON.parse(execFileSync(bin, ['reference'], { input: JSON.stringify({ model: c.model, ...ref }), env: { ...process.env, LATENT0_REGISTRY_DIR: process.env.LAB_REGISTRY_DIR || process.env.LATENT0_REGISTRY_DIR } }).toString());
      entry.plaintext = refAnswer(p, r);
      entry.identical_to_plaintext = answers.every((a) => a === entry.plaintext);
    }
    const e = c.expect || {};
    const chk = (name, ok, detail) => { entry.checks[name] = { ok, detail }; if (!ok) failures++; };
    if (e.identical_to_plaintext !== undefined && entry.identical_to_plaintext !== undefined) chk('identical_to_plaintext', entry.identical_to_plaintext === e.identical_to_plaintext, entry.plaintext);
    if (e.receipts_rejected !== undefined) chk('receipts_rejected', entry.receipts_rejected === e.receipts_rejected, entry.receipts_rejected);
    if (e.contains !== undefined) chk('contains', answers.every((a) => (a || '').toLowerCase().includes(String(e.contains).toLowerCase())), e.contains);
    if (e.decision !== undefined) chk('decision', answers.every((a) => JSON.parse(a).decision === e.decision), e.decision);
    if (e.tool !== undefined) chk('tool', answers.every((a) => (JSON.parse(a) || [])[0]?.name === e.tool), e.tool);
    if (e.max_wall_s !== undefined) chk('max_wall_s', entry.wall_ms.median / 1000 <= e.max_wall_s, entry.wall_ms.median / 1000);
    if (e.deterministic !== undefined) chk('deterministic', entry.deterministic === e.deterministic, entry.deterministic);
  } catch (err) {
    entry.error = String(err?.message || err).slice(0, 800);
    failures++;
  }
  report.cases.push(entry);
  process.stderr.write(`${entry.error ? 'ERROR' : Object.values(entry.checks).every((x) => x.ok) ? 'ok   ' : 'FAIL '} ${entry.id}${entry.wall_ms ? ` ${entry.wall_ms.median} ms` : ''}${entry.error ? ` ${entry.error}` : ''}\n`);
}
report.finished = new Date().toISOString();
report.failures = failures;
fs.writeFileSync(path.join(outDir, 'report.json'), JSON.stringify(report, null, 1));
let md = `# Lab report: ${task.name}\n\n${task.goal || ''}\n\nStarted ${report.started}, finished ${report.finished}. Stack: \`${JSON.stringify(task.stack || {})}\`. Failures: **${failures}**.\n\n`;
md += '| case | model | kind | runs | median ms | p90 ms | tok/s | identical to plaintext | receipts verified / rejected | checks | answer |\n|---|---|---|---|---|---|---|---|---|---|---|\n';
for (const e of report.cases) {
  const tps = median(e.runs.map((x) => x.tok_per_s).filter((x) => x != null));
  const checks = e.error ? `ERROR: ${e.error.replace(/\|/g, '/')}` : Object.entries(e.checks).map(([k, v]) => `${v.ok ? '✓' : '✗'} ${k}`).join(', ') || '-';
  md += `| ${e.id} | ${(e.model || '').split('/').pop()} | ${e.kind} | ${e.runs.length} | ${e.wall_ms?.median ?? '-'} | ${e.wall_ms?.p90 ?? '-'} | ${tps ?? '-'} | ${e.identical_to_plaintext ?? 'n/a'} | ${e.receipts_verified ?? '-'} / ${e.receipts_rejected ?? '-'} | ${checks} | ${(e.runs[0]?.answer || '').slice(0, 80).replace(/\|/g, '/').replace(/\n/g, ' ')} |\n`;
}
fs.writeFileSync(path.join(outDir, 'report.md'), md);
console.log(path.join(outDir, 'report.md'));
process.exit(failures ? 1 : 0);

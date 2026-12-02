import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';
import { appendFileSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { performance } from 'node:perf_hooks';
import OpenAI from 'openai';

const apiUrl = (process.env.LATENT0_API_URL ?? 'http://127.0.0.1:8788').replace(/\/$/, '');
const apiKey = process.env.LATENT0_API_KEY;
const workerCount = Number.parseInt(process.env.LATENT0_BENCHMARK_WORKERS ?? '0', 10);
const samplePath = process.env.LATENT0_BENCHMARK_SAMPLES
  ? resolve(process.env.LATENT0_BENCHMARK_SAMPLES)
  : fileURLToPath(new URL('./benchmark-samples.json', import.meta.url));
assert.ok(apiKey, 'LATENT0_API_KEY must be set to an account API token');
const sampleSet = JSON.parse(readFileSync(samplePath, 'utf8'));
assert.equal(sampleSet.version, 1);
const client = new OpenAI({ apiKey, baseURL: `${apiUrl}/v1`, maxRetries: 0 });
const taskIds = new Set();

function normalizeTaskId(value) {
  const compact = value?.replace(/^chatcmpl-/, '').replaceAll('-', '').toLowerCase();
  if (!/^[0-9a-f]{32}$/.test(compact ?? '')) return null;
  return `${compact.slice(0, 8)}-${compact.slice(8, 12)}-${compact.slice(12, 16)}-${compact.slice(16, 20)}-${compact.slice(20)}`;
}

function recordTaskId(value) {
  const id = normalizeTaskId(value);
  if (!id || taskIds.has(id)) return;
  taskIds.add(id);
  if (process.env.LATENT0_BENCHMARK_TASK_IDS_FILE) {
    appendFileSync(process.env.LATENT0_BENCHMARK_TASK_IDS_FILE, `${id}\n`, { mode: 0o600 });
  }
}

async function measureRequest(sample) {
  const started = performance.now();
  let firstDeltaMs = null;
  let output = '';
  let completionTokens = null;
  let promptTokens = null;
  let verified = false;
  let finishReason = null;
  let taskId = null;
  try {
    const stream = await client.chat.completions.create({
      model: sampleSet.model,
      messages: [{ role: 'user', content: sample.prompt }],
      max_tokens: sample.max_tokens,
      stream: true,
    });
    for await (const chunk of stream) {
      recordTaskId(chunk.id);
      const delta = chunk.choices[0]?.delta?.content;
      if (delta) {
        if (firstDeltaMs === null) firstDeltaMs = performance.now() - started;
        output += delta;
      }
      if (chunk.usage) {
        completionTokens = chunk.usage.completion_tokens;
        promptTokens = chunk.usage.prompt_tokens;
      }
      if (chunk.latent0?.verified) {
        verified = true;
        taskId = normalizeTaskId(chunk.latent0.task_id);
        recordTaskId(taskId);
      }
      if (chunk.choices[0]?.finish_reason) finishReason = chunk.choices[0].finish_reason;
    }
    const elapsedMs = performance.now() - started;
    return {
      elapsed_s: Number((elapsedMs / 1000).toFixed(2)),
      first_delta_s: firstDeltaMs === null ? null : Number((firstDeltaMs / 1000).toFixed(2)),
      completion_tokens: completionTokens,
      prompt_tokens: promptTokens,
      completion_tokens_per_end_to_end_second: completionTokens === null
        ? null
        : Number((completionTokens * 1000 / elapsedMs).toFixed(3)),
      verified,
      finish_reason: finishReason,
      output_preview: output.slice(0, 160),
      // full-output identity across runs (synthetic prompts only)
      output_chars: output.length,
      output_sha256: createHash('sha256').update(output).digest('hex'),
      task_id: taskId,
    };
  } catch (error) {
    const match = String(error?.message ?? error).match(/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/i);
    recordTaskId(match?.[0]);
    return {
      elapsed_s: Number(((performance.now() - started) / 1000).toFixed(2)),
      error: String(error?.message ?? error),
      task_id: match?.[0] ?? null,
      verified: false,
    };
  }
}

const runStarted = new Date().toISOString();
const report = {
  schema_version: 1,
  run_started_at: runStarted,
  api_url: apiUrl,
  model: sampleSet.model,
  worker_count: Number.isFinite(workerCount) ? workerCount : 0,
  cases: [],
  task_ids: [],
};
let failures = 0;
for (const sample of sampleSet.cases) {
  const started = performance.now();
  const requests = await Promise.all(
    Array.from({ length: sample.requests }, () => measureRequest(sample)),
  );
  const wallMs = performance.now() - started;
  const completionTokens = requests.reduce((sum, result) => sum + (result.completion_tokens ?? 0), 0);
  const result = {
    name: sample.name,
    request_count: sample.requests,
    max_tokens: sample.max_tokens,
    prompt_chars: sample.prompt.length,
    batch_wall_s: Number((wallMs / 1000).toFixed(2)),
    aggregate_completion_tokens: completionTokens,
    aggregate_completion_tokens_per_wall_second: Number((completionTokens * 1000 / wallMs).toFixed(3)),
    measurements: requests,
  };
  failures += requests.filter((request) => request.error || !request.verified).length;
  report.cases.push(result);
  console.log(JSON.stringify({case: sample.name, batch_wall_s: result.batch_wall_s, requests: result.measurements.map((r) => ({elapsed_s: r.elapsed_s, first_delta_s: r.first_delta_s, completion_tokens: r.completion_tokens, verified: r.verified, error: r.error}))}));
}
report.task_ids = [...taskIds];
if (process.env.LATENT0_BENCHMARK_OUTPUT) {
  writeFileSync(resolve(process.env.LATENT0_BENCHMARK_OUTPUT), `${JSON.stringify(report, null, 2)}\n`, { mode: 0o600 });
}
console.log(JSON.stringify(report, null, 2));
if (failures > 0) process.exitCode = 1;

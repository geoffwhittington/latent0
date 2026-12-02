import assert from 'node:assert/strict';
import { appendFileSync } from 'node:fs';
import OpenAI from 'openai';
import { generateText, streamText } from 'ai';
import { createOpenAI } from '@ai-sdk/openai';

const apiUrl = (process.env.LATENT0_API_URL ?? 'http://127.0.0.1:8788').replace(/\/$/, '');
const apiKey = process.env.LATENT0_API_KEY;
const model = process.env.LATENT0_MODEL ?? 'HuggingFaceTB/SmolLM2-135M-Instruct';
assert.ok(apiKey, 'LATENT0_API_KEY must be set to an account API token');
const taskIds = new Set();
function recordTaskId(value) {
  if (!value) return;
  const id = value.replace(/^chatcmpl-/, '').replaceAll('-', '').toLowerCase();
  assert.match(id, /^[0-9a-f]{32}$/);
  taskIds.add(id);
  if (process.env.LATENT0_E2E_TASK_IDS_FILE) {
    appendFileSync(process.env.LATENT0_E2E_TASK_IDS_FILE, `${id}\n`, { mode: 0o600 });
  }
}

const openai = new OpenAI({ apiKey, baseURL: `${apiUrl}/v1`, maxRetries: 0 });
const modelList = await openai.models.list();
assert.ok(modelList.data.some((entry) => entry.id === model), 'model missing from OpenAI SDK list');

const openaiCompletion = await openai.chat.completions.create({
  model,
  messages: [{ role: 'user', content: 'The capital of Finland is' }],
  max_tokens: 1,
});
assert.equal(openaiCompletion.object, 'chat.completion');
assert.equal(openaiCompletion.choices.length, 1);
assert.ok(openaiCompletion.choices[0].message.content?.length > 0);
assert.ok(openaiCompletion.usage.completion_tokens >= 1);
assert.equal(openaiCompletion.latent0?.verified, true);
assert.ok(openaiCompletion.latent0?.task_id);
recordTaskId(openaiCompletion.latent0.task_id);

const ai = createOpenAI({ apiKey, baseURL: `${apiUrl}/v1`, maxRetries: 0 });
const aiResult = await generateText({
  // AI SDK's default OpenAI model targets /responses; this server exposes chat completions.
  model: ai.chat(model),
  prompt: 'The capital of Finland is',
  maxOutputTokens: 1,
});
assert.ok(aiResult.text.length > 0);
assert.ok((aiResult.usage.outputTokens ?? 0) >= 1);
assert.equal(aiResult.finishReason, 'length');
recordTaskId(aiResult.response.id);

const openaiStream = await openai.chat.completions.create({
  model,
  messages: [{ role: 'user', content: 'The capital of Finland is' }],
  max_tokens: 1,
  stream: true,
});
let openaiStreamText = '';
let openaiStreamVerified = false;
for await (const chunk of openaiStream) {
  recordTaskId(chunk.id);
  openaiStreamText += chunk.choices[0]?.delta?.content ?? '';
  openaiStreamVerified ||= chunk.latent0?.verified === true;
}
assert.ok(openaiStreamText.length > 0);
assert.ok(openaiStreamVerified, 'stream completion omitted the verified marker');

const aiStream = streamText({
  model: ai.chat(model),
  prompt: 'The capital of Finland is',
  maxOutputTokens: 1,
});
let aiStreamText = '';
for await (const chunk of aiStream.textStream) aiStreamText += chunk;
assert.ok(aiStreamText.length > 0);
assert.equal(await aiStream.finishReason, 'length');
const aiStreamResponse = await aiStream.response;
recordTaskId(aiStreamResponse.id);

console.log(JSON.stringify({
  api_url: apiUrl,
  model,
  openai: {
    object: openaiCompletion.object,
    verified: openaiCompletion.latent0.verified,
    task_id: openaiCompletion.latent0.task_id,
    prompt_tokens: openaiCompletion.usage.prompt_tokens,
    completion_tokens: openaiCompletion.usage.completion_tokens,
  },
  ai_sdk: {
    finish_reason: aiResult.finishReason,
    output_tokens: aiResult.usage.outputTokens,
    response_id: aiResult.response.id,
  },
  streaming: {
    openai_text: openaiStreamText,
    verified: openaiStreamVerified,
    ai_sdk_text: aiStreamText,
    ai_sdk_finish_reason: await aiStream.finishReason,
  },
  task_ids: [...taskIds],
}, null, 2));

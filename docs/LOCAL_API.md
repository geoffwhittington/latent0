# The local private API (`latent0 serve`)

`latent0 serve [--bind 127.0.0.1:8790] [--model M]` runs the private client on this machine and exposes an
OpenAI-compatible HTTP API on loopback. Prompts and images never leave the machine in the clear: workers
receive secret shares only, and every reply is checked (Freivalds, signed receipts) before it is used.
Requests are paid with the signed-in account's credits.

Auth: `Authorization: Bearer <key>`, where the key is in `~/.config/latent0/serve.key` or `$LATENT0_LOCAL_API_KEY`.
Requests with an `Origin` header (browsers) or a non-loopback `Host` are refused.
Limits: 4 concurrent generations, 32 connections, 12 MiB bodies, 8 MiB images.

| route | what |
|---|---|
| `GET /v1/models` | the served model |
| `POST /v1/chat/completions` | OpenAI chat: `messages` (text, and `image_url` data-URL parts for VLMs), `max_tokens`/`max_completion_tokens`, `stream` (+`stream_options.include_usage`), `response_format` (`json_schema`, `json_object`), `tools` + `tool_choice` (`auto`, `required`, `{"type":"function","function":{"name":...}}`), assistant `tool_calls` / `tool` messages in the history |
| `POST /v1/decisions` | a typed decision: `schemas/decision.request.schema.json` → `schemas/decision.response.schema.json` |

## Typesafety

Structured output, tool arguments and decisions use JSON-Schema-constrained decoding on the client
(`crates/latent0-engine/src/constrain.rs`). At each step the client takes the best token that keeps the output a
valid prefix of a conforming value. It stops when the value is complete and re-validates the result before
releasing it. The answer therefore conforms to the schema, or the request fails (for example when `max_tokens`
is too small, though a closing mode finishes values within budget whenever it can).

Supported schema keywords: `type` (incl. unions), `properties`, `required`, `additionalProperties`, `items`,
`minItems`/`maxItems`, `enum`, `const`, `anyOf`/`oneOf`, `minLength`/`maxLength`, local `$ref`. Other keywords
(`pattern`, `format`, `minimum`, ...) are not enforced during decoding, so validate them in your code (zod
does).

Tested with the Vercel AI SDK 7 and zod (`tests/sdk-contract/typed.mjs`): `generateObject`, `streamObject`, tool
calls with typed inputs, `streamText`, decisions, and images with SmolVLM.

```ts
import { createOpenAI } from '@ai-sdk/openai';
import { generateText, tool } from 'ai';
import { z } from 'zod';
const latent0 = createOpenAI({ baseURL: 'http://127.0.0.1:8790/v1', apiKey: process.env.LATENT0_LOCAL_API_KEY });
const r = await generateText({
  model: latent0.chat('qwen2.5-1.5b'),
  tools: { weather: tool({ description: 'Weather', inputSchema: z.object({ city: z.string() }) }) },
  toolChoice: 'required',
  prompt: 'Weather in Oslo?',
});
r.toolCalls[0].input.city; // string, validated
```

## Decision models

`/v1/decisions` and `latent0 decide` return exactly one of the given options (an `enum` constraint), with
an optional reason generated first. With a vision-language model, the decision can depend on an image. Each
decision is one private, verified generation: the response's `latent0` field carries the job id and the counts
of verified and rejected receipts.

Not built yet: dedicated planning models (R7: a V-JEPA-style encoder and action-conditioned predictor, with
batched rollouts and decision receipts). The decision API is the interface they will plug into.

## Not supported

- Sampling (`temperature` > 0): decoding is greedy, so outputs are deterministic and comparable with plaintext.
- `n` > 1, logprobs, audio.
- Remote image URLs: send data URLs, because the client never fetches anything on your behalf.
- The hosted API (`services/api`) answers `response_format` and `tools` with 501 for now. In the hosted path
  the gateway sees the prompt anyway; the private, typed path is `latent0 serve`.

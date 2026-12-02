# Latent0 CLI User Guide

**Run AI. Do more. Contribute compute.**
One executable. A distributed AI network. Your terminal is all you need.

Run AI models without hosting them yourself. Give AI agents real tasks. Contribute your spare computing power and earn credits for verified work.

> **Status (2026-11-21, v0.2.0):** every command below works in one `latent0` executable (the private client and the contributor run in-process) and was tested end to end on a local test network: `run`, `chat`, `do`, `serve` (streaming, structured output, tool calls, images, decisions), `contribute`, tokens with account/inference/contribute permissions, device login, `usage`, `balance`. Small models make weak agents: use a larger model for `do`. Cross-host performance, the open-pool trust model (see `docs/CREDITS_AND_SDK.md`) and contributor rewards still require validation before production guarantees.

---

## Quick Taste (`latent0 — Terminal`)

```text
$ latent0 run "Explain distributed AI"
Distributed AI splits computation across...

$ latent0 do "Fix the failing tests"
Inspecting repository...
Running tests...
Applying fixes...
✓ Task complete

$ latent0 contribute --name "My GPU"
Connected to Latent0.
Contribution active.
```

---

## Three Commands. One Network.

### 1. `run` — AI inference without the infrastructure
Ask questions, generate code, process text, and access supported models directly from your terminal.

```bash
latent0 run "Explain Kubernetes networking"

# Choose a model when you need one:
latent0 run "Write a Python API" --model qwen2.5-7b
```

By default `run` and `chat` run the verified client on your own machine: it splits the model
into secret shares, so the workers that compute never see your prompt, and neither does the API
(it only schedules workers, settles credits and relays encrypted traffic). The first run downloads
a small client bundle. `--hosted` (or `LATENT0_LOCAL_INFERENCE=0`) uses the hosted API's client
instead: nothing to download, but the API sees the prompt. `LATENT0_LOCAL_FIRST=1` runs
a model that fits on your machine entirely there instead of on the network (nothing is sent and
nothing is charged).

Speculative decoding is on by default (`--draft auto`). A small draft runs next to the client (on
your machine, or on the API with `--hosted`) and proposes several tokens, and the workers check
all of them in one pass. Over a slow network this cuts most of the round trips. The answer is
always exactly what the model would produce without a draft. `--draft auto` uses, in order: the
model's native MTP layer, its paired draft model, a small self-draft, and otherwise zero-weight
prompt lookup. Locally, auto downloads a draft at most once and only if it is small (1.2 GB).
`--draft off` turns it off. On your machine, `--draft lookup` forces prompt lookup,
`--draft <model id>` downloads that draft once, and `--draft-k N` fixes how many tokens it
proposes (the default adapts to the measured network round time). `--stats` shows which draft
ran and how many of its tokens were accepted.

### 2. `chat` — Interactive chat with an agent
Start an interactive multi-turn chat session with an agent right in your terminal.

```bash
latent0 chat

# Pick a specific model or contribute while chatting:
latent0 chat --model qwen2.5-7b --contribute
```

### 3. `do` — Give AI a task, not just a prompt
An agent inspects the current directory, reasons through the task and uses tools: it lists, reads and searches
files freely, and **asks before** it writes a file or runs a command (`y`, `N`, or `a` = always for this run).
Every step is one private, verified generation (paid with credits like `run`), and each step is guaranteed to be
a well-formed tool call. Files outside the directory are off limits.

```bash
latent0 do "Fix the failing test in calc.py"

# Or start an interactive session:
latent0 do

# Pre-approve tools, cap the steps, choose a stronger model:
latent0 do "Add a README section" --allow-write --max-steps 20 --model qwen2.5-7b
latent0 do "Run the tests and fix failures" --yes            # write files and run commands without asking
latent0 do "Review this repository" --non-interactive         # CI: never asks; writes and commands are denied
```

The agent reports what the model concludes. Small models can claim success without doing the work, so check the
result (and prefer larger models for real tasks).

### `decide` — A typed decision
The answer is always exactly one of your options (chosen under a schema on your machine); `--explain` adds a short
reason, and `--image` lets a vision model look at a picture first.

```bash
latent0 decide "The build failed on a missing dependency. Next step?" --options retry,add_dependency,escalate --explain
latent0 decide "Which way is free?" --options left,right --image maze.png --model smolvlm-256m --json
```

### 4. `serve` — Local OpenAI-compatible private endpoint
Expose a local OpenAI-compatible API (`http://127.0.0.1:8790/v1`) on your machine so any app or SDK can send requests while your prompts stay local and end-to-end encrypted.

```bash
latent0 serve
# Point OpenAI SDKs, Cursor, or local tools at http://127.0.0.1:8790/v1
```

The API key is in `~/.config/latent0/serve.key` (or `$LATENT0_LOCAL_API_KEY`). The endpoint speaks the OpenAI chat
API, and everything below runs privately on your machine's client:

- **Streaming:** `"stream": true` returns `chat.completion.chunk` events, then `[DONE]` (`stream_options.include_usage` adds usage).
- **Typed, structured output:** `response_format: {"type": "json_schema", ...}` (or `json_object`). The answer
  always conforms to the schema, because tokens are chosen under the schema on your machine. This works with the
  AI SDK's `generateObject` / `Output.object` and zod, and the OpenAI SDKs' `parse`.
- **Tool calls:** `tools` + `tool_choice` (auto, required, or one function). Calls come back as `tool_calls` with
  arguments that match the tool's parameters schema.
- **Images:** content parts with `image_url` data URLs (PNG/JPEG) for a vision-language model
  (`latent0 serve --model smolvlm-256m`). The image never leaves your machine.
- **Decisions:** `POST /v1/decisions` picks exactly one of your options:

```bash
curl -s http://127.0.0.1:8790/v1/decisions -H "Authorization: Bearer $(cat ~/.config/latent0/serve.key)" \
  -d '{"input": "The build failed on a missing dependency. Next step?", "options": ["retry", "add_dependency", "escalate"], "explain": true}'
# {"object":"decision","decision":"add_dependency","reason":"...","options":[...],"latent0":{"verified":true,...}}
```

```ts
import { createOpenAI } from '@ai-sdk/openai';
import { generateObject } from 'ai';
import { z } from 'zod';
const latent0 = createOpenAI({ baseURL: 'http://127.0.0.1:8790/v1', apiKey: process.env.LATENT0_LOCAL_API_KEY });
const { object } = await generateObject({
  model: latent0.chat('qwen2.5-7b'),
  schema: z.object({ city: z.string(), population_millions: z.number() }),
  prompt: 'Describe Helsinki.',
});
```

### 5. `contribute` — Put your spare compute to work
Connect a desktop, server, or GPU machine to the Latent0 network. No manual device registration, no separate worker application, and no manual cryptographic identity management.

```bash
latent0 contribute --name "Home GPU"

# Group multiple machines together:
latent0 contribute --name "Server 01" --group "EU Cluster"

# Or contribute without logging in:
latent0 contribute \
  --name "Server 01" \
  --token "$CONTRIBUTE_TOKEN"
```

Keep `latent0` up to date: the network can require a minimum contributor version. `contribute` says when a
newer release exists, and an outdated build is not given work until it is upgraded (`latent0 --version`).

---

## Pay With Credits, or With Compute

`latent0 run` uses your account's credits by default. Credits are reserved for the worst case
(all `--max-tokens` generated) before the prompt runs; afterwards you are charged for what was
actually generated and the rest is released. A failed session costs nothing.

No credits? Add `--contribute`. Latent0 starts a contributor in the same process, earns credits
for verified work it does for other users, and runs your prompt as soon as the balance is
enough. It keeps contributing until the command exits.

```text
$ latent0 run "Explain quantum computing" --contribute --max-wait 30m
Checking balance...
Available: 0 credits
Estimated cost: up to 9 credits
Insufficient credits.
✓ Connected to network as my-laptop-e9aaf11184
✓ Contribution active (1 session slot)
Starting contribution...
✓ Compute task completed: +2 credits (2/9)
✓ Compute task completed: +1 credits (3/9)
...
✓ Compute task completed: +2 credits (10/9)
Balance sufficient. Running prompt...
Running privately on 3 verified workers...

Quantum computing is a rapidly evolving field that ...

✓ Complete: charged 9 credits (0 released)
```

(Output from a local test network on 2026-11-20; amounts depend on the model and network.)

* Credits are earned only for **verified** work: the requesting client checks every reply
  (Freivalds checks and signed receipts) and only those replies are paid. Being online earns
  nothing.
* Contribution is not guaranteed to earn immediately: the network must have work for your
  machine. `--max-wait` bounds the wait; on timeout nothing is charged and the command exits
  with code 3.
* `latent0 balance` and `latent0 usage` show credits, earnings and sessions.
* `latent0 do` pays per step; with `--contribute` it earns while it works.

## Scoped Tokens

A token can carry any mix of three permissions:

| Permission | Allows |
|---|---|
| `account` | Manage the account: create, list and revoke tokens, approve device logins, workers, payout |
| `inference` | `run`, `chat`, `serve`, `balance`, `usage`, `models` |
| `contribute` | `contribute` (register workers, heartbeats, earn credits) |

```bash
latent0 token create --label ci --scope inference               # run/chat/serve/balance
latent0 token create --label k8s --scope contribute             # contribute only
latent0 token create --label dev --scope inference,contribute   # (or --scope both)
latent0 token create --label admin --scope account,inference    # any combination; --scope all
latent0 token list                                              # ids, labels, permissions
latent0 token revoke <token-id>
```

Your login token has all three. Treat an `account` token like your login: it can create any token and approve
device logins. Use tokens with `--token`, `LATENT0_API_TOKEN` (inference) or
`LATENT0_CONTRIBUTE_TOKEN` (contribution). Overrides apply to one command and never change the saved login.

## Use AI and Power the Network at the Same Time

Add `--contribute` to your inference commands. Latent0 starts a contributor alongside your session using your configured spare resources, and stops when your command finishes (unless a separate contributor is already running).

```bash
# Get an answer while contributing
latent0 run "Explain neural networks" \
  --contribute \
  --contribute-name "My Desktop"

# Run an agent while contributing
latent0 do "Refactor this project" \
  --contribute \
  --contribute-name "Development Mac"
```

---

## One Account. Every Machine.

Use your laptop, desktop, home server, or Kubernetes cluster. Give each contributor a recognizable name and see its activity under your account.

*Example contributor dashboard (illustrative names and hypothetical earnings; actual rewards depend on verified work and network policy):*

| Contributor | Hardware | Status | Credits Earned (illustrative) |
|---|---|---|---|
| **Home GPU** | RTX 3090 | Active | 1,240 |
| **Server 01** | 2× RTX A2000 | Active | 860 |
| **Development Mac** | Apple Silicon | Active | 320 |

Your contributor name is for tracking, not authentication. Latent0 automatically manages each installation's identity.

---

## Track Usage & Credits

Latent0 is designed around verified contributions—accounting for useful computation successfully completed rather than simply rewarding machines for being online.

```bash
# Review inference requests, token consumption, and contribution activity
latent0 usage

# Check available credits, pending rewards, and spending
latent0 balance
```

---

## Built for Automation (CI, Containers & Clusters)

Latent0 works in a local terminal, a CI pipeline, a container, or a cluster without interactive login when using scoped tokens.

### GitHub Actions (example workflow step)
*(`--non-interactive` never asks: file writes and commands are denied unless pre-approved with `--allow-write` / `--allow-run`.)*

```yaml
- name: AI code review
  env:
    LATENT0_API_TOKEN: ${{ secrets.LATENT0_API_TOKEN }}
  run: |
    latent0 do \
      "Review this PR for bugs and regressions" \
      --non-interactive
```

### Containers & Kubernetes
Provide `LATENT0_CONTRIBUTE_TOKEN` through your container secrets, run in the foreground, and let Docker or Kubernetes manage the process:

```bash
latent0 contribute --name "Cluster Node 01"
```

---

## Public Command Reference

`latent0 --help` prints this list; `latent0 guide <topic>` shows the matching part of this guide. Running `latent0` with no arguments starts the local standalone server, embedded dashboard, and local worker.

```text
latent0

RUNTIME
  serve        Start local coordinator, API gateway, embedded dashboard, registry & worker
  status       Show live runtime, pool, worker, and network status
  contribute   Share spare compute with a pool (--pool <slug>) or the public network (--public)

POOLS & MODELS
  pools        Manage personal, team, and community pools, routing policies & dry-runs
  models       List, register, inspect, enable, disable, or remove models

AI
  run          Run a prompt
  chat         Start an interactive chat session with an agent
  do           Give AI a task: an agent works in this directory with permitted tools
  decide       Pick one of several options (typed, verified)

ACCOUNT & ACTIVITY (configured via LATENT0_API_TOKEN and LATENT0_API_URL)
  whoami       Show the identity for the configured LATENT0_API_TOKEN
  token        Create, list and revoke scoped tokens
  usage        View usage and contributions
  balance      View credits

HELP
  guide        Read this guide in the terminal (latent0 guide <topic>)
```

---

## Authentication Modes

CLI authentication is strictly environment-variable driven — there is no interactive terminal login or stored CLI login session.

| Mode | Authentication |
|---|---|
| Local standalone | `latent0` or `latent0 serve` (loopback administrative interface; OpenAI `/v1` uses inference tokens) |
| Remote / CI / scripts | `LATENT0_API_TOKEN` and `LATENT0_API_URL` (or `--token` / `--api-url`) |
| Worker enrollment | Cryptographic identity + `--pool <slug>` or `--public` (no inference API token required) |
| Model registry | `LATENT0_REGISTRY_DIR` or `--registry-dir` |

Token overrides apply only to the current execution and are never printed in logs.

---

## The Technology Behind the Commands

- **Distributed inference:** Model computation can be partitioned across multiple contributors.
- **Verifiable computation:** Shamir secret sharing and Freivalds checks detect incorrect contributed work across independent operator trust domains.
- **Commodity hardware:** CPU and supported GPU resources can participate without requiring every contributor to host a complete model.
- **One executable:** A single `latent0` binary runs the local server, embedded dashboard, coordinator relay, registry server, API gateway, and worker runtime.

---

## Privacy: Local vs. Hosted API

- **Local standalone (`latent0 serve`):** Your prompts stay on your own machines and consume zero network credits.
- **External & public compute (opt-in):** Enabled only by explicit pool routing policy and protected by Shamir secret sharing + Freivalds verification across independent operators.

---

## Start with Latent0

```bash
# Start standalone local server, dashboard, registry & local worker
latent0

# Check live status
latent0 status

# List or register models into your registry directory
latent0 models list
latent0 models register HuggingFaceTB/SmolLM2-135M-Instruct

# Create a team or community pool
latent0 pools create "Research Lab" --slug research-lab --public-contributions

# Contribute spare compute (no inference token required)
latent0 contribute --pool research-lab
latent0 contribute --public
```

# Research tasks

How to hand Latent0 (or Claude working on this repo) a long research task that runs and is tested
**locally**, end to end, with one command.

## 1. Describe the task

Write `research/tasks/<name>.md` in plain words:

- **Question:** what you want to know.
- **Why:** what decision depends on it.
- **Measure and compare:** e.g. "identical output to plaintext", "tokens/s at 50 ms RTT vs loopback", "does the
  1.5B agent fix the bug?".
- **Constraints:** models, budget/time, local only.
- **Done when:** the result that ends the task.

A short paragraph is enough. Claude turns it into a runnable task file (step 2), runs it, iterates (code changes,
more cases, more models), and records the results in `results/lab/` and the PLAN log.

## 2. The runnable task file (`research/tasks/<name>.json`)

```json
{
  "name": "smoke",
  "goal": "What this run should show",
  "models": ["HuggingFaceTB/SmolLM2-135M-Instruct"],
  "stack": {"workers": 3, "mem_mib": 2048, "threads": 1, "sessions": 1, "rtt_ms": 0},
  "defaults": {"repeat": 1, "compare_plaintext": true, "max_tokens": 64},
  "cases": [
    {"id": "hello", "kind": "chat", "prompt": "Say hi.", "max_tokens": 8, "repeat": 2,
     "expect": {"identical_to_plaintext": true, "receipts_rejected": 0, "deterministic": true}},
    {"id": "object", "kind": "chat", "prompt": "Describe Helsinki.",
     "response_format": {"type": "json_schema", "json_schema": {"name": "city", "schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}},
    {"id": "tool", "kind": "chat", "prompt": "Weather in Oslo?", "tool_choice": "required",
     "tools": [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
     "expect": {"tool": "weather"}},
    {"id": "move", "kind": "decision", "input": "Wall to the north, corridor to the east. Move?", "options": ["north", "east"], "expect": {"decision": "east"}},
    {"id": "see", "kind": "chat", "model": "HuggingFaceTB/SmolVLM-256M-Instruct", "image": "synthetic:checkerboard", "prompt": "Describe the image."},
    {"id": "catalog", "kind": "tests.json", "test": "text-decode-4"}
  ]
}
```

| field | meaning |
|---|---|
| `env` | extra `LATENT0_*` environment for the whole run (e.g. `{"LATENT0_SS_UNFUSED": "1"}` for an unfused kernel) |
| `models` | Hugging Face ids. Each is registered on first use (signed local registry) and served by its own private endpoint. A case's `model` defaults to the first. |
| `stack` | `workers` (verified contributors), `mem_mib` per worker (split over its `sessions` slots), `cache_mib` (disk cache), `threads`, `sessions`, uneven fleets: `mem_mib_list` / `sessions_list` / `threads_list` (one entry per worker), `operators` (N: worker i belongs to operator i mod N, so a party can span several nodes), `shared_cache` (true: all nodes share one shard store on this host, one copy of the model on disk), `rtt_ms` (simulated client↔worker round trip; 0 = loopback), `serve_ready_s` (how long to wait for the private endpoint to prepare; default 3600) |
| `kind` | `chat` (any OpenAI chat body: `prompt` or `messages`, `response_format`, `tools`, `tool_choice`, `stream`), `decision` (`input`, `options`, `explain`), `tests.json` (a text test from the catalog by `test` id) |
| `do` kind | `fixture` (`{"path": "file text"}`), `task`, `check` (shell command; exit 0 = really done), `check_files` (restored from the fixture before the check, so the agent cannot pass by editing the test), `flags` (default `--yes`), `max_steps`. The report gives the success rate (checked, not claimed) and false "done" claims; `expect.min_success_rate` |
| `image` | `synthetic:checkerboard`, `synthetic:red`, `synthetic:gradient`, `synthetic:circle`, or a `data:` URL (vision models only; no plaintext comparison) |
| `repeat` | runs per case (timing statistics and determinism) |
| `expect` | `identical_to_plaintext`, `receipts_rejected`, `deterministic`, `contains`, `decision`, `tool`, `max_wall_s` |

Every case's answer is also generated in plaintext on this machine (`latent0 reference`: same prompt template,
same output constraint, no network). The report says whether the verified, secret-shared answer is identical.
The private tier uses quantised exact integer weights, so occasional divergences on near-ties are possible and are
reported, never hidden.

## 3. Run it

```bash
scripts/lab.sh research/tasks/smoke.json
# -> results/lab/smoke/<UTC time>/report.md (table) and report.json (every run, every answer, timings,
#    receipts verified/rejected, plaintext comparison), plus logs/ (stack, workers, serve)
LAB_KEEP=1 scripts/lab.sh research/tasks/smoke.json   # keep the stack up afterwards to poke at it
```

The script registers missing models, brings up PostgreSQL, Redis, the coordinator, the account API and the
verified workers (simulated WAN if `rtt_ms` is set), and grants the lab account credits. It serves each model,
runs the cases, writes the report, and tears everything down. It exits non-zero if any expectation fails, so a
task file doubles as a regression test.

Rules (AGENTS.md): local machine only, synthetic data only, measured numbers reported as measured (no
extrapolation), negative results reported.

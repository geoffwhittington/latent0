# `latent0 do` on the local stack (2026-11-21)

Task (synthetic project: `calc.py` with `add` returning `a - b`, plus `test_calc.py`):
"calc.py has a bug: add returns a - b. Fix it so add returns a + b, then run python3 test_calc.py."
Flags: `--yes --non-interactive --max-steps 8`, 3 verified workers. Every step is one private,
verified, JSON-Schema-constrained generation, so every step was a well-formed tool call.

| model | steps | result |
|---|---|---|
| SmolLM2-360M | 8 (limit) | repeated `run ./calc.py`; did not finish (mechanism OK, model too weak) |
| Qwen2.5-0.5B | 3 | ran the test twice, then called finish *without fixing* the file (false success; model too weak) |

Fixed along the way:
- The client wrote `.latent0-ledger`, `.latent0-workers` and `.latent0-registry` into the working directory.
  Its state now goes to the config dir, and `LATENT0_REGISTRY_DIR` is honoured on every session path.
- An exact repeat of the previous call is now pointed out to the model.

The agent reports what the model says (`finish`): small models can claim success falsely. Use a larger model for
real tasks (see the 1.5B run in the PLAN log once measured).

## Qwen2.5-1.5B (lab `research/tasks/agent-fix.json`, results/lab/agent-fix/20261121T151348Z)

| run | outcome (checked by running the test, test file restored first) | steps | wall |
|---|---|---|---|
| 1 | **PASS**: calc.py fixed to `a + b`, the agent ran the test and finished | 6 | 12.5 min |
| 2 | FAIL: killed at the lab's 30 min limit while still inspecting (listing the directory repeatedly) | - | 30 min |

Success rate 1/2. Each step is a full private verified generation of a 1.5B model on this 8-thread laptop:
about 1.5 to 2 min per step, of which about 60 s is the client building a Freivalds set for the session (next
optimisation: keep the consume-once set pool filled ahead of time). Run 2 being killed mid-session also exposed
that a dead client held its workers for the reservation's full hour. The workers now hold a short lease that the
client renews (`scripts/e2e-session-lease.sh`: freed 46 s after a SIGKILL with a 30 s lease, while a live 74 s
client kept its workers).

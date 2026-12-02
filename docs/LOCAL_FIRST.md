# Local-first private inference

Date: 2026-11-25. The only mode is maximum security: the trusted client is the user's own device; no trusted
hardware; the API computes nothing.

## Why
Private (secret-shared) inference costs 2 sequential client↔worker round trips per outsourced layer
(`docs/LATENCY_FLOOR.md`). On the user's device a layer costs milliseconds in plaintext (measured on this laptop:
Qwen2.5-1.5B 2.4 ms/layer, SmolLM2-135M ~0.3 ms/layer INT8), while 2 RTTs to a worker cost 40–80 ms from a home
connection. So every layer the device can hold should run on the device; only what does not fit goes to the
network. Nothing the device computes is ever shared with anyone.

## What is implemented
1. **Whole model local** (`daemon::run_local`, SDK `PrivateClient::generate_local`, used first by `run_prompt`):
   when the device holds the whole model (INT8 self-draft engine), the request runs entirely on the device: no
   workers, no credits, no API call. `LATENT0_LOCAL_FIRST=0` forces the network.
   Test `verified.rs::local_first_runs_the_whole_model_on_the_device`: 103 tok/s, output equal to the plaintext
   reference. CLI: 54 tokens in 0.97 s with no API reachable.
2. **Some layers local** (`full::LocalLayers`): the device holds the first K layers (memory budget) and runs them
   when cheaper than their worker rounds; the rest is secret-shared and Freivalds-verified as before.
   Measured (SmolLM2, workers 30 ms from the client, `results/latency_runs/D*.json`): 32-token request
   27.8 s → 2.15 s; decode 1.5 → 26 tok/s.

## Next
- INT8 local layers (4× more layers per GB than f32) and an INT8 local bundle in the registry, so devices do not
  download bf16 checkpoints.
- Large models (the network is required): early-exit draft from the device's local layers + the paired draft,
  tree speculation, workers chosen near the user (relay RTT), direct links.
- Research: a co-located MPC cluster (n=5, so any 2 colluding still learn nothing) evaluating nonlinearities among
  workers, so the user's internet RTT is paid once per pass instead of twice per layer.

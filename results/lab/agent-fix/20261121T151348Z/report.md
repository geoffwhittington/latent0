# Lab report: agent-fix

Can `latent0 do` with Qwen2.5-1.5B really fix a one-line bug (checked by running the test, not by the agent's claim)? 0.5B failed this (results/e2e_2026-11-21/do-agent.md).

Started 2026-11-21T15:13:56.940Z, finished 2026-11-21T15:57:26.524Z. Stack: `{"workers":3,"mem_mib":7168,"threads":2}`. Failures: **1**.

| case | model | kind | runs | median ms | p90 ms | tok/s | identical to plaintext | receipts verified / rejected | checks | answer |
|---|---|---|---|---|---|---|---|---|---|---|
| fix-add-1.5b | Qwen2.5-1.5B-Instruct | do | 2 | 748092 | 1800314 | - | n/a | - / - | - | PASS (claimed done, 6 steps) |
| decide-1.5b | Qwen2.5-1.5B-Instruct | decision | 0 | - | - | - | n/a | - / - | ERROR: HTTP 502: {"message":"no worker quorum for Qwen/Qwen2.5-1.5B-Instruct within 60s: API error 503: not enough independent workers are online for this model; try again or contribute","type":"api_error"} |  |

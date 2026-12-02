# Lab report: arch-qwen3-06b

Architecture step toward GLM 5.3: Qwen3 (explicit head_dim 128 != hidden/heads, per-head q/k RMSNorm before RoPE) on the verified tier, identical to plaintext.

Started 2026-11-21T21:46:54.731Z, finished 2026-11-21T21:48:26.015Z. Stack: `{"workers":3,"mem_mib":4096,"threads":1,"cache_mib":8192}`. Failures: **0**.

| case | model | kind | runs | median ms | p90 ms | tok/s | identical to plaintext | receipts verified / rejected | checks | answer |
|---|---|---|---|---|---|---|---|---|---|---|
| capital | Qwen3-0.6B | chat | 2 | 11318 | 21564 | 0.6 | true | 5037 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected, ✓ contains, ✓ deterministic | "<think>\n\n</think>\n\nThe capital of France is **Paris**." |
| object | Qwen3-0.6B | chat | 1 | 20287 | 20287 | 0.49 | true | 2079 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | "{\"capital\":false,\"city\":\"Helsinki\"}" |
| decision | Qwen3-0.6B | decision | 1 | 23067 | 23067 | 0.22 | true | 1209 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | {"decision":"east"} |

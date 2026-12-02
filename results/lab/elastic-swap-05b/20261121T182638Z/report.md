# Lab report: elastic-swap-05b

S8 CP5: nodes too small to hold the model in RAM (1 GiB) but with a 3 GiB disk cache. The planner places Qwen2.5-0.5B (1.67 GB kernel) in swap mode and the workers' LRU streams shards from disk every token. Outputs must be identical to plaintext; measure the cost.

Started 2026-11-21T18:27:00.515Z, finished 2026-11-21T18:27:35.231Z. Stack: `{"workers":3,"mem_mib":1024,"cache_mib":3072,"threads":2,"sessions":1}`. Failures: **0**.

| case | model | kind | runs | median ms | p90 ms | tok/s | identical to plaintext | receipts verified / rejected | checks | answer |
|---|---|---|---|---|---|---|---|---|---|---|
| text | Qwen2.5-0.5B-Instruct | chat | 2 | 3826 | 10110 | 0.59 | true | 2241 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected, ✓ deterministic | "Hello, how are you?" |
| decision | Qwen2.5-0.5B-Instruct | decision | 1 | 14282 | 14282 | 0.35 | true | 1041 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | {"decision":"north"} |

# Lab report: elastic-swap-many-15b

S8 CP7b: Qwen2.5-1.5B (5.6 GB kernel) on 12 nodes with 1 GiB RAM each (3 operators x 4 nodes): no operator has enough RAM even pooled, so the planner spreads each party over its nodes AND swaps from disk caches. Outputs identical to plaintext, 0 rejected receipts; measure the cost.

Started 2026-11-21T18:36:27.905Z, finished 2026-11-21T18:38:49.904Z. Stack: `{"workers":12,"operators":3,"mem_mib":1024,"cache_mib":4096,"threads":1,"sessions":1}`. Failures: **0**.

| case | model | kind | runs | median ms | p90 ms | tok/s | identical to plaintext | receipts verified / rejected | checks | answer |
|---|---|---|---|---|---|---|---|---|---|---|
| text | Qwen2.5-1.5B-Instruct | chat | 1 | 36610 | 36610 | 0.08 | true | 861 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | "Hello there!" |
| decision | Qwen2.5-1.5B-Instruct | decision | 1 | 88328 | 88328 | 0.06 | true | 1026 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | {"decision":"east"} |

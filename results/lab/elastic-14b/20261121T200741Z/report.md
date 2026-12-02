# Lab report: elastic-14b

Scale test: Qwen2.5-14B (unfused kernel ~28 GB) on the same 12 nodes with 1.5 GiB RAM each (3 operators x 4): ~6 GiB RAM per share for a 28 GB model, spread over nodes and swapped from the shared disk store. Slow is fine; it must run, verified, with correct answers. No plaintext reference (f32 14B ~ 59 GB).

Started 2026-11-21T20:11:59.418Z, finished 2026-11-21T20:28:07.825Z. Stack: `{"workers":12,"operators":3,"mem_mib":1536,"cache_mib":81920,"shared_cache":true,"threads":1,"sessions":1}`. Failures: **0**.

| case | model | kind | runs | median ms | p90 ms | tok/s | identical to plaintext | receipts verified / rejected | checks | answer |
|---|---|---|---|---|---|---|---|---|---|---|
| capital | Qwen2.5-14B-Instruct | chat | 1 | 309233 | 309233 | 0.01 | n/a | 1737 / 0 | ✓ receipts_rejected, ✓ contains | "Helsinki" |
| decision | Qwen2.5-14B-Instruct | decision | 1 | 659152 | 659152 | 0.01 | n/a | 3474 / 0 | ✓ receipts_rejected, ✓ decision | {"decision":"east"} |

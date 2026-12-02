# Lab report: elastic-14b

Scale test: Qwen2.5-14B (unfused kernel ~28 GB) on the same 12 nodes with 1.5 GiB RAM each (3 operators x 4): ~6 GiB RAM per share for a 28 GB model, spread over nodes and swapped from the shared disk store. Slow is fine; it must run, verified, with correct answers. No plaintext reference (f32 14B ~ 59 GB).

Started 2026-11-21T19:57:15.913Z, finished 2026-11-21T20:07:12.143Z. Stack: `{"workers":12,"operators":3,"mem_mib":1536,"cache_mib":81920,"shared_cache":true,"threads":1,"sessions":1}`. Failures: **1**.

| case | model | kind | runs | median ms | p90 ms | tok/s | identical to plaintext | receipts verified / rejected | checks | answer |
|---|---|---|---|---|---|---|---|---|---|---|
| capital | Qwen2.5-14B-Instruct | chat | 1 | 294546 | 294546 | 0.01 | n/a | 1737 / 0 | ✓ receipts_rejected, ✓ contains | "Helsinki" |
| decision | Qwen2.5-14B-Instruct | decision | 0 | - | - | - | n/a | - / - | ERROR: fetch failed |  |

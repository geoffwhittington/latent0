# Lab report: elastic-32b

Scale test: Qwen2.5-32B (unfused kernel ~64 GB) on the same 12 nodes with 1.5 GiB RAM each (3 operators x 4): ~6 GiB RAM per share for a 64 GB model, spread over nodes and swapped from the shared disk store. Slow is fine; it must run, verified, with correct answers.

Started 2026-11-21T20:57:07.834Z, finished 2026-11-21T21:36:03.590Z. Stack: `{"workers":12,"operators":3,"mem_mib":1536,"cache_mib":196608,"shared_cache":true,"threads":1,"sessions":1}`. Failures: **0**.

| case | model | kind | runs | median ms | p90 ms | tok/s | identical to plaintext | receipts verified / rejected | checks | answer |
|---|---|---|---|---|---|---|---|---|---|---|
| capital | Qwen2.5-32B-Instruct | chat | 1 | 732444 | 732444 | 0 | n/a | 2313 / 0 | ✓ receipts_rejected, ✓ contains | "Helsinki" |
| decision | Qwen2.5-32B-Instruct | decision | 1 | 1603294 | 1603294 | 0 | n/a | 5397 / 0 | ✓ receipts_rejected, ✓ decision | {"decision":"east"} |

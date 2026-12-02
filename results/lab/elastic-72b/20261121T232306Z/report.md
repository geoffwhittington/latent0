# Lab report: elastic-72b

Scale test: Qwen2.5-72B (unfused kernel ~145 GB) on the same 12 nodes with 1.5 GiB RAM each (3 operators x 4): ~6 GiB RAM per share for a 145 GB model, spread over nodes and swapped from the shared disk store. Slow is fine; it must run, verified, with a correct answer.

Started 2026-11-21T23:43:01.363Z, finished 2026-11-22T00:12:11.511Z. Stack: `{"workers":12,"operators":3,"mem_mib":1536,"cache_mib":409600,"shared_cache":true,"threads":1,"sessions":1}`. Failures: **0**.

| case | model | kind | runs | median ms | p90 ms | tok/s | identical to plaintext | receipts verified / rejected | checks | answer |
|---|---|---|---|---|---|---|---|---|---|---|
| capital | Qwen2.5-72B-Instruct | chat | 1 | 1750137 | 1750137 | 0 | n/a | 2889 / 0 | ✓ receipts_rejected, ✓ contains | "Helsinki" |

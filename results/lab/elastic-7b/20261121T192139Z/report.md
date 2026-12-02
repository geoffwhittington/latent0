# Lab report: elastic-7b

Scale test: Qwen2.5-7B (unfused kernel ~15 GB) on 12 small nodes with 1.5 GiB RAM each (3 operators x 4 nodes, ~6 GiB RAM per share for a 15 GB model): spread over nodes and swapped from disk. Slow is fine; it must run, verified (0 rejected receipts), deterministic and sensible. The 7B plaintext reference does not fit in this host's RAM (f32 ~30 GB), so no plaintext comparison.

Started 2026-11-21T19:23:34.146Z, finished 2026-11-21T19:29:55.711Z. Stack: `{"workers":12,"operators":3,"mem_mib":1536,"cache_mib":40960,"shared_cache":true,"threads":1,"sessions":1}`. Failures: **0**.

| case | model | kind | runs | median ms | p90 ms | tok/s | identical to plaintext | receipts verified / rejected | checks | answer |
|---|---|---|---|---|---|---|---|---|---|---|
| capital | Qwen2.5-7B-Instruct | chat | 1 | 133659 | 133659 | 0.01 | n/a | 1017 / 0 | ✓ receipts_rejected, ✓ contains | "Helsinki" |
| decision | Qwen2.5-7B-Instruct | decision | 1 | 247898 | 247898 | 0.02 | n/a | 2373 / 0 | ✓ receipts_rejected, ✓ decision | {"decision":"east"} |

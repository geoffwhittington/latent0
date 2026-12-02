# Lab report: cells-deepseekv2lite

Small cells + parallel slices (no-leak speed-up): real DeepSeek-V2-Lite on the same 12 nodes x 1.5 GiB (3 operators x 4) but 4 session slots per node, so the planner cuts the 31.9 GB kernel into pieces x row slices of <= 1 GiB per party; the slices of a piece run on different nodes at the same time. Compare with real-deepseekv2lite (one 8 GB piece per node, 244 s).

Started 2026-11-22T04:57:41.634Z, finished 2026-11-22T05:04:44.044Z. Stack: `{"workers":12,"operators":3,"mem_mib":1536,"cache_mib":196608,"shared_cache":true,"threads":4,"sessions":4}`. Failures: **0**.

| case | model | kind | runs | median ms | p90 ms | tok/s | identical to plaintext | receipts verified / rejected | checks | answer |
|---|---|---|---|---|---|---|---|---|---|---|
| capital | DeepSeek-V2-Lite-Chat | chat | 1 | 359320 | 359320 | 0 | true | 2616 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | " Helsinki" |

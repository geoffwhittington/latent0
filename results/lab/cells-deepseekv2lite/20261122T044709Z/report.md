# Lab report: cells-deepseekv2lite

Small cells + parallel slices (no-leak speed-up): real DeepSeek-V2-Lite on the same 12 nodes x 1.5 GiB (3 operators x 4) but 8 session slots per node, so the planner cuts the 31.9 GB kernel into pieces x row slices of <= 1 GiB per party; the slices of a piece run on different nodes at the same time. Compare with real-deepseekv2lite (one 8 GB piece per node, 244 s).

Started 2026-11-22T04:51:27.861Z, finished 2026-11-22T04:52:28.306Z. Stack: `{"workers":12,"operators":3,"mem_mib":1536,"cache_mib":196608,"shared_cache":true,"threads":8,"sessions":8}`. Failures: **1**.

| case | model | kind | runs | median ms | p90 ms | tok/s | identical to plaintext | receipts verified / rejected | checks | answer |
|---|---|---|---|---|---|---|---|---|---|---|
| capital | DeepSeek-V2-Lite-Chat | chat | 0 | - | - | - | n/a | - / - | ERROR: HTTP 502: {"message":"no worker quorum for deepseek-ai/DeepSeek-V2-Lite-Chat within 60s: API error 503: no online worker can hold even one layer of this model (32.9 GiB)","type":"api_error"} |  |

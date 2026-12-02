# Lab report: ab-tile65536-deepseekv2lite

Real DeepSeek-V2-Lite-Chat (deepseek_v2: MLA without q low rank, YaRN RoPE factor 40 with mscale, softmax greedy routing over 64 experts without renormalisation, 2 shared experts, dense first layer) on the verified tier: unfused dense view 92,928 wide (segmented kernel), 12 nodes x 1.5 GiB swapping from the shared store, compared token for token with the streamed plaintext reference.

Started 2026-11-22T05:28:01.599Z, finished 2026-11-22T05:34:45.654Z. Stack: `{"workers":12,"operators":3,"mem_mib":1536,"cache_mib":196608,"shared_cache":true,"threads":1,"sessions":1}`. Failures: **0**.

| case | model | kind | runs | median ms | p90 ms | tok/s | identical to plaintext | receipts verified / rejected | checks | answer |
|---|---|---|---|---|---|---|---|---|---|---|
| capital | DeepSeek-V2-Lite-Chat | chat | 1 | 346397 | 346397 | 0 | true | 2616 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | " Helsinki" |

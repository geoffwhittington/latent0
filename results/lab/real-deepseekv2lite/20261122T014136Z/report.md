# Lab report: real-deepseekv2lite

Real DeepSeek-V2-Lite-Chat (deepseek_v2: MLA without q low rank, YaRN RoPE factor 40 with mscale, softmax greedy routing over 64 experts without renormalisation, 2 shared experts, dense first layer) on the verified tier: unfused dense view 92,928 wide (segmented kernel), 12 nodes x 1.5 GiB swapping from the shared store, compared token for token with the streamed plaintext reference.

Started 2026-11-22T01:46:34.645Z, finished 2026-11-22T01:46:55.779Z. Stack: `{"workers":12,"operators":3,"mem_mib":1536,"cache_mib":196608,"shared_cache":true,"threads":1,"sessions":1}`. Failures: **1**.

| case | model | kind | runs | median ms | p90 ms | tok/s | identical to plaintext | receipts verified / rejected | checks | answer |
|---|---|---|---|---|---|---|---|---|---|---|
| capital | DeepSeek-V2-Lite-Chat | chat | 0 | - | - | - | n/a | - / - | ERROR: socket hang up |  |

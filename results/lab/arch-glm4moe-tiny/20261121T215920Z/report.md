# Lab report: arch-glm4moe-tiny

Architecture step A toward GLM 5.3: glm4_moe (GLM-4.5: partial RoPE, qkv bias, q/k norm, sigmoid noaux_tc routing with correction bias and scaling, shared expert, dense first layer padded into the dense view) on the verified tier, identical to plaintext. Tiny random-weight test model.

Started 2026-11-21T21:59:23.230Z, finished 2026-11-21T21:59:28.452Z. Stack: `{"workers":3,"mem_mib":2048,"cache_mib":8192,"threads":1}`. Failures: **0**.

| case | model | kind | runs | median ms | p90 ms | tok/s | identical to plaintext | receipts verified / rejected | checks | answer |
|---|---|---|---|---|---|---|---|---|---|---|
| text | tiny-Glm4MoeForCausalLM | chat | 2 | 798 | 1563 | 7.68 | true | 441 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected, ✓ deterministic | "代价.vote;\"\n ARR.vote;\"\n的最佳.vote;\"\n;\"\n的最佳.vote" |
| object | tiny-Glm4MoeForCausalLM | chat | 1 | 1038 | 1038 | 7.71 | true | 171 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | "{\"ok\":true}" |

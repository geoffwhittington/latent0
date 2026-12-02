# Lab report: arch-glm53-tiny

Architecture step B2 toward GLM 5.3: glm_moe_dsa (MLA with q/kv low rank, interleaved RoPE, FP8-capable loading, sigmoid MoE, DSA indexer ignored = full attention while the context <= index_topk) on the verified tier. Workers compute MLA stage 1 [q_a | kv_a] on shares; the client applies the public expansions. Tiny random-weight model; expect identical to plaintext.

Started 2026-11-21T23:05:01.473Z, finished 2026-11-21T23:06:02.101Z. Stack: `{"workers":3,"mem_mib":2048,"cache_mib":8192,"threads":1}`. Failures: **0**.

| case | model | kind | runs | median ms | p90 ms | tok/s | identical to plaintext | receipts verified / rejected | checks | answer |
|---|---|---|---|---|---|---|---|---|---|---|
| text | glm-5.3 | chat | 2 | 15045 | 25094 | 0.48 | true | 1791 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected, ✓ deterministic | " vestibAG заставضافةzés современногоpersona IBM современногоpersona。。。IA" |
| object | glm-5.3 | chat | 1 | 15022 | 15022 | 0.53 | true | 711 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | "{\"ok\":false}" |

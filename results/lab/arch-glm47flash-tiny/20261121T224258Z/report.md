# Lab report: arch-glm47flash-tiny

glm4_moe_lite (GLM-4.7-Flash: MLA with q/kv low rank, interleaved RoPE, sigmoid noaux_tc MoE with shared expert, dense first layer, MTP layer ignored) on the verified tier; the GLM-5 architecture without the DSA indexer. Tiny random-weight model; expect identical to plaintext.

Started 2026-11-21T22:43:02.422Z, finished 2026-11-21T22:43:07.691Z. Stack: `{"workers":3,"mem_mib":2048,"cache_mib":8192,"threads":1}`. Failures: **0**.

| case | model | kind | runs | median ms | p90 ms | tok/s | identical to plaintext | receipts verified / rejected | checks | answer |
|---|---|---|---|---|---|---|---|---|---|---|
| text | glm-4.7-flash | chat | 2 | 1016 | 1312 | 9.15 | true | 441 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected, ✓ deterministic | "_cnt окажissoranaly окажissoranaly окаж>B groß浓厚\\Bundle" |
| object | glm-4.7-flash | chat | 1 | 1034 | 1034 | 5.8 | true | 135 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | "{\"ok\":true}" |

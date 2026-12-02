# Lab report: elastic-pack-135m

S8 CP4: nodes offer RAM as small slots (4 x 512 MiB), so no slot holds the whole model and every node must hold several pieces of its party. Outputs must stay identical to plaintext with 0 rejected receipts.

Started 2026-11-21T18:46:56.547Z, finished 2026-11-21T18:47:19.043Z. Stack: `{"workers":3,"mem_mib":2048,"threads":4,"sessions":4}`. Failures: **0**.

| case | model | kind | runs | median ms | p90 ms | tok/s | identical to plaintext | receipts verified / rejected | checks | answer |
|---|---|---|---|---|---|---|---|---|---|---|
| text | SmolLM2-135M-Instruct | chat | 2 | 3052 | 5873 | 2.04 | true | 4641 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected, ✓ deterministic | "Hello, I'm a helpful AI assistant named SmolLM" |
| object | SmolLM2-135M-Instruct | chat | 1 | 7305 | 7305 | 1.78 | true | 2781 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | "{\"city\":\"Helsinki\",\"capital\":true}" |
| decode-4 | SmolLM2-135M-Instruct | tests.json | 1 | 2043 | 2043 | 1.96 | true | 921 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | "Rain forms when warm" |

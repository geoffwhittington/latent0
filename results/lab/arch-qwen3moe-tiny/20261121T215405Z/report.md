# Lab report: arch-qwen3moe-tiny

Architecture step toward GLM 5.3: Qwen3-MoE (softmax router with top-k renormalisation, experts in the option-B dense view, q_dim > hidden) on the verified tier, identical to plaintext. A tiny random-weight test model (answers are noise; equality with plaintext is the check).

Started 2026-11-21T21:54:09.615Z, finished 2026-11-21T21:54:14.866Z. Stack: `{"workers":3,"mem_mib":2048,"cache_mib":8192,"threads":1}`. Failures: **0**.

| case | model | kind | runs | median ms | p90 ms | tok/s | identical to plaintext | receipts verified / rejected | checks | answer |
|---|---|---|---|---|---|---|---|---|---|---|
| text | tiny-Qwen3MoeForCausalLM | chat | 2 | 1068 | 1559 | 7.7 | true | 441 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected, ✓ deterministic | " החל清净_uintipay教材 Madrid清净 хозяйств清净 Madrid清净 Madrid" |
| object | tiny-Qwen3MoeForCausalLM | chat | 1 | 1290 | 1290 | 6.98 | true | 189 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | "{\"ok\":false}" |

# Lab report: smoke

The whole product surface on one small model: text, streaming, typed structured output, tool calls, decisions and catalog tests through the private verified client, each compared with plaintext.

Started 2026-11-21T16:34:40.590Z, finished 2026-11-21T16:35:52.426Z. Stack: `{"workers":3,"mem_mib":2048,"threads":1}`. Failures: **0**.

| case | model | kind | runs | median ms | p90 ms | tok/s | identical to plaintext | receipts verified / rejected | checks | answer |
|---|---|---|---|---|---|---|---|---|---|---|
| hello | SmolLM2-135M-Instruct | chat | 3 | 2787 | 5863 | 4.31 | true | 6873 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected, ✓ deterministic | "Hello, I'm a helpful AI assistant named SmolLM" |
| stream | SmolLM2-135M-Instruct | chat | 1 | 6030 | 6030 | 3.98 | true | 4641 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | "I'm sorry for the confusion, but as a helpful AI, I don't have the capability t |
| object | SmolLM2-135M-Instruct | chat | 1 | 8789 | 8789 | 1.82 | true | 3339 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | "{\"city\":\"Helsinki\",\"country\":\"Finland\",\"capital\":false}" |
| tool | SmolLM2-135M-Instruct | chat | 1 | 11532 | 11532 | 2.17 | true | 5013 / 0 | ✓ identical_to_plaintext, ✓ tool | [{"name":"weather","arguments":"{\"city\":\"Oslo\",\"unit\":\"C\"}"}] |
| decide | SmolLM2-135M-Instruct | decision | 1 | 10780 | 10780 | 1.02 | true | 2409 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | {"decision":"north","reason":"south"} |
| catalog-decode-4 | SmolLM2-135M-Instruct | tests.json | 1 | 2046 | 2046 | 1.96 | true | 921 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | "Rain forms when warm" |
| catalog-long-prefill | SmolLM2-135M-Instruct | tests.json | 1 | 9538 | 9538 | 0.1 | true | 363 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | "Water" |

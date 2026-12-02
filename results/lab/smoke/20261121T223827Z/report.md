# Lab report: smoke

The whole product surface on one small model: text, streaming, typed structured output, tool calls, decisions and catalog tests through the private verified client, each compared with plaintext.

Started 2026-11-21T22:38:34.079Z, finished 2026-11-21T22:39:52.530Z. Stack: `{"workers":3,"mem_mib":2048,"threads":1}`. Failures: **0**.

| case | model | kind | runs | median ms | p90 ms | tok/s | identical to plaintext | receipts verified / rejected | checks | answer |
|---|---|---|---|---|---|---|---|---|---|---|
| hello | SmolLM2-135M-Instruct | chat | 3 | 3283 | 6042 | 3.66 | true | 6873 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected, ✓ deterministic | "Hello, I'm a helpful AI assistant named SmolLM" |
| stream | SmolLM2-135M-Instruct | chat | 1 | 7037 | 7037 | 3.41 | true | 4641 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | "I'm sorry for the confusion, but as a helpful AI, I don't have the capability t |
| object | SmolLM2-135M-Instruct | chat | 1 | 9522 | 9522 | 1.68 | true | 3339 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | "{\"city\":\"Helsinki\",\"country\":\"Finland\",\"capital\":false}" |
| tool | SmolLM2-135M-Instruct | chat | 1 | 13031 | 13031 | 1.92 | true | 5013 / 0 | ✓ identical_to_plaintext, ✓ tool | [{"name":"weather","arguments":"{\"city\":\"Oslo\",\"unit\":\"C\"}"}] |
| decide | SmolLM2-135M-Instruct | decision | 1 | 11525 | 11525 | 0.95 | true | 2409 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | {"decision":"north","reason":"south"} |
| catalog-decode-4 | SmolLM2-135M-Instruct | tests.json | 1 | 2269 | 2269 | 1.76 | true | 921 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | "Rain forms when warm" |
| catalog-long-prefill | SmolLM2-135M-Instruct | tests.json | 1 | 10274 | 10274 | 0.1 | true | 363 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | "Water" |

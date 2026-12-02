# Lab report: smoke

The whole product surface on one small model: text, streaming, typed structured output, tool calls, decisions and catalog tests through the private verified client, each compared with plaintext.

Started 2026-11-21T15:12:34.020Z, finished 2026-11-21T15:13:43.741Z. Stack: `{"workers":3,"mem_mib":2048,"threads":1}`. Failures: **0**.

| case | model | kind | runs | median ms | p90 ms | tok/s | identical to plaintext | receipts verified / rejected | checks | answer |
|---|---|---|---|---|---|---|---|---|---|---|
| hello | SmolLM2-135M-Instruct | chat | 3 | 2761 | 5126 | 4.35 | true | 6873 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected, ✓ deterministic | "Hello, I'm a helpful AI assistant named SmolLM" |
| stream | SmolLM2-135M-Instruct | chat | 1 | 6013 | 6013 | 3.99 | true | 4641 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | "I'm sorry for the confusion, but as a helpful AI, I don't have the capability t |
| object | SmolLM2-135M-Instruct | chat | 1 | 8560 | 8560 | 1.87 | true | 3339 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | "{\"city\":\"Helsinki\",\"country\":\"Finland\",\"capital\":false}" |
| tool | SmolLM2-135M-Instruct | chat | 1 | 11274 | 11274 | 2.22 | true | 5013 / 0 | ✓ identical_to_plaintext, ✓ tool | [{"name":"weather","arguments":"{\"city\":\"Oslo\",\"unit\":\"C\"}"}] |
| decide | SmolLM2-135M-Instruct | decision | 1 | 10570 | 10570 | 1.04 | true | 2409 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | {"decision":"north","reason":"south"} |
| catalog-decode-4 | SmolLM2-135M-Instruct | tests.json | 1 | 1831 | 1831 | 2.18 | true | 921 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | "Rain forms when warm" |
| catalog-long-prefill | SmolLM2-135M-Instruct | tests.json | 1 | 9416 | 9416 | 0.11 | true | 363 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | "Water" |

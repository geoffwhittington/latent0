# Lab report: elastic-many-05b

S8 CP7: a model none of the nodes can hold, run by 12 small uneven nodes (768 MiB-2.3 GiB RAM, 1-3 slots) in 3 operators: each party spreads the model over several of its nodes. Outputs identical to plaintext, 0 rejected receipts.

Started 2026-11-21T18:34:42.197Z, finished 2026-11-21T18:35:49.124Z. Stack: `{"workers":12,"operators":3,"cache_mib":3072,"mem_mib_list":[1536,768,2304,768,1536,768,768,768,768,768,768,768],"sessions_list":[2,1,3,1,2,1,1,1,1,1,1,1],"threads_list":[2,1,3,1,2,1,1,1,1,1,1,1]}`. Failures: **0**.

| case | model | kind | runs | median ms | p90 ms | tok/s | identical to plaintext | receipts verified / rejected | checks | answer |
|---|---|---|---|---|---|---|---|---|---|---|
| text | Qwen2.5-0.5B-Instruct | chat | 2 | 4309 | 11346 | 0.53 | true | 2241 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected, ✓ deterministic | "Hello, how are you?" |
| object | Qwen2.5-0.5B-Instruct | chat | 1 | 16553 | 16553 | 0.6 | true | 1791 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | "{\"capital\":true,\"city\":\"Helsinki\"}" |
| decision | Qwen2.5-0.5B-Instruct | decision | 1 | 17288 | 17288 | 0.29 | true | 1041 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | {"decision":"north"} |
| decode-4 | Qwen2.5-0.5B-Instruct | tests.json | 1 | 5535 | 5535 | 0.72 | true | 600 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | "Rain forms when water" |

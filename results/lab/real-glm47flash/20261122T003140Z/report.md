# Lab report: real-glm47flash

First real MLA model on the verified tier: GLM-4.7-Flash (glm4_moe_lite, 47 layers, 64 routed + 1 shared expert; GLM-5's architecture without DSA). Dense view (every expert computed on shares, client-side routing), unfused kernel ~58 GB, MLP 99,840 columns wide (exercises the segmented >2^16-column kernel). 12 nodes x 1.5 GiB RAM (3 operators x 4), swapping from the shared disk store. Compared token for token with the streamed plaintext reference. Slow is fine.

Started 2026-11-22T00:39:55.138Z, finished 2026-11-22T01:07:57.467Z. Stack: `{"workers":12,"operators":3,"mem_mib":1536,"cache_mib":196608,"shared_cache":true,"threads":1,"sessions":1}`. Failures: **0**.

| case | model | kind | runs | median ms | p90 ms | tok/s | identical to plaintext | receipts verified / rejected | checks | answer |
|---|---|---|---|---|---|---|---|---|---|---|
| capital | GLM-4.7-Flash | chat | 1 | 1535888 | 1535888 | 0 | true | 3402 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | "HHelsinki</im" |

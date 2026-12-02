# Lab report: vision-smoke

Private image understanding: the vision tower runs on the client, the decoder on verified workers. Synthetic images only.

Started 2026-11-21T16:36:03.780Z, finished 2026-11-21T16:36:58.564Z. Stack: `{"workers":3,"mem_mib":2048,"threads":1}`. Failures: **0**.

| case | model | kind | runs | median ms | p90 ms | tok/s | identical to plaintext | receipts verified / rejected | checks | answer |
|---|---|---|---|---|---|---|---|---|---|---|
| describe-checkerboard | SmolVLM-256M-Instruct | chat | 2 | 14300 | 15352 | 2.08 | n/a | 12258 / 0 | ✓ receipts_rejected, ✓ deterministic | " The image is a grid of squares, each square containing a different color. The  |
| color-object | SmolVLM-256M-Instruct | chat | 1 | 13060 | 13060 | 0.69 | n/a | 2037 / 0 | ✓ contains | "{\"main_color\":\"red\"}" |
| shape-decision | SmolVLM-256M-Instruct | decision | 1 | 12055 | 12055 | 0.5 | n/a | 1479 / 0 | ✓ decision | {"decision":"circle"} |

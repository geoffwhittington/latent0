# Lab report: vision-smoke

Private image understanding: the vision tower runs on the client, the decoder on verified workers. Synthetic images only.

Started 2026-11-21T14:33:21.250Z, finished 2026-11-21T14:34:15.674Z. Stack: `{"workers":3,"mem_mib":2048,"threads":1}`. Failures: **0**.

| case | model | kind | runs | median ms | p90 ms | tok/s | identical to plaintext | receipts verified / rejected | checks | answer |
|---|---|---|---|---|---|---|---|---|---|---|
| describe-checkerboard | SmolVLM-256M-Instruct | chat | 2 | 14377 | 15110 | 2.12 | n/a | 12258 / 0 | ✓ receipts_rejected, ✓ deterministic | " The image is a grid of squares, each square containing a different color. The  |
| color-object | SmolVLM-256M-Instruct | chat | 1 | 12850 | 12850 | 0.7 | n/a | 2037 / 0 | ✓ contains | "{\"main_color\":\"red\"}" |
| shape-decision | SmolVLM-256M-Instruct | decision | 1 | 12075 | 12075 | 0.5 | n/a | 1479 / 0 | ✓ decision | {"decision":"circle"} |

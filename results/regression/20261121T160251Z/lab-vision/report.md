# Lab report: vision-smoke

Private image understanding: the vision tower runs on the client, the decoder on verified workers. Synthetic images only.

Started 2026-11-21T16:30:58.407Z, finished 2026-11-21T16:33:59.793Z. Stack: `{"workers":3,"mem_mib":2048,"threads":1}`. Failures: **3**.

| case | model | kind | runs | median ms | p90 ms | tok/s | identical to plaintext | receipts verified / rejected | checks | answer |
|---|---|---|---|---|---|---|---|---|---|---|
| describe-checkerboard | SmolVLM-256M-Instruct | chat | 0 | - | - | - | n/a | - / - | ERROR: HTTP 502: {"message":"no worker quorum for HuggingFaceTB/SmolVLM-256M-Instruct within 60s: API error 503: not enough independent workers are online for this model; try again or contribute","type":"api_error"} |  |
| color-object | SmolVLM-256M-Instruct | chat | 0 | - | - | - | n/a | - / - | ERROR: HTTP 502: {"message":"no worker quorum for HuggingFaceTB/SmolVLM-256M-Instruct within 60s: API error 503: not enough independent workers are online for this model; try again or contribute","type":"api_error"} |  |
| shape-decision | SmolVLM-256M-Instruct | decision | 0 | - | - | - | n/a | - / - | ERROR: HTTP 502: {"message":"no worker quorum for HuggingFaceTB/SmolVLM-256M-Instruct within 60s: API error 503: not enough independent workers are online for this model; try again or contribute","type":"api_error"} |  |

# Lab report: smoke

The whole product surface on one small model: text, streaming, typed structured output, tool calls, decisions and catalog tests through the private verified client, each compared with plaintext.

Started 2026-11-21T16:23:42.972Z, finished 2026-11-21T16:30:45.919Z. Stack: `{"workers":3,"mem_mib":2048,"threads":1}`. Failures: **7**.

| case | model | kind | runs | median ms | p90 ms | tok/s | identical to plaintext | receipts verified / rejected | checks | answer |
|---|---|---|---|---|---|---|---|---|---|---|
| hello | SmolLM2-135M-Instruct | chat | 0 | - | - | - | n/a | - / - | ERROR: HTTP 502: {"message":"no worker quorum for HuggingFaceTB/SmolLM2-135M-Instruct within 60s: API error 503: not enough independent workers are online for this model; try again or contribute","type":"api_error"} |  |
| stream | SmolLM2-135M-Instruct | chat | 0 | - | - | - | n/a | - / - | ERROR: HTTP 502: {"error":{"message":"no worker quorum for HuggingFaceTB/SmolLM2-135M-Instruct within 60s: API error 503: not enough independent workers are online for this model; try again or contribute","type":"api_error"}} |  |
| object | SmolLM2-135M-Instruct | chat | 0 | - | - | - | n/a | - / - | ERROR: HTTP 502: {"message":"no worker quorum for HuggingFaceTB/SmolLM2-135M-Instruct within 60s: API error 503: not enough independent workers are online for this model; try again or contribute","type":"api_error"} |  |
| tool | SmolLM2-135M-Instruct | chat | 0 | - | - | - | n/a | - / - | ERROR: HTTP 502: {"message":"no worker quorum for HuggingFaceTB/SmolLM2-135M-Instruct within 60s: API error 503: not enough independent workers are online for this model; try again or contribute","type":"api_error"} |  |
| decide | SmolLM2-135M-Instruct | decision | 0 | - | - | - | n/a | - / - | ERROR: HTTP 502: {"message":"no worker quorum for HuggingFaceTB/SmolLM2-135M-Instruct within 60s: API error 503: not enough independent workers are online for this model; try again or contribute","type":"api_error"} |  |
| catalog-decode-4 | SmolLM2-135M-Instruct | tests.json | 0 | - | - | - | n/a | - / - | ERROR: HTTP 502: {"message":"no worker quorum for HuggingFaceTB/SmolLM2-135M-Instruct within 60s: API error 503: not enough independent workers are online for this model; try again or contribute","type":"api_error"} |  |
| catalog-long-prefill | SmolLM2-135M-Instruct | tests.json | 0 | - | - | - | n/a | - / - | ERROR: HTTP 502: {"message":"no worker quorum for HuggingFaceTB/SmolLM2-135M-Instruct within 60s: API error 503: not enough independent workers are online for this model; try again or contribute","type":"api_error"} |  |

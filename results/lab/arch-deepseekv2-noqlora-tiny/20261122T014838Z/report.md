# Lab report: arch-deepseekv2-noqlora-tiny

Regression for real DeepSeek-V2-Lite: deepseek_v2 WITHOUT a q low rank (q_lora_rank null: stage 1 is q_proj itself, the client must not expand q). Tiny random model generated locally with transformers (latent0-test/tiny-deepseek-v2-noqlora in the HF cache; matches HF token for token). Expect identical to plaintext.

Started 2026-11-22T01:48:41.966Z, finished 2026-11-22T01:49:44.353Z. Stack: `{"workers":3,"mem_mib":2048,"cache_mib":8192,"threads":1}`. Failures: **0**.

| case | model | kind | runs | median ms | p90 ms | tok/s | identical to plaintext | receipts verified / rejected | checks | answer |
|---|---|---|---|---|---|---|---|---|---|---|
| text | tiny-deepseek-v2-noqlora | chat | 2 | 812 | 59937 | 0.2 | true | 450 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected, ✓ deterministic | "封面 Juntament rockets І Greenwich RAC solicit LX Rin Greenwich RAC solicit" |
| object | tiny-deepseek-v2-noqlora | chat | 1 | 778 | 778 | 11.58 | true | 189 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | "{\"ok\":false}" |

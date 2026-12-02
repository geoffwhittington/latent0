# Lab report: arch-deepseekv2-tiny

deepseek_v2 (MLA with q low rank, YaRN RoPE with mscale, softmax group-limited greedy routing without top-k renormalisation, 2 shared experts, dense first layer) on the verified tier. Tiny random-weight model (yujiepan/deepseek-v2-tiny-random, matches HF token for token); expect identical to plaintext.

Started 2026-11-21T23:06:06.672Z, finished 2026-11-21T23:06:09.623Z. Stack: `{"workers":3,"mem_mib":2048,"cache_mib":8192,"threads":1}`. Failures: **0**.

| case | model | kind | runs | median ms | p90 ms | tok/s | identical to plaintext | receipts verified / rejected | checks | answer |
|---|---|---|---|---|---|---|---|---|---|---|
| text | deepseek-v2-tiny-random | chat | 2 | 769 | 788 | 15.23 | true | 450 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected, ✓ deterministic | " Битоstan jumpedMobile EUicas vapstan jumpedMobile EUicas" |
| object | deepseek-v2-tiny-random | chat | 1 | 771 | 771 | 10.38 | true | 171 / 0 | ✓ identical_to_plaintext, ✓ receipts_rejected | "{\"ok\":false}" |

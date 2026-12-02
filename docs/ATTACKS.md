# Attack catalog

Every attack attempted against the Latent0 designs, where it is implemented, and what happened. "Recovered" means
token-level reconstruction of the prompt.

A passing test that shows a specific attack fails is **not** a proof of security. The confidentiality arguments are:
- RLWE hardness for CKKS;
- information-theoretic hiding for secret sharing below the collusion threshold.

## Experiment 1 — keyed orthogonal transform (BROKEN)

| # | attack | attacker has | result | code |
|---|---|---|---|---|
| A | nearest public embedding, ignoring the transform | payload | 0% | `crates/latent0-research/src/attacks.rs` |
| B1 | norms + Gram matrix vs public vocabulary (constraint search) | payload + public vocab | **100%, 0.03 s, every key** | `attack_b_geometry` |
| B2 | sorted \|coordinate\| signature | payload | 100% for signed permutations | `attack_b_geometry` |
| C | known/chosen-plaintext Procrustes | m (token, ciphertext) pairs | m ≥ 256: ~100%; m ≥ 576: exact key | `attack_c_known_plaintext` |
| D1 | naive least squares on one weight pair | transformed + public weights | 100% without gauge, 0% with gauge | `attack_d1_naive_weights` |
| D2 | gauge-invariant circuit eigen-alignment (+ global sign from the vocabulary) | transformed + public weights | **exact key (err 1e-5), 100%** | `attack_d2_invariant_weights` |
| E | prompt reconstruction from the best key estimate, chosen with no ground truth | as D | 100% | `run_all` |

## CKKS tiers (experiments 2–4)

| attack | result | where |
|---|---|---|
| search worker IPC transcripts for prompt, "85000", token ids, seed, f32/f64 activations | absent | `ckks/tests/distributed.rs::three_workers_isolated_and_correct` |
| a worker obtains another worker's partition | never sent: a 64-byte window check of every partition in every transcript | same |
| all workers + coordinator collude | they hold every ciphertext + public keys only. Security is RLWE; no secret-key material is present | same, plus the analysis in `docs/EXPERIMENT4.md` |
| key path in worker environment | absent (`/proc/<pid>/environ`) | same |
| encryption randomness reuse | same plaintext twice → different ciphertexts | `fresh_randomness_and_distinct_prompts` |
| IND-CPA^D (Li–Micciancio) key recovery | not applicable: the client never returns decrypted values. Only fresh encryptions go back | design |
| worker drops a job | detected (timeout), reassigned, correct result | `malicious_workers` |
| naive replay of an old result | detected (job id + SHA-256 binding) | same |
| wrong result (valid ciphertext of 2× the value) | **undetected** without redundancy; detected with `--redundant` (deterministic evaluation) | same |
| replay relabelled with the current job id | **undetected** without redundancy; detected with redundancy | same |
| missing partition in the payload | rejected | `missing_partition_rejected` |

## Secret-sharing tier (experiment 5)

| attack | result | where |
|---|---|---|
| embedding inversion on one party's share (even with the correct scale guessed) | 0 tokens (chance) | `single_share_reveals_nothing_but_all_shares_do` |
| 2 of 3 parties collude (additive 3-of-3) | 0 tokens | same |
| **all** parties collude | **100%**: this is the trust boundary | same |
| distinguish a real prompt from all-zeros using a party's shares (χ² of top bits, mean, parity, sign-region) | indistinguishable | `shares_are_indistinguishable_and_never_repeat` |
| randomness reuse across 460k share values | 0 repeats | same |
| byte search of full party transcripts (prompt, ids, field encodings, f64) | absent | `party_transcripts_contain_no_plaintext` |
| party adds an error to its output share | detected by the α-MAC and by Freivalds | `full_model_mac_catches_tampering_and_replay`, `freivalds_check_…` |
| consistent tamper of value and MAC shares | detected (α unknown) | same |
| replay of a stale output (previous layer, same op) | detected | same |
| one party applies a wrong but linear map (2·W) to both shares | detected by α-MAC and Freivalds | `consistent_wrong_weights_…` |
| **all** parties apply the same wrong linear map (collusion or a wrong model version) | **passes the α-MAC** (`W'(αx) = αW'(x)`), output corrupted; **caught by Freivalds** | same → Freivalds is the default |
| cheating party under Shamir + Freivalds | **identified and excluded**, round recovered from an honest subset | `shamir_identifies_and_excludes_cheater` |
| worker process dies mid-session (Shamir t=2/n=4) | session continues on the remaining parties, correct output | `shamir_survives_worker_death` |
| tampering party inside a masked-relay chain | caught by Freivalds on the unmasked sum | `masked_relay_correct_and_verified` |
| straggler / dead worker | additive: stalls (12.9 s/token); Shamir t-of-n: unaffected (0.1 s/token) | `shamir_tolerates_a_straggler` |
| selective abort (does the abort pattern leak data?) | the abort probability is independent of the data (1/p per tamper attempt) | analysis |
| timing of client rounds | depends on position (public) and constant-time f64 math, not on content | analysis |

## Known residual leakage (all tiers)

- **Sequence length**, from prefill size and KV growth.
- **Number of generated tokens**, including when EOS is reached.
- **Speculative decoding:** the number of verification passes, which tracks draft acceptance and so how predictable
  the text is.
- **Which model** is used; the public weights are assumed.
- **Mitigation:** pad to length buckets, add dummy rounds, and use a fixed speculative schedule. All of these cost
  extra rounds.

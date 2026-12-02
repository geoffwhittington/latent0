//! Zero-weight prompt-lookup (n-gram) drafter for speculative decoding.
//!
//! Why: many targets have no paired neural draft (SmolLM2-135M is the smallest in its family)
//! and a client may not hold one. Generated text often repeats spans of the prompt or of
//! itself (quoted context, code, lists, names, chat history). This drafter finds the most
//! recent earlier occurrence of the sequence's last `n` tokens (`n` = `max_ngram` down to
//! `min_ngram`) and proposes the tokens that followed it. It needs no weights, no RAM and
//! microseconds of CPU, so it is the always-available fallback of `--draft auto`.
//!
//! Exactness is unchanged: like every drafter it only PROPOSES; the verified target's argmax
//! decides every emitted token (see `spec.rs`). The pass width stays session-fixed, so when
//! nothing matches the drafter still fills all `k` slots (with a cheap guess) rather than
//! shrinking the pass and leaking that through the batch size.

/// Prompt-lookup drafter settings (stateless: it reads the client's own token history).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LookupDraft {
    pub max_ngram: usize,
    pub min_ngram: usize,
}

impl Default for LookupDraft {
    fn default() -> Self {
        Self { max_ngram: 4, min_ngram: 1 }
    }
}

impl LookupDraft {
    /// Exactly `k` proposed tokens following `history` (the whole sequence so far, prompt +
    /// generated, ending with the token the target just chose).
    pub fn propose(&self, history: &[u32], k: usize) -> Vec<u32> {
        let mut h: Vec<u32> = history.to_vec();
        let mut out = Vec::with_capacity(k);
        while out.len() < k {
            let need = k - out.len();
            match self.continuation(&h, need) {
                Some(span) => {
                    for t in span {
                        out.push(t);
                        h.push(t);
                    }
                }
                None => {
                    // nothing to copy: repeat the last token (any guess keeps the width fixed;
                    // a wrong one only costs the slot, never correctness)
                    let t = h.last().copied().unwrap_or(0);
                    out.push(t);
                    h.push(t);
                }
            }
        }
        out
    }

    /// Up to `need` tokens that followed the most recent earlier occurrence of the longest
    /// matching suffix of `h` (lengths `max_ngram..=min_ngram`).
    fn continuation(&self, h: &[u32], need: usize) -> Option<Vec<u32>> {
        let len = h.len();
        let hi = self.max_ngram.max(1);
        let lo = self.min_ngram.clamp(1, hi);
        for n in (lo..=hi).rev() {
            if len <= n {
                continue;
            }
            let suffix = &h[len - n..];
            // most recent earlier start i (match must end before the suffix itself starts... or
            // overlap it: i + n <= len - 1 guarantees at least one following token)
            for i in (0..len - n).rev() {
                if &h[i..i + n] == suffix {
                    let from = i + n;
                    let to = (from + need).min(len);
                    if from < to {
                        return Some(h[from..to].to_vec());
                    }
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copies_the_continuation_of_the_longest_recent_match() {
        let d = LookupDraft::default();
        // "a b c d e ... a b c" -> proposes "d e"
        let h = [1, 2, 3, 4, 5, 9, 9, 1, 2, 3];
        assert_eq!(d.propose(&h, 2), vec![4, 5]);
        // longer k keeps copying, re-matching on its own proposals
        assert_eq!(d.propose(&h, 4), vec![4, 5, 9, 9]);
    }

    #[test]
    fn prefers_the_longest_ngram_over_a_more_recent_shorter_one() {
        let d = LookupDraft { max_ngram: 3, min_ngram: 1 };
        // suffix [7, 8]: the 2-gram occurs at 0 (followed by 1); the 1-gram [8] occurs more
        // recently at 4 (followed by 6). The longer match wins.
        let h = [7, 8, 1, 3, 8, 6, 7, 8];
        assert_eq!(d.propose(&h, 1), vec![1]);
    }

    #[test]
    fn always_returns_exactly_k_tokens() {
        let d = LookupDraft::default();
        for k in 1..=16 {
            assert_eq!(d.propose(&[42], k).len(), k);
            assert_eq!(d.propose(&[], k).len(), k);
            assert_eq!(d.propose(&[1, 2, 3, 4, 5, 6], k).len(), k);
        }
    }

    #[test]
    fn periodic_text_is_predicted_exactly() {
        let d = LookupDraft::default();
        let mut h: Vec<u32> = Vec::new();
        for _ in 0..3 {
            h.extend([10, 11, 12, 13, 14]);
        }
        assert_eq!(d.propose(&h, 7), vec![10, 11, 12, 13, 14, 10, 11]);
    }
}

//! Client-side speculative decoding (ckks/src/spec.rs) on a real Shamir t=2-of-3 session
//! with Freivalds checks: the output must be the verified target's greedy output whatever
//! the draft proposes, every pass must have the same fixed width, and a good draft must cut
//! the number of passes (round trips).

use latent0_engine::full::Session;
use latent0_engine::spec;
use std::sync::OnceLock;
use std::time::Duration;

fn serial() -> std::sync::MutexGuard<'static, ()> {
    static L: std::sync::Mutex<()> = std::sync::Mutex::new(());
    L.lock().unwrap_or_else(|e| e.into_inner())
}

fn init() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| unsafe { std::env::set_var("LATENT0_CKKS_EXE", env!("CARGO_BIN_EXE_latent0-ckks")) });
}

fn target() -> &'static latent0::model::PublicModel {
    static M: OnceLock<latent0::model::PublicModel> = OnceLock::new();
    M.get_or_init(|| latent0::model::load_public_model(latent0::model::DEFAULT_MODEL_ID).unwrap())
}

const N: usize = 12;

/// Prefill + decode N tokens; returns (tokens, decode stats, decode round trips, rows per pass seen by workers).
fn run(draft: Option<&spec::Draft>, prompt: &str) -> (Vec<u32>, spec::DecodeStats, usize) {
    run_with(draft, prompt, false)
}

fn run_with(draft: Option<&spec::Draft>, prompt: &str, local_head: bool) -> (Vec<u32>, spec::DecodeStats, usize) {
    let (t, st, r, _) = run_stops(draft, prompt, local_head, &[]);
    (t, st, r)
}

/// Also returns whether generation stopped; asserts the KV never covers more than the sequence
/// (the daemon caches `seq[..kv_len]` as a prefix).
fn run_stops(draft: Option<&spec::Draft>, prompt: &str, local_head: bool, stops: &[u32]) -> (Vec<u32>, spec::DecodeStats, usize, bool) {
    let p = target();
    let ids = p.tokenize(prompt).unwrap();
    let mut s = Session::start_shares_full(p, 3, Some(2), false, true, Duration::ZERO, &[], 1).unwrap();
    s.local_lm_head = local_head;
    let __emb = s.embed(&ids).unwrap();
    let h = s.forward_fused(__emb, 0).unwrap();
    let logits = s.lm_head(h.last().unwrap()).unwrap();
    let r0 = s.stats.round_trips;
    let cache = draft.map(|d| spec::draft_prefill(d, &ids).unwrap());
    let mut seq = ids.clone();
    let out = spec::decode(&mut s, true, &mut seq, logits, N, stops, draft.zip(cache), &mut |_| Ok(())).unwrap();
    let rounds = s.stats.round_trips - r0;
    assert!(s.kv_len() <= seq.len(), "KV ({}) must not cover more than the sequence ({})", s.kv_len(), seq.len());
    if out.stopped {
        assert_eq!(s.kv_len(), seq.len(), "after a stop every kept token has KV, the stop token none");
    }
    let st = s.finish().unwrap();
    assert!(st.secret_sharing.as_ref().unwrap().cheaters_identified.is_empty());
    assert_eq!(seq[ids.len()..], out.generated[..]);
    (out.generated, out.stats, rounds, out.stopped)
}

#[test]
fn speculative_output_equals_verified_greedy_and_cuts_passes() {
    let _g = serial();
    init();
    let prompt = "The capital of Finland is Helsinki. The capital of Sweden is";
    let (base, bst, brounds) = run(None, prompt);
    assert_eq!(base.len(), N);
    assert_eq!(bst.passes, N - 1);
    // a draft identical to the target accepts (almost) everything
    let same = spec::load_draft(target(), latent0::model::DEFAULT_MODEL_ID, 4).unwrap();
    let (tok, st, rounds) = run(Some(&same), prompt);
    assert_eq!(tok, base, "speculative output must equal verified greedy decoding");
    assert_eq!(st.width, 5);
    assert!(st.passes * 2 < bst.passes, "passes {} vs {}", st.passes, bst.passes);
    assert!(rounds * 2 < brounds, "rounds {rounds} vs {brounds}");
    assert!(st.accepted <= st.proposed && st.proposed <= st.passes * 4);
    eprintln!("base passes {} rounds {brounds}; spec passes {} rounds {rounds} accepted {}/{}", bst.passes, st.passes, st.accepted, st.proposed);
}

#[test]
fn a_different_draft_never_changes_the_output() {
    let _g = serial();
    init();
    let prompt = "Write a list of three colours:";
    let (base, _, _) = run(None, prompt);
    // a different model (same tokenizer) proposes different tokens: output unchanged
    let other = spec::load_draft(target(), "HuggingFaceTB/SmolLM2-360M-Instruct", 3).unwrap();
    let (tok, st, _) = run(Some(&other), prompt);
    assert_eq!(tok, base);
    assert_eq!(st.width, 4);
    assert!(st.accepted <= st.proposed);
}

/// The client-side LM head (tied embeddings the client holds) removes one round per pass
/// and leaves the greedy output unchanged.
#[test]
fn local_lm_head_saves_a_round_per_pass_with_identical_output() {
    let _g = serial();
    init();
    let prompt = "The capital of Finland is Helsinki. The capital of Sweden is";
    let (base, bst, brounds) = run(None, prompt);
    let (tok, st, rounds) = run_with(None, prompt, true);
    assert_eq!(tok, base);
    assert_eq!(brounds - rounds, bst.passes, "one round fewer per pass");
    assert_eq!(st.passes, bst.passes);
}

/// Regression (independent review): a stop token proposed by the draft and accepted by the
/// target must end generation without leaving its KV position behind.
#[test]
fn accepted_stop_token_from_the_draft_ends_cleanly() {
    let _g = serial();
    init();
    let prompt = "The capital of Finland is Helsinki. The capital of Sweden is";
    let (base, _, _) = run(None, prompt);
    let same = spec::load_draft(target(), latent0::model::DEFAULT_MODEL_ID, 3).unwrap();
    // try stop tokens until one is accepted INSIDE a verification pass (the path under test)
    let mut hit = false;
    for i in 1..base.len() {
        let stop = base[i];
        let first = base.iter().position(|t| *t == stop).unwrap();
        if first != i {
            continue;
        }
        let (b, _, _, bstop) = run_stops(None, prompt, false, &[stop]);
        assert!(bstop);
        assert_eq!(b, base[..first].to_vec());
        let (t, st, _, tstop) = run_stops(Some(&same), prompt, false, &[stop]);
        assert!(tstop);
        assert_eq!(t, b, "same output as plain verified decoding");
        if st.stop_in_pass {
            hit = true;
            break;
        }
    }
    assert!(hit, "no candidate exercised a stop token accepted inside a pass");
}

/// The zero-weight prompt-lookup draft (the `--draft auto` fallback for models without a paired
/// draft) keeps the verified greedy output exactly, keeps the pass width fixed, and on text that
/// repeats its context accepts proposals and cuts passes.
#[test]
fn prompt_lookup_draft_is_exact_and_cuts_passes_on_repetitive_text() {
    let _g = serial();
    init();
    let prompt = "<|im_start|>user\nRepeat exactly: one two three four five six seven eight nine ten one two three four five six seven eight nine ten<|im_end|>\n<|im_start|>assistant\n";
    let (base, bst, brounds) = run(None, prompt);
    let lookup = spec::Draft::lookup(6);
    let (tok, st, rounds) = run(Some(&lookup), prompt);
    assert_eq!(tok, base, "lookup-drafted output must equal verified greedy decoding");
    assert_eq!(st.width, 7);
    assert!(st.accepted > 0, "repetitive text must accept some lookup proposals");
    assert!(st.passes < bst.passes, "passes {} vs {}", st.passes, bst.passes);
    assert!(rounds < brounds);
    eprintln!("lookup: base passes {} rounds {brounds}; spec passes {} rounds {rounds} accepted {}/{}", bst.passes, st.passes, st.accepted, st.proposed);
    // non-repetitive text: still exact
    let prompt2 = "The capital of Finland is";
    let (b2, _, _) = run(None, prompt2);
    let (t2, _, _) = run(Some(&lookup), prompt2);
    assert_eq!(t2, b2);
}

/// Tree speculation (`LATENT0_TREE_SPEC=1`): the draft's chain plus second-best siblings at the
/// first depths, verified in one pass with per-row positions and an ancestor mask on the client.
/// Output equals verified greedy decoding exactly; with a different (imperfect) draft the
/// siblings recover misses, so the tree accepts at least as many tokens in no more passes.
#[test]
fn tree_speculation_is_exact_and_accepts_more() {
    let _g = serial();
    init();
    let prompt = "Write a list of three colours and say why you like each one:";
    let (base, _, _) = run(None, prompt);
    let other = spec::load_draft(target(), "HuggingFaceTB/SmolLM2-360M-Instruct", 4).unwrap();
    let (chain, cst, _) = run(Some(&other), prompt);
    // SAFETY: tests holding `serial()` run one at a time
    unsafe { std::env::set_var("LATENT0_TREE_SPEC", "1") };
    let (tree, tst, _) = run(Some(&other), prompt);
    unsafe { std::env::remove_var("LATENT0_TREE_SPEC") };
    eprintln!(
        "chain: {} passes, accepted {}/{} | tree: {} passes, accepted {}/{}",
        cst.passes, cst.accepted, cst.proposed, tst.passes, tst.accepted, tst.proposed
    );
    assert_eq!(chain, base, "chain speculation is exact");
    assert_eq!(tree, base, "tree speculation is exact");
    assert!(tst.passes <= cst.passes, "tree passes {} vs chain {}", tst.passes, cst.passes);
}

/// Measurement (ignored): chain vs tree speculation over several prompts, 48 tokens each, with a
/// different-model draft (SmolLM2-360M for the 135M target).
#[test]
#[ignore]
fn tree_vs_chain_passes_benchmark() {
    let _g = serial();
    init();
    let p = target();
    let other = spec::load_draft(p, "HuggingFaceTB/SmolLM2-360M-Instruct", 6).unwrap();
    let prompts = [
        "Explain in three sentences why the sky is blue.",
        "Write a short poem about the sea.",
        "List five uses of a paperclip and explain each briefly.",
        "What is the capital of France, and what is it known for?",
    ];
    let mut tot = [(0usize, 0usize); 2];
    for (mode, tree) in [(0, false), (1, true)] {
        if tree {
            unsafe { std::env::set_var("LATENT0_TREE_SPEC", "1") };
        }
        for prompt in prompts {
            let ids = p.tokenize(prompt).unwrap();
            let mut s = Session::start_shares_full(p, 3, Some(2), false, true, Duration::ZERO, &[], 1).unwrap();
            let __emb = s.embed(&ids).unwrap();
            let h = s.forward_fused(__emb, 0).unwrap();
            let logits = s.lm_head(h.last().unwrap()).unwrap();
            let cache = spec::draft_prefill(&other, &ids).unwrap();
            let mut seq = ids.clone();
            let out = spec::decode(&mut s, true, &mut seq, logits, 48, &[], Some((&other, cache)), &mut |_| Ok(())).unwrap();
            tot[mode].0 += out.stats.passes;
            tot[mode].1 += out.generated.len();
            s.finish().unwrap();
        }
        unsafe { std::env::remove_var("LATENT0_TREE_SPEC") };
    }
    eprintln!(
        "chain: {} passes for {} tokens ({:.2} tok/pass) | tree: {} passes for {} tokens ({:.2} tok/pass)",
        tot[0].0, tot[0].1, tot[0].1 as f64 / tot[0].0 as f64, tot[1].0, tot[1].1, tot[1].1 as f64 / tot[1].0 as f64
    );
}

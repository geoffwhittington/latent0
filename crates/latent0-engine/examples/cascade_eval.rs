//! Offline quality evaluation of EXPERIMENTAL cascade decoding against the target's own greedy
//! output, in plaintext on this machine (no workers, no network).
//!
//! The verified secret-sharing client reproduces the target's plaintext argmax (top-1 agreement
//! 100% in results/REPORT.md, with rare batch fixed-point near-ties), and it applies the same
//! acceptance rule (`latent0_engine::spec::accept`). So the token sequences here are the ones
//! the private client would produce. Speed is measured separately on the real stack; this tool
//! reports quality and the number of target passes (each pass costs (2·layers+2) worker rounds).
//!
//! cargo run --release -p latent0-engine --example cascade_eval -- \
//!   --target HuggingFaceTB/SmolLM2-360M-Instruct --draft HuggingFaceTB/SmolLM2-135M-Instruct \
//!   --k 3 --margins none,0.9,0.7,0.5,0.3 --tokens 48 --out results/cascade_runs/smollm2-360m.json

use anyhow::{Result, ensure};
use latent0::model::{KvCache, PublicModel, load_public_model};
use latent0_engine::spec::{accept, margin};
use std::time::Instant;

const PROMPTS: &[(&str, &str)] = &[
    ("code", "Write a Python function that returns the factorial of n."),
    ("code", "Write a JavaScript function that reverses a string."),
    ("code", "Fix the bug: def add(a, b): return a - b"),
    ("code", "Write a SQL query that counts users per country."),
    ("code", "Explain what this does: [x * 2 for x in range(10) if x % 2 == 0]"),
    ("code", "Write a Rust function that checks whether a number is prime."),
    ("code", "Write a bash command that counts lines in all .txt files."),
    ("code", "What is the time complexity of binary search and why?"),
    ("reasoning", "If a train travels 60 km in 45 minutes, what is its speed in km/h? Think step by step."),
    ("reasoning", "Alice is older than Bob. Bob is older than Carol. Who is the youngest? Explain."),
    ("reasoning", "A shirt costs $20 after a 20% discount. What was the original price?"),
    ("reasoning", "What is 17 times 23? Show your work."),
    ("reasoning", "If all cats are animals and some animals are black, are all cats black? Explain."),
    ("reasoning", "I have 3 apples, eat one, then buy 5 more. How many apples do I have?"),
    ("reasoning", "Which is larger: 2 to the power 10 or 10 to the power 3? Explain."),
    ("reasoning", "Sort these numbers from smallest to largest: 42, 7, 19, 3, 25."),
    ("general", "What is the capital of Australia?"),
    ("general", "Explain photosynthesis in two sentences."),
    ("general", "Give three tips for better sleep."),
    ("general", "What causes the seasons on Earth?"),
    ("general", "Translate 'good morning' into French and German."),
    ("general", "Summarize the plot of Romeo and Juliet in one sentence."),
    ("general", "What is the difference between weather and climate?"),
    ("general", "Name the planets of the solar system in order."),
];

fn chatml(model: &str, user: &str) -> String {
    let system = if model.starts_with("Qwen/") {
        "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
    } else {
        "You are a helpful AI assistant named SmolLM, trained by Hugging Face"
    };
    format!("<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
}

fn argmax(row: &[f32]) -> u32 {
    let mut b = 0;
    for (i, v) in row.iter().enumerate() {
        if *v > row[b] {
            b = i;
        }
    }
    b as u32
}

fn rows(t: &candle_core::Tensor) -> Result<Vec<Vec<f32>>> {
    Ok(t.to_vec2::<f32>()?)
}

fn stops(m: &PublicModel) -> Vec<u32> {
    ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "</s>"].iter().filter_map(|t| m.tokenizer.token_to_id(t)).collect()
}

/// The target's own greedy continuation (the reference output).
fn greedy(target: &PublicModel, prompt: &[u32], n: usize, stop: &[u32]) -> Result<Vec<u32>> {
    let mut c = target.new_cache();
    let mut lg = rows(&target.logits_cached(prompt, &mut c)?)?;
    let mut out = Vec::new();
    for _ in 0..n {
        let t = argmax(lg.last().unwrap());
        if stop.contains(&t) {
            break;
        }
        out.push(t);
        lg = rows(&target.logits_cached(&[t], &mut c)?)?;
    }
    Ok(out)
}

struct Sim {
    tokens: Vec<u32>,
    passes: usize,
    overrides: usize,
    accepted: usize,
}

/// The decode loop of `spec::decode` in plaintext: fixed-width passes of k+1 positions.
fn speculative(target: &PublicModel, draft: &PublicModel, prompt: &[u32], n: usize, k: usize, cascade: Option<f64>, stop: &[u32]) -> Result<Sim> {
    let (mut tc, mut dc): (KvCache, KvCache) = (target.new_cache(), draft.new_cache());
    let mut logits = rows(&target.logits_cached(prompt, &mut tc)?)?.pop().unwrap();
    let _ = draft.logits_cached(prompt, &mut dc)?;
    let mut seq = prompt.to_vec();
    let mut out = Vec::new();
    let (mut passes, mut overrides, mut accepted) = (0, 0, 0);
    loop {
        let next = argmax(&logits);
        if stop.contains(&next) || out.len() >= n {
            break;
        }
        out.push(next);
        seq.push(next);
        if out.len() >= n {
            break;
        }
        let start = seq.len() - 1;
        ensure!(dc.len() == start && tc.len() == start, "cache out of sync");
        let mut cand = Vec::with_capacity(k);
        let mut margins = Vec::with_capacity(k);
        let mut lg = rows(&draft.logits_cached(&[next], &mut dc)?)?.pop().unwrap();
        for _ in 0..k {
            let tok = argmax(&lg);
            margins.push(margin(&lg));
            cand.push(tok);
            lg = rows(&draft.logits_cached(&[tok], &mut dc)?)?.pop().unwrap();
        }
        let mut block = vec![next];
        block.extend(&cand);
        let lgs = rows(&target.logits_cached(&block, &mut tc)?)?;
        passes += 1;
        let targ: Vec<u32> = lgs.iter().map(|r| argmax(r)).collect();
        let (keep, _) = accept(&cand, &margins, &targ, cascade);
        let mut acc = 0;
        let mut stopped = false;
        while acc < keep {
            let tok = cand[acc];
            if targ[acc] != tok {
                overrides += 1;
            }
            if stop.contains(&tok) {
                stopped = true;
                break;
            }
            acc += 1;
            out.push(tok);
            seq.push(tok);
            if out.len() >= n {
                break;
            }
        }
        accepted += acc;
        tc.truncate(start + 1 + acc)?;
        dc.truncate(start + 1 + acc)?;
        if stopped || out.len() >= n {
            break;
        }
        logits = lgs[acc].clone();
    }
    out.truncate(n);
    Ok(Sim { tokens: out, passes, overrides, accepted })
}

fn arg(name: &str, default: &str) -> String {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == name).and_then(|i| a.get(i + 1)).cloned().unwrap_or_else(|| default.to_owned())
}

fn main() -> Result<()> {
    let target_id = arg("--target", "HuggingFaceTB/SmolLM2-360M-Instruct");
    let draft_id = arg("--draft", "HuggingFaceTB/SmolLM2-135M-Instruct");
    let k: usize = arg("--k", "3").parse()?;
    let n: usize = arg("--tokens", "48").parse()?;
    let limit: usize = arg("--prompts", "24").parse()?;
    let margins: Vec<Option<f64>> = arg("--margins", "none,0.9,0.7,0.5,0.3").split(',').map(|m| if m == "none" { None } else { m.parse().ok() }).collect();
    let out = arg("--out", "results/cascade_runs/eval.json");
    let t0 = Instant::now();
    let target = load_public_model(&target_id)?;
    let draft = load_public_model(&draft_id)?;
    let stop = stops(&target);
    let mut cases = Vec::new();
    for (cat, p) in PROMPTS.iter().take(limit) {
        let ids = target.tokenize(&chatml(&target_id, p))?;
        let reference = greedy(&target, &ids, n, &stop)?;
        let mut modes = Vec::new();
        for m in &margins {
            let s = speculative(&target, &draft, &ids, n, k, *m, &stop)?;
            let common = s.tokens.iter().zip(&reference).take_while(|(a, b)| a == b).count();
            let positional = s.tokens.iter().zip(&reference).filter(|(a, b)| a == b).count();
            let denom = reference.len().max(s.tokens.len()).max(1);
            modes.push(serde_json::json!({
                "cascade_margin": m,
                "exact_match": s.tokens == reference,
                "common_prefix": common,
                "positional_agreement": positional as f64 / denom as f64,
                "tokens": s.tokens.len(),
                "passes": s.passes,
                "accepted": s.accepted,
                "overrides": s.overrides,
                "text": target.decode(&s.tokens),
            }));
        }
        eprintln!("[{:>5.0}s] {cat}: {p}", t0.elapsed().as_secs_f64());
        cases.push(serde_json::json!({"category": cat, "prompt": p, "reference_tokens": reference.len(), "reference": target.decode(&reference), "modes": modes}));
    }
    // aggregate per mode and category
    let mut summary = Vec::new();
    for (mi, m) in margins.iter().enumerate() {
        for cat in ["all", "code", "reasoning", "general"] {
            let sel: Vec<&serde_json::Value> = cases.iter().filter(|c| cat == "all" || c["category"] == cat).collect();
            let get = |c: &serde_json::Value, k: &str| c["modes"][mi][k].as_f64().unwrap_or(0.0);
            let nn = sel.len() as f64;
            let tokens: f64 = sel.iter().map(|c| get(c, "tokens")).sum();
            let passes: f64 = sel.iter().map(|c| get(c, "passes")).sum();
            summary.push(serde_json::json!({
                "cascade_margin": m,
                "category": cat,
                "prompts": sel.len(),
                "exact_match_rate": sel.iter().filter(|c| c["modes"][mi]["exact_match"] == true).count() as f64 / nn,
                "mean_positional_agreement": sel.iter().map(|c| get(c, "positional_agreement")).sum::<f64>() / nn,
                "tokens": tokens,
                "target_passes": passes,
                "tokens_per_pass": if passes > 0.0 { tokens / passes } else { 0.0 },
                "overrides": sel.iter().map(|c| get(c, "overrides")).sum::<f64>(),
            }));
        }
    }
    let report = serde_json::json!({
        "target": target_id, "draft": draft_id, "k": k, "max_tokens": n,
        "note": "plaintext simulation of spec::decode's acceptance rule; greedy reference = target alone. One-token decoding = 1 pass per token.",
        "wall_s": t0.elapsed().as_secs_f64(), "summary": summary, "cases": cases,
    });
    if let Some(dir) = std::path::Path::new(&out).parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(&out, serde_json::to_string_pretty(&report)?)?;
    for s in &summary {
        if s["category"] == "all" || true {
            println!(
                "margin {:>5} {:>9}: exact {:>5.1}%  agreement {:>5.1}%  tokens/pass {:.2}  overrides {}",
                s["cascade_margin"].as_f64().map(|m| format!("{m}")).unwrap_or("exact".into()),
                s["category"].as_str().unwrap(),
                100.0 * s["exact_match_rate"].as_f64().unwrap(),
                100.0 * s["mean_positional_agreement"].as_f64().unwrap(),
                s["tokens_per_pass"].as_f64().unwrap(),
                s["overrides"]
            );
        }
    }
    println!("wrote {out}");
    Ok(())
}

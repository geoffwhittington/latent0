//! Offline estimate: acceptance of model-free prompt-lookup drafts on plaintext greedy chat
//! outputs (no workers). For each step, draft k tokens by matching the longest recent n-gram
//! (n = 3..1) earlier in prompt+output; count how many the greedy target would accept.
use std::time::Instant;

fn draft(seq: &[u32], k: usize) -> Vec<u32> {
    for n in (1..=3).rev() {
        if seq.len() <= n {
            continue;
        }
        let tail = &seq[seq.len() - n..];
        for start in (0..seq.len() - n).rev() {
            if &seq[start..start + n] == tail {
                let from = start + n;
                let d: Vec<u32> = seq[from..(from + k).min(seq.len())].to_vec();
                if !d.is_empty() {
                    return d;
                }
            }
        }
    }
    Vec::new()
}

fn main() -> anyhow::Result<()> {
    let public = latent0::model::load_public_model(&latent0_engine::model_id())?;
    let sys = "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n";
    let prompts = [
        "Explain in two sentences why the sky is blue.",
        "Write a short poem about rain.",
        "List three benefits of regular exercise.",
        "Summarize: Water covers most of Earth's surface. Sunlight warms the ocean and gives some liquid water enough energy to evaporate into the air. The vapor rises, cools, and condenses into clouds, and eventually falls as rain.",
        "What is the capital of France and what is it famous for?",
        "Write a Python function that returns the factorial of n.",
    ];
    let k: usize = std::env::var("K").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    let ntok = 48;
    let (mut passes, mut tokens, mut drafted) = (0usize, 0usize, 0usize);
    for p in prompts {
        let t = Instant::now();
        let text = format!("{sys}<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n");
        let ids = public.tokenize(&text)?;
        let mut seq = ids.clone();
        let mut out = Vec::new();
        while out.len() < ntok {
            let lg = public.baseline_logits(&seq)?;
            let row = lg.get(seq.len() - 1)?.to_vec1::<f32>()?;
            let next = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            out.push(next);
            seq.push(next);
        }
        // replay: a pass emits 1 token + accepted drafts
        let mut pos = 0;
        let (mut pp, mut dd) = (0, 0);
        while pos < out.len() {
            let ctx: Vec<u32> = ids.iter().chain(&out[..pos + 1]).cloned().collect();
            let d = draft(&ctx, k);
            dd += !d.is_empty() as usize;
            let mut acc = 0;
            for (i, &x) in d.iter().enumerate() {
                if pos + 1 + i < out.len() && out[pos + 1 + i] == x { acc += 1 } else { break }
            }
            pos += 1 + acc;
            pp += 1;
        }
        println!("{:.0}s passes {pp} for {} tokens ({:.2} tok/pass, drafts {dd}) | {:?}", t.elapsed().as_secs_f64(), out.len(), out.len() as f64 / pp as f64, public.decode(&out).chars().take(80).collect::<String>());
        passes += pp;
        tokens += out.len();
        drafted += dd;
    }
    println!("k={k}: {tokens} tokens in {passes} passes = {:.2} tokens/pass ({drafted} passes had a draft)", tokens as f64 / passes as f64);
    Ok(())
}

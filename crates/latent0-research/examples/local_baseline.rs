//! Plaintext local inference baseline (no privacy, no verification): KV-cached FP32 forward
//! with candle on this machine. The reference point the private, verified network is compared
//! against (results/model-scaling-analysis.md).
//!
//!   cargo run --release -p latent0 --example local_baseline -- MODEL_ID "prompt" TOKENS
//! Threads: RAYON_NUM_THREADS. Prints one JSON line.
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let model = a.get(1).cloned().unwrap_or_else(|| latent0::model::DEFAULT_MODEL_ID.into());
    let prompt = a.get(2).cloned().unwrap_or_else(|| "The capital of France is".into());
    let n: usize = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(32);
    let t = Instant::now();
    let m = latent0::model::load_public_model(&model)?;
    let load_s = t.elapsed().as_secs_f64();
    let ids = m.tokenize(&prompt)?;
    let mut c = m.new_cache();
    let argmax = |t: &candle_core::Tensor, row: usize| -> anyhow::Result<u32> {
        let r = t.get(row)?.to_vec1::<f32>()?;
        Ok(r.iter().enumerate().fold(0usize, |b, (i, v)| if *v > r[b] { i } else { b }) as u32)
    };
    let t = Instant::now();
    let lg = m.logits_cached(&ids, &mut c)?;
    let mut next = argmax(&lg, ids.len() - 1)?;
    let prefill_s = t.elapsed().as_secs_f64();
    let mut out = vec![next];
    let t = Instant::now();
    for _ in 1..n {
        let lg = m.logits_cached(&[next], &mut c)?;
        next = argmax(&lg, 0)?;
        out.push(next);
    }
    let decode_s = t.elapsed().as_secs_f64();
    println!(
        "{}",
        serde_json::json!({
            "model": model, "params": m.transformer.param_count() + m.embed.elem_count() + m.lm_head.as_ref().map_or(0, |t| t.elem_count()), "prompt_tokens": ids.len(), "generated": out.len(),
            "load_s": load_s, "prefill_s": prefill_s, "decode_s_per_token": decode_s / (n.max(2) - 1) as f64,
            "threads": std::env::var("RAYON_NUM_THREADS").ok(), "text": m.decode(&out),
        })
    );
    Ok(())
}

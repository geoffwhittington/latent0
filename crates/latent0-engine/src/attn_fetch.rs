//! Fetch only the attention projections of a public Hugging Face checkpoint with HTTP range
//! requests (the safetensors header, then just the q/k/v/o tensors' byte ranges), so the hosted
//! API can run attention itself without downloading the whole model (Qwen2.5-7B: ~1.6 GB of
//! 15 GB; 72B: ~24 GB of 145 GB). Public weights only; nothing about requests is sent.

use anyhow::{bail, ensure, Context, Result};
use candle_core::{Device, Tensor};
use latent0::model::Config;
use std::collections::HashMap;
use std::io::Read;

fn base() -> String {
    std::env::var("HF_ENDPOINT").ok().filter(|v| !v.trim().is_empty()).unwrap_or_else(|| "https://huggingface.co".into()).trim_end_matches('/').to_owned()
}

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new().timeout_connect(std::time::Duration::from_secs(10)).timeout_read(std::time::Duration::from_secs(120)).build()
}

fn url(model_id: &str, file: &str) -> String {
    format!("{}/{model_id}/resolve/main/{file}", base())
}

fn get_range(agent: &ureq::Agent, url: &str, start: u64, end_incl: u64) -> Result<Vec<u8>> {
    let r = agent.get(url).set("Range", &format!("bytes={start}-{end_incl}")).call().with_context(|| format!("range request {url}"))?;
    ensure!(r.status() == 206, "{url}: server ignored the range request (HTTP {})", r.status());
    let want = (end_incl - start + 1) as usize;
    let mut buf = Vec::with_capacity(want);
    r.into_reader().take(want as u64).read_to_end(&mut buf)?;
    ensure!(buf.len() == want, "{url}: short range read ({} of {want} bytes)", buf.len());
    Ok(buf)
}

struct Entry {
    dtype: String,
    shape: Vec<usize>,
    /// absolute byte range in the file
    start: u64,
    end: u64,
}

fn header(agent: &ureq::Agent, url: &str) -> Result<HashMap<String, Entry>> {
    let n = u64::from_le_bytes(get_range(agent, url, 0, 7)?.try_into().unwrap());
    ensure!(n > 0 && n < 100 << 20, "{url}: implausible safetensors header length {n}");
    let h: serde_json::Value = serde_json::from_slice(&get_range(agent, url, 8, 8 + n - 1)?)?;
    let mut out = HashMap::new();
    for (k, v) in h.as_object().context("safetensors header")? {
        if k == "__metadata__" {
            continue;
        }
        let offs = v["data_offsets"].as_array().context("data_offsets")?;
        let (a, b) = (offs[0].as_u64().context("offset")?, offs[1].as_u64().context("offset")?);
        out.insert(
            k.clone(),
            Entry {
                dtype: v["dtype"].as_str().unwrap_or_default().to_owned(),
                shape: v["shape"].as_array().context("shape")?.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect(),
                start: 8 + n + a,
                end: 8 + n + b,
            },
        );
    }
    Ok(out)
}

fn to_f32(dtype: &str, bytes: &[u8]) -> Result<Vec<f32>> {
    Ok(match dtype {
        "BF16" => bytes.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
        "F16" => bytes.chunks_exact(2).map(|c| half_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        "F32" => bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        other => bail!("attention tensor dtype {other} is not supported by the range loader"),
    })
}

fn half_to_f32(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as u32, (h & 0x3ff) as u32);
    let bits = match (e, m) {
        (0, 0) => s << 31,
        (0, _) => {
            // subnormal: renormalise
            let mut e = 127 - 15 + 1;
            let mut m = m;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            (s << 31) | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
        (0x1f, _) => (s << 31) | (0xff << 23) | (m << 13),
        _ => (s << 31) | ((e + 127 - 15) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

/// Tensor names of one layer's attention projections: (stage-1 parts in order, o_proj).
fn names(cfg: &Config, i: usize) -> Result<(Vec<String>, String)> {
    let p = format!("model.layers.{i}.self_attn.");
    ensure!(cfg.mla.is_none(), "MLA checkpoints (FP8, latent projections) use the cached-checkpoint path");
    Ok((vec![format!("{p}q_proj.weight"), format!("{p}k_proj.weight"), format!("{p}v_proj.weight")], format!("{p}o_proj.weight")))
}

/// Bytes the range loader would download for `cfg`'s attention projections (bf16 checkpoints).
pub fn attention_fetch_bytes(cfg: &Config) -> u64 {
    latent0::model::attention_projection_f32_bytes(cfg) / 2
}

/// Download only the attention projections of `model_id` (`[out, in]` f32 per layer, the layout
/// of [`latent0::model::load_attention_projections`]).
pub fn fetch_attention_projections(model_id: &str, cfg: &Config) -> Result<Vec<(Tensor, Tensor)>> {
    let mut wanted: Vec<(usize, Vec<String>, String)> = Vec::new();
    for i in 0..cfg.num_hidden_layers {
        let (s1, o) = names(cfg, i)?;
        wanted.push((i, s1, o));
    }
    fetch_pairs(model_id, wanted)
}

/// Whole dense layers `0..k` (local layers on the trusted client): attention `(qkv, o)` and MLP
/// `([gate|up], down)` per layer, `[out, in]` f32, by range requests.
#[allow(clippy::type_complexity)]
pub fn fetch_layer_projections(model_id: &str, cfg: &Config, k: usize) -> Result<(Vec<(Tensor, Tensor)>, Vec<(Tensor, Tensor)>)> {
    ensure!(cfg.moe.is_none(), "local layers: dense models only");
    let k = k.min(cfg.num_hidden_layers);
    let mut attn = Vec::new();
    let mut mlp = Vec::new();
    for i in 0..k {
        let (s1, o) = names(cfg, i)?;
        attn.push((i, s1, o));
        let p = format!("model.layers.{i}.mlp.");
        mlp.push((i, vec![format!("{p}gate_proj.weight"), format!("{p}up_proj.weight")], format!("{p}down_proj.weight")));
    }
    Ok((fetch_pairs(model_id, attn)?, fetch_pairs(model_id, mlp)?))
}

/// Bytes the range loader downloads for `k` whole dense layers (bf16 checkpoints).
pub fn layer_fetch_bytes(cfg: &Config, k: usize) -> u64 {
    latent0::model::layer_f32_bytes(cfg) / 2 * k as u64
}

/// Per entry `(index, stage-1 tensor names concatenated along rows, second tensor name)`.
fn fetch_pairs(model_id: &str, wanted: Vec<(usize, Vec<String>, String)>) -> Result<Vec<(Tensor, Tensor)>> {
    ensure!(!model_id.contains("..") && model_id.split('/').count() == 2, "bad model id {model_id}");
    let agent = agent();
    // tensor -> file
    let files: HashMap<String, String> = match agent.get(&url(model_id, "model.safetensors.index.json")).call() {
        Ok(r) => {
            let idx: serde_json::Value = serde_json::from_reader(r.into_reader())?;
            idx["weight_map"].as_object().context("weight_map")?.iter().map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_owned())).collect()
        }
        Err(ureq::Error::Status(404, _)) => HashMap::new(),
        Err(e) => return Err(e).context("safetensors index"),
    };
    let file_of = |t: &str| files.get(t).cloned().unwrap_or_else(|| "model.safetensors".into());
    let mut needed_files: Vec<String> = wanted.iter().flat_map(|(_, s, o)| s.iter().chain(std::iter::once(o)).map(|t| file_of(t))).collect();
    needed_files.sort();
    needed_files.dedup();
    let mut headers: HashMap<String, HashMap<String, Entry>> = HashMap::new();
    for f in &needed_files {
        headers.insert(f.clone(), header(&agent, &url(model_id, f))?);
    }
    let fetch = |name: &str| -> Result<Tensor> {
        let f = file_of(name);
        let e = headers.get(&f).and_then(|h| h.get(name)).with_context(|| format!("{name} not in {f}"))?;
        let bytes = get_range(&agent, &url(model_id, &f), e.start, e.end - 1)?;
        let v = to_f32(&e.dtype, &bytes)?;
        ensure!(v.len() == e.shape.iter().product::<usize>(), "{name}: size mismatch");
        Ok(Tensor::from_vec(v, e.shape.clone(), &Device::Cpu)?)
    };
    // a few layers at a time in parallel (each tensor is one range request)
    let threads = std::env::var("LATENT0_ATTN_FETCH_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(16usize).max(1);
    let base_index = wanted.first().map(|w| w.0).unwrap_or(0);
    let mut out: Vec<Option<(Tensor, Tensor)>> = (0..wanted.len()).map(|_| None).collect();
    for chunk in wanted.chunks(threads) {
        let got: Vec<Result<(usize, Tensor, Tensor)>> = std::thread::scope(|sc| {
            let hs: Vec<_> = chunk
                .iter()
                .map(|(i, s1, o)| {
                    let fetch = &fetch;
                    sc.spawn(move || -> Result<(usize, Tensor, Tensor)> {
                        let parts = s1.iter().map(|n| fetch(n)).collect::<Result<Vec<_>>>()?;
                        Ok((*i, Tensor::cat(&parts.iter().collect::<Vec<_>>(), 0)?, fetch(o)?))
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(anyhow::anyhow!("fetch thread panicked")))).collect()
        });
        for g in got {
            let (i, s1, o) = g?;
            out[i - base_index] = Some((s1, o));
        }
    }
    out.into_iter().map(|x| x.context("missing layer")).collect()
}

#[cfg(test)]
mod tests {
    /// Network: the range-fetched projections equal the ones loaded from the full checkpoint.
    /// `LATENT0_ATTN_FETCH_TEST_MODEL` picks another cached model (e.g. a multi-file one).
    #[test]
    #[ignore]
    fn range_fetch_equals_full_checkpoint_load() {
        let id = std::env::var("LATENT0_ATTN_FETCH_TEST_MODEL").unwrap_or_else(|_| "Qwen/Qwen2.5-0.5B-Instruct".into());
        let id = id.as_str();
        let files = latent0::model::cached_model_files(id).expect("cached checkpoint for the reference");
        let cfg = latent0::model::load_config(&files).unwrap();
        let full = latent0::model::load_attention_projections(&files, &cfg).unwrap();
        let t = std::time::Instant::now();
        let got = super::fetch_attention_projections(id, &cfg).unwrap();
        eprintln!("fetched {} layers ({} MB) in {:.1}s", got.len(), super::attention_fetch_bytes(&cfg) / 1_000_000, t.elapsed().as_secs_f64());
        assert_eq!(got.len(), full.len());
        for ((a1, a2), (b1, b2)) in got.iter().zip(&full) {
            assert_eq!(a1.to_vec2::<f32>().unwrap(), b1.to_vec2::<f32>().unwrap());
            assert_eq!(a2.to_vec2::<f32>().unwrap(), b2.to_vec2::<f32>().unwrap());
        }
    }

    #[test]
    fn half_floats_convert_exactly() {
        for (h, f) in [(0x3c00u16, 1.0f32), (0xc000, -2.0), (0x0000, 0.0), (0x3555, 0.33325195), (0x0001, 5.9604645e-8), (0x7bff, 65504.0)] {
            assert_eq!(super::half_to_f32(h), f, "{h:#x}");
        }
    }
}

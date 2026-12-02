//! Plaintext: range of layer-0 MLP gate pre-activations for the test prompts (sizes the SiLU polynomial interval).
fn main() -> anyhow::Result<()> {
    let p = latent0::model::load_public_model(&latent0_engine::model_id())?;
    for (_, t) in latent0::benchmark::PROMPTS.iter() {
        let ids = p.tokenize(t)?;
        let x = p.embed_ids(&ids)?;
        let l = &p.transformer.layers[0];
        let c = p.transformer.ctx(ids.len())?;
        let h = (&x + p.transformer.attention(l, &latent0::model::rms_norm(&x, &l.attn_norm, 1e-5)?, &c)?)?;
        let n = latent0::model::rms_norm(&h, &l.mlp_norm, 1e-5)?;
        let g = n.matmul(&l.gate.t()?)?;
        let u = n.matmul(&l.up.t()?)?;
        let gm = g.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
        let um = u.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
        let nm = n.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
        println!("max|norm in| {nm:.2}  max|gate| {gm:.2}  max|up| {um:.2}");
    }
    Ok(())
}

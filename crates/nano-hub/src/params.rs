//! Parameter counts derived from `config.json`.
//!
//! Only for architectures whose tensor layout we know exactly (dense Llama-like
//! decoders); anything else stays "unknown" rather than a guess. The formula is checked
//! against the real safetensors headers of SmolLM2-135M, Qwen2.5-0.5B and Qwen3-0.6B in
//! the tests (exact match).
//!
//! The result is the *logical* count: a tied `lm_head` counts once. Hub-reported
//! (`safetensors.total`) and header-counted numbers count *stored* tensors, so a checkpoint
//! that stores a tied head anyway (Qwen3-0.6B: 751.6M stored vs 596.0M logical) differs.

use nano_tensor::HfConfig;

/// Families whose layout [`dense_params`] knows: `model_type` → (q/k/v bias, q/k norm).
fn family(model_type: &str) -> Option<(bool, bool)> {
    match model_type {
        "llama" | "mistral" => Some((false, false)),
        // Qwen2 always has q/k/v biases (the config does not say so).
        "qwen2" => Some((true, false)),
        // Qwen3 has per-head RMSNorm on q and k, no biases.
        "qwen3" => Some((false, true)),
        _ => None,
    }
}

/// Exact parameter count of a dense Llama-family decoder from its config, or `None`
/// when the family is unknown, the model is MoE, or a field is missing.
pub fn dense_params(c: &HfConfig) -> Option<u64> {
    if c.moe.is_some() {
        return None;
    }
    let (qkv_bias, qk_norm) = family(c.model_type.as_deref()?)?;
    let qkv_bias = qkv_bias || c.attention_bias;
    let h = c.hidden_size?;
    let layers = c.num_hidden_layers?;
    let heads = c.num_attention_heads?;
    let kv = c.num_key_value_heads?;
    let hd = c.effective_head_dim()?;
    let inter = c.intermediate_size?;
    let vocab = c.vocab_size?;
    let q = heads.checked_mul(hd)?;
    let kvd = kv.checked_mul(hd)?;
    let mut layer = h.checked_mul(q)? + 2 * h.checked_mul(kvd)? + q.checked_mul(h)?;
    if qkv_bias {
        layer += q + 2 * kvd;
    }
    if qk_norm {
        layer += 2 * hd;
    }
    layer += 3 * h.checked_mul(inter)?; // gate, up, down
    layer += 2 * h; // input + post-attention RMSNorm
    let embed = vocab.checked_mul(h)?;
    let head = if c.tie_word_embeddings { 0 } else { embed };
    layers.checked_mul(layer)?.checked_add(embed)?.checked_add(head)?.checked_add(h)
}

/// Estimated parameters active per token for a Mixture-of-Experts config, given the total
/// parameter count: total minus the experts that are not routed to. Assumes every layer
/// is MoE with SwiGLU experts of `moe_intermediate_size` (dense first layers and other
/// variations make it approximate — callers mark it as an estimate).
pub fn moe_active_estimate(c: &HfConfig, total: u64) -> Option<u64> {
    let moe = c.moe.as_ref()?;
    let h = c.hidden_size?;
    let layers = c.num_hidden_layers?;
    let inter = moe.expert_intermediate_size.or(c.intermediate_size)?;
    let per_expert = 3u64.checked_mul(h)?.checked_mul(inter)?;
    let idle = u64::from(moe.num_experts.checked_sub(moe.experts_per_token)?);
    let inactive = layers.checked_mul(idle)?.checked_mul(per_expert)?;
    total.checked_sub(inactive)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nano_tensor::SafetensorsModel;
    use std::path::PathBuf;

    #[test]
    fn smollm2_config_matches_hub_report() {
        let c = HfConfig::from_json(include_str!("../tests/fixtures/hf_config_smollm2.json")).unwrap();
        // HF reports `safetensors.total = 134515008` for this model (fixture hf_details_smollm2.json).
        assert_eq!(dense_params(&c), Some(134_515_008));
    }

    #[test]
    fn unknown_family_and_moe_stay_unknown() {
        let c = HfConfig::from_json(r#"{"model_type":"gpt2","hidden_size":8}"#).unwrap();
        assert_eq!(dense_params(&c), None);
        let m = HfConfig::from_json(
            r#"{"model_type":"qwen3_moe","hidden_size":2048,"num_hidden_layers":48,"num_attention_heads":32,
            "num_experts":128,"num_experts_per_tok":8,"moe_intermediate_size":768}"#,
        )
        .unwrap();
        assert_eq!(dense_params(&m), None);
        // Qwen3-30B-A3B: 30.5B total → ~3.3B active (the model card says 3.3B activated).
        let active = moe_active_estimate(&m, 30_532_122_624).unwrap();
        assert!((3.0e9..3.6e9).contains(&(active as f64)), "{active}");
    }

    /// Exact match against the headers of the shared research models, when present.
    #[test]
    fn matches_local_research_models_when_present() {
        let root =
            std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default().join(".cache/jafari-nano/research-models");
        let mut checked = 0;
        for name in ["SmolLM2-135M", "Qwen2.5-0.5B", "Qwen3-0.6B"] {
            let dir = root.join(name);
            if !dir.join("config.json").is_file() {
                continue;
            }
            let c = HfConfig::from_file(&dir.join("config.json")).unwrap();
            let m = SafetensorsModel::open(&dir).unwrap();
            let stored: u64 = m.tensors().iter().map(|t| t.numel()).sum();
            // Qwen3-0.6B stores `lm_head.weight` although it is tied to the embeddings:
            // the logical count has it once (HF's `safetensors.total` counts it twice).
            let duplicate = if c.tie_word_embeddings { m.get("lm_head.weight").map_or(0, |t| t.numel()) } else { 0 };
            assert_eq!(dense_params(&c), Some(stored - duplicate), "{name}");
            checked += 1;
        }
        eprintln!("checked {checked} local research models");
    }
}

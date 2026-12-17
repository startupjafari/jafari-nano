//! The architecture-relevant subset of a Hugging Face `config.json`.
//!
//! Field names differ between families (`num_local_experts` vs `num_experts`,
//! `n_routed_experts`, …); this struct normalizes the common ones and keeps the raw JSON
//! for adapters that need more. Multimodal configs nest the language model under
//! `text_config`; [`HfConfig::from_json`] reads that when the top level lacks the fields.

use nano_core::{NanoError, NanoResult};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Mixture-of-Experts parameters, when the config declares experts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoeConfig {
    pub num_experts: u32,
    pub experts_per_token: u32,
    pub expert_intermediate_size: Option<u64>,
    pub shared_experts: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HfConfig {
    /// First entry of `architectures` (e.g. `LlamaForCausalLM`).
    pub architecture: Option<String>,
    /// `model_type` (e.g. `llama`, `qwen2`, `qwen3`, `mistral`).
    pub model_type: Option<String>,
    pub hidden_size: Option<u64>,
    pub intermediate_size: Option<u64>,
    pub num_hidden_layers: Option<u64>,
    pub num_attention_heads: Option<u64>,
    pub num_key_value_heads: Option<u64>,
    pub head_dim: Option<u64>,
    pub vocab_size: Option<u64>,
    pub max_position_embeddings: Option<u64>,
    pub rope_theta: Option<f64>,
    pub rms_norm_eps: Option<f64>,
    pub tie_word_embeddings: bool,
    pub attention_bias: bool,
    /// `torch_dtype` / `dtype` (e.g. `bfloat16`).
    pub torch_dtype: Option<String>,
    pub bos_token_id: Option<u64>,
    pub eos_token_ids: Vec<u64>,
    pub moe: Option<MoeConfig>,
    /// The whole original JSON (top level), for adapters.
    pub raw: serde_json::Value,
}

/// `config.json` files above this size are refused (real ones are a few KiB; the
/// largest multimodal configs stay under 1 MiB).
pub const MAX_CONFIG_BYTES: u64 = 16 << 20;

impl HfConfig {
    pub fn from_file(path: &Path) -> NanoResult<Self> {
        let text = crate::io::read_to_string_capped(path, MAX_CONFIG_BYTES)?;
        Self::from_json(&text).map_err(|e| NanoError::Integrity(format!("{}: {e}", path.display())))
    }

    pub fn from_json(text: &str) -> NanoResult<Self> {
        let raw: serde_json::Value =
            serde_json::from_str(text).map_err(|e| NanoError::InvalidInput(format!("config.json: {e}")))?;
        if !raw.is_object() {
            return Err(NanoError::InvalidInput("config.json is not an object".into()));
        }
        let top = &raw;
        // Multimodal wrappers keep the LM under text_config.
        let lm = match top.get("text_config") {
            Some(t) if t.is_object() && top.get("hidden_size").is_none() => t,
            _ => top,
        };
        let u = |k: &str| {
            lm.get(k).and_then(serde_json::Value::as_u64).or_else(|| top.get(k).and_then(serde_json::Value::as_u64))
        };
        let f = |k: &str| {
            lm.get(k).and_then(serde_json::Value::as_f64).or_else(|| top.get(k).and_then(serde_json::Value::as_f64))
        };
        let b = |k: &str| {
            lm.get(k).and_then(serde_json::Value::as_bool).or_else(|| top.get(k).and_then(serde_json::Value::as_bool))
        };
        let s = |k: &str| {
            lm.get(k)
                .and_then(serde_json::Value::as_str)
                .or_else(|| top.get(k).and_then(serde_json::Value::as_str))
                .map(str::to_string)
        };
        let eos_token_ids = match lm.get("eos_token_id").or_else(|| top.get("eos_token_id")) {
            Some(serde_json::Value::Number(n)) => n.as_u64().into_iter().collect(),
            Some(serde_json::Value::Array(a)) => a.iter().filter_map(serde_json::Value::as_u64).collect(),
            _ => Vec::new(),
        };
        let experts = u("num_local_experts").or_else(|| u("num_experts")).or_else(|| u("n_routed_experts"));
        let moe = experts.filter(|&n| n > 1).map(|n| MoeConfig {
            num_experts: n as u32,
            experts_per_token: u("num_experts_per_tok").or_else(|| u("moe_top_k")).unwrap_or(1) as u32,
            expert_intermediate_size: u("moe_intermediate_size"),
            shared_experts: u("n_shared_experts").or_else(|| u("num_shared_experts")).map(|v| v as u32),
        });
        Ok(Self {
            architecture: top
                .get("architectures")
                .and_then(|a| a.as_array())
                .and_then(|a| a.first())
                .and_then(serde_json::Value::as_str)
                .map(str::to_string),
            model_type: s("model_type"),
            hidden_size: u("hidden_size"),
            intermediate_size: u("intermediate_size"),
            num_hidden_layers: u("num_hidden_layers"),
            num_attention_heads: u("num_attention_heads"),
            num_key_value_heads: u("num_key_value_heads").or_else(|| u("num_attention_heads")),
            head_dim: u("head_dim"),
            vocab_size: u("vocab_size"),
            max_position_embeddings: u("max_position_embeddings"),
            rope_theta: f("rope_theta"),
            rms_norm_eps: f("rms_norm_eps"),
            tie_word_embeddings: b("tie_word_embeddings").unwrap_or(false),
            attention_bias: b("attention_bias").unwrap_or(false),
            torch_dtype: s("torch_dtype").or_else(|| s("dtype")),
            bos_token_id: u("bos_token_id"),
            eos_token_ids,
            moe,
            raw,
        })
    }

    /// Head dimension: explicit `head_dim` or `hidden_size / num_attention_heads`.
    pub fn effective_head_dim(&self) -> Option<u64> {
        self.head_dim.or_else(|| match (self.hidden_size, self.num_attention_heads) {
            (Some(h), Some(n)) if n > 0 => Some(h / n),
            _ => None,
        })
    }

    /// KV-cache bytes per token for an element size (2 for f16), all layers.
    pub fn kv_bytes_per_token(&self, elem_bytes: u64) -> Option<u64> {
        Some(2 * self.num_hidden_layers? * self.num_key_value_heads? * self.effective_head_dim()? * elem_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn llama_style_config() {
        let c = HfConfig::from_json(
            r#"{"architectures":["LlamaForCausalLM"],"model_type":"llama","hidden_size":576,"intermediate_size":1536,
            "num_hidden_layers":30,"num_attention_heads":9,"num_key_value_heads":3,"vocab_size":49152,
            "max_position_embeddings":8192,"rope_theta":100000.0,"rms_norm_eps":1e-5,"tie_word_embeddings":true,
            "torch_dtype":"bfloat16","eos_token_id":[0,2]}"#,
        )
        .unwrap();
        assert_eq!(c.architecture.as_deref(), Some("LlamaForCausalLM"));
        assert_eq!(c.effective_head_dim(), Some(64));
        assert_eq!(c.kv_bytes_per_token(2), Some(2 * 30 * 3 * 64 * 2));
        assert_eq!(c.eos_token_ids, vec![0, 2]);
        assert!(c.tie_word_embeddings && c.moe.is_none());
    }

    #[test]
    fn moe_and_nested_text_config() {
        let c = HfConfig::from_json(
            r#"{"architectures":["X"],"text_config":{"hidden_size":2048,"num_hidden_layers":4,"num_attention_heads":16,
            "num_experts":64,"num_experts_per_tok":8,"moe_intermediate_size":768}}"#,
        )
        .unwrap();
        assert_eq!(c.hidden_size, Some(2048));
        let moe = c.moe.unwrap();
        assert_eq!((moe.num_experts, moe.experts_per_token, moe.expert_intermediate_size), (64, 8, Some(768)));
        assert_eq!(c.num_key_value_heads, Some(16));
    }
}

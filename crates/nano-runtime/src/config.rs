//! Architecture adapter: which HF configs this runtime runs, normalized to one struct.
//!
//! Supported: dense decoder-only `LlamaForCausalLM`, `Qwen2ForCausalLM`, `Qwen3ForCausalLM`
//! with SiLU-gated MLP, RMSNorm, rotate-half RoPE without scaling. Everything else —
//! MoE, multimodal wrappers, sliding-window attention, RoPE scaling (linear, dynamic,
//! YaRN, llama3, longrope), partial rotary — is refused with `NanoError::Unsupported`
//! instead of being run with silently wrong numerics.

use nano_core::{NanoError, NanoResult};
use nano_tensor::HfConfig;
use std::path::Path;

/// Bounds on config values so a hostile `config.json` cannot drive huge allocations.
const MAX_DIM: u64 = 1 << 17;
const MAX_LAYERS: u64 = 1024;
const MAX_VOCAB: u64 = 1 << 22;

/// Model family. The forward pass differs only in details:
/// Qwen2 has q/k/v biases, Qwen3 has per-head RMSNorm on q and k and an explicit
/// `head_dim`; Llama checkpoints may have biases when `attention_bias` is set.
/// Biases are taken from the checkpoint whenever present, for every family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    Llama,
    Qwen2,
    Qwen3,
}

impl Arch {
    pub fn name(self) -> &'static str {
        match self {
            Arch::Llama => "LlamaForCausalLM",
            Arch::Qwen2 => "Qwen2ForCausalLM",
            Arch::Qwen3 => "Qwen3ForCausalLM",
        }
    }
}

/// Normalized architecture parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub arch: Arch,
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub max_positions: usize,
    pub rope_theta: f64,
    pub rms_eps: f32,
    pub tie_embeddings: bool,
    pub bos: Option<u32>,
    pub eos: Vec<u32>,
}

impl ModelConfig {
    /// Read `config.json` from a model directory.
    pub fn from_dir(dir: &Path) -> NanoResult<Self> {
        Self::from_hf(&HfConfig::from_file(&dir.join("config.json"))?)
    }

    pub fn from_hf(c: &HfConfig) -> NanoResult<Self> {
        let unsupported = |m: String| Err(NanoError::Unsupported(m));
        let arch_name = c.architecture.as_deref().unwrap_or("<none>");
        let arch = match arch_name {
            "LlamaForCausalLM" => Arch::Llama,
            "Qwen2ForCausalLM" => Arch::Qwen2,
            "Qwen3ForCausalLM" => Arch::Qwen3,
            other => {
                return unsupported(format!(
                    "architecture {other} in the Jafari runtime (supported: LlamaForCausalLM, Qwen2ForCausalLM, \
                     Qwen3ForCausalLM; other models run through llama.cpp)"
                ));
            }
        };
        if let Some(moe) = &c.moe {
            return unsupported(format!("Mixture-of-Experts ({} experts) in the Jafari runtime", moe.num_experts));
        }
        let raw = &c.raw;
        if raw.get("text_config").is_some() || raw.get("vision_config").is_some() {
            return unsupported("multimodal checkpoints in the Jafari runtime".into());
        }
        if let Some(act) = raw.get("hidden_act").and_then(|v| v.as_str())
            && act != "silu"
        {
            return unsupported(format!("hidden_act {act:?} (only silu)"));
        }
        match raw.get("rope_scaling") {
            None | Some(serde_json::Value::Null) => {}
            Some(v) => {
                let kind = v.get("rope_type").or_else(|| v.get("type")).and_then(|t| t.as_str()).unwrap_or("<unknown>");
                if kind != "default" {
                    return unsupported(format!("rope_scaling type {kind:?} (only none/default)"));
                }
            }
        }
        if let Some(f) = raw.get("partial_rotary_factor").and_then(|v| v.as_f64())
            && (f - 1.0).abs() > 1e-9
        {
            return unsupported(format!("partial_rotary_factor {f}"));
        }
        if raw.get("use_sliding_window").and_then(|v| v.as_bool()) == Some(true) {
            return unsupported("sliding-window attention".into());
        }
        let need = |v: Option<u64>, field: &str, max: u64| -> NanoResult<usize> {
            match v {
                Some(x) if x > 0 && x <= max => Ok(x as usize),
                Some(x) => Err(NanoError::Integrity(format!("config.json: {field} = {x} is out of range"))),
                None => Err(NanoError::Integrity(format!("config.json: missing {field}"))),
            }
        };
        let hidden = need(c.hidden_size, "hidden_size", MAX_DIM)?;
        let heads = need(c.num_attention_heads, "num_attention_heads", 4096)?;
        let kv_heads = need(c.num_key_value_heads, "num_key_value_heads", 4096)?;
        let head_dim = need(c.effective_head_dim(), "head_dim", 4096)?;
        if !heads.is_multiple_of(kv_heads) || !head_dim.is_multiple_of(2) {
            return Err(NanoError::Integrity(format!(
                "config.json: {heads} heads / {kv_heads} kv heads / head_dim {head_dim} are inconsistent"
            )));
        }
        let rope_theta = c.rope_theta.unwrap_or(10_000.0);
        let rms_eps = c.rms_norm_eps.unwrap_or(1e-6) as f32;
        if !(rope_theta.is_finite() && rope_theta > 1.0 && rms_eps.is_finite() && rms_eps >= 0.0) {
            return Err(NanoError::Integrity(format!("config.json: rope_theta {rope_theta} / rms_norm_eps {rms_eps}")));
        }
        Ok(Self {
            arch,
            hidden,
            intermediate: need(c.intermediate_size, "intermediate_size", MAX_DIM)?,
            layers: need(c.num_hidden_layers, "num_hidden_layers", MAX_LAYERS)?,
            heads,
            kv_heads,
            head_dim,
            vocab: need(c.vocab_size, "vocab_size", MAX_VOCAB)?,
            max_positions: c.max_position_embeddings.unwrap_or(2048).clamp(1, 1 << 24) as usize,
            rope_theta,
            rms_eps,
            tie_embeddings: c.tie_word_embeddings,
            bos: c.bos_token_id.and_then(|v| u32::try_from(v).ok()),
            eos: c.eos_token_ids.iter().filter_map(|&v| u32::try_from(v).ok()).collect(),
        })
    }

    /// Width of the query projection (`heads × head_dim`, ≠ hidden for Qwen3).
    pub fn q_dim(&self) -> usize {
        self.heads * self.head_dim
    }

    /// Width of the key/value projections.
    pub fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(extra: &str) -> NanoResult<ModelConfig> {
        let json = format!(
            r#"{{"architectures":["Qwen3ForCausalLM"],"hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,
            "num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"vocab_size":100,"rope_theta":1000000,
            "rms_norm_eps":1e-6,"tie_word_embeddings":true,"eos_token_id":[1,2]{extra}}}"#
        );
        ModelConfig::from_hf(&HfConfig::from_json(&json).unwrap())
    }

    #[test]
    fn qwen3_with_explicit_head_dim() {
        let c = cfg(r#","rope_scaling":null"#).unwrap();
        assert_eq!((c.arch, c.q_dim(), c.kv_dim(), c.eos.clone()), (Arch::Qwen3, 128, 64, vec![1, 2]));
    }

    #[test]
    fn unsupported_features_are_refused() {
        for extra in [
            r#","rope_scaling":{"rope_type":"yarn","factor":4.0}"#,
            r#","rope_scaling":{"type":"linear","factor":2.0}"#,
            r#","num_experts":8,"num_experts_per_tok":2"#,
            r#","use_sliding_window":true"#,
            r#","hidden_act":"gelu""#,
            r#","partial_rotary_factor":0.5"#,
        ] {
            assert!(matches!(cfg(extra), Err(NanoError::Unsupported(_))), "{extra}");
        }
        assert!(cfg(r#","rope_scaling":{"rope_type":"default"}"#).is_ok());
        let other = HfConfig::from_json(r#"{"architectures":["MixtralForCausalLM"],"hidden_size":8}"#).unwrap();
        assert!(matches!(ModelConfig::from_hf(&other), Err(NanoError::Unsupported(_))));
    }

    #[test]
    fn inconsistent_shapes_are_integrity_errors() {
        let bad = HfConfig::from_json(
            r#"{"architectures":["LlamaForCausalLM"],"hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,
            "num_attention_heads":3,"num_key_value_heads":2,"vocab_size":100}"#,
        )
        .unwrap();
        assert!(matches!(ModelConfig::from_hf(&bad), Err(NanoError::Integrity(_))));
    }
}

//! What the optimizer needs to know about a model, from GGUF metadata (`nano-infer`).

use nano_core::{ModelId, ModelSpec, NanoError, NanoResult, NeuralTier};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelProfile {
    /// Registry id (`nano_infer::registry::id_from_file_name`), e.g. `qwen3.5-0.8b-q4_k_m`.
    pub id: String,
    pub file: Option<PathBuf>,
    pub sha256: Option<String>,
    pub size_bytes: u64,
    pub architecture: Option<String>,
    pub quantization: Option<String>,
    pub parameters: Option<u64>,
    pub context_length: Option<u32>,
    /// f16 KV bytes per token of context (hybrid models store KV in part of the layers).
    pub kv_bytes_per_token: Option<u64>,
    pub tier: Option<NeuralTier>,
    #[serde(skip)]
    pub spec: Option<ModelSpec>,
}

impl ModelProfile {
    pub fn from_spec(spec: &ModelSpec) -> ModelProfile {
        let file = match &spec.source {
            nano_core::ModelSource::Local { path } => Some(path.clone()),
            nano_core::ModelSource::Endpoint { .. } => None,
        };
        ModelProfile {
            id: spec.id.to_string(),
            file,
            sha256: spec.sha256.clone(),
            size_bytes: spec.size_bytes.unwrap_or(0),
            architecture: spec.architecture.clone(),
            quantization: spec.quantization.clone(),
            parameters: spec.parameters,
            context_length: spec.context_length,
            kv_bytes_per_token: spec.kv_bytes_per_token,
            tier: spec.tier,
            spec: Some(spec.clone()),
        }
    }

    /// Read GGUF metadata; `hash` computes the sha256 (needed to look up autotune records).
    pub fn from_gguf(path: &Path, hash: bool) -> NanoResult<ModelProfile> {
        let meta =
            std::fs::metadata(path).map_err(|e| NanoError::config("--model", format!("{}: {e}", path.display())))?;
        let g = nano_infer::gguf::read_file(path)?;
        let summary = g.summary();
        let sha = if hash { nano_bench::llama::sha256_file(path).map_err(NanoError::from)? } else { String::new() };
        let id = nano_infer::registry::id_from_file_name(path);
        let model_id = ModelId::new(id);
        let mut spec = nano_infer::registry::spec_from_gguf(model_id, path, meta.len(), sha.clone(), &summary);
        if !hash {
            spec.sha256 = None;
        }
        Ok(ModelProfile::from_spec(&spec))
    }

    pub fn sha16(&self) -> Option<&str> {
        self.sha256.as_deref().filter(|s| s.len() >= 16).map(|s| &s[..16])
    }

    pub fn file_name(&self) -> Option<String> {
        self.file.as_ref().and_then(|p| p.file_name()).map(|f| f.to_string_lossy().to_string())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Synthetic Qwen3-0.6B-like spec (dense, 112 KiB KV/token).
    pub fn dense_06b() -> ModelProfile {
        ModelProfile {
            id: "qwen3-0.6b-q4_k_m".into(),
            file: Some("/m/Qwen3-0.6B-Q4_K_M.gguf".into()),
            sha256: Some("a".repeat(64)),
            size_bytes: 396_705_472,
            architecture: Some("qwen3".into()),
            quantization: Some("Q4_K_M".into()),
            parameters: Some(596_049_920),
            context_length: Some(40960),
            kv_bytes_per_token: Some(114_688),
            tier: Some(NeuralTier::Small),
            spec: None,
        }
    }

    #[test]
    fn sha16_and_file_name() {
        let m = dense_06b();
        assert_eq!(m.sha16(), Some("aaaaaaaaaaaaaaaa"));
        assert_eq!(m.file_name().as_deref(), Some("Qwen3-0.6B-Q4_K_M.gguf"));
    }
}

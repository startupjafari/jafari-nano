//! Stages 2–3: architecture analysis (what the model is, whether the runtime runs it, which
//! tensors are optimized) and per-tensor statistics.

use nano_core::{NanoError, NanoResult};
use nano_runtime::ModelConfig;
use nano_tensor::{DType, HfConfig, TensorSource};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// The seven projections of a decoder layer: (role, checkpoint suffix, Hessian group).
/// q/k/v and gate/up read the same input, so they share one Hessian.
pub const ROLES: [(&str, &str, &str); 7] = [
    ("q", "self_attn.q_proj.weight", "attn_in"),
    ("k", "self_attn.k_proj.weight", "attn_in"),
    ("v", "self_attn.v_proj.weight", "attn_in"),
    ("o", "self_attn.o_proj.weight", "attn_out"),
    ("gate", "mlp.gate_proj.weight", "mlp_in"),
    ("up", "mlp.up_proj.weight", "mlp_in"),
    ("down", "mlp.down_proj.weight", "mlp_out"),
];

pub const EMBED: &str = "model.embed_tokens.weight";
pub const HEAD: &str = "lm_head.weight";

/// One linear weight of the decoder body (the tensors the bit allocation distributes over).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinearInfo {
    pub name: String,
    pub layer: usize,
    pub role: String,
    /// Hessian group within the layer (`attn_in`, `attn_out`, `mlp_in`, `mlp_out`).
    pub group: String,
    pub rows: usize,
    pub cols: usize,
}

impl LinearInfo {
    pub fn numel(&self) -> u64 {
        (self.rows * self.cols) as u64
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub architecture: String,
    pub model_type: Option<String>,
    /// `Ok` or the reason the Jafari runtime refuses the model.
    pub runtime_support: Result<(), String>,
    pub layers: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub vocab: usize,
    pub tie_embeddings: bool,
    pub linears: Vec<LinearInfo>,
    /// Every other tensor: embeddings, untied head, norms, biases.
    pub other: Vec<(String, Vec<u64>)>,
    pub body_params: u64,
    pub embedding_params: u64,
    pub other_params: u64,
    pub total_params: u64,
    /// Source dtypes seen (bf16 checkpoints are the expected case).
    pub dtypes: Vec<String>,
    /// Kernel group sizes (32/64/128) that divide every linear input width.
    pub kernel_groups: Vec<usize>,
    /// Size of all weights as bf16.
    pub bf16_bytes: u64,
}

pub fn analyze(model_dir: &Path, src: &dyn TensorSource) -> NanoResult<(ModelInfo, Option<ModelConfig>)> {
    let hf = HfConfig::from_file(&model_dir.join("config.json"))?;
    let rt = ModelConfig::from_hf(&hf);
    let runtime_support = rt.as_ref().map(|_| ()).map_err(|e| e.to_string());
    let cfg = rt.ok();
    let layers = hf.num_hidden_layers.unwrap_or(0) as usize;
    let infos = src.tensor_infos();
    let mut linears = Vec::new();
    let mut other = Vec::new();
    let mut dtypes: Vec<String> = Vec::new();
    for t in &infos {
        let d = t.dtype.safetensors_name().to_string();
        if !dtypes.contains(&d) {
            dtypes.push(d);
        }
        let parsed = t.name.strip_prefix("model.layers.").and_then(|rest| {
            let (idx, suffix) = rest.split_once('.')?;
            let layer: usize = idx.parse().ok()?;
            let (role, _, group) = ROLES.iter().find(|(_, s, _)| *s == suffix)?;
            Some((layer, *role, *group))
        });
        match parsed {
            Some((layer, role, group)) if t.shape.len() == 2 && t.dtype.is_float() => linears.push(LinearInfo {
                name: t.name.clone(),
                layer,
                role: role.to_string(),
                group: group.to_string(),
                rows: t.shape[0] as usize,
                cols: t.shape[1] as usize,
            }),
            _ => other.push((t.name.clone(), t.shape.clone())),
        }
    }
    if linears.is_empty() {
        return Err(NanoError::Unsupported(format!(
            "{}: no decoder linear weights (model.layers.N.{{self_attn,mlp}}.*.weight)",
            model_dir.display()
        )));
    }
    linears.sort_by_key(|l| (l.layer, ROLES.iter().position(|r| r.0 == l.role)));
    let numel = |s: &[u64]| nano_tensor::numel(s);
    let body_params: u64 = linears.iter().map(LinearInfo::numel).sum();
    let embedding_params: u64 = other.iter().filter(|(n, _)| n == EMBED || n == HEAD).map(|(_, s)| numel(s)).sum();
    let total_params: u64 = infos.iter().map(|t| t.numel()).sum();
    let kernel_groups =
        [32usize, 64, 128].into_iter().filter(|g| linears.iter().all(|l| l.cols.is_multiple_of(*g))).collect();
    Ok((
        ModelInfo {
            architecture: hf.architecture.clone().unwrap_or_default(),
            model_type: hf.model_type.clone(),
            runtime_support,
            layers,
            hidden: hf.hidden_size.unwrap_or(0) as usize,
            intermediate: hf.intermediate_size.unwrap_or(0) as usize,
            vocab: hf.vocab_size.unwrap_or(0) as usize,
            tie_embeddings: hf.tie_word_embeddings,
            linears,
            other,
            body_params,
            embedding_params,
            other_params: total_params - body_params - embedding_params,
            total_params,
            dtypes,
            kernel_groups,
            bf16_bytes: total_params * 2,
        },
        cfg,
    ))
}

/// Distribution summary of one tensor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorStats {
    pub name: String,
    pub numel: u64,
    pub mean: f64,
    pub std: f64,
    pub max_abs: f64,
    /// Excess kurtosis (0 for a Gaussian): heavy tails make scalar grids waste levels.
    pub excess_kurtosis: f64,
    /// Share of weights with `|w − mean| > 6·std`.
    pub outliers_6sigma: f64,
    pub fro: f64,
    /// Exactly representable as bf16 (the lossless codec applies).
    pub bf16_exact: bool,
}

pub fn tensor_stats(name: &str, w: &[f32]) -> TensorStats {
    let n = w.len().max(1) as f64;
    let mean = w.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let (mut m2, mut m4, mut max_abs) = (0f64, 0f64, 0f64);
    for &v in w {
        let d = f64::from(v) - mean;
        m2 += d * d;
        m4 += d * d * d * d;
        max_abs = max_abs.max(f64::from(v).abs());
    }
    let var = m2 / n;
    let std = var.sqrt();
    let outliers = w.iter().filter(|&&v| (f64::from(v) - mean).abs() > 6.0 * std).count();
    TensorStats {
        name: name.to_string(),
        numel: w.len() as u64,
        mean,
        std,
        max_abs,
        excess_kurtosis: if var > 0.0 { m4 / n / (var * var) - 3.0 } else { 0.0 },
        outliers_6sigma: outliers as f64 / n,
        fro: w.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt(),
        bf16_exact: w.iter().all(|&v| nano_tensor::bf16_to_f32(nano_tensor::f32_to_bf16(v)).to_bits() == v.to_bits()),
    }
}

/// `true` for the dtype the lossless profile is verified for.
pub fn is_bf16(d: DType) -> bool {
    d == DType::BF16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaussian_like_statistics() {
        let w: Vec<f32> = (0..10_000).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
        let s = tensor_stats("u", &w);
        assert!(s.mean.abs() < 1e-3);
        // Uniform distribution: excess kurtosis −1.2, no 6σ outliers.
        assert!((s.excess_kurtosis + 1.2).abs() < 0.05, "{}", s.excess_kurtosis);
        assert_eq!(s.outliers_6sigma, 0.0);
        assert!(!s.bf16_exact);
    }
}

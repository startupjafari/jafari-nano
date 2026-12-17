//! Structural and numeric validation of a merged model directory.
//!
//! What is checked here: the files open through the bounded reader; the tensor set and
//! shapes are the planned ones; the shard index agrees with the files; no tensor holds
//! NaN/Inf; every tensor's norm equals the one recorded while merging (the bytes on disk
//! are the bytes computed); norms are plausible against the inputs; `config.json` parses
//! and its `num_hidden_layers` matches the blocks present; a tokenizer is present.
//!
//! What is **not** checked here: whether the model still works. Perplexity and task
//! evaluations need a runtime (wave B, `nano-runtime`) and plug in through
//! [`crate::adaptive::Evaluator`].

use crate::names::layer_index;
use nano_core::{NanoError, NanoResult};
use nano_tensor::{HfConfig, SafetensorsModel, TensorSource};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Output norm above `NORM_HIGH ×` the largest input norm is flagged.
pub const NORM_HIGH: f64 = 2.0;
/// Output norm below `NORM_LOW ×` the smallest input norm is flagged.
pub const NORM_LOW: f64 = 0.25;

/// What the merge recorded for one output tensor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorMergeStat {
    pub name: String,
    pub shape: Vec<u64>,
    /// Norm of the stored (dtype-rounded) output.
    pub out_norm: f64,
    /// Norms of the inputs this tensor was computed from (base first when there is one).
    pub input_norms: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NormWarning {
    pub name: String,
    pub out_norm: f64,
    pub min_input: f64,
    pub max_input: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ValidationReport {
    pub ok: bool,
    pub tensors_checked: usize,
    pub nonfinite_tensors: Vec<String>,
    pub norm_mismatches: Vec<String>,
    pub missing_tensors: Vec<String>,
    pub unexpected_tensors: Vec<String>,
    /// Plausibility warnings; they do not fail validation.
    pub suspicious_norms: Vec<NormWarning>,
    pub config_ok: bool,
    pub layer_count_ok: bool,
    pub tokenizer_present: bool,
    pub errors: Vec<String>,
}

/// Flag outputs whose norm is implausible relative to their inputs.
pub fn norm_sanity(stats: &[TensorMergeStat]) -> Vec<NormWarning> {
    stats
        .iter()
        .filter_map(|s| {
            let max = s.input_norms.iter().copied().fold(0.0f64, f64::max);
            let min = s.input_norms.iter().copied().fold(f64::INFINITY, f64::min);
            if max <= 1e-12 {
                return None;
            }
            let high = s.out_norm > NORM_HIGH * max;
            let low = min.is_finite() && min > 1e-12 && s.out_norm < NORM_LOW * min;
            (high || low).then(|| NormWarning {
                name: s.name.clone(),
                out_norm: s.out_norm,
                min_input: min,
                max_input: max,
            })
        })
        .collect()
}

/// Validate a model directory; with `expected`, also compare against the merge record.
pub fn validate_output(dir: &Path, expected: Option<&[TensorMergeStat]>) -> NanoResult<ValidationReport> {
    let mut r = ValidationReport::default();
    let model = match SafetensorsModel::open(dir) {
        Ok(m) => m,
        Err(e) => {
            r.errors.push(format!("weights do not open: {e}"));
            return Ok(r);
        }
    };
    // Index consistency.
    let index = dir.join("model.safetensors.index.json");
    if index.is_file() {
        match index_map(&index) {
            Ok(map) => {
                let files: Vec<String> = model
                    .files()
                    .iter()
                    .map(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default())
                    .collect();
                for t in model.tensors() {
                    if map.get(&t.name) != files.get(t.shard) {
                        r.errors.push(format!(
                            "index maps {} to {:?}, found in {:?}",
                            t.name,
                            map.get(&t.name),
                            files.get(t.shard)
                        ));
                    }
                }
                if map.len() != model.tensors().len() {
                    r.errors.push(format!("index lists {} tensors, files hold {}", map.len(), model.tensors().len()));
                }
            }
            Err(e) => r.errors.push(e.to_string()),
        }
    }
    let expected_map: Option<BTreeMap<&str, &TensorMergeStat>> =
        expected.map(|e| e.iter().map(|s| (s.name.as_str(), s)).collect());
    let present: BTreeSet<&str> = model.tensors().iter().map(|t| t.name.as_str()).collect();
    if let Some(map) = &expected_map {
        r.missing_tensors = map.keys().filter(|k| !present.contains(*k)).map(|k| k.to_string()).collect();
        r.unexpected_tensors = present.iter().filter(|k| !map.contains_key(*k)).map(|k| k.to_string()).collect();
    }
    let mut max_layer: Option<u64> = None;
    for t in model.tensors() {
        if let Some(l) = layer_index(&t.name) {
            max_layer = Some(max_layer.map_or(l, |m| m.max(l)));
        }
        if !t.dtype.is_float() {
            continue;
        }
        let v = model.read_f32(&t.name)?;
        r.tensors_checked += 1;
        if v.iter().any(|x| !x.is_finite()) {
            r.nonfinite_tensors.push(t.name.clone());
            continue;
        }
        if let Some(s) = expected_map.as_ref().and_then(|m| m.get(t.name.as_str())) {
            let n = crate::stats::norm(&v);
            let tol = 1e-9 * s.out_norm.max(1.0);
            if (n - s.out_norm).abs() > tol || s.shape != t.shape {
                r.norm_mismatches.push(format!("{}: norm {n} vs recorded {}", t.name, s.out_norm));
            }
        }
    }
    if let Some(e) = expected {
        r.suspicious_norms = norm_sanity(e);
    }
    let config = bounded_read(&dir.join("config.json")).and_then(|b| HfConfig::from_json(&String::from_utf8_lossy(&b)));
    match config {
        Ok(cfg) => {
            r.config_ok = true;
            r.layer_count_ok = match (cfg.num_hidden_layers, max_layer) {
                (Some(n), Some(m)) => n == m + 1,
                _ => true,
            };
            if !r.layer_count_ok {
                r.errors.push(format!(
                    "config num_hidden_layers {:?} vs {} blocks in the weights",
                    cfg.num_hidden_layers,
                    max_layer.map_or(0, |m| m + 1)
                ));
            }
        }
        Err(e) => r.errors.push(format!("config.json: {e}")),
    }
    r.tokenizer_present = ["tokenizer.json", "tokenizer.model", "vocab.json"].iter().any(|f| dir.join(f).is_file());
    if !r.tokenizer_present {
        r.errors.push("no tokenizer file in the output".into());
    }
    r.ok = r.errors.is_empty()
        && r.nonfinite_tensors.is_empty()
        && r.norm_mismatches.is_empty()
        && r.missing_tensors.is_empty()
        && r.unexpected_tensors.is_empty()
        && r.config_ok
        && r.layer_count_ok;
    Ok(r)
}

/// Index and config files above this size are refused (bounded reads of untrusted dirs).
const MAX_JSON_BYTES: u64 = 64 * 1024 * 1024;

fn bounded_read(path: &Path) -> NanoResult<Vec<u8>> {
    let len = std::fs::metadata(path)?.len();
    if len > MAX_JSON_BYTES {
        return Err(NanoError::Integrity(format!("{} is {len} bytes", path.display())));
    }
    Ok(std::fs::read(path)?)
}

fn index_map(path: &Path) -> NanoResult<BTreeMap<String, String>> {
    let v: serde_json::Value = serde_json::from_slice(&bounded_read(path)?)
        .map_err(|e| NanoError::Integrity(format!("{}: {e}", path.display())))?;
    let map = v["weight_map"]
        .as_object()
        .ok_or_else(|| NanoError::Integrity(format!("{}: no weight_map", path.display())))?;
    Ok(map.iter().map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_string())).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norm_sanity_flags_outliers() {
        let s = |out: f64, ins: &[f64]| TensorMergeStat {
            name: "t".into(),
            shape: vec![1],
            out_norm: out,
            input_norms: ins.to_vec(),
            note: None,
        };
        assert!(norm_sanity(&[s(1.0, &[1.0, 1.2])]).is_empty());
        assert_eq!(norm_sanity(&[s(5.0, &[1.0, 2.0])]).len(), 1);
        assert_eq!(norm_sanity(&[s(0.1, &[1.0, 2.0])]).len(), 1);
        assert!(norm_sanity(&[s(0.0, &[0.0])]).is_empty());
    }
}

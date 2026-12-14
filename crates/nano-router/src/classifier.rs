//! Stage 2: a linear classifier over hashed n-gram features with temperature-calibrated
//! softmax (TD-016). Inference only; training lives in [`crate::train`].
//!
//! # Weights file (`*.nrc`, little endian)
//!
//! ```text
//! magic    "NRCLS001"                 8 bytes
//! u32      format version (1)
//! u32 ×6   dim, char_min, char_max, head_chars, tail_chars, word_bigrams
//! u32      n_classes
//! f32      temperature
//! u32      metadata length, then UTF-8 JSON (`ClassifierMeta`, class order)
//! f32 × n_classes          bias
//! f32 × dim                per-bucket scale
//! i8  × dim × n_classes    weights, row = bucket (one cache line per active feature)
//! u64      FNV-1a checksum of all preceding bytes
//! ```
//!
//! Rows are quantized symmetrically to int8 with one scale per bucket, which keeps the
//! file at ~3 MB for 2^17 buckets × 19 classes (limit: 10 MB, ROADMAP Phase 4).
//!
//! Inference reads scales and weights straight from the serialized bytes. For the built-in
//! weights those bytes are the executable's read-only data, so the ~3 MB table is neither
//! copied to the heap nor paged in until requests touch its rows (daemon idle RSS,
//! docs/phases/PHASE-11.md §5).

use crate::features::{FeatureConfig, featurize};
use nano_core::{NanoError, NanoResult, TaskClass};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::path::Path;

const MAGIC: &[u8; 8] = b"NRCLS001";
const VERSION: u32 = 1;
/// Weights shipped with the crate (trained by `examples/router_train.rs`).
pub const BUILTIN_WEIGHTS: &[u8] = include_bytes!("../data/router-classifier.nrc");

/// Training provenance stored inside the weights file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ClassifierMeta {
    /// Class names (`TaskClass::as_str`) in weight-column order.
    pub classes: Vec<String>,
    pub trained_utc: String,
    pub dataset: String,
    pub dataset_sha256: String,
    pub n_train: usize,
    pub n_dev: usize,
    pub epochs: u32,
    pub l2: f32,
    pub learning_rate: f32,
    /// Accuracy of the quantized model on the dev split (class level).
    pub dev_accuracy: f32,
    /// Dev negative log-likelihood before / after temperature scaling.
    pub dev_nll_raw: f32,
    pub dev_nll_calibrated: f32,
    pub notes: String,
}

/// Class probabilities, sorted by probability (descending).
#[derive(Debug, Clone, PartialEq)]
pub struct Prediction {
    pub ranked: Vec<(TaskClass, f32)>,
    /// Number of active features (cost/explainability).
    pub n_features: usize,
}

impl Prediction {
    pub fn top(&self) -> (TaskClass, f32) {
        self.ranked[0]
    }

    pub fn prob(&self, class: TaskClass) -> f32 {
        self.ranked.iter().find(|(c, _)| *c == class).map_or(0.0, |(_, p)| *p)
    }
}

#[derive(Clone)]
pub struct Classifier {
    cfg: FeatureConfig,
    classes: Vec<TaskClass>,
    temperature: f32,
    bias: Vec<f32>,
    /// The whole weights file; scales and weights are read from it in place.
    bytes: Cow<'static, [u8]>,
    /// Offset of the `f32 × dim` scales in `bytes`.
    scale_at: usize,
    /// Offset of the `i8 × dim × n_classes` weights in `bytes`.
    weights_at: usize,
    meta: ClassifierMeta,
    checksum: u64,
}

impl std::fmt::Debug for Classifier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Classifier")
            .field("dim", &self.cfg.dim)
            .field("classes", &self.classes.len())
            .field("temperature", &self.temperature)
            .field("id", &self.id())
            .field("file_bytes", &self.bytes.len())
            .finish()
    }
}

fn fnv64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> NanoResult<&'a [u8]> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.b.len()).ok_or_else(|| bad("truncated file"))?;
        let s = &self.b[self.at..end];
        self.at = end;
        Ok(s)
    }
    fn u32(&mut self) -> NanoResult<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("4 bytes")))
    }
    fn f32(&mut self) -> NanoResult<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().expect("4 bytes")))
    }
}

fn bad(msg: impl Into<String>) -> NanoError {
    NanoError::Integrity(format!("router classifier: {}", msg.into()))
}

impl Classifier {
    /// The weights shipped with this build, read in place from the executable.
    ///
    /// The full-file checksum is not recomputed here: it would page the whole table in at
    /// startup only to re-verify the executable's own read-only data. The stored checksum
    /// still identifies the weights, and `builtin_weights_checksum_matches` verifies it.
    pub fn builtin() -> NanoResult<Classifier> {
        Self::parse(Cow::Borrowed(BUILTIN_WEIGHTS), false)
    }

    pub fn load(path: &Path) -> NanoResult<Classifier> {
        let bytes = std::fs::read(path)?;
        if bytes.len() > 10 * 1024 * 1024 {
            return Err(bad(format!("{} is larger than the 10 MB limit", path.display())));
        }
        Self::parse(Cow::Owned(bytes), true)
    }

    pub fn from_bytes(bytes: &[u8]) -> NanoResult<Classifier> {
        Self::parse(Cow::Owned(bytes.to_vec()), true)
    }

    fn parse(bytes: Cow<'static, [u8]>, verify: bool) -> NanoResult<Classifier> {
        if bytes.len() < 8 + 8 || &bytes[..8] != MAGIC {
            return Err(bad("not a router classifier file (bad magic)"));
        }
        let (body, tail) = bytes.split_at(bytes.len() - 8);
        let checksum = u64::from_le_bytes(tail.try_into().expect("8 bytes"));
        if verify && fnv64(body) != checksum {
            return Err(bad("checksum mismatch"));
        }
        let mut r = Reader { b: body, at: 8 };
        let version = r.u32()?;
        if version != VERSION {
            return Err(bad(format!("unsupported format version {version}")));
        }
        let cfg = FeatureConfig {
            dim: r.u32()?,
            char_min: r.u32()? as u8,
            char_max: r.u32()? as u8,
            head_chars: r.u32()?,
            tail_chars: r.u32()?,
            word_bigrams: r.u32()? != 0,
        };
        cfg.validate().map_err(bad)?;
        let n_classes = r.u32()? as usize;
        let temperature = r.f32()?;
        if !(temperature.is_finite() && temperature > 0.0) {
            return Err(bad("temperature must be positive"));
        }
        let meta_len = r.u32()? as usize;
        let meta: ClassifierMeta =
            serde_json::from_slice(r.take(meta_len)?).map_err(|e| bad(format!("metadata: {e}")))?;
        if meta.classes.len() != n_classes || n_classes < 2 {
            return Err(bad("class list does not match the weights"));
        }
        let classes = meta
            .classes
            .iter()
            .map(|name| {
                TaskClass::ALL
                    .iter()
                    .copied()
                    .find(|c| c.as_str() == name)
                    .ok_or_else(|| bad(format!("unknown class `{name}`")))
            })
            .collect::<NanoResult<Vec<_>>>()?;
        let bias = (0..n_classes).map(|_| r.f32()).collect::<NanoResult<Vec<_>>>()?;
        let dim = cfg.dim as usize;
        let scale_at = r.at;
        r.take(dim * 4)?;
        let weights_at = r.at;
        r.take(dim * n_classes)?;
        if r.at != body.len() {
            return Err(bad("trailing bytes"));
        }
        Ok(Classifier { cfg, classes, temperature, bias, bytes, scale_at, weights_at, meta, checksum })
    }

    /// Quantize dense f32 weights (`dim × n_classes`, row = bucket) into a classifier.
    pub fn from_dense(
        cfg: FeatureConfig,
        classes: Vec<TaskClass>,
        bias: Vec<f32>,
        dense: &[f32],
        temperature: f32,
        mut meta: ClassifierMeta,
    ) -> NanoResult<Classifier> {
        cfg.validate().map_err(bad)?;
        let (dim, nc) = (cfg.dim as usize, classes.len());
        if dense.len() != dim * nc || bias.len() != nc {
            return Err(bad("dense weights have the wrong shape"));
        }
        meta.classes = classes.iter().map(|c| c.as_str().to_string()).collect();
        let mut scale = vec![0f32; dim];
        let mut weights = vec![0i8; dim * nc];
        for f in 0..dim {
            let row = &dense[f * nc..(f + 1) * nc];
            let m = row.iter().fold(0f32, |a, &w| a.max(w.abs()));
            if m > 0.0 {
                let s = m / 127.0;
                scale[f] = s;
                for (c, &w) in row.iter().enumerate() {
                    weights[f * nc + c] = (w / s).round().clamp(-127.0, 127.0) as i8;
                }
            }
        }
        let mut b = Vec::with_capacity(weights.len() + scale.len() * 4 + 4096);
        b.extend_from_slice(MAGIC);
        for v in [
            VERSION,
            cfg.dim,
            u32::from(cfg.char_min),
            u32::from(cfg.char_max),
            cfg.head_chars,
            cfg.tail_chars,
            u32::from(cfg.word_bigrams),
            nc as u32,
        ] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&temperature.to_le_bytes());
        let meta = serde_json::to_vec(&meta).expect("metadata serializes");
        b.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        b.extend_from_slice(&meta);
        for v in bias.iter().chain(&scale) {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend(weights.iter().map(|&w| w as u8));
        let sum = fnv64(&b);
        b.extend_from_slice(&sum.to_le_bytes());
        Self::parse(Cow::Owned(b), false)
    }

    /// The serialized weights file.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.bytes.to_vec()
    }

    pub fn config(&self) -> &FeatureConfig {
        &self.cfg
    }

    pub fn classes(&self) -> &[TaskClass] {
        &self.classes
    }

    pub fn meta(&self) -> &ClassifierMeta {
        &self.meta
    }

    pub fn temperature(&self) -> f32 {
        self.temperature
    }

    /// Stable id of the weights (checksum), recorded in decisions and cache fingerprints.
    pub fn id(&self) -> String {
        format!("{:016x}", self.checksum)
    }

    /// Serialized size in bytes.
    pub fn size_bytes(&self) -> usize {
        self.bytes.len()
    }

    /// Raw logits for a set of active buckets (L2-normalised binary features).
    pub fn logits_for(&self, feats: &[u32]) -> Vec<f32> {
        let nc = self.classes.len();
        let mut z = vec![0f32; nc];
        if !feats.is_empty() {
            let norm = 1.0 / (feats.len() as f32).sqrt();
            let dim = self.cfg.dim as usize;
            let scales = &self.bytes[self.scale_at..self.scale_at + dim * 4];
            let weights = &self.bytes[self.weights_at..self.weights_at + dim * nc];
            for &f in feats {
                let f = f as usize;
                let s = f32::from_le_bytes(scales[f * 4..f * 4 + 4].try_into().expect("4 bytes"));
                if s == 0.0 {
                    continue;
                }
                let row = &weights[f * nc..(f + 1) * nc];
                let k = s * norm;
                for (zc, &w) in z.iter_mut().zip(row) {
                    *zc += k * f32::from(w as i8);
                }
            }
        }
        for (zc, b) in z.iter_mut().zip(&self.bias) {
            *zc += b;
        }
        z
    }

    /// Calibrated class probabilities of a text.
    pub fn predict(&self, raw_text: &str, key_text: &str) -> Prediction {
        let mut feats = Vec::with_capacity(512);
        featurize(&self.cfg, raw_text, key_text, &mut feats);
        let probs = softmax(&self.logits_for(&feats), self.temperature);
        let mut ranked: Vec<(TaskClass, f32)> = self.classes.iter().copied().zip(probs).collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        Prediction { ranked, n_features: feats.len() }
    }
}

/// Softmax of `z / t`, numerically stable.
pub fn softmax(z: &[f32], t: f32) -> Vec<f32> {
    let m = z.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let e: Vec<f32> = z.iter().map(|&v| ((v - m) / t).exp()).collect();
    let s: f32 = e.iter().sum();
    e.into_iter().map(|v| v / s).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> Classifier {
        let cfg = FeatureConfig { dim: 1024, ..Default::default() };
        let classes = vec![TaskClass::Arith, TaskClass::ChatSimple];
        let mut dense = vec![0f32; 1024 * 2];
        dense[3 * 2] = 1.5;
        dense[3 * 2 + 1] = -0.5;
        Classifier::from_dense(cfg, classes, vec![0.1, -0.1], &dense, 1.3, ClassifierMeta::default()).unwrap()
    }

    #[test]
    fn roundtrip_and_checksum() {
        let c = tiny();
        let bytes = c.to_bytes();
        let d = Classifier::from_bytes(&bytes).unwrap();
        assert_eq!(d.classes(), c.classes());
        assert_eq!(d.id(), c.id());
        assert_eq!(d.logits_for(&[3]), c.logits_for(&[3]));
        let mut broken = bytes.clone();
        let mid = broken.len() / 2;
        broken[mid] ^= 1;
        assert!(Classifier::from_bytes(&broken).is_err());
        assert!(Classifier::from_bytes(b"garbage!garbage!").is_err());
    }

    #[test]
    fn quantization_keeps_row_shape() {
        let c = tiny();
        let z = c.logits_for(&[3]);
        // One active feature: norm 1; 1.5 and -0.5 survive int8 quantization closely.
        assert!((z[0] - 1.6).abs() < 0.02 && (z[1] + 0.6).abs() < 0.02, "{z:?}");
        let p = softmax(&z, 1.0);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn builtin_weights_load() {
        let c = Classifier::builtin().unwrap();
        assert_eq!(c.classes().len(), TaskClass::ALL.len());
        assert!(c.size_bytes() <= 10 * 1024 * 1024);
        assert!(matches!(c.bytes, Cow::Borrowed(_)), "built-in weights must not be copied");
    }

    /// `builtin()` trusts the stored checksum; the shipped file must match it.
    #[test]
    fn builtin_weights_checksum_matches() {
        let verified = Classifier::from_bytes(BUILTIN_WEIGHTS).unwrap();
        assert_eq!(verified.id(), Classifier::builtin().unwrap().id());
        let feats = [1u32, 77, 4096, 100_000];
        assert_eq!(verified.logits_for(&feats), Classifier::builtin().unwrap().logits_for(&feats));
    }
}

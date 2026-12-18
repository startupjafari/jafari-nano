//! # nano-fusion — Jafari Model Fusion (ТЗ-3 §9 multi-model branch, §10)
//!
//! Combines models of one family into one, or explains why that is impossible.
//!
//! 1. [`analysis`] — compatibility: architecture and key dimensions, tensor names and
//!    shapes, tokenizer fingerprints, declared and **measured** lineage (weight cosine and
//!    relative distance). Produces the allowed methods, blockers, warnings, and
//!    suggestions (distillation, Mixture-of-Experts) when weights cannot be merged.
//! 2. [`layers`] — task-vector statistics per tensor, layer and family (relative norm,
//!    energy concentration, cosine between task vectors, TIES sign conflicts) and a
//!    stated-rule starting recipe.
//! 3. [`merge`] — streaming merges, one tensor at a time: Linear, SLERP, Task Arithmetic,
//!    TIES, DARE, DARE-TIES, passthrough layer stacking; per-layer/per-family schedules
//!    ([`schedule`]); sharded safetensors + index, config, tokenizer from a donor, and
//!    `jafari_fusion.json` provenance ([`provenance`]). Output is staged, [`validate`]d
//!    and only then moved into place.
//! 4. [`adaptive`] — **experimental** Jafari Adaptive Fusion: a budgeted search over
//!    per-block coefficients driven by an external [`adaptive::Evaluator`].
//!
//! All tensor I/O goes through `nano_tensor` (bounded reads; corrupt input →
//! `NanoError::Integrity`). Arithmetic runs in f32 with f64 accumulation, single-threaded,
//! so a merge is bit-for-bit reproducible for a given recipe and seed.

pub mod adaptive;
pub mod analysis;
pub mod layers;
pub mod merge;
pub mod methods;
pub mod model;
pub mod names;
pub mod provenance;
pub mod schedule;
pub mod stats;
pub mod tokenizer;
pub mod validate;

pub use adaptive::{AdaptiveReport, AdaptiveSpec, Evaluator, ObjectiveTerm, SearchStrategy, adaptive_fusion};
pub use analysis::{AnalyzeOptions, CompatibilityReport, MethodKind, Suggestion, analyze, analyze_with};
pub use layers::{LayerAnalysisOptions, LayerReport, analyze_layers};
pub use merge::{LayerSlice, MergeMethod, MergeOptions, MergeOutcome, MergeSpec, TokenizerDonor, merge, merge_with};
pub use model::FusionModel;
pub use schedule::{ParamValue, Scheduled, TensorFilter};
pub use validate::{ValidationReport, validate_output};

pub(crate) use nano_core::NanoResult;

#[cfg(test)]
pub(crate) mod fixtures;
#[cfg(test)]
mod merge_tests;
#[cfg(test)]
mod reason_tests;

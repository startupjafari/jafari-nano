//! # nano-router — Nano Router (Phase 4) and Adaptive Compute policy (Phase 6)
//!
//! - [`detect`]: Stage 1 detectors (attached files, Algorithmic Engine grammars, explicit
//!   knowledge-base requests, fenced code) with confidence 1.0.
//! - [`classifier`]: Stage 2 — a linear model over hashed character/word n-grams with a
//!   temperature-calibrated softmax (TD-016); [`train`] trains it offline.
//! - [`router::NanoRouter`]: implements `nano_core::Router`; explainable decisions
//!   (`reasons`, `decided_by`, `alternatives`), the conservative ALGORITHMIC threshold
//!   (R-04), follow-up turns re-classified with the previous user message when the last
//!   message alone is unsure, and a bounded decision [`history`] with aggregate stats.
//! - [`complexity`]: the complexity estimate.
//! - [`policy`]: the quality/cost table, the model catalog view and the
//!   `nano_core::Planner` implementation (`AdaptivePlanner`): output caps by answer style,
//!   program-aided math, and the calculator-as-a-tool compose step.
//!
//! No LLM is ever called on the routing path.

pub mod classifier;
pub mod complexity;
pub mod detect;
pub mod features;
pub mod history;
pub mod policy;
pub mod router;
pub mod train;

pub use classifier::{Classifier, ClassifierMeta, Prediction};
pub use history::{DecisionRecord, RouterStats};
pub use policy::{
    AdaptivePlanner, CatalogModel, ModelCatalog, PlannerSettings, QualityCostTable, REPLAN_PREFIX, StaticCatalog,
};
pub use router::{
    ATTACHMENTS, Availability, CONTEXT, FALLBACK, NanoRouter, SEMANTIC, UNSURE_REASON, algorithmic_handler,
    class_route, is_algorithmic, neural_route,
};

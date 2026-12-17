//! Jafari Nano Optimization (ТЗ-3 §9): turn a Hugging Face model into a `.jng` that the
//! Jafari runtime executes, under a profile (§17) and a Quality Guard (§18), with a report
//! of everything measured (§27).
//!
//! Stages ([`progress::Stage`]): license → analysis → statistics → baseline (held-out
//! text) → calibration (different text, Hessians streamed layer by layer) → candidate
//! menus (real output error with the real Hessian) → sensitivity (measured KL per tensor)
//! → bit allocation → encoding → Quality Guard with bounded repairs → report. Every stage
//! reports progress, honours a cancellation token and leaves its results in a work
//! directory, so an interrupted run resumes.
//!
//! Library entry points: [`pipeline::run`] (all stages), or [`pipeline::prepare`] +
//! [`pipeline::optimize`] / [`pipeline::Prepared::build`] / [`pipeline::Prepared::evaluate`]
//! for experiments. `examples/jno.rs` is a command-line runner.

pub mod allocation;
pub mod analyze;
pub mod assemble;
pub mod bench;
pub mod calib;
pub mod candidates;
pub mod data;
pub mod guard;
pub mod hw;
pub mod license;
pub mod pipeline;
pub mod profile;
pub mod progress;
pub mod quad;
pub mod report;
pub mod sensitivity;
pub mod spec;
pub mod work;

pub use pipeline::{BenchSpec, Outcome, PipelineConfig, Prepared, optimize, prepare, run};
pub use profile::{CustomProfile, EmbeddingPolicy, ProfileKind, Targets, Thresholds};
pub use progress::{CancelToken, ProgressEvent, Reporter, Stage};
pub use spec::{Family, Spec};

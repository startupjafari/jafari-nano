//! # nano-core
//!
//! Shared contracts of Jafari Nano: domain types, executor/backend traits, errors,
//! budgets, profiles and configuration. No I/O except reading the config file.
//!
//! This crate is **coordinator-owned**: other crates depend on it and must not change
//! it unilaterally (ТЗ §22 rule 3). See `docs/ARCHITECTURE.md` §6–7.

pub mod answer_style;
pub mod budget;
pub mod config;
pub mod error;
pub mod ids;
pub mod inference;
pub mod inline_doc;
pub mod model;
pub mod normalize;
pub mod plan;
pub mod profile;
pub mod reason;
pub mod request;
pub mod resources;
pub mod task;
pub mod traits;

pub use answer_style::{AnswerStyle, answer_style, numbered_questions};
pub use budget::{Budget, BudgetOverrides};
pub use config::{LoadedConfig, NanoConfig};
pub use error::{ErrorBody, NanoError, NanoResult};
pub use ids::{JobId, ModelId, RequestId, SessionId, TenantId};
pub use inference::{
    BackendCapabilities, FinishReason, GenOutput, GenParams, GenRequest, GenStats, InferenceBackend, ModelHandle,
    RuntimeLimits, TokenSink,
};
pub use model::{
    Capability, CompatibilityReport, Footprint, License, ModelFormat, ModelSource, ModelSpec, ModelState,
    ProjectorSpec, RuntimeFormatUsage, RuntimePlanSummary,
};
pub use plan::{Citation, ExecutionPlan, Output, RouteDecision, Step, StepKind, StepOutput, Verdict};
pub use profile::{HardwareProfile, ProfileLimits, ResourceProfile};
pub use reason::{ReasonDetail, ReasonParams};
pub use request::{Attachment, ExecStats, ImagePart, Message, NormalizedRequest, Provenance, Request, Response, Role};
pub use resources::{CpuInfo, DevicePreference, GpuApi, GpuInfo, GpuVendor, ResourceSnapshot};
pub use task::{Language, Mode, NeuralTier, RouteKind, TaskClass};
pub use tokio_util::sync::CancellationToken;
pub use traits::{EmbedKind, Embedder, ExecCtx, Executor, Planner, Router, Validator};

/// Engine version (workspace version).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

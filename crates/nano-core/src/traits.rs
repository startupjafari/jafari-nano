//! Executor-side contracts (ARCHITECTURE §7). Implementations live in their own crates;
//! the engine composes them through these traits only.

use crate::error::NanoResult;
use crate::inference::TokenSink;
use crate::plan::{ExecutionPlan, RouteDecision, Step, StepOutput, Verdict};
use crate::request::NormalizedRequest;
use crate::resources::ResourceSnapshot;
use crate::task::{RouteKind, TaskClass};
use async_trait::async_trait;
use std::sync::Arc;
use std::time::Instant;
use tokio_util::sync::CancellationToken;

/// Per-request execution context passed to every step.
#[derive(Debug, Clone)]
pub struct ExecCtx {
    pub request: Arc<NormalizedRequest>,
    pub cancel: CancellationToken,
    /// Absolute deadline of the whole request.
    pub deadline: Instant,
    /// Where neural steps stream tokens (only the final neural step streams).
    pub sink: Option<TokenSink>,
    /// Outputs of earlier steps of the same plan (HYBRID chains).
    pub previous: Vec<StepOutput>,
}

impl ExecCtx {
    /// Milliseconds left before the deadline (0 when expired).
    pub fn remaining_ms(&self) -> u64 {
        self.deadline.saturating_duration_since(Instant::now()).as_millis() as u64
    }
}

/// Executes one kind of [`Step`]. Returns `Err(NanoError::NotApplicable)` when the step
/// cannot produce a certain answer, so the engine can re-plan.
#[async_trait]
pub trait Executor: Send + Sync + std::fmt::Debug {
    fn route(&self) -> RouteKind;
    async fn execute(&self, step: &Step, ctx: &ExecCtx) -> NanoResult<StepOutput>;
}

/// Classifies a request and picks a route. Must be cheap (p99 < 1 ms on Profile A) and
/// must not call an LLM (TD-016).
pub trait Router: Send + Sync + std::fmt::Debug {
    fn route(&self, req: &NormalizedRequest, res: &ResourceSnapshot) -> RouteDecision;
}

/// Adaptive Compute: turns a decision + budget + resources into a plan.
pub trait Planner: Send + Sync + std::fmt::Debug {
    fn plan(
        &self,
        decision: &RouteDecision,
        req: &NormalizedRequest,
        res: &ResourceSnapshot,
    ) -> NanoResult<ExecutionPlan>;

    /// Next, more capable plan after a validation failure; `None` when nothing is left
    /// within the budget.
    fn escalate(
        &self,
        failed: &ExecutionPlan,
        reason: &str,
        req: &NormalizedRequest,
        res: &ResourceSnapshot,
    ) -> Option<ExecutionPlan>;
}

/// Deterministic check of an output (ARCHITECTURE §6.4).
pub trait Validator: Send + Sync + std::fmt::Debug {
    fn name(&self) -> &str;
    fn validate(&self, class: TaskClass, req: &NormalizedRequest, out: &StepOutput) -> Verdict;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbedKind {
    Query,
    Passage,
}

/// Text embedder (static model2vec in-process, ONNX, or a backend's `/embeddings`).
pub trait Embedder: Send + Sync + std::fmt::Debug {
    fn id(&self) -> &str;
    fn dim(&self) -> usize;
    fn embed(&self, texts: &[&str], kind: EmbedKind) -> NanoResult<Vec<Vec<f32>>>;
}

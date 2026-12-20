//! Routing decisions, execution plans and step outputs (ARCHITECTURE §4, §6.5–6.6).

use crate::ids::ModelId;
use crate::inference::GenStats;
use crate::task::{NeuralTier, RouteKind, TaskClass};
use serde::{Deserialize, Serialize};

/// Output of the Router: what the task is and why a route was chosen.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RouteDecision {
    pub class: TaskClass,
    /// Calibrated probability of `class` in [0, 1]. Detectors give 1.0.
    pub confidence: f32,
    /// Rough difficulty in [0, 1] (length, steps, code/formulas). Drives tier choice.
    pub complexity: f32,
    pub route: RouteKind,
    /// Which stage decided: `detector:<name>`, `classifier`, `classifier:context` (re-classified
    /// with the previous user message of the conversation), `forced`, `fallback`, `replan:<route>`.
    pub decided_by: String,
    /// Human-readable reasons, in order (shown in Router UI and `--explain`).
    pub reasons: Vec<String>,
    /// Runner-up classes with probabilities (for audit and escalation).
    pub alternatives: Vec<(TaskClass, f32)>,
}

/// What a single step does.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum StepKind {
    /// Run a deterministic handler (`arith`, `datetime`, ... or `auto` = try all that apply).
    Algorithmic { handler: String },
    /// Run a specialist (classifier, extractor, embedder similarity).
    Specialist { name: String },
    /// Search knowledge; output = chunks with sources.
    Retrieval { k: u32, rerank: bool, collections: Vec<String> },
    /// Generate with a model. `model = None` → registry picks the best installed for `tier`.
    Neural {
        tier: NeuralTier,
        model: Option<ModelId>,
        max_tokens: u32,
        context_tokens: u32,
        thinking: bool,
        /// Ask the model for a formal representation (expression/JSON) that the next
        /// step computes or validates (program-aided, "нейросеть предлагает, алгоритм считает").
        formalize: bool,
        /// Write the final answer around exact results of earlier algorithmic steps
        /// (calculator as a tool): the prompt carries the verified values and the model
        /// writes the explanation, steps or requested format around them.
        #[serde(default)]
        compose: bool,
        /// JSON schema the answer must follow (constrained decoding), when the request
        /// itself fixes the format ("only JSON with keys …"). Ignored by runtimes without
        /// grammar support.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        json_schema: Option<serde_json::Value>,
        /// Ask the runtime for token log-probabilities: a confidence gate (cascade to a larger
        /// tier) reads them after the step.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        logprobs: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Step {
    pub kind: StepKind,
    pub timeout_ms: u64,
}

impl Step {
    pub fn route(&self) -> RouteKind {
        match self.kind {
            StepKind::Algorithmic { .. } => RouteKind::Algorithmic,
            StepKind::Specialist { .. } => RouteKind::Specialist,
            StepKind::Retrieval { .. } => RouteKind::Retrieval,
            StepKind::Neural { .. } => RouteKind::Neural,
        }
    }
}

/// A plan produced by Adaptive Compute. Multi-step plans are HYBRID.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionPlan {
    pub route: RouteKind,
    pub steps: Vec<Step>,
    /// Validators to run on the final output, by name.
    pub validators: Vec<String>,
    pub max_escalations: u8,
    /// True when the plan was downgraded because the preferred one did not fit resources.
    pub degraded: bool,
    /// Why this plan (appended to the decision's reasons).
    pub reasons: Vec<String>,
}

/// Content produced by a step or returned to the client.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "type", content = "value")]
pub enum Output {
    Text(String),
    Json(serde_json::Value),
    /// Retrieved fragments (RETRIEVAL without generation).
    Chunks(Vec<Citation>),
}

impl Output {
    pub fn to_text(&self) -> String {
        match self {
            Output::Text(t) => t.clone(),
            Output::Json(v) => v.to_string(),
            Output::Chunks(c) => {
                c.iter().map(|c| format!("[{}] {}", c.source, c.text)).collect::<Vec<_>>().join("\n\n")
            }
        }
    }
}

/// A source fragment used in an answer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Citation {
    pub document_id: String,
    /// File name / title shown to the user.
    pub source: String,
    pub chunk_id: String,
    pub text: String,
    /// Byte offsets of the chunk in the extracted document text.
    pub start: usize,
    pub end: usize,
    pub score: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepOutput {
    pub output: Output,
    /// Producer id, e.g. `algo.datetime`, `llama-server:qwen3.5-2b`.
    pub executor: String,
    /// Executor's own confidence in [0, 1] (1.0 for exact algorithms).
    pub confidence: f32,
    pub model: Option<ModelId>,
    pub gen_stats: Option<GenStats>,
    pub elapsed_ms: f64,
}

/// Result of validation (ARCHITECTURE §6.4).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "verdict", content = "reason")]
pub enum Verdict {
    Pass,
    Fail(String),
    /// The validator cannot judge this output (not its domain).
    Unknown,
}

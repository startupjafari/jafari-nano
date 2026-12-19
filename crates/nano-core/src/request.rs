//! Requests and responses as seen by the engine (one shape for CLI, API and Desktop).

use crate::budget::{Budget, BudgetOverrides};
use crate::ids::{ModelId, RequestId, SessionId, TenantId};
use crate::inference::FinishReason;
use crate::plan::{Citation, Output, RouteDecision};
use crate::task::{Language, Mode, RouteKind};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    System,
    User,
    Assistant,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: String,
    /// Images attached to this message (user messages only; vision models). Already
    /// validated, re-encoded and size-capped by the API layer: never raw client bytes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<ImagePart>,
}

/// One image of a message, ready for a vision runtime: the API decoded the client's
/// upload, applied the EXIF orientation, dropped every metadata chunk, downscaled it and
/// re-encoded it. `data` is base64 without the `data:` prefix.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImagePart {
    /// `image/png` or `image/jpeg`.
    pub media_type: String,
    pub data: String,
    pub width: u32,
    pub height: u32,
}

impl ImagePart {
    /// `data:<media_type>;base64,<data>` (the OpenAI `image_url` form llama-server reads).
    pub fn data_url(&self) -> String {
        format!("data:{};base64,{}", self.media_type, self.data)
    }
}

impl std::fmt::Debug for ImagePart {
    // Never dump megabytes of base64 into logs.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImagePart")
            .field("media_type", &self.media_type)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("base64_len", &self.data.len())
            .finish()
    }
}

impl Message {
    pub fn system(content: impl Into<String>) -> Self {
        Message { role: Role::System, content: content.into(), images: Vec::new() }
    }
    pub fn user(content: impl Into<String>) -> Self {
        Message { role: Role::User, content: content.into(), images: Vec::new() }
    }
    pub fn assistant(content: impl Into<String>) -> Self {
        Message { role: Role::Assistant, content: content.into(), images: Vec::new() }
    }
    /// A user message with images.
    pub fn user_with_images(content: impl Into<String>, images: Vec<ImagePart>) -> Self {
        Message { role: Role::User, content: content.into(), images }
    }
}

/// A request to the engine. The last `User` message is the task; earlier messages are
/// conversation context.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Request {
    pub id: RequestId,
    pub tenant: TenantId,
    pub session: Option<SessionId>,
    pub messages: Vec<Message>,
    pub mode: Mode,
    pub overrides: BudgetOverrides,
    /// Pin a model (skips model selection, not routing: a pinned model is used only on
    /// neural steps).
    pub model: Option<ModelId>,
    /// Force a route (debugging, benchmarks). `None` = Router decides.
    pub force_route: Option<RouteKind>,
    /// Knowledge collections to search for RETRIEVAL/HYBRID.
    pub collections: Vec<String>,
    pub stream: bool,
    /// Use memory for this request (false = stateless).
    pub use_memory: bool,
    /// Files attached to the request (chat attachments), already resolved by the API.
    /// Non-empty → the router sends the request to a model with this content in the
    /// prompt as untrusted data, whatever the question says.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<Attachment>,
}

/// A file attached to a request: the whole extracted text (fits the mode's context) or the
/// fragments most relevant to the request (it does not).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Attachment {
    /// Knowledge document id (`doc_...`) of the uploaded file.
    pub document_id: String,
    /// File name shown to the model and the user.
    pub name: String,
    /// `true`: `excerpts` is the whole text (one entry); `false`: selected fragments.
    pub whole: bool,
    /// Text of the file (untrusted data) with its position in the extracted document.
    pub excerpts: Vec<Citation>,
}

impl Request {
    /// A one-shot user prompt with defaults (Standard mode, local tenant, no session).
    pub fn prompt(text: impl Into<String>) -> Self {
        Request {
            id: RequestId::random(),
            tenant: TenantId::local(),
            session: None,
            messages: vec![Message::user(text)],
            mode: Mode::Standard,
            overrides: BudgetOverrides::default(),
            model: None,
            force_route: None,
            collections: Vec::new(),
            stream: false,
            use_memory: false,
            attachments: Vec::new(),
        }
    }

    /// The task text: content of the last user message.
    pub fn task_text(&self) -> &str {
        self.messages.iter().rev().find(|m| m.role == Role::User).map(|m| m.content.as_str()).unwrap_or("")
    }

    /// Some message carries an image: only a vision model can answer (no cache, no
    /// algorithmic route, no text-only rewrites of the conversation).
    pub fn has_images(&self) -> bool {
        self.messages.iter().any(|m| !m.images.is_empty())
    }
}

/// A request after normalization (ARCHITECTURE §4 step 1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NormalizedRequest {
    pub request: Request,
    /// The task text exactly as the user wrote it (used for prompts and answers).
    pub text: String,
    /// NFKC + collapsed whitespace + lowercase + ё→е. Only for cache keys and matching.
    pub key_text: String,
    pub language: Language,
    pub budget: Budget,
}

/// Where the answer came from and how (explainability, ТЗ §3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Provenance {
    pub route: RouteKind,
    /// Executor that produced the final output, e.g. `algo.arith`, `llama-server`.
    pub executor: String,
    pub model: Option<ModelId>,
    /// Cache layer on a hit (`exact`, `semantic`, ...).
    pub cache_layer: Option<String>,
    pub decision: Option<RouteDecision>,
    pub escalations: Vec<Escalation>,
    /// The plan was downgraded because of resource pressure.
    pub degraded: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Escalation {
    pub from: String,
    pub to: String,
    pub reason: String,
}

/// Measured cost of a request. Every field is measured, never estimated.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct ExecStats {
    pub total_ms: f64,
    pub ttft_ms: Option<f64>,
    pub queue_ms: f64,
    /// CPU time of the engine process plus attributed runtime CPU, when measurable.
    pub cpu_ms: Option<f64>,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub decode_tokens_per_s: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Response {
    pub id: RequestId,
    pub output: Output,
    /// Why generation stopped, for neural outputs (OpenAI `finish_reason`).
    #[serde(default)]
    pub finish_reason: Option<FinishReason>,
    pub citations: Vec<Citation>,
    pub provenance: Provenance,
    pub stats: ExecStats,
}

impl Response {
    pub fn text(&self) -> String {
        self.output.to_text()
    }
}

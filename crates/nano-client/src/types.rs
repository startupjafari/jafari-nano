//! Request/response types of the API (mirrors `docs/api/openapi.json`). Fields the client
//! does not interpret are kept as `serde_json::Value` so new server fields never break it.

use serde::{Deserialize, Serialize};

/// `{"error": {...}}` — every non-2xx response and the SSE error event.
#[derive(Debug, Clone, Deserialize)]
pub struct ErrorEnvelope {
    pub error: WireError,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WireError {
    pub code: String,
    pub message: String,
    #[serde(default)]
    pub retryable: bool,
    #[serde(default, rename = "type")]
    pub kind: Option<String>,
    #[serde(default)]
    pub request_id: Option<String>,
    /// Localizable form of the message (`{code, message, params}`), when the server has one.
    #[serde(default)]
    pub reason: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Health {
    pub status: String,
    pub version: String,
    pub uptime_secs: u64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Capabilities {
    /// Chat/completion endpoints are mounted.
    pub chat: bool,
    /// `model: "auto"` is served by the Nano Router (otherwise pinned models only).
    #[serde(default)]
    pub router: bool,
    pub local_inference: bool,
    pub embeddings: bool,
    /// `POST /api/v1/knowledge/documents/{id}/digest` is available (older daemons: false).
    #[serde(default)]
    pub knowledge_digest: bool,
    pub auth_required: bool,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Ready {
    pub ready: bool,
    pub status: String,
    pub capabilities: Capabilities,
    #[serde(default)]
    pub notes: Vec<String>,
}

/// A background job (`/api/v1/jobs/{id}`).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Job {
    pub id: String,
    pub kind: String,
    /// `queued`, `running`, `succeeded`, `failed`, `cancelled`.
    pub state: String,
    pub progress: Option<f32>,
    pub message: Option<String>,
    pub created_at: i64,
    pub started_at: Option<i64>,
    pub finished_at: Option<i64>,
    #[serde(default)]
    pub cancel_requested: bool,
    pub result: Option<serde_json::Value>,
    pub error: Option<JobError>,
    /// Current stage of a multi-stage job (`genome_optimize`).
    #[serde(default)]
    pub stage: Option<JobStage>,
    /// Job-specific progress (`knowledge_digest`: `phase`, `done`/`total`, `eta_ms`, ...).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub details: Option<serde_json::Value>,
}

/// Stage of a multi-stage job: `progress` = `(index + fraction) / count`.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct JobStage {
    pub name: String,
    pub index: usize,
    pub count: usize,
    pub fraction: f32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct JobError {
    pub code: String,
    pub message: String,
    #[serde(default)]
    pub retryable: bool,
}

impl Job {
    pub fn is_final(&self) -> bool {
        matches!(self.state.as_str(), "succeeded" | "failed" | "cancelled")
    }

    pub fn succeeded(&self) -> bool {
        self.state == "succeeded"
    }
}

/// `POST /api/v1/models`: register a GGUF inside the daemon's models directory.
#[derive(Debug, Clone, Default, Serialize)]
pub struct AddModel {
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// `in_place` (default for the API), `copy`, `hardlink`, `move`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tier: Option<String>,
    /// Vision projector (`mmproj-*.gguf`) to link, a daemon-side path like `path`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub projector: Option<String>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub accept_projector_license: bool,
}

/// `POST /api/v1/models/{id}/vision`: switch image input, link or unlink the projector.
#[derive(Debug, Clone, Default, Serialize)]
pub struct VisionChange {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    /// Daemon-side path of a `mmproj-*.gguf` (models directory or an allowed directory).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub projector: Option<String>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub accept_license: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub unlink: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub delete_file: bool,
}

/// `POST /api/v1/benchmark/run` (only the `micro` suite runs in the daemon).
#[derive(Debug, Clone, Serialize)]
pub struct BenchRun {
    pub suite: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub filter: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rounds: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub iters: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warmup_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

impl Default for BenchRun {
    fn default() -> Self {
        BenchRun { suite: "micro".into(), filter: None, rounds: None, iters: None, warmup_ms: None, label: None }
    }
}

/// `POST /api/v1/knowledge/documents/{id}/digest`: read the whole document with a local
/// model (job `knowledge_digest`).
#[derive(Debug, Clone, Default, Serialize)]
pub struct DigestRequest {
    /// The task for the whole document; `None` = a summary.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instruction: Option<String>,
    /// `fast` or `standard` (default: the daemon's `engine.default_mode`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    /// Output language: `kk`, `ru`, `en` (default `en`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lang: Option<String>,
    /// A registered model id (default: the model for the mode's tier).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

/// `POST /api/v1/knowledge/documents` (JSON form).
#[derive(Debug, Clone, Default, Serialize)]
pub struct AddDocument {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub collection: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content_base64: Option<String>,
    /// A file or directory on the daemon host inside `knowledge.ingest_roots`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub replace: Option<bool>,
}

/// `POST /v1/embeddings`.
#[derive(Debug, Clone, Serialize)]
pub struct EmbeddingsRequest {
    pub model: String,
    pub input: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encoding_format: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dimensions: Option<usize>,
}

impl EmbeddingsRequest {
    /// Embed with the installed static embedder.
    pub fn new(input: Vec<String>) -> Self {
        EmbeddingsRequest { model: "static".into(), input, encoding_format: None, dimensions: None }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct EmbeddingsResponse {
    pub object: String,
    pub data: Vec<Embedding>,
    pub model: String,
    pub usage: EmbeddingsUsage,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Embedding {
    pub index: usize,
    /// Float array, or a base64 string with `encoding_format = "base64"`.
    pub embedding: serde_json::Value,
}

impl Embedding {
    pub fn vector(&self) -> Option<Vec<f32>> {
        self.embedding.as_array().map(|a| a.iter().filter_map(|v| v.as_f64()).map(|v| v as f32).collect())
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct EmbeddingsUsage {
    pub prompt_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    /// Images as `data:` URLs (see [`image_data_url`]); sent as OpenAI `image_url` parts
    /// after the text. Never filled from responses.
    #[serde(skip)]
    pub images: Vec<String>,
}

impl ChatMessage {
    pub fn new(role: &str, content: impl Into<String>) -> Self {
        ChatMessage { role: role.into(), content: content.into(), images: Vec::new() }
    }

    /// A user message with images (`data:` URLs, e.g. from [`image_data_url`]).
    pub fn user_with_images(content: impl Into<String>, images: Vec<String>) -> Self {
        ChatMessage { role: "user".into(), content: content.into(), images }
    }
}

impl Serialize for ChatMessage {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut m = s.serialize_map(Some(2))?;
        m.serialize_entry("role", &self.role)?;
        if self.images.is_empty() {
            m.serialize_entry("content", &self.content)?;
        } else {
            let mut parts = Vec::with_capacity(self.images.len() + 1);
            if !self.content.is_empty() {
                parts.push(serde_json::json!({"type": "text", "text": self.content}));
            }
            for url in &self.images {
                parts.push(serde_json::json!({"type": "image_url", "image_url": {"url": url}}));
            }
            m.serialize_entry("content", &parts)?;
        }
        m.end()
    }
}

/// `data:image/<png|jpeg|webp>;base64,...` for an image file's bytes; `None` when the bytes
/// are not PNG, JPEG or WebP (checked by signature; the server checks again and re-encodes).
pub fn image_data_url(bytes: &[u8]) -> Option<String> {
    let mime = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        "image/png"
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        "image/jpeg"
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        "image/webp"
    } else {
        return None;
    };
    Some(format!("data:{mime};base64,{}", base64(bytes)))
}

/// Standard base64 with padding (RFC 4648).
fn base64(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let n =
            (u32::from(c[0]) << 16) | (u32::from(*c.get(1).unwrap_or(&0)) << 8) | u32::from(*c.get(2).unwrap_or(&0));
        out.push(T[(n >> 18) as usize & 63] as char);
        out.push(T[(n >> 12) as usize & 63] as char);
        out.push(if c.len() > 1 { T[(n >> 6) as usize & 63] as char } else { '=' });
        out.push(if c.len() > 2 { T[n as usize & 63] as char } else { '=' });
    }
    out
}

/// The `nano` extension object (router controls).
#[derive(Debug, Clone, Default, Serialize)]
pub struct NanoOptions {
    /// `fast`, `standard`, `deep`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub collections: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub use_memory: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub force_route: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allow_neural: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_latency_ms: Option<u64>,
    /// Chat attachment ids ([`crate::NanoClient::upload_attachment`]).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<String>,
}

impl NanoOptions {
    fn is_empty(&self) -> bool {
        self.attachments.is_empty()
            && self.mode.is_none()
            && self.collections.is_empty()
            && self.session_id.is_none()
            && !self.use_memory
            && self.force_route.is_none()
            && self.allow_neural.is_none()
            && self.max_latency_ms.is_none()
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct StreamOptions {
    pub include_usage: bool,
}

/// `POST /v1/chat/completions`.
#[derive(Debug, Clone, Serialize)]
pub struct ChatRequest {
    /// `auto` (router decides) or a registered model id.
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "NanoOptions::is_empty")]
    pub nano: NanoOptions,
}

impl ChatRequest {
    pub fn new(messages: Vec<ChatMessage>) -> Self {
        ChatRequest {
            model: "auto".into(),
            messages,
            stream: false,
            stream_options: None,
            max_tokens: None,
            nano: NanoOptions::default(),
        }
    }

    /// One user message, router decides.
    pub fn user(text: impl Into<String>) -> Self {
        ChatRequest::new(vec![ChatMessage::new("user", text)])
    }

    pub fn mode(mut self, mode: &str) -> Self {
        self.nano.mode = Some(mode.into());
        self
    }

    pub fn max_tokens(mut self, n: u32) -> Self {
        self.max_tokens = Some(n);
        self
    }
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct Usage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletion {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: Option<Usage>,
    /// Provenance, stats, citations (Nano extension).
    pub nano: Option<serde_json::Value>,
}

impl ChatCompletion {
    pub fn text(&self) -> &str {
        self.choices.first().map_or("", |c| c.message.content.as_str())
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatChoice {
    pub index: u32,
    pub message: ChatMessage,
    pub finish_reason: Option<String>,
}

/// One SSE chunk of a streamed chat completion.
#[derive(Debug, Clone, Deserialize)]
pub struct ChatChunk {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    #[serde(default)]
    pub choices: Vec<ChunkChoice>,
    pub usage: Option<Usage>,
    pub nano: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChunkChoice {
    pub index: u32,
    pub delta: Delta,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Delta {
    pub role: Option<String>,
    pub content: Option<String>,
}

impl ChatChunk {
    pub fn delta_text(&self) -> Option<&str> {
        self.choices.first().and_then(|c| c.delta.content.as_deref()).filter(|t| !t.is_empty())
    }

    pub fn finish_reason(&self) -> Option<&str> {
        self.choices.first().and_then(|c| c.finish_reason.as_deref())
    }
}

/// `POST /v1/completions`.
#[derive(Debug, Clone, Serialize)]
pub struct CompletionRequest {
    pub model: String,
    pub prompt: String,
    pub stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "NanoOptions::is_empty")]
    pub nano: NanoOptions,
}

impl CompletionRequest {
    pub fn new(prompt: impl Into<String>) -> Self {
        CompletionRequest {
            model: "auto".into(),
            prompt: prompt.into(),
            stream: false,
            max_tokens: None,
            nano: NanoOptions::default(),
        }
    }
}

/// A text completion, or one SSE chunk of a streamed one.
#[derive(Debug, Clone, Deserialize)]
pub struct Completion {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    #[serde(default)]
    pub choices: Vec<TextChoice>,
    pub usage: Option<Usage>,
    pub nano: Option<serde_json::Value>,
}

impl Completion {
    pub fn text(&self) -> &str {
        self.choices.first().map_or("", |c| c.text.as_str())
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct TextChoice {
    pub index: u32,
    pub text: String,
    pub finish_reason: Option<String>,
}

/// Answer of the daemon's MCP endpoint (`POST /mcp`).
#[derive(Debug, Clone, PartialEq)]
pub struct McpReply {
    pub status: u16,
    /// `Mcp-Session-Id` (sent on `initialize`).
    pub session_id: Option<String>,
    /// The JSON-RPC response (`None` for `202 Accepted`).
    pub body: Option<serde_json::Value>,
}

/// One event of `GET /api/v1/jobs/{id}/events` / `GET /api/v1/jobs/events` (the `type`
/// field of the JSON payload).
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum JobEvent {
    /// The job (one-job stream) or the newest jobs (all-jobs stream) as they are now;
    /// first, and again after `lagged`.
    Snapshot {
        #[serde(default)]
        job: Option<Job>,
        #[serde(default)]
        jobs: Vec<Job>,
    },
    /// State changed (created, started, cancellation requested).
    State {
        job: Job,
    },
    Progress {
        id: String,
        state: String,
        progress: Option<f32>,
        stage: Option<JobStage>,
        message: Option<String>,
        #[serde(default)]
        details: Option<serde_json::Value>,
    },
    Log {
        id: String,
        seq: u64,
        ts: i64,
        line: String,
    },
    /// Final state; a one-job stream ends after it.
    Done {
        job: Job,
    },
    /// Events were missed; a fresh snapshot follows.
    Lagged {
        missed: u64,
    },
}

#[cfg(test)]
mod vision_tests {
    use super::*;

    #[test]
    fn images_go_out_as_image_url_parts() {
        let png = b"\x89PNG\r\n\x1a\nrest";
        let url = image_data_url(png).unwrap();
        assert!(url.starts_with("data:image/png;base64,iVBORw0KGg"), "{url}");
        assert_eq!(image_data_url(b"GIF89a"), None);
        for (raw, enc) in [(&b"f"[..], "Zg=="), (b"Ma", "TWE="), (b"foobar", "Zm9vYmFy"), (b"\xff\xfe", "//4=")] {
            assert_eq!(base64(raw), enc);
        }
        let m = ChatMessage::user_with_images("what?", vec![url.clone()]);
        let v = serde_json::to_value(&m).unwrap();
        assert_eq!(v["content"][0], serde_json::json!({"type": "text", "text": "what?"}));
        assert_eq!(v["content"][1]["image_url"]["url"], url.as_str());
        let plain = serde_json::to_value(ChatMessage::new("user", "hi")).unwrap();
        assert_eq!(plain, serde_json::json!({"role": "user", "content": "hi"}));
    }
}

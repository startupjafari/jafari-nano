//! # nano-client
//!
//! Thin async Rust client for the Jafari Nano HTTP API (TD-028). It contains no engine
//! logic: every call is one HTTP request to a running `jafari-nano serve`.
//!
//! ```no_run
//! # async fn demo() -> Result<(), nano_client::ClientError> {
//! use futures_util::StreamExt;
//! use nano_client::{ChatRequest, NanoClient};
//!
//! let client = NanoClient::new("http://127.0.0.1:8690", None)?;
//! println!("{:?}", client.health().await?);
//! let mut stream = client.chat_stream(&ChatRequest::user("Привет!"), None).await?;
//! while let Some(ev) = stream.next().await {
//!     if let Some(text) = ev?.delta_text() {
//!         print!("{text}");
//!     }
//! }
//! # Ok(()) }
//! ```
//!
//! Errors are typed ([`ClientError`]): API errors carry the stable `code` from the server
//! (`not_found`, `rate_limited`, ...), the HTTP status, `retryable` and the request id.

mod daemon;
mod sse;
mod types;

pub use daemon::{DAEMON_FILE, DaemonInfo};
pub use types::*;

use futures_util::{Stream, StreamExt};
use reqwest::{Method, RequestBuilder, StatusCode};
use serde::Serialize;
use serde::de::DeserializeOwned;
use std::pin::Pin;
use std::time::Duration;

/// Header carrying the request id (also used to cancel a running request).
pub const REQUEST_ID_HEADER: &str = "x-request-id";

/// Errors of the client.
#[derive(Debug, Clone, thiserror::Error)]
pub enum ClientError {
    /// The server answered with a structured error.
    #[error("{message}")]
    Api {
        status: u16,
        /// Stable code (`NanoError::code` on the server).
        code: String,
        message: String,
        retryable: bool,
        request_id: Option<String>,
        retry_after_secs: Option<u64>,
        /// Localizable form of `message` (`{code, message, params}`), when the server sent one.
        reason: Option<serde_json::Value>,
    },
    /// The daemon could not be reached (not running, wrong address, firewall).
    #[error("cannot connect to {url}: {message}")]
    Connect { url: String, message: String },
    #[error("request timed out")]
    Timeout,
    #[error("transport error: {0}")]
    Transport(String),
    /// The server's answer was not what the API specifies.
    #[error("invalid response: {0}")]
    Decode(String),
    #[error("invalid client configuration: {0}")]
    Config(String),
}

impl ClientError {
    /// The stable error code: the server's for API errors, `transport`/`connect`/... else.
    pub fn code(&self) -> &str {
        match self {
            ClientError::Api { code, .. } => code,
            ClientError::Connect { .. } => "connect",
            ClientError::Timeout => "timeout",
            ClientError::Transport(_) => "transport",
            ClientError::Decode(_) => "decode",
            ClientError::Config(_) => "config",
        }
    }

    pub fn status(&self) -> Option<u16> {
        match self {
            ClientError::Api { status, .. } => Some(*status),
            _ => None,
        }
    }

    pub fn is_retryable(&self) -> bool {
        match self {
            ClientError::Api { retryable, .. } => *retryable,
            ClientError::Connect { .. } | ClientError::Timeout | ClientError::Transport(_) => true,
            _ => false,
        }
    }

    fn from_reqwest(e: reqwest::Error, url: &str) -> Self {
        if e.is_timeout() {
            ClientError::Timeout
        } else if e.is_connect() {
            ClientError::Connect { url: url.to_string(), message: root_cause(&e) }
        } else if e.is_decode() {
            ClientError::Decode(e.to_string())
        } else {
            ClientError::Transport(root_cause(&e))
        }
    }
}

fn root_cause(e: &(dyn std::error::Error + 'static)) -> String {
    let mut cur = e;
    while let Some(next) = cur.source() {
        cur = next;
    }
    cur.to_string()
}

pub type ClientResult<T> = Result<T, ClientError>;

/// A boxed stream of SSE events.
pub type EventStream<T> = Pin<Box<dyn Stream<Item = ClientResult<T>> + Send>>;

/// The client. Cheap to clone (shares the connection pool).
#[derive(Debug, Clone)]
pub struct NanoClient {
    http: reqwest::Client,
    base: String,
    api_key: Option<String>,
    timeout: Option<Duration>,
}

fn is_loopback_url(url: &str) -> bool {
    let rest = url.split("://").nth(1).unwrap_or(url);
    let host = rest.split('/').next().unwrap_or("");
    let host = if host.starts_with('[') {
        host.split(']').next().unwrap_or("").trim_start_matches('[')
    } else {
        host.rsplit_once(':').map_or(host, |(h, _)| h)
    };
    host.eq_ignore_ascii_case("localhost") || host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// Install the process-wide rustls crypto provider (ring) if none is installed yet.
///
/// reqwest panics when building a client if its `rustls-no-provider` feature is on (it is
/// whenever `nano-infer` with its default `tls` feature is in the same build) and no
/// provider was installed. Programs that build their own `reqwest` clients next to
/// nano-client call this once at startup. No-op without the `tls` feature.
pub fn ensure_tls_provider() {
    #[cfg(feature = "tls")]
    install_tls_provider();
}

#[cfg(feature = "tls")]
fn install_tls_provider() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if rustls::crypto::CryptoProvider::get_default().is_none() {
            let _ = rustls::crypto::ring::default_provider().install_default();
        }
    });
}

impl NanoClient {
    /// `base_url` like `http://127.0.0.1:8690`. `api_key` is sent as `Authorization: Bearer`.
    pub fn new(base_url: &str, api_key: Option<String>) -> ClientResult<Self> {
        let base = base_url.trim_end_matches('/').to_string();
        if !(base.starts_with("http://") || base.starts_with("https://")) {
            return Err(ClientError::Config(format!("base URL must start with http:// or https://: `{base}`")));
        }
        #[cfg(not(feature = "tls"))]
        if base.starts_with("https://") {
            return Err(ClientError::Config("https:// needs nano-client built with the `tls` feature".into()));
        }
        #[cfg(feature = "tls")]
        install_tls_provider();
        let mut b = reqwest::Client::builder().connect_timeout(Duration::from_secs(3)).tcp_nodelay(true);
        if is_loopback_url(&base) {
            // A system proxy must never see local traffic or the API key.
            b = b.no_proxy();
        }
        // Plain-HTTP clients need no root store: an empty one keeps the client buildable
        // where the system has no CA certificates (minimal containers).
        #[cfg(feature = "tls")]
        if base.starts_with("http://") {
            b = b.tls_certs_only(Vec::<reqwest::Certificate>::new());
        }
        let http = b.build().map_err(|e| ClientError::Config(e.to_string()))?;
        Ok(NanoClient { http, base, api_key, timeout: None })
    }

    /// Connect to the daemon described by `<data_dir>/daemon.json`.
    pub fn from_daemon(info: &DaemonInfo, api_key: Option<String>) -> ClientResult<Self> {
        NanoClient::new(&info.address, api_key)
    }

    /// Overall timeout for non-streaming calls (default: none).
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    pub fn base_url(&self) -> &str {
        &self.base
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.base)
    }

    fn request(&self, method: Method, path: &str) -> RequestBuilder {
        let mut rb = self.http.request(method, self.url(path));
        if let Some(k) = &self.api_key {
            rb = rb.bearer_auth(k);
        }
        rb
    }

    async fn send(&self, rb: RequestBuilder, streaming: bool) -> ClientResult<reqwest::Response> {
        let rb = match (self.timeout, streaming) {
            (Some(t), false) => rb.timeout(t),
            _ => rb,
        };
        let resp = rb.send().await.map_err(|e| ClientError::from_reqwest(e, &self.base))?;
        if resp.status().is_success() { Ok(resp) } else { Err(api_error(resp).await) }
    }

    async fn json<T: DeserializeOwned>(&self, rb: RequestBuilder) -> ClientResult<T> {
        let resp = self.send(rb, false).await?;
        let bytes = resp.bytes().await.map_err(|e| ClientError::from_reqwest(e, &self.base))?;
        serde_json::from_slice(&bytes).map_err(|e| ClientError::Decode(format!("{e}: {}", preview(&bytes))))
    }

    async fn get<T: DeserializeOwned>(&self, path: &str) -> ClientResult<T> {
        self.json(self.request(Method::GET, path)).await
    }

    async fn post<B: Serialize + ?Sized, T: DeserializeOwned>(&self, path: &str, body: &B) -> ClientResult<T> {
        self.json(self.request(Method::POST, path).json(body)).await
    }

    // ------------------------------------------------------------------ service

    pub async fn health(&self) -> ClientResult<Health> {
        self.get("/health").await
    }

    /// Readiness. Returns the body for both 200 and 503 (`ready = false`).
    pub async fn ready(&self) -> ClientResult<Ready> {
        let rb = self.request(Method::GET, "/ready");
        let resp = rb.send().await.map_err(|e| ClientError::from_reqwest(e, &self.base))?;
        let status = resp.status();
        if status.is_success() || status == StatusCode::SERVICE_UNAVAILABLE {
            let bytes = resp.bytes().await.map_err(|e| ClientError::from_reqwest(e, &self.base))?;
            serde_json::from_slice(&bytes).map_err(|e| ClientError::Decode(e.to_string()))
        } else {
            Err(api_error(resp).await)
        }
    }

    /// Prometheus text exposition.
    pub async fn metrics(&self) -> ClientResult<String> {
        let resp = self.send(self.request(Method::GET, "/metrics"), false).await?;
        resp.text().await.map_err(|e| ClientError::from_reqwest(e, &self.base))
    }

    pub async fn openapi(&self) -> ClientResult<serde_json::Value> {
        self.get("/openapi.json").await
    }

    // ------------------------------------------------------------------ native

    pub async fn system(&self) -> ClientResult<serde_json::Value> {
        self.get("/api/v1/system").await
    }

    pub async fn hardware(&self) -> ClientResult<serde_json::Value> {
        self.get("/api/v1/hardware").await
    }

    pub async fn models(&self) -> ClientResult<serde_json::Value> {
        self.get("/api/v1/models").await
    }

    pub async fn model(&self, id: &str) -> ClientResult<serde_json::Value> {
        self.get(&format!("/api/v1/models/{}", encode_segment(id))).await
    }

    /// Register a GGUF, `.jng` or safetensors directory that is already inside the daemon's
    /// models directory or allowed directories (job).
    pub async fn add_model(&self, req: &AddModel) -> ClientResult<Job> {
        self.post("/api/v1/models", req).await
    }

    pub async fn remove_model(&self, id: &str, delete_file: bool) -> ClientResult<serde_json::Value> {
        let rb = self
            .request(Method::DELETE, &format!("/api/v1/models/{}", encode_segment(id)))
            .query(&[("delete_file", delete_file)]);
        self.json(rb).await
    }

    /// Start loading a model (job). Use [`NanoClient::wait_job`] to wait for it.
    pub async fn load_model(&self, id: &str) -> ClientResult<Job> {
        self.post(&format!("/api/v1/models/{}/load", encode_segment(id)), &serde_json::json!({})).await
    }

    pub async fn unload_model(&self, id: &str) -> ClientResult<serde_json::Value> {
        self.post(&format!("/api/v1/models/{}/unload", encode_segment(id)), &serde_json::json!({})).await
    }

    /// Switch image input of a GGUF model, link or unlink its projector (admin). The answer
    /// is the model status plus `unloaded` (a loaded instance that no longer matched).
    pub async fn set_model_vision(&self, id: &str, change: &VisionChange) -> ClientResult<serde_json::Value> {
        self.post(&format!("/api/v1/models/{}/vision", encode_segment(id)), change).await
    }

    // ------------------------------------------------------------------ library (ТЗ-3)

    pub async fn model_files(&self, id: &str) -> ClientResult<serde_json::Value> {
        self.get(&format!("/api/v1/models/{}/files", encode_segment(id))).await
    }

    pub async fn model_provenance(&self, id: &str) -> ClientResult<serde_json::Value> {
        self.get(&format!("/api/v1/models/{}/provenance", encode_segment(id))).await
    }

    pub async fn rename_model(&self, id: &str, display_name: &str) -> ClientResult<serde_json::Value> {
        let body = serde_json::json!({ "display_name": display_name });
        self.post(&format!("/api/v1/models/{}/rename", encode_segment(id)), &body).await
    }

    /// Copy a model to `new_id` (job).
    pub async fn clone_model(&self, id: &str, new_id: &str, display_name: Option<&str>) -> ClientResult<Job> {
        let body = serde_json::json!({ "new_id": new_id, "display_name": display_name });
        self.post(&format!("/api/v1/models/{}/clone", encode_segment(id)), &body).await
    }

    /// Move a model's files to a server directory inside the allowed dirs (job).
    pub async fn move_model(&self, id: &str, destination: &str) -> ClientResult<Job> {
        let body = serde_json::json!({ "destination": destination });
        self.post(&format!("/api/v1/models/{}/move", encode_segment(id)), &body).await
    }

    /// Copy a model out to `<destination>/<id>/`; `format`: `original` or `safetensors` (job).
    pub async fn export_model(&self, id: &str, destination: &str, format: Option<&str>) -> ClientResult<Job> {
        let body = serde_json::json!({ "destination": destination, "format": format });
        self.post(&format!("/api/v1/models/{}/export", encode_segment(id)), &body).await
    }

    // ------------------------------------------------------------------ hub & downloads

    pub async fn hub_sources(&self) -> ClientResult<serde_json::Value> {
        self.get("/api/v1/hub/sources").await
    }

    /// `query`: `(name, value)` pairs of `GET /api/v1/hub/search` (source, q, author,
    /// task, format, sort, limit, cursor).
    pub async fn hub_search(&self, query: &[(&str, String)]) -> ClientResult<serde_json::Value> {
        self.json(self.request(Method::GET, "/api/v1/hub/search").query(query)).await
    }

    pub async fn hub_model(&self, source: &str, id: &str, revision: Option<&str>) -> ClientResult<serde_json::Value> {
        let mut rb =
            self.request(Method::GET, &format!("/api/v1/hub/models/{}/{}", encode_segment(source), encode_segment(id)));
        if let Some(r) = revision {
            rb = rb.query(&[("revision", r)]);
        }
        self.json(rb).await
    }

    /// `body`: `PlanRequest` of the OpenAPI spec.
    pub async fn hub_plan(&self, body: &serde_json::Value) -> ClientResult<serde_json::Value> {
        self.post("/api/v1/hub/plan", body).await
    }

    pub async fn downloads(&self) -> ClientResult<serde_json::Value> {
        self.get("/api/v1/downloads").await
    }

    /// Enqueue a download (`EnqueueDownload`). A license needing confirmation is the
    /// error code `license_confirmation_required` (HTTP 409).
    pub async fn enqueue_download(&self, body: &serde_json::Value) -> ClientResult<serde_json::Value> {
        self.post("/api/v1/downloads", body).await
    }

    pub async fn download(&self, id: &str) -> ClientResult<serde_json::Value> {
        self.get(&format!("/api/v1/downloads/{}", encode_segment(id))).await
    }

    /// Cancel (if running) and forget a download.
    pub async fn remove_download(&self, id: &str) -> ClientResult<serde_json::Value> {
        self.json(self.request(Method::DELETE, &format!("/api/v1/downloads/{}", encode_segment(id)))).await
    }

    pub async fn pause_download(&self, id: &str) -> ClientResult<serde_json::Value> {
        self.post(&format!("/api/v1/downloads/{}/pause", encode_segment(id)), &serde_json::json!({})).await
    }

    pub async fn resume_download(&self, id: &str) -> ClientResult<serde_json::Value> {
        self.post(&format!("/api/v1/downloads/{}/resume", encode_segment(id)), &serde_json::json!({})).await
    }

    pub async fn download_settings(&self) -> ClientResult<serde_json::Value> {
        self.get("/api/v1/downloads/settings").await
    }

    pub async fn set_download_settings(&self, body: &serde_json::Value) -> ClientResult<serde_json::Value> {
        self.post("/api/v1/downloads/settings", body).await
    }

    // ------------------------------------------------------------------ license

    /// `body`: `{models, operation, commercial?, will_distribute?}`.
    pub async fn license_evaluate(&self, body: &serde_json::Value) -> ClientResult<serde_json::Value> {
        self.post("/api/v1/license/evaluate", body).await
    }

    pub async fn license_accept(&self, body: &serde_json::Value) -> ClientResult<serde_json::Value> {
        self.post("/api/v1/license/accept", body).await
    }

    pub async fn license_acceptances(&self) -> ClientResult<serde_json::Value> {
        self.get("/api/v1/license/acceptances").await
    }

    // ------------------------------------------------------------------ hardware

    pub async fn hardware_report(&self, bandwidth: bool, disk: Option<&str>) -> ClientResult<serde_json::Value> {
        let mut q: Vec<(&str, String)> = vec![("bandwidth", bandwidth.to_string())];
        if let Some(d) = disk {
            q.push(("disk", d.to_string()));
        }
        self.json(self.request(Method::GET, "/api/v1/hardware/report").query(&q)).await
    }

    pub async fn hardware_recommend(&self, model: &str, context: Option<u32>) -> ClientResult<serde_json::Value> {
        let mut q: Vec<(&str, String)> = vec![("model", model.to_string())];
        if let Some(c) = context {
            q.push(("context", c.to_string()));
        }
        self.json(self.request(Method::GET, "/api/v1/hardware/recommend").query(&q)).await
    }

    // ------------------------------------------------------------------ genome & fusion

    pub async fn genome_inspect(&self, model: &str) -> ClientResult<serde_json::Value> {
        self.get(&format!("/api/v1/genome/inspect/{}", encode_segment(model))).await
    }

    pub async fn genome_verify(&self, model: &str) -> ClientResult<Job> {
        self.post(&format!("/api/v1/genome/verify/{}", encode_segment(model)), &serde_json::json!({})).await
    }

    /// `body`: `GenomeConvert` (job).
    pub async fn genome_convert(&self, body: &serde_json::Value) -> ClientResult<Job> {
        self.post("/api/v1/genome/convert", body).await
    }

    /// `body`: `GenomeOptimize` (job; the result embeds the pipeline report).
    pub async fn genome_optimize(&self, body: &serde_json::Value) -> ClientResult<Job> {
        self.post("/api/v1/genome/optimize", body).await
    }

    pub async fn fusion_analyze(&self, body: &serde_json::Value) -> ClientResult<serde_json::Value> {
        self.post("/api/v1/fusion/analyze", body).await
    }

    /// `body`: `FusionMerge` (job).
    pub async fn fusion_merge(&self, body: &serde_json::Value) -> ClientResult<Job> {
        self.post("/api/v1/fusion/merge", body).await
    }

    pub async fn runtimes(&self) -> ClientResult<serde_json::Value> {
        self.get("/api/v1/runtimes").await
    }

    pub async fn runtime_status(&self) -> ClientResult<serde_json::Value> {
        self.get("/api/v1/runtimes/status").await
    }

    /// `{router, recent}`: router decision statistics and the 50 latest decisions.
    pub async fn router_stats(&self) -> ClientResult<serde_json::Value> {
        self.get("/api/v1/router/stats").await
    }

    /// Engine counters (`EngineStats`): requests, errors, routes, latency, tokens/s, queue.
    pub async fn stats(&self) -> ClientResult<serde_json::Value> {
        self.get("/api/v1/stats").await
    }

    /// Benchmark result files (`full = true` includes the schema-v1 documents).
    pub async fn benchmarks(&self, limit: usize, full: bool) -> ClientResult<serde_json::Value> {
        self.json(
            self.request(Method::GET, "/api/v1/benchmark")
                .query(&[("limit", limit.to_string()), ("full", full.to_string())]),
        )
        .await
    }

    pub async fn run_benchmark(&self, req: &BenchRun) -> ClientResult<Job> {
        self.post("/api/v1/benchmark/run", req).await
    }

    pub async fn knowledge(&self, collection: Option<&str>) -> ClientResult<serde_json::Value> {
        let mut rb = self.request(Method::GET, "/api/v1/knowledge");
        if let Some(c) = collection {
            rb = rb.query(&[("collection", c)]);
        }
        self.json(rb).await
    }

    /// Add a document from text, base64 or a daemon-side path (job).
    pub async fn add_document(&self, req: &AddDocument) -> ClientResult<Job> {
        self.post("/api/v1/knowledge/documents", req).await
    }

    /// Upload a file's raw bytes (job).
    pub async fn upload_document(&self, collection: Option<&str>, source: &str, bytes: Vec<u8>) -> ClientResult<Job> {
        let mut q = vec![("source", source.to_string())];
        if let Some(c) = collection {
            q.push(("collection", c.to_string()));
        }
        let rb = self
            .request(Method::POST, "/api/v1/knowledge/documents")
            .query(&q)
            .header(reqwest::header::CONTENT_TYPE, "application/octet-stream")
            .body(bytes);
        self.json(rb).await
    }

    /// Attach a file to chat messages (`POST /api/v1/chat/attachments`): returns its id,
    /// size in tokens and whether it goes inline in `mode` (`fast`/`standard`/`deep`).
    pub async fn upload_attachment(
        &self,
        name: &str,
        bytes: Vec<u8>,
        mode: Option<&str>,
    ) -> ClientResult<serde_json::Value> {
        let mut q = vec![("name", name.to_string())];
        if let Some(m) = mode {
            q.push(("mode", m.to_string()));
        }
        let rb = self
            .request(Method::POST, "/api/v1/chat/attachments")
            .query(&q)
            .header(reqwest::header::CONTENT_TYPE, "application/octet-stream")
            .body(bytes);
        self.json(rb).await
    }

    /// `DELETE /api/v1/chat/attachments/{id}`.
    pub async fn delete_attachment(&self, id: &str) -> ClientResult<serde_json::Value> {
        self.json(self.request(Method::DELETE, &format!("/api/v1/chat/attachments/{}", encode_segment(id)))).await
    }

    /// Read a whole document with a local model (job `knowledge_digest`): follow it with
    /// [`NanoClient::follow_job`]; progress is in `Job::details`, the answer in
    /// `result.text`.
    pub async fn digest_document(&self, id: &str, req: &DigestRequest) -> ClientResult<Job> {
        self.post(&format!("/api/v1/knowledge/documents/{}/digest", encode_segment(id)), req).await
    }

    pub async fn search(&self, query: &str, k: usize, collection: Option<&str>) -> ClientResult<serde_json::Value> {
        let mut q = vec![("q", query.to_string()), ("k", k.to_string())];
        if let Some(c) = collection {
            q.push(("collection", c.to_string()));
        }
        self.json(self.request(Method::GET, "/api/v1/knowledge/search").query(&q)).await
    }

    pub async fn cache_stats(&self) -> ClientResult<serde_json::Value> {
        self.get("/api/v1/cache/stats").await
    }

    pub async fn memory_stats(&self) -> ClientResult<serde_json::Value> {
        self.get("/api/v1/memory/stats").await
    }

    /// Sessions of the caller's tenant.
    pub async fn memory_sessions(&self) -> ClientResult<serde_json::Value> {
        self.get("/api/v1/memory/sessions").await
    }

    /// One session: info, summary and stored messages.
    pub async fn memory_session(&self, id: &str) -> ClientResult<serde_json::Value> {
        self.get(&format!("/api/v1/memory/sessions/{}", encode_segment(id))).await
    }

    pub async fn delete_memory_session(&self, id: &str) -> ClientResult<serde_json::Value> {
        self.json(self.request(Method::DELETE, &format!("/api/v1/memory/sessions/{}", encode_segment(id)))).await
    }

    pub async fn memory_facts(&self) -> ClientResult<serde_json::Value> {
        self.get("/api/v1/memory/facts").await
    }

    pub async fn delete_memory_fact(&self, id: i64) -> ClientResult<serde_json::Value> {
        self.json(self.request(Method::DELETE, &format!("/api/v1/memory/facts/{id}"))).await
    }

    /// Delete all memory of the caller's tenant.
    pub async fn clear_memory(&self) -> ClientResult<serde_json::Value> {
        self.json(self.request(Method::POST, "/api/v1/memory/clear")).await
    }

    pub async fn delete_document(&self, id: &str) -> ClientResult<serde_json::Value> {
        self.json(self.request(Method::DELETE, &format!("/api/v1/knowledge/documents/{}", encode_segment(id)))).await
    }

    pub async fn collections(&self) -> ClientResult<serde_json::Value> {
        self.get("/api/v1/knowledge/collections").await
    }

    pub async fn delete_collection(&self, name: &str) -> ClientResult<serde_json::Value> {
        self.json(self.request(Method::DELETE, &format!("/api/v1/knowledge/collections/{}", encode_segment(name))))
            .await
    }

    // ------------------------------------------------------------------ admin (admin key)

    pub async fn keys(&self) -> ClientResult<serde_json::Value> {
        self.get("/api/v1/keys").await
    }

    /// Create an API key; the response holds the secret (`key`) — the only time it is shown.
    pub async fn create_key(&self, name: &str, tenant: Option<&str>, admin: bool) -> ClientResult<serde_json::Value> {
        self.post("/api/v1/keys", &serde_json::json!({ "name": name, "tenant": tenant, "admin": admin })).await
    }

    pub async fn revoke_key(&self, id: &str) -> ClientResult<serde_json::Value> {
        self.json(self.request(Method::DELETE, &format!("/api/v1/keys/{}", encode_segment(id)))).await
    }

    /// Last `tail` lines of the daemon log file (redacted).
    pub async fn logs(&self, tail: usize) -> ClientResult<serde_json::Value> {
        self.json(self.request(Method::GET, "/api/v1/logs").query(&[("tail", tail)])).await
    }

    /// Effective configuration with value sources (redacted).
    pub async fn config(&self) -> ClientResult<serde_json::Value> {
        self.get("/api/v1/config").await
    }

    /// nano-optimize recommendations (`workload`: short | mixed | long).
    pub async fn optimize_recommendations(
        &self,
        model: Option<&str>,
        workload: Option<&str>,
    ) -> ClientResult<serde_json::Value> {
        let mut rb = self.request(Method::GET, "/api/v1/optimize/recommendations");
        if let Some(m) = model {
            rb = rb.query(&[("model", m)]);
        }
        if let Some(w) = workload {
            rb = rb.query(&[("workload", w)]);
        }
        self.json(rb).await
    }

    pub async fn jobs(&self) -> ClientResult<Vec<Job>> {
        #[derive(serde::Deserialize)]
        struct L {
            jobs: Vec<Job>,
        }
        Ok(self.get::<L>("/api/v1/jobs").await?.jobs)
    }

    pub async fn job(&self, id: &str) -> ClientResult<Job> {
        self.get(&format!("/api/v1/jobs/{}", encode_segment(id))).await
    }

    pub async fn cancel_job(&self, id: &str) -> ClientResult<Job> {
        self.post(&format!("/api/v1/jobs/{}/cancel", encode_segment(id)), &serde_json::json!({})).await
    }

    // --------------------------------------------------------------- agents / MCP

    /// `GET /api/v1/tools`.
    pub async fn tools(&self) -> ClientResult<serde_json::Value> {
        self.get("/api/v1/tools").await
    }

    /// `GET /api/v1/agents`.
    pub async fn agents(&self) -> ClientResult<serde_json::Value> {
        self.get("/api/v1/agents").await
    }

    /// `GET /api/v1/agents/{id}`: the full definition (system prompt included).
    pub async fn agent(&self, id: &str) -> ClientResult<serde_json::Value> {
        self.get(&format!("/api/v1/agents/{}", encode_segment(id))).await
    }

    /// `POST /api/v1/agents` (admin key): `{id?, name, description?, model?, system_prompt?,
    /// tools?, max_steps?, temperature?}`; the created agent.
    pub async fn create_agent(&self, body: &serde_json::Value) -> ClientResult<serde_json::Value> {
        self.post("/api/v1/agents", body).await
    }

    /// `PUT /api/v1/agents/{id}` (admin key): absent fields stay, `"model": null` = auto.
    pub async fn update_agent(&self, id: &str, body: &serde_json::Value) -> ClientResult<serde_json::Value> {
        self.json(self.request(Method::PUT, &format!("/api/v1/agents/{}", encode_segment(id))).json(body)).await
    }

    /// `DELETE /api/v1/agents/{id}` (admin key).
    pub async fn delete_agent(&self, id: &str) -> ClientResult<serde_json::Value> {
        self.json(self.request(Method::DELETE, &format!("/api/v1/agents/{}", encode_segment(id)))).await
    }

    /// `POST /api/v1/agents/{id}/runs` with `stream: false`: the finished run.
    pub async fn run_agent(&self, id: &str, input: &str) -> ClientResult<serde_json::Value> {
        self.post(
            &format!("/api/v1/agents/{}/runs", encode_segment(id)),
            &serde_json::json!({ "input": input, "stream": false }),
        )
        .await
    }

    /// `POST /api/v1/agents/{id}/runs` with `stream: true`: the run's events as JSON objects
    /// with a `type` (`run` first, then `step`, `delta`, `tool_call`, `tool_result`, and one
    /// of `final`, `error`, `cancelled`), ended by `[DONE]`. Errors before the run starts
    /// (unknown agent, no model) are HTTP errors. Dropping the stream closes the connection,
    /// which cancels the run on the server; [`NanoClient::cancel_agent_run`] does it
    /// explicitly.
    pub async fn run_agent_stream(&self, id: &str, input: &str) -> ClientResult<EventStream<serde_json::Value>> {
        let rb = self
            .request(Method::POST, &format!("/api/v1/agents/{}/runs", encode_segment(id)))
            .header(reqwest::header::ACCEPT, "text/event-stream")
            .json(&serde_json::json!({ "input": input, "stream": true }));
        let resp = self.send(rb, true).await?;
        Ok(sse::raw_json_events::<serde_json::Value>(resp))
    }

    /// `GET /api/v1/agents/{id}/runs`: summaries of the recent runs (newest first, up to 50).
    pub async fn agent_runs(&self, id: &str) -> ClientResult<serde_json::Value> {
        self.get(&format!("/api/v1/agents/{}/runs", encode_segment(id))).await
    }

    /// `GET /api/v1/agents/{id}/runs/{run}`: one run with its transcript (`events`).
    pub async fn agent_run(&self, id: &str, run: &str) -> ClientResult<serde_json::Value> {
        self.get(&format!("/api/v1/agents/{}/runs/{}", encode_segment(id), encode_segment(run))).await
    }

    /// `POST /api/v1/agents/{id}/runs/{run}/cancel`: `{"cancelled": bool}` (false when the
    /// run already ended).
    pub async fn cancel_agent_run(&self, id: &str, run: &str) -> ClientResult<serde_json::Value> {
        self.post(
            &format!("/api/v1/agents/{}/runs/{}/cancel", encode_segment(id), encode_segment(run)),
            &serde_json::json!({}),
        )
        .await
    }

    /// `GET /api/v1/mcp`: connection info of the MCP server.
    pub async fn mcp_info(&self) -> ClientResult<serde_json::Value> {
        self.get("/api/v1/mcp").await
    }

    /// One MCP message to the daemon's Streamable HTTP endpoint (`POST /mcp`). HTTP errors
    /// with a JSON-RPC body are returned as replies (the caller forwards them); only
    /// transport failures are `Err`.
    pub async fn mcp_post(
        &self,
        message: &serde_json::Value,
        session: Option<&str>,
        protocol: Option<&str>,
    ) -> ClientResult<McpReply> {
        let mut rb = self
            .request(Method::POST, "/mcp")
            .header(reqwest::header::ACCEPT, "application/json, text/event-stream")
            .json(message);
        if let Some(s) = session {
            rb = rb.header("mcp-session-id", s);
        }
        if let Some(p) = protocol {
            rb = rb.header("mcp-protocol-version", p);
        }
        let resp = rb.send().await.map_err(|e| ClientError::from_reqwest(e, &self.base))?;
        let status = resp.status().as_u16();
        let session_id = resp.headers().get("mcp-session-id").and_then(|v| v.to_str().ok()).map(str::to_string);
        let sse = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|c| c.starts_with("text/event-stream"));
        let bytes = resp.bytes().await.map_err(|e| ClientError::from_reqwest(e, &self.base))?;
        let body = if sse {
            // The last `data:` event that is a JSON-RPC response.
            String::from_utf8_lossy(&bytes)
                .lines()
                .filter_map(|l| l.strip_prefix("data:"))
                .filter_map(|d| serde_json::from_str::<serde_json::Value>(d.trim()).ok())
                .rfind(|v| v.get("id").is_some() && (v.get("result").is_some() || v.get("error").is_some()))
        } else if bytes.is_empty() {
            None
        } else {
            serde_json::from_slice(&bytes).ok()
        };
        Ok(McpReply { status, session_id, body })
    }

    /// `DELETE /mcp`: end an MCP session.
    pub async fn mcp_delete(&self, session: &str) -> ClientResult<u16> {
        let resp = self
            .request(Method::DELETE, "/mcp")
            .header("mcp-session-id", session)
            .send()
            .await
            .map_err(|e| ClientError::from_reqwest(e, &self.base))?;
        Ok(resp.status().as_u16())
    }

    /// Poll a job until it is final (`succeeded`, `failed`, `cancelled`) or `timeout`.
    pub async fn wait_job(&self, id: &str, poll: Duration, timeout: Option<Duration>) -> ClientResult<Job> {
        let start = std::time::Instant::now();
        loop {
            let j = self.job(id).await?;
            if j.is_final() {
                return Ok(j);
            }
            if timeout.is_some_and(|t| start.elapsed() >= t) {
                return Err(ClientError::Timeout);
            }
            tokio::time::sleep(poll).await;
        }
    }

    /// Follow one job as Server-Sent Events (`GET /api/v1/jobs/{id}/events`): a snapshot
    /// first, then state/progress/log events, `done` last (the stream then ends).
    /// `last_event_id` resumes: status lines newer than it are replayed.
    pub async fn job_events(&self, id: &str, last_event_id: Option<u64>) -> ClientResult<EventStream<JobEvent>> {
        let mut rb = self
            .request(Method::GET, &format!("/api/v1/jobs/{}/events", encode_segment(id)))
            .header(reqwest::header::ACCEPT, "text/event-stream");
        if let Some(l) = last_event_id {
            rb = rb.header("last-event-id", l.to_string());
        }
        let resp = self.send(rb, true).await?;
        Ok(sse::json_events_until_close::<JobEvent>(resp))
    }

    /// Every job visible to the key as Server-Sent Events (`GET /api/v1/jobs/events`).
    pub async fn jobs_events(&self) -> ClientResult<EventStream<JobEvent>> {
        let rb = self.request(Method::GET, "/api/v1/jobs/events").header(reqwest::header::ACCEPT, "text/event-stream");
        let resp = self.send(rb, true).await?;
        Ok(sse::json_events_until_close::<JobEvent>(resp))
    }

    /// Download events as Server-Sent Events (`GET /api/v1/downloads/events`): JSON objects
    /// with a `type` (`snapshot` first, then `state`, `file_state`, `progress`, `removed`,
    /// `lagged`).
    pub async fn download_events(&self) -> ClientResult<EventStream<serde_json::Value>> {
        let rb =
            self.request(Method::GET, "/api/v1/downloads/events").header(reqwest::header::ACCEPT, "text/event-stream");
        let resp = self.send(rb, true).await?;
        Ok(sse::json_events_until_close::<serde_json::Value>(resp))
    }

    /// Follow a job until it is final: over its event stream when the daemon offers one,
    /// else (older daemon, stream cap reached, connection lost) by polling `GET
    /// /api/v1/jobs/{id}` every `poll`, waiting `Retry-After` when rate limited. `on_update`
    /// sees every new state of the job.
    pub async fn follow_job(&self, first: Job, poll: Duration, mut on_update: impl FnMut(&Job)) -> ClientResult<Job> {
        let mut job = first;
        on_update(&job);
        if job.is_final() {
            return Ok(job);
        }
        if let Ok(mut events) = self.job_events(&job.id, None).await {
            while let Some(ev) = events.next().await {
                let Ok(ev) = ev else { break };
                match ev {
                    JobEvent::Snapshot { job: Some(j), .. } | JobEvent::State { job: j } => job = j,
                    JobEvent::Progress { state, progress, stage, message, details, .. } => {
                        job.state = state;
                        job.progress = progress;
                        job.stage = stage;
                        job.message = message;
                        if details.is_some() {
                            job.details = details;
                        }
                    }
                    JobEvent::Done { job: j } => {
                        on_update(&j);
                        return Ok(j);
                    }
                    _ => continue,
                }
                on_update(&job);
                if job.is_final() {
                    return Ok(job);
                }
            }
        }
        // Polling fallback.
        loop {
            match self.job(&job.id).await {
                Ok(j) => {
                    job = j;
                    on_update(&job);
                    if job.is_final() {
                        return Ok(job);
                    }
                    tokio::time::sleep(poll).await;
                }
                Err(ClientError::Api { code, retry_after_secs, .. }) if code == "rate_limited" => {
                    tokio::time::sleep(Duration::from_secs(retry_after_secs.unwrap_or(1).max(1))).await;
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Cancel a running chat/completion by its request id.
    pub async fn cancel_request(&self, request_id: &str) -> ClientResult<serde_json::Value> {
        self.post(&format!("/api/v1/requests/{}/cancel", encode_segment(request_id)), &serde_json::json!({})).await
    }

    // ------------------------------------------------------------------ OpenAI-compatible

    pub async fn openai_models(&self) -> ClientResult<serde_json::Value> {
        self.get("/v1/models").await
    }

    pub async fn embeddings(&self, req: &EmbeddingsRequest) -> ClientResult<EmbeddingsResponse> {
        self.post("/v1/embeddings", req).await
    }

    /// Non-streaming chat completion. `request_id` makes the call cancellable by id.
    pub async fn chat(&self, req: &ChatRequest, request_id: Option<&str>) -> ClientResult<ChatCompletion> {
        let mut body = req.clone();
        body.stream = false;
        let mut rb = self.request(Method::POST, "/v1/chat/completions").json(&body);
        if let Some(id) = request_id {
            rb = rb.header(REQUEST_ID_HEADER, id);
        }
        self.json(rb).await
    }

    /// Streaming chat completion (SSE). Dropping the stream closes the connection, which
    /// cancels the generation on the server.
    pub async fn chat_stream(
        &self,
        req: &ChatRequest,
        request_id: Option<&str>,
    ) -> ClientResult<EventStream<ChatChunk>> {
        let mut body = req.clone();
        body.stream = true;
        let mut rb = self.request(Method::POST, "/v1/chat/completions").json(&body);
        if let Some(id) = request_id {
            rb = rb.header(REQUEST_ID_HEADER, id);
        }
        let resp = self.send(rb, true).await?;
        Ok(sse::json_events::<ChatChunk>(resp))
    }

    pub async fn completions(&self, req: &CompletionRequest, request_id: Option<&str>) -> ClientResult<Completion> {
        let mut body = req.clone();
        body.stream = false;
        let mut rb = self.request(Method::POST, "/v1/completions").json(&body);
        if let Some(id) = request_id {
            rb = rb.header(REQUEST_ID_HEADER, id);
        }
        self.json(rb).await
    }

    pub async fn completions_stream(
        &self,
        req: &CompletionRequest,
        request_id: Option<&str>,
    ) -> ClientResult<EventStream<Completion>> {
        let mut body = req.clone();
        body.stream = true;
        let mut rb = self.request(Method::POST, "/v1/completions").json(&body);
        if let Some(id) = request_id {
            rb = rb.header(REQUEST_ID_HEADER, id);
        }
        let resp = self.send(rb, true).await?;
        Ok(sse::json_events::<Completion>(resp))
    }

    /// Collect a streamed chat into the full text (convenience).
    pub async fn chat_collect(&self, req: &ChatRequest) -> ClientResult<(String, Option<ChatChunk>)> {
        let mut s = self.chat_stream(req, None).await?;
        let mut text = String::new();
        let mut last = None;
        while let Some(ev) = s.next().await {
            let ev = ev?;
            if let Some(t) = ev.delta_text() {
                text.push_str(t);
            }
            if ev.finish_reason().is_some() {
                last = Some(ev);
            }
        }
        Ok((text, last))
    }
}

/// Percent-encode one path segment (model ids may contain `/`).
pub fn encode_segment(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn preview(bytes: &[u8]) -> String {
    let s = String::from_utf8_lossy(&bytes[..bytes.len().min(200)]);
    s.into_owned()
}

/// Turn a non-2xx response into [`ClientError::Api`].
async fn api_error(resp: reqwest::Response) -> ClientError {
    let status = resp.status().as_u16();
    let retry_after_secs =
        resp.headers().get(reqwest::header::RETRY_AFTER).and_then(|v| v.to_str().ok()).and_then(|v| v.parse().ok());
    let header_id = resp.headers().get(REQUEST_ID_HEADER).and_then(|v| v.to_str().ok()).map(str::to_string);
    let bytes = resp.bytes().await.unwrap_or_default();
    match serde_json::from_slice::<ErrorEnvelope>(&bytes) {
        Ok(env) => ClientError::Api {
            status,
            code: env.error.code,
            message: env.error.message,
            retryable: env.error.retryable,
            request_id: env.error.request_id.or(header_id),
            retry_after_secs,
            reason: env.error.reason,
        },
        Err(_) => ClientError::Api {
            status,
            code: format!("http_{status}"),
            message: format!("HTTP {status}: {}", preview(&bytes)),
            retryable: status >= 500,
            request_id: header_id,
            retry_after_secs,
            reason: None,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_detection() {
        assert!(is_loopback_url("http://127.0.0.1:8690"));
        assert!(is_loopback_url("http://localhost:8690/x"));
        assert!(is_loopback_url("http://[::1]:8690"));
        assert!(!is_loopback_url("http://10.0.0.5:8690"));
        assert!(!is_loopback_url("https://nano.example.com"));
    }

    #[test]
    fn segment_encoding() {
        assert_eq!(encode_segment("ollama/qwen3:0.6b"), "ollama%2Fqwen3%3A0.6b");
        assert_eq!(encode_segment("plain-id_1.0"), "plain-id_1.0");
    }

    #[test]
    fn bad_base_url() {
        assert!(matches!(NanoClient::new("127.0.0.1:8690", None), Err(ClientError::Config(_))));
    }
}

//! The orchestrator seen by the API.
//!
//! `/v1/chat/completions`, `/v1/completions`, `jafari-nano run/chat` and the router stats
//! go through an [`Engine`]. The API depends on this small trait instead of the engine
//! crate directly, so handlers are testable with a test double and the routes are mounted
//! only when an implementation is wired in (TD-026: no endpoint without an implementation).
//!
//! Implementations:
//! - [`crate::orchestrator::OrchestratorEngine`] — the Phase 6 orchestrator (`nano-engine`):
//!   normalize → cache → route → plan → execute → validate → escalate; serves `model: "auto"`.
//!   This is what `jafari-nano serve/run/chat` attach;
//! - [`PinnedModelEngine`] — the fallback when the orchestrator cannot be built: requests
//!   that **pin** a registered model go straight to it through the Model Manager (one model
//!   instance, same queue/admission as everything else). `auto` is refused with
//!   `unsupported`: there is no routing here and the responses never claim there was
//!   (`route = neural`, `decision = null`).

use async_trait::async_trait;
use nano_core::{
    CancellationToken, ExecStats, FinishReason, GenParams, GenRequest, NanoError, NanoResult, Output, Provenance,
    Request, Response, RouteKind, TokenSink,
};
use nano_infer::ModelManager;
use nano_memory::{CacheEngine, MemoryStore};
use std::sync::Arc;
use std::time::Instant;

#[async_trait]
pub trait Engine: Send + Sync + std::fmt::Debug {
    /// Run one request end to end. Text deltas of the streamed step go to `sink`; the
    /// returned `Response` carries the full output, provenance and measured stats.
    async fn execute(&self, req: Request, sink: Option<TokenSink>, cancel: CancellationToken) -> NanoResult<Response>;

    /// Router decision statistics and up to `recent` latest decisions, filtered to `tenant`
    /// when given (Router UI / `GET /api/v1/router/stats`).
    fn router_stats(&self, recent: usize, tenant: Option<&str>) -> NanoResult<serde_json::Value>;

    /// Engine counters since start: requests, errors, routes, latency, tokens/s, queue,
    /// cache, loaded models (`GET /api/v1/stats`).
    fn stats(&self) -> NanoResult<serde_json::Value> {
        Err(NanoError::Unsupported("engine statistics need the Nano engine (not attached)".into()))
    }

    /// Short name for status pages (`nano-engine`, `pinned-model`).
    fn name(&self) -> &str {
        "engine"
    }

    /// Whether `model: "auto"` (router-chosen route) is served.
    fn routing(&self) -> bool {
        true
    }

    /// Why this is a fallback instead of the Nano engine (shown by `/ready`).
    fn fallback_reason(&self) -> Option<&str> {
        None
    }

    /// The cache engine the orchestrator uses (so `cache/stats` reports real hits).
    fn cache(&self) -> Option<Arc<CacheEngine>> {
        None
    }

    /// The memory store the orchestrator uses.
    fn memory(&self) -> Option<Arc<MemoryStore>> {
        None
    }

    /// Cancel what is in flight and release engine resources (daemon shutdown). The Model
    /// Manager is shut down by [`crate::Services::shutdown`] afterwards either way.
    async fn shutdown(&self) {}
}

/// Serves requests that pin a registered model; refuses `auto` (see the module docs).
#[derive(Debug, Clone)]
pub struct PinnedModelEngine {
    models: ModelManager,
    /// Output cap when the request sets none.
    default_max_tokens: u32,
    /// Why the orchestrator is not used (its build error).
    reason: Option<String>,
}

impl PinnedModelEngine {
    pub fn new(models: ModelManager) -> Self {
        PinnedModelEngine { models, default_max_tokens: GenParams::default().max_tokens, reason: None }
    }

    /// The fallback after the orchestrator failed to build with `reason`.
    pub fn fallback(models: ModelManager, reason: impl Into<String>) -> Self {
        PinnedModelEngine { reason: Some(reason.into()), ..PinnedModelEngine::new(models) }
    }
}

#[async_trait]
impl Engine for PinnedModelEngine {
    async fn execute(&self, req: Request, sink: Option<TokenSink>, cancel: CancellationToken) -> NanoResult<Response> {
        let id = req.model.clone().ok_or_else(|| {
            NanoError::Unsupported(
                "`model: auto` needs the Nano Router, which is not attached to this daemon yet; \
                 pin a registered model id (GET /v1/models)"
                    .into(),
            )
        })?;
        if req.force_route.is_some_and(|r| r != RouteKind::Neural) {
            return Err(NanoError::Unsupported("`nano.force_route` other than `neural` needs the Nano Router".into()));
        }
        if !req.collections.is_empty() {
            return Err(NanoError::Unsupported("`nano.collections` (retrieval) needs the Nano Router".into()));
        }
        let t0 = Instant::now();
        let lease = self.models.acquire(&id, &cancel).await?;
        let backend = lease.handle().backend.clone();
        // Attached files go into the prompt as a delimited data block, as the engine does.
        let messages = if req.attachments.is_empty() {
            req.messages.clone()
        } else {
            nano_engine::prompt::attachment_prompt(&req)
        };
        let gen_req = GenRequest {
            messages,
            prompt: None,
            params: GenParams {
                max_tokens: req.overrides.max_output_tokens.unwrap_or(self.default_max_tokens),
                ..GenParams::default()
            },
            json_schema: None,
            cache_prompt: true,
        };
        let queue_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let out = lease.generate(gen_req, sink, cancel).await?;
        if out.finish_reason == FinishReason::Cancelled {
            return Err(NanoError::Cancelled);
        }
        let s = out.stats;
        let citations = nano_engine::prompt::attachment_citations(&req);
        Ok(Response {
            id: req.id,
            output: Output::Text(out.text),
            finish_reason: Some(out.finish_reason),
            citations,
            provenance: Provenance {
                route: RouteKind::Neural,
                executor: backend,
                model: Some(id),
                cache_layer: None,
                decision: None,
                escalations: Vec::new(),
                degraded: false,
            },
            stats: ExecStats {
                total_ms: t0.elapsed().as_secs_f64() * 1000.0,
                ttft_ms: (s.completion_tokens > 0).then_some(s.ttft_ms),
                queue_ms,
                cpu_ms: None,
                prompt_tokens: s.prompt_tokens,
                completion_tokens: s.completion_tokens,
                decode_tokens_per_s: (s.decode_tokens_per_s > 0.0).then_some(s.decode_tokens_per_s),
            },
        })
    }

    fn router_stats(&self, _recent: usize, _tenant: Option<&str>) -> NanoResult<serde_json::Value> {
        Err(NanoError::Unsupported("router statistics need the Nano Router (not attached)".into()))
    }

    fn name(&self) -> &str {
        "pinned-model"
    }

    fn routing(&self) -> bool {
        false
    }

    fn fallback_reason(&self) -> Option<&str> {
        self.reason.as_deref()
    }
}

//! Server-Sent Events for streamed completions, in the OpenAI chunk format:
//!
//! ```text
//! data: {"id":"chatcmpl-…","object":"chat.completion.chunk","created":…,"model":"…",
//!        "choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}
//! data: {… "choices":[{"index":0,"delta":{"content":"Hel"},"finish_reason":null}]}
//! data: {… "choices":[{"index":0,"delta":{},"finish_reason":"stop"}], "nano":{…}}
//! data: [DONE]
//! ```
//!
//! A failure after the stream started is sent as `data: {"error":{…}}` followed by
//! `[DONE]`. The stream owns an [`InFlightGuard`]: when the client disconnects, axum drops
//! the stream, the guard cancels the engine work (and the backend stops the runtime).

use crate::middleware::PermitSlot;
use crate::state::InFlightGuard;
use axum::response::sse::{Event, KeepAlive, Sse};
use futures_util::Stream;
use futures_util::stream;
use nano_core::{NanoError, NanoResult, Response as EngineResponse};
use std::convert::Infallible;
use std::time::Duration;
use tokio::sync::{mpsc, oneshot};
use tokio::time::Instant;

/// What a chunk looks like (chat vs text completion).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkKind {
    Chat,
    Text,
}

/// Static parts of every chunk.
#[derive(Debug, Clone)]
pub struct ChunkMeta {
    pub kind: ChunkKind,
    /// The request id (`X-Request-Id`), used in error events.
    pub request_id: String,
    /// Completion id (`chatcmpl-…` / `cmpl-…`).
    pub id: String,
    pub created: i64,
    pub model: String,
    pub include_usage: bool,
}

impl ChunkMeta {
    fn object(&self) -> &'static str {
        match self.kind {
            ChunkKind::Chat => "chat.completion.chunk",
            ChunkKind::Text => "text_completion",
        }
    }

    fn choice(&self, delta_text: Option<&str>, first: bool, finish: Option<&str>) -> serde_json::Value {
        match self.kind {
            ChunkKind::Chat => {
                let mut delta = serde_json::Map::new();
                if first {
                    delta.insert("role".into(), "assistant".into());
                }
                if let Some(t) = delta_text {
                    delta.insert("content".into(), t.into());
                }
                serde_json::json!({ "index": 0, "delta": delta, "logprobs": null, "finish_reason": finish })
            }
            ChunkKind::Text => serde_json::json!({
                "index": 0, "text": delta_text.unwrap_or(""), "logprobs": null, "finish_reason": finish
            }),
        }
    }

    pub fn chunk(&self, delta_text: Option<&str>, first: bool, finish: Option<&str>) -> serde_json::Value {
        serde_json::json!({
            "id": self.id,
            "object": self.object(),
            "created": self.created,
            "model": self.model,
            "system_fingerprint": null,
            "choices": [self.choice(delta_text, first, finish)],
        })
    }
}

/// Builds the final chunk(s) from the engine response.
pub type FinalFn = Box<dyn FnOnce(&EngineResponse, &str) -> Vec<serde_json::Value> + Send>;

enum Phase {
    Start,
    Tokens,
    Done,
}

struct StreamState {
    meta: ChunkMeta,
    tokens: mpsc::Receiver<String>,
    result: Option<oneshot::Receiver<NanoResult<EngineResponse>>>,
    streamed: String,
    phase: Phase,
    deadline: Instant,
    timeout_ms: u64,
    final_fn: Option<FinalFn>,
    pending: std::collections::VecDeque<Event>,
    // Held for the life of the stream: dropping them cancels the work / frees the slot.
    _guard: InFlightGuard,
    _permit: Option<tokio::sync::OwnedSemaphorePermit>,
}

fn data(v: &serde_json::Value) -> Event {
    Event::default().data(v.to_string())
}

fn error_event(e: &NanoError, request_id: &str) -> Event {
    let api = crate::error::ApiError::new(clone_err(e));
    data(&serde_json::to_value(api.wire(Some(request_id.to_string()))).unwrap_or_default())
}

/// `NanoError` is not `Clone`; rebuild it by code (message preserved).
fn clone_err(e: &NanoError) -> NanoError {
    match e {
        NanoError::Cancelled => NanoError::Cancelled,
        NanoError::Timeout(ms) => NanoError::Timeout(*ms),
        NanoError::InvalidInput(m) => NanoError::InvalidInput(m.clone()),
        NanoError::NotFound { kind, id } => NanoError::NotFound { kind, id: id.clone() },
        NanoError::ResourceExhausted(m) => NanoError::ResourceExhausted(m.clone()),
        NanoError::Unsupported(m) => NanoError::Unsupported(m.clone()),
        NanoError::Backend { backend, message } => NanoError::backend(backend.clone(), message.clone()),
        NanoError::PermissionDenied(m) => NanoError::PermissionDenied(m.clone()),
        NanoError::RateLimited { retry_after_ms } => NanoError::RateLimited { retry_after_ms: *retry_after_ms },
        NanoError::NotReady(m) => NanoError::NotReady(m.clone()),
        other => NanoError::Internal(other.to_string()),
    }
}

/// Build the SSE response for a running engine call.
#[allow(clippy::too_many_arguments)]
pub fn sse_response(
    meta: ChunkMeta,
    tokens: mpsc::Receiver<String>,
    result: oneshot::Receiver<NanoResult<EngineResponse>>,
    guard: InFlightGuard,
    permit: Option<PermitSlot>,
    timeout: Duration,
    keep_alive: Duration,
    final_fn: FinalFn,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let state = StreamState {
        meta,
        tokens,
        result: Some(result),
        streamed: String::new(),
        phase: Phase::Start,
        deadline: Instant::now() + timeout,
        timeout_ms: timeout.as_millis() as u64,
        final_fn: Some(final_fn),
        pending: Default::default(),
        _guard: guard,
        _permit: permit.and_then(|p| p.take()),
    };
    let s = stream::unfold(state, |mut st| async move {
        if let Some(ev) = st.pending.pop_front() {
            return Some((Ok(ev), st));
        }
        loop {
            match st.phase {
                Phase::Start => {
                    st.phase = Phase::Tokens;
                    if st.meta.kind == ChunkKind::Chat {
                        let first = st.meta.chunk(Some(""), true, None);
                        return Some((Ok(data(&first)), st));
                    }
                }
                Phase::Tokens => {
                    let next = tokio::select! {
                        t = st.tokens.recv() => Some(t),
                        _ = tokio::time::sleep_until(st.deadline) => None,
                    };
                    match next {
                        Some(Some(t)) => {
                            if t.is_empty() {
                                continue;
                            }
                            st.streamed.push_str(&t);
                            let c = st.meta.chunk(Some(&t), false, None);
                            return Some((Ok(data(&c)), st));
                        }
                        Some(None) => {
                            // Sink closed: the engine finished (or failed).
                            let rx = st.result.take()?;
                            let res = tokio::select! {
                                r = rx => r.unwrap_or_else(|_| Err(NanoError::Internal("engine task ended without a result".into()))),
                                _ = tokio::time::sleep_until(st.deadline) => Err(NanoError::Timeout(st.timeout_ms)),
                            };
                            finish(&mut st, res);
                            st.phase = Phase::Done;
                            let ev = st.pending.pop_front()?;
                            return Some((Ok(ev), st));
                        }
                        None => {
                            st._guard.token().cancel();
                            let ms = st.timeout_ms;
                            finish(&mut st, Err(NanoError::Timeout(ms)));
                            st.phase = Phase::Done;
                            let ev = st.pending.pop_front()?;
                            return Some((Ok(ev), st));
                        }
                    }
                }
                Phase::Done => return None,
            }
        }
    });
    Sse::new(s).keep_alive(KeepAlive::new().interval(keep_alive))
}

fn finish(st: &mut StreamState, res: NanoResult<EngineResponse>) {
    let request_id = st.meta.request_id.clone();
    match res {
        Ok(resp) => {
            if let Some(f) = st.final_fn.take() {
                for v in f(&resp, &st.streamed) {
                    st.pending.push_back(data(&v));
                }
            }
        }
        Err(e) => st.pending.push_back(error_event(&e, &request_id)),
    }
    st.pending.push_back(Event::default().data("[DONE]"));
}

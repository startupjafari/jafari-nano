//! Engine routes: `POST /v1/chat/completions`, `POST /v1/completions`,
//! `GET /api/v1/router/stats`, `GET /api/v1/stats`. Mounted only when an engine is attached.
//!
//! OpenAI compatibility (details in docs/api/README.md):
//! - supported: `model` (`auto` = the router decides, or a registered model id to pin),
//!   `messages` (system/developer/user/assistant, text content or text parts; `image_url`
//!   parts with `data:` URLs in user messages for vision models, see [`crate::vision`]), `stream`,
//!   `stream_options.include_usage`, `max_tokens` / `max_completion_tokens`, `user`;
//! - `tools` / `tool_choice` / tool messages: served by [`super::chat_tools`] on a pinned
//!   model (OpenAI function calling);
//! - refused with `unsupported`: `n > 1`, legacy `functions`/`function_call`, `logprobs`,
//!   non-text content other than images, `response_format` other than `text`;
//! - Nano extension `nano.attachments`: ids of chat attachments ([`crate::attachments`]);
//! - accepted but not applied (the engine picks sampling per route): `temperature`,
//!   `top_p`, `stop`, `seed`, `presence_penalty`, `frequency_penalty`, `logit_bias`.
//!   They are listed in the `X-Nano-Ignored-Params` header and in `nano.ignored_params`.

use super::caller_of;
use super::sse::{ChunkKind, ChunkMeta, FinalFn, sse_response};
use crate::auth::Caller;
use crate::error::{ApiError, ApiJson, ApiResult, RequestIdExt};
use crate::middleware::PermitSlot;
use crate::state::AppState;
use axum::Extension;
use axum::extract::State;
use axum::http::HeaderValue;
use axum::response::{IntoResponse, Response};
use nano_core::{
    BudgetOverrides, FinishReason, Message, Mode, ModelId, NanoError, Request, RequestId, Response as EngineResponse,
    Role, RouteKind, SessionId,
};
use serde::Deserialize;
use std::sync::Arc;

pub const IGNORED_HEADER: &str = "x-nano-ignored-params";

/// Nano extension object accepted in chat/completion requests (`"nano": {...}`).
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NanoExt {
    pub mode: Option<Mode>,
    /// Knowledge collections for RETRIEVAL/HYBRID routes.
    #[serde(default)]
    pub collections: Vec<String>,
    pub session_id: Option<String>,
    #[serde(default)]
    pub use_memory: bool,
    /// Debugging/benchmarks: force a route instead of the router's choice.
    pub force_route: Option<RouteKind>,
    pub allow_neural: Option<bool>,
    pub max_latency_ms: Option<u64>,
    /// Chat attachments (`POST /api/v1/chat/attachments` ids): their text goes into the
    /// prompt as untrusted data (whole, or the fragments relevant to the question).
    #[serde(default)]
    pub attachments: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum Content {
    Text(String),
    Parts(Vec<serde_json::Value>),
}

#[derive(Debug, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: Option<Content>,
    /// Assistant messages: calls the model made (OpenAI wire format).
    #[serde(default)]
    pub tool_calls: Option<Vec<serde_json::Value>>,
    /// Tool messages: the call this result answers.
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

/// Fields that exist in the OpenAI API. Unknown fields are ignored like OpenAI does.
#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    pub stream_options: Option<StreamOptions>,
    pub max_tokens: Option<u32>,
    pub max_completion_tokens: Option<u32>,
    pub n: Option<u32>,
    pub tools: Option<serde_json::Value>,
    pub tool_choice: Option<serde_json::Value>,
    pub functions: Option<serde_json::Value>,
    pub function_call: Option<serde_json::Value>,
    pub logprobs: Option<bool>,
    pub top_logprobs: Option<u32>,
    pub response_format: Option<serde_json::Value>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub stop: Option<serde_json::Value>,
    pub seed: Option<i64>,
    pub presence_penalty: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub logit_bias: Option<serde_json::Value>,
    pub user: Option<String>,
    #[serde(default)]
    pub nano: NanoExt,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum Prompt {
    One(String),
    Many(Vec<String>),
    Other(serde_json::Value),
}

#[derive(Debug, Deserialize)]
pub struct CompletionRequest {
    pub model: Option<String>,
    pub prompt: Prompt,
    #[serde(default)]
    pub stream: bool,
    pub stream_options: Option<StreamOptions>,
    pub max_tokens: Option<u32>,
    pub n: Option<u32>,
    pub best_of: Option<u32>,
    pub echo: Option<bool>,
    pub suffix: Option<String>,
    pub logprobs: Option<u32>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub stop: Option<serde_json::Value>,
    pub seed: Option<i64>,
    pub presence_penalty: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub logit_bias: Option<serde_json::Value>,
    pub user: Option<String>,
    #[serde(default)]
    pub nano: NanoExt,
}

fn unsupported(what: &str) -> ApiError {
    ApiError::new(NanoError::Unsupported(what.to_string()))
}

fn ignored_list(pairs: &[(&'static str, bool)]) -> Vec<&'static str> {
    pairs.iter().filter(|(_, present)| *present).map(|(n, _)| *n).collect()
}

pub(crate) fn text_of(content: Option<Content>) -> ApiResult<String> {
    match content {
        None => Ok(String::new()),
        Some(Content::Text(t)) => Ok(t),
        Some(Content::Parts(parts)) => {
            let mut out = String::new();
            for p in parts {
                match (p.get("type").and_then(|t| t.as_str()), p.get("text").and_then(|t| t.as_str())) {
                    (Some("text"), Some(t)) => {
                        if !out.is_empty() {
                            out.push('\n');
                        }
                        out.push_str(t);
                    }
                    // Text-only contexts (tool calling): images are not supported there yet.
                    (Some("image_url"), _) => return Err(crate::vision::error("vision.with_tools", &[])),
                    (Some(other), _) => return Err(unsupported(&format!("content part type `{other}` (text only)"))),
                    _ => return Err(ApiError::invalid("content parts need `type` and `text`")),
                }
            }
            Ok(out)
        }
    }
}

/// Size of a chat request without its `image_url` parts (messages, tool calls, tools), as JSON.
fn text_bytes(req: &ChatRequest) -> usize {
    let json_len = |v: &serde_json::Value| serde_json::to_vec(v).map_or(0, |b| b.len());
    let content = |c: &Option<Content>| match c {
        None => 0,
        Some(Content::Text(t)) => t.len(),
        Some(Content::Parts(parts)) => {
            parts.iter().filter(|p| p.get("type").and_then(|t| t.as_str()) != Some("image_url")).map(json_len).sum()
        }
    };
    let messages: usize = req
        .messages
        .iter()
        .map(|m| content(&m.content) + m.tool_calls.iter().flatten().map(json_len).sum::<usize>())
        .sum();
    messages + req.tools.as_ref().map_or(0, json_len) + req.tool_choice.as_ref().map_or(0, json_len)
}

/// Text of a content, and the raw bytes of its `image_url` parts (`data:` URLs only).
fn text_and_images(content: Option<Content>, max_bytes: usize) -> ApiResult<(String, Vec<Vec<u8>>)> {
    let Some(Content::Parts(parts)) = content else { return Ok((text_of(content)?, Vec::new())) };
    let (mut text, mut images) = (String::new(), Vec::new());
    for p in parts {
        match p.get("type").and_then(|t| t.as_str()) {
            Some("image_url") => {
                // OpenAI form `{"image_url": {"url": ...}}`; a bare string is accepted too.
                let url = p
                    .get("image_url")
                    .and_then(|u| u.get("url").or(Some(u)))
                    .and_then(|u| u.as_str())
                    .ok_or_else(|| crate::vision::error("vision.bad_part", &[]))?;
                images.push(crate::vision::parse_data_url(url, max_bytes)?);
            }
            _ => {
                let t = text_of(Some(Content::Parts(vec![p])))?;
                if !text.is_empty() {
                    text.push('\n');
                }
                text.push_str(&t);
            }
        }
    }
    Ok((text, images))
}

/// Messages for the engine. Image parts are validated and re-encoded off the async workers
/// ([`crate::vision::prepare`]); the second value says what was done to each image.
async fn convert_messages(
    msgs: Vec<ChatMessage>,
    limits: crate::vision::ImageLimits,
) -> ApiResult<(Vec<Message>, Vec<crate::vision::Prepared>)> {
    if msgs.is_empty() {
        return Err(ApiError::invalid("`messages` must not be empty"));
    }
    let mut out = Vec::with_capacity(msgs.len());
    let mut raw: Vec<(usize, Vec<u8>)> = Vec::new();
    for m in msgs {
        let role = match m.role.as_str() {
            "system" | "developer" => Role::System,
            "user" => Role::User,
            "assistant" => Role::Assistant,
            other => return Err(unsupported(&format!("message role `{other}`"))),
        };
        let (content, images) = text_and_images(m.content, limits.max_bytes)?;
        if !images.is_empty() && role != Role::User {
            return Err(crate::vision::error("vision.not_user", &[]));
        }
        raw.extend(images.into_iter().map(|b| (out.len(), b)));
        if raw.len() > limits.max_images {
            return Err(crate::vision::error(
                "vision.too_many_images",
                &[("count", raw.len().to_string()), ("max", limits.max_images.to_string())],
            ));
        }
        out.push(Message { role, content, images: Vec::new() });
    }
    if !out.iter().any(|m| m.role == Role::User) {
        return Err(ApiError::invalid("`messages` needs at least one `user` message"));
    }
    let mut stats = Vec::with_capacity(raw.len());
    if !raw.is_empty() {
        let prepared = tokio::task::spawn_blocking(move || {
            raw.into_iter()
                .map(|(i, bytes)| crate::vision::prepare(&bytes, &limits).map(|(part, st)| (i, part, st)))
                .collect::<Result<Vec<_>, ApiError>>()
        })
        .await
        .map_err(|e| ApiError::new(NanoError::Internal(format!("image task failed: {e}"))))??;
        for (i, part, st) in prepared {
            out[i].images.push(part);
            stats.push(st);
        }
    }
    Ok((out, stats))
}

/// `None` / `auto` → router decides; otherwise the id must be registered.
fn pinned_model(s: &AppState, model: Option<String>) -> ApiResult<Option<ModelId>> {
    match model.as_deref() {
        None | Some("") | Some("auto") => Ok(None),
        Some(id) => {
            let id = ModelId::new(id);
            s.services.models.registry().get(&id)?;
            Ok(Some(id))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_request(
    request_id: &str,
    caller: &Caller,
    messages: Vec<Message>,
    model: Option<ModelId>,
    max_tokens: Option<u32>,
    stream: bool,
    nano: NanoExt,
    default_mode: Mode,
) -> ApiResult<Request> {
    for c in &nano.collections {
        nano_knowledge::store::validate_collection(c)?;
    }
    if let Some(sid) = &nano.session_id
        && (sid.is_empty() || sid.len() > 128)
    {
        return Err(ApiError::invalid("`nano.session_id` must be 1-128 characters"));
    }
    if max_tokens == Some(0) {
        return Err(ApiError::invalid("`max_tokens` must be > 0"));
    }
    Ok(Request {
        id: RequestId::new(request_id),
        tenant: caller.tenant.clone(),
        session: nano.session_id.map(SessionId::new),
        messages,
        mode: nano.mode.unwrap_or(default_mode),
        overrides: BudgetOverrides {
            max_latency_ms: nano.max_latency_ms,
            max_output_tokens: max_tokens,
            max_context_tokens: None,
            allow_neural: nano.allow_neural,
            allow_remote: None,
        },
        model,
        force_route: nano.force_route,
        collections: nano.collections,
        stream,
        use_memory: nano.use_memory,
        attachments: Vec::new(),
    })
}

fn finish_reason(r: &EngineResponse) -> &'static str {
    match r.finish_reason {
        Some(FinishReason::Length) => "length",
        _ => "stop",
    }
}

fn model_label(r: &EngineResponse, requested: &Option<ModelId>) -> String {
    r.provenance
        .model
        .as_ref()
        .or(requested.as_ref())
        .map(|m| m.0.clone())
        .unwrap_or_else(|| format!("jafari-nano:{}", r.provenance.route.as_str()))
}

fn usage(r: &EngineResponse) -> serde_json::Value {
    let (p, c) = (r.stats.prompt_tokens, r.stats.completion_tokens);
    serde_json::json!({ "prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c })
}

fn nano_ext(r: &EngineResponse, ignored: &[&'static str]) -> serde_json::Value {
    serde_json::json!({
        "request_id": r.id,
        "provenance": r.provenance,
        "stats": r.stats,
        "citations": r.citations,
        "output_type": match &r.output { nano_core::Output::Text(_) => "text", nano_core::Output::Json(_) => "json", nano_core::Output::Chunks(_) => "chunks" },
        "ignored_params": ignored,
    })
}

struct Prepared {
    request: Request,
    kind: ChunkKind,
    include_usage: bool,
    ignored: Vec<&'static str>,
    pinned: Option<ModelId>,
    /// What was done to each input image (`nano.images` of the response).
    images: Vec<crate::vision::Prepared>,
}

pub async fn chat_completions(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    rid: Option<Extension<RequestIdExt>>,
    permit: Option<Extension<PermitSlot>>,
    ApiJson(req): ApiJson<ChatRequest>,
) -> ApiResult<Response> {
    // The route accepts larger bodies for images (`server::chat_body_limit`); everything
    // else in the request stays within `api.max_body_kb`.
    let text = text_bytes(&req);
    if text > s.body_limit {
        return Err(ApiError::too_large(format!(
            "request body is too large: {text} bytes without images; the limit is {} bytes (`api.max_body_kb`)",
            s.body_limit
        )));
    }
    if req.n.is_some_and(|n| n != 1) {
        return Err(unsupported("`n` > 1"));
    }
    if req.functions.is_some() || req.function_call.is_some() {
        return Err(unsupported("legacy `functions` / `function_call` (send `tools` / `tool_choice`)"));
    }
    if req.logprobs == Some(true) || req.top_logprobs.is_some() {
        return Err(unsupported("`logprobs`"));
    }
    if let Some(rf) = &req.response_format
        && rf.get("type").and_then(|t| t.as_str()) != Some("text")
    {
        return Err(unsupported("`response_format` other than `text`"));
    }
    let ignored = ignored_list(&[
        ("temperature", req.temperature.is_some()),
        ("top_p", req.top_p.is_some()),
        ("stop", req.stop.is_some()),
        ("seed", req.seed.is_some()),
        ("presence_penalty", req.presence_penalty.is_some()),
        ("frequency_penalty", req.frequency_penalty.is_some()),
        ("logit_bias", req.logit_bias.is_some()),
    ]);
    if super::chat_tools::wants_tools(&req) {
        if !req.nano.attachments.is_empty() {
            return Err(unsupported("`nano.attachments` together with `tools`"));
        }
        return super::chat_tools::tool_chat(s, caller_of(caller), rid.map(|r| r.0.0), permit.map(|p| p.0), req).await;
    }
    let caller = caller_of(caller);
    let request_id = rid.map(|r| r.0.0).unwrap_or_else(|| RequestId::random().0);
    let mut pinned = pinned_model(&s, req.model)?;
    let limits = crate::vision::ImageLimits::from(&s.services.config.vision);
    let (messages, images) = convert_messages(req.messages, limits).await?;
    let max_tokens = req.max_completion_tokens.or(req.max_tokens);
    let default_mode = s.services.config.engine.default_mode;
    if !images.is_empty() {
        if req.nano.force_route.is_some_and(|r| r != RouteKind::Neural) {
            return Err(ApiError::invalid("`nano.force_route` must be `neural` (or absent) for requests with images"));
        }
        pinned = Some(crate::vision::choose_model(&s.services.models, pinned, req.nano.mode.unwrap_or(default_mode))?);
    }
    let mut nano = req.nano;
    let attached = std::mem::take(&mut nano.attachments);
    let mut request =
        build_request(&request_id, &caller, messages, pinned.clone(), max_tokens, req.stream, nano, default_mode)?;
    crate::attachments::resolve(&s.services, &mut request, &attached).await?;
    let include_usage = req.stream_options.is_some_and(|o| o.include_usage);
    let prepared = Prepared { request, kind: ChunkKind::Chat, include_usage, ignored, pinned, images };
    run(s, prepared, permit.map(|p| p.0)).await
}

/// `prompt` is one task routed by the engine like a single user message. Raw text
/// continuation without the chat template, `echo`, `suffix`, `best_of` and `logprobs`
/// are not offered.
pub async fn completions(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    rid: Option<Extension<RequestIdExt>>,
    permit: Option<Extension<PermitSlot>>,
    ApiJson(req): ApiJson<CompletionRequest>,
) -> ApiResult<Response> {
    if req.n.is_some_and(|n| n != 1) || req.best_of.is_some_and(|n| n != 1) {
        return Err(unsupported("`n` / `best_of` > 1"));
    }
    if req.echo == Some(true) || req.suffix.is_some() || req.logprobs.is_some() {
        return Err(unsupported("`echo`, `suffix` and `logprobs`"));
    }
    let prompt = match req.prompt {
        Prompt::One(p) => p,
        Prompt::Many(v) if v.len() == 1 => v.into_iter().next().unwrap_or_default(),
        Prompt::Many(_) => return Err(unsupported("batched prompts (send one prompt per request)")),
        Prompt::Other(_) => return Err(unsupported("token-array prompts")),
    };
    if prompt.trim().is_empty() {
        return Err(ApiError::invalid("`prompt` must not be empty"));
    }
    let ignored = ignored_list(&[
        ("temperature", req.temperature.is_some()),
        ("top_p", req.top_p.is_some()),
        ("stop", req.stop.is_some()),
        ("seed", req.seed.is_some()),
        ("presence_penalty", req.presence_penalty.is_some()),
        ("frequency_penalty", req.frequency_penalty.is_some()),
        ("logit_bias", req.logit_bias.is_some()),
    ]);
    let caller = caller_of(caller);
    let request_id = rid.map(|r| r.0.0).unwrap_or_else(|| RequestId::random().0);
    let pinned = pinned_model(&s, req.model)?;
    let default_mode = s.services.config.engine.default_mode;
    let mut nano = req.nano;
    let attached = std::mem::take(&mut nano.attachments);
    let mut request = build_request(
        &request_id,
        &caller,
        vec![Message::user(prompt)],
        pinned.clone(),
        req.max_tokens,
        req.stream,
        nano,
        default_mode,
    )?;
    crate::attachments::resolve(&s.services, &mut request, &attached).await?;
    let include_usage = req.stream_options.is_some_and(|o| o.include_usage);
    let prepared = Prepared { request, kind: ChunkKind::Text, include_usage, ignored, pinned, images: Vec::new() };
    run(s, prepared, permit.map(|p| p.0)).await
}

async fn run(s: AppState, p: Prepared, permit: Option<PermitSlot>) -> ApiResult<Response> {
    let engine = s.services.engine().cloned().ok_or_else(|| NanoError::Unsupported("no engine attached".into()))?;
    if s.shutdown.is_cancelled() {
        return Err(NanoError::NotReady("shutting down".into()).into());
    }
    let request_id = p.request.id.0.clone();
    let cancel = nano_core::CancellationToken::new();
    let guard = s.requests.register(&request_id, p.request.tenant.clone(), "completion", cancel.clone())?;
    let created = super::unix_now();
    let id = match p.kind {
        ChunkKind::Chat => format!("chatcmpl-{request_id}"),
        ChunkKind::Text => format!("cmpl-{request_id}"),
    };
    let ignored_header = (!p.ignored.is_empty()).then(|| p.ignored.join(","));

    let mut resp = if p.request.stream {
        let (tx, rx) = tokio::sync::mpsc::channel::<String>(64);
        let (res_tx, res_rx) = tokio::sync::oneshot::channel();
        let req = p.request;
        let c = cancel.clone();
        let eng = engine.clone();
        tokio::spawn(async move {
            let r = eng.execute(req, Some(tx), c).await;
            let _ = res_tx.send(r);
        });
        let meta = ChunkMeta {
            kind: p.kind,
            request_id: request_id.clone(),
            id,
            created,
            model: p.pinned.as_ref().map(|m| m.0.clone()).unwrap_or_else(|| "auto".into()),
            include_usage: p.include_usage,
        };
        let m2 = meta.clone();
        let ignored = p.ignored.clone();
        let pinned = p.pinned.clone();
        let images = p.images.clone();
        let final_fn: FinalFn = Box::new(move |r: &EngineResponse, streamed: &str| {
            let full = r.text();
            let mut out = Vec::new();
            // Routes that do not stream (cache, algorithmic, retrieval) deliver the whole
            // answer at the end; a streamed prefix is completed with the remainder.
            let rest = if streamed.is_empty() {
                Some(full.as_str())
            } else {
                full.strip_prefix(streamed).filter(|r| !r.is_empty())
            };
            if let Some(rest) = rest
                && !rest.is_empty()
            {
                out.push(m2.chunk(Some(rest), false, None));
            }
            let mut last = m2.chunk(None, false, Some(finish_reason(r)));
            last["model"] = model_label(r, &pinned).into();
            let mut ext = nano_ext(r, &ignored);
            if !images.is_empty() {
                ext["images"] = serde_json::json!(images);
            }
            if !streamed.is_empty() && !full.starts_with(streamed) {
                // An escalation replaced a streamed draft; the final answer is here.
                ext["final_output"] = full.clone().into();
            }
            last["nano"] = ext;
            out.push(last);
            if m2.include_usage {
                let mut u = m2.chunk(None, false, None);
                u["choices"] = serde_json::json!([]);
                u["usage"] = usage(r);
                out.push(u);
            }
            out
        });
        sse_response(meta, rx, res_rx, guard, permit, s.request_timeout, s.options.sse_keep_alive, final_fn)
            .into_response()
    } else {
        // The engine runs in its own task: if this handler is dropped (client gone,
        // request timeout), the guard cancels the token and the engine stops through its
        // normal cancellation path instead of being dropped mid-step.
        let token = guard.token().clone();
        let task = tokio::spawn(async move { engine.execute(p.request, None, token).await });
        let res = task.await.unwrap_or_else(|e| Err(NanoError::Internal(format!("engine task failed: {e}"))));
        drop(guard);
        let r = res.map_err(ApiError::new)?;
        let mut body = match p.kind {
            ChunkKind::Chat => serde_json::json!({
                "id": id,
                "object": "chat.completion",
                "created": created,
                "model": model_label(&r, &p.pinned),
                "system_fingerprint": null,
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": r.text() },
                    "logprobs": null,
                    "finish_reason": finish_reason(&r),
                }],
                "usage": usage(&r),
                "nano": nano_ext(&r, &p.ignored),
            }),
            ChunkKind::Text => serde_json::json!({
                "id": id,
                "object": "text_completion",
                "created": created,
                "model": model_label(&r, &p.pinned),
                "system_fingerprint": null,
                "choices": [{ "index": 0, "text": r.text(), "logprobs": null, "finish_reason": finish_reason(&r) }],
                "usage": usage(&r),
                "nano": nano_ext(&r, &p.ignored),
            }),
        };
        if !p.images.is_empty() {
            body["nano"]["images"] = serde_json::json!(p.images);
        }
        axum::Json(body).into_response()
    };
    if let Some(h) = ignored_header
        && let Ok(v) = HeaderValue::from_str(&h)
    {
        resp.headers_mut().insert(IGNORED_HEADER, v);
    }
    Ok(resp)
}

fn attached(s: &AppState) -> ApiResult<Arc<dyn crate::engine::Engine>> {
    Ok(s.services.engine().cloned().ok_or_else(|| NanoError::Unsupported("no engine attached".into()))?)
}

#[derive(Debug, Deserialize)]
pub struct RouterStatsQuery {
    /// Latest decisions to include (0-1000).
    #[serde(default = "default_recent")]
    pub recent: usize,
}

fn default_recent() -> usize {
    50
}

/// `{router: RouterStats, recent: DecisionRecord[]}`. Decision records carry a preview of
/// the request text, so a non-admin key only sees its own tenant's decisions.
pub async fn router_stats(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    crate::error::ApiQuery(q): crate::error::ApiQuery<RouterStatsQuery>,
) -> ApiResult<axum::Json<serde_json::Value>> {
    if q.recent > 1000 {
        return Err(ApiError::invalid("`recent` must be 0-1000"));
    }
    let caller = caller_of(caller);
    let tenant = (!caller.admin).then(|| caller.tenant.0.clone());
    Ok(axum::Json(attached(&s)?.router_stats(q.recent, tenant.as_deref())?))
}

/// `GET /api/v1/stats`: engine counters (nano-engine `EngineStats`).
pub async fn engine_stats(State(s): State<AppState>) -> ApiResult<axum::Json<serde_json::Value>> {
    Ok(axum::Json(attached(&s)?.stats()?))
}

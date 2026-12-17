//! `POST /v1/chat/completions` with `tools` (OpenAI function calling).
//!
//! A request goes here when it offers `tools` or its history has tool calls or tool
//! results. It needs a pinned local model: the conversation is rendered in code for the
//! model's family (`nano_infer::toolcall`: Hermes `<tool_call>` for ChatML models, Llama 3
//! JSON, a generic fallback) and generated as a raw prompt on llama-server or the Jafari
//! runtime; tool calls are parsed out of the answer. Supported: `tools` (type `function`),
//! `tool_choice` (`auto`, `none`, `required`, `{"type": "function", "function": {"name"}}`),
//! assistant `tool_calls`, `tool` messages with `tool_call_id`, `stream` (tool calls come
//! as `delta.tool_calls` chunks, whole), `temperature`, `top_p`, `seed`, `stop`,
//! `max_tokens`. `parallel_tool_calls` is accepted (several calls per answer are always
//! allowed). `strict` schemas are not enforced during generation (arguments are parsed and
//! must be a JSON object).

use super::chat::{ChatMessage, ChatRequest, Content, IGNORED_HEADER};
use super::sse::{ChunkKind, ChunkMeta, FinalFn, sse_response};
use crate::agents::toolgen::{self, ToolGenOutput, ToolGenRequest};
use crate::auth::Caller;
use crate::error::{ApiError, ApiResult};
use crate::middleware::PermitSlot;
use crate::state::AppState;
use axum::http::HeaderValue;
use axum::response::{IntoResponse, Response};
use nano_core::{
    ExecStats, FinishReason, ModelId, NanoError, Output, Provenance, RequestId, Response as EngineResponse, RouteKind,
};
use nano_infer::toolcall::{ToolCall, ToolChoice, ToolSpec, Turn, TurnRole};
use serde_json::{Value, json};
use std::collections::HashMap;

pub const MAX_TOOLS: usize = 64;
pub const MAX_TOOLS_JSON: usize = 64 * 1024;
const DEFAULT_MAX_TOKENS: u32 = 1024;

/// Whether the request needs the tool path: it mentions `tools` / `tool_choice` (even an
/// empty list: such a request must not silently lose them on the router path) or its
/// history has tool calls or results.
pub fn wants_tools(req: &ChatRequest) -> bool {
    req.tools.as_ref().is_some_and(|t| !t.is_null())
        || req.tool_choice.as_ref().is_some_and(|t| !t.is_null())
        || req.messages.iter().any(|m| m.role == "tool" || m.tool_calls.as_ref().is_some_and(|c| !c.is_empty()))
}

fn invalid(m: impl Into<String>) -> ApiError {
    ApiError::invalid(m)
}

fn parse_tools(v: Option<&Value>) -> ApiResult<Vec<ToolSpec>> {
    let Some(v) = v else { return Ok(Vec::new()) };
    if v.to_string().len() > MAX_TOOLS_JSON {
        return Err(invalid(format!("`tools` is larger than {MAX_TOOLS_JSON} bytes")));
    }
    let arr = v.as_array().ok_or_else(|| invalid("`tools` must be an array"))?;
    if arr.len() > MAX_TOOLS {
        return Err(invalid(format!("at most {MAX_TOOLS} tools")));
    }
    let mut out: Vec<ToolSpec> = Vec::with_capacity(arr.len());
    for t in arr {
        if t.get("type").and_then(Value::as_str) != Some("function") {
            return Err(ApiError::new(NanoError::Unsupported("tool types other than `function`".into())));
        }
        let f = t.get("function").ok_or_else(|| invalid("a tool needs `function`"))?;
        let name = f.get("name").and_then(Value::as_str).unwrap_or_default();
        if name.is_empty()
            || name.len() > nano_infer::toolcall::MAX_NAME_LEN
            || !name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        {
            return Err(invalid(format!("invalid function name `{name}` (letters, digits, _ - ., at most 64)")));
        }
        if out.iter().any(|o| o.name == name) {
            return Err(invalid(format!("duplicate function `{name}`")));
        }
        let parameters = match f.get("parameters") {
            None | Some(Value::Null) => json!({"type": "object", "properties": {}}),
            Some(p @ Value::Object(_)) => p.clone(),
            Some(_) => return Err(invalid(format!("`parameters` of `{name}` must be a JSON Schema object"))),
        };
        let description = f.get("description").and_then(Value::as_str).unwrap_or_default().to_string();
        out.push(ToolSpec { name: name.to_string(), description, parameters });
    }
    Ok(out)
}

fn parse_choice(v: Option<&Value>) -> ApiResult<ToolChoice> {
    match v {
        None | Some(Value::Null) => Ok(ToolChoice::Auto),
        Some(Value::String(s)) => match s.as_str() {
            "auto" => Ok(ToolChoice::Auto),
            "none" => Ok(ToolChoice::None),
            "required" => Ok(ToolChoice::Required),
            other => Err(invalid(format!("unknown `tool_choice` `{other}` (auto|none|required|{{function}})"))),
        },
        Some(o) => match o.pointer("/function/name").and_then(Value::as_str) {
            Some(n) if o.get("type").and_then(Value::as_str) == Some("function") => Ok(ToolChoice::Function(n.into())),
            _ => Err(invalid("`tool_choice` object must be {\"type\": \"function\", \"function\": {\"name\": ...}}")),
        },
    }
}

fn text(content: Option<Content>) -> ApiResult<String> {
    super::chat::text_of(content)
}

fn parse_call(c: &Value) -> ApiResult<ToolCall> {
    let id = c.get("id").and_then(Value::as_str).unwrap_or_default().to_string();
    let f = c.get("function").ok_or_else(|| invalid("`tool_calls[]` needs `function`"))?;
    let name =
        f.get("name").and_then(Value::as_str).ok_or_else(|| invalid("`tool_calls[].function.name` is missing"))?;
    let arguments = match f.get("arguments") {
        None | Some(Value::Null) => json!({}),
        Some(Value::String(s)) if s.trim().is_empty() => json!({}),
        Some(Value::String(s)) => serde_json::from_str::<Value>(s)
            .ok()
            .filter(Value::is_object)
            .ok_or_else(|| invalid(format!("`arguments` of the call to `{name}` is not a JSON object")))?,
        Some(o @ Value::Object(_)) => o.clone(),
        Some(_) => return Err(invalid(format!("`arguments` of the call to `{name}` must be a JSON string"))),
    };
    Ok(ToolCall { id, name: name.to_string(), arguments })
}

fn turns_of(msgs: Vec<ChatMessage>) -> ApiResult<Vec<Turn>> {
    if msgs.is_empty() {
        return Err(invalid("`messages` must not be empty"));
    }
    let mut names: HashMap<String, String> = HashMap::new();
    let mut out = Vec::with_capacity(msgs.len());
    for m in msgs {
        let turn = match m.role.as_str() {
            "system" | "developer" => Turn::system(text(m.content)?),
            "user" => Turn::user(text(m.content)?),
            "assistant" => {
                let calls = m.tool_calls.unwrap_or_default().iter().map(parse_call).collect::<ApiResult<Vec<_>>>()?;
                for c in &calls {
                    names.insert(c.id.clone(), c.name.clone());
                }
                Turn::assistant(text(m.content)?, calls)
            }
            "tool" => {
                let id = m.tool_call_id.unwrap_or_default();
                let name = m.name.or_else(|| names.get(&id).cloned()).unwrap_or_default();
                Turn::tool(id, name, text(m.content)?)
            }
            other => return Err(ApiError::new(NanoError::Unsupported(format!("message role `{other}`")))),
        };
        out.push(turn);
    }
    if !out.iter().any(|t| t.role == TurnRole::User) {
        return Err(invalid("`messages` needs at least one `user` message"));
    }
    Ok(out)
}

fn stops(v: Option<&Value>) -> ApiResult<Vec<String>> {
    match v {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => Ok(vec![s.clone()]),
        Some(Value::Array(a)) if a.len() <= 4 => {
            a.iter().map(|x| x.as_str().map(str::to_string).ok_or_else(|| invalid("`stop` must be strings"))).collect()
        }
        Some(_) => Err(invalid("`stop` must be a string or up to 4 strings")),
    }
}

fn finish_reason(o: &ToolGenOutput) -> &'static str {
    if !o.tool_calls.is_empty() {
        "tool_calls"
    } else if o.finish_reason == FinishReason::Length {
        "length"
    } else {
        "stop"
    }
}

fn wire_calls(calls: &[ToolCall], with_index: bool) -> Vec<Value> {
    calls
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let mut v = json!({
                "id": c.id, "type": "function",
                "function": { "name": c.name, "arguments": c.arguments.to_string() },
            });
            if with_index {
                v["index"] = json!(i);
            }
            v
        })
        .collect()
}

fn usage(o: &ToolGenOutput) -> Value {
    let (p, c) = (o.stats.prompt_tokens, o.stats.completion_tokens);
    json!({ "prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c })
}

fn nano_ext(request_id: &str, model: &str, o: &ToolGenOutput, ignored: &[&str]) -> Value {
    json!({
        "request_id": request_id,
        "provenance": { "route": "neural", "executor": o.backend, "model": model, "decision": null },
        "stats": {
            "queue_ms": o.queue_ms, "total_ms": o.stats.total_ms, "ttft_ms": o.stats.ttft_ms,
            "prompt_tokens": o.stats.prompt_tokens, "completion_tokens": o.stats.completion_tokens,
            "decode_tokens_per_s": o.stats.decode_tokens_per_s,
        },
        "tool_format": o.format,
        "ignored_params": ignored,
    })
}

/// The tool path of `chat_completions`.
pub async fn tool_chat(
    s: AppState,
    caller: Caller,
    request_id: Option<String>,
    permit: Option<PermitSlot>,
    req: ChatRequest,
) -> ApiResult<Response> {
    let model = match req.model.as_deref() {
        None | Some("") | Some("auto") => {
            return Err(ApiError::new(NanoError::Unsupported(
                "tool calling needs a pinned model: set `model` to a registered chat model id (GET /v1/models); the \
                 Nano Router does not route tool requests"
                    .into(),
            )));
        }
        Some(m) => ModelId::new(m),
    };
    s.services.models.registry().get(&model)?;
    let tools = parse_tools(req.tools.as_ref())?;
    let choice = parse_choice(req.tool_choice.as_ref())?;
    let turns = turns_of(req.messages)?;
    let stop = stops(req.stop.as_ref())?;
    let max_tokens = req.max_completion_tokens.or(req.max_tokens).unwrap_or(DEFAULT_MAX_TOKENS);
    if max_tokens == 0 {
        return Err(invalid("`max_tokens` must be > 0"));
    }
    if req.temperature.is_some_and(|t| !(0.0..=2.0).contains(&t)) {
        return Err(invalid("`temperature` must be 0-2"));
    }
    let ignored: Vec<&'static str> = [
        ("presence_penalty", req.presence_penalty.is_some()),
        ("frequency_penalty", req.frequency_penalty.is_some()),
        ("logit_bias", req.logit_bias.is_some()),
    ]
    .iter()
    .filter(|(_, p)| *p)
    .map(|(n, _)| *n)
    .collect();
    let gen_req = ToolGenRequest {
        model: model.clone(),
        turns,
        tools,
        choice,
        max_tokens,
        temperature: req.temperature.map(|t| t as f32),
        top_p: req.top_p.map(|t| t as f32),
        seed: req.seed.map(|x| x as u64),
        stop,
    };
    let request_id = request_id.unwrap_or_else(|| RequestId::random().0);
    let cancel = nano_core::CancellationToken::new();
    let guard = s.requests.register(&request_id, caller.tenant.clone(), "completion", cancel)?;
    let id = format!("chatcmpl-{request_id}");
    let created = super::unix_now();
    let include_usage = req.stream_options.is_some_and(|o| o.include_usage);
    let model_name = model.0.clone();
    let ignored_header = (!ignored.is_empty()).then(|| ignored.join(","));

    let mut resp = if req.stream {
        let (tx, rx) = tokio::sync::mpsc::channel::<String>(64);
        let (res_tx, res_rx) = tokio::sync::oneshot::channel();
        let token = guard.token().clone();
        let (s2, rid2, m2) = (s.clone(), request_id.clone(), model_name.clone());
        tokio::spawn(async move {
            let r = toolgen::generate(&s2.services, &s2.agents.formats, gen_req, Some(tx), token).await;
            let _ = res_tx.send(r.map(|o| as_engine_response(&rid2, &m2, o)));
        });
        let meta = ChunkMeta {
            kind: ChunkKind::Chat,
            request_id: request_id.clone(),
            id,
            created,
            model: model_name.clone(),
            include_usage,
        };
        let m2 = meta.clone();
        let (rid3, model3, ignored3) = (request_id.clone(), model_name.clone(), ignored.clone());
        let final_fn: FinalFn = Box::new(move |r: &EngineResponse, _streamed: &str| {
            let Output::Json(v) = &r.output else { return Vec::new() };
            let o: ToolGenOutput = from_json(v);
            let mut out = Vec::new();
            if !o.tool_calls.is_empty() {
                let mut c = m2.chunk(None, false, None);
                c["choices"][0]["delta"] = json!({ "tool_calls": wire_calls(&o.tool_calls, true) });
                out.push(c);
            }
            let mut last = m2.chunk(None, false, Some(finish_reason(&o)));
            let mut ext = nano_ext(&rid3, &model3, &o, &ignored3);
            if !o.stream_exact {
                ext["final_output"] = json!(o.content);
            }
            last["nano"] = ext;
            out.push(last);
            if m2.include_usage {
                let mut u = m2.chunk(None, false, None);
                u["choices"] = json!([]);
                u["usage"] = usage(&o);
                out.push(u);
            }
            out
        });
        sse_response(meta, rx, res_rx, guard, permit, s.request_timeout, s.options.sse_keep_alive, final_fn)
            .into_response()
    } else {
        let token = guard.token().clone();
        let s2 = s.clone();
        let task =
            tokio::spawn(
                async move { toolgen::generate(&s2.services, &s2.agents.formats, gen_req, None, token).await },
            );
        let res = task.await.unwrap_or_else(|e| Err(NanoError::Internal(format!("generation task failed: {e}"))));
        drop(guard);
        let o = res.map_err(ApiError::new)?;
        let mut message = json!({
            "role": "assistant",
            "content": if o.content.is_empty() && !o.tool_calls.is_empty() { Value::Null } else { json!(o.content) },
        });
        if !o.tool_calls.is_empty() {
            message["tool_calls"] = json!(wire_calls(&o.tool_calls, false));
        }
        axum::Json(json!({
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "system_fingerprint": null,
            "choices": [{ "index": 0, "message": message, "logprobs": null, "finish_reason": finish_reason(&o) }],
            "usage": usage(&o),
            "nano": nano_ext(&request_id, &model_name, &o, &ignored),
        }))
        .into_response()
    };
    if let Some(h) = ignored_header
        && let Ok(v) = HeaderValue::from_str(&h)
    {
        resp.headers_mut().insert(IGNORED_HEADER, v);
    }
    Ok(resp)
}

/// The tool step's output carried through the engine-response type the SSE writer uses.
fn as_engine_response(request_id: &str, model: &str, o: ToolGenOutput) -> EngineResponse {
    let stats = ExecStats {
        total_ms: o.stats.total_ms,
        ttft_ms: (o.stats.completion_tokens > 0).then_some(o.stats.ttft_ms),
        queue_ms: o.queue_ms,
        cpu_ms: None,
        prompt_tokens: o.stats.prompt_tokens,
        completion_tokens: o.stats.completion_tokens,
        decode_tokens_per_s: (o.stats.decode_tokens_per_s > 0.0).then_some(o.stats.decode_tokens_per_s),
    };
    EngineResponse {
        id: RequestId::new(request_id),
        output: Output::Json(to_json(&o)),
        finish_reason: Some(o.finish_reason),
        citations: Vec::new(),
        provenance: Provenance {
            route: RouteKind::Neural,
            executor: o.backend.clone(),
            model: Some(ModelId::new(model)),
            cache_layer: None,
            decision: None,
            escalations: Vec::new(),
            degraded: false,
        },
        stats,
    }
}

fn to_json(o: &ToolGenOutput) -> Value {
    json!({
        "content": o.content,
        "tool_calls": o.tool_calls,
        "finish_reason": o.finish_reason,
        "stats": o.stats,
        "backend": o.backend,
        "format": o.format,
        "stream_exact": o.stream_exact,
        "queue_ms": o.queue_ms,
    })
}

fn from_json(v: &Value) -> ToolGenOutput {
    let format = match v["format"].as_str() {
        Some("hermes") => "hermes",
        Some("llama3") => "llama3",
        _ => "generic",
    };
    ToolGenOutput {
        content: v["content"].as_str().unwrap_or_default().to_string(),
        tool_calls: serde_json::from_value(v["tool_calls"].clone()).unwrap_or_default(),
        finish_reason: serde_json::from_value(v["finish_reason"].clone()).unwrap_or(FinishReason::Stop),
        stats: serde_json::from_value(v["stats"].clone()).unwrap_or_default(),
        backend: v["backend"].as_str().unwrap_or_default().to_string(),
        format,
        stream_exact: v["stream_exact"].as_bool().unwrap_or(true),
        queue_ms: v["queue_ms"].as_f64().unwrap_or(0.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tools_and_choice_parsing() {
        let t = json!([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]);
        assert_eq!(parse_tools(Some(&t)).unwrap()[0].name, "get_weather");
        for bad in [
            json!([{"type": "function", "function": {"name": "a b"}}]),
            json!([{"type": "function", "function": {"name": "x"}}, {"type": "function", "function": {"name": "x"}}]),
            json!([{"type": "function", "function": {"name": "x", "parameters": 5}}]),
            json!({"type": "function"}),
        ] {
            assert!(parse_tools(Some(&bad)).is_err(), "{bad}");
        }
        assert!(parse_tools(Some(&json!([{"type": "code_interpreter"}]))).is_err());
        assert_eq!(parse_choice(Some(&json!("required"))).unwrap(), ToolChoice::Required);
        assert_eq!(
            parse_choice(Some(&json!({"type": "function", "function": {"name": "f"}}))).unwrap(),
            ToolChoice::Function("f".into())
        );
        assert!(parse_choice(Some(&json!("sometimes"))).is_err());
        let c =
            parse_call(&json!({"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"a\":1}"}}))
                .unwrap();
        assert_eq!(c.arguments, json!({"a": 1}));
        assert!(parse_call(&json!({"function": {"name": "f", "arguments": "nope"}})).is_err());
    }
}

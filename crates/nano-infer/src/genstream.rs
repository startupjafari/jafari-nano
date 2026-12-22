//! Request bodies and streaming-response parsing shared by the llama-server and
//! OpenAI-compatible backends (`/completion`, `/v1/chat/completions`, `/v1/completions`).

use crate::http::{self, SseNext, SseReader, StopCause, StreamClock};
use nano_core::{
    CancellationToken, FinishReason, GenOutput, GenRequest, GenStats, NanoError, NanoResult, Role, TokenSink,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::time::{Duration, Instant};

/// Timings reported by llama-server in the final chunk (not used for Nano's own stats,
/// kept for diagnostics and the decode-overhead measurement).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct ServerTimings {
    #[serde(default)]
    pub cache_n: u32,
    #[serde(default)]
    pub prompt_n: u32,
    #[serde(default)]
    pub prompt_ms: f64,
    #[serde(default)]
    pub prompt_per_second: f64,
    #[serde(default)]
    pub predicted_n: u32,
    #[serde(default)]
    pub predicted_ms: f64,
    #[serde(default)]
    pub predicted_per_second: f64,
}

/// Wire format of a streaming endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Wire {
    /// llama-server native `/completion`.
    LlamaCompletion,
    /// OpenAI `/chat/completions`.
    Chat,
    /// OpenAI `/completions`.
    Completion,
}

/// Reject malformed requests before any network traffic.
pub(crate) fn validate(req: &GenRequest) -> NanoResult<()> {
    match (&req.prompt, req.messages.is_empty()) {
        (Some(_), false) => Err(NanoError::InvalidInput("set either `messages` or `prompt`, not both".into())),
        (None, true) => Err(NanoError::InvalidInput("request has neither `messages` nor `prompt`".into())),
        _ if req.params.max_tokens == 0 => Err(NanoError::InvalidInput("`max_tokens` must be > 0".into())),
        _ if !(0.0..=10.0).contains(&req.params.temperature) => {
            Err(NanoError::InvalidInput("`temperature` must be in 0..=10".into()))
        }
        _ => Ok(()),
    }
}

fn role(r: Role) -> &'static str {
    match r {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
    }
}

/// One chat message on the OpenAI wire: plain text, or (with images) content parts — the
/// text first, then each image as a `data:` URL `image_url` part.
fn message_json(m: &nano_core::Message) -> Value {
    if m.images.is_empty() {
        return json!({"role": role(m.role), "content": m.content});
    }
    let mut parts = Vec::with_capacity(m.images.len() + 1);
    if !m.content.is_empty() {
        parts.push(json!({"type": "text", "text": m.content}));
    }
    for img in &m.images {
        parts.push(json!({"type": "image_url", "image_url": {"url": img.data_url()}}));
    }
    json!({"role": role(m.role), "content": parts})
}

/// Which non-standard request fields a server accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Dialect {
    /// Nano's own llama-server: `top_k`, `cache_prompt` and chat template kwargs (the
    /// thinking switch).
    LlamaServer,
    /// A local OpenAI-compatible server (an external llama-server, Ollama, vLLM, LM Studio):
    /// standard fields plus `top_k`, which these servers accept.
    LocalCompat,
    /// A remote OpenAI-compatible API: standard fields only (OpenAI rejects unknown request
    /// arguments such as `top_k`).
    Remote,
}

impl Dialect {
    fn top_k(self) -> bool {
        matches!(self, Dialect::LlamaServer | Dialect::LocalCompat)
    }
}

/// Sampling fields common to all wires (`presence_penalty` is standard OpenAI and a
/// llama-server sampler; 0 = off, the server default).
fn sampling(req: &GenRequest, body: &mut serde_json::Map<String, Value>) {
    let p = &req.params;
    body.insert("temperature".into(), json!(p.temperature));
    body.insert("top_p".into(), json!(p.top_p));
    body.insert("presence_penalty".into(), json!(p.presence_penalty));
    if let Some(seed) = p.seed {
        body.insert("seed".into(), json!(seed));
    }
    if !p.stop.is_empty() {
        body.insert("stop".into(), json!(p.stop));
    }
    body.insert("stream".into(), json!(true));
}

/// Body for llama-server `/completion` (raw prompt).
pub(crate) fn llama_completion_body(req: &GenRequest) -> Value {
    let mut b = serde_json::Map::new();
    b.insert("prompt".into(), json!(req.prompt.clone().unwrap_or_default()));
    b.insert("n_predict".into(), json!(req.params.max_tokens));
    b.insert("top_k".into(), json!(req.params.top_k));
    b.insert("cache_prompt".into(), json!(req.cache_prompt));
    b.insert("timings_per_token".into(), json!(false));
    if let Some(schema) = &req.json_schema {
        b.insert("json_schema".into(), schema.clone());
    }
    sampling(req, &mut b);
    Value::Object(b)
}

/// Body for `/chat/completions` with the extensions `dialect` accepts.
pub(crate) fn chat_body(req: &GenRequest, model: Option<&str>, dialect: Dialect) -> Value {
    let mut b = serde_json::Map::new();
    if let Some(m) = model {
        b.insert("model".into(), json!(m));
    }
    let msgs: Vec<Value> = req.messages.iter().map(message_json).collect();
    b.insert("messages".into(), Value::Array(msgs));
    b.insert("max_tokens".into(), json!(req.params.max_tokens));
    b.insert("stream_options".into(), json!({"include_usage": true}));
    if let Some(schema) = &req.json_schema {
        // llama-server: a flat object schema as a whitespace-free grammar (no decode steps
        // spent on indentation, TD-057); anything else as the standard response format.
        match crate::gbnf::compact_object_grammar(schema).filter(|_| dialect == Dialect::LlamaServer) {
            Some(g) => {
                b.insert("grammar".into(), json!(g));
            }
            None => {
                b.insert(
                    "response_format".into(),
                    json!({"type": "json_schema", "json_schema": {"name": "output", "schema": schema}}),
                );
            }
        }
    }
    if dialect.top_k() {
        b.insert("top_k".into(), json!(req.params.top_k));
    }
    if dialect == Dialect::LlamaServer {
        if req.params.logprobs {
            // One alternative is the least llama-server accepts with `logprobs`; the chosen
            // token's own log-probability is what Nano reads.
            b.insert("logprobs".into(), json!(true));
            b.insert("top_logprobs".into(), json!(1));
        }
        b.insert("cache_prompt".into(), json!(req.cache_prompt));
        // Model-agnostic: templates without the switch ignore it.
        b.insert("chat_template_kwargs".into(), json!({"enable_thinking": req.params.thinking}));
    }
    sampling(req, &mut b);
    Value::Object(b)
}

/// Body for OpenAI `/completions`.
pub(crate) fn completion_body(req: &GenRequest, model: &str, dialect: Dialect) -> Value {
    let mut b = serde_json::Map::new();
    b.insert("model".into(), json!(model));
    b.insert("prompt".into(), json!(req.prompt.clone().unwrap_or_default()));
    b.insert("max_tokens".into(), json!(req.params.max_tokens));
    b.insert("stream_options".into(), json!({"include_usage": true}));
    if dialect.top_k() {
        b.insert("top_k".into(), json!(req.params.top_k));
    }
    sampling(req, &mut b);
    Value::Object(b)
}

/// Parsed content of one chunk.
#[derive(Debug, Default)]
struct Chunk {
    text: Option<String>,
    /// Reasoning ("thinking") tokens: counted for timing, not added to the answer text.
    reasoning: bool,
    finish: Option<FinishReason>,
    prompt_tokens: Option<u32>,
    completion_tokens: Option<u32>,
    cached_tokens: Option<u32>,
    timings: Option<ServerTimings>,
    last: bool,
    /// Log-probabilities of the tokens in this chunk (OpenAI `logprobs.content[].logprob`).
    logprobs: Vec<f32>,
}

fn finish_from(s: &str) -> Option<FinishReason> {
    match s {
        "length" | "limit" => Some(FinishReason::Length),
        "stop" | "eos" | "word" | "tool_calls" | "content_filter" => Some(FinishReason::Stop),
        _ => None,
    }
}

fn parse_chunk(wire: Wire, v: &Value) -> NanoResult<Chunk> {
    if let Some(err) = v.get("error") {
        let msg = err.get("message").and_then(Value::as_str).map_or_else(|| err.to_string(), str::to_string);
        return Err(NanoError::InvalidInput(msg));
    }
    let mut c =
        Chunk { timings: v.get("timings").and_then(|t| serde_json::from_value(t.clone()).ok()), ..Default::default() };
    if let Some(u) = v.get("usage").filter(|u| !u.is_null()) {
        c.prompt_tokens = u.get("prompt_tokens").and_then(Value::as_u64).map(|x| x as u32);
        c.completion_tokens = u.get("completion_tokens").and_then(Value::as_u64).map(|x| x as u32);
        c.cached_tokens = u.pointer("/prompt_tokens_details/cached_tokens").and_then(Value::as_u64).map(|x| x as u32);
    }
    match wire {
        Wire::LlamaCompletion => {
            c.text = v.get("content").and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string);
            if v.get("stop").and_then(Value::as_bool) == Some(true) {
                c.last = true;
                c.finish =
                    v.get("stop_type").and_then(Value::as_str).and_then(finish_from).or(Some(FinishReason::Stop));
                if let Some(t) = &c.timings {
                    c.prompt_tokens = Some(t.prompt_n + t.cache_n);
                    c.completion_tokens = Some(t.predicted_n);
                    c.cached_tokens = Some(t.cache_n);
                }
            }
        }
        Wire::Chat | Wire::Completion => {
            if let Some(choice) = v.get("choices").and_then(Value::as_array).and_then(|a| a.first()) {
                let text = match wire {
                    Wire::Chat => choice.pointer("/delta/content"),
                    _ => choice.get("text"),
                };
                c.text = text.and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string);
                c.reasoning =
                    choice.pointer("/delta/reasoning_content").and_then(Value::as_str).is_some_and(|s| !s.is_empty());
                c.finish = choice.get("finish_reason").and_then(Value::as_str).and_then(finish_from);
                if let Some(items) = choice.pointer("/logprobs/content").and_then(Value::as_array) {
                    c.logprobs = items
                        .iter()
                        .filter_map(|t| t.get("logprob").and_then(Value::as_f64))
                        .map(|x| x as f32)
                        .collect();
                }
            }
            if let Some(t) = &c.timings {
                c.cached_tokens = c.cached_tokens.or(Some(t.cache_n));
            }
        }
    }
    Ok(c)
}

/// Everything observed while streaming one generation.
#[derive(Debug, Default)]
pub(crate) struct Streamed {
    pub text: String,
    pub finish: Option<FinishReason>,
    pub prompt_tokens: Option<u32>,
    pub completion_tokens: Option<u32>,
    pub cached_tokens: Option<u32>,
    pub timings: Option<ServerTimings>,
    pub clock: StreamClock,
    /// Set when generation stopped because of the caller (cancel / sink closed).
    pub stopped: Option<StopCause>,
    /// Token log-probabilities seen (when requested): count, sum, minimum.
    pub logprob_n: u32,
    pub logprob_sum: f64,
    pub logprob_min: f32,
}

impl Streamed {
    /// Final output with stats measured by Nano.
    pub(crate) fn into_output(self) -> GenOutput {
        let end = Instant::now();
        let completion = self.completion_tokens.unwrap_or(self.clock.chunks);
        let prompt = self.prompt_tokens.unwrap_or(0);
        let cached = self.cached_tokens.unwrap_or(0);
        let ttft_ms = self.clock.ttft_ms();
        let total_ms = self.clock.start.map_or(0.0, |s| end.saturating_duration_since(s).as_secs_f64() * 1000.0);
        let evaluated = prompt.saturating_sub(cached);
        GenOutput {
            text: self.text,
            finish_reason: self.finish.unwrap_or(FinishReason::Stop),
            stats: GenStats {
                prompt_tokens: prompt,
                completion_tokens: completion,
                cached_tokens: cached,
                ttft_ms,
                total_ms,
                decode_tokens_per_s: self.clock.decode_tps(completion),
                prefill_tokens_per_s: if ttft_ms > 0.0 { f64::from(evaluated) / (ttft_ms / 1000.0) } else { 0.0 },
                logprob_min: (self.logprob_n > 0).then_some(self.logprob_min),
                logprob_mean: (self.logprob_n > 0).then(|| (self.logprob_sum / f64::from(self.logprob_n)) as f32),
            },
        }
    }
}

/// Send a streaming request and read it to the end (or until cancel / sink closed).
/// Text deltas go to `sink` in order. HTTP errors are mapped by status.
pub(crate) async fn run(
    backend: &str,
    wire: Wire,
    request: reqwest::RequestBuilder,
    sink: &Option<TokenSink>,
    cancel: &CancellationToken,
    timeout: Duration,
) -> NanoResult<Streamed> {
    let mut out = Streamed::default();
    let start = Instant::now();
    out.clock.start = Some(start);
    let deadline = start + timeout;
    let timeout_ms = timeout.as_millis() as u64;
    let resp = tokio::select! {
        biased;
        _ = cancel.cancelled() => {
            out.stopped = Some(StopCause::Cancelled);
            return Ok(out);
        }
        _ = tokio::time::sleep_until(deadline.into()) => return Err(NanoError::Timeout(timeout_ms)),
        r = request.send() => r.map_err(|e| NanoError::backend(backend, format!("request failed: {e}")))?,
    };
    let resp = http::error_for_status(backend, resp).await?;
    let mut reader = SseReader::new(backend, resp.bytes_stream());
    loop {
        match reader.next(cancel, sink, deadline, timeout_ms).await? {
            SseNext::End => break,
            SseNext::Stopped(cause) => {
                out.stopped = Some(cause);
                break;
            }
            SseNext::Event(data) => {
                let v: Value = serde_json::from_str(&data)
                    .map_err(|e| NanoError::backend(backend, format!("malformed stream chunk: {e}")))?;
                let c = parse_chunk(wire, &v).map_err(|e| match e {
                    NanoError::InvalidInput(m) => NanoError::backend(backend, m),
                    other => other,
                })?;
                if c.text.is_some() || c.reasoning {
                    out.clock.token(Instant::now());
                }
                if c.finish.is_some() {
                    out.finish = c.finish;
                }
                out.prompt_tokens = c.prompt_tokens.or(out.prompt_tokens);
                out.completion_tokens = c.completion_tokens.or(out.completion_tokens);
                out.cached_tokens = c.cached_tokens.or(out.cached_tokens);
                if c.timings.is_some() {
                    out.timings = c.timings;
                }
                for lp in &c.logprobs {
                    out.logprob_min = if out.logprob_n == 0 { *lp } else { out.logprob_min.min(*lp) };
                    out.logprob_sum += f64::from(*lp);
                    out.logprob_n += 1;
                }
                if let Some(t) = c.text {
                    out.text.push_str(&t);
                    if let Err(cause) = http::send_delta(sink, t, cancel).await {
                        out.stopped = Some(cause);
                        break;
                    }
                }
                if c.last {
                    break;
                }
            }
        }
    }
    // Dropping `reader` here closes the connection if the server is still sending.
    drop(reader);
    if out.stopped.is_none() && cancel.is_cancelled() {
        out.stopped = Some(StopCause::Cancelled);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nano_core::{GenParams, Message};

    fn req() -> GenRequest {
        GenRequest {
            messages: vec![Message::user("hi")],
            prompt: None,
            params: GenParams::default(),
            json_schema: None,
            cache_prompt: true,
        }
    }

    #[test]
    fn validation() {
        assert!(validate(&req()).is_ok());
        let mut r = req();
        r.prompt = Some("x".into());
        assert!(validate(&r).is_err());
        r.messages.clear();
        assert!(validate(&r).is_ok());
        r.prompt = None;
        assert!(validate(&r).is_err());
        let mut r = req();
        r.params.max_tokens = 0;
        assert!(validate(&r).is_err());
    }

    #[test]
    fn bodies_carry_explicit_params() {
        let b = chat_body(&req(), None, Dialect::LlamaServer);
        assert_eq!(b["max_tokens"], 512);
        assert_eq!(b["stream"], true);
        assert_eq!(b["chat_template_kwargs"]["enable_thinking"], false);
        assert!(b.get("model").is_none());
        let b = chat_body(&req(), Some("m"), Dialect::Remote);
        assert_eq!(b["model"], "m");
        assert!(b.get("top_k").is_none());
        assert!(b.get("cache_prompt").is_none() && b.get("chat_template_kwargs").is_none());
        let mut r = req();
        r.messages.clear();
        r.prompt = Some("1, 2,".into());
        r.params.seed = Some(7);
        let b = llama_completion_body(&r);
        assert_eq!(b["n_predict"], 512);
        assert_eq!(b["seed"], 7);
        assert_eq!(b["prompt"], "1, 2,");
    }

    #[test]
    fn images_become_image_url_parts_after_the_text() {
        let img = nano_core::ImagePart { media_type: "image/png".into(), data: "AAAA".into(), width: 1, height: 1 };
        let mut r = req();
        r.messages = vec![Message::system("s"), Message::user_with_images("what is it?", vec![img.clone()])];
        let b = chat_body(&r, None, Dialect::LlamaServer);
        assert_eq!(b["messages"][0]["content"], "s", "text-only messages stay plain strings");
        let parts = b["messages"][1]["content"].as_array().unwrap();
        assert_eq!(parts[0], json!({"type": "text", "text": "what is it?"}));
        assert_eq!(parts[1], json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}));
        // An image without text: only the image part.
        r.messages = vec![Message::user_with_images("", vec![img])];
        let b = chat_body(&r, None, Dialect::LlamaServer);
        assert_eq!(b["messages"][0]["content"].as_array().unwrap().len(), 1);
        assert!(!format!("{:?}", r.messages[0]).contains("AAAA"), "Debug never dumps image bytes");
    }

    /// Chat sampling (interactive answers): every sampler setting reaches the server.
    #[test]
    fn chat_sampling_reaches_every_wire() {
        let mut r = req();
        r.params = GenParams {
            temperature: 0.7,
            top_p: 0.8,
            top_k: 20,
            presence_penalty: 1.0,
            seed: Some(42),
            ..GenParams::default()
        };
        let common = |b: &Value| {
            assert_eq!(b["temperature"].as_f64().map(|t| (t * 100.0).round()), Some(70.0), "{b}");
            assert_eq!(b["top_p"].as_f64().map(|t| (t * 100.0).round()), Some(80.0), "{b}");
            assert_eq!(b["presence_penalty"], 1.0, "{b}");
            assert_eq!(b["seed"], 42, "{b}");
        };
        // Nano's llama-server.
        let b = chat_body(&r, None, Dialect::LlamaServer);
        common(&b);
        assert_eq!(b["top_k"], 20);
        // Local OpenAI-compatible server (external llama-server, Ollama, vLLM).
        let b = chat_body(&r, Some("m"), Dialect::LocalCompat);
        common(&b);
        assert_eq!(b["top_k"], 20);
        assert!(b.get("cache_prompt").is_none());
        // Remote API: standard fields only.
        let b = chat_body(&r, Some("m"), Dialect::Remote);
        common(&b);
        assert!(b.get("top_k").is_none());
        // Raw-prompt wires.
        let mut p = r.clone();
        p.messages.clear();
        p.prompt = Some("Once".into());
        let b = llama_completion_body(&p);
        common(&b);
        assert_eq!(b["top_k"], 20);
        let b = completion_body(&p, "m", Dialect::LocalCompat);
        common(&b);
        assert_eq!(b["top_k"], 20);
        let b = completion_body(&p, "m", Dialect::Remote);
        common(&b);
        assert!(b.get("top_k").is_none());
        // Greedy (benchmarks): the penalty is sent explicitly as off.
        let b = chat_body(&req(), None, Dialect::LlamaServer);
        assert_eq!(b["presence_penalty"], 0.0);
    }

    #[test]
    fn parses_llama_and_openai_chunks() {
        let v: Value = serde_json::from_str(
            r#"{"content":"","stop":true,"stop_type":"limit","timings":{"cache_n":2,"prompt_n":5,"predicted_n":4,"predicted_per_second":10.0}}"#,
        )
        .unwrap();
        let c = parse_chunk(Wire::LlamaCompletion, &v).unwrap();
        assert!(c.last);
        assert_eq!(c.finish, Some(FinishReason::Length));
        assert_eq!(c.prompt_tokens, Some(7));
        assert_eq!(c.completion_tokens, Some(4));
        assert_eq!(c.cached_tokens, Some(2));

        let v: Value =
            serde_json::from_str(r#"{"choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":null}]}"#).unwrap();
        let c = parse_chunk(Wire::Chat, &v).unwrap();
        assert_eq!(c.text.as_deref(), Some("Hi"));
        let v: Value = serde_json::from_str(
            r#"{"choices":[],"usage":{"completion_tokens":4,"prompt_tokens":32,"prompt_tokens_details":{"cached_tokens":3}}}"#,
        )
        .unwrap();
        let c = parse_chunk(Wire::Chat, &v).unwrap();
        assert_eq!((c.prompt_tokens, c.completion_tokens, c.cached_tokens), (Some(32), Some(4), Some(3)));
        let v: Value = serde_json::from_str(r#"{"error":{"message":"too long","code":400}}"#).unwrap();
        assert!(parse_chunk(Wire::Chat, &v).is_err());
        let v: Value =
            serde_json::from_str(r#"{"choices":[{"delta":{"reasoning_content":"hmm"},"finish_reason":null}]}"#)
                .unwrap();
        let c = parse_chunk(Wire::Chat, &v).unwrap();
        assert!(c.reasoning && c.text.is_none());
    }
}

//! One generation step with tools: render the conversation for the model's family
//! (`nano_infer::toolcall`), run it on the model's backend as a raw prompt, stream the
//! content part and parse the tool calls.
//!
//! Used by `/v1/chat/completions` with `tools` and by agent runs. The Nano Router does
//! not route tool requests: a model must be pinned (the router's other routes — cache,
//! algorithmic, retrieval — cannot produce tool calls).

use nano_core::{
    CancellationToken, FinishReason, GenParams, GenRequest, GenStats, ModelId, NanoError, NanoResult, TokenSink,
};
use nano_infer::toolcall::{self, StreamFilter, ToolCall, ToolChoice, ToolFormat, ToolSpec, Turn};
use std::collections::HashMap;
use std::sync::Mutex;

/// Backends that take a raw prompt rendered here.
pub const TOOL_BACKENDS: [&str; 3] = [nano_infer::llama::BACKEND_ID, nano_infer::neural::BACKEND_ID, "mock"];

/// Tool format per model, keyed by the record's `updated_at` (re-read after changes).
#[derive(Debug, Default)]
pub struct FormatCache {
    map: Mutex<HashMap<ModelId, (i64, ToolFormat)>>,
}

impl FormatCache {
    /// The model's tool format (reads the chat template from its files on first use).
    pub async fn format_of(
        &self,
        registry: &std::sync::Arc<nano_infer::ModelRegistry>,
        id: &ModelId,
    ) -> NanoResult<ToolFormat> {
        let rec = registry.get(id)?;
        if let Some((stamp, f)) = self.map.lock().unwrap_or_else(|e| e.into_inner()).get(id)
            && *stamp == rec.updated_at
        {
            return Ok(f.clone());
        }
        let stamp = rec.updated_at;
        let template = crate::routes::blocking(move || toolcall::chat_template(&rec)).await?;
        let f = ToolFormat::detect(template.as_deref());
        let mut m = self.map.lock().unwrap_or_else(|e| e.into_inner());
        if m.len() > 256 {
            m.clear();
        }
        m.insert(id.clone(), (stamp, f.clone()));
        Ok(f)
    }
}

/// One step's request.
#[derive(Debug, Clone)]
pub struct ToolGenRequest {
    pub model: ModelId,
    pub turns: Vec<Turn>,
    pub tools: Vec<ToolSpec>,
    pub choice: ToolChoice,
    pub max_tokens: u32,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
}

/// One step's result.
#[derive(Debug, Clone)]
pub struct ToolGenOutput {
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
    pub finish_reason: FinishReason,
    pub stats: GenStats,
    pub backend: String,
    pub format: &'static str,
    /// The streamed deltas are exactly `content` (otherwise the final content differs
    /// from what was streamed, e.g. a reasoning block was removed).
    pub stream_exact: bool,
    /// Milliseconds waiting for the model (load + queue).
    pub queue_ms: f64,
}

pub async fn generate(
    services: &crate::Services,
    formats: &FormatCache,
    req: ToolGenRequest,
    sink: Option<TokenSink>,
    cancel: CancellationToken,
) -> NanoResult<ToolGenOutput> {
    let registry = services.models.registry();
    let rec = registry.get(&req.model)?;
    if rec
        .spec
        .capabilities
        .iter()
        .all(|c| !matches!(c, nano_core::Capability::Chat | nano_core::Capability::Completion))
    {
        return Err(NanoError::Unsupported(format!("model `{}` does not generate text", req.model)));
    }
    let format = formats.format_of(registry, &req.model).await?;
    let rendered = toolcall::render(&format, &req.turns, &req.tools, &req.choice, false)?;
    let t0 = std::time::Instant::now();
    let lease = services.models.acquire(&req.model, &cancel).await?;
    let backend = lease.handle().backend.clone();
    if !TOOL_BACKENDS.contains(&backend.as_str()) {
        return Err(NanoError::Unsupported(format!(
            "tool calling needs a local model (llama-server or the Jafari runtime); `{}` runs on `{backend}`",
            req.model
        )));
    }
    let queue_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let defaults = GenParams::default();
    let mut stop = rendered.stop.clone();
    stop.extend(req.stop.iter().cloned());
    let gen_req = GenRequest {
        messages: Vec::new(),
        prompt: Some(rendered.prompt.clone()),
        params: GenParams {
            max_tokens: req.max_tokens,
            temperature: req.temperature.unwrap_or(defaults.temperature),
            top_p: req.top_p.unwrap_or(defaults.top_p),
            seed: req.seed,
            stop,
            thinking: false,
            ..defaults
        },
        json_schema: None,
        cache_prompt: true,
    };
    let active = req.choice != ToolChoice::None && !req.tools.is_empty();
    let mut filter = StreamFilter::new(active);
    let prefill_shown = filter.push(&rendered.prefill);
    let (out, filter) = match sink {
        Some(outer) => {
            if !prefill_shown.is_empty() {
                let _ = outer.send(prefill_shown).await;
            }
            let (tx, mut rx) = tokio::sync::mpsc::channel::<String>(64);
            let forward = tokio::spawn(async move {
                while let Some(d) = rx.recv().await {
                    let show = filter.push(&d);
                    if !show.is_empty() && outer.send(show).await.is_err() {
                        // Receiver gone: keep draining so the generator is not blocked; the
                        // request is cancelled by its guard.
                        continue;
                    }
                }
                (filter, outer)
            });
            let out = lease.generate(gen_req, Some(tx), cancel.clone()).await;
            let (filter, outer) =
                forward.await.map_err(|e| NanoError::Internal(format!("stream forwarder failed: {e}")))?;
            let out = out?;
            (out, Some((filter, outer)))
        }
        None => {
            let out = lease.generate(gen_req, None, cancel.clone()).await?;
            (out, None)
        }
    };
    if out.finish_reason == FinishReason::Cancelled {
        return Err(NanoError::Cancelled);
    }
    let text = format!("{}{}", rendered.prefill, out.text);
    let known: Vec<&str> = if active { req.tools.iter().map(|t| t.name.as_str()).collect() } else { Vec::new() };
    let parsed = toolcall::parse(&format, &text, &known);
    let mut stream_exact = true;
    if let Some((filter, outer)) = filter {
        match filter.remainder(&parsed.content) {
            Some(rest) if !rest.is_empty() => {
                let _ = outer.send(rest.to_string()).await;
            }
            Some(_) => {}
            None => stream_exact = false,
        }
    }
    Ok(ToolGenOutput {
        content: parsed.content,
        tool_calls: parsed.tool_calls,
        finish_reason: out.finish_reason,
        stats: out.stats,
        backend,
        format: format.name(),
        stream_exact,
        queue_ms,
    })
}

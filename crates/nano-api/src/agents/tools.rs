//! Built-in tools for agents and MCP clients (ТЗ-3 §23).
//!
//! Every tool wraps a capability the daemon already has. Tools that touch the API are run
//! through the daemon's own route table **in process** (handlers only, no network): the
//! handler sees the original caller, so the API's own checks (admin-only operations,
//! tenant scoping, allowed directories, license gates) apply exactly as for an HTTP call.
//! On top of that the registry refuses `admin_only` tools to non-admin callers before any
//! handler runs, and every argument object is validated against the tool's schema
//! (unknown fields, wrong types and oversized strings are refused).
//!
//! There is deliberately no shell, no arbitrary HTTP and no file writing. Tools never
//! accept a license on the user's behalf and never pass server paths.

use crate::auth::Caller;
use crate::error::RequestIdExt;
use crate::state::AppState;
use axum::body::Body;
use axum::http::{Method, Request, header};
use serde::Serialize;
use serde_json::{Value, json};
use tower::ServiceExt;

/// Responses of internal calls larger than this are refused (they would not fit any
/// model context anyway).
const MAX_INTERNAL_RESPONSE: usize = 8 << 20;

/// One entry of the registry.
#[derive(Debug, Clone, Serialize)]
pub struct ToolDef {
    pub name: &'static str,
    pub title: &'static str,
    pub description: &'static str,
    pub input_schema: Value,
    /// Refused to non-admin keys.
    pub admin_only: bool,
    /// Does not change anything (MCP `readOnlyHint`).
    pub read_only: bool,
    /// Offered over MCP only (not to agents).
    pub mcp_only: bool,
    /// Contacts the outside world (MCP `openWorldHint`): hub search and downloads.
    pub open_world: bool,
}

fn obj(props: Value, required: &[&str]) -> Value {
    json!({ "type": "object", "properties": props, "required": required, "additionalProperties": false })
}

/// All tools of this daemon (built-in, in a stable order).
pub fn registry() -> Vec<ToolDef> {
    let t = |name, title, description, input_schema, admin_only, read_only| ToolDef {
        name,
        title,
        description,
        input_schema,
        admin_only,
        read_only,
        mcp_only: false,
        open_world: false,
    };
    let model_prop = json!({ "type": "string", "minLength": 1, "maxLength": 128, "description": "Registered model id (see list_models)" });
    vec![
        t(
            "list_models",
            "List models",
            "List the models registered in this Jafari Nano library: id, name, format, size, quantization, capabilities, state (ready/loaded) and license.",
            obj(json!({}), &[]),
            false,
            true,
        ),
        t(
            "model_info",
            "Model details",
            "Details of one registered model: specification, state, files, license and whether it is compatible with this machine (memory estimate).",
            obj(json!({ "model": model_prop }), &["model"]),
            false,
            true,
        ),
        ToolDef {
            open_world: true,
            ..t(
                "hub_search",
                "Search the model hub",
                "Search a model hub (Hugging Face by default) for models. Returns repository ids, task, formats, downloads, likes and license ids.",
                obj(
                    json!({
                        "query": { "type": "string", "maxLength": 200, "description": "Search text, e.g. `qwen2.5 0.5b instruct gguf`" },
                        "source": { "type": "string", "enum": ["huggingface", "modelscope", "github"], "description": "Hub (default huggingface)" },
                        "task": { "type": "string", "maxLength": 64, "description": "Task filter, e.g. text-generation" },
                        "format": { "type": "string", "enum": ["gguf", "safetensors", "onnx"], "description": "Weight format filter" },
                        "limit": { "type": "integer", "minimum": 1, "maximum": 20, "description": "Results (default 5)" }
                    }),
                    &["query"],
                ),
                false,
                true,
            )
        },
        ToolDef {
            open_world: true,
            ..t(
                "hub_model",
                "Hub model card",
                "Model card of one hub repository: description, files and variants with sizes, and the license verdict for local use.",
                obj(
                    json!({
                        "id": { "type": "string", "minLength": 3, "maxLength": 200, "description": "Repository id `owner/name`" },
                        "source": { "type": "string", "enum": ["huggingface", "modelscope", "github"], "description": "Hub (default huggingface)" }
                    }),
                    &["id"],
                ),
                false,
                true,
            )
        },
        t(
            "license_check",
            "Check a license",
            "Check whether the licenses of registered models allow an operation (local use, commercial use, quantize, merge, redistribute...). Returns the verdict, reasons and conditions.",
            obj(
                json!({
                    "models": { "type": "array", "items": { "type": "string", "maxLength": 128 }, "minItems": 1, "maxItems": 8 },
                    "operation": { "type": "string", "enum": ["local_use", "commercial_use", "modify_weights", "quantize", "merge", "create_derivative", "distill", "redistribute", "redistribute_derivative"] },
                    "commercial": { "type": "boolean", "description": "Commercial context (default false)" }
                }),
                &["models", "operation"],
            ),
            false,
            true,
        ),
        t(
            "downloads_status",
            "Download status",
            "Status of model downloads: one download by id, or the whole queue (state, progress, speed, errors).",
            obj(
                json!({ "id": { "type": "string", "maxLength": 64, "description": "Download id (omit for all)" } }),
                &[],
            ),
            false,
            true,
        ),
        ToolDef {
            open_world: true,
            ..t(
                "download_model",
                "Download a model",
                "Start downloading a model from a hub into the library (admin). A license that needs the user's confirmation is never accepted by this tool: the user must confirm it in the Model Hub.",
                obj(
                    json!({
                        "id": { "type": "string", "minLength": 3, "maxLength": 200, "description": "Repository id `owner/name`" },
                        "source": { "type": "string", "enum": ["huggingface", "modelscope", "github"] },
                        "variant": { "type": "string", "maxLength": 64, "description": "Variant, e.g. a GGUF quantization like Q4_K_M" },
                        "name": { "type": "string", "maxLength": 64, "description": "Registry id of the new model (default: the repository name)" }
                    }),
                    &["id"],
                ),
                true,
                false,
            )
        },
        t(
            "optimize_model",
            "Optimize a model",
            "Start the Jafari Nano optimization pipeline (genome optimize) for a registered safetensors model as a background job (admin). Returns the job; poll it with job_status.",
            obj(
                json!({
                    "model": model_prop,
                    "profile": { "type": "string", "enum": ["lossless", "maximum-quality", "balanced", "maximum-performance", "maximum-compression", "auto"] },
                    "name": { "type": "string", "maxLength": 64, "description": "Id of the optimized model (default <model>-<profile>)" }
                }),
                &["model", "profile"],
            ),
            true,
            false,
        ),
        t(
            "job_status",
            "Job status",
            "Status of a background job (download registration, model load, optimization, benchmark): state, stage, progress, result or error.",
            obj(json!({ "id": { "type": "string", "minLength": 1, "maxLength": 64 } }), &["id"]),
            false,
            true,
        ),
        t(
            "hardware_report",
            "Hardware report",
            "Hardware of the machine Jafari Nano runs on: CPU, instruction sets, cores, RAM, GPU, disk, and the resource profile.",
            obj(json!({}), &[]),
            false,
            true,
        ),
        t(
            "hardware_recommend",
            "Hardware fit",
            "Whether a registered model fits this machine and the recommended settings: memory estimate, context length, threads, quantization advice.",
            obj(
                json!({
                    "model": model_prop,
                    "context": { "type": "integer", "minimum": 128, "maximum": 1048576, "description": "Context length to plan for" }
                }),
                &["model"],
            ),
            false,
            true,
        ),
        t(
            "knowledge_search",
            "Search knowledge",
            "Search the local knowledge base (documents added to Jafari Nano) and return the best matching passages with their sources.",
            obj(
                json!({
                    "query": { "type": "string", "minLength": 1, "maxLength": 2000 },
                    "k": { "type": "integer", "minimum": 1, "maximum": 20, "description": "Passages (default 5)" },
                    "collection": { "type": "string", "maxLength": 64 }
                }),
                &["query"],
            ),
            false,
            true,
        ),
        t(
            "calculate",
            "Calculator",
            "Exact calculator of the Algorithmic Engine: arithmetic with fractions and big numbers (`2^100`, `15% of 240`), unit conversion (`5 km in miles`), date arithmetic (`2024-03-01 + 45 days`). Returns the exact answer or why it cannot.",
            obj(json!({ "expression": { "type": "string", "minLength": 1, "maxLength": 1000 } }), &["expression"]),
            false,
            true,
        ),
        t(
            "current_time",
            "Current time",
            "Current date, time and weekday in a time zone (IANA name like `Asia/Almaty`; default UTC).",
            obj(json!({ "timezone": { "type": "string", "maxLength": 64 } }), &[]),
            false,
            true,
        ),
        ToolDef {
            mcp_only: true,
            ..t(
                "chat",
                "Chat with a local model",
                "Generate an answer with a local model of Jafari Nano (offline, on this machine). `model` = a registered chat model id, or omit it to let Jafari Nano choose.",
                obj(
                    json!({
                        "prompt": { "type": "string", "minLength": 1, "maxLength": 32000 },
                        "system": { "type": "string", "maxLength": 8000 },
                        "model": { "type": "string", "maxLength": 128 },
                        "max_tokens": { "type": "integer", "minimum": 1, "maximum": 4096 }
                    }),
                    &["prompt"],
                ),
                false,
                true,
            )
        },
    ]
}

pub fn find(name: &str) -> Option<ToolDef> {
    registry().into_iter().find(|t| t.name == name)
}

/// Whether `caller` may call `t` (and its dependencies exist: `chat` needs an engine).
pub fn available(state: &AppState, caller: &Caller, t: &ToolDef) -> bool {
    (!t.admin_only || caller.admin) && (t.name != "chat" || state.services.engine().is_some())
}

/// Why a tool call did not produce a result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolError {
    /// No such tool (a protocol error for MCP).
    Unknown(String),
    /// Admin-only tool, non-admin caller.
    Denied(String),
    /// Arguments do not match the schema.
    Invalid(String),
    /// The operation failed (the message is for the model and the user).
    Failed(String),
}

impl ToolError {
    pub fn message(&self) -> &str {
        match self {
            ToolError::Unknown(m) | ToolError::Denied(m) | ToolError::Invalid(m) | ToolError::Failed(m) => m,
        }
    }
    pub fn code(&self) -> &'static str {
        match self {
            ToolError::Unknown(_) => "unknown_tool",
            ToolError::Denied(_) => "permission_denied",
            ToolError::Invalid(_) => "invalid_arguments",
            ToolError::Failed(_) => "tool_failed",
        }
    }
}

/// Who calls and for which request.
#[derive(Debug, Clone)]
pub struct ToolCtx {
    pub state: AppState,
    pub caller: Caller,
    pub request_id: String,
}

/// Validate and run one tool.
pub async fn call(ctx: &ToolCtx, name: &str, args: &Value) -> Result<Value, ToolError> {
    let def = find(name).ok_or_else(|| ToolError::Unknown(format!("unknown tool `{name}`")))?;
    if def.admin_only && !ctx.caller.admin {
        return Err(ToolError::Denied(format!("`{name}` needs an admin API key")));
    }
    validate(&def.input_schema, args)
        .map_err(|e| ToolError::Invalid(format!("invalid arguments for `{name}`: {e}")))?;
    execute(ctx, name, args).await.map_err(ToolError::Failed)
}

fn s<'a>(args: &'a Value, k: &str) -> Option<&'a str> {
    args.get(k).and_then(Value::as_str)
}

async fn execute(ctx: &ToolCtx, name: &str, a: &Value) -> Result<Value, String> {
    match name {
        "list_models" => {
            let v = api(ctx, Method::GET, "/api/v1/models", None).await?;
            let models: Vec<Value> = v["models"].as_array().into_iter().flatten().map(model_summary).collect();
            Ok(json!({ "models": models }))
        }
        "model_info" => {
            let id = enc(s(a, "model").unwrap_or_default());
            let v = api(ctx, Method::GET, &format!("/api/v1/models/{id}"), None).await?;
            let mut out = model_summary(&v);
            out["compatibility"] = json!({
                "compatible": v["compatibility"]["compatible"],
                "backend": v["compatibility"]["backend"],
                "footprint": v["compatibility"]["footprint"],
                "reasons": v["compatibility"]["reasons"],
                "error": v["compatibility_error"]["message"],
            });
            out["path_known"] = json!(v["record"]["path"].is_string());
            Ok(out)
        }
        "hub_search" => {
            let mut q = vec![("q", s(a, "query").unwrap_or_default().to_string())];
            for k in ["source", "task", "format"] {
                if let Some(v) = s(a, k) {
                    q.push((k, v.to_string()));
                }
            }
            q.push(("limit", a.get("limit").and_then(Value::as_u64).unwrap_or(5).to_string()));
            let v = api(ctx, Method::GET, &format!("/api/v1/hub/search?{}", query(&q)), None).await?;
            let items: Vec<Value> = v["items"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|m| {
                    json!({
                        "id": m["id"], "source": m["source"], "task": m["task"], "formats": m["formats"],
                        "downloads": m["downloads"], "likes": m["likes"], "license": m["license"], "updated": m["updated"],
                    })
                })
                .collect();
            Ok(json!({ "items": items }))
        }
        "hub_model" => {
            let source = s(a, "source").unwrap_or("huggingface");
            let id = enc(s(a, "id").unwrap_or_default());
            let v = api(ctx, Method::GET, &format!("/api/v1/hub/models/{source}/{id}"), None).await?;
            let d = &v["details"];
            let files: Vec<Value> = d["files"]
                .as_array()
                .into_iter()
                .flatten()
                .take(40)
                .map(|f| json!({ "path": f["path"], "size": f["size"] }))
                .collect();
            Ok(json!({
                "id": d["id"], "source": source, "license": v["license"]["name"],
                "local_use": v["license"]["local_use"], "card": truncate_value(&v["card"], 3000),
                "files": files, "file_count": d["files"].as_array().map_or(0, Vec::len),
                "variants": truncate_value(&d["variants"], 3000),
            }))
        }
        "license_check" => {
            let body = json!({
                "models": a["models"], "operation": a["operation"],
                "commercial": a.get("commercial").and_then(Value::as_bool).unwrap_or(false),
            });
            api(ctx, Method::POST, "/api/v1/license/evaluate", Some(body)).await
        }
        "downloads_status" => match s(a, "id") {
            Some(id) => api(ctx, Method::GET, &format!("/api/v1/downloads/{}", enc(id)), None).await,
            None => api(ctx, Method::GET, "/api/v1/downloads", None).await,
        },
        "download_model" => {
            let mut body = json!({ "source": s(a, "source").unwrap_or("huggingface"), "id": a["id"] });
            for k in ["variant", "name"] {
                if let Some(v) = a.get(k) {
                    body[k] = v.clone();
                }
            }
            // `accept_license` is never sent: a license is the user's decision.
            api(ctx, Method::POST, "/api/v1/downloads", Some(body)).await
        }
        "optimize_model" => {
            let mut body = json!({ "model": a["model"], "profile": a["profile"] });
            if let Some(n) = a.get("name") {
                body["name"] = n.clone();
            }
            api(ctx, Method::POST, "/api/v1/genome/optimize", Some(body)).await
        }
        "job_status" => {
            api(ctx, Method::GET, &format!("/api/v1/jobs/{}", enc(s(a, "id").unwrap_or_default())), None).await
        }
        "hardware_report" => api(ctx, Method::GET, "/api/v1/hardware/report", None).await,
        "hardware_recommend" => {
            let mut q = vec![("model", s(a, "model").unwrap_or_default().to_string())];
            if let Some(c) = a.get("context").and_then(Value::as_u64) {
                q.push(("context", c.to_string()));
            }
            api(ctx, Method::GET, &format!("/api/v1/hardware/recommend?{}", query(&q)), None).await
        }
        "knowledge_search" => {
            let mut q = vec![
                ("q", s(a, "query").unwrap_or_default().to_string()),
                ("k", a.get("k").and_then(Value::as_u64).unwrap_or(5).to_string()),
            ];
            if let Some(c) = s(a, "collection") {
                q.push(("collection", c.to_string()));
            }
            api(ctx, Method::GET, &format!("/api/v1/knowledge/search?{}", query(&q)), None).await
        }
        "calculate" => calculate(s(a, "expression").unwrap_or_default()),
        "current_time" => current_time(s(a, "timezone").unwrap_or("UTC")),
        "chat" => chat(ctx, a).await,
        other => Err(format!("unknown tool `{other}`")),
    }
}

fn model_summary(m: &Value) -> Value {
    let spec = &m["record"]["spec"];
    json!({
        "id": spec["id"], "name": spec["display_name"], "format": spec["format"],
        "architecture": spec["architecture"], "parameters": spec["parameters"],
        "quantization": spec["quantization"], "size_bytes": spec["size_bytes"],
        "context_length": spec["context_length"], "capabilities": spec["capabilities"],
        "license": spec["license"]["name"], "state": m["state"]["state"],
    })
}

/// Exact answer of the Algorithmic Engine (`nano-algo`).
pub fn calculate(expr: &str) -> Result<Value, String> {
    let clock = nano_algo::SystemClock { tz: jiff::tz::TimeZone::UTC };
    let input = nano_algo::Input::new(expr).with_clock(Some(&clock));
    match nano_algo::solve_auto(&input) {
        Ok(a) if a.is_error => Err(a.text),
        Ok(a) => {
            let value = a.bare.clone().unwrap_or_else(|| a.text.clone());
            Ok(json!({ "answer": a.text, "value": value, "module": a.module.as_str(), "exact": true }))
        }
        Err(na) => Err(format!("not computable exactly: {}", na.reason)),
    }
}

pub fn current_time(tz: &str) -> Result<Value, String> {
    let zone = jiff::tz::TimeZone::get(tz).map_err(|e| format!("unknown time zone `{tz}`: {e}"))?;
    let now = jiff::Timestamp::now();
    let z = now.to_zoned_datetime(zone);
    Ok(json!({
        "datetime": z.to_string(),
        "date": z.date().to_string(),
        "time": z.time().to_string(),
        "weekday": format!("{:?}", z.weekday()),
        "timezone": tz,
        "unix": now.as_second(),
    }))
}

async fn chat(ctx: &ToolCtx, a: &Value) -> Result<Value, String> {
    let model = match s(a, "model") {
        Some(m) if !m.is_empty() => m.to_string(),
        _ if ctx.state.services.engine().is_some_and(|e| e.routing()) => "auto".to_string(),
        _ => {
            super::pick_chat_model(&ctx.state)
                .await
                .map_err(|e| e.to_string())?
                .ok_or("no chat model is registered: add one in the Model Hub")?
                .0
        }
    };
    let mut messages = Vec::new();
    if let Some(sys) = s(a, "system") {
        messages.push(json!({ "role": "system", "content": sys }));
    }
    messages.push(json!({ "role": "user", "content": a["prompt"] }));
    let mut body = json!({ "model": model, "messages": messages });
    if let Some(m) = a.get("max_tokens") {
        body["max_tokens"] = m.clone();
    }
    let v = api(ctx, Method::POST, "/v1/chat/completions", Some(body)).await?;
    Ok(json!({
        "content": v["choices"][0]["message"]["content"],
        "model": v["model"],
        "finish_reason": v["choices"][0]["finish_reason"],
        "usage": v["usage"],
    }))
}

/// One in-process API call as `ctx.caller` (handlers only: the caller already passed the
/// middleware of the request that runs this tool).
pub async fn api(ctx: &ToolCtx, method: Method, path: &str, body: Option<Value>) -> Result<Value, String> {
    let router = crate::server::internal_router(&ctx.state);
    let mut b = Request::builder().method(method).uri(path);
    let body = match body {
        Some(v) => {
            b = b.header(header::CONTENT_TYPE, "application/json");
            Body::from(v.to_string())
        }
        None => Body::empty(),
    };
    let mut req = b.body(body).map_err(|e| format!("internal request: {e}"))?;
    req.extensions_mut().insert(ctx.caller.clone());
    req.extensions_mut().insert(RequestIdExt(ctx.request_id.clone()));
    let resp = match router.oneshot(req).await {
        Ok(r) => r,
        Err(never) => match never {},
    };
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), MAX_INTERNAL_RESPONSE)
        .await
        .map_err(|e| format!("response too large or unreadable: {e}"))?;
    let v: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    if status.is_success() {
        return Ok(v);
    }
    let code = v["error"]["code"].as_str().unwrap_or("error");
    let message = v["error"]["message"].as_str().unwrap_or("request failed");
    Err(if code == crate::routes::LICENSE_CONFIRMATION_REQUIRED {
        format!(
            "{message}. The license ({}) must be reviewed and accepted by the user in the Model Hub; tools never accept licenses.",
            v["license"]["name"].as_str().or(v["license"]["combined"]["name"].as_str()).unwrap_or("see the model card")
        )
    } else {
        format!("{code}: {message}")
    })
}

/// Percent-encode one path segment or query value (RFC 3986 unreserved stay).
pub fn enc(s: &str) -> String {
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

fn query(pairs: &[(&str, String)]) -> String {
    pairs.iter().map(|(k, v)| format!("{k}={}", enc(v))).collect::<Vec<_>>().join("&")
}

/// `v` as is when its JSON is at most `max` bytes, else a truncated preview.
pub fn truncate_value(v: &Value, max: usize) -> Value {
    let text = v.to_string();
    if text.len() <= max {
        return v.clone();
    }
    let mut cut = max;
    while !text.is_char_boundary(cut) {
        cut -= 1;
    }
    json!({ "truncated": true, "bytes": text.len(), "preview": &text[..cut] })
}

// ------------------------------------------------------------------- schema validation

/// Validate `v` against the JSON Schema subset the built-in tools use: `type` (object,
/// string, integer, number, boolean, array), `properties`, `required`,
/// `additionalProperties: false`, `enum`, `minLength`/`maxLength`, `minimum`/`maximum`,
/// `items`, `minItems`/`maxItems`.
pub fn validate(schema: &Value, v: &Value) -> Result<(), String> {
    validate_at(schema, v, "arguments", 0)
}

fn validate_at(schema: &Value, v: &Value, at: &str, depth: usize) -> Result<(), String> {
    if depth > 16 {
        return Err(format!("{at}: nested too deeply"));
    }
    if let Some(allowed) = schema.get("enum").and_then(Value::as_array)
        && !allowed.contains(v)
    {
        let list: Vec<String> = allowed.iter().map(Value::to_string).collect();
        return Err(format!("{at} must be one of {}", list.join(", ")));
    }
    let ty = schema.get("type").and_then(Value::as_str).unwrap_or("any");
    match ty {
        "object" => {
            let o = v.as_object().ok_or_else(|| format!("{at} must be an object"))?;
            let props = schema.get("properties").and_then(Value::as_object);
            for r in schema.get("required").and_then(Value::as_array).into_iter().flatten() {
                if let Some(r) = r.as_str()
                    && o.get(r).is_none_or(Value::is_null)
                {
                    return Err(format!("{at}.{r} is required"));
                }
            }
            for (k, x) in o {
                match props.and_then(|p| p.get(k)) {
                    Some(sub) => {
                        if !x.is_null() {
                            validate_at(sub, x, &format!("{at}.{k}"), depth + 1)?;
                        }
                    }
                    None if schema.get("additionalProperties") == Some(&Value::Bool(false)) => {
                        return Err(format!("{at}.{k} is not a known field"));
                    }
                    None => {}
                }
            }
        }
        "string" => {
            let s = v.as_str().ok_or_else(|| format!("{at} must be a string"))?;
            let n = s.chars().count() as u64;
            if let Some(max) = schema.get("maxLength").and_then(Value::as_u64)
                && n > max
            {
                return Err(format!("{at} is longer than {max} characters"));
            }
            if let Some(min) = schema.get("minLength").and_then(Value::as_u64)
                && n < min
            {
                return Err(format!("{at} is shorter than {min} characters"));
            }
        }
        "integer" | "number" => {
            let x = v.as_f64().ok_or_else(|| format!("{at} must be a number"))?;
            if ty == "integer" && !(v.is_i64() || v.is_u64()) {
                return Err(format!("{at} must be an integer"));
            }
            if let Some(min) = schema.get("minimum").and_then(Value::as_f64)
                && x < min
            {
                return Err(format!("{at} must be >= {min}"));
            }
            if let Some(max) = schema.get("maximum").and_then(Value::as_f64)
                && x > max
            {
                return Err(format!("{at} must be <= {max}"));
            }
        }
        "boolean" => {
            if !v.is_boolean() {
                return Err(format!("{at} must be true or false"));
            }
        }
        "array" => {
            let a = v.as_array().ok_or_else(|| format!("{at} must be an array"))?;
            if let Some(max) = schema.get("maxItems").and_then(Value::as_u64)
                && a.len() as u64 > max
            {
                return Err(format!("{at} has more than {max} items"));
            }
            if let Some(min) = schema.get("minItems").and_then(Value::as_u64)
                && (a.len() as u64) < min
            {
                return Err(format!("{at} needs at least {min} items"));
            }
            if let Some(items) = schema.get("items") {
                for (i, x) in a.iter().enumerate() {
                    validate_at(items, x, &format!("{at}[{i}]"), depth + 1)?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_is_consistent() {
        let r = registry();
        let mut names: Vec<&str> = r.iter().map(|t| t.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), r.len(), "unique names");
        for t in &r {
            assert!(t.name.len() <= 64 && t.name.bytes().all(|b| b.is_ascii_lowercase() || b == b'_'), "{}", t.name);
            assert_eq!(t.input_schema["type"], "object", "{}", t.name);
            assert_eq!(t.input_schema["additionalProperties"], false, "{}", t.name);
            validate(&t.input_schema, &json!({}))
                .or_else(|e| if e.contains("is required") { Ok(()) } else { Err(e) })
                .unwrap();
        }
        let admin: Vec<&str> = r.iter().filter(|t| t.admin_only).map(|t| t.name).collect();
        assert_eq!(admin, ["download_model", "optimize_model"]);
        assert!(r.iter().all(|t| !t.admin_only || !t.read_only), "admin tools change state");
    }

    #[test]
    fn schema_validation() {
        let t = find("hub_search").unwrap();
        validate(&t.input_schema, &json!({"query": "qwen", "limit": 3})).unwrap();
        for (bad, why) in [
            (json!({}), "required"),
            (json!({"query": 5}), "string"),
            (json!({"query": "x", "limit": 0}), ">="),
            (json!({"query": "x", "limit": 2.5}), "integer"),
            (json!({"query": "x", "source": "evil"}), "one of"),
            (json!({"query": "x", "url": "http://169.254.169.254"}), "not a known field"),
            (json!({"query": "x".repeat(201)}), "longer"),
            (json!([1]), "object"),
        ] {
            let e = validate(&t.input_schema, &bad).unwrap_err();
            assert!(e.contains(why), "{bad}: {e}");
        }
        let lic = find("license_check").unwrap();
        assert!(
            validate(&lic.input_schema, &json!({"models": [], "operation": "merge"})).unwrap_err().contains("at least")
        );
        assert!(
            validate(&lic.input_schema, &json!({"models": [1], "operation": "merge"})).unwrap_err().contains("[0]")
        );
    }

    #[test]
    fn calculator_and_time() {
        assert_eq!(calculate("2+2*3").unwrap()["value"], "8");
        let v = calculate("5 km in m").unwrap();
        assert_eq!(v["module"], "units", "{v}");
        assert!(calculate("1/0").is_err());
        assert!(calculate("tell me a joke").is_err());
        let t = current_time("Asia/Almaty").unwrap();
        assert!(t["datetime"].as_str().unwrap().contains("Asia/Almaty"), "{t}");
        assert!(current_time("Mars/Olympus").is_err());
        assert_eq!(enc("a b/ü"), "a%20b%2F%C3%BC");
        let big = json!({"x": "y".repeat(100)});
        assert_eq!(truncate_value(&big, 20)["truncated"], true);
        assert_eq!(truncate_value(&big, 1000), big);
    }
}

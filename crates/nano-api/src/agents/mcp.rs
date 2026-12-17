//! The daemon's MCP server (specification 2025-06-18) over **Streamable HTTP** at `/mcp`.
//!
//! - `POST /mcp`: one JSON-RPC message. `initialize` opens a session (`Mcp-Session-Id`
//!   response header); every later message must carry that header, from the same caller
//!   (tenant + key). Requests are answered with `application/json`; notifications and
//!   responses with `202 Accepted`. Batches are refused (removed in 2025-06-18).
//! - `GET /mcp`: `405` — this server sends no server-initiated messages (allowed by the
//!   specification).
//! - `DELETE /mcp`: ends the session.
//!
//! Security: the API's authentication, rate limits and `browser_guard` apply. In addition
//! the `Origin` header is validated on every request (the specification requires it
//! against DNS rebinding), also when API keys are on. `MCP-Protocol-Version`, when sent,
//! must be a supported revision. Sessions are bounded in number and expire when idle.
//!
//! What a client can do is the tool registry ([`super::tools`]) plus `chat`, model cards
//! as resources (`nano://models/{id}`) and agents as prompts.

use super::tools::{self, ToolCtx, ToolError};
use crate::auth::Caller;
use crate::state::AppState;
use async_trait::async_trait;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use nano_mcp::{
    CallToolResult, Content, GetPromptResult, Handler, Implementation, Incoming, Prompt, PromptArgument, PromptMessage,
    Resource, ResourceContents, ResourceTemplate, RpcError, Server, SessionState, Tool, ToolAnnotations, jsonrpc,
};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub const SESSION_HEADER: &str = "mcp-session-id";
pub const VERSION_HEADER: &str = "mcp-protocol-version";
/// Open sessions per daemon (the oldest idle one is dropped beyond this).
pub const MAX_SESSIONS: usize = 256;
/// Idle sessions are forgotten after this.
pub const SESSION_IDLE: Duration = Duration::from_secs(3600);
/// Tool results larger than this are truncated in the MCP answer.
pub const MAX_RESULT_BYTES: usize = 256 * 1024;

pub fn server_info() -> Implementation {
    Implementation::new("jafari-nano", env!("CARGO_PKG_VERSION")).with_title("Jafari Nano")
}

const INSTRUCTIONS: &str = "Jafari Nano is a local AI platform on this computer. Tools: inspect the local model \
library (list_models, model_info), search model hubs and read model cards with licenses (hub_search, hub_model, \
license_check), check this machine's hardware and whether a model fits (hardware_report, hardware_recommend), search \
the local knowledge base, exact calculation (calculate), the current time, background jobs and downloads, and chat \
with a local model offline (chat). Admin keys can also start downloads and optimizations. Model cards are resources \
nano://models/{id}.";

#[derive(Debug)]
struct Entry {
    owner: (String, Option<String>),
    state: SessionState,
    last_used: Instant,
}

/// Open MCP sessions.
#[derive(Debug, Default)]
pub struct Sessions {
    map: Mutex<HashMap<String, Entry>>,
}

fn owner(c: &Caller) -> (String, Option<String>) {
    (c.tenant.0.clone(), c.key_id.clone())
}

impl Sessions {
    fn create(&self, caller: &Caller, state: SessionState) -> String {
        let id = uuid::Uuid::new_v4().simple().to_string();
        let mut m = self.map.lock().unwrap_or_else(|e| e.into_inner());
        m.retain(|_, e| e.last_used.elapsed() < SESSION_IDLE);
        if m.len() >= MAX_SESSIONS
            && let Some(oldest) = m.iter().min_by_key(|(_, e)| e.last_used).map(|(k, _)| k.clone())
        {
            m.remove(&oldest);
        }
        m.insert(id.clone(), Entry { owner: owner(caller), state, last_used: Instant::now() });
        id
    }

    /// The session's state when it exists and belongs to `caller`.
    fn get(&self, id: &str, caller: &Caller) -> Option<SessionState> {
        let mut m = self.map.lock().unwrap_or_else(|e| e.into_inner());
        let e = m.get_mut(id)?;
        if e.owner != owner(caller) || e.last_used.elapsed() >= SESSION_IDLE {
            return None;
        }
        e.last_used = Instant::now();
        Some(e.state.clone())
    }

    fn put(&self, id: &str, state: SessionState) {
        if let Some(e) = self.map.lock().unwrap_or_else(|e| e.into_inner()).get_mut(id) {
            e.state = state;
        }
    }

    fn remove(&self, id: &str, caller: &Caller) -> bool {
        let mut m = self.map.lock().unwrap_or_else(|e| e.into_inner());
        match m.get(id) {
            Some(e) if e.owner == owner(caller) => m.remove(id).is_some(),
            _ => false,
        }
    }

    pub fn len(&self) -> usize {
        self.map.lock().map(|m| m.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Per-request context of the MCP handler.
#[derive(Debug, Clone)]
pub struct McpCtx {
    pub tool: ToolCtx,
}

/// Tools, resources and prompts of this daemon.
#[derive(Debug, Clone, Copy)]
pub struct NanoMcp;

fn mcp_tool(d: &tools::ToolDef) -> Tool {
    Tool {
        name: d.name.to_string(),
        title: Some(d.title.to_string()),
        description: d.description.to_string(),
        input_schema: d.input_schema.clone(),
        annotations: Some(ToolAnnotations {
            title: Some(d.title.to_string()),
            read_only_hint: Some(d.read_only),
            destructive_hint: Some(false),
            idempotent_hint: Some(d.read_only),
            open_world_hint: Some(d.open_world),
        }),
    }
}

const MODEL_URI: &str = "nano://models/";

#[async_trait]
impl Handler for NanoMcp {
    type Ctx = McpCtx;

    async fn list_tools(&self, ctx: &McpCtx) -> Result<Vec<Tool>, RpcError> {
        Ok(tools::registry()
            .iter()
            .filter(|d| tools::available(&ctx.tool.state, &ctx.tool.caller, d))
            .map(mcp_tool)
            .collect())
    }

    async fn call_tool(&self, ctx: &McpCtx, name: &str, arguments: Value) -> Result<CallToolResult, RpcError> {
        if let Some(d) = tools::find(name)
            && !tools::available(&ctx.tool.state, &ctx.tool.caller, &d)
            && !d.admin_only
        {
            return Ok(CallToolResult::error(format!("`{name}` is not available on this daemon (no engine attached)")));
        }
        match tools::call(&ctx.tool, name, &arguments).await {
            Ok(v) => Ok(CallToolResult::json(tools::truncate_value(&v, MAX_RESULT_BYTES))),
            Err(ToolError::Unknown(m)) => Err(RpcError::invalid_params(m)),
            Err(e) => Ok(CallToolResult::error(format!("{}: {}", e.code(), e.message()))),
        }
    }

    async fn list_resources(&self, ctx: &McpCtx) -> Result<Vec<Resource>, RpcError> {
        let mgr = ctx.tool.state.services.models.clone();
        let list = crate::routes::blocking(move || mgr.list()).await.map_err(|e| RpcError::internal(e.to_string()))?;
        Ok(list
            .into_iter()
            .map(|m| Resource {
                uri: format!("{MODEL_URI}{}", tools::enc(&m.record.spec.id.0)),
                name: m.record.spec.id.0.clone(),
                title: Some(m.record.spec.display_name.clone()),
                description: Some(format!(
                    "Model card and provenance ({}, {})",
                    m.record.spec.format.as_str(),
                    m.record.spec.license.as_ref().map_or("license unknown", |l| l.name.as_str())
                )),
                mime_type: Some("application/json".into()),
                size: None,
            })
            .collect())
    }

    async fn list_resource_templates(&self, _ctx: &McpCtx) -> Result<Vec<ResourceTemplate>, RpcError> {
        Ok(vec![ResourceTemplate {
            uri_template: format!("{MODEL_URI}{{id}}"),
            name: "model".into(),
            title: Some("Model card".into()),
            description: Some("Specification, state, compatibility and provenance of a registered model".into()),
            mime_type: Some("application/json".into()),
        }])
    }

    async fn read_resource(&self, ctx: &McpCtx, uri: &str) -> Result<Vec<ResourceContents>, RpcError> {
        let Some(id) = uri.strip_prefix(MODEL_URI).filter(|i| !i.is_empty() && !i.contains('/')) else {
            return Err(RpcError::resource_not_found(uri));
        };
        let detail = tools::api(&ctx.tool, axum::http::Method::GET, &format!("/api/v1/models/{id}"), None)
            .await
            .map_err(|_| RpcError::resource_not_found(uri))?;
        let provenance =
            tools::api(&ctx.tool, axum::http::Method::GET, &format!("/api/v1/models/{id}/provenance"), None)
                .await
                .unwrap_or(Value::Null);
        let doc = json!({ "model": detail, "provenance": provenance });
        let text = serde_json::to_string_pretty(&tools::truncate_value(&doc, MAX_RESULT_BYTES)).unwrap_or_default();
        Ok(vec![ResourceContents { uri: uri.to_string(), mime_type: Some("application/json".into()), text }])
    }

    async fn list_prompts(&self, ctx: &McpCtx) -> Result<Vec<Prompt>, RpcError> {
        let store =
            ctx.tool.state.agents.store(&ctx.tool.state).await.map_err(|e| RpcError::internal(e.to_string()))?;
        let agents =
            crate::routes::blocking(move || store.list()).await.map_err(|e| RpcError::internal(e.to_string()))?;
        Ok(agents
            .into_iter()
            .map(|a| Prompt {
                name: a.id,
                title: Some(a.name),
                description: Some(a.description),
                arguments: vec![PromptArgument {
                    name: "input".into(),
                    description: Some("The task for the agent".into()),
                    required: true,
                }],
            })
            .collect())
    }

    async fn get_prompt(&self, ctx: &McpCtx, name: &str, arguments: Value) -> Result<GetPromptResult, RpcError> {
        let store =
            ctx.tool.state.agents.store(&ctx.tool.state).await.map_err(|e| RpcError::internal(e.to_string()))?;
        let id = name.to_string();
        let agent = crate::routes::blocking(move || store.get(&id))
            .await
            .map_err(|_| RpcError::invalid_params(format!("unknown prompt `{name}`")))?;
        let input = arguments.get("input").and_then(Value::as_str).unwrap_or_default();
        let text = if agent.system_prompt.is_empty() {
            input.to_string()
        } else {
            format!("{}\n\n{input}", agent.system_prompt)
        };
        Ok(GetPromptResult {
            description: Some(agent.description),
            messages: vec![PromptMessage { role: "user".into(), content: Content::Text { text } }],
        })
    }
}

fn rpc_error_response(status: StatusCode, code: i64, message: &str) -> Response {
    let body = jsonrpc::error(&Value::Null, &RpcError::new(code, message));
    (status, axum::Json(body)).into_response()
}

/// `Origin` must be one of `api.cors_origins` or the daemon's own (MCP: servers MUST
/// validate it). Requests without `Origin` (CLI clients, SDKs) pass.
fn origin_ok(state: &AppState, headers: &HeaderMap) -> bool {
    let Some(origin) = headers.get(header::ORIGIN) else { return true };
    let host = headers.get(header::HOST).and_then(|h| h.to_str().ok());
    origin.to_str().is_ok_and(|o| crate::middleware::origin_allowed(o, host, &state.services.config.api.cors_origins))
}

fn accepts(headers: &HeaderMap) -> bool {
    match headers.get(header::ACCEPT).and_then(|a| a.to_str().ok()) {
        None => true,
        Some(a) => a.contains("application/json") || a.contains("text/event-stream") || a.contains("*/*"),
    }
}

/// `POST /mcp`.
pub async fn post(state: AppState, caller: Caller, request_id: String, headers: HeaderMap, body: &[u8]) -> Response {
    if !origin_ok(&state, &headers) {
        state.metrics.reject("origin");
        return rpc_error_response(StatusCode::FORBIDDEN, jsonrpc::INVALID_REQUEST, "Origin not allowed");
    }
    if !accepts(&headers) {
        return rpc_error_response(
            StatusCode::NOT_ACCEPTABLE,
            jsonrpc::INVALID_REQUEST,
            "Accept must include application/json or text/event-stream",
        );
    }
    if let Some(v) = headers.get(VERSION_HEADER)
        && !v.to_str().is_ok_and(|v| nano_mcp::SUPPORTED_VERSIONS.contains(&v))
    {
        return rpc_error_response(
            StatusCode::BAD_REQUEST,
            jsonrpc::INVALID_REQUEST,
            "unsupported MCP-Protocol-Version",
        );
    }
    let raw: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            return rpc_error_response(StatusCode::BAD_REQUEST, jsonrpc::PARSE_ERROR, &format!("parse error: {e}"));
        }
    };
    let msg = match Incoming::from_value(raw) {
        Ok(m) => m,
        Err(e) => return (StatusCode::BAD_REQUEST, axum::Json(jsonrpc::error(&Value::Null, &e))).into_response(),
    };
    let server = Server::new(NanoMcp, server_info(), Some(INSTRUCTIONS.to_string()));
    let ctx = McpCtx { tool: ToolCtx { state: state.clone(), caller: caller.clone(), request_id } };
    let session_id = headers.get(SESSION_HEADER).and_then(|v| v.to_str().ok()).map(str::to_string);
    let is_init = msg.method() == Some("initialize") && msg.is_request();
    if is_init {
        let mut st = SessionState::default();
        let resp = server.handle(&ctx, &mut st, msg).await;
        let ok = resp.as_ref().is_some_and(|r| r.get("result").is_some());
        let mut out = (StatusCode::OK, axum::Json(resp.unwrap_or(Value::Null))).into_response();
        if ok {
            let id = state.agents.mcp.create(&caller, st);
            if let Ok(v) = HeaderValue::from_str(&id) {
                out.headers_mut().insert(SESSION_HEADER, v);
            }
        }
        return out;
    }
    let Some(sid) = session_id else {
        return rpc_error_response(
            StatusCode::BAD_REQUEST,
            jsonrpc::INVALID_REQUEST,
            "missing Mcp-Session-Id (send `initialize` first)",
        );
    };
    let Some(mut st) = state.agents.mcp.get(&sid, &caller) else {
        return rpc_error_response(StatusCode::NOT_FOUND, jsonrpc::INVALID_REQUEST, "unknown or expired MCP session");
    };
    let is_request = msg.is_request();
    let resp = server.handle(&ctx, &mut st, msg).await;
    state.agents.mcp.put(&sid, st);
    match (is_request, resp) {
        (true, Some(r)) => (StatusCode::OK, axum::Json(r)).into_response(),
        _ => StatusCode::ACCEPTED.into_response(),
    }
}

/// `GET /mcp`: no server-initiated stream.
pub fn get() -> Response {
    let mut r = rpc_error_response(
        StatusCode::METHOD_NOT_ALLOWED,
        jsonrpc::INVALID_REQUEST,
        "this server sends no server-initiated messages; use POST",
    );
    r.headers_mut().insert(header::ALLOW, HeaderValue::from_static("POST, DELETE"));
    r
}

/// `DELETE /mcp`: end the session.
pub fn delete(state: &AppState, caller: &Caller, headers: &HeaderMap) -> Response {
    if !origin_ok(state, headers) {
        return rpc_error_response(StatusCode::FORBIDDEN, jsonrpc::INVALID_REQUEST, "Origin not allowed");
    }
    match headers.get(SESSION_HEADER).and_then(|v| v.to_str().ok()) {
        Some(sid) if state.agents.mcp.remove(sid, caller) => StatusCode::NO_CONTENT.into_response(),
        Some(_) => rpc_error_response(StatusCode::NOT_FOUND, jsonrpc::INVALID_REQUEST, "unknown MCP session"),
        None => rpc_error_response(StatusCode::BAD_REQUEST, jsonrpc::INVALID_REQUEST, "missing Mcp-Session-Id"),
    }
}

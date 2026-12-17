//! Agents, tools and MCP routes (ТЗ-3 §23):
//!
//! - `GET /api/v1/tools` — the tool registry with `admin_only` / `available` per caller;
//! - `GET|POST /api/v1/agents`, `GET|PUT|DELETE /api/v1/agents/{id}` — agents (changes
//!   need an admin key);
//! - `POST /api/v1/agents/{id}/runs` — run an agent (SSE stream of steps, or JSON with
//!   `stream: false`), `GET .../runs`, `GET .../runs/{run}`, `POST .../runs/{run}/cancel`;
//! - `GET /api/v1/mcp` — connection info for the UI; `POST|GET|DELETE /mcp` — MCP over
//!   Streamable HTTP (see `agents::mcp`).

use super::admin::require_admin;
use super::{blocking, caller_of};
use crate::agents::runner::{self, RunRequest, RunSpec};
use crate::agents::store::{Agent, Run, RunStatus};
use crate::agents::{self, tools};
use crate::auth::Caller;
use crate::error::{ApiError, ApiJson, ApiResult, RequestIdExt};
use crate::middleware::PermitSlot;
use crate::state::AppState;
use axum::Extension;
use axum::body::Bytes;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures_util::stream;
use nano_core::{CancellationToken, ModelId, NanoError};
use serde::Deserialize;
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};

pub const RUN_ID_HEADER: &str = "x-nano-run-id";

fn request_id(rid: Option<Extension<RequestIdExt>>) -> String {
    rid.map(|r| r.0.0).unwrap_or_else(|| nano_core::RequestId::random().0)
}

// --------------------------------------------------------------------------- tools

pub async fn tools_list(State(s): State<AppState>, caller: Option<Extension<Caller>>) -> axum::Json<Value> {
    let caller = caller_of(caller);
    let tools: Vec<Value> = tools::registry()
        .iter()
        .map(|t| {
            json!({
                "name": t.name, "title": t.title, "description": t.description, "input_schema": t.input_schema,
                "admin_only": t.admin_only, "read_only": t.read_only, "mcp_only": t.mcp_only,
                "available": tools::available(&s, &caller, t),
            })
        })
        .collect();
    axum::Json(json!({ "tools": tools }))
}

// -------------------------------------------------------------------------- agents

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentBody {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    /// `null` = the daemon picks; absent (on PUT) = unchanged.
    #[serde(default, deserialize_with = "double_option")]
    pub model: Option<Option<String>>,
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub tools: Option<Vec<String>>,
    #[serde(default)]
    pub max_steps: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f32>,
}

/// `field: null` → `Some(None)`, absent → `None`.
fn double_option<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<Option<String>>, D::Error> {
    Option::<String>::deserialize(d).map(Some)
}

impl AgentBody {
    fn apply(self, a: &mut Agent) {
        if let Some(v) = self.name {
            a.name = v.trim().to_string();
        }
        if let Some(v) = self.description {
            a.description = v;
        }
        if let Some(v) = self.model {
            a.model = v.filter(|m| !m.is_empty() && m != "auto");
        }
        if let Some(v) = self.system_prompt {
            a.system_prompt = v;
        }
        if let Some(mut v) = self.tools {
            v.dedup();
            a.tools = v;
        }
        if let Some(v) = self.max_steps {
            a.max_steps = v;
        }
        if let Some(v) = self.temperature {
            a.temperature = v;
        }
    }
}

pub async fn agents_list(State(s): State<AppState>) -> ApiResult<axum::Json<Value>> {
    let store = s.agents.store(&s).await?;
    let list = blocking(move || store.list()).await?;
    Ok(axum::Json(json!({ "agents": list })))
}

pub async fn agents_get(State(s): State<AppState>, Path(id): Path<String>) -> ApiResult<axum::Json<Agent>> {
    let store = s.agents.store(&s).await?;
    Ok(axum::Json(blocking(move || store.get(&id)).await?))
}

pub async fn agents_create(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    ApiJson(b): ApiJson<AgentBody>,
) -> ApiResult<Response> {
    require_admin(caller)?;
    let name = b.name.clone().unwrap_or_default();
    let store = s.agents.store(&s).await?;
    let id = match b.id.clone() {
        Some(id) => id,
        None => {
            let base = agents::slug(&name);
            let st = store.clone();
            let b2 = base.clone();
            let taken = blocking(move || Ok(st.get(&b2).is_ok())).await?;
            if taken { format!("{base}-{}", &uuid::Uuid::new_v4().simple().to_string()[..6]) } else { base }
        }
    };
    let now = agents::now();
    let mut a = Agent {
        id,
        name: String::new(),
        description: String::new(),
        model: None,
        system_prompt: String::new(),
        tools: Vec::new(),
        max_steps: 6,
        temperature: 0.2,
        preset: false,
        created_at: now,
        updated_at: now,
    };
    b.apply(&mut a);
    agents::check_agent(&a)?;
    check_model(&s, a.model.as_deref())?;
    let a2 = a.clone();
    blocking(move || store.insert(&a2)).await?;
    Ok((StatusCode::CREATED, axum::Json(a)).into_response())
}

fn check_model(s: &AppState, model: Option<&str>) -> ApiResult<()> {
    if let Some(m) = model {
        s.services.models.registry().get(&ModelId::new(m))?;
    }
    Ok(())
}

pub async fn agents_update(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    Path(id): Path<String>,
    ApiJson(b): ApiJson<AgentBody>,
) -> ApiResult<axum::Json<Agent>> {
    require_admin(caller)?;
    if b.id.as_ref().is_some_and(|i| i != &id) {
        return Err(ApiError::invalid("`id` cannot be changed"));
    }
    let store = s.agents.store(&s).await?;
    let st = store.clone();
    let mut a = blocking(move || st.get(&id)).await?;
    b.apply(&mut a);
    a.updated_at = agents::now().max(a.updated_at);
    agents::check_agent(&a)?;
    check_model(&s, a.model.as_deref())?;
    let a2 = a.clone();
    blocking(move || store.update(&a2)).await?;
    Ok(axum::Json(a))
}

pub async fn agents_delete(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    Path(id): Path<String>,
) -> ApiResult<axum::Json<Value>> {
    require_admin(caller)?;
    let store = s.agents.store(&s).await?;
    let id2 = id.clone();
    blocking(move || store.delete(&id2)).await?;
    Ok(axum::Json(json!({ "deleted": id })))
}

// ---------------------------------------------------------------------------- runs

fn visible(run: &Run, caller: &Caller) -> bool {
    caller.admin || run.tenant == caller.tenant.0
}

pub async fn runs_create(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    rid: Option<Extension<RequestIdExt>>,
    permit: Option<Extension<PermitSlot>>,
    Path(id): Path<String>,
    ApiJson(req): ApiJson<RunRequest>,
) -> ApiResult<Response> {
    let caller = caller_of(caller);
    req.check()?;
    if s.shutdown.is_cancelled() {
        return Err(NanoError::NotReady("shutting down".into()).into());
    }
    let store = s.agents.store(&s).await?;
    let st = store.clone();
    let agent = blocking(move || st.get(&id)).await?;
    let model = match &agent.model {
        Some(m) => ModelId::new(m.clone()),
        None => agents::pick_chat_model(&s).await?.ok_or_else(|| {
            NanoError::NotReady("no chat model is registered: add one (Model Hub) or set the agent's model".into())
        })?,
    };
    s.services.models.registry().get(&model)?;
    let run_id = format!("run-{}", &uuid::Uuid::new_v4().simple().to_string()[..16]);
    let run = Arc::new(Mutex::new(Run {
        id: run_id.clone(),
        agent_id: agent.id.clone(),
        tenant: caller.tenant.0.clone(),
        model: Some(model.0.clone()),
        status: RunStatus::Running,
        input: req.input.clone(),
        output: None,
        error: None,
        events: Vec::new(),
        steps: 0,
        started_at: agents::now(),
        finished_at: None,
    }));
    let cancel = CancellationToken::new();
    let guard = s.requests.register(&run_id, caller.tenant.clone(), "agent_run", cancel.clone())?;
    {
        let snapshot = run.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let st = store.clone();
        blocking(move || st.save_run(&snapshot)).await?;
    }
    s.agents.add_live(run.clone());
    let stream_mode = req.stream;
    let spec =
        RunSpec { state: s.clone(), caller, agent, model, request: req, run: run.clone(), request_id: request_id(rid) };
    let (tx, rx) = tokio::sync::mpsc::channel::<Value>(256);
    let token = guard.token().clone();
    let s2 = s.clone();
    let task = tokio::spawn(async move {
        runner::execute(spec, stream_mode.then_some(tx), token).await;
        let snapshot = run.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let id = snapshot.id.clone();
        if let Err(e) = blocking(move || store.save_run(&snapshot)).await {
            tracing::warn!(run = %id, "cannot store the agent run: {e}");
        }
        s2.agents.remove_live(&id);
        run
    });
    if !stream_mode {
        let run = task.await.map_err(|e| NanoError::Internal(format!("agent run failed: {e}")))?;
        drop(guard);
        let r = run.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let mut resp = axum::Json(run_view(&r)).into_response();
        if let Ok(v) = HeaderValue::from_str(&r.id) {
            resp.headers_mut().insert(RUN_ID_HEADER, v);
        }
        return Ok(resp);
    }
    let permit = permit.and_then(|p| p.0.take());
    let mut resp = event_stream(rx, guard, permit, s.options.sse_keep_alive).into_response();
    if let Ok(v) = HeaderValue::from_str(&run_id) {
        resp.headers_mut().insert(RUN_ID_HEADER, v);
    }
    Ok(resp)
}

/// SSE of run events, then `[DONE]`. Holds the run's in-flight guard: a client that goes
/// away cancels the run.
fn event_stream(
    rx: tokio::sync::mpsc::Receiver<Value>,
    guard: crate::state::InFlightGuard,
    permit: Option<tokio::sync::OwnedSemaphorePermit>,
    keep_alive: std::time::Duration,
) -> Sse<impl futures_util::Stream<Item = Result<Event, std::convert::Infallible>>> {
    struct St {
        rx: tokio::sync::mpsc::Receiver<Value>,
        done: bool,
        _guard: crate::state::InFlightGuard,
        _permit: Option<tokio::sync::OwnedSemaphorePermit>,
    }
    let st = St { rx, done: false, _guard: guard, _permit: permit };
    let s = stream::unfold(st, |mut st| async move {
        if st.done {
            return None;
        }
        match st.rx.recv().await {
            Some(v) => Some((Ok(Event::default().data(v.to_string())), st)),
            None => {
                st.done = true;
                Some((Ok(Event::default().data("[DONE]")), st))
            }
        }
    });
    Sse::new(s).keep_alive(KeepAlive::new().interval(keep_alive))
}

fn run_view(r: &Run) -> Value {
    let mut v = r.summary();
    v["input"] = json!(r.input);
    v["output"] = json!(r.output);
    v["error"] = json!(r.error);
    v["events"] = json!(r.events);
    v
}

pub async fn runs_list(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    Path(id): Path<String>,
) -> ApiResult<axum::Json<Value>> {
    let caller = caller_of(caller);
    let store = s.agents.store(&s).await?;
    let (st, id2) = (store.clone(), id.clone());
    blocking(move || st.get(&id2)).await?;
    let tenant = (!caller.admin).then(|| caller.tenant.0.clone());
    let id2 = id.clone();
    let mut runs = blocking(move || store.runs(&id2, tenant.as_deref(), 50)).await?;
    // Live runs carry their current step count.
    for live in s.agents.live_runs_of(&id) {
        if let Some(r) = runs.iter_mut().find(|r| r.id == live.id) {
            *r = live;
        }
    }
    let list: Vec<Value> = runs.iter().filter(|r| visible(r, &caller)).map(Run::summary).collect();
    Ok(axum::Json(json!({ "runs": list })))
}

pub async fn run_get(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    Path((id, run)): Path<(String, String)>,
) -> ApiResult<axum::Json<Value>> {
    let caller = caller_of(caller);
    let r = match s.agents.live_run(&run).filter(|r| r.agent_id == id) {
        Some(r) => r,
        None => {
            let store = s.agents.store(&s).await?;
            blocking(move || store.run(&id, &run)).await?
        }
    };
    if !visible(&r, &caller) {
        return Err(NanoError::NotFound { kind: "run", id: r.id }.into());
    }
    Ok(axum::Json(run_view(&r)))
}

pub async fn run_cancel(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    Path((id, run)): Path<(String, String)>,
) -> ApiResult<axum::Json<Value>> {
    let caller = caller_of(caller);
    let live = s.agents.live_run(&run).filter(|r| r.agent_id == id && visible(r, &caller));
    let cancelled = match live {
        Some(r) => s.requests.cancel(&run, &nano_core::TenantId::new(r.tenant)),
        None => false,
    };
    Ok(axum::Json(json!({ "cancelled": cancelled })))
}

// ----------------------------------------------------------------------------- MCP

pub async fn mcp_info(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    headers: HeaderMap,
) -> axum::Json<Value> {
    let caller = caller_of(caller);
    let api = &s.services.config.api;
    let host = headers
        .get(header::HOST)
        .and_then(|h| h.to_str().ok())
        .map(str::to_string)
        .unwrap_or_else(|| format!("{}:{}", api.bind, api.port));
    let tools: Vec<Value> = tools::registry()
        .iter()
        .filter(|t| tools::available(&s, &caller, t) || t.admin_only)
        .map(|t| json!({ "name": t.name, "title": t.title, "description": t.description, "admin_only": t.admin_only }))
        .collect();
    axum::Json(json!({
        "enabled": true,
        "protocol_version": nano_mcp::PROTOCOL_VERSION,
        "server_name": "jafari-nano",
        "server_version": env!("CARGO_PKG_VERSION"),
        "http_url": format!("http://{host}/mcp"),
        "stdio": { "command": "jafari-nano", "args": ["mcp"] },
        "auth_required": s.require_auth,
        "tools": tools,
        "resources": ["nano://models/{id}"],
        "sessions": s.agents.mcp.len(),
    }))
}

pub async fn mcp_post(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    rid: Option<Extension<RequestIdExt>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let caller = caller_of(caller);
    agents::mcp::post(s, caller, request_id(rid), headers, &body).await
}

pub async fn mcp_get() -> Response {
    agents::mcp::get()
}

pub async fn mcp_delete(State(s): State<AppState>, caller: Option<Extension<Caller>>, headers: HeaderMap) -> Response {
    agents::mcp::delete(&s, &caller_of(caller), &headers)
}

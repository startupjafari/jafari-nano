//! Session memory: `/api/v1/memory/sessions`, `/api/v1/memory/facts`, `/api/v1/memory/clear`.
//!
//! Everything is scoped to the caller's tenant (API key → tenant; local access → `local`):
//! a key never sees or deletes another tenant's sessions or facts. Sessions are written by
//! chat requests that pass `nano.session_id` (the engine stores the turns).

use super::{blocking, caller_of};
use crate::auth::Caller;
use crate::error::{ApiError, ApiResult};
use crate::state::AppState;
use axum::Extension;
use axum::extract::{Path, State};
use nano_core::{NanoError, SessionId};
use nano_memory::memory::{ClearReport, Fact, SessionInfo, StoredMessage, Summary};
use serde::Serialize;

fn session_id(id: &str) -> ApiResult<SessionId> {
    if id.is_empty() || id.len() > 128 {
        return Err(ApiError::invalid("session id must be 1-128 characters"));
    }
    Ok(SessionId::new(id))
}

#[derive(Debug, Serialize)]
pub struct Sessions {
    pub tenant: String,
    pub sessions: Vec<SessionInfo>,
}

pub async fn sessions(State(s): State<AppState>, caller: Option<Extension<Caller>>) -> ApiResult<axum::Json<Sessions>> {
    let tenant = caller_of(caller).tenant;
    let mem = s.services.memory().await?;
    let t = tenant.clone();
    let sessions = blocking(move || mem.list_sessions(&t)).await?;
    Ok(axum::Json(Sessions { tenant: tenant.0, sessions }))
}

#[derive(Debug, Serialize)]
pub struct SessionDetail {
    pub info: SessionInfo,
    pub summary: Option<Summary>,
    pub messages: Vec<StoredMessage>,
}

pub async fn session(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    Path(id): Path<String>,
) -> ApiResult<axum::Json<SessionDetail>> {
    let tenant = caller_of(caller).tenant;
    let sid = session_id(&id)?;
    let mem = s.services.memory().await?;
    let detail = blocking(move || {
        let info = mem
            .list_sessions(&tenant)?
            .into_iter()
            .find(|i| i.session == sid)
            .ok_or_else(|| NanoError::NotFound { kind: "session", id: sid.0.clone() })?;
        Ok(SessionDetail { summary: mem.summary(&tenant, &sid)?, messages: mem.messages(&tenant, &sid)?, info })
    })
    .await?;
    Ok(axum::Json(detail))
}

pub async fn delete_session(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    Path(id): Path<String>,
) -> ApiResult<axum::Json<ClearReport>> {
    let tenant = caller_of(caller).tenant;
    let sid = session_id(&id)?;
    let mem = s.services.memory().await?;
    let report = blocking(move || {
        let r = mem.clear(&tenant, Some(&sid))?;
        if r.sessions == 0 && r.messages == 0 {
            return Err(NanoError::NotFound { kind: "session", id: sid.0.clone() });
        }
        Ok(r)
    })
    .await?;
    Ok(axum::Json(report))
}

#[derive(Debug, Serialize)]
pub struct Facts {
    pub tenant: String,
    pub facts: Vec<Fact>,
}

pub async fn facts(State(s): State<AppState>, caller: Option<Extension<Caller>>) -> ApiResult<axum::Json<Facts>> {
    let tenant = caller_of(caller).tenant;
    let mem = s.services.memory().await?;
    let t = tenant.clone();
    let facts = blocking(move || mem.facts(&t)).await?;
    Ok(axum::Json(Facts { tenant: tenant.0, facts }))
}

pub async fn delete_fact(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    Path(id): Path<String>,
) -> ApiResult<axum::Json<serde_json::Value>> {
    let tenant = caller_of(caller).tenant;
    let fid: i64 = id.parse().map_err(|_| ApiError::invalid("fact id must be an integer"))?;
    let mem = s.services.memory().await?;
    let deleted = blocking(move || mem.forget_fact(&tenant, fid)).await?;
    if !deleted {
        return Err(ApiError::new(NanoError::NotFound { kind: "fact", id }));
    }
    Ok(axum::Json(serde_json::json!({ "id": fid, "deleted": true })))
}

/// Delete every session, message, fact and knowledge reference of the caller's tenant.
pub async fn clear(State(s): State<AppState>, caller: Option<Extension<Caller>>) -> ApiResult<axum::Json<ClearReport>> {
    let tenant = caller_of(caller).tenant;
    let mem = s.services.memory().await?;
    Ok(axum::Json(blocking(move || mem.clear(&tenant, None)).await?))
}

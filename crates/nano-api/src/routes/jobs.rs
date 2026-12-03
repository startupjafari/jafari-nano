//! `/api/v1/jobs[...]` and `POST /api/v1/requests/{id}/cancel`.

use super::caller_of;
use crate::auth::Caller;
use crate::error::{ApiError, ApiQuery, ApiResult};
use crate::jobs::{JobInfo, JobState};
use crate::state::AppState;
use axum::Extension;
use axum::extract::{Path, State};
use nano_core::{JobId, NanoError, TenantId};
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize)]
pub struct JobsQuery {
    pub state: Option<JobState>,
    #[serde(default = "default_limit")]
    pub limit: usize,
}

fn default_limit() -> usize {
    50
}

#[derive(Debug, Serialize)]
pub struct JobList {
    pub jobs: Vec<JobInfo>,
}

/// A caller sees its own jobs; local (unauthenticated) access sees the `local` tenant's.
fn visible(job: &JobInfo, tenant: &TenantId) -> bool {
    job.tenant.as_ref().is_none_or(|t| t == tenant)
}

pub async fn list(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    ApiQuery(q): ApiQuery<JobsQuery>,
) -> axum::Json<JobList> {
    let tenant = caller_of(caller).tenant;
    let jobs =
        s.jobs.list(q.state, usize::MAX).into_iter().filter(|j| visible(j, &tenant)).take(q.limit.clamp(1, 1000));
    axum::Json(JobList { jobs: jobs.collect() })
}

fn not_found(id: &str) -> ApiError {
    ApiError::new(NanoError::NotFound { kind: "job", id: id.to_string() })
}

pub async fn get(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    Path(id): Path<String>,
) -> ApiResult<axum::Json<JobInfo>> {
    let tenant = caller_of(caller).tenant;
    let job = s.jobs.get(&JobId::new(id.clone())).filter(|j| visible(j, &tenant)).ok_or_else(|| not_found(&id))?;
    Ok(axum::Json(job))
}

pub async fn cancel(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    Path(id): Path<String>,
) -> ApiResult<axum::Json<JobInfo>> {
    let tenant = caller_of(caller).tenant;
    let jid = JobId::new(id.clone());
    s.jobs.get(&jid).filter(|j| visible(j, &tenant)).ok_or_else(|| not_found(&id))?;
    Ok(axum::Json(s.jobs.cancel(&jid).ok_or_else(|| not_found(&id))?))
}

#[derive(Debug, Serialize)]
pub struct CancelledRequest {
    pub id: String,
    pub cancelled: bool,
}

/// Cancel an in-flight chat/completion by its request id (`X-Request-Id`). Its stream
/// ends with a `cancelled` error event; a non-streaming call answers 499.
pub async fn cancel_request(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    Path(id): Path<String>,
) -> ApiResult<axum::Json<CancelledRequest>> {
    let tenant = caller_of(caller).tenant;
    if s.requests.cancel(&id, &tenant) {
        Ok(axum::Json(CancelledRequest { id, cancelled: true }))
    } else {
        Err(ApiError::new(NanoError::NotFound { kind: "in-flight request", id }))
    }
}

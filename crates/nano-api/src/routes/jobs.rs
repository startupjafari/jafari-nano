//! `/api/v1/jobs[...]` (with the SSE routes `/api/v1/jobs/events` and
//! `/api/v1/jobs/{id}/events`) and `POST /api/v1/requests/{id}/cancel`.

use super::caller_of;
use crate::auth::Caller;
use crate::error::{ApiError, ApiQuery, ApiResult};
use crate::jobs::{JobEvent, JobEventKind, JobInfo, JobState, Jobs, LogLine};
use crate::state::AppState;
use crate::streams::{ClientKey, StreamPermit};
use axum::Extension;
use axum::extract::{Path, State};
use axum::http::HeaderMap;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use nano_core::{JobId, NanoError, TenantId};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::convert::Infallible;
use tokio::sync::broadcast;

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

// ------------------------------------------------------------------ events (SSE)

/// Jobs listed in the snapshot of `GET /api/v1/jobs/events`.
pub const EVENTS_SNAPSHOT_JOBS: usize = 100;
/// Events read from the channel at once and coalesced (progress of a job: last wins).
const EVENTS_BATCH: usize = 256;

/// The `Last-Event-ID` a reconnecting client sends (the SSE `id` of the last event it
/// saw). Ignored when it is newer than anything this daemon published (an id from an
/// earlier daemon run: sequence numbers restart at 0).
fn last_event_id(headers: &HeaderMap, jobs: &Jobs) -> Option<u64> {
    let id: u64 = headers.get("last-event-id")?.to_str().ok()?.trim().parse().ok()?;
    (id <= jobs.last_seq()).then_some(id)
}

/// The client a stream is counted against (set by the auth middleware; `local` without it).
fn client_key(ext: Option<Extension<ClientKey>>) -> String {
    ext.map(|e| e.0.0).unwrap_or_else(|| "local".to_string())
}

fn frame(name: &str, id: Option<u64>, payload: &serde_json::Value) -> Event {
    let ev = Event::default().event(name).data(payload.to_string());
    match id {
        Some(i) => ev.id(i.to_string()),
        None => ev,
    }
}

fn log_frame(job: &JobId, l: &LogLine) -> Event {
    // No `id`: replayed lines are older than the snapshot whose id the client keeps.
    frame("log", None, &serde_json::json!({ "type": "log", "id": job, "seq": l.seq, "ts": l.ts, "line": l.line }))
}

#[derive(Debug, Clone)]
enum Scope {
    One(JobId),
    All,
}

struct JobStream {
    jobs: Jobs,
    rx: broadcast::Receiver<JobEvent>,
    scope: Scope,
    tenant: TenantId,
    /// Events with `seq <= base` are already reflected in the last snapshot sent.
    base: u64,
    /// `seq` of the last event delivered (for log replay after a lag).
    last: u64,
    pending: VecDeque<Event>,
    /// The followed job reached its final state (one-job streams end after it).
    finished: bool,
    _permit: StreamPermit,
}

impl JobStream {
    fn wants(&self, ev: &JobEvent) -> bool {
        if ev.seq <= self.base {
            return false;
        }
        match &self.scope {
            Scope::One(id) => &ev.job == id,
            Scope::All => ev.tenant.as_ref().is_none_or(|t| t == &self.tenant),
        }
    }

    /// Queue a snapshot (and the kept status lines newer than `after`). `false` when the
    /// followed job is gone (evicted).
    fn snapshot(&mut self, after: Option<u64>) -> bool {
        match self.scope.clone() {
            Scope::One(id) => {
                let Some(s) = self.jobs.snapshot(&id, after) else { return false };
                self.base = s.seq;
                self.last = s.seq;
                self.pending.push_back(frame(
                    "snapshot",
                    Some(s.seq),
                    &serde_json::json!({ "type": "snapshot", "job": s.info }),
                ));
                for l in &s.log {
                    self.pending.push_back(log_frame(&id, l));
                }
                if s.info.state.is_final() {
                    self.finished = true;
                    self.pending.push_back(frame(
                        "done",
                        Some(s.seq),
                        &serde_json::json!({ "type": "done", "job": s.info }),
                    ));
                }
            }
            Scope::All => {
                let tenant = self.tenant.clone();
                let (list, log, seq) = self.jobs.list_snapshot(|j| visible(j, &tenant), EVENTS_SNAPSHOT_JOBS, after);
                self.base = seq;
                self.last = seq;
                self.pending.push_back(frame(
                    "snapshot",
                    Some(seq),
                    &serde_json::json!({ "type": "snapshot", "jobs": list }),
                ));
                for (id, l) in &log {
                    self.pending.push_back(log_frame(id, l));
                }
            }
        }
        true
    }

    /// Queue a batch of live events: progress of one job is coalesced (the last one wins),
    /// everything else keeps its order.
    fn push_batch(&mut self, batch: Vec<JobEvent>) {
        let mut keep = vec![true; batch.len()];
        let mut seen: std::collections::HashSet<&JobId> = Default::default();
        for (i, ev) in batch.iter().enumerate().rev() {
            if matches!(ev.kind, JobEventKind::Progress(_)) && !seen.insert(&ev.job) {
                keep[i] = false;
            }
        }
        for (ev, k) in batch.iter().zip(keep) {
            self.last = self.last.max(ev.seq);
            if !k {
                continue;
            }
            self.pending.push_back(frame(ev.name(), Some(ev.seq), &ev.payload()));
            if matches!(ev.kind, JobEventKind::Done(_)) && matches!(self.scope, Scope::One(_)) {
                self.finished = true;
                break;
            }
        }
    }

    fn lagged(&mut self, missed: u64) -> bool {
        self.pending.push_back(frame("lagged", None, &serde_json::json!({ "type": "lagged", "missed": missed })));
        let after = self.last;
        self.snapshot(Some(after))
    }
}

fn job_stream(st: JobStream) -> impl futures_util::Stream<Item = Result<Event, Infallible>> {
    futures_util::stream::unfold(st, |mut st| async move {
        loop {
            if let Some(ev) = st.pending.pop_front() {
                return Some((Ok(ev), st));
            }
            if st.finished {
                return None;
            }
            let first = match st.rx.recv().await {
                Ok(ev) => ev,
                Err(broadcast::error::RecvError::Lagged(n)) => {
                    if !st.lagged(n) {
                        return None;
                    }
                    continue;
                }
                Err(broadcast::error::RecvError::Closed) => return None,
            };
            let mut batch = Vec::new();
            if st.wants(&first) {
                batch.push(first);
            }
            let mut lag = None;
            while batch.len() < EVENTS_BATCH {
                match st.rx.try_recv() {
                    Ok(ev) => {
                        if st.wants(&ev) {
                            batch.push(ev);
                        }
                    }
                    Err(broadcast::error::TryRecvError::Lagged(n)) => {
                        lag = Some(n);
                        break;
                    }
                    Err(_) => break,
                }
            }
            st.push_batch(batch);
            if let Some(n) = lag
                && !st.finished
                && !st.lagged(n)
            {
                st.finished = true;
            }
        }
    })
}

fn sse_of(s: &AppState, st: JobStream) -> Response {
    let shutdown = s.shutdown.clone();
    let stream = job_stream(st).take_until(async move { shutdown.cancelled().await });
    Sse::new(stream).keep_alive(KeepAlive::new().interval(s.options.sse_keep_alive)).into_response()
}

/// `GET /api/v1/jobs/{id}/events`: one job as Server-Sent Events — `snapshot` (always
/// first; again after `lagged`), `state`, `progress`, `log`, and `done` (final state), after
/// which the stream ends. `Last-Event-ID` replays the kept status lines newer than it.
pub async fn job_events(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    client: Option<Extension<ClientKey>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> ApiResult<Response> {
    let tenant = caller_of(caller).tenant;
    let jid = JobId::new(id.clone());
    s.jobs.get(&jid).filter(|j| visible(j, &tenant)).ok_or_else(|| not_found(&id))?;
    let permit = s.streams.acquire(&client_key(client))?;
    // Subscribe before the snapshot: nothing published in between is lost.
    let rx = s.jobs.subscribe();
    let mut st = JobStream {
        jobs: s.jobs.clone(),
        rx,
        scope: Scope::One(jid),
        tenant,
        base: 0,
        last: 0,
        pending: VecDeque::new(),
        finished: false,
        _permit: permit,
    };
    let after = last_event_id(&headers, &s.jobs);
    if !st.snapshot(after) {
        return Err(not_found(&id));
    }
    Ok(sse_of(&s, st))
}

/// `GET /api/v1/jobs/events`: every job the caller can see — a `snapshot` of the newest
/// jobs first (again after `lagged`), then `state` (also for new jobs), `progress`, `log`
/// and `done` events of all of them. The stream stays open.
pub async fn all_events(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    client: Option<Extension<ClientKey>>,
    headers: HeaderMap,
) -> ApiResult<Response> {
    let tenant = caller_of(caller).tenant;
    let permit = s.streams.acquire(&client_key(client))?;
    let rx = s.jobs.subscribe();
    let mut st = JobStream {
        jobs: s.jobs.clone(),
        rx,
        scope: Scope::All,
        tenant,
        base: 0,
        last: 0,
        pending: VecDeque::new(),
        finished: false,
        _permit: permit,
    };
    let after = last_event_id(&headers, &s.jobs);
    st.snapshot(after);
    Ok(sse_of(&s, st))
}

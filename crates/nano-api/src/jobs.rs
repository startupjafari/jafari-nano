//! Jobs: long operations (benchmark run, document ingestion, model add/load) run in the
//! background with a state machine, progress and cancellation (TD-026).
//!
//! - States: `queued → running → succeeded | failed | cancelled`.
//! - At most `max_running` jobs run at once; the rest wait in `queued`. The registry is
//!   bounded: creating a job when `max_pending` jobs are queued or running fails with
//!   `resource_exhausted`; finished jobs beyond `keep_finished` are forgotten oldest first.
//! - Cancel: a queued job never starts; a running job sees its token. Steps that cannot be
//!   interrupted (hashing one file, extracting one document) finish first; the final state
//!   then says what really happened (`cancelled` only if the work was skipped).
//! - Events: every change is published on a bounded broadcast channel ([`Jobs::subscribe`])
//!   with a daemon-wide sequence number (`state`, `progress`, `log`, `done`), the source of
//!   the SSE routes `/api/v1/jobs/events` and `/api/v1/jobs/{id}/events`. A slow subscriber
//!   misses events (`Lagged`) and re-reads a snapshot; nothing waits for it. Status lines
//!   are kept per job in a small ring ([`LOG_KEEP`]) so a reconnecting client can resume.

use nano_core::{CancellationToken, ErrorBody, JobId, NanoError, NanoResult, TenantId};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::sync::{Arc, Mutex};
use std::time::SystemTime;
use tokio::sync::{Semaphore, broadcast};

/// Status lines kept per job for clients that (re)connect to its event stream.
pub const LOG_KEEP: usize = 64;
/// A status line longer than this is cut (characters).
pub const LOG_LINE_MAX_CHARS: usize = 1000;
/// Events buffered per subscriber before it lags (then it re-reads a snapshot).
pub const EVENT_BUFFER: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    Queued,
    Running,
    Succeeded,
    Failed,
    Cancelled,
}

impl JobState {
    pub fn is_final(self) -> bool {
        matches!(self, JobState::Succeeded | JobState::Failed | JobState::Cancelled)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            JobState::Queued => "queued",
            JobState::Running => "running",
            JobState::Succeeded => "succeeded",
            JobState::Failed => "failed",
            JobState::Cancelled => "cancelled",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobInfo {
    pub id: JobId,
    /// `benchmark_run`, `knowledge_ingest`, `model_add`, `model_load`.
    pub kind: String,
    pub state: JobState,
    /// Fraction done in [0, 1] when the job can measure it.
    pub progress: Option<f32>,
    pub message: Option<String>,
    pub created_at: i64,
    pub started_at: Option<i64>,
    pub finished_at: Option<i64>,
    pub cancel_requested: bool,
    pub result: Option<serde_json::Value>,
    pub error: Option<ErrorBody>,
    /// Multi-stage jobs (`genome_optimize`): the current stage. Absent for other jobs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<JobStage>,
    /// Job-specific progress details (`knowledge_digest`: parts done/total, ETA). Absent
    /// for jobs that do not report any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub details: Option<serde_json::Value>,
    #[serde(skip)]
    pub tenant: Option<TenantId>,
}

/// The current stage of a multi-stage job: `progress` of the job is then
/// `(index + fraction) / count`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobStage {
    pub name: String,
    /// 0-based position of the stage.
    pub index: usize,
    pub count: usize,
    /// Progress within the stage, [0, 1].
    pub fraction: f32,
}

fn now_secs() -> i64 {
    SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64)
}

#[derive(Debug)]
struct Entry {
    info: JobInfo,
    cancel: CancellationToken,
    log: VecDeque<LogLine>,
}

/// One status line of a job.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LogLine {
    /// Sequence number of the event that carried it (the SSE `id`).
    pub seq: u64,
    /// Unix seconds.
    pub ts: i64,
    pub line: String,
}

/// Progress of a running job (the fields that change often).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobProgress {
    pub id: JobId,
    pub state: JobState,
    pub progress: Option<f32>,
    pub stage: Option<JobStage>,
    pub message: Option<String>,
    pub details: Option<serde_json::Value>,
}

/// What changed.
#[derive(Debug, Clone)]
pub enum JobEventKind {
    /// Created (queued), started, or cancellation requested: the whole job.
    State(JobInfo),
    Progress(JobProgress),
    Log(LogLine),
    /// Reached a final state: the whole job, with its result or error.
    Done(JobInfo),
}

/// One published change. `seq` grows by one per event, daemon-wide.
#[derive(Debug, Clone)]
pub struct JobEvent {
    pub seq: u64,
    pub job: JobId,
    pub tenant: Option<TenantId>,
    pub kind: JobEventKind,
}

impl JobEvent {
    /// Wire name of the event (`state`, `progress`, `log`, `done`).
    pub fn name(&self) -> &'static str {
        match self.kind {
            JobEventKind::State(_) => "state",
            JobEventKind::Progress(_) => "progress",
            JobEventKind::Log(_) => "log",
            JobEventKind::Done(_) => "done",
        }
    }

    /// The JSON payload (`type` names the event, like the download events).
    pub fn payload(&self) -> serde_json::Value {
        match &self.kind {
            JobEventKind::State(j) => serde_json::json!({ "type": "state", "job": j }),
            JobEventKind::Done(j) => serde_json::json!({ "type": "done", "job": j }),
            JobEventKind::Progress(p) => {
                let mut v = serde_json::json!({
                    "type": "progress", "id": p.id, "state": p.state, "progress": p.progress,
                    "stage": p.stage, "message": p.message,
                });
                if let Some(d) = &p.details {
                    v["details"] = d.clone();
                }
                v
            }
            JobEventKind::Log(l) => serde_json::json!({
                "type": "log", "id": self.job, "seq": l.seq, "ts": l.ts, "line": l.line,
            }),
        }
    }
}

/// A job as it is now, with its kept status lines and the sequence number the snapshot
/// corresponds to (events with a larger `seq` are newer than the snapshot).
#[derive(Debug, Clone)]
pub struct JobSnapshot {
    pub info: JobInfo,
    pub log: Vec<LogLine>,
    pub seq: u64,
}

#[derive(Debug, Default)]
struct Inner {
    jobs: HashMap<JobId, Entry>,
    /// Creation order, for listing and eviction.
    order: VecDeque<JobId>,
    /// Sequence number of the last published event (under the same lock as the state, so a
    /// snapshot and the event stream agree on what is newer).
    seq: u64,
}

fn cut_line(s: &str) -> String {
    match s.char_indices().nth(LOG_LINE_MAX_CHARS) {
        Some((i, _)) => format!("{}…", &s[..i]),
        None => s.to_string(),
    }
}

/// Handle given to a running job.
#[derive(Debug, Clone)]
pub struct JobCtx {
    pub id: JobId,
    pub cancel: CancellationToken,
    jobs: Arc<JobsShared>,
}

impl JobCtx {
    /// Report progress (`fraction` in [0, 1]) and an optional status line.
    pub fn progress(&self, fraction: Option<f32>, message: Option<String>) {
        self.jobs.update(&self.id, |i| {
            if let Some(f) = fraction {
                i.progress = Some(f.clamp(0.0, 1.0));
            }
            if message.is_some() {
                i.message = message;
            }
        });
    }

    /// Report the current stage of a multi-stage job: sets `stage`, the overall
    /// `progress` and the status line.
    pub fn stage(&self, name: &str, index: usize, count: usize, fraction: f32, message: Option<String>) {
        let count = count.max(1);
        let fraction = if fraction.is_finite() { fraction.clamp(0.0, 1.0) } else { 0.0 };
        let overall = ((index.min(count) as f32 + fraction) / count as f32).clamp(0.0, 1.0);
        self.jobs.update(&self.id, |i| {
            i.stage = Some(JobStage { name: name.to_string(), index, count, fraction });
            i.progress = Some(overall);
            if message.is_some() {
                i.message = message;
            }
        });
    }

    /// Report progress with job-specific `details` (replaces the previous details).
    pub fn progress_details(&self, fraction: Option<f32>, message: Option<String>, details: serde_json::Value) {
        self.jobs.update(&self.id, |i| {
            if let Some(f) = fraction {
                i.progress = Some(f.clamp(0.0, 1.0));
            }
            if message.is_some() {
                i.message = message;
            }
            i.details = Some(details);
        });
    }

    /// Add a status line to the job's log without changing its `message`.
    pub fn log(&self, line: impl Into<String>) {
        self.jobs.log(&self.id, line.into());
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }
}

#[derive(Debug)]
struct JobsShared {
    inner: Mutex<Inner>,
    permits: Arc<Semaphore>,
    max_pending: usize,
    keep_finished: usize,
    events: broadcast::Sender<JobEvent>,
}

impl JobsShared {
    /// Publish under the registry lock (`g.seq` and the state move together). A send
    /// without subscribers is not an error.
    fn publish(&self, g: &mut Inner, job: &JobId, tenant: Option<TenantId>, kind: JobEventKind) -> u64 {
        g.seq += 1;
        let _ = self.events.send(JobEvent { seq: g.seq, job: job.clone(), tenant, kind });
        g.seq
    }

    fn push_log(&self, g: &mut Inner, id: &JobId, line: String) {
        let Some(tenant) = g.jobs.get(id).map(|e| e.info.tenant.clone()) else { return };
        let seq = g.seq + 1;
        let l = LogLine { seq, ts: now_secs(), line: cut_line(&line) };
        if let Some(e) = g.jobs.get_mut(id) {
            if e.log.len() == LOG_KEEP {
                e.log.pop_front();
            }
            e.log.push_back(l.clone());
        }
        self.publish(g, id, tenant, JobEventKind::Log(l));
    }

    fn log(&self, id: &JobId, line: String) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        self.push_log(&mut g, id, line);
    }

    /// Apply `f` and publish what changed: `done` for a final state, `state` for another
    /// state change or a cancellation request, `progress` for progress/stage/message, and a
    /// `log` line for a new message.
    fn update(&self, id: &JobId, f: impl FnOnce(&mut JobInfo)) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(e) = g.jobs.get_mut(id) else { return };
        let before =
            (e.info.state, e.info.cancel_requested, e.info.progress, e.info.stage.clone(), e.info.details.clone());
        let old_message = e.info.message.clone();
        f(&mut e.info);
        let info = e.info.clone();
        let new_message = (info.message != old_message).then(|| info.message.clone()).flatten();
        if let Some(m) = new_message.clone() {
            self.push_log(&mut g, id, m);
        }
        let tenant = info.tenant.clone();
        if info.state != before.0 && info.state.is_final() {
            self.publish(&mut g, id, tenant, JobEventKind::Done(info));
        } else if info.state != before.0 || info.cancel_requested != before.1 {
            self.publish(&mut g, id, tenant, JobEventKind::State(info));
        } else if info.progress != before.2
            || info.stage != before.3
            || info.details != before.4
            || new_message.is_some()
        {
            let p = JobProgress {
                id: id.clone(),
                state: info.state,
                progress: info.progress,
                stage: info.stage,
                message: info.message,
                details: info.details,
            };
            self.publish(&mut g, id, tenant, JobEventKind::Progress(p));
        }
    }

    fn evict_finished(&self, g: &mut Inner) {
        let finished = g.order.iter().filter(|id| g.jobs.get(*id).is_some_and(|e| e.info.state.is_final())).count();
        let mut excess = finished.saturating_sub(self.keep_finished);
        if excess == 0 {
            return;
        }
        let mut keep = VecDeque::with_capacity(g.order.len());
        while let Some(id) = g.order.pop_front() {
            let final_ = g.jobs.get(&id).is_some_and(|e| e.info.state.is_final());
            if final_ && excess > 0 {
                g.jobs.remove(&id);
                excess -= 1;
            } else {
                keep.push_back(id);
            }
        }
        g.order = keep;
    }
}

/// The job registry. Cheap to clone.
#[derive(Debug, Clone)]
pub struct Jobs {
    shared: Arc<JobsShared>,
}

/// Outcome of a job body.
pub type JobOutcome = NanoResult<serde_json::Value>;

impl Jobs {
    pub fn new(max_running: usize, max_pending: usize, keep_finished: usize) -> Self {
        Jobs {
            shared: Arc::new(JobsShared {
                inner: Mutex::new(Inner::default()),
                permits: Arc::new(Semaphore::new(max_running.max(1))),
                max_pending: max_pending.max(1),
                keep_finished,
                events: broadcast::channel(EVENT_BUFFER).0,
            }),
        }
    }

    /// Every published job event from now on (bounded: a subscriber that falls more than
    /// [`EVENT_BUFFER`] events behind gets `Lagged` and should take a new snapshot).
    pub fn subscribe(&self) -> broadcast::Receiver<JobEvent> {
        self.shared.events.subscribe()
    }

    /// Sequence number of the last published event.
    pub fn last_seq(&self) -> u64 {
        self.shared.inner.lock().unwrap_or_else(|e| e.into_inner()).seq
    }

    /// The job, its kept status lines newer than `after_seq` (all with `None`), and the
    /// sequence number this snapshot is consistent with.
    pub fn snapshot(&self, id: &JobId, after_seq: Option<u64>) -> Option<JobSnapshot> {
        let g = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        let e = g.jobs.get(id)?;
        let log = e.log.iter().filter(|l| after_seq.is_none_or(|a| l.seq > a)).cloned().collect();
        Some(JobSnapshot { info: e.info.clone(), log, seq: g.seq })
    }

    /// Newest first, with the sequence number the list is consistent with; and the kept
    /// status lines of the listed jobs newer than `after_seq` (none without it), by `seq`.
    pub fn list_snapshot(
        &self,
        visible: impl Fn(&JobInfo) -> bool,
        limit: usize,
        after_seq: Option<u64>,
    ) -> (Vec<JobInfo>, Vec<(JobId, LogLine)>, u64) {
        let g = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        let entries: Vec<&Entry> =
            g.order.iter().rev().filter_map(|id| g.jobs.get(id)).filter(|e| visible(&e.info)).take(limit).collect();
        let mut log: Vec<(JobId, LogLine)> = match after_seq {
            Some(a) => entries
                .iter()
                .flat_map(|e| e.log.iter().filter(move |l| l.seq > a).map(|l| (e.info.id.clone(), l.clone())))
                .collect(),
            None => Vec::new(),
        };
        log.sort_by_key(|(_, l)| l.seq);
        (entries.into_iter().map(|e| e.info.clone()).collect(), log, g.seq)
    }

    /// Register and start a job. `body` runs on the tokio runtime once a slot is free.
    pub fn spawn<F, Fut>(&self, kind: &str, tenant: Option<TenantId>, body: F) -> NanoResult<JobInfo>
    where
        F: FnOnce(JobCtx) -> Fut + Send + 'static,
        Fut: Future<Output = JobOutcome> + Send + 'static,
    {
        let permits = self.shared.permits.clone();
        self.spawn_in(kind, tenant, permits, body)
    }

    /// Like [`Jobs::spawn`], but the job waits for a slot of its own `lane` instead of the
    /// shared `max_running` slots: a long job of one kind (reading a whole document with a
    /// model takes minutes) must not hold up ingestion or model loads. It still counts
    /// towards `max_pending`.
    pub fn spawn_in<F, Fut>(
        &self,
        kind: &str,
        tenant: Option<TenantId>,
        lane: Arc<Semaphore>,
        body: F,
    ) -> NanoResult<JobInfo>
    where
        F: FnOnce(JobCtx) -> Fut + Send + 'static,
        Fut: Future<Output = JobOutcome> + Send + 'static,
    {
        let id = JobId::random();
        let cancel = CancellationToken::new();
        let info = JobInfo {
            id: id.clone(),
            kind: kind.to_string(),
            state: JobState::Queued,
            progress: None,
            message: None,
            created_at: now_secs(),
            started_at: None,
            finished_at: None,
            cancel_requested: false,
            result: None,
            error: None,
            stage: None,
            details: None,
            tenant,
        };
        {
            let mut g = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
            let active = g.jobs.values().filter(|e| !e.info.state.is_final()).count();
            if active >= self.shared.max_pending {
                return Err(NanoError::ResourceExhausted(format!(
                    "{active} jobs are queued or running (limit {})",
                    self.shared.max_pending
                )));
            }
            g.jobs.insert(id.clone(), Entry { info: info.clone(), cancel: cancel.clone(), log: VecDeque::new() });
            g.order.push_back(id.clone());
            self.shared.evict_finished(&mut g);
            let tenant = info.tenant.clone();
            self.shared.publish(&mut g, &id, tenant, JobEventKind::State(info.clone()));
        }
        let ctx = JobCtx { id: id.clone(), cancel: cancel.clone(), jobs: self.shared.clone() };
        let shared = self.shared.clone();
        tokio::spawn(async move {
            let permit = tokio::select! {
                biased;
                _ = cancel.cancelled() => None,
                p = lane.acquire_owned() => p.ok(),
            };
            let Some(_permit) = permit else {
                finish(&shared, &id, Err(NanoError::Cancelled));
                return;
            };
            shared.update(&id, |i| {
                i.state = JobState::Running;
                i.started_at = Some(now_secs());
            });
            // A panic inside the body must not leave the job `running` forever.
            let res = tokio::spawn(body(ctx)).await;
            let outcome = match res {
                Ok(o) => o,
                Err(e) => Err(NanoError::Internal(format!("job panicked: {e}"))),
            };
            finish(&shared, &id, outcome);
        });
        Ok(info)
    }

    pub fn get(&self, id: &JobId) -> Option<JobInfo> {
        self.shared.inner.lock().ok()?.jobs.get(id).map(|e| e.info.clone())
    }

    /// Newest first.
    pub fn list(&self, state: Option<JobState>, limit: usize) -> Vec<JobInfo> {
        let g = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.order
            .iter()
            .rev()
            .filter_map(|id| g.jobs.get(id))
            .filter(|e| state.is_none_or(|s| e.info.state == s))
            .take(limit)
            .map(|e| e.info.clone())
            .collect()
    }

    /// Request cancellation. Returns the job as it is now (`None` if unknown).
    pub fn cancel(&self, id: &JobId) -> Option<JobInfo> {
        let final_ = self.get(id)?.state.is_final();
        if !final_ {
            self.shared.update(id, |i| {
                if !i.state.is_final() {
                    i.cancel_requested = true;
                }
            });
            let g = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(e) = g.jobs.get(id) {
                e.cancel.cancel();
            }
        }
        self.get(id)
    }

    /// Cancel everything (shutdown).
    pub fn cancel_all(&self) {
        let ids: Vec<JobId> = {
            let g = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
            g.jobs.values().filter(|e| !e.info.state.is_final()).map(|e| e.info.id.clone()).collect()
        };
        for id in ids {
            self.cancel(&id);
        }
    }

    /// `(queued, running)`.
    pub fn counts(&self) -> (usize, usize) {
        let g = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        let q = g.jobs.values().filter(|e| e.info.state == JobState::Queued).count();
        let r = g.jobs.values().filter(|e| e.info.state == JobState::Running).count();
        (q, r)
    }

    /// Wait until a job reaches a final state (tests, CLI in-process mode).
    pub async fn wait(&self, id: &JobId) -> Option<JobInfo> {
        loop {
            let info = self.get(id)?;
            if info.state.is_final() {
                return Some(info);
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    }
}

fn finish(shared: &JobsShared, id: &JobId, outcome: JobOutcome) {
    shared.update(id, |i| {
        i.finished_at = Some(now_secs());
        match outcome {
            Ok(v) => {
                i.state = JobState::Succeeded;
                i.progress = Some(1.0);
                i.result = Some(v);
            }
            Err(NanoError::Cancelled) => {
                i.state = JobState::Cancelled;
                i.error = Some(NanoError::Cancelled.to_body());
            }
            Err(e) => {
                i.state = JobState::Failed;
                i.error = Some(e.to_body());
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[tokio::test]
    async fn lifecycle_success_failure_cancel() {
        let jobs = Jobs::new(1, 8, 16);
        let ok = jobs.spawn("t", None, |ctx| async move {
            ctx.progress(Some(0.5), Some("half".into()));
            Ok(serde_json::json!({"n": 1}))
        });
        let ok = jobs.wait(&ok.unwrap().id).await.unwrap();
        assert_eq!(ok.state, JobState::Succeeded);
        assert_eq!(ok.result.unwrap()["n"], 1);
        assert_eq!(ok.message.as_deref(), Some("half"));
        assert!(ok.stage.is_none());

        let staged = jobs
            .spawn("t", None, |ctx| async move {
                ctx.stage("calibrate", 4, 11, 0.5, Some("layer 1/2".into()));
                ctx.cancel.cancelled().await;
                Err(NanoError::Cancelled)
            })
            .unwrap();
        tokio::time::sleep(Duration::from_millis(30)).await;
        let s = jobs.get(&staged.id).unwrap();
        let st = s.stage.clone().unwrap();
        assert_eq!((st.name.as_str(), st.index, st.count), ("calibrate", 4, 11));
        assert!((s.progress.unwrap() - 4.5 / 11.0).abs() < 1e-6);
        assert_eq!(serde_json::to_value(&s).unwrap()["stage"]["fraction"], 0.5);
        jobs.cancel(&staged.id);
        assert_eq!(jobs.wait(&staged.id).await.unwrap().state, JobState::Cancelled);

        let bad = jobs.spawn("t", None, |_| async { Err(NanoError::InvalidInput("x".into())) }).unwrap();
        let bad = jobs.wait(&bad.id).await.unwrap();
        assert_eq!(bad.state, JobState::Failed);
        assert_eq!(bad.error.unwrap().code, "invalid_input");

        // A running job sees its token.
        let long = jobs
            .spawn("t", None, |ctx| async move {
                ctx.cancel.cancelled().await;
                Err(NanoError::Cancelled)
            })
            .unwrap();
        // A queued job (one slot, taken by `long`) never starts after cancel.
        let started = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let s2 = started.clone();
        let queued = jobs
            .spawn("t", None, move |_| async move {
                s2.store(true, std::sync::atomic::Ordering::SeqCst);
                Ok(serde_json::Value::Null)
            })
            .unwrap();
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert_eq!(jobs.get(&long.id).unwrap().state, JobState::Running);
        assert_eq!(jobs.get(&queued.id).unwrap().state, JobState::Queued);
        assert_eq!(jobs.counts(), (1, 1));
        jobs.cancel(&queued.id).unwrap();
        jobs.cancel(&long.id).unwrap();
        assert_eq!(jobs.wait(&long.id).await.unwrap().state, JobState::Cancelled);
        let q = jobs.wait(&queued.id).await.unwrap();
        assert_eq!(q.state, JobState::Cancelled);
        assert!(q.cancel_requested);
        assert!(!started.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[tokio::test]
    async fn bounded_registry() {
        let jobs = Jobs::new(1, 2, 3);
        let gate = CancellationToken::new();
        for _ in 0..2 {
            let g = gate.clone();
            jobs.spawn("t", None, move |_| async move {
                g.cancelled().await;
                Ok(serde_json::Value::Null)
            })
            .unwrap();
        }
        let e = jobs.spawn("t", None, |_| async { Ok(serde_json::Value::Null) }).unwrap_err();
        assert_eq!(e.code(), "resource_exhausted");
        gate.cancel();
        for j in jobs.list(None, 10) {
            jobs.wait(&j.id).await;
        }
        for _ in 0..5 {
            let j = jobs.spawn("t", None, |_| async { Ok(serde_json::Value::Null) }).unwrap();
            jobs.wait(&j.id).await;
        }
        assert!(jobs.list(None, 100).len() <= 4, "finished jobs are evicted beyond keep_finished");
    }

    #[tokio::test]
    async fn panicking_job_fails() {
        let jobs = Jobs::new(1, 4, 4);
        let j = jobs
            .spawn("t", None, |_| async {
                if std::hint::black_box(true) {
                    panic!("boom");
                }
                Ok(serde_json::Value::Null)
            })
            .unwrap();
        let j = jobs.wait(&j.id).await.unwrap();
        assert_eq!(j.state, JobState::Failed);
        assert_eq!(j.error.unwrap().code, "internal");
    }
}

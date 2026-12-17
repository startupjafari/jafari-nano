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

use nano_core::{CancellationToken, ErrorBody, JobId, NanoError, NanoResult, TenantId};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::sync::{Arc, Mutex};
use std::time::SystemTime;
use tokio::sync::Semaphore;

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
}

#[derive(Debug, Default)]
struct Inner {
    jobs: HashMap<JobId, Entry>,
    /// Creation order, for listing and eviction.
    order: VecDeque<JobId>,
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
}

impl JobsShared {
    fn update(&self, id: &JobId, f: impl FnOnce(&mut JobInfo)) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(e) = g.jobs.get_mut(id) {
            f(&mut e.info);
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
            }),
        }
    }

    /// Register and start a job. `body` runs on the tokio runtime once a slot is free.
    pub fn spawn<F, Fut>(&self, kind: &str, tenant: Option<TenantId>, body: F) -> NanoResult<JobInfo>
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
            g.jobs.insert(id.clone(), Entry { info: info.clone(), cancel: cancel.clone() });
            g.order.push_back(id.clone());
            self.shared.evict_finished(&mut g);
        }
        let ctx = JobCtx { id: id.clone(), cancel: cancel.clone(), jobs: self.shared.clone() };
        let shared = self.shared.clone();
        tokio::spawn(async move {
            let permit = tokio::select! {
                biased;
                _ = cancel.cancelled() => None,
                p = shared.permits.clone().acquire_owned() => p.ok(),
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
        let mut g = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        let e = g.jobs.get_mut(id)?;
        if !e.info.state.is_final() {
            e.info.cancel_requested = true;
            e.cancel.cancel();
        }
        Some(e.info.clone())
    }

    /// Cancel everything (shutdown).
    pub fn cancel_all(&self) {
        let mut g = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        for e in g.jobs.values_mut().filter(|e| !e.info.state.is_final()) {
            e.info.cancel_requested = true;
            e.cancel.cancel();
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

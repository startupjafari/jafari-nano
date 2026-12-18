//! The queue: persistence, scheduling, control (pause/resume/cancel/remove), progress and
//! restart recovery.
//!
//! One `std::sync::Mutex<State>` guards the in-memory copy of all jobs and the SQLite
//! connection, so memory and database change together. It is never held across an
//! `.await`; workers run as separate tasks and report back through `Inner` methods.

use crate::limiter::RateLimiter;
use crate::paths;
use crate::space;
use crate::store;
use crate::types::{
    DownloadConfig, DownloadEvent, DownloadRequest, FileRecord, FileState, JobRecord, JobState, OnComplete, Secret,
    UrlSigner,
};
use crate::worker::{self, FileTask, Outcome};
use nano_core::{JobId, NanoError, NanoResult, ReasonDetail};
use rusqlite::Connection;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock, Weak};
use std::time::Instant;
use tokio::sync::{broadcast, watch};
use tokio_util::sync::CancellationToken;

/// Most files in one job (a sharded 400B model has well under 1000).
pub const MAX_FILES_PER_JOB: usize = 10_000;
const MAX_NAME_CHARS: usize = 512;
const MAX_CONCURRENCY: usize = 256;
const EVENT_CAPACITY: usize = 1024;
/// Weight of the newest sample in the speed EWMA.
const SPEED_ALPHA: f64 = 0.3;

struct Entry {
    rec: JobRecord,
    seq: i64,
    /// Bearer tokens by file index. Memory only.
    tokens: HashMap<u32, Secret>,
    /// Cancelled to stop this job's workers; replaced on resume.
    cancel: CancellationToken,
    active: usize,
    /// Live byte counters of running files.
    live: HashMap<u32, Arc<AtomicU64>>,
    /// The completion hook is running.
    finalizing: bool,
    last_bytes: u64,
    last_tick: Option<Instant>,
}

impl Entry {
    fn snapshot(&self) -> JobRecord {
        let mut rec = self.rec.clone();
        for f in &mut rec.files {
            if let Some(live) = self.live.get(&f.index) {
                f.bytes_done = live.load(Ordering::Relaxed);
            }
        }
        if !matches!(rec.state, JobState::Running | JobState::Verifying) {
            rec.speed_bps = None;
            rec.eta_secs = None;
        }
        rec
    }

    fn file_mut(&mut self, idx: u32) -> Option<&mut FileRecord> {
        self.rec.files.get_mut(idx as usize)
    }

    fn missing_tokens(&self) -> Vec<String> {
        self.rec
            .files
            .iter()
            .filter(|f| f.needs_auth && f.state != FileState::Completed && !self.tokens.contains_key(&f.index))
            .map(|f| f.rel_path.clone())
            .collect()
    }
}

struct State {
    conn: Connection,
    jobs: HashMap<String, Entry>,
    next_seq: i64,
    active_total: usize,
    max_global: usize,
    max_per_job: usize,
    shutting_down: bool,
}

pub(crate) struct Inner {
    pub(crate) cfg: DownloadConfig,
    state: Mutex<State>,
    events: broadcast::Sender<DownloadEvent>,
    pub(crate) limiter: RateLimiter,
    pub(crate) client: reqwest::Client,
    hook: RwLock<Option<Arc<dyn OnComplete>>>,
    signer: RwLock<Option<Arc<dyn UrlSigner>>>,
    /// Bumped whenever a worker or a completion hook finishes.
    quiesce: watch::Sender<u64>,
    stop: CancellationToken,
    rt: tokio::runtime::Handle,
}

impl Inner {
    /// The URL one HTTP request of a file goes to: signed when a signer covers it.
    pub(crate) fn request_url(&self, url: &reqwest::Url) -> reqwest::Url {
        let signer = self.signer.read().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
        signer.and_then(|s| s.sign(url)).unwrap_or_else(|| url.clone())
    }
}

impl std::fmt::Debug for Inner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Inner").field("cfg", &self.cfg).finish_non_exhaustive()
    }
}

/// The download engine. One per daemon (per database). Requires a Tokio runtime.
///
/// Call [`DownloadManager::shutdown`] before dropping it to wait for workers; dropping
/// only signals them to stop.
#[derive(Debug)]
pub struct DownloadManager {
    inner: Arc<Inner>,
}

fn lock(m: &Mutex<State>) -> MutexGuard<'_, State> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn not_found(id: &JobId) -> NanoError {
    NanoError::NotFound { kind: "download", id: id.to_string() }
}

fn log_db(r: NanoResult<()>) {
    if let Err(e) = r {
        tracing::error!("download database write failed: {e}");
    }
}

fn touch(rec: &mut JobRecord) {
    rec.updated_at_ms = store::now_ms();
}

/// Running ⇄ Verifying while work remains; completion is handled by `schedule`.
fn derive_active_state(rec: &JobRecord) -> JobState {
    if !matches!(rec.state, JobState::Running | JobState::Verifying) {
        return rec.state;
    }
    let busy = rec.files.iter().any(|f| matches!(f.state, FileState::Pending | FileState::Downloading));
    let verifying = rec.files.iter().any(|f| f.state == FileState::Verifying);
    if busy {
        JobState::Running
    } else if verifying {
        JobState::Verifying
    } else {
        rec.state
    }
}

fn state_event(rec: &JobRecord) -> DownloadEvent {
    DownloadEvent::State {
        job: rec.id.clone(),
        state: rec.state,
        error: rec.error.clone(),
        error_code: rec.error_code.clone(),
        error_params: rec.error_params.clone(),
    }
}

fn file_event(job: &JobId, f: &FileRecord) -> DownloadEvent {
    DownloadEvent::FileState {
        job: job.clone(),
        index: f.index,
        rel_path: f.rel_path.clone(),
        state: f.state,
        reused: f.reused,
        error: f.error.clone(),
        error_code: f.error_code.clone(),
        error_params: f.error_params.clone(),
    }
}

/// Delete `<dest>/.jafari-partial/<job>` and the `.jafari-partial` directory if empty.
/// Only ever touches a directory of the exact shape this crate creates.
fn remove_partial_dir(dir: &Path) {
    if !paths::is_job_partial_dir(dir) {
        tracing::warn!("refusing to delete unexpected path {}", dir.display());
        return;
    }
    match std::fs::remove_dir_all(dir) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => tracing::warn!("cannot delete {}: {e}", dir.display()),
    }
    if let Some(parent) = dir.parent() {
        // Fails (as intended) while other jobs still have temp files there.
        let _ = std::fs::remove_dir(parent);
    }
}

fn build_client(cfg: &DownloadConfig) -> NanoResult<reqwest::Client> {
    #[cfg(feature = "tls")]
    install_tls_provider();
    let mut b = reqwest::Client::builder()
        .connect_timeout(cfg.connect_timeout)
        .read_timeout(cfg.read_timeout)
        .user_agent(cfg.user_agent.clone())
        .redirect(reqwest::redirect::Policy::limited(10));
    if !cfg.use_env_proxy {
        b = b.no_proxy();
    }
    b.build().map_err(|e| NanoError::Internal(format!("cannot build HTTP client: {e}")))
}

/// rustls needs a process-wide crypto provider when reqwest is built with
/// `rustls-no-provider`. Install `ring` unless the application installed one already.
#[cfg(feature = "tls")]
fn install_tls_provider() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if rustls::crypto::CryptoProvider::get_default().is_none() {
            let _ = rustls::crypto::ring::default_provider().install_default();
        }
    });
}

fn validate_config(cfg: &DownloadConfig) -> NanoResult<()> {
    if !(1..=MAX_CONCURRENCY).contains(&cfg.max_concurrent_files) {
        return Err(NanoError::config("downloads.max_concurrent_files", format!("must be 1..={MAX_CONCURRENCY}")));
    }
    if !(1..=MAX_CONCURRENCY).contains(&cfg.max_files_per_job) {
        return Err(NanoError::config("downloads.max_files_per_job", format!("must be 1..={MAX_CONCURRENCY}")));
    }
    if cfg.rate_limit == Some(0) {
        return Err(NanoError::config("downloads.rate_limit", "must be > 0 (or unset for no limit)"));
    }
    if cfg.retry.max_attempts == 0 {
        return Err(NanoError::config("downloads.retry.max_attempts", "must be >= 1"));
    }
    if cfg.progress_interval.is_zero() {
        return Err(NanoError::config("downloads.progress_interval", "must be > 0"));
    }
    Ok(())
}

impl DownloadManager {
    /// Open (or create) the queue in `db_path` and resume interrupted work.
    ///
    /// Recovery: jobs that were `Running`/`Verifying` go back to `Queued`
    /// (`auto_resume`) or to `Paused`; a job that needs an access token waits in `Paused`
    /// ("token required") because tokens are not persisted. Temp directories of removed,
    /// completed and cancelled jobs are deleted (only inside `.jafari-partial`).
    pub fn open(db_path: &Path, config: DownloadConfig) -> NanoResult<Self> {
        validate_config(&config)?;
        let rt = tokio::runtime::Handle::try_current()
            .map_err(|_| NanoError::Internal("DownloadManager::open must run inside a Tokio runtime".into()))?;
        let conn = store::open(db_path)?;
        let loaded = store::load_all(&conn)?;

        let mut jobs = HashMap::new();
        for (mut rec, seq) in loaded {
            let mut changed = false;
            for f in &mut rec.files {
                if matches!(f.state, FileState::Downloading | FileState::Verifying) {
                    f.state = FileState::Pending;
                    log_db(store::update_file(&conn, &rec.id, f));
                }
            }
            if matches!(rec.state, JobState::Running | JobState::Verifying) {
                if config.auto_resume {
                    rec.state = JobState::Queued;
                } else {
                    rec.state = JobState::Paused;
                    rec.set_error(Some(ReasonDetail::new(
                        "download.interrupted_by_restart",
                        "interrupted by a restart",
                    )));
                }
                changed = true;
            }
            // Tokens are not persisted: a job that needs one cannot continue on its own.
            let needs_token =
                rec.files.iter().any(|f| f.needs_auth && f.state != FileState::Completed) && rec.state.is_working();
            if needs_token {
                rec.state = JobState::Paused;
                rec.set_error(Some(ReasonDetail::new(
                    "download.token_required",
                    "token required: supply the access token again and resume",
                )));
                changed = true;
            }
            if changed {
                touch(&mut rec);
                store::update_job(&conn, &rec)?;
            }
            if matches!(rec.state, JobState::Completed | JobState::Cancelled) {
                remove_partial_dir(&paths::job_partial_dir(&rec.dest_dir, &rec.id));
            }
            jobs.insert(
                rec.id.0.clone(),
                Entry {
                    rec,
                    seq,
                    tokens: HashMap::new(),
                    cancel: CancellationToken::new(),
                    active: 0,
                    live: HashMap::new(),
                    finalizing: false,
                    last_bytes: 0,
                    last_tick: None,
                },
            );
        }
        for stale in store::stale_partials(&conn)? {
            remove_partial_dir(&stale);
            store::forget_stale_partial(&conn, &stale)?;
        }

        let next_seq = store::next_seq(&conn)?;
        let client = build_client(&config)?;
        let (events, _) = broadcast::channel(EVENT_CAPACITY);
        let inner = Arc::new(Inner {
            limiter: RateLimiter::new(config.rate_limit),
            state: Mutex::new(State {
                conn,
                jobs,
                next_seq,
                active_total: 0,
                max_global: config.max_concurrent_files,
                max_per_job: config.max_files_per_job,
                shutting_down: false,
            }),
            cfg: config,
            events,
            client,
            hook: RwLock::new(None),
            signer: RwLock::new(None),
            quiesce: watch::Sender::new(0),
            stop: CancellationToken::new(),
            rt,
        });
        spawn_ticker(&inner);
        inner.schedule();
        Ok(DownloadManager { inner })
    }

    /// Register the hook called once per completed job (wave B: add the model to the
    /// library).
    pub fn set_on_complete(&self, hook: Arc<dyn OnComplete>) {
        *self.inner.hook.write().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(hook);
    }

    /// Sign URLs per request ([`UrlSigner`]); `None` removes the signer.
    pub fn set_url_signer(&self, signer: Option<Arc<dyn UrlSigner>>) {
        *self.inner.signer.write().unwrap_or_else(std::sync::PoisonError::into_inner) = signer;
    }

    pub fn subscribe(&self) -> broadcast::Receiver<DownloadEvent> {
        self.inner.events.subscribe()
    }

    /// Validate and queue a job.
    ///
    /// Refused: unsafe paths (`PermissionDenied`), bad URLs/hashes, and a job whose files
    /// an active job (queued, running, verifying or paused) already fetches into the same
    /// directory (`InvalidInput`, naming that job). Files already present with the
    /// expected SHA-256 are not downloaded again (`FileRecord::reused`).
    pub fn enqueue(&self, req: DownloadRequest) -> NanoResult<JobId> {
        let name = req.name.trim();
        if name.is_empty() || name.chars().count() > MAX_NAME_CHARS {
            return Err(NanoError::InvalidInput(format!("job name must be 1..={MAX_NAME_CHARS} characters")));
        }
        if req.files.is_empty() || req.files.len() > MAX_FILES_PER_JOB {
            return Err(NanoError::InvalidInput(format!("a job needs 1..={MAX_FILES_PER_JOB} files")));
        }
        if !req.dest_dir.is_absolute() {
            return Err(NanoError::InvalidInput(format!(
                "destination must be an absolute path: {}",
                req.dest_dir.display()
            )));
        }
        if req.dest_dir.to_str().is_none() {
            return Err(NanoError::InvalidInput("destination path must be valid UTF-8".into()));
        }
        std::fs::create_dir_all(&req.dest_dir).map_err(|e| {
            NanoError::InvalidInput(format!("cannot create destination {}: {e}", req.dest_dir.display()))
        })?;
        let dest = req.dest_dir.canonicalize()?;
        if !dest.is_dir() {
            return Err(NanoError::InvalidInput(format!("destination is not a directory: {}", dest.display())));
        }

        let id = JobId::new(uuid::Uuid::new_v4().to_string());
        let mut files = Vec::with_capacity(req.files.len());
        let mut tokens = HashMap::new();
        let mut keys = HashSet::new();
        for (i, f) in req.files.into_iter().enumerate() {
            let index = u32::try_from(i).map_err(|_| NanoError::InvalidInput("too many files".into()))?;
            let url = paths::validate_url(&f.url)?;
            paths::validate_rel_path(&f.rel_path)?;
            if !keys.insert(paths::path_key(&f.rel_path)) {
                return Err(NanoError::InvalidInput(format!("file `{}` is listed twice", paths::escape(&f.rel_path))));
            }
            let sha = f.sha256.as_deref().map(paths::normalize_sha256).transpose()?;
            if let Some(token) = f.bearer_token {
                paths::check_token_transport(&url)?;
                tokens.insert(index, token);
            }
            files.push(FileRecord {
                index,
                url: url.to_string(),
                rel_path: f.rel_path.replace('\\', "/"),
                expected_size: f.expected_size,
                expected_sha256: sha,
                total_size: f.expected_size,
                bytes_done: 0,
                etag: None,
                last_modified: None,
                state: FileState::Pending,
                needs_auth: tokens.contains_key(&index),
                reused: false,
                sha256: None,
                error: None,
                error_code: None,
                error_params: Default::default(),
            });
        }
        let now = store::now_ms();
        let rec = JobRecord {
            id: id.clone(),
            name: name.to_string(),
            model_ref: req.model_ref,
            dest_dir: dest,
            priority: req.priority,
            state: JobState::Queued,
            error: None,
            error_code: None,
            error_params: Default::default(),
            created_at_ms: now,
            updated_at_ms: now,
            files,
            speed_bps: None,
            eta_secs: None,
        };

        {
            let mut st = lock(&self.inner.state);
            if st.shutting_down {
                return Err(NanoError::NotReady("download manager is shutting down".into()));
            }
            check_duplicates(&st.jobs, &rec)?;
            let seq = st.next_seq;
            store::insert_job(&mut st.conn, &rec, seq)?;
            st.next_seq += 1;
            let event = state_event(&rec);
            st.jobs.insert(
                id.0.clone(),
                Entry {
                    rec,
                    seq,
                    tokens,
                    cancel: CancellationToken::new(),
                    active: 0,
                    live: HashMap::new(),
                    finalizing: false,
                    last_bytes: 0,
                    last_tick: None,
                },
            );
            let _ = self.inner.events.send(event);
        }
        self.inner.schedule();
        Ok(id)
    }

    pub fn get(&self, id: &JobId) -> NanoResult<JobRecord> {
        let st = lock(&self.inner.state);
        st.jobs.get(id.as_str()).map(Entry::snapshot).ok_or_else(|| not_found(id))
    }

    /// All jobs in queue order (creation order).
    pub fn list(&self) -> Vec<JobRecord> {
        let st = lock(&self.inner.state);
        let mut entries: Vec<&Entry> = st.jobs.values().collect();
        entries.sort_by_key(|e| e.seq);
        entries.into_iter().map(Entry::snapshot).collect()
    }

    /// Stop a job, keeping its temp files for a later `resume`. Returns once its workers
    /// have stopped and the temp files are durable.
    pub async fn pause(&self, id: &JobId) -> NanoResult<()> {
        {
            let mut st = lock(&self.inner.state);
            let State { conn, jobs, .. } = &mut *st;
            let e = jobs.get_mut(id.as_str()).ok_or_else(|| not_found(id))?;
            match e.rec.state {
                JobState::Paused => {}
                JobState::Queued | JobState::Running | JobState::Verifying => {
                    if e.finalizing {
                        return Err(NanoError::NotReady("the job is finishing".into()));
                    }
                    e.rec.state = JobState::Paused;
                    e.rec.set_error(None);
                    touch(&mut e.rec);
                    store::update_job(conn, &e.rec)?;
                    e.cancel.cancel();
                    e.cancel = CancellationToken::new();
                    let _ = self.inner.events.send(state_event(&e.rec));
                }
                s => return Err(NanoError::InvalidInput(format!("cannot pause a {s} download"))),
            }
        }
        self.inner.wait_idle(Some(id)).await;
        Ok(())
    }

    /// Put a paused or failed job back in the queue. Fails with `PermissionDenied`
    /// ("token required") if a file needs an access token that is not in memory (after
    /// a restart): supply it with [`Self::set_tokens`] or [`Self::set_token_all`] first.
    pub fn resume(&self, id: &JobId) -> NanoResult<()> {
        {
            let mut st = lock(&self.inner.state);
            let State { conn, jobs, .. } = &mut *st;
            let e = jobs.get_mut(id.as_str()).ok_or_else(|| not_found(id))?;
            match e.rec.state {
                JobState::Paused | JobState::Failed => {
                    let missing = e.missing_tokens();
                    if !missing.is_empty() {
                        let files = missing.join(", ");
                        let msg = format!("token required for {files}");
                        e.rec.set_error(Some(
                            ReasonDetail::new(
                                "download.token_required_files",
                                format!("{msg}: supply the access token again and resume"),
                            )
                            .with("files", files),
                        ));
                        touch(&mut e.rec);
                        store::update_job(conn, &e.rec)?;
                        return Err(NanoError::PermissionDenied(msg));
                    }
                    for f in &mut e.rec.files {
                        if f.state == FileState::Failed {
                            f.state = FileState::Pending;
                            f.set_error(None);
                            store::update_file(conn, &e.rec.id, f)?;
                        }
                    }
                    e.rec.state = JobState::Queued;
                    e.rec.set_error(None);
                    touch(&mut e.rec);
                    store::update_job(conn, &e.rec)?;
                    let _ = self.inner.events.send(state_event(&e.rec));
                }
                JobState::Queued | JobState::Running | JobState::Verifying => return Ok(()),
                s => return Err(NanoError::InvalidInput(format!("cannot resume a {s} download"))),
            }
        }
        self.inner.schedule();
        Ok(())
    }

    /// Stop a job for good and delete its temp files. Files already moved into the
    /// destination stay. Returns once the temp files are gone.
    pub async fn cancel(&self, id: &JobId) -> NanoResult<()> {
        let partial = {
            let mut st = lock(&self.inner.state);
            let State { conn, jobs, .. } = &mut *st;
            let e = jobs.get_mut(id.as_str()).ok_or_else(|| not_found(id))?;
            match e.rec.state {
                JobState::Completed | JobState::Cancelled => {
                    return Err(NanoError::InvalidInput(format!("cannot cancel a {} download", e.rec.state)));
                }
                _ if e.finalizing => return Err(NanoError::NotReady("the job is finishing".into())),
                _ => {}
            }
            e.rec.state = JobState::Cancelled;
            e.rec.set_error(None);
            touch(&mut e.rec);
            store::update_job(conn, &e.rec)?;
            e.cancel.cancel();
            e.cancel = CancellationToken::new();
            let _ = self.inner.events.send(state_event(&e.rec));
            paths::job_partial_dir(&e.rec.dest_dir, &e.rec.id)
        };
        self.inner.wait_idle(Some(id)).await;
        {
            let mut st = lock(&self.inner.state);
            let State { conn, jobs, .. } = &mut *st;
            if let Some(e) = jobs.get_mut(id.as_str()) {
                for f in e.rec.files.iter_mut().filter(|f| f.state != FileState::Completed) {
                    f.state = FileState::Pending;
                    f.bytes_done = 0;
                    f.etag = None;
                    f.last_modified = None;
                    log_db(store::update_file(conn, id, f));
                }
            }
        }
        tokio::task::spawn_blocking(move || remove_partial_dir(&partial))
            .await
            .map_err(|e| NanoError::Internal(format!("cleanup task failed: {e}")))?;
        Ok(())
    }

    /// Forget a job that is not running (paused, failed, completed, cancelled). Files in
    /// the destination are kept; temp files of an unfinished job are deleted on the next
    /// `open`.
    pub async fn remove(&self, id: &JobId) -> NanoResult<()> {
        {
            let st = lock(&self.inner.state);
            let e = st.jobs.get(id.as_str()).ok_or_else(|| not_found(id))?;
            if e.rec.state.is_working() || e.finalizing {
                return Err(NanoError::InvalidInput(format!(
                    "cannot remove a {} download; pause or cancel it first",
                    e.rec.state
                )));
            }
        }
        // A just-paused job may still be flushing its last bytes.
        self.inner.wait_idle(Some(id)).await;
        let mut st = lock(&self.inner.state);
        let State { conn, jobs, .. } = &mut *st;
        let e = jobs.get(id.as_str()).ok_or_else(|| not_found(id))?;
        if e.rec.state.is_working() || e.active > 0 {
            return Err(NanoError::InvalidInput("the download was resumed meanwhile".into()));
        }
        let partial = paths::job_partial_dir(&e.rec.dest_dir, &e.rec.id);
        let stale = partial.exists().then_some(partial.as_path());
        store::delete_job(conn, id, stale)?;
        jobs.remove(id.as_str());
        let _ = self.inner.events.send(DownloadEvent::Removed { job: id.clone() });
        Ok(())
    }

    /// Supply access tokens by relative path (e.g. after a restart). Memory only.
    pub fn set_tokens(&self, id: &JobId, tokens: HashMap<String, Secret>) -> NanoResult<()> {
        let mut st = lock(&self.inner.state);
        let State { conn, jobs, .. } = &mut *st;
        let e = jobs.get_mut(id.as_str()).ok_or_else(|| not_found(id))?;
        let mut resolved = Vec::with_capacity(tokens.len());
        for (rel, token) in tokens {
            let key = paths::path_key(&rel);
            let f = e
                .rec
                .files
                .iter()
                .find(|f| paths::path_key(&f.rel_path) == key)
                .ok_or_else(|| NanoError::InvalidInput(format!("no file `{}` in this job", paths::escape(&rel))))?;
            paths::check_token_transport(&paths::validate_url(&f.url)?)?;
            resolved.push((f.index, token));
        }
        for (idx, token) in resolved {
            e.tokens.insert(idx, token);
            if let Some(f) = e.file_mut(idx)
                && !f.needs_auth
            {
                f.needs_auth = true;
                store::update_file(conn, id, f)?;
            }
        }
        Ok(())
    }

    /// Supply one access token for every file of the job that needs one.
    pub fn set_token_all(&self, id: &JobId, token: Secret) -> NanoResult<()> {
        let map: HashMap<String, Secret> = {
            let st = lock(&self.inner.state);
            let e = st.jobs.get(id.as_str()).ok_or_else(|| not_found(id))?;
            e.rec.files.iter().filter(|f| f.needs_auth).map(|f| (f.rel_path.clone(), token.clone())).collect()
        };
        if map.is_empty() {
            return Err(NanoError::InvalidInput("no file of this download needs a token".into()));
        }
        self.set_tokens(id, map)
    }

    /// Change the global throughput cap now (running downloads included).
    pub fn set_rate_limit(&self, bytes_per_sec: Option<u64>) -> NanoResult<()> {
        if bytes_per_sec == Some(0) {
            return Err(NanoError::InvalidInput("rate limit must be > 0 (or none)".into()));
        }
        self.inner.limiter.set_rate(bytes_per_sec);
        Ok(())
    }

    pub fn rate_limit(&self) -> Option<u64> {
        self.inner.limiter.rate()
    }

    /// Change the concurrency limits. Raising them starts queued files at once; lowering
    /// them lets running files finish.
    pub fn set_concurrency(&self, max_files: usize, max_files_per_job: usize) -> NanoResult<()> {
        if !(1..=MAX_CONCURRENCY).contains(&max_files) || !(1..=MAX_CONCURRENCY).contains(&max_files_per_job) {
            return Err(NanoError::InvalidInput(format!("concurrency must be 1..={MAX_CONCURRENCY}")));
        }
        {
            let mut st = lock(&self.inner.state);
            st.max_global = max_files;
            st.max_per_job = max_files_per_job;
        }
        self.inner.schedule();
        Ok(())
    }

    /// `(max_files, max_files_per_job)`.
    pub fn concurrency(&self) -> (usize, usize) {
        let st = lock(&self.inner.state);
        (st.max_global, st.max_per_job)
    }

    /// Stop every worker (temp files are flushed and kept) and wait for them. Job states
    /// stay as they are in the database, so the next `open` recovers them like after a
    /// crash.
    pub async fn shutdown(&self) {
        self.inner.begin_shutdown();
        self.inner.wait_idle(None).await;
    }
}

impl Drop for DownloadManager {
    fn drop(&mut self) {
        self.inner.begin_shutdown();
    }
}

fn check_duplicates(jobs: &HashMap<String, Entry>, rec: &JobRecord) -> NanoResult<()> {
    let urls: BTreeSet<&str> = rec.files.iter().map(|f| f.url.as_str()).collect();
    let keys: HashSet<String> = rec.files.iter().map(|f| paths::path_key(&f.rel_path)).collect();
    let mut same_dir: Vec<&Entry> =
        jobs.values().filter(|e| e.rec.state.is_active() && e.rec.dest_dir == rec.dest_dir).collect();
    same_dir.sort_by_key(|e| e.seq);
    for e in same_dir {
        let other: BTreeSet<&str> = e.rec.files.iter().map(|f| f.url.as_str()).collect();
        if other == urls {
            return Err(NanoError::InvalidInput(format!(
                "duplicate download: job {} ({}) already fetches the same files into {}",
                e.rec.id,
                e.rec.state,
                rec.dest_dir.display()
            )));
        }
        if let Some(f) = e.rec.files.iter().find(|f| keys.contains(&paths::path_key(&f.rel_path))) {
            return Err(NanoError::InvalidInput(format!(
                "conflict: job {} ({}) also writes `{}` in {}",
                e.rec.id,
                e.rec.state,
                f.rel_path,
                rec.dest_dir.display()
            )));
        }
    }
    Ok(())
}

fn spawn_ticker(inner: &Arc<Inner>) {
    let weak: Weak<Inner> = Arc::downgrade(inner);
    let stop = inner.stop.clone();
    let period = inner.cfg.progress_interval;
    inner.rt.spawn(async move {
        let mut tick = tokio::time::interval(period);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                _ = tick.tick() => {}
                () = stop.cancelled() => break,
            }
            let Some(inner) = weak.upgrade() else { break };
            inner.tick();
        }
    });
}

impl Inner {
    fn lock(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    fn emit(&self, events: Vec<DownloadEvent>) {
        for e in events {
            let _ = self.events.send(e);
        }
    }

    fn begin_shutdown(&self) {
        let mut st = self.lock();
        st.shutting_down = true;
        for e in st.jobs.values() {
            e.cancel.cancel();
        }
        drop(st);
        self.stop.cancel();
    }

    /// Wait until the job (or, with `None`, every job) has no running worker or hook.
    async fn wait_idle(&self, id: Option<&JobId>) {
        let mut rx = self.quiesce.subscribe();
        loop {
            {
                let st = self.lock();
                let idle = match id {
                    Some(id) => st.jobs.get(id.as_str()).is_none_or(|e| e.active == 0 && !e.finalizing),
                    None => st.active_total == 0 && st.jobs.values().all(|e| !e.finalizing),
                };
                if idle {
                    return;
                }
            }
            if rx.changed().await.is_err() {
                return;
            }
        }
    }

    /// Persist a change of a file's bookkeeping (no event).
    pub(crate) fn update_file(&self, job: &JobId, idx: u32, change: impl FnOnce(&mut FileRecord)) {
        let mut st = self.lock();
        let State { conn, jobs, .. } = &mut *st;
        if let Some(e) = jobs.get_mut(job.as_str())
            && let Some(f) = e.file_mut(idx)
        {
            change(f);
            log_db(store::update_file(conn, job, f));
        }
    }

    pub(crate) fn set_file_state(&self, job: &JobId, idx: u32, state: FileState) {
        let mut events = Vec::new();
        {
            let mut st = self.lock();
            let State { conn, jobs, .. } = &mut *st;
            let Some(e) = jobs.get_mut(job.as_str()) else { return };
            let Some(f) = e.file_mut(idx) else { return };
            if f.state == state {
                return;
            }
            f.state = state;
            log_db(store::update_file(conn, job, f));
            events.push(file_event(job, f));
            let derived = derive_active_state(&e.rec);
            if derived != e.rec.state {
                e.rec.state = derived;
                touch(&mut e.rec);
                log_db(store::update_job(conn, &e.rec));
                events.push(state_event(&e.rec));
            }
        }
        self.emit(events);
    }

    fn file_finished(self: &Arc<Self>, job: &JobId, idx: u32, outcome: Outcome) {
        let mut events = Vec::new();
        {
            let mut st = self.lock();
            let State { conn, jobs, active_total, shutting_down, .. } = &mut *st;
            *active_total = active_total.saturating_sub(1);
            if let Some(e) = jobs.get_mut(job.as_str()) {
                e.active = e.active.saturating_sub(1);
                e.live.remove(&idx);
                let job_state = e.rec.state;
                let mut fail_job = None;
                if let Some(f) = e.rec.files.get_mut(idx as usize) {
                    match outcome {
                        Outcome::Completed { sha256, size, reused } => {
                            f.state = FileState::Completed;
                            f.bytes_done = size;
                            f.total_size = Some(size);
                            f.sha256 = Some(sha256);
                            f.reused = reused;
                            f.set_error(None);
                        }
                        Outcome::Stopped { bytes_done } => {
                            if let Some(b) = bytes_done {
                                f.bytes_done = b;
                            }
                            f.state = FileState::Pending;
                        }
                        Outcome::Failed { reason, bytes_done } => {
                            if let Some(b) = bytes_done {
                                f.bytes_done = b;
                            }
                            f.state = FileState::Failed;
                            tracing::warn!(job = %job, file = %f.rel_path, "download failed: {}", reason.message);
                            // The job error is the file error prefixed with the file name.
                            let mut job_reason = reason.clone().with("rel_path", &f.rel_path);
                            job_reason.message = format!("{}: {}", f.rel_path, reason.message);
                            fail_job = Some(job_reason);
                            f.set_error(Some(reason));
                        }
                    }
                    if job_state == JobState::Cancelled && f.state != FileState::Completed {
                        f.state = FileState::Pending;
                        f.bytes_done = 0;
                    }
                    log_db(store::update_file(conn, job, f));
                    events.push(file_event(job, f));
                }
                if !*shutting_down {
                    if let Some(reason) = fail_job.filter(|_| job_state.is_working()) {
                        e.rec.state = JobState::Failed;
                        e.rec.set_error(Some(reason));
                        e.cancel.cancel();
                        e.cancel = CancellationToken::new();
                    } else {
                        e.rec.state = derive_active_state(&e.rec);
                    }
                    if e.rec.state != job_state {
                        touch(&mut e.rec);
                        log_db(store::update_job(conn, &e.rec));
                        events.push(state_event(&e.rec));
                    }
                }
            }
        }
        self.emit(events);
        self.quiesce.send_modify(|v| *v = v.wrapping_add(1));
        self.schedule();
    }

    /// Start as many files as the limits allow, highest priority first, FIFO within a
    /// priority; start the completion of jobs whose files are all done.
    fn schedule(self: &Arc<Self>) {
        let mut spawn = Vec::new();
        let mut finish = Vec::new();
        let mut events = Vec::new();
        {
            let mut st = self.lock();
            if st.shutting_down {
                return;
            }
            let State { conn, jobs, active_total, max_global, max_per_job, .. } = &mut *st;

            for e in jobs.values_mut() {
                if e.rec.state.is_working()
                    && e.active == 0
                    && !e.finalizing
                    && e.rec.files.iter().all(|f| f.state == FileState::Completed)
                {
                    e.finalizing = true;
                    if e.rec.state != JobState::Verifying {
                        e.rec.state = JobState::Verifying;
                        touch(&mut e.rec);
                        log_db(store::update_job(conn, &e.rec));
                        events.push(state_event(&e.rec));
                    }
                    finish.push(e.rec.id.clone());
                }
            }

            while *active_total < *max_global {
                let next = jobs
                    .values()
                    .filter(|e| {
                        e.rec.state.is_working()
                            && !e.finalizing
                            && e.active < *max_per_job
                            && e.rec.files.iter().any(|f| f.state == FileState::Pending)
                    })
                    .min_by_key(|e| (std::cmp::Reverse(e.rec.priority), e.seq))
                    .map(|e| e.rec.id.0.clone());
                let Some(key) = next else { break };
                let Some(e) = jobs.get_mut(&key) else { break };

                if e.rec.state == JobState::Queued {
                    let remaining: u64 = e
                        .rec
                        .files
                        .iter()
                        .filter(|f| f.state != FileState::Completed)
                        .map(|f| f.known_size().unwrap_or(0).saturating_sub(f.bytes_done))
                        .sum();
                    if let Err(err) = space::ensure_free(&e.rec.dest_dir, remaining, self.cfg.free_space_margin) {
                        e.rec.state = JobState::Failed;
                        e.rec.set_error(Some(err));
                        touch(&mut e.rec);
                        log_db(store::update_job(conn, &e.rec));
                        events.push(state_event(&e.rec));
                        continue;
                    }
                    e.rec.state = JobState::Running;
                    e.rec.set_error(None);
                    e.last_tick = None;
                    e.last_bytes = e.rec.bytes_done();
                    e.rec.speed_bps = None;
                    e.rec.eta_secs = None;
                    touch(&mut e.rec);
                    log_db(store::update_job(conn, &e.rec));
                    events.push(state_event(&e.rec));
                }
                let Some(f) = e.rec.files.iter_mut().find(|f| f.state == FileState::Pending) else { break };
                let url = match paths::validate_url(&f.url) {
                    Ok(u) => u,
                    Err(err) => {
                        // Only reachable with a hand-edited database.
                        f.state = FileState::Failed;
                        f.set_error(Some(ReasonDetail::from_error(&err)));
                        log_db(store::update_file(conn, &e.rec.id, f));
                        continue;
                    }
                };
                f.state = FileState::Downloading;
                f.set_error(None);
                log_db(store::update_file(conn, &e.rec.id, f));
                events.push(file_event(&e.rec.id, f));
                let live = Arc::new(AtomicU64::new(f.bytes_done));
                let task = FileTask {
                    job: e.rec.id.clone(),
                    idx: f.index,
                    url,
                    rel_path: f.rel_path.clone(),
                    dest_dir: e.rec.dest_dir.clone(),
                    expected_size: f.expected_size,
                    expected_sha: f.expected_sha256.clone(),
                    bytes_done: f.bytes_done,
                    total_size: f.total_size,
                    etag: f.etag.clone(),
                    last_modified: f.last_modified.clone(),
                    token: e.tokens.get(&f.index).cloned(),
                    cancel: e.cancel.clone(),
                    live: live.clone(),
                };
                e.live.insert(f.index, live);
                e.active += 1;
                *active_total += 1;
                let derived = derive_active_state(&e.rec);
                if derived != e.rec.state {
                    e.rec.state = derived;
                    log_db(store::update_job(conn, &e.rec));
                    events.push(state_event(&e.rec));
                }
                spawn.push(task);
            }
        }
        self.emit(events);
        for task in spawn {
            let inner = self.clone();
            self.rt.spawn(async move {
                let (job, idx) = (task.job.clone(), task.idx);
                // A panic in the worker must not leak a concurrency slot.
                let outcome = match tokio::spawn(worker::run(inner.clone(), task)).await {
                    Ok(o) => o,
                    Err(e) => Outcome::Failed {
                        reason: ReasonDetail::from_error(&NanoError::Internal(e.to_string())),
                        bytes_done: None,
                    },
                };
                inner.file_finished(&job, idx, outcome);
            });
        }
        for id in finish {
            self.finish_job(id);
        }
    }

    /// Run the completion hook (blocking thread), then mark the job `Completed`. The job
    /// stays `Verifying` in the database until the hook returned, so a crash in between
    /// runs the hook again on the next start (at-least-once).
    fn finish_job(self: &Arc<Self>, id: JobId) {
        let inner = self.clone();
        self.rt.spawn(async move {
            let rec = {
                let st = inner.lock();
                let Some(e) = st.jobs.get(id.as_str()) else { return };
                let mut rec = e.snapshot();
                rec.state = JobState::Completed;
                rec.set_error(None);
                rec
            };
            let hook = inner.hook.read().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
            let partial = paths::job_partial_dir(&rec.dest_dir, &rec.id);
            let ran = tokio::task::spawn_blocking(move || {
                remove_partial_dir(&partial);
                if let Some(hook) = hook {
                    hook.completed(&rec);
                }
            })
            .await;
            if let Err(e) = ran {
                tracing::error!(job = %id, "completion hook panicked: {e}");
            }
            let event = {
                let mut st = inner.lock();
                let State { conn, jobs, .. } = &mut *st;
                jobs.get_mut(id.as_str()).map(|e| {
                    e.finalizing = false;
                    e.rec.state = JobState::Completed;
                    e.rec.set_error(None);
                    touch(&mut e.rec);
                    log_db(store::update_job(conn, &e.rec));
                    state_event(&e.rec)
                })
            };
            inner.emit(event.into_iter().collect());
            inner.quiesce.send_modify(|v| *v = v.wrapping_add(1));
        });
    }

    /// Progress events with a smoothed speed and an ETA for every running job.
    fn tick(&self) {
        let mut events = Vec::new();
        {
            let mut st = self.lock();
            let now = Instant::now();
            for e in st.jobs.values_mut() {
                if !matches!(e.rec.state, JobState::Running | JobState::Verifying) {
                    continue;
                }
                let snap = e.snapshot();
                let bytes = snap.bytes_done();
                let total = snap.total_bytes();
                if let Some(last) = e.last_tick {
                    let dt = now.duration_since(last).as_secs_f64();
                    if dt > 0.0 {
                        let sample = bytes.saturating_sub(e.last_bytes) as f64 / dt;
                        let speed = e.rec.speed_bps.map_or(sample, |s| SPEED_ALPHA * sample + (1.0 - SPEED_ALPHA) * s);
                        e.rec.speed_bps = Some(speed);
                        e.rec.eta_secs = total.filter(|_| speed > 0.0).map(|t| t.saturating_sub(bytes) as f64 / speed);
                    }
                }
                e.last_tick = Some(now);
                e.last_bytes = bytes;
                events.push(DownloadEvent::Progress {
                    job: e.rec.id.clone(),
                    bytes_done: bytes,
                    total,
                    speed_bps: e.rec.speed_bps.unwrap_or(0.0),
                    eta_secs: e.rec.eta_secs,
                });
            }
        }
        self.emit(events);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paths::PARTIAL_DIR;

    #[test]
    fn config_is_validated() {
        assert!(validate_config(&DownloadConfig::default()).is_ok());
        let bad = [
            DownloadConfig { max_concurrent_files: 0, ..Default::default() },
            DownloadConfig { max_files_per_job: 0, ..Default::default() },
            DownloadConfig { rate_limit: Some(0), ..Default::default() },
        ];
        for c in bad {
            assert_eq!(validate_config(&c).unwrap_err().code(), "config_invalid");
        }
    }

    #[test]
    fn remove_partial_dir_only_touches_job_dirs() {
        let dir = tempfile::tempdir().unwrap();
        let victim = dir.path().join("keep");
        std::fs::create_dir_all(victim.join("x")).unwrap();
        remove_partial_dir(&victim);
        assert!(victim.exists());
        let job = dir.path().join(PARTIAL_DIR).join(uuid::Uuid::new_v4().to_string());
        std::fs::create_dir_all(job.join("sub")).unwrap();
        std::fs::write(job.join("sub/a.part"), b"x").unwrap();
        remove_partial_dir(&job);
        assert!(!job.exists());
        assert!(!dir.path().join(PARTIAL_DIR).exists());
    }

    #[test]
    fn open_requires_a_runtime() {
        let dir = tempfile::tempdir().unwrap();
        let err = DownloadManager::open(&dir.path().join("d.db"), DownloadConfig::default()).unwrap_err();
        assert_eq!(err.code(), "internal");
    }

    #[test]
    fn manager_is_send_and_sync() {
        fn check<T: Send + Sync>() {}
        check::<DownloadManager>();
    }
}

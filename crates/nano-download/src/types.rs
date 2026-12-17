//! Public data types: requests, persisted records, states, configuration and events.

use nano_core::{JobId, ReasonDetail, ReasonParams};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::PathBuf;
use std::time::Duration;

/// Lifecycle of a download job.
///
/// `Queued → Running ⇄ Verifying → Completed`; `Paused` and `Failed` can be resumed
/// (back to `Queued`); `Cancelled` and `Completed` are final.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    Queued,
    Running,
    Paused,
    /// No byte is being downloaded; at least one file is being hashed (a re-used file or
    /// the end of a download).
    Verifying,
    Completed,
    Failed,
    Cancelled,
}

impl JobState {
    pub fn as_str(self) -> &'static str {
        match self {
            JobState::Queued => "queued",
            JobState::Running => "running",
            JobState::Paused => "paused",
            JobState::Verifying => "verifying",
            JobState::Completed => "completed",
            JobState::Failed => "failed",
            JobState::Cancelled => "cancelled",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "queued" => JobState::Queued,
            "running" => JobState::Running,
            "paused" => JobState::Paused,
            "verifying" => JobState::Verifying,
            "completed" => JobState::Completed,
            "failed" => JobState::Failed,
            "cancelled" => JobState::Cancelled,
            _ => return None,
        })
    }

    /// The job owns (or will own) temp files and may still write into its destination.
    /// Two such jobs must not target the same files.
    pub fn is_active(self) -> bool {
        matches!(self, JobState::Queued | JobState::Running | JobState::Verifying | JobState::Paused)
    }

    /// Workers may be running for this job.
    pub(crate) fn is_working(self) -> bool {
        matches!(self, JobState::Queued | JobState::Running | JobState::Verifying)
    }
}

impl fmt::Display for JobState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// State of one file inside a job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileState {
    /// Waiting for a worker (also: paused or interrupted, with `bytes_done` kept).
    Pending,
    Downloading,
    /// Hashing: an already-present file, or the end of a download.
    Verifying,
    Completed,
    Failed,
}

impl FileState {
    pub fn as_str(self) -> &'static str {
        match self {
            FileState::Pending => "pending",
            FileState::Downloading => "downloading",
            FileState::Verifying => "verifying",
            FileState::Completed => "completed",
            FileState::Failed => "failed",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "pending" => FileState::Pending,
            "downloading" => FileState::Downloading,
            "verifying" => FileState::Verifying,
            "completed" => FileState::Completed,
            "failed" => FileState::Failed,
            _ => return None,
        })
    }
}

impl fmt::Display for FileState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A credential that lives only in memory: never stored in SQLite, never printed by
/// `Debug`, never logged.
#[derive(Clone)]
pub struct Secret(String);

impl Secret {
    pub fn new(value: impl Into<String>) -> Self {
        Secret(value.into())
    }

    pub(crate) fn expose(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for Secret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Secret(***)")
    }
}

/// Signs download URLs right before each HTTP request (S3 SigV4 presigned GET): the job
/// keeps the unsigned URL (in memory and in the database) and every attempt, including a
/// resume after a restart, gets a fresh short-lived signature. A signed URL is never stored,
/// logged or put into an error.
pub trait UrlSigner: Send + Sync + fmt::Debug {
    /// The URL to request instead of `url`, or `None` when this signer does not cover it.
    fn sign(&self, url: &reqwest::Url) -> Option<reqwest::Url>;
}

/// One file to download.
#[derive(Debug, Clone)]
pub struct FileRequest {
    /// `http://` or `https://` URL. Credentials must not be part of the URL (they would be
    /// persisted); use `bearer_token`.
    pub url: String,
    /// Plain relative path under the job's destination directory, `/`-separated
    /// (`model.safetensors`, `onnx/model.onnx`).
    pub rel_path: String,
    /// Size announced by the source; a different size from the server or on disk fails
    /// the file.
    pub expected_size: Option<u64>,
    /// Lower-case or upper-case hex SHA-256; checked while streaming.
    pub sha256: Option<String>,
    /// Sent as `Authorization: Bearer …`. Memory only.
    pub bearer_token: Option<Secret>,
}

impl FileRequest {
    pub fn new(url: impl Into<String>, rel_path: impl Into<String>) -> Self {
        FileRequest {
            url: url.into(),
            rel_path: rel_path.into(),
            expected_size: None,
            sha256: None,
            bearer_token: None,
        }
    }

    pub fn size(mut self, bytes: u64) -> Self {
        self.expected_size = Some(bytes);
        self
    }

    pub fn sha256(mut self, hex: impl Into<String>) -> Self {
        self.sha256 = Some(hex.into());
        self
    }

    pub fn bearer(mut self, token: Secret) -> Self {
        self.bearer_token = Some(token);
        self
    }
}

/// A job: a set of files that together make one artefact (usually a model).
#[derive(Debug, Clone)]
pub struct DownloadRequest {
    /// Human-readable name (UI, logs).
    pub name: String,
    /// Caller's reference (e.g. a hub model ref). Opaque to the download manager; stored
    /// and returned as-is.
    pub model_ref: serde_json::Value,
    /// Absolute destination directory; created if missing. Any drive or volume.
    pub dest_dir: PathBuf,
    pub files: Vec<FileRequest>,
    /// Higher runs first; FIFO among equal priorities.
    pub priority: i32,
}

impl DownloadRequest {
    pub fn new(name: impl Into<String>, dest_dir: impl Into<PathBuf>, files: Vec<FileRequest>) -> Self {
        DownloadRequest {
            name: name.into(),
            model_ref: serde_json::Value::Null,
            dest_dir: dest_dir.into(),
            files,
            priority: 0,
        }
    }
}

/// Persisted state of one file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FileRecord {
    pub index: u32,
    pub url: String,
    pub rel_path: String,
    pub expected_size: Option<u64>,
    pub expected_sha256: Option<String>,
    /// Size reported by the server (or `expected_size`) once known.
    pub total_size: Option<u64>,
    /// Bytes on disk that are known to be durable (checkpointed), or live progress in
    /// snapshots of a running file.
    pub bytes_done: u64,
    pub etag: Option<String>,
    pub last_modified: Option<String>,
    pub state: FileState,
    /// The request carried a bearer token. The token itself is not persisted: after a
    /// restart the job waits in `Paused` until the caller supplies it again.
    pub needs_auth: bool,
    /// The file was already present with the expected SHA-256 and was not downloaded.
    pub reused: bool,
    /// SHA-256 of the completed file.
    pub sha256: Option<String>,
    pub error: Option<String>,
    /// Stable code of `error` for translation (`download.*`, `error.*`; see
    /// [`crate::reasons::TEMPLATES`]). `None` when there is no error, or for an error
    /// recorded by a build without codes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_code: Option<String>,
    /// Values of `error` by name.
    #[serde(default, skip_serializing_if = "ReasonParams::is_empty")]
    pub error_params: ReasonParams,
}

impl FileRecord {
    /// Set (or clear) the error with its code and params.
    pub(crate) fn set_error(&mut self, reason: Option<ReasonDetail>) {
        (self.error, self.error_code, self.error_params) = split(reason);
    }

    /// Best known size: what the server said, else what the caller expected.
    pub fn known_size(&self) -> Option<u64> {
        self.total_size.or(self.expected_size)
    }
}

/// Persisted state of a job plus live progress figures.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobRecord {
    pub id: JobId,
    pub name: String,
    pub model_ref: serde_json::Value,
    pub dest_dir: PathBuf,
    pub priority: i32,
    pub state: JobState,
    pub error: Option<String>,
    /// Stable code of `error` (see [`FileRecord::error_code`]). A job that failed because
    /// of one file carries that file's code and params plus `rel_path`, and its text is
    /// `<rel_path>: <file error text>`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_code: Option<String>,
    #[serde(default, skip_serializing_if = "ReasonParams::is_empty")]
    pub error_params: ReasonParams,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
    pub files: Vec<FileRecord>,
    /// Smoothed throughput (EWMA) while running; not persisted.
    pub speed_bps: Option<f64>,
    /// Estimated time left at `speed_bps`; not persisted.
    pub eta_secs: Option<f64>,
}

/// `(error, error_code, error_params)` of an optional reason.
fn split(reason: Option<ReasonDetail>) -> (Option<String>, Option<String>, ReasonParams) {
    match reason {
        Some(r) => (Some(r.message), Some(r.code), r.params),
        None => (None, None, ReasonParams::new()),
    }
}

impl JobRecord {
    /// Set (or clear) the error with its code and params.
    pub(crate) fn set_error(&mut self, reason: Option<ReasonDetail>) {
        (self.error, self.error_code, self.error_params) = split(reason);
    }

    pub fn bytes_done(&self) -> u64 {
        self.files.iter().map(|f| f.bytes_done).sum()
    }

    /// Total size if every file's size is known.
    pub fn total_bytes(&self) -> Option<u64> {
        self.files.iter().map(FileRecord::known_size).sum()
    }
}

/// Retries of transient failures (timeouts, connection resets, 5xx, 408, 429).
#[derive(Debug, Clone)]
pub struct RetryPolicy {
    /// Consecutive failed attempts before the file (and the job) fails. An attempt that
    /// moved at least 1 MiB resets the counter, so a long download survives sporadic drops.
    pub max_attempts: u32,
    pub base_delay: Duration,
    pub max_delay: Duration,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        RetryPolicy { max_attempts: 6, base_delay: Duration::from_millis(500), max_delay: Duration::from_secs(60) }
    }
}

/// Download manager configuration.
#[derive(Debug, Clone)]
pub struct DownloadConfig {
    /// Files downloaded at once across all jobs.
    pub max_concurrent_files: usize,
    /// Files downloaded at once within one job.
    pub max_files_per_job: usize,
    /// Global throughput cap in bytes per second; `None` = unlimited.
    pub rate_limit: Option<u64>,
    /// After a restart, interrupted jobs go back to the queue (`true`) or wait in `Paused`.
    pub auto_resume: bool,
    pub retry: RetryPolicy,
    /// Free space kept on the destination volume on top of the remaining bytes.
    pub free_space_margin: u64,
    pub connect_timeout: Duration,
    /// No byte for this long ⇒ transient error (retried with resume).
    pub read_timeout: Duration,
    /// Period of `Progress` events and the speed/ETA estimate.
    pub progress_interval: Duration,
    /// Period of `fsync` + persisted `bytes_done` while streaming. What was written since
    /// the last checkpoint is re-downloaded after a crash.
    pub checkpoint_interval: Duration,
    /// Honour `HTTP(S)_PROXY` environment variables.
    pub use_env_proxy: bool,
    pub user_agent: String,
    /// Restarts from zero per file (validator changed, range not satisfiable) before the
    /// file fails; guards against a source that changes on every request.
    pub max_restarts: u32,
}

impl Default for DownloadConfig {
    fn default() -> Self {
        DownloadConfig {
            max_concurrent_files: 3,
            max_files_per_job: 2,
            rate_limit: None,
            auto_resume: true,
            retry: RetryPolicy::default(),
            free_space_margin: 512 << 20,
            connect_timeout: Duration::from_secs(20),
            read_timeout: Duration::from_secs(60),
            progress_interval: Duration::from_millis(500),
            checkpoint_interval: Duration::from_secs(2),
            use_env_proxy: true,
            user_agent: format!("jafari-nano-download/{}", env!("CARGO_PKG_VERSION")),
            max_restarts: 3,
        }
    }
}

/// Events broadcast to subscribers (API SSE, UI). A slow subscriber may miss events
/// (`RecvError::Lagged`) and should re-read the state with `get`/`list`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DownloadEvent {
    /// The job changed state. For `Completed` it is sent after the completion hook ran.
    State {
        job: JobId,
        state: JobState,
        error: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        error_code: Option<String>,
        #[serde(skip_serializing_if = "ReasonParams::is_empty")]
        error_params: ReasonParams,
    },
    FileState {
        job: JobId,
        index: u32,
        rel_path: String,
        state: FileState,
        reused: bool,
        error: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        error_code: Option<String>,
        #[serde(skip_serializing_if = "ReasonParams::is_empty")]
        error_params: ReasonParams,
    },
    Progress {
        job: JobId,
        bytes_done: u64,
        total: Option<u64>,
        speed_bps: f64,
        eta_secs: Option<f64>,
    },
    /// The record was removed with `remove`.
    Removed {
        job: JobId,
    },
}

/// Called once per job when every file is in place and verified. Wave B registers the
/// model in the library through it. Runs on a blocking thread.
pub trait OnComplete: Send + Sync {
    fn completed(&self, job: &JobRecord);
}

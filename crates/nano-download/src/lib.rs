//! # nano-download
//!
//! Jafari Download Manager (ТЗ-3 §6): the queue the daemon hosts for model downloads.
//! Wave B wires it into the HTTP API, CLI and UI; this crate is the engine.
//!
//! - **Queue**: jobs (sets of files) persisted in SQLite (`dl_*` tables of `nano.db`),
//!   global and per-job concurrency limits, priority then FIFO order.
//! - **Resume**: temp files `<dest>/.jafari-partial/<job>/<file>.part`, HTTP `Range` with
//!   `If-Range` (ETag / Last-Modified); a full `200` or a changed validator restarts the
//!   file from zero. Transient errors (timeouts, resets, 5xx, 408/429) are retried with
//!   exponential backoff; 401/403/404 fail at once with a clear message.
//! - **Integrity**: bodies are streamed to disk (never held in RAM); SHA-256 is computed
//!   while streaming (the existing prefix is re-hashed on resume); size and hash are
//!   checked before an fsynced atomic rename into place.
//! - **Safety**: destination-relative paths are plain relative paths on every OS; free
//!   space is checked before a job starts; access tokens live only in memory; URLs that need
//!   a signature (S3 SigV4) are signed per request by a [`UrlSigner`] and stored unsigned.
//! - **Recovery**: on [`DownloadManager::open`] interrupted jobs are re-queued (or
//!   paused), and temp files of removed jobs are deleted (only inside `.jafari-partial`).
//!
//! Progress and state changes are broadcast as [`DownloadEvent`]s; a completed job is
//! handed to the [`OnComplete`] hook.

mod limiter;
mod manager;
pub mod paths;
pub mod reasons;
mod space;
mod store;
mod types;
mod worker;

pub use manager::{DownloadManager, MAX_FILES_PER_JOB};
pub use nano_core::JobId;
pub use types::{
    DownloadConfig, DownloadEvent, DownloadRequest, FileRecord, FileRequest, FileState, JobRecord, JobState,
    OnComplete, RetryPolicy, Secret, UrlSigner,
};

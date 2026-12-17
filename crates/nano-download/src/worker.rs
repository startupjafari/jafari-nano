//! Download of one file: resume, retries, streaming hash, verification, atomic rename.
//!
//! Invariants:
//! - Memory per worker is bounded (one network chunk + a 1 MiB write buffer + a 1 MiB
//!   hash buffer); a file is never held in RAM.
//! - `Progress::hasher` always covers exactly the first `Progress::offset` bytes of the
//!   `.part` file, and after every attempt the file length equals `offset`.
//! - The persisted `bytes_done` is only advanced after `fsync`, so after a crash the
//!   `.part` file holds at least that many good bytes; anything beyond is truncated.
//! - The final file appears only through a rename of a verified, fsynced `.part`.

use crate::manager::Inner;
use crate::paths;
use crate::space;
use crate::types::{FileState, Secret};
use futures_util::StreamExt;
use nano_core::JobId;
use reqwest::header::{self, HeaderMap};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use tokio::io::{AsyncSeekExt, AsyncWriteExt};
use tokio_util::sync::CancellationToken;

const WRITE_BUFFER: usize = 1 << 20;
const HASH_BUFFER: usize = 1 << 20;
/// An attempt that moved this much resets the retry counter.
const PROGRESS_RESETS_RETRIES: u64 = 1 << 20;
const MAX_VALIDATOR_LEN: usize = 512;
const MAX_ERROR_CHAIN: usize = 1024;

/// Everything a worker needs, copied out of the job record when it starts.
#[derive(Debug)]
pub(crate) struct FileTask {
    pub job: JobId,
    pub idx: u32,
    pub url: reqwest::Url,
    pub rel_path: String,
    /// Canonical destination directory.
    pub dest_dir: PathBuf,
    pub expected_size: Option<u64>,
    pub expected_sha: Option<String>,
    pub bytes_done: u64,
    pub total_size: Option<u64>,
    pub etag: Option<String>,
    pub last_modified: Option<String>,
    pub token: Option<Secret>,
    pub cancel: CancellationToken,
    pub live: Arc<AtomicU64>,
}

#[derive(Debug)]
pub(crate) enum Outcome {
    Completed {
        sha256: String,
        size: u64,
        reused: bool,
    },
    /// Paused, cancelled or shut down. `bytes_done` is the durable length of the `.part`.
    Stopped {
        bytes_done: Option<u64>,
    },
    Failed {
        message: String,
        bytes_done: Option<u64>,
    },
}

#[derive(Debug)]
enum Fail {
    Stopped,
    Transient {
        msg: String,
        retry_after: Option<Duration>,
    },
    /// Start the file again from byte zero (the source changed or refused the range).
    Restart(String),
    Fatal {
        msg: String,
        delete_part: bool,
    },
}

impl Fail {
    fn fatal(msg: impl Into<String>) -> Self {
        Fail::Fatal { msg: msg.into(), delete_part: false }
    }

    fn transient(msg: impl Into<String>) -> Self {
        Fail::Transient { msg: msg.into(), retry_after: None }
    }
}

struct Progress {
    offset: u64,
    hasher: Sha256,
    total: Option<u64>,
    etag: Option<String>,
    last_modified: Option<String>,
}

fn failed(message: impl Into<String>, bytes_done: Option<u64>) -> Outcome {
    Outcome::Failed { message: message.into(), bytes_done }
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::with_capacity(bytes.len() * 2), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

pub(crate) async fn run(inner: Arc<Inner>, t: FileTask) -> Outcome {
    let final_path = match paths::final_path(&t.dest_dir, &t.rel_path) {
        Ok(p) => p,
        Err(e) => return failed(e.to_string(), None),
    };
    let part = match paths::part_path(&t.dest_dir, &t.job, &t.rel_path) {
        Ok(p) => p,
        Err(e) => return failed(e.to_string(), None),
    };

    // 1. A file already in place with the expected hash is not downloaded again.
    if t.bytes_done == 0
        && let Some(sha) = &t.expected_sha
        && let Ok(meta) = tokio::fs::metadata(&final_path).await
        && meta.is_file()
        && t.expected_size.is_none_or(|s| s == meta.len())
    {
        inner.set_file_state(&t.job, t.idx, FileState::Verifying);
        match hash_prefix(final_path.clone(), meta.len(), t.cancel.clone()).await {
            Ok(Some(h)) => {
                let actual = hex(&h.finalize());
                if &actual == sha {
                    t.live.store(meta.len(), Ordering::Relaxed);
                    return Outcome::Completed { sha256: actual, size: meta.len(), reused: true };
                }
                tracing::info!(job = %t.job, file = %t.rel_path, "existing file differs from the expected hash; downloading");
            }
            Ok(None) => return Outcome::Stopped { bytes_done: Some(0) },
            Err(e) => tracing::warn!(job = %t.job, file = %t.rel_path, "cannot hash existing file: {e}"),
        }
        inner.set_file_state(&t.job, t.idx, FileState::Downloading);
    }

    // 2. Temp file: keep the durable prefix, re-hash it.
    if let Some(parent) = part.parent()
        && let Err(e) = tokio::fs::create_dir_all(parent).await
    {
        return failed(format!("cannot create {}: {e}", parent.display()), None);
    }
    if let Err(msg) = ensure_inside(&t.dest_dir, &part).await {
        return failed(msg, None);
    }
    let mut p = Progress {
        offset: 0,
        hasher: Sha256::new(),
        total: t.total_size.or(t.expected_size),
        etag: t.etag.clone(),
        last_modified: t.last_modified.clone(),
    };
    let on_disk = tokio::fs::metadata(&part).await.map(|m| m.len()).unwrap_or(0);
    let mut offset = on_disk.min(t.bytes_done);
    if p.total.is_some_and(|total| offset > total) {
        offset = 0;
    }
    if offset > 0 {
        inner.set_file_state(&t.job, t.idx, FileState::Verifying);
        match hash_prefix(part.clone(), offset, t.cancel.clone()).await {
            Ok(Some(h)) => {
                p.hasher = h;
                p.offset = offset;
            }
            Ok(None) => return Outcome::Stopped { bytes_done: Some(t.bytes_done) },
            Err(e) => tracing::warn!(job = %t.job, file = %t.rel_path, "cannot re-hash partial file, restarting: {e}"),
        }
        inner.set_file_state(&t.job, t.idx, FileState::Downloading);
    }
    if p.offset == 0 {
        p.etag = None;
        p.last_modified = None;
    }
    if let Err(e) = truncate(&part, p.offset).await {
        return failed(format!("cannot prepare {}: {e}", part.display()), None);
    }
    t.live.store(p.offset, Ordering::Relaxed);

    // 3. Transfer with retries.
    let retry = &inner.cfg.retry;
    let mut attempts = 0u32;
    let mut restarts = 0u32;
    loop {
        if t.cancel.is_cancelled() {
            return Outcome::Stopped { bytes_done: Some(p.offset) };
        }
        let before = p.offset;
        match attempt(&inner, &t, &part, &mut p).await {
            Ok(()) => break,
            Err(Fail::Stopped) => return Outcome::Stopped { bytes_done: Some(p.offset) },
            Err(Fail::Restart(why)) => {
                restarts += 1;
                if restarts > inner.cfg.max_restarts {
                    let _ = tokio::fs::remove_file(&part).await;
                    return failed(format!("{why}; gave up after {} restarts", restarts - 1), Some(0));
                }
                tracing::info!(job = %t.job, file = %t.rel_path, "restarting from zero: {why}");
                p = Progress {
                    offset: 0,
                    hasher: Sha256::new(),
                    total: t.expected_size,
                    etag: None,
                    last_modified: None,
                };
                if let Err(e) = truncate(&part, 0).await {
                    return failed(format!("cannot truncate {}: {e}", part.display()), None);
                }
                t.live.store(0, Ordering::Relaxed);
                inner.update_file(&t.job, t.idx, |f| {
                    f.bytes_done = 0;
                    f.total_size = t.expected_size;
                    f.etag = None;
                    f.last_modified = None;
                });
            }
            Err(Fail::Transient { msg, retry_after }) => {
                if p.offset.saturating_sub(before) >= PROGRESS_RESETS_RETRIES {
                    attempts = 0;
                }
                attempts += 1;
                if attempts >= retry.max_attempts.max(1) {
                    return failed(format!("{msg} (gave up after {attempts} attempts)"), Some(p.offset));
                }
                let delay = retry_after.unwrap_or_else(|| backoff(retry.base_delay, attempts)).min(retry.max_delay);
                tracing::warn!(job = %t.job, file = %t.rel_path, attempt = attempts, "transient error, retrying in {delay:?}: {msg}");
                tokio::select! {
                    () = tokio::time::sleep(delay) => {}
                    () = t.cancel.cancelled() => return Outcome::Stopped { bytes_done: Some(p.offset) },
                }
            }
            Err(Fail::Fatal { msg, delete_part }) => {
                if delete_part {
                    let _ = tokio::fs::remove_file(&part).await;
                    return failed(msg, Some(0));
                }
                return failed(msg, Some(p.offset));
            }
        }
    }

    // 4. Verify size and hash.
    inner.set_file_state(&t.job, t.idx, FileState::Verifying);
    let size = p.offset;
    let wanted = t.expected_size.or(p.total);
    if let Some(want) = wanted
        && size != want
    {
        let _ = tokio::fs::remove_file(&part).await;
        return failed(format!("size mismatch for {}: expected {want} bytes, got {size}", t.rel_path), Some(0));
    }
    let actual = hex(&p.hasher.finalize());
    if let Some(expected) = &t.expected_sha
        && expected != &actual
    {
        let _ = tokio::fs::remove_file(&part).await;
        return failed(format!("SHA-256 mismatch for {}: expected {expected}, actual {actual}", t.rel_path), Some(0));
    }

    // 5. Move into place.
    if let Some(parent) = final_path.parent()
        && let Err(e) = tokio::fs::create_dir_all(parent).await
    {
        return failed(format!("cannot create {}: {e}", parent.display()), Some(size));
    }
    if let Err(msg) = ensure_inside(&t.dest_dir, &final_path).await {
        return failed(msg, Some(size));
    }
    if let Err(e) = tokio::fs::rename(&part, &final_path).await {
        return failed(format!("cannot move the file into {}: {e}", final_path.display()), Some(size));
    }
    if let Some(parent) = final_path.parent() {
        sync_dir(parent).await;
    }
    Outcome::Completed { sha256: actual, size, reused: false }
}

/// One HTTP request and its body.
async fn attempt(inner: &Inner, t: &FileTask, part: &Path, p: &mut Progress) -> Result<(), Fail> {
    // Signed per attempt (S3 presigned GET); errors below name `t.url`, never this one.
    let mut req = inner.client.get(inner.request_url(&t.url)).header(header::ACCEPT_ENCODING, "identity");
    if let Some(token) = &t.token {
        req = req.bearer_auth(token.expose());
    }
    if p.offset > 0 {
        req = req.header(header::RANGE, format!("bytes={}-", p.offset));
        // Weak ETags are not allowed in If-Range (RFC 9110 §13.1.5).
        let validator = p.etag.as_deref().filter(|e| !e.starts_with("W/")).or(p.last_modified.as_deref());
        if let Some(v) = validator {
            req = req.header(header::IF_RANGE, v);
        }
    }
    let resp = tokio::select! {
        r = req.send() => r.map_err(classify)?,
        () = t.cancel.cancelled() => return Err(Fail::Stopped),
    };
    let status = resp.status().as_u16();
    let headers = resp.headers();
    let new_etag = header_str(headers, &header::ETAG);
    let new_lm = header_str(headers, &header::LAST_MODIFIED);

    let total = match status {
        206 => {
            let Some(range) = parse_content_range(headers) else {
                return Err(Fail::Restart("206 response without a valid Content-Range".into()));
            };
            if range.start != p.offset {
                return Err(Fail::Restart(format!("server resumed at byte {} instead of {}", range.start, p.offset)));
            }
            let changed = match (&p.etag, &new_etag) {
                (Some(old), Some(new)) => old != new,
                _ => matches!((&p.last_modified, &new_lm), (Some(old), Some(new)) if old != new),
            };
            if changed {
                return Err(Fail::Restart("the file changed on the server".into()));
            }
            range.total
        }
        200 => {
            if p.offset > 0 {
                tracing::info!(job = %t.job, file = %t.rel_path, "full response instead of a range; restarting from zero");
                p.offset = 0;
                p.hasher = Sha256::new();
                t.live.store(0, Ordering::Relaxed);
            }
            resp.content_length()
        }
        416 => {
            return if p.offset > 0 && p.total == Some(p.offset) {
                Ok(())
            } else {
                Err(Fail::Restart("range not satisfiable".into()))
            };
        }
        401 | 403 => {
            return Err(Fail::fatal(format!(
                "HTTP {status}: access denied — the file requires authentication or the model is gated \
                 (supply a valid access token and accept the model's terms on the hub)"
            )));
        }
        404 | 410 => {
            return Err(Fail::fatal(format!("HTTP {status}: file not found at {}", paths::redact_url(&t.url))));
        }
        408 | 429 | 500..=599 => {
            return Err(Fail::Transient { msg: format!("HTTP {status}"), retry_after: retry_after(headers) });
        }
        _ => return Err(Fail::fatal(format!("unexpected HTTP status {status}"))),
    };

    if let (Some(expected), Some(reported)) = (t.expected_size, total)
        && expected != reported
    {
        return Err(Fail::Fatal {
            msg: format!("size mismatch for {}: expected {expected} bytes, server reports {reported}", t.rel_path),
            delete_part: true,
        });
    }
    if total.is_some() {
        p.total = total;
    }
    if new_etag.is_some() || new_lm.is_some() || p.offset == 0 {
        p.etag = new_etag;
        p.last_modified = new_lm;
    }
    {
        let (offset, total, etag, lm) = (p.offset, p.total, p.etag.clone(), p.last_modified.clone());
        inner.update_file(&t.job, t.idx, move |f| {
            f.bytes_done = offset;
            f.total_size = total;
            f.etag = etag;
            f.last_modified = lm;
        });
    }
    if t.expected_size.is_none()
        && let Some(total) = p.total
    {
        space::ensure_free(&t.dest_dir, total.saturating_sub(p.offset), inner.cfg.free_space_margin)
            .map_err(|e| Fail::fatal(e.to_string()))?;
    }

    // Stream the body into the temp file.
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(part)
        .map_err(|e| Fail::fatal(format!("cannot open {}: {e}", part.display())))?;
    let mut file = tokio::fs::File::from_std(file);
    let prepared = async {
        file.set_len(p.offset).await?;
        file.seek(std::io::SeekFrom::Start(p.offset)).await.map(|_| ())
    }
    .await;
    prepared.map_err(|e| Fail::fatal(format!("cannot prepare {}: {e}", part.display())))?;
    let mut w = tokio::io::BufWriter::with_capacity(WRITE_BUFFER, file);
    let limit = p.total.or(t.expected_size);
    let checkpoint_every = inner.cfg.checkpoint_interval;
    let mut last_checkpoint = Instant::now();
    let mut stream = resp.bytes_stream();
    let streamed: Result<(), Fail> = 'stream: loop {
        let item = tokio::select! {
            biased;
            () = t.cancel.cancelled() => break Err(Fail::Stopped),
            item = stream.next() => item,
        };
        let chunk = match item {
            None => break Ok(()),
            Some(Err(e)) => {
                break Err(Fail::transient(format!("download interrupted: {}", error_chain(&e.without_url()))));
            }
            Some(Ok(chunk)) => chunk,
        };
        if let Some(limit) = limit
            && p.offset + chunk.len() as u64 > limit
        {
            break Err(Fail::Fatal {
                msg: format!("server sent more than the expected {limit} bytes for {}", t.rel_path),
                delete_part: true,
            });
        }
        // Wait for the rate limiter *before* writing, in slices, so progress (and what a
        // pause keeps) follows the cap smoothly even when the network delivers big chunks.
        for slice in chunk.chunks(inner.limiter.slice_len()) {
            if !inner.limiter.acquire(slice.len(), &t.cancel).await {
                break 'stream Err(Fail::Stopped);
            }
            if let Err(e) = w.write_all(slice).await {
                break 'stream Err(Fail::fatal(format!("cannot write {}: {e}", part.display())));
            }
            p.hasher.update(slice);
            p.offset += slice.len() as u64;
            t.live.store(p.offset, Ordering::Relaxed);
        }
        if last_checkpoint.elapsed() >= checkpoint_every {
            // Without a known size nothing above bounds the body: a server that streams
            // forever would fill the volume. Keep the free-space margin while streaming.
            if limit.is_none()
                && let Err(f) = unknown_size_guard(&t.dest_dir, inner.cfg.free_space_margin)
            {
                break Err(f);
            }
            if let Err(e) = flush_sync(&mut w).await {
                break Err(Fail::fatal(format!("cannot write {}: {e}", part.display())));
            }
            let offset = p.offset;
            inner.update_file(&t.job, t.idx, move |f| f.bytes_done = offset);
            last_checkpoint = Instant::now();
        }
    };
    // Leave the temp file consistent with `offset` whatever happened, and make it durable
    // before recording it.
    if let Err(e) = flush_sync(&mut w).await {
        return Err(Fail::fatal(format!("cannot write {}: {e}", part.display())));
    }
    let offset = p.offset;
    inner.update_file(&t.job, t.idx, move |f| f.bytes_done = offset);
    streamed?;
    if let Some(total) = p.total
        && p.offset < total
    {
        return Err(Fail::transient(format!("connection closed at {} of {total} bytes", p.offset)));
    }
    Ok(())
}

/// A body of unknown size stops (and its temp file goes) once the destination volume
/// gets below the free-space margin.
fn unknown_size_guard(dest: &Path, margin: u64) -> Result<(), Fail> {
    space::ensure_free(dest, 0, margin).map_err(|e| Fail::Fatal {
        msg: format!("the server sent a body of unknown size and the disk is filling up: {e}"),
        delete_part: true,
    })
}

async fn flush_sync(w: &mut tokio::io::BufWriter<tokio::fs::File>) -> std::io::Result<()> {
    w.flush().await?;
    w.get_ref().sync_data().await
}

/// Exponential backoff with ±25 % jitter (so many clients do not retry in lockstep).
fn backoff(base: Duration, attempt: u32) -> Duration {
    let exp = base.saturating_mul(1u32 << attempt.saturating_sub(1).min(16));
    let jitter = 0.75 + 0.5 * (uuid::Uuid::new_v4().as_u128() as u16 as f64 / f64::from(u16::MAX));
    exp.mul_f64(jitter)
}

/// Transport errors are retried, except a malformed request or a redirect loop.
///
/// `reqwest::Error`'s `Display` ends with `for url (<full URL>)` — the URL after
/// redirects, i.e. often a signed CDN or presigned object-store URL. The message is
/// stored in the job, sent to API clients and logged, so the URL is cut off here.
fn classify(e: reqwest::Error) -> Fail {
    let (builder, redirect) = (e.is_builder(), e.is_redirect());
    let e = e.without_url();
    let msg = error_chain(&e);
    if builder || redirect { Fail::fatal(msg) } else { Fail::transient(msg) }
}

/// `Display` of an error and its sources, bounded.
fn error_chain(e: &(dyn std::error::Error + 'static)) -> String {
    let mut s = e.to_string();
    let mut cur = e.source();
    while let Some(src) = cur {
        s.push_str(": ");
        s.push_str(&src.to_string());
        cur = src.source();
    }
    if s.len() > MAX_ERROR_CHAIN {
        let mut end = MAX_ERROR_CHAIN;
        while !s.is_char_boundary(end) {
            end -= 1;
        }
        s.truncate(end);
        s.push('…');
    }
    s
}

fn header_str(headers: &HeaderMap, name: &header::HeaderName) -> Option<String> {
    let v = headers.get(name)?.to_str().ok()?.trim();
    (!v.is_empty() && v.len() <= MAX_VALIDATOR_LEN).then(|| v.to_string())
}

/// `Retry-After` in seconds (the HTTP-date form is ignored; backoff applies then).
fn retry_after(headers: &HeaderMap) -> Option<Duration> {
    let secs: u64 = headers.get(header::RETRY_AFTER)?.to_str().ok()?.trim().parse().ok()?;
    Some(Duration::from_secs(secs))
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ContentRange {
    pub start: u64,
    pub end: u64,
    pub total: Option<u64>,
}

/// `Content-Range: bytes <start>-<end>/<total|*>`.
pub(crate) fn parse_content_range(headers: &HeaderMap) -> Option<ContentRange> {
    parse_content_range_str(headers.get(header::CONTENT_RANGE)?.to_str().ok()?)
}

pub(crate) fn parse_content_range_str(v: &str) -> Option<ContentRange> {
    let rest = v.trim().strip_prefix("bytes ")?;
    let (range, total) = rest.split_once('/')?;
    let (start, end) = range.split_once('-')?;
    let start: u64 = start.trim().parse().ok()?;
    let end: u64 = end.trim().parse().ok()?;
    let total = match total.trim() {
        "*" => None,
        t => Some(t.parse::<u64>().ok()?),
    };
    if end < start || total.is_some_and(|t| end >= t) {
        return None;
    }
    Some(ContentRange { start, end, total })
}

/// SHA-256 of the first `len` bytes of `path` on a blocking thread; `None` if cancelled.
async fn hash_prefix(path: PathBuf, len: u64, cancel: CancellationToken) -> std::io::Result<Option<Sha256>> {
    let joined = tokio::task::spawn_blocking(move || -> std::io::Result<Option<Sha256>> {
        let mut f = std::fs::File::open(&path)?.take(len);
        let mut h = Sha256::new();
        let mut buf = vec![0u8; HASH_BUFFER];
        let mut seen = 0u64;
        loop {
            if cancel.is_cancelled() {
                return Ok(None);
            }
            let n = f.read(&mut buf)?;
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
            seen += n as u64;
        }
        if seen != len {
            return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "file is shorter than expected"));
        }
        Ok(Some(h))
    })
    .await;
    joined.map_err(|e| std::io::Error::other(e.to_string()))?
}

async fn truncate(path: &Path, len: u64) -> std::io::Result<()> {
    let f = tokio::fs::OpenOptions::new().write(true).create(true).truncate(false).open(path).await?;
    f.set_len(len).await?;
    f.sync_all().await
}

/// A pre-existing symlink inside the destination must not redirect writes elsewhere.
async fn ensure_inside(dest: &Path, path: &Path) -> Result<(), String> {
    let parent = path.parent().ok_or_else(|| format!("{} has no parent directory", path.display()))?;
    let real =
        tokio::fs::canonicalize(parent).await.map_err(|e| format!("cannot resolve {}: {e}", parent.display()))?;
    if !real.starts_with(dest) {
        return Err(format!("{} resolves outside the destination directory (symlink?)", path.display()));
    }
    // The file itself: opening `x.part` → `/home/u/.bashrc` would truncate and overwrite
    // the link's target.
    match tokio::fs::symlink_metadata(path).await {
        Ok(m) if m.file_type().is_symlink() => Err(format!("{} is a symbolic link", path.display())),
        _ => Ok(()),
    }
}

/// Make a rename durable (Unix needs an fsync of the directory; Windows has no such call).
async fn sync_dir(dir: &Path) {
    #[cfg(unix)]
    if let Ok(d) = tokio::fs::File::open(dir).await {
        let _ = d.sync_all().await;
    }
    #[cfg(not(unix))]
    let _ = dir;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn content_range_parsing() {
        assert_eq!(
            parse_content_range_str("bytes 10-19/20"),
            Some(ContentRange { start: 10, end: 19, total: Some(20) })
        );
        assert_eq!(parse_content_range_str("bytes 0-0/*"), Some(ContentRange { start: 0, end: 0, total: None }));
        for bad in ["", "bytes", "bytes 5-4/10", "bytes 0-10/10", "items 0-1/2", "bytes a-b/c", "bytes */10"] {
            assert_eq!(parse_content_range_str(bad), None, "{bad}");
        }
    }

    #[test]
    fn backoff_grows_and_is_capped_by_shift() {
        let b = Duration::from_millis(100);
        let d1 = backoff(b, 1);
        let d4 = backoff(b, 4);
        assert!(d1 >= Duration::from_millis(75) && d1 <= Duration::from_millis(125), "{d1:?}");
        assert!(d4 >= Duration::from_millis(600) && d4 <= Duration::from_millis(1000), "{d4:?}");
        let _ = backoff(b, u32::MAX);
    }

    #[test]
    fn unknown_size_guard_keeps_the_margin() {
        let dir = tempfile::tempdir().unwrap();
        assert!(unknown_size_guard(dir.path(), 0).is_ok());
        match unknown_size_guard(dir.path(), u64::MAX / 2) {
            Err(Fail::Fatal { msg, delete_part }) => assert!(delete_part && msg.contains("unknown size"), "{msg}"),
            _ => panic!("a full volume must stop the download"),
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn temp_file_symlink_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().canonicalize().unwrap().join("dest");
        std::fs::create_dir_all(&dest).unwrap();
        let victim = dir.path().join("victim");
        std::fs::write(&victim, "keep").unwrap();
        let part = dest.join("x.part");
        std::os::unix::fs::symlink(&victim, &part).unwrap();
        assert!(ensure_inside(&dest, &part).await.unwrap_err().contains("symbolic link"));
        assert!(ensure_inside(&dest, &dest.join("y.part")).await.is_ok());
        assert_eq!(std::fs::read_to_string(&victim).unwrap(), "keep");
    }

    #[test]
    fn hex_is_lowercase() {
        assert_eq!(hex(&[0, 15, 255]), "000fff");
    }

    #[tokio::test]
    async fn hash_prefix_checks_length_and_cancel() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x");
        std::fs::write(&p, b"hello world").unwrap();
        let h = hash_prefix(p.clone(), 5, CancellationToken::new()).await.unwrap().unwrap();
        assert_eq!(hex(&h.finalize()), hex(&Sha256::digest(b"hello")));
        assert!(hash_prefix(p.clone(), 50, CancellationToken::new()).await.is_err());
        let c = CancellationToken::new();
        c.cancel();
        assert!(hash_prefix(p, 5, c).await.unwrap().is_none());
    }
}

//! One daemon per data directory, and how client commands find it.
//!
//! - `<data_dir>/daemon.lock`: held (exclusive `flock`/`LockFileEx` via `std::fs::File::try_lock`)
//!   by `serve` for its whole life. The OS releases it when the process dies, so a stale
//!   `daemon.json` after a crash is detected and never trusted.
//! - `<data_dir>/daemon.json` (mode 0600): pid, address, start time; written after the
//!   listener is bound, removed on clean exit.
//!
//! Client mode: model-needing commands use the daemon when one is running (so a model is
//! never loaded twice), otherwise they run in-process. `JAFARI_NANO_URL` points at a
//! specific (possibly remote) daemon instead; `JAFARI_NANO_API_KEY` is sent as the bearer key.

use crate::err;
use crate::i18n::catalog::daemon as m;
use nano_client::{ClientError, DaemonInfo, NanoClient};
use nano_core::{NanoConfig, NanoError, NanoResult};
use std::fs::{File, OpenOptions, TryLockError};
use std::path::{Path, PathBuf};
use std::time::Duration;

pub const LOCK_FILE: &str = "daemon.lock";
pub const URL_ENV: &str = "JAFARI_NANO_URL";
pub const KEY_ENV: &str = "JAFARI_NANO_API_KEY";

/// The held lock. Dropping it releases the data directory.
#[derive(Debug)]
pub struct DaemonLock {
    _file: File,
    info_path: PathBuf,
}

fn open_lock(data_dir: &Path) -> NanoResult<File> {
    std::fs::create_dir_all(data_dir)?;
    let mut o = OpenOptions::new();
    o.create(true).truncate(false).read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o600);
    }
    Ok(o.open(data_dir.join(LOCK_FILE))?)
}

impl DaemonLock {
    /// Take the lock or fail with `resource_exhausted` naming the running daemon. The
    /// holder's pid is written into the lock file (`stop` signals exactly that process).
    pub fn acquire(data_dir: &Path) -> NanoResult<DaemonLock> {
        let mut file = open_lock(data_dir)?;
        match file.try_lock() {
            Ok(()) => {
                use std::io::Write;
                file.set_len(0)?;
                file.write_all(std::process::id().to_string().as_bytes())?;
                file.sync_all()?;
                Ok(DaemonLock { _file: file, info_path: DaemonInfo::path(data_dir) })
            }
            Err(TryLockError::WouldBlock) => {
                let who = DaemonInfo::read(data_dir)
                    .ok()
                    .flatten()
                    .map(|i| format!(" (pid {}, {})", i.pid, i.address))
                    .unwrap_or_default();
                Err(NanoError::ResourceExhausted(err!(m::ALREADY_RUNNING, dir = data_dir.display(), who = who)))
            }
            Err(TryLockError::Error(e)) => Err(NanoError::Io(e)),
        }
    }

    /// Publish `daemon.json` (atomic replace, mode 0600).
    pub fn publish(&self, info: &DaemonInfo) -> NanoResult<()> {
        let body = serde_json::to_vec_pretty(info).map_err(|e| NanoError::Internal(e.to_string()))?;
        write_private(&self.info_path, &body)
    }
}

impl Drop for DaemonLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.info_path);
    }
}

pub fn write_private(path: &Path, body: &[u8]) -> NanoResult<()> {
    use std::io::Write;
    let tmp = path.with_extension("tmp");
    let mut o = OpenOptions::new();
    o.create(true).truncate(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o600);
    }
    let mut f = o.open(&tmp)?;
    f.write_all(body)?;
    f.sync_all()?;
    drop(f);
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Whether some process holds the daemon lock of `data_dir`.
pub fn lock_held(data_dir: &Path) -> bool {
    if !data_dir.join(LOCK_FILE).exists() {
        return false;
    }
    match open_lock(data_dir) {
        Ok(f) => match f.try_lock() {
            Ok(()) => {
                let _ = f.unlock();
                false
            }
            Err(TryLockError::WouldBlock) => true,
            Err(TryLockError::Error(_)) => false,
        },
        Err(_) => false,
    }
}

/// Pid written into the lock file by its current holder (meaningful while the lock is held).
pub fn lock_pid(data_dir: &Path) -> Option<u32> {
    std::fs::read_to_string(data_dir.join(LOCK_FILE)).ok()?.trim().parse().ok()
}

/// The running daemon of this data directory: `daemon.json` whose lock is held.
pub fn running(data_dir: &Path) -> Option<DaemonInfo> {
    let info = DaemonInfo::read(data_dir).ok().flatten()?;
    lock_held(data_dir).then_some(info)
}

pub fn api_key() -> Option<String> {
    std::env::var(KEY_ENV).ok().filter(|k| !k.trim().is_empty())
}

/// A daemon to talk to, if any: `JAFARI_NANO_URL` (must answer), else the local daemon of
/// the data directory (must answer `/health` within 2 s; a hung daemon is an error, never
/// a reason to load a second copy of the model in-process).
pub async fn connect(cfg: &NanoConfig) -> NanoResult<Option<(NanoClient, Option<DaemonInfo>)>> {
    if let Ok(url) = std::env::var(URL_ENV)
        && !url.trim().is_empty()
    {
        let c = NanoClient::new(url.trim(), api_key()).map_err(from_client)?;
        health(&c).await?;
        return Ok(Some((c, None)));
    }
    let Some(info) = running(&cfg.data_dir()) else {
        return Ok(None);
    };
    let c = NanoClient::from_daemon(&info, api_key()).map_err(from_client)?;
    health(&c).await.map_err(|e| {
        NanoError::NotReady(err!(
            m::NO_ANSWER_HOLDS_DIR,
            pid = info.pid,
            address = info.address,
            error = crate::output::human_error(&e)
        ))
    })?;
    Ok(Some((c, Some(info))))
}

/// A daemon that does not answer `/health` within 2 s is not ready (exit 7), whether the
/// connection was refused or never completed: Windows retries SYNs to a closed loopback
/// port for about 2 s instead of refusing at once.
async fn health(c: &NanoClient) -> NanoResult<()> {
    match tokio::time::timeout(Duration::from_secs(2), c.health()).await {
        Ok(r) => r.map(|_| ()).map_err(from_client),
        Err(_) => Err(NanoError::NotReady(err!(m::NO_HEALTH, url = c.base_url()))),
    }
}

/// Strip the `Display` prefix the server already added (`invalid input: ...`).
fn strip<'a>(msg: &'a str, prefix: &str) -> &'a str {
    msg.strip_prefix(prefix).unwrap_or(msg)
}

fn not_found_kind(msg: &str) -> &'static str {
    const KINDS: [&str; 11] =
        ["model", "job", "request", "route", "document", "collection", "embedder", "runtime", "file", "agent", "run"];
    let first = msg.split_whitespace().next().unwrap_or("");
    KINDS.iter().find(|k| **k == first).copied().unwrap_or("resource")
}

/// Map a client error back to the engine's error type so exit codes and `--json` errors
/// are identical in client and in-process mode.
pub fn from_client(e: ClientError) -> NanoError {
    match e {
        // A localizable reason (image input: `vision.*`) is shown in the user's language.
        ClientError::Api { code, message, reason: Some(r), .. } if code == "invalid_input" && r["code"].is_string() => {
            let en = strip(&message, "invalid input: ").to_string();
            NanoError::InvalidInput(crate::i18n::remember(en, crate::commands::reasons::text(&r)))
        }
        ClientError::Api { status, code, message, retry_after_secs, .. } => match code.as_str() {
            "invalid_input" | "not_applicable" => {
                NanoError::InvalidInput(strip(&message, "invalid input: ").to_string())
            }
            "not_found" => {
                let id = message.split('`').nth(1).unwrap_or(&message).to_string();
                NanoError::NotFound { kind: not_found_kind(&message), id }
            }
            "resource_exhausted" => NanoError::ResourceExhausted(strip(&message, "resource limit: ").to_string()),
            "unsupported" => NanoError::Unsupported(strip(&message, "unsupported: ").to_string()),
            "backend_error" => NanoError::backend("daemon", message),
            "timeout" => NanoError::Timeout(0),
            "cancelled" => NanoError::Cancelled,
            "integrity_failed" => NanoError::Integrity(strip(&message, "integrity check failed: ").to_string()),
            // A license decision, not an access problem: the message already says what to do.
            "license_confirmation_required" => NanoError::PermissionDenied(message),
            "permission_denied" if message.starts_with("license ") => NanoError::PermissionDenied(message),
            // Only a missing or rejected API key (401) is fixed by setting one; other refusals
            // (gated upstream repositories, paths outside the allowed dirs, admin-only routes)
            // already say what to do.
            "permission_denied" if status == 401 => NanoError::PermissionDenied(err!(
                m::SET_KEY_HINT,
                detail = strip(&message, "permission denied: "),
                env = KEY_ENV
            )),
            "permission_denied" => NanoError::PermissionDenied(strip(&message, "permission denied: ").to_string()),
            "rate_limited" => NanoError::RateLimited { retry_after_ms: retry_after_secs.unwrap_or(1) * 1000 },
            "not_ready" => NanoError::NotReady(strip(&message, "not ready: ").to_string()),
            _ => NanoError::Internal(message),
        },
        ClientError::Connect { url, message } => NanoError::NotReady(err!(m::CANNOT_REACH, url = url, error = message)),
        ClientError::Timeout => NanoError::Timeout(0),
        ClientError::Transport(m) => NanoError::backend("http", m),
        ClientError::Decode(e) => NanoError::Internal(err!(m::BAD_RESPONSE, error = e)),
        ClientError::Config(m) => NanoError::InvalidInput(m),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lock_is_exclusive_and_released_on_drop() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!lock_held(dir.path()));
        let lock = DaemonLock::acquire(dir.path()).unwrap();
        assert!(lock_held(dir.path()));
        let info = DaemonInfo {
            pid: 1,
            address: "http://127.0.0.1:1".into(),
            bind: "127.0.0.1".into(),
            port: 1,
            started_at: 0,
            version: "x".into(),
            auth_required: false,
        };
        lock.publish(&info).unwrap();
        assert_eq!(running(dir.path()), Some(info));
        let e = DaemonLock::acquire(dir.path()).unwrap_err();
        assert_eq!(e.code(), "resource_exhausted");
        assert!(e.to_string().contains("pid 1"));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(DaemonInfo::path(dir.path())).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        drop(lock);
        assert!(!lock_held(dir.path()));
        assert!(DaemonInfo::read(dir.path()).unwrap().is_none(), "daemon.json removed");
    }

    #[test]
    fn client_errors_keep_exit_codes() {
        let e = from_client(ClientError::Api {
            status: 404,
            code: "not_found".into(),
            message: "model `qwen` not found".into(),
            retryable: false,
            request_id: None,
            retry_after_secs: None,
            reason: None,
        });
        assert_eq!(e.to_string(), "model `qwen` not found");
        assert_eq!(e.exit_code(), 4);
        let e = from_client(ClientError::Api {
            status: 400,
            code: "invalid_input".into(),
            message: "invalid input: bad".into(),
            retryable: false,
            request_id: None,
            retry_after_secs: None,
            reason: None,
        });
        assert_eq!(e.to_string(), "invalid input: bad");
        let e = from_client(ClientError::Connect { url: "http://x".into(), message: "refused".into() });
        assert_eq!(e.code(), "not_ready");
        let api_at = |status: u16, code: &str, message: &str| ClientError::Api {
            status,
            code: code.into(),
            message: message.into(),
            retryable: false,
            request_id: None,
            retry_after_secs: None,
            reason: None,
        };
        let api = |code: &str, message: &str| api_at(409, code, message);
        let e = from_client(api("license_confirmation_required", "license requires confirmation for `merge`: x"));
        assert_eq!(e.code(), "permission_denied");
        assert!(!e.to_string().contains("api-keys"), "no API-key hint for license decisions: {e}");
        let e = from_client(api("permission_denied", "license forbids `merge`: y"));
        assert!(!e.to_string().contains("api-keys"));
        let e = from_client(api_at(401, "permission_denied", "missing API key"));
        assert!(e.to_string().contains("api-keys"), "a missing key gets the hint: {e}");
        let gated = "permission denied: org/model is gated or private: set the source's token variable";
        let e = from_client(api_at(403, "permission_denied", gated));
        assert_eq!(e.code(), "permission_denied");
        assert!(!e.to_string().contains("api-keys"), "an upstream refusal is not about the daemon key: {e}");
    }
}

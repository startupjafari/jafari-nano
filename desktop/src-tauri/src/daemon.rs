//! Daemon management: find a running `jafari-nano serve`, or start one as a sidecar and
//! stop it on exit — only if this Desktop started it (TD-007: one daemon per user; CLI
//! and Desktop are clients).
//!
//! Discovery order:
//! 1. our own sidecar, if alive;
//! 2. `<data_dir>/daemon.json` (written by `serve`), confirmed by `GET /health`;
//! 3. the configured port on 127.0.0.1 (a daemon with another data dir).

use crate::paths::{self, ConfigSubset, Env, ProcessEnv};
use crate::probe;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

const HEALTH_TIMEOUT: Duration = Duration::from_millis(1500);
const START_TIMEOUT: Duration = Duration::from_secs(45);
const STOP_GRACE: Duration = Duration::from_secs(15);
const LOG_LINES: usize = 200;

/// Variables that locate the config file and data dir: the sidecar gets exactly the
/// values the shell resolved them from (a no-op with the real process environment).
const CHILD_ENV: &[&str] = &["HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "APPDATA"];

/// `<data_dir>/daemon.json` (`nano-client::daemon::DaemonInfo`).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct DaemonInfo {
    pub pid: u32,
    pub address: String,
    #[serde(default)]
    pub bind: String,
    #[serde(default)]
    pub port: u16,
    #[serde(default)]
    pub started_at: i64,
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub auth_required: bool,
}

impl DaemonInfo {
    /// `Ok(None)` when absent; a stale file (daemon died) is returned as is — callers
    /// confirm with `/health`.
    pub fn read(data_dir: &Path) -> Result<Option<DaemonInfo>, String> {
        match std::fs::read(data_dir.join(paths::DAEMON_FILE)) {
            Ok(bytes) => serde_json::from_slice(&bytes).map(Some).map_err(|e| format!("daemon.json: {e}")),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(format!("daemon.json: {e}")),
        }
    }
}

/// What the UI sees (`src/daemon/bridge.ts::DaemonState`).
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct DaemonState {
    pub status: Status,
    pub address: Option<String>,
    pub owner: Option<Owner>,
    pub pid: Option<u32>,
    pub version: Option<String>,
    pub auth_required: bool,
    pub data_dir: Option<String>,
    pub binary: Option<String>,
    pub error: Option<String>,
    pub log: Vec<String>,
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    Running,
    Stopped,
    Error,
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Owner {
    /// Started by this Desktop; stopped when it exits.
    Sidecar,
    /// Found running (CLI, service manager, another Desktop); never stopped by us.
    External,
}

type Log = Arc<Mutex<VecDeque<String>>>;

#[derive(Debug)]
struct Sidecar {
    child: Child,
    address: Option<String>,
}

#[derive(Debug, Default)]
struct Inner {
    sidecar: Option<Sidecar>,
    last_error: Option<String>,
}

/// Owns the sidecar process (if any). Shared by the Tauri commands and the exit hook.
#[derive(Debug)]
pub struct DaemonManager {
    inner: Mutex<Inner>,
    log: Log,
    env: Box<dyn Env + Send + Sync>,
    current_exe: Option<PathBuf>,
}

impl Default for DaemonManager {
    fn default() -> Self {
        DaemonManager::new(Box::new(ProcessEnv), std::env::current_exe().ok())
    }
}

impl std::fmt::Debug for dyn Env + Send + Sync {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Env")
    }
}

fn normalize(url: &str) -> String {
    url.trim().trim_end_matches('/').to_string()
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

fn push_log(log: &Log, line: String) {
    let mut g = lock(log);
    if g.len() == LOG_LINES {
        g.pop_front();
    }
    g.push_back(line);
}

fn spawn_reader(stream: impl Read + Send + 'static, log: Log) {
    std::thread::spawn(move || {
        for line in BufReader::new(stream).lines() {
            match line {
                Ok(l) => push_log(&log, l),
                Err(_) => break,
            }
        }
    });
}

impl DaemonManager {
    pub fn new(env: Box<dyn Env + Send + Sync>, current_exe: Option<PathBuf>) -> Self {
        DaemonManager { inner: Mutex::new(Inner::default()), log: Arc::default(), env, current_exe }
    }

    fn config(&self) -> ConfigSubset {
        paths::read_config(self.env.as_ref())
    }

    fn binary(&self) -> Option<PathBuf> {
        paths::find_binary(self.env.as_ref(), self.current_exe.as_deref())
    }

    pub fn log_lines(&self) -> Vec<String> {
        lock(&self.log).iter().cloned().collect()
    }

    fn base_state(&self, data_dir: &Path) -> DaemonState {
        DaemonState {
            status: Status::Stopped,
            address: None,
            owner: None,
            pid: None,
            version: None,
            auth_required: false,
            data_dir: Some(data_dir.display().to_string()),
            binary: self.binary().map(|b| b.display().to_string()),
            error: None,
            log: Vec::new(),
        }
    }

    /// Reap a sidecar that exited on its own; record why.
    fn reap(&self, inner: &mut Inner) {
        if let Some(sc) = inner.sidecar.as_mut()
            && let Ok(Some(status)) = sc.child.try_wait()
        {
            inner.last_error = Some(format!("демон (sidecar) завершился: {status}"));
            inner.sidecar = None;
        }
    }

    /// Where is the daemon, if anywhere.
    pub fn status(&self) -> DaemonState {
        let cfg = self.config();
        let data_dir = paths::data_dir(self.env.as_ref(), &cfg);
        let mut st = self.base_state(&data_dir);
        let mut inner = lock(&self.inner);
        self.reap(&mut inner);
        let sidecar_pid = inner.sidecar.as_ref().map(|s| s.child.id());
        let sidecar_addr = inner.sidecar.as_ref().and_then(|s| s.address.clone());

        // daemon.json carries the real address (`serve --port 0`, another bind) and the
        // auth flag; a non-loopback address in it is never followed.
        let info = match DaemonInfo::read(&data_dir) {
            Ok(Some(i)) if probe::is_loopback_url(&i.address) => Some(i),
            Ok(Some(i)) => {
                st.error = Some(format!("daemon.json указывает на не-loopback адрес {}: игнорируется", i.address));
                None
            }
            Ok(None) => None,
            Err(e) => {
                st.error = Some(e);
                None
            }
        };
        let info_addr = info.as_ref().map(|i| normalize(&i.address));
        let mut candidates: Vec<String> = Vec::new();
        for a in [
            sidecar_addr.clone(),
            info_addr.clone(),
            Some(format!("http://127.0.0.1:{}", paths::api_port(self.env.as_ref(), &cfg))),
        ]
        .into_iter()
        .flatten()
        {
            if !candidates.contains(&a) {
                candidates.push(a);
            }
        }

        for addr in candidates {
            let Some(h) = probe::health(&addr, HEALTH_TIMEOUT) else { continue };
            let file = info.as_ref().filter(|_| info_addr.as_deref() == Some(addr.as_str()));
            let ours = match (sidecar_pid, file) {
                (None, _) => false,
                (Some(sp), Some(i)) => i.pid == sp,
                (Some(_), None) => sidecar_addr.as_deref() == Some(addr.as_str()),
            };
            st.status = Status::Running;
            st.owner = Some(if ours { Owner::Sidecar } else { Owner::External });
            st.pid = file.map(|i| i.pid).or(if ours { sidecar_pid } else { None });
            st.version = Some(h.version);
            st.auth_required = file.is_some_and(|i| i.auth_required);
            st.address = Some(addr);
            st.error = None;
            break;
        }
        if st.status != Status::Running {
            st.error = st.error.or_else(|| inner.last_error.clone());
            if inner.sidecar.is_some() {
                // Alive but not answering yet (still starting) or wedged.
                st.owner = Some(Owner::Sidecar);
                st.pid = sidecar_pid;
            }
        }
        if inner.sidecar.is_some() || st.status != Status::Running {
            st.log = self.log_lines();
        }
        st
    }

    /// Connect to a running daemon, or start `jafari-nano serve` and wait until it
    /// answers `/health` (or exits, or the timeout passes).
    pub fn start(&self) -> DaemonState {
        let st = self.status();
        if st.status == Status::Running {
            return st;
        }
        let Some(bin) = self.binary() else {
            let mut st = st;
            st.status = Status::Error;
            st.error = Some(
                "бинарник jafari-nano не найден: положите его рядом с Desktop, в PATH или укажите JAFARI_NANO_BIN"
                    .into(),
            );
            return st;
        };
        let cfg = self.config();
        let port = paths::api_port(self.env.as_ref(), &cfg);
        {
            let mut inner = lock(&self.inner);
            if inner.sidecar.is_none() {
                lock(&self.log).clear();
                let data_dir = paths::data_dir(self.env.as_ref(), &cfg);
                let mut cmd = Command::new(&bin);
                cmd.arg("serve");
                // The child resolves its config from the same environment the shell used
                // to find daemon.json…
                for key in CHILD_ENV {
                    match self.env.var(key) {
                        Some(v) => cmd.env(key, v),
                        None => cmd.env_remove(key),
                    };
                }
                // …and is pinned to the data dir and port the shell watches, with the
                // Desktop origins allowed (the webview is a cross-origin client).
                cmd.env("JAFARI_NANO_ENGINE__DATA_DIR", &data_dir)
                    .env("JAFARI_NANO_API__PORT", port.to_string())
                    .env("JAFARI_NANO_API__CORS_ORIGINS", paths::cors_env_value(&cfg))
                    .stdin(Stdio::null())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped());
                #[cfg(windows)]
                {
                    use std::os::windows::process::CommandExt;
                    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
                    cmd.creation_flags(CREATE_NO_WINDOW);
                }
                match cmd.spawn() {
                    Ok(mut child) => {
                        if let Some(out) = child.stdout.take() {
                            spawn_reader(out, self.log.clone());
                        }
                        if let Some(err) = child.stderr.take() {
                            spawn_reader(err, self.log.clone());
                        }
                        inner.last_error = None;
                        inner.sidecar = Some(Sidecar { child, address: Some(format!("http://127.0.0.1:{port}")) });
                    }
                    Err(e) => {
                        drop(inner);
                        let mut st = self.status();
                        st.status = Status::Error;
                        st.error = Some(format!("не удалось запустить {}: {e}", bin.display()));
                        return st;
                    }
                }
            }
        }
        let deadline = Instant::now() + START_TIMEOUT;
        loop {
            let st = self.status();
            if st.status == Status::Running {
                return st;
            }
            if lock(&self.inner).sidecar.is_none() {
                // Exited during startup: the reason is in the log.
                let mut st = st;
                st.status = Status::Error;
                return st;
            }
            if Instant::now() >= deadline {
                let mut st = st;
                st.status = Status::Error;
                st.error = Some(format!("демон не ответил на /health за {} с", START_TIMEOUT.as_secs()));
                return st;
            }
            std::thread::sleep(Duration::from_millis(250));
        }
    }

    /// Stop the sidecar (graceful SIGTERM, then kill). A daemon we did not start is left
    /// alone and the state says so.
    pub fn stop(&self) -> DaemonState {
        let sidecar = lock(&self.inner).sidecar.take();
        match sidecar {
            Some(sc) => {
                let report = terminate(sc.child);
                let mut st = self.status();
                if st.status != Status::Running {
                    st.error = Some(report);
                }
                st
            }
            None => {
                let mut st = self.status();
                if st.status == Status::Running {
                    st.error = Some(
                        "демон запущен не из Desktop: остановите его там, где запускали (jafari-nano stop)".into(),
                    );
                }
                st
            }
        }
    }

    /// Exit hook: stop the sidecar only.
    pub fn shutdown(&self) {
        if let Some(sc) = lock(&self.inner).sidecar.take() {
            let _ = terminate(sc.child);
        }
    }

    /// Test hook: whether a sidecar is held.
    pub fn has_sidecar(&self) -> bool {
        lock(&self.inner).sidecar.is_some()
    }
}

impl Drop for DaemonManager {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Ask the process to exit (SIGTERM on Unix: `serve` drains requests and unloads models,
/// as `jafari-nano stop` does), wait up to [`STOP_GRACE`], then kill it. On Windows there
/// is no SIGTERM for a windowless console process: the tree is killed with
/// `taskkill /T /F` (as `jafari-nano stop` does), so llama-server children go too.
fn terminate(mut child: Child) -> String {
    if let Ok(Some(status)) = child.try_wait() {
        return format!("демон уже завершился: {status}");
    }
    #[cfg(unix)]
    {
        let sent = Command::new("kill")
            .arg("-TERM")
            .arg(child.id().to_string())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success());
        if sent {
            let deadline = Instant::now() + STOP_GRACE;
            while Instant::now() < deadline {
                if let Ok(Some(status)) = child.try_wait() {
                    return format!("демон остановлен: {status}");
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let _ = Command::new("taskkill")
            .args(["/PID", &child.id().to_string(), "/T", "/F"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW)
            .status();
    }
    let _ = child.kill();
    match child.wait() {
        Ok(status) => format!("демон остановлен принудительно: {status}"),
        Err(e) => format!("не удалось дождаться завершения демона: {e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::ffi::OsString;

    #[derive(Debug, Default)]
    struct MapEnv(HashMap<String, String>);

    impl Env for MapEnv {
        fn var(&self, key: &str) -> Option<OsString> {
            self.0.get(key).map(OsString::from)
        }
    }

    fn manager(pairs: &[(&str, String)]) -> DaemonManager {
        let env = MapEnv(pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect());
        DaemonManager::new(Box::new(env), None)
    }

    fn free_port() -> u16 {
        std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
    }

    #[test]
    fn daemon_json_round_trip_and_staleness() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(DaemonInfo::read(dir.path()).unwrap(), None);
        std::fs::write(
            dir.path().join("daemon.json"),
            r#"{"pid":42,"address":"http://127.0.0.1:1","bind":"127.0.0.1","port":1,"started_at":0,"version":"0.1.0","auth_required":true}"#,
        )
        .unwrap();
        let info = DaemonInfo::read(dir.path()).unwrap().unwrap();
        assert_eq!(info.pid, 42);
        assert!(info.auth_required);
        // Nothing answers there: stopped, not running.
        let port = free_port();
        let m = manager(&[
            ("JAFARI_NANO_ENGINE__DATA_DIR", dir.path().display().to_string()),
            ("JAFARI_NANO_API__PORT", port.to_string()),
            ("HOME", dir.path().display().to_string()),
        ]);
        let st = m.status();
        assert_eq!(st.status, Status::Stopped);
        assert_eq!(st.owner, None);
    }

    #[test]
    fn a_running_external_daemon_is_found_and_never_stopped() {
        use std::io::Write;
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for s in l.incoming().flatten() {
                let mut s = s;
                let mut buf = [0u8; 1024];
                let _ = std::io::Read::read(&mut s, &mut buf);
                let body = r#"{"status":"ok","version":"9.9.9","uptime_secs":1}"#;
                let _ = write!(s, "HTTP/1.1 200 OK\r\ncontent-length: {}\r\n\r\n{body}", body.len());
            }
        });
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("daemon.json"),
            format!(r#"{{"pid":4242,"address":"http://127.0.0.1:{port}","bind":"127.0.0.1","port":{port},"started_at":0,"version":"9.9.9","auth_required":false}}"#),
        )
        .unwrap();
        let m = manager(&[
            ("JAFARI_NANO_ENGINE__DATA_DIR", dir.path().display().to_string()),
            ("HOME", dir.path().display().to_string()),
        ]);
        let st = m.status();
        assert_eq!(st.status, Status::Running);
        assert_eq!(st.owner, Some(Owner::External));
        assert_eq!(st.pid, Some(4242));
        assert_eq!(st.version.as_deref(), Some("9.9.9"));
        // start() connects instead of spawning a second daemon.
        let st = m.start();
        assert_eq!(st.owner, Some(Owner::External));
        assert!(!m.has_sidecar());
        // stop() refuses to touch it.
        let st = m.stop();
        assert_eq!(st.status, Status::Running);
        assert!(st.error.unwrap().contains("не из Desktop"));
    }

    #[test]
    fn non_loopback_daemon_json_is_ignored() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("daemon.json"),
            r#"{"pid":1,"address":"http://192.0.2.10:8690","bind":"0.0.0.0","port":8690,"started_at":0,"version":"x"}"#,
        )
        .unwrap();
        let m = manager(&[
            ("JAFARI_NANO_ENGINE__DATA_DIR", dir.path().display().to_string()),
            ("JAFARI_NANO_API__PORT", free_port().to_string()),
            ("HOME", dir.path().display().to_string()),
        ]);
        let st = m.status();
        assert_eq!(st.status, Status::Stopped);
        assert!(st.error.unwrap().contains("не-loopback"));
    }

    #[test]
    fn start_without_a_binary_reports_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let m = manager(&[
            ("JAFARI_NANO_ENGINE__DATA_DIR", dir.path().display().to_string()),
            ("JAFARI_NANO_API__PORT", free_port().to_string()),
            ("JAFARI_NANO_BIN", dir.path().join("missing").display().to_string()),
            ("HOME", dir.path().display().to_string()),
        ]);
        let st = m.start();
        assert_eq!(st.status, Status::Error);
        assert!(st.error.unwrap().contains("не найден"));
        assert!(!m.has_sidecar());
    }

    /// A fake `jafari-nano` that exits at once: the start fails with its output in the log
    /// and no sidecar is kept.
    #[cfg(unix)]
    #[test]
    fn a_sidecar_that_exits_is_reported_with_its_output() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let bin = dir.path().join("jafari-nano");
        std::fs::write(&bin, "#!/bin/sh\necho \"error: unknown command $1\" >&2\nexit 2\n").unwrap();
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        let m = manager(&[
            ("JAFARI_NANO_ENGINE__DATA_DIR", dir.path().display().to_string()),
            ("JAFARI_NANO_API__PORT", free_port().to_string()),
            ("JAFARI_NANO_BIN", bin.display().to_string()),
            ("HOME", dir.path().display().to_string()),
        ]);
        let st = m.start();
        assert_eq!(st.status, Status::Error);
        assert!(!m.has_sidecar());
        // The reader thread may lag the exit by a moment.
        let deadline = Instant::now() + Duration::from_secs(2);
        while m.log_lines().is_empty() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(m.log_lines().iter().any(|l| l.contains("unknown command serve")), "{:?}", m.log_lines());
    }

    /// The real `jafari-nano serve` as a sidecar, in a throwaway data dir and config home:
    /// found through daemon.json (pid = our child), owned, stopped gracefully on `stop()`
    /// (daemon.json removed by the daemon itself). Run with
    /// `JAFARI_NANO_TEST_BIN=/path/to/jafari-nano cargo test -- --ignored`.
    #[test]
    #[ignore = "needs a built jafari-nano binary in JAFARI_NANO_TEST_BIN"]
    fn real_serve_as_a_sidecar() {
        let Some(bin) = std::env::var_os("JAFARI_NANO_TEST_BIN") else {
            panic!("set JAFARI_NANO_TEST_BIN");
        };
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().display().to_string();
        let port = free_port();
        // Explicit: the platform default (XDG, Application Support, %LOCALAPPDATA%) differs.
        let data_dir = dir.path().join("data/jafari-nano");
        let m = manager(&[
            ("JAFARI_NANO_BIN", std::path::PathBuf::from(bin).display().to_string()),
            ("HOME", home.clone()),
            ("XDG_CONFIG_HOME", format!("{home}/config")),
            ("XDG_DATA_HOME", format!("{home}/data")),
            ("JAFARI_NANO_ENGINE__DATA_DIR", data_dir.display().to_string()),
            ("JAFARI_NANO_API__PORT", port.to_string()),
        ]);
        let st = m.start();
        assert_eq!(st.status, Status::Running, "{st:?}");
        assert_eq!(st.owner, Some(Owner::Sidecar));
        assert_eq!(st.address.as_deref(), Some(format!("http://127.0.0.1:{port}").as_str()));
        let info = DaemonInfo::read(&data_dir).unwrap().expect("serve writes daemon.json");
        assert_eq!(Some(info.pid), st.pid, "daemon.json pid is our child");
        // A second start connects instead of spawning.
        assert_eq!(m.start().pid, st.pid);
        let st = m.stop();
        assert_ne!(st.status, Status::Running, "{st:?}");
        // Unix: SIGTERM → graceful stop, the daemon removes daemon.json itself. Windows:
        // `taskkill /T /F` (no drain), daemon.json stays and is recognised as stale.
        #[cfg(unix)]
        assert!(DaemonInfo::read(&data_dir).unwrap().is_none(), "serve removes daemon.json on a graceful stop");
        assert_ne!(m.status().status, Status::Running, "the stopped sidecar is not found again");
        assert!(m.log_lines().iter().any(|l| l.contains("listening on")), "{:?}", m.log_lines());
    }

    /// A fake daemon that serves `/health` until SIGTERM: started as a sidecar, owned,
    /// then stopped gracefully by `stop()`.
    #[cfg(unix)]
    #[test]
    fn a_sidecar_is_owned_and_stopped() {
        use std::os::unix::fs::PermissionsExt;
        // Needs python3 for a tiny HTTP server; skip quietly where absent.
        if Command::new("python3").arg("--version").output().is_err() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let port = free_port();
        let bin = dir.path().join("jafari-nano");
        let script = format!(
            r#"#!/bin/sh
exec python3 -I -c '
import http.server, json, signal, sys
signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        b = json.dumps({{"status": "ok", "version": "0.0.0-test", "uptime_secs": 0}}).encode()
        self.send_response(200); self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def log_message(self, *a): pass
print("serving", flush=True)
http.server.HTTPServer(("127.0.0.1", {port}), H).serve_forever()
'
"#
        );
        std::fs::write(&bin, script).unwrap();
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        let m = manager(&[
            ("JAFARI_NANO_ENGINE__DATA_DIR", dir.path().display().to_string()),
            ("JAFARI_NANO_API__PORT", port.to_string()),
            ("JAFARI_NANO_BIN", bin.display().to_string()),
            ("HOME", dir.path().display().to_string()),
        ]);
        let st = m.start();
        assert_eq!(st.status, Status::Running, "{st:?}");
        assert_eq!(st.owner, Some(Owner::Sidecar));
        assert!(m.has_sidecar());
        let st = m.stop();
        assert_ne!(st.status, Status::Running, "{st:?}");
        assert!(!m.has_sidecar());
        assert!(probe::health(&format!("http://127.0.0.1:{port}"), Duration::from_millis(300)).is_none());
    }
}

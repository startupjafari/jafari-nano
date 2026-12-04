//! `serve`, `stop`, `status`.

use crate::cli::{ServeArgs, StopArgs};
use crate::context::Context;
use crate::daemon::{self, DaemonLock};
use crate::output::{Report, Text, bytes, emit_line};
use crate::{local, rt};
use nano_api::{ApiServer, ServerOptions};
use nano_client::DaemonInfo;
use nano_core::{NanoError, NanoResult};
use serde::Serialize;
use std::path::Path;
use std::time::{Duration, Instant, SystemTime};

fn now_unix() -> i64 {
    SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64)
}

pub fn serve(ctx: &Context, args: &ServeArgs) -> NanoResult<Report> {
    let loaded = ctx.config()?;
    let mut cfg = loaded.config.clone();
    let mut origin = nano_api::admin::ConfigOrigin {
        file: loaded.file.clone(),
        sources: loaded.sources.clone(),
        ..Default::default()
    };
    if let Some(b) = &args.bind {
        cfg.api.bind = b.clone();
        origin.cli.insert("api.bind".into(), "--bind".into());
    }
    if let Some(p) = args.port {
        cfg.api.port = p;
        origin.cli.insert("api.port".into(), "--port".into());
    }
    nano_api::check_bind(&cfg)?;
    let data_dir = cfg.data_dir();
    let lock = DaemonLock::acquire(&data_dir)?;
    // Two workers: request handling is I/O-bound; inference runs in llama-server.
    let runtime = rt::multi_thread(2)?;
    let json = ctx.json;
    let result = runtime.block_on(async {
        let services = local::services_with(cfg.clone(), Some(origin))?;
        let server = ApiServer::new(services.clone(), ServerOptions::default());
        if cfg.api.require_auth && server.state().keys.active_count() == 0 {
            tracing::warn!(
                "api.require_auth = true but no API key exists: create one with `jafari-nano api-keys create <name>`"
            );
        }
        let listener = ApiServer::bind(&cfg).await?;
        let addr = listener.local_addr()?;
        let info = DaemonInfo {
            pid: std::process::id(),
            address: format!("http://{addr}"),
            bind: cfg.api.bind.clone(),
            port: addr.port(),
            started_at: now_unix(),
            version: nano_core::VERSION.to_string(),
            auth_required: cfg.api.require_auth,
        };
        lock.publish(&info)?;
        let engine = services.engine().map(|e| e.name().to_string()).unwrap_or_else(|| "none".into());
        // A closed stdout (service managers) must not stop the daemon.
        let _ = emit_line(
            &serde_json::json!({ "event": "listening", "daemon": info, "data_dir": data_dir, "engine": engine }),
            &format!(
                "jafari-nano {} listening on {} (pid {}, data dir {}, engine {engine}). Ctrl-C to stop.",
                info.version,
                info.address,
                info.pid,
                data_dir.display()
            ),
            json,
        );
        let report = server.serve(listener, nano_api::shutdown_signal()).await?;
        NanoResult::Ok((info, report))
    });
    runtime.shutdown_timeout(Duration::from_secs(2));
    drop(lock);
    let (info, report) = result?;
    let human = format!(
        "stopped (drained in {} ms, models unloaded in {} ms{})",
        report.drain_ms,
        report.unload_ms,
        if report.cancelled_requests > 0 {
            format!(", {} request(s) cancelled", report.cancelled_requests)
        } else {
            String::new()
        }
    );
    Report::new(&serde_json::json!({ "event": "stopped", "pid": info.pid, "shutdown": report }), human)
}

#[derive(Debug, Serialize)]
struct StopResult {
    was_running: bool,
    pid: Option<u32>,
    /// `sigterm`, `sigkill`, or `none`.
    signal: &'static str,
    waited_ms: u64,
    /// A daemon.json without a live lock holder was removed.
    removed_stale_file: bool,
}

fn signal(pid: u32, sig: &str) -> NanoResult<()> {
    #[cfg(unix)]
    let status = std::process::Command::new("kill").args([sig, &pid.to_string()]).status();
    #[cfg(windows)]
    let status = {
        let _ = sig;
        std::process::Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .output()
            .map(|out| out.status)
    };
    match status {
        Ok(s) if s.success() => Ok(()),
        Ok(s) => Err(NanoError::Internal(format!("sending {sig} to pid {pid} failed ({s})"))),
        Err(e) => Err(NanoError::Internal(format!("cannot run the kill command: {e}"))),
    }
}

fn wait_released(data_dir: &Path, timeout: Duration) -> bool {
    let start = Instant::now();
    while start.elapsed() < timeout {
        if !daemon::lock_held(data_dir) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    !daemon::lock_held(data_dir)
}

pub fn stop(ctx: &Context, args: &StopArgs) -> NanoResult<Report> {
    let cfg = &ctx.config()?.config;
    let data_dir = cfg.data_dir();
    let info = DaemonInfo::read(&data_dir)?;
    let held = daemon::lock_held(&data_dir);
    let pid = match (held, info.as_ref(), daemon::lock_pid(&data_dir)) {
        (false, info, _) => {
            let removed = info.is_some() && std::fs::remove_file(DaemonInfo::path(&data_dir)).is_ok();
            let r =
                StopResult { was_running: false, pid: None, signal: "none", waited_ms: 0, removed_stale_file: removed };
            return Report::new(&r, "not running".into());
        }
        // The lock file names its holder (written right after locking).
        (true, _, Some(pid)) => pid,
        (true, Some(info), None) => info.pid,
        (true, None, None) => {
            return Err(NanoError::NotReady("a daemon is starting (lock held, no pid yet); retry in a moment".into()));
        }
    };
    let t0 = Instant::now();
    #[cfg(windows)]
    if !args.force {
        return Err(NanoError::Unsupported(
            "graceful stop needs SIGTERM, which Windows does not have: press Ctrl-C in the daemon console, \
             stop the service, or use `stop --force`"
                .into(),
        ));
    }
    let mut sig = if cfg!(windows) { "sigkill" } else { "sigterm" };
    signal(pid, if cfg!(windows) { "-KILL" } else { "-TERM" })?;
    if !wait_released(&data_dir, Duration::from_secs(args.timeout)) {
        if !args.force {
            return Err(NanoError::Timeout(t0.elapsed().as_millis() as u64));
        }
        signal(pid, "-KILL")?;
        sig = "sigkill";
        if !wait_released(&data_dir, Duration::from_secs(5)) {
            return Err(NanoError::Internal(format!("pid {pid} still holds the daemon lock after SIGKILL")));
        }
    }
    if sig == "sigkill" {
        // A killed daemon could not remove its file.
        let _ = std::fs::remove_file(DaemonInfo::path(&data_dir));
    }
    let r = StopResult {
        was_running: true,
        pid: Some(pid),
        signal: sig,
        waited_ms: t0.elapsed().as_millis() as u64,
        removed_stale_file: false,
    };
    let human = format!("stopped daemon pid {pid} ({sig}, {} ms)", r.waited_ms);
    Report::new(&r, human)
}

pub fn status(ctx: &Context) -> NanoResult<Report> {
    let cfg = &ctx.config()?.config;
    let data_dir = cfg.data_dir();
    let Some(info) = daemon::running(&data_dir) else {
        let stale = DaemonInfo::read(&data_dir).ok().flatten().is_some();
        let body = serde_json::json!({ "running": false, "data_dir": data_dir, "stale_daemon_file": stale });
        let human = format!("not running (data dir {})", data_dir.display());
        // Exit 7 (not ready) so scripts can test `jafari-nano status`.
        return Ok(Report::new(&body, human)?.with_exit_code(7));
    };
    let client = nano_client::NanoClient::from_daemon(&info, daemon::api_key()).map_err(daemon::from_client)?;
    let (health, ready, system) = rt::block_on(async {
        let health = client.health().await;
        let ready = client.ready().await;
        let system = client.system().await;
        (health, ready, system)
    })?;
    let health = health.map_err(daemon::from_client);
    let mut body = serde_json::json!({
        "running": true,
        "data_dir": data_dir,
        "daemon": info,
        "responding": health.is_ok(),
    });
    let mut t = Text::new();
    t.section("daemon").kv("address", &info.address).kv("pid", info.pid).kv("version", &info.version);
    match &health {
        Ok(h) => {
            body["uptime_secs"] = h.uptime_secs.into();
            t.kv("uptime", format!("{} s", h.uptime_secs));
        }
        Err(e) => {
            body["error"] = local::to_json(&e.to_body())?;
            t.kv("responding", format!("no ({e})"));
        }
    }
    if let Ok(r) = ready {
        t.kv("ready", r.ready).kv("chat", r.capabilities.chat).kv("router", r.capabilities.router);
        for n in &r.notes {
            t.line(format!("  note: {n}"));
        }
        body["ready"] = local::to_json(&r)?;
    }
    match system {
        Ok(s) => {
            let models: Vec<String> = s["models_loaded"]
                .as_array()
                .map(|a| a.iter().filter_map(|m| m.as_str().map(str::to_string)).collect())
                .unwrap_or_default();
            t.kv("models loaded", if models.is_empty() { "none".to_string() } else { models.join(", ") });
            if let Some(rss) = s["process"]["rss_bytes"].as_u64() {
                t.kv("daemon RSS", bytes(rss));
            }
            t.kv("requests in flight", s["requests_in_flight"].as_u64().unwrap_or(0));
            body["system"] = s;
        }
        Err(e) => {
            let e = daemon::from_client(e);
            t.kv("system", format!("unavailable ({e})"));
        }
    }
    let code = if health.is_ok() { 0 } else { 7 };
    Ok(Report::new(&body, t.finish())?.with_exit_code(code))
}

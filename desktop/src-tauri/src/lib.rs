//! Jafari Nano Desktop — Tauri 2 shell.
//!
//! The shell does one thing: make sure a `jafari-nano serve` daemon is reachable and tell
//! the UI where. Everything else (models, chat, knowledge, benchmarks…) goes from the UI
//! to the daemon over its HTTP API. The shell links no engine crate (see the dependency
//! guard test below), so the Desktop can never load a model itself.

pub mod daemon;
pub mod paths;
pub mod probe;

include!("command_names.rs");

use daemon::{DaemonManager, DaemonState};
use std::sync::Arc;
use tauri::State;

type Manager = Arc<DaemonManager>;

/// Run blocking daemon work off the async runtime (health probes, waiting for startup).
async fn blocking<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> Result<T, String> {
    tauri::async_runtime::spawn_blocking(f).await.map_err(|e| e.to_string())
}

/// Where the daemon is (sidecar, external, or none).
#[tauri::command]
async fn daemon_status(manager: State<'_, Manager>) -> Result<DaemonState, String> {
    let m = manager.inner().clone();
    blocking(move || m.status()).await
}

/// Connect to a running daemon or start `jafari-nano serve` as a sidecar.
#[tauri::command]
async fn daemon_start(manager: State<'_, Manager>) -> Result<DaemonState, String> {
    let m = manager.inner().clone();
    blocking(move || m.start()).await
}

/// Stop the sidecar; a daemon the Desktop did not start is left running.
#[tauri::command]
async fn daemon_stop(manager: State<'_, Manager>) -> Result<DaemonState, String> {
    let m = manager.inner().clone();
    blocking(move || m.stop()).await
}

/// The sidecar's recent stdout/stderr lines.
#[tauri::command]
fn daemon_log(manager: State<'_, Manager>) -> Vec<String> {
    manager.log_lines()
}

/// Build and run the app. On exit the sidecar (and only the sidecar) is stopped.
pub fn run() {
    let manager: Manager = Arc::new(DaemonManager::default());
    let on_exit = manager.clone();
    let app = match tauri::Builder::default()
        .manage(manager)
        .invoke_handler(tauri::generate_handler![daemon_status, daemon_start, daemon_stop, daemon_log])
        .build(tauri::generate_context!())
    {
        Ok(app) => app,
        Err(e) => {
            eprintln!("jafari-nano-desktop: cannot start: {e}");
            std::process::exit(1);
        }
    };
    app.run(move |_app, event| {
        if let tauri::RunEvent::Exit = event {
            on_exit.shutdown();
        }
    });
}

#[cfg(test)]
mod tests {
    use super::COMMANDS;
    use std::path::Path;

    fn read(rel: &str) -> String {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
        std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
    }

    /// Engine crates and the inference runtime must never reach the shell's dependency
    /// graph: the Desktop manages a daemon, it does not load models (Phase 12 exit
    /// criterion). Checked on the manifest and on the fully resolved lock file.
    #[test]
    fn the_shell_links_no_engine_crate() {
        let forbidden = |name: &str| {
            name == "jafari-nano" || name.starts_with("nano-") || name.starts_with("nano_") || name.contains("llama")
        };
        let manifest: toml::Table = toml::from_str(&read("Cargo.toml")).unwrap();
        for section in ["dependencies", "build-dependencies", "dev-dependencies"] {
            let Some(deps) = manifest.get(section).and_then(|d| d.as_table()) else { continue };
            for (name, spec) in deps {
                assert!(!forbidden(name), "{section}: {name} is an engine crate");
                let path = spec.get("path").and_then(|p| p.as_str()).unwrap_or("");
                assert!(!path.contains("crates"), "{section}: {name} is a path dependency into crates/");
                let package = spec.get("package").and_then(|p| p.as_str()).unwrap_or("");
                assert!(!forbidden(package), "{section}: {name} renames engine crate {package}");
            }
        }
        let lock: toml::Table = toml::from_str(&read("Cargo.lock")).unwrap();
        let packages = lock["package"].as_array().unwrap();
        assert!(packages.len() > 100, "the lock file should hold the whole resolved graph");
        for p in packages {
            let name = p["name"].as_str().unwrap();
            assert!(!forbidden(name), "Cargo.lock resolves engine crate {name}");
        }
    }

    /// Every command is exposed through the handler, granted by the capability file
    /// and called by the UI bridge — and nothing else is.
    #[test]
    fn commands_capabilities_and_ui_bridge_agree() {
        let cap: serde_json::Value = serde_json::from_str(&read("capabilities/default.json")).unwrap();
        let mut granted: Vec<String> =
            cap["permissions"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
        granted.sort();
        let mut expected: Vec<String> = COMMANDS.iter().map(|c| format!("allow-{}", c.replace('_', "-"))).collect();
        expected.sort();
        assert_eq!(granted, expected, "capabilities grant exactly the app's commands");

        let lib = read("src/lib.rs");
        let handler = lib.split("generate_handler![").nth(1).unwrap().split(']').next().unwrap();
        let mut handled: Vec<&str> = handler.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
        handled.sort();
        let mut commands = COMMANDS.to_vec();
        commands.sort();
        assert_eq!(handled, commands, "invoke handler registers exactly COMMANDS");

        let bridge = read("../src/daemon/bridge.ts");
        let list = bridge.split("DAEMON_COMMANDS = [").nth(1).unwrap().split(']').next().unwrap();
        let mut called: Vec<&str> =
            list.split(',').map(|s| s.trim().trim_matches('\'').trim_matches('"')).filter(|s| !s.is_empty()).collect();
        called.sort();
        assert_eq!(called, commands, "the UI bridge knows exactly COMMANDS");
    }

    /// The webview may talk to the IPC bridge and loopback HTTP only; no remote origins,
    /// no inline scripts, no frames.
    #[test]
    fn csp_is_strict_and_loopback_only() {
        let conf: serde_json::Value = serde_json::from_str(&read("tauri.conf.json")).unwrap();
        let sec = &conf["app"]["security"];
        assert_eq!(sec["freezePrototype"], true);
        assert_eq!(conf["app"]["withGlobalTauri"], false);
        let csp = sec["csp"].as_object().unwrap();
        assert_eq!(csp["default-src"], "'self'");
        assert_eq!(csp["script-src"], "'self'");
        assert_eq!(csp["object-src"], "'none'");
        assert_eq!(csp["frame-src"], "'none'");
        for src in csp["connect-src"].as_str().unwrap().split_whitespace() {
            let ok = matches!(src, "ipc:" | "http://ipc.localhost")
                || ["http://127.0.0.1:", "http://localhost:", "http://[::1]:"].iter().any(|p| src.starts_with(p));
            assert!(ok, "connect-src allows a non-loopback source: {src}");
        }
        for (k, v) in csp {
            let v = v.as_str().unwrap();
            assert!(!v.contains("https:") && !v.contains('*') || k == "connect-src", "{k} allows remote sources: {v}");
            assert!(!v.contains("'unsafe-eval'"), "{k} allows eval");
        }
    }
}

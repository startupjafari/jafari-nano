//! Daemon lifecycle and client mode through the real binary: one daemon per data dir,
//! status/stop, commands routed to the daemon, and (with a real llama.cpp runtime and
//! model, gated by NANO_TEST_LLAMA_DIR / NANO_TEST_MODELS_DIR) `run` through the daemon
//! without a second llama-server.

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

struct Env {
    dir: tempfile::TempDir,
    extra: Vec<(String, String)>,
}

impl Env {
    fn new() -> Self {
        Env { dir: tempfile::tempdir().unwrap(), extra: Vec::new() }
    }

    fn data_dir(&self) -> PathBuf {
        self.dir.path().join("data").join("jafari-nano")
    }

    fn cmd(&self) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_jafari-nano"));
        for (k, _) in std::env::vars_os() {
            if k.to_string_lossy().starts_with("JAFARI_NANO_") {
                c.env_remove(k);
            }
        }
        // Human output is asserted in English whatever the locale of the machine (TD-052).
        c.env("JAFARI_NANO_LANG", "en");
        let home = self.dir.path().join("home");
        std::fs::create_dir_all(&home).unwrap();
        c.env("HOME", &home)
            .env("XDG_CONFIG_HOME", self.dir.path().join("config"))
            .env("APPDATA", self.dir.path().join("appdata"))
            .env("JAFARI_NANO_ENGINE__DATA_DIR", self.data_dir())
            .env("NO_PROXY", "127.0.0.1,localhost")
            .env("JAFARI_NANO_INFERENCE__RUNTIME_DIR", self.dir.path().join("no-runtime"));
        for (k, v) in &self.extra {
            c.env(k, v);
        }
        c
    }

    fn run(&self, args: &[&str]) -> Output {
        self.cmd().args(args).output().unwrap()
    }

    fn serve(&self) -> Daemon {
        let child =
            self.cmd().args(["serve", "--port", "0"]).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
        let info = wait_for(&self.data_dir().join("daemon.json"), Duration::from_secs(20));
        Daemon { child: Some(child), info }
    }
}

struct Daemon {
    child: Option<Child>,
    info: Value,
}

impl Daemon {
    fn pid(&self) -> u32 {
        self.child.as_ref().unwrap().id()
    }

    fn address(&self) -> String {
        self.info["address"].as_str().unwrap().to_string()
    }

    fn wait(&mut self, timeout: Duration) -> Option<std::process::ExitStatus> {
        let start = Instant::now();
        let child = self.child.as_mut().unwrap();
        while start.elapsed() < timeout {
            if let Some(s) = child.try_wait().unwrap() {
                self.child = None;
                return Some(s);
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        None
    }
}

impl Drop for Daemon {
    fn drop(&mut self) {
        // Never leave a daemon behind, even when an assertion failed.
        if let Some(c) = self.child.as_mut() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

fn wait_for(path: &Path, timeout: Duration) -> Value {
    let start = Instant::now();
    loop {
        if let Ok(bytes) = std::fs::read(path)
            && let Ok(v) = serde_json::from_slice::<Value>(&bytes)
        {
            return v;
        }
        assert!(start.elapsed() < timeout, "{} did not appear", path.display());
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn json(out: &Output) -> Value {
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
        panic!(
            "stdout is not JSON ({e}):\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        )
    })
}

fn code(out: &Output) -> i32 {
    out.status.code().expect("exited normally")
}

fn http_get(url: &str) -> Value {
    // std-only HTTP/1.1 GET (keeps the test free of an HTTP client dependency).
    use std::io::{Read, Write};
    let rest = url.strip_prefix("http://").unwrap();
    let (host, path) = rest.split_once('/').map(|(h, p)| (h, format!("/{p}"))).unwrap_or((rest, "/".into()));
    let mut s = std::net::TcpStream::connect(host).unwrap();
    write!(s, "GET {path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n").unwrap();
    let mut buf = String::new();
    s.read_to_string(&mut buf).unwrap();
    let body = buf.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
    serde_json::from_str(body).unwrap_or(Value::Null)
}

#[test]
fn one_daemon_per_data_dir_status_and_stop() {
    let env = Env::new();
    let out = env.run(&["status", "--json"]);
    assert_eq!(code(&out), 7, "not running → exit 7");
    assert_eq!(json(&out)["running"], false);

    let mut d = env.serve();
    assert_eq!(d.info["pid"], d.pid());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(env.data_dir().join("daemon.json")).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
    }
    let out = env.run(&["serve", "--port", "0", "--json"]);
    assert_eq!(code(&out), 5, "second daemon refused: {}", String::from_utf8_lossy(&out.stdout));
    assert_eq!(json(&out)["error"]["code"], "resource_exhausted");

    let out = env.run(&["status", "--json"]);
    assert_eq!(code(&out), 0);
    let st = json(&out);
    assert_eq!(st["running"], true);
    assert_eq!(st["responding"], true);
    assert_eq!(st["system"]["pid"], d.pid());

    let mut stop = vec!["stop", "--json"];
    if cfg!(windows) {
        stop.push("--force");
    }
    let out = env.run(&stop);
    assert_eq!(code(&out), 0, "{}", String::from_utf8_lossy(&out.stderr));
    let r = json(&out);
    assert_eq!(r["was_running"], true);
    assert_eq!(r["signal"], if cfg!(windows) { "sigkill" } else { "sigterm" });
    let status = d.wait(Duration::from_secs(20)).expect("daemon exited");
    if !cfg!(windows) {
        assert!(status.success(), "graceful exit: {status:?}");
    }
    assert!(!env.data_dir().join("daemon.json").exists(), "daemon.json removed");
    assert_eq!(code(&env.run(&["status"])), 7);
    let out = env.run(&["stop", "--json"]);
    assert_eq!((code(&out), json(&out)["was_running"].clone()), (0, Value::Bool(false)));
}

#[test]
fn stale_daemon_file_is_ignored() {
    let env = Env::new();
    std::fs::create_dir_all(env.data_dir()).unwrap();
    // A daemon.json left by a crashed daemon (nobody holds the lock).
    std::fs::write(
        env.data_dir().join("daemon.json"),
        r#"{"pid":1,"address":"http://127.0.0.1:9","bind":"127.0.0.1","port":9,"started_at":0,"version":"0"}"#,
    )
    .unwrap();
    assert_eq!(code(&env.run(&["status"])), 7);
    let out = env.run(&["models", "list", "--json"]);
    assert_eq!(code(&out), 0, "falls back to in-process: {}", String::from_utf8_lossy(&out.stderr));
    let out = env.run(&["stop", "--json"]);
    assert_eq!(json(&out)["removed_stale_file"], true, "pid 1 is never signalled");
}

#[test]
fn client_commands_use_the_daemon() {
    let env = Env::new();
    let d = env.serve();
    let note = env.dir.path().join("note.md");
    std::fs::write(&note, "# Nano\nJafari Nano answers on a CPU.\n").unwrap();
    let out = env.run(&["knowledge", "add", note.to_str().unwrap(), "--json"]);
    assert_eq!(code(&out), 0, "{}", String::from_utf8_lossy(&out.stderr));
    // The ingestion ran as a job inside the daemon.
    let jobs = http_get(&format!("{}/api/v1/jobs", d.address()));
    let kinds: Vec<&str> = jobs["jobs"].as_array().unwrap().iter().filter_map(|j| j["kind"].as_str()).collect();
    assert!(kinds.contains(&"knowledge_ingest"), "{jobs}");
    let out = env.run(&["knowledge", "search", "CPU", "--json"]);
    assert_eq!(code(&out), 0);
    assert!(json(&out)["hits"].as_array().is_some_and(|h| !h.is_empty()));
    // Reading a whole document needs an installed model: a structured error from the daemon.
    let list = json(&env.run(&["knowledge", "list", "--json"]));
    let doc = list["documents"][0]["id"].as_str().unwrap().to_string();
    let out = env.run(&["knowledge", "digest", &doc, "--instruction", "Summarize", "--json"]);
    assert_ne!(code(&out), 0);
    assert_eq!(json(&out)["error"]["code"], "not_ready", "{}", String::from_utf8_lossy(&out.stdout));
    let out = env.run(&["knowledge", "digest", "doc_missing", "--mode", "fast", "--json"]);
    assert_eq!(json(&out)["error"]["code"], "not_found", "{}", String::from_utf8_lossy(&out.stdout));
    let out = env.run(&["runtimes", "status", "--json"]);
    assert!(json(&out).get("daemon_running").is_none(), "answered by the daemon");
    // `auto` is routed by the engine inside the daemon: arithmetic needs no model.
    let out = env.run(&["run", "Сколько будет 19 * 13? Ответь только числом.", "--json"]);
    assert_eq!(code(&out), 0, "{}", String::from_utf8_lossy(&out.stderr));
    let j = json(&out);
    assert_eq!(j["text"], "247", "{j}");
    assert_eq!(j["provenance"]["route"], "algorithmic");
    assert!(j["via"].as_str().unwrap().starts_with("daemon "), "{j}");
    // A neural request without any installed model: a structured error, not a fake answer.
    let out = env.run(&["run", "Напиши стихотворение про осень", "--json"]);
    assert_ne!(code(&out), 0);
    assert!(json(&out)["error"]["code"].is_string());
    // `serve` runs the Phase 6 orchestrator, not the pinned-model fallback.
    let system = http_get(&format!("{}/api/v1/system", d.address()));
    assert_eq!(system["engine"], "nano-engine", "{system}");
    let ready = http_get(&format!("{}/ready", d.address()));
    assert_eq!(ready["capabilities"]["router"], true, "{ready}");
    let stats = http_get(&format!("{}/api/v1/stats", d.address()));
    assert_eq!(stats["by_route"]["algorithmic"], 1, "{stats}");
    let rs = http_get(&format!("{}/api/v1/router/stats", d.address()));
    let recent = rs["recent"].as_array().unwrap();
    assert!(recent.iter().any(|d| d["decided_by"] == "detector:arith"), "{rs}");
    // The daemon reports where its config came from (`serve --port 0` → a CLI flag).
    let conf = http_get(&format!("{}/api/v1/config", d.address()));
    assert_eq!(conf["sources"]["api.port"]["kind"], "cli", "{}", conf["sources"]);
    assert_eq!(conf["sources"]["inference.runtime_dir"]["kind"], "env", "{}", conf["sources"]);
    let out = env.run(&["models", "load", "missing", "--json"]);
    assert_eq!(code(&out), 4);
    drop(d);
}

/// `knowledge digest` without a daemon runs in this process with the same checks.
#[test]
fn knowledge_digest_without_a_daemon() {
    let env = Env::new();
    let note = env.dir.path().join("note.txt");
    std::fs::write(&note, "Jafari Nano answers on a CPU.\n").unwrap();
    assert_eq!(code(&env.run(&["knowledge", "add", note.to_str().unwrap(), "--json"])), 0);
    let list = json(&env.run(&["knowledge", "list", "--json"]));
    let doc = list["documents"][0]["id"].as_str().unwrap().to_string();
    let out = env.run(&["knowledge", "digest", &doc, "--json"]);
    assert_ne!(code(&out), 0);
    assert_eq!(json(&out)["error"]["code"], "not_ready", "{}", String::from_utf8_lossy(&out.stdout));
    let out = env.run(&["knowledge", "digest", "doc_missing", "--json"]);
    assert_eq!(json(&out)["error"]["code"], "not_found");
    let out = env.run(&["knowledge", "digest", "--help"]);
    assert!(String::from_utf8_lossy(&out.stdout).contains("--instruction"));
}

/// The final binary links reqwest with `rustls-no-provider`: creating HTTP clients (our
/// client, nano-bench's) must not panic (exit 101) for want of a crypto provider.
#[test]
fn http_clients_can_be_created_in_the_binary() {
    let mut env = Env::new();
    env.extra.push(("JAFARI_NANO_URL".into(), "http://127.0.0.1:1".into()));
    let out = env.run(&["models", "list", "--json"]);
    assert_eq!(code(&out), 7, "unreachable daemon → not_ready: {}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(json(&out)["error"]["code"], "not_ready");
    let env = Env::new();
    let out =
        env.run(&["benchmark", "service", "--endpoint", "http://127.0.0.1:1", "--repeats", "1", "--max-repeats", "1"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_ne!(code(&out), 101, "panicked: {stderr}");
    assert!(!stderr.contains("crypto provider"), "{stderr}");
}

#[test]
fn clients_work_without_system_ca_certificates() {
    // Minimal containers ship no CA store. Plain-HTTP clients (daemon client mode, the
    // bench client) must still build: before the fix reqwest failed with "builder error".
    let mut env = Env::new();
    let empty = env.dir.path().join("no-ca");
    std::fs::create_dir_all(&empty).unwrap();
    env.extra.push(("SSL_CERT_FILE".into(), empty.join("none.pem").to_string_lossy().into_owned()));
    env.extra.push(("SSL_CERT_DIR".into(), empty.to_string_lossy().into_owned()));
    let _d = env.serve();
    let out = env.run(&["run", "Сколько будет 19 * 13? Ответь только числом.", "--json"]);
    assert_eq!(code(&out), 0, "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(json(&out)["text"], "247");
    let out =
        env.run(&["benchmark", "service", "--endpoint", "http://127.0.0.1:1", "--repeats", "1", "--max-repeats", "1"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_ne!(code(&out), 101, "panicked: {stderr}");
    assert!(!stderr.contains("builder error"), "{stderr}");
}

#[test]
fn load_without_daemon_is_not_ready() {
    let env = Env::new();
    let out = env.run(&["models", "load", "x", "--json"]);
    assert_eq!(code(&out), 7);
    assert_eq!(json(&out)["error"]["code"], "not_ready");
}

#[test]
fn api_keys_lifecycle() {
    let env = Env::new();
    let out = env.run(&["api-keys", "create", "ci", "--tenant", "team-a", "--json"]);
    assert_eq!(code(&out), 0);
    let created = json(&out);
    let key = created["key"].as_str().unwrap().to_string();
    let id = created["info"]["id"].as_str().unwrap().to_string();
    assert!(key.starts_with("jnk_"));
    let file = std::fs::read_to_string(env.data_dir().join("api_keys.json")).unwrap();
    assert!(!file.contains(key.rsplit('_').next().unwrap()), "only the hash is stored");
    let out = env.run(&["api-keys", "list", "--json"]);
    assert_eq!(json(&out)["keys"][0]["tenant"], "team-a");
    assert_eq!(json(&out)["keys"][0]["admin"], false);
    let out = env.run(&["api-keys", "revoke", &id, "--json"]);
    assert_eq!(code(&out), 0);
    assert!(json(&out)["revoked_at"].is_number());
    let out = env.run(&["api-keys", "create", "ops", "--admin", "--json"]);
    assert_eq!(json(&out)["info"]["admin"], true);
}

#[test]
fn diagnose_writes_a_private_redacted_bundle() {
    let env = Env::new();
    let out_path = env.dir.path().join("bundle.json");
    let out = env.run(&["diagnose", "--out", out_path.to_str().unwrap(), "--json"]);
    assert_eq!(code(&out), 0, "{}", String::from_utf8_lossy(&out.stderr));
    let text = std::fs::read_to_string(&out_path).unwrap();
    let home = env.dir.path().join("home");
    assert!(!text.contains(home.to_str().unwrap()), "home directory redacted");
    let v: Value = serde_json::from_str(&text).unwrap();
    for k in ["config", "doctor", "daemon", "environment", "recent_errors"] {
        assert!(v.get(k).is_some(), "missing {k}");
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(std::fs::metadata(&out_path).unwrap().permissions().mode() & 0o777, 0o600);
    }
}

#[test]
fn logs_without_file_logging_explains() {
    let env = Env::new();
    let out = env.run(&["logs", "--json"]);
    assert_eq!(code(&out), 4);
    assert!(json(&out)["error"]["message"].as_str().unwrap().contains("logging.to_file"));
}

#[test]
fn benchmark_passthrough() {
    let env = Env::new();
    let out = env.run(&["benchmark", "micro", "--list"]);
    assert_eq!(code(&out), 0);
    assert!(!out.stdout.is_empty());
    let out = env.run(&["benchmark", "list", "--json"]);
    assert_eq!(code(&out), 0);
    assert_eq!(json(&out)["results"], serde_json::json!([]));
    let out = env.run(&["benchmark", "nonsense"]);
    assert_eq!(code(&out), 2);
}

/// Real model: `run` goes through the daemon, which keeps exactly one llama-server.
/// Needs NANO_TEST_LLAMA_DIR (dir with llama-server) and NANO_TEST_MODELS_DIR (with
/// SmolLM2-135M-Instruct-Q4_K_M.gguf); skipped otherwise.
#[test]
fn run_through_daemon_uses_one_model_instance() {
    let (Some(llama), Some(models)) =
        (std::env::var_os("NANO_TEST_LLAMA_DIR"), std::env::var_os("NANO_TEST_MODELS_DIR"))
    else {
        eprintln!("skipped: NANO_TEST_LLAMA_DIR / NANO_TEST_MODELS_DIR not set");
        return;
    };
    let model = Path::new(&models).join("SmolLM2-135M-Instruct-Q4_K_M.gguf");
    if !model.exists() {
        eprintln!("skipped: {} missing", model.display());
        return;
    }
    let mut env = Env::new();
    env.extra.push(("JAFARI_NANO_INFERENCE__RUNTIME_DIR".into(), llama.to_string_lossy().into_owned()));
    env.extra.push(("JAFARI_NANO_INFERENCE__MODELS_DIR".into(), models.to_string_lossy().into_owned()));
    let out = env.run(&["models", "add", model.to_str().unwrap(), "--mode", "in-place", "--id", "smol", "--json"]);
    assert_eq!(code(&out), 0, "{}", String::from_utf8_lossy(&out.stdout));
    let d = env.serve();
    for prompt in ["Say hi.", "Name a color."] {
        let out = env.run(&["run", "--model", "smol", "--max-tokens", "16", prompt, "--json"]);
        assert_eq!(code(&out), 0, "{}", String::from_utf8_lossy(&out.stdout));
        let a = json(&out);
        assert!(a["via"].as_str().unwrap().starts_with("daemon "), "{a}");
        assert!(a["provenance"]["executor"].as_str().unwrap().starts_with("llama-server"), "{a}");
        assert_eq!(a["provenance"]["model"], "smol");
        assert!(a["provenance"]["decision"].is_object(), "the router decided (model pinned): {a}");
        assert!(!a["text"].as_str().unwrap().is_empty());
    }
    let children = Command::new("ps").args(["-o", "comm=", "--ppid", &d.pid().to_string()]).output().unwrap();
    let names = String::from_utf8_lossy(&children.stdout);
    assert_eq!(names.lines().filter(|l| l.trim() == "llama-server").count(), 1, "one model instance: {names}");
    let st = json(&env.run(&["status", "--json"]));
    assert_eq!(st["system"]["models_loaded"], serde_json::json!(["smol"]));
    // Streaming + stop: the daemon unloads the model and exits cleanly.
    let out = env.run(&["run", "--model", "smol", "--max-tokens", "8", "--stream", "Count to three."]);
    assert_eq!(code(&out), 0);
    assert!(!out.stdout.is_empty());
    let out = env.run(&["stop", "--json"]);
    assert_eq!(code(&out), 0);
    std::thread::sleep(Duration::from_millis(300));
    let children = Command::new("ps").args(["-o", "comm=", "--ppid", &d.pid().to_string()]).output().unwrap();
    assert!(
        !String::from_utf8_lossy(&children.stdout).contains("llama-server"),
        "llama-server stopped with the daemon"
    );
    drop(d);
}

//! `jafari-nano agents` end to end through the real binaries: the clear error without a
//! daemon; list/show/runs/create/update/delete and the "no model" error against a daemon
//! with an empty library; real runs (streamed, `--no-stream`, `--json`) on a tiny
//! random-weight model of the Jafari runtime; Ctrl-C against a scripted SSE server, which
//! must receive the cancel request. No internet, no downloads.

use serde_json::Value;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Output, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

struct Env {
    dir: tempfile::TempDir,
}

impl Env {
    fn new() -> Self {
        Env { dir: tempfile::tempdir().unwrap() }
    }

    fn data_dir(&self) -> PathBuf {
        self.dir.path().join("data").join("jafari-nano")
    }

    fn cmd(&self) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_jafari-nano"));
        for (k, _) in std::env::vars_os() {
            let k = k.to_string_lossy().into_owned();
            if k.starts_with("JAFARI_NANO_") || k.ends_with("_TOKEN") {
                c.env_remove(k);
            }
        }
        let home = self.dir.path().join("home");
        std::fs::create_dir_all(&home).unwrap();
        c.env("HOME", &home)
            .env("XDG_CONFIG_HOME", self.dir.path().join("config"))
            .env("APPDATA", self.dir.path().join("appdata"))
            .env("JAFARI_NANO_ENGINE__DATA_DIR", self.data_dir())
            .env("NO_PROXY", "127.0.0.1,localhost")
            .env("JAFARI_NANO_INFERENCE__RUNTIME_DIR", self.dir.path().join("no-runtime"))
            .env("JAFARI_NANO_LANG", "en");
        c
    }

    fn run(&self, args: &[&str]) -> Output {
        self.cmd().args(args).stdin(Stdio::null()).output().unwrap()
    }

    fn serve(&self) -> Proc {
        let info = self.data_dir().join("daemon.json");
        // A killed daemon leaves its daemon.json behind: wait for the new one.
        let _ = std::fs::remove_file(&info);
        let child =
            self.cmd().args(["serve", "--port", "0"]).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
        let start = Instant::now();
        while !std::fs::read(&info).is_ok_and(|b| serde_json::from_slice::<Value>(&b).is_ok()) {
            assert!(start.elapsed() < Duration::from_secs(30), "daemon did not start");
            std::thread::sleep(Duration::from_millis(50));
        }
        Proc(child)
    }
}

/// Killed on drop: no process outlives a failed assertion.
struct Proc(Child);

impl Drop for Proc {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

fn ok(out: &Output) -> Value {
    assert_eq!(out.status.code(), Some(0), "stdout:\n{}\nstderr:\n{}", text(&out.stdout), text(&out.stderr));
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| panic!("not JSON ({e}): {}", text(&out.stdout)))
}

fn human(out: &Output) -> (String, String) {
    assert_eq!(out.status.code(), Some(0), "stdout:\n{}\nstderr:\n{}", text(&out.stdout), text(&out.stderr));
    (text(&out.stdout), text(&out.stderr))
}

fn err(out: &Output) -> (i32, Value) {
    let v: Value = serde_json::from_slice(&out.stdout).unwrap_or(Value::Null);
    (out.status.code().unwrap_or(-1), v)
}

#[test]
fn without_a_daemon_agents_need_one() {
    let env = Env::new();
    let (code, e) = err(&env.run(&["agents", "list", "--json"]));
    assert_eq!(code, 7, "{e}");
    assert_eq!(e["error"]["code"], "not_ready", "{e}");
    let out = env.cmd().args(["--lang", "ru", "agents", "run", "calculator", "2+2"]).output().unwrap();
    assert_eq!(out.status.code(), Some(7));
    let stderr = text(&out.stderr);
    assert!(stderr.contains("агенты выполняются в демоне") && stderr.contains("jafari-nano serve"), "{stderr}");
}

#[test]
fn agents_through_the_daemon() {
    let env = Env::new();
    let daemon = env.serve();

    // Presets of a new data directory.
    let v = ok(&env.run(&["agents", "list", "--json"]));
    let list = v["agents"].as_array().unwrap();
    let calc = list.iter().find(|a| a["id"] == "calculator").unwrap_or_else(|| panic!("{v}"));
    assert_eq!(calc["preset"], true);
    assert!(calc["tools"].as_array().unwrap().iter().any(|t| t == "calculate"), "{calc}");
    let (table, _) = human(&env.run(&["agents", "list"]));
    let header = table.lines().next().unwrap();
    assert!(header.starts_with("ID") && header.contains("MODEL") && header.ends_with("TOOLS"), "{table}");
    assert!(table.lines().any(|l| l.starts_with("calculator ") && l.contains(" auto ")), "{table}");

    let a = ok(&env.run(&["agents", "show", "calculator", "--json"]));
    assert!(a["system_prompt"].as_str().unwrap().contains("calculate"), "{a}");
    let (shown, _) = human(&env.run(&["--lang", "kk", "agents", "show", "calculator"]));
    assert!(shown.starts_with("Calculator (calculator) · дайын үлгі\n"), "{shown}");
    assert!(shown.contains("Жүйелік промпт:\n  You are a precise calculator."), "{shown}");

    let (code, e) = err(&env.run(&["agents", "show", "nope", "--json"]));
    assert_eq!((code, e["error"]["code"].as_str()), (4, Some("not_found")), "{e}");
    let out = env.run(&["--lang", "ru", "agents", "show", "nope"]);
    assert!(text(&out.stderr).contains("не найдено: агент `nope`"), "{}", text(&out.stderr));

    // No model in the library: the daemon refuses before the run starts.
    let (code, e) = err(&env.run(&["agents", "run", "calculator", "How much is 17% of 2350?", "--json"]));
    assert_eq!((code, e["error"]["code"].as_str()), (7, Some("not_ready")), "{e}");
    assert!(e["error"]["message"].as_str().unwrap().contains("no chat model"), "{e}");
    let out = env.run(&["agents", "run", "calculator", "How much is 17% of 2350?"]);
    assert_eq!(out.status.code(), Some(7));
    assert!(out.stdout.is_empty(), "{}", text(&out.stdout));
    assert!(text(&out.stderr).contains("no chat model"), "{}", text(&out.stderr));
    assert_eq!(ok(&env.run(&["agents", "runs", "calculator", "--json"]))["runs"], serde_json::json!([]));
    let (none, _) = human(&env.run(&["agents", "runs", "calculator"]));
    assert_eq!(none.trim(), "no runs of `calculator` yet");

    // Create / update / delete (the local daemon without auth treats the caller as admin).
    let c = ok(&env.run(&[
        "agents",
        "create",
        "Test agent",
        "--id",
        "t1",
        "--tools",
        "calculate",
        "--max-steps",
        "2",
        "--system-prompt",
        "Be brief.",
        "--json",
    ]));
    assert_eq!((c["id"].as_str(), c["preset"].as_bool(), c["max_steps"].as_u64()), (Some("t1"), Some(false), Some(2)));
    let (code, e) = err(&env.run(&["agents", "update", "t1", "--model", "no-such-model", "--json"]));
    assert_eq!(code, 4, "an unknown model is refused: {e}");
    let (code, _) = err(&env.run(&["agents", "update", "t1", "--json"]));
    assert_eq!(code, 2, "nothing to change");
    let u = ok(&env.run(&["agents", "update", "t1", "--name", "Renamed", "--tools", "", "--json"]));
    assert_eq!((u["name"].as_str(), u["tools"].as_array().map(Vec::len)), (Some("Renamed"), Some(0)), "{u}");
    let (deleted, _) = human(&env.run(&["agents", "delete", "t1"]));
    assert_eq!(deleted.trim(), "agent `t1` deleted");
    assert_eq!(err(&env.run(&["agents", "show", "t1", "--json"])).0, 4);

    // A model now: a tiny random-weight chat model on the Jafari runtime. The library is read
    // when the daemon starts, so it is added with the daemon stopped.
    drop(daemon);
    let src = nano_infer::testing::tiny_runtime_model(
        &env.dir.path().join("src/TinyChat"),
        nano_infer::testing::TinyFamily::Llama,
        5,
    );
    ok(&env.run(&["models", "add", src.to_str().unwrap(), "--id", "tiny", "--json"]));
    let _daemon = env.serve();
    // No tools and no system prompt: the prompt fits the tiny model's 512-token context.
    ok(&env.run(&[
        "agents",
        "create",
        "Echo",
        "--id",
        "echo",
        "--model",
        "tiny",
        "--tools",
        "",
        "--max-steps",
        "1",
        "--json",
    ]));

    // Streamed: the header, footer and run id on stderr; the answer (if any) on stdout.
    let (_answer, notes) = human(&env.run(&["agents", "run", "echo", "Hello!"]));
    let first = notes.lines().next().unwrap_or("");
    assert!(first.starts_with("agent echo · model tiny · run run-"), "{notes}");
    let footer = notes.lines().last().unwrap();
    assert!(footer.starts_with("-- steps: 1 · ") && footer.contains(" · run run-"), "{notes}");
    let streamed_run = footer.rsplit(' ').next().unwrap().to_string();

    let (_, notes) = human(&env.run(&["--lang", "ru", "agents", "run", "echo", "Hello!", "--no-stream"]));
    assert!(notes.lines().last().unwrap().starts_with("-- шагов: 1 · "), "{notes}");

    let r = ok(&env.run(&["agents", "run", "echo", "Hello!", "--json"]));
    assert_eq!(
        (r["status"].as_str(), r["agent_id"].as_str(), r["model"].as_str()),
        (Some("completed"), Some("echo"), Some("tiny")),
        "{r}"
    );
    assert!(r["output"].is_string(), "{r}");
    let types: Vec<&str> = r["events"].as_array().unwrap().iter().filter_map(|e| e["type"].as_str()).collect();
    assert_eq!((types.first(), types.last()), (Some(&"run"), Some(&"final")), "{types:?}");

    let runs = ok(&env.run(&["agents", "runs", "echo", "--json"]));
    let ids: Vec<&str> = runs["runs"].as_array().unwrap().iter().filter_map(|r| r["id"].as_str()).collect();
    assert_eq!(ids.len(), 3, "{runs}");
    assert!(ids.contains(&streamed_run.as_str()), "{streamed_run} in {ids:?}");
    assert_eq!(
        ok(&env.run(&["agents", "runs", "echo", "--limit", "1", "--json"]))["runs"].as_array().unwrap().len(),
        1
    );
    let (table, _) = human(&env.run(&["agents", "runs", "echo"]));
    assert!(table.starts_with("RUN ") && table.lines().filter(|l| l.contains(" completed ")).count() == 3, "{table}");

    let (stored, _) = human(&env.run(&["agents", "runs", "echo", &streamed_run]));
    assert!(stored.contains(&streamed_run) && stored.contains("Task:\n  Hello!\n"), "{stored}");
    assert!(stored.contains("-- steps: 1 · "), "{stored}");
    let (code, e) = err(&env.run(&["agents", "runs", "echo", "run-nope", "--json"]));
    assert_eq!(code, 4, "{e}");
}

/// What the scripted server saw.
#[derive(Default)]
struct Seen {
    requests: Vec<String>,
}

fn read_request(s: &mut TcpStream) -> Option<String> {
    let mut r = BufReader::new(s.try_clone().ok()?);
    let mut head = String::new();
    let mut len = 0usize;
    loop {
        let mut line = String::new();
        if r.read_line(&mut line).ok()? == 0 {
            return None;
        }
        if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
            len = v.trim().parse().unwrap_or(0);
        }
        if line == "\r\n" {
            break;
        }
        head.push_str(&line);
    }
    let mut body = vec![0u8; len];
    r.read_exact(&mut body).ok()?;
    Some(head.lines().next().unwrap_or("").to_string())
}

/// A daemon stand-in: `/health`, a run that starts and then never ends, and the cancel route.
fn scripted_server(seen: Arc<Mutex<Seen>>) -> String {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    std::thread::spawn(move || {
        for s in l.incoming() {
            let Ok(mut s) = s else { continue };
            let seen = seen.clone();
            std::thread::spawn(move || {
                while let Some(line) = read_request(&mut s) {
                    seen.lock().unwrap().requests.push(line.clone());
                    let json = |s: &mut TcpStream, body: &str| {
                        let _ = write!(
                            s,
                            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{body}",
                            body.len()
                        );
                    };
                    if line.starts_with("GET /health") {
                        json(&mut s, r#"{"status":"ok","version":"test","uptime_secs":1}"#);
                    } else if line.starts_with("POST /api/v1/agents/slow/runs/run-x/cancel") {
                        json(&mut s, r#"{"cancelled":true}"#);
                    } else if line.starts_with("POST /api/v1/agents/slow/runs") {
                        let _ = write!(
                            s,
                            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n\
                             data: {{\"type\":\"run\",\"run\":{{\"id\":\"run-x\",\"agent_id\":\"slow\",\"model\":\"m\",\"started_at\":0}}}}\n\n\
                             data: {{\"type\":\"step\",\"step\":1}}\n\n\
                             data: {{\"type\":\"delta\",\"step\":1,\"text\":\"partial\"}}\n\n"
                        );
                        let _ = s.flush();
                        // Never finishes: only the client can end it.
                        let mut buf = [0u8; 64];
                        while s.read(&mut buf).is_ok_and(|n| n > 0) {}
                        return;
                    } else {
                        let _ = write!(s, "HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\n\r\n");
                    }
                }
            });
        }
    });
    format!("http://{addr}")
}

#[cfg(unix)]
#[test]
fn ctrl_c_cancels_the_run() {
    let env = Env::new();
    let seen = Arc::new(Mutex::new(Seen::default()));
    let url = scripted_server(seen.clone());
    let mut child = env
        .cmd()
        .env("JAFARI_NANO_URL", &url)
        .args(["agents", "run", "slow", "wait forever"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stderr = BufReader::new(child.stderr.take().unwrap());
    let mut first = String::new();
    stderr.read_line(&mut first).unwrap();
    assert_eq!(first.trim_end(), "agent slow · model m · run run-x");
    let pid = child.id().to_string();
    assert!(Command::new("kill").args(["-INT", &pid]).status().unwrap().success());
    let start = Instant::now();
    let status = loop {
        if let Some(st) = child.try_wait().unwrap() {
            break st;
        }
        assert!(start.elapsed() < Duration::from_secs(10), "Ctrl-C did not end the run");
        std::thread::sleep(Duration::from_millis(20));
    };
    assert_eq!(status.code(), Some(130));
    let mut rest = String::new();
    stderr.read_to_string(&mut rest).unwrap();
    assert!(rest.contains("-- run run-x"), "{rest}");
    let mut out = String::new();
    child.stdout.take().unwrap().read_to_string(&mut out).unwrap();
    assert_eq!(out, "partial\n", "the half-written answer line is ended");
    let requests = seen.lock().unwrap().requests.clone();
    assert!(requests.iter().any(|r| r.starts_with("POST /api/v1/agents/slow/runs/run-x/cancel ")), "{requests:?}");
}

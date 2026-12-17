//! `jafari-nano mcp` end to end through the real binaries: a daemon (`serve`), then an MCP
//! client session over the bridge's stdin/stdout (initialize → tools/list → tools/call →
//! resources), and the clear error without a daemon.

use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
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
            if k.to_string_lossy().starts_with("JAFARI_NANO_") {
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
            .env("JAFARI_NANO_INFERENCE__RUNTIME_DIR", self.dir.path().join("no-runtime"));
        c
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

fn wait_for(path: &Path, timeout: Duration) {
    let start = Instant::now();
    while !std::fs::read(path).is_ok_and(|b| serde_json::from_slice::<Value>(&b).is_ok()) {
        assert!(start.elapsed() < timeout, "{} did not appear", path.display());
        std::thread::sleep(Duration::from_millis(50));
    }
}

struct Session {
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Session {
    fn send(&mut self, v: Value) {
        writeln!(self.stdin, "{v}").unwrap();
        self.stdin.flush().unwrap();
    }

    fn recv(&mut self) -> Value {
        let mut line = String::new();
        assert!(self.stdout.read_line(&mut line).unwrap() > 0, "the bridge closed stdout");
        serde_json::from_str(&line).unwrap_or_else(|e| panic!("stdout is not JSON-RPC ({e}): {line:?}"))
    }

    fn call(&mut self, id: u32, method: &str, params: Value) -> Value {
        self.send(json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}));
        let r = self.recv();
        assert_eq!(r["id"], id, "{r}");
        r
    }
}

#[test]
fn stdio_session_through_the_daemon() {
    let env = Env::new();
    let _daemon =
        Proc(env.cmd().args(["serve", "--port", "0"]).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap());
    wait_for(&env.data_dir().join("daemon.json"), Duration::from_secs(30));

    let mut child = env
        .cmd()
        .arg("mcp")
        .env("JAFARI_NANO_LANG", "en")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut s = Session { stdin: child.stdin.take().unwrap(), stdout: BufReader::new(child.stdout.take().unwrap()) };
    let mcp = Proc(child);

    let r = s.call(
        1,
        "initialize",
        json!({"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "e2e", "version": "1"}}),
    );
    assert_eq!(r["result"]["protocolVersion"], "2025-06-18", "{r}");
    assert_eq!(r["result"]["serverInfo"]["name"], "jafari-nano");
    s.send(json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));

    let r = s.call(2, "tools/list", json!({}));
    let names: Vec<&str> =
        r["result"]["tools"].as_array().unwrap().iter().map(|t| t["name"].as_str().unwrap()).collect();
    for t in ["hardware_report", "calculate", "list_models", "chat"] {
        assert!(names.contains(&t), "{t} missing: {names:?}");
    }
    let r = s.call(3, "tools/call", json!({"name": "calculate", "arguments": {"expression": "12*12"}}));
    assert_eq!(r["result"]["isError"], false, "{r}");
    assert_eq!(r["result"]["structuredContent"]["value"], "144", "{r}");
    let r = s.call(4, "tools/call", json!({"name": "hardware_report", "arguments": {}}));
    assert_eq!(r["result"]["isError"], false, "{r}");
    let r = s.call(5, "tools/call", json!({"name": "list_models", "arguments": {}}));
    assert_eq!(r["result"]["isError"], false, "{r}");
    // No chat model in this data dir: a tool error, not a protocol error.
    let r = s.call(6, "tools/call", json!({"name": "chat", "arguments": {"prompt": "hi"}}));
    assert_eq!(r["result"]["isError"], true, "{r}");
    let r = s.call(7, "resources/list", json!({}));
    assert_eq!(r["result"]["resources"], json!([]), "{r}");
    let r = s.call(8, "no/such/method", json!({}));
    assert_eq!(r["error"]["code"], -32601, "{r}");
    // A malformed line gets a parse error and the session continues.
    writeln!(s.stdin, "{{not json").unwrap();
    s.stdin.flush().unwrap();
    assert_eq!(s.recv()["error"]["code"], -32700);
    let r = s.call(9, "ping", json!({}));
    assert_eq!(r["result"], json!({}));

    // EOF on stdin ends the bridge cleanly.
    drop(s);
    let mut mcp = mcp;
    let start = Instant::now();
    let status = loop {
        if let Some(st) = mcp.0.try_wait().unwrap() {
            break st;
        }
        assert!(start.elapsed() < Duration::from_secs(10), "the bridge did not exit on EOF");
        std::thread::sleep(Duration::from_millis(50));
    };
    assert!(status.success(), "{status:?}");
}

#[test]
fn no_daemon_is_a_clear_error_on_stderr() {
    let env = Env::new();
    let out = env.cmd().arg("mcp").env("JAFARI_NANO_LANG", "ru").stdin(Stdio::null()).output().unwrap();
    assert_eq!(out.status.code(), Some(7));
    assert!(out.stdout.is_empty(), "stdout is reserved for the protocol");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("jafari-nano serve") && err.contains("демон Jafari Nano не запущен"), "{err}");
}

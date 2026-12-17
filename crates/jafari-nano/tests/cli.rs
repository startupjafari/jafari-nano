//! Integration tests: run the built `jafari-nano` binary and check exit codes, `--json`
//! validity and config error reporting. Each test gets an isolated environment (no
//! `JAFARI_NANO_*` from the outer shell, temporary XDG/HOME dirs).

use serde_json::Value;
use std::path::Path;
use std::process::{Command, Output};

struct Env {
    dir: tempfile::TempDir,
}

impl Env {
    fn new() -> Self {
        Env { dir: tempfile::tempdir().unwrap() }
    }

    fn path(&self) -> &Path {
        self.dir.path()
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
        let home = self.path().join("home");
        std::fs::create_dir_all(&home).unwrap();
        c.env("HOME", &home)
            .env("XDG_CONFIG_HOME", self.path().join("config"))
            .env("XDG_DATA_HOME", self.path().join("data"))
            .env("APPDATA", self.path().join("appdata"));
        c
    }

    fn run(&self, args: &[&str]) -> Output {
        self.cmd().args(args).output().unwrap()
    }

    fn write(&self, name: &str, content: &str) -> String {
        let p = self.path().join(name);
        std::fs::write(&p, content).unwrap();
        p.to_string_lossy().into_owned()
    }
}

fn json(out: &Output) -> Value {
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
        panic!(
            "stdout is not one JSON document ({e}):\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        )
    })
}

fn code(out: &Output) -> i32 {
    out.status.code().expect("exited normally")
}

#[test]
fn version_json_and_human() {
    let env = Env::new();
    let out = env.run(&["version", "--json"]);
    assert_eq!(code(&out), 0);
    let v = json(&out);
    assert_eq!(v["name"], "jafari-nano");
    assert_eq!(v["version"], env!("CARGO_PKG_VERSION"));
    let out = env.run(&["version"]);
    assert_eq!(code(&out), 0);
    assert!(String::from_utf8_lossy(&out.stdout).starts_with("jafari-nano "));
    let out = env.run(&["--version"]);
    assert_eq!(code(&out), 0);
}

#[test]
fn every_phase1_command_emits_valid_json() {
    let env = Env::new();
    for args in [
        &["--json", "info"][..],
        &["--json", "hardware"],
        &["--json", "config", "show"],
        &["--json", "config", "show", "--sources"],
        &["--json", "config", "validate"],
    ] {
        let out = env.run(args);
        assert_eq!(code(&out), 0, "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
        json(&out);
    }
    // doctor exits 0 or 1 (failed checks) but always prints a report.
    let out = env.run(&["doctor", "--json"]);
    assert!(matches!(code(&out), 0 | 1));
    let v = json(&out);
    assert_eq!(v["ok"].as_bool().unwrap(), code(&out) == 0);
    assert!(v["checks"].as_array().unwrap().iter().any(|c| c["id"] == "cpu.threads"));
}

#[test]
fn hardware_json_reports_sane_values() {
    let env = Env::new();
    let v = json(&env.run(&["hardware", "--json"]));
    let s = &v["snapshot"];
    let logical = s["logical_cores"].as_u64().unwrap();
    let physical = s["physical_cores"].as_u64().unwrap();
    let affinity = s["affinity_cores"].as_u64().unwrap();
    assert!(physical >= 1 && physical <= affinity && affinity <= logical);
    assert!(["A1", "A", "B", "C", "D"].contains(&v["hardware_profile"].as_str().unwrap()));
    assert!(v["default_threads"].as_u64().unwrap() <= physical);
    if cfg!(target_os = "linux") {
        assert!(s["host_ram_total_bytes"].as_u64().unwrap() > 0);
        assert!(v["cgroup"].is_object(), "cgroup detected on Linux");
    }
}

#[test]
fn config_sources_track_env_and_file() {
    let env = Env::new();
    let file = env.write("c.toml", "[api]\nport = 9000\n[engine]\nresource_profile = \"low_resource\"\n");
    let out = env
        .cmd()
        .args(["--json", "--config", &file, "config", "show", "--sources"])
        .env("JAFARI_NANO_API__PORT", "9100")
        .output()
        .unwrap();
    assert_eq!(code(&out), 0, "{}", String::from_utf8_lossy(&out.stderr));
    let v = json(&out);
    assert_eq!(v["config"]["api"]["port"], 9100);
    assert_eq!(v["sources"]["api.port"]["source"]["kind"], "env");
    assert_eq!(v["sources"]["api.port"]["source"]["detail"], "JAFARI_NANO_API__PORT");
    assert_eq!(v["sources"]["engine.resource_profile"]["source"]["kind"], "file");
    assert_eq!(v["sources"]["api.bind"]["source"]["kind"], "default");
    assert!(v["sources"]["engine.data_dir"]["value"].is_null());

    let human = env.cmd().args(["--config", &file, "config", "show", "--sources"]).output().unwrap();
    let text = String::from_utf8_lossy(&human.stdout);
    assert!(text.lines().any(|l| l.starts_with("engine.resource_profile") && l.contains("# file ")), "{text}");
}

#[test]
fn config_validate_names_the_field() {
    let env = Env::new();
    for (content, field) in [
        ("[api]\nport = 0\n", "api.port"),
        ("[api]\nbind = \"0.0.0.0\"\n", "api.bind"),
        ("[knowledge]\nchunk_tokens = 10\nchunk_overlap_tokens = 20\n", "knowledge.chunk_overlap_tokens"),
        ("[api]\nprot = 1\n", "prot"),
        ("[logging]\nlevel = \"info,nano=loud\"\n", "logging.level"),
    ] {
        let file = env.write("bad.toml", content);
        let out = env.run(&["config", "validate", &file, "--json"]);
        assert_eq!(code(&out), 3, "{content}");
        let v = json(&out);
        assert_eq!(v["error"]["code"], "config_invalid", "{content}");
        let msg = v["error"]["message"].as_str().unwrap();
        assert!(msg.contains(field), "`{field}` not named in: {msg}");
        assert_eq!(v["error"]["retryable"], false);

        // Human mode: message on stderr, nothing on stdout.
        let out = env.run(&["config", "validate", &file]);
        assert_eq!(code(&out), 3);
        assert!(out.stdout.is_empty());
        assert!(String::from_utf8_lossy(&out.stderr).contains(field));
    }
    let good = env.write("good.toml", "[api]\nport = 9001\n");
    let out = env.run(&["--json", "config", "validate", &good]);
    assert_eq!(code(&out), 0);
    assert_eq!(json(&out)["valid"], true);
}

#[test]
fn broken_config_fails_commands_that_need_it_but_not_version() {
    let env = Env::new();
    let bad = env.write("bad.toml", "[api]\nport = 0\n");
    let out = env.run(&["--config", &bad, "--json", "info"]);
    assert_eq!(code(&out), 3);
    assert!(json(&out)["error"]["message"].as_str().unwrap().contains("api.port"));
    assert_eq!(code(&env.run(&["--config", &bad, "version"])), 0);

    let missing = env.path().join("missing.toml");
    let out = env.run(&["--config", missing.to_str().unwrap(), "--json", "doctor"]);
    assert_eq!(code(&out), 3);
    assert!(json(&out)["error"]["message"].as_str().unwrap().contains("--config"));

    // A directory is rejected before reading.
    let out = env.run(&["--config", env.path().to_str().unwrap(), "--json", "info"]);
    assert_eq!(code(&out), 3);
}

#[test]
fn env_override_errors_name_the_field() {
    let env = Env::new();
    let out = env.cmd().args(["--json", "config", "validate"]).env("JAFARI_NANO_API__PORT", "0").output().unwrap();
    assert_eq!(code(&out), 3);
    assert!(json(&out)["error"]["message"].as_str().unwrap().contains("api.port"));
    // --no-env ignores the override.
    let out = env
        .cmd()
        .args(["--json", "config", "validate", "--no-env"])
        .env("JAFARI_NANO_API__PORT", "0")
        .output()
        .unwrap();
    assert_eq!(code(&out), 0);
}

#[test]
fn usage_errors_exit_2_and_respect_json() {
    let env = Env::new();
    let out = env.run(&["--json", "no-such-command"]);
    assert_eq!(code(&out), 2);
    assert_eq!(json(&out)["error"]["code"], "invalid_input");
    let out = env.run(&["no-such-command"]);
    assert_eq!(code(&out), 2);
    assert!(out.stdout.is_empty());
    let out = env.run(&["--log-level", "info,x=loud", "--json", "version"]);
    assert_eq!(code(&out), 2);
    assert_eq!(json(&out)["error"]["code"], "invalid_input");
}

#[test]
fn logs_go_to_stderr_only() {
    let env = Env::new();
    let out = env.run(&["-vv", "--json", "hardware"]);
    assert_eq!(code(&out), 0);
    json(&out); // stdout is still one clean JSON document
    let out = env.cmd().args(["--json", "version"]).env("JAFARI_NANO_LOGGING__FORMAT", "json").output().unwrap();
    assert_eq!(code(&out), 0);
    json(&out);
}

#[test]
fn doctor_reports_profile_and_runtime() {
    let env = Env::new();
    let runtimes = env.path().join("rt/llama-b1/bin");
    std::fs::create_dir_all(&runtimes).unwrap();
    let exe = runtimes.join(if cfg!(windows) { "llama-server.exe" } else { "llama-server" });
    std::fs::write(&exe, "").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let out = env
        .cmd()
        .args(["doctor", "--json"])
        .env("JAFARI_NANO_INFERENCE__RUNTIME_DIR", env.path().join("rt"))
        .env("JAFARI_NANO_ENGINE__HARDWARE_PROFILE", "A")
        .output()
        .unwrap();
    let v = json(&out);
    assert_eq!(v["profile"]["effective"], "A");
    assert_eq!(v["profile"]["limits"]["ram_budget_mb"], 1400);
    assert_eq!(v["runtimes"].as_array().unwrap().len(), 1);
    let runtime = v["checks"].as_array().unwrap().iter().find(|c| c["id"] == "runtime").unwrap();
    assert_eq!(runtime["status"], "ok", "{runtime}");
}

#[test]
fn hardware_watch_streams_ndjson() {
    let env = Env::new();
    let out = env.run(&["--json", "hardware", "--watch", "1", "--count", "2"]);
    if cfg!(target_os = "linux") {
        assert_eq!(code(&out), 0, "{}", String::from_utf8_lossy(&out.stderr));
        let lines: Vec<Value> =
            String::from_utf8_lossy(&out.stdout).lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[1]["rss_bytes"].as_u64().unwrap() > 0);
        assert!(lines[1]["elapsed_ms"].as_u64().unwrap() >= 1000);
    } else {
        assert_eq!(code(&out), 6, "unsupported off Linux");
    }
}

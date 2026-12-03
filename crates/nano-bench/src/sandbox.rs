//! Sandbox for the `code_tests` check (BENCHMARK_PLAN §8.1: "tests in a sandbox, separate
//! process without network, with limits").
//!
//! Model-written code is never run on the host directly. The only runner is bubblewrap:
//! - every namespace unshared (no network, own PID namespace: everything dies with it);
//! - `/usr` (and the `/lib*`, `/bin` links) read-only, a private tmpfs `/tmp`, no `/home`,
//!   no `/etc` except `/etc/alternatives`, an empty environment;
//! - `prlimit` (when present): address space 2 GiB, file size 64 MiB, CPU time;
//! - a wall-clock timeout after which the sandbox is killed.
//!
//! The solution is executed as a module named `solution` (so its `if __name__ ==
//! "__main__":` block does not run), then the tests run in the same namespace. Success needs
//! a per-run random sentinel printed after the tests and exit status 0, so an early
//! `sys.exit(0)` cannot pass. Without bubblewrap the check is reported as *ungraded*
//! instead of running unsandboxed.

use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// Result of one sandboxed run.
#[derive(Debug, Clone, PartialEq)]
pub struct SandboxRun {
    pub passed: bool,
    pub timed_out: bool,
    pub exit_code: Option<i32>,
    pub wall_ms: f64,
    /// Last bytes of stderr (traceback of a failing assert).
    pub stderr_tail: String,
}

const STDERR_TAIL: usize = 2000;

/// Python driver: reads `{"code","tests"}` JSON from stdin, runs both in one namespace.
const DRIVER: &str = r#"
import json, sys
_jn = json.loads(sys.stdin.read())
_ns = {"__name__": "solution", "__builtins__": __builtins__}
exec(compile(_jn["code"], "solution.py", "exec"), _ns)
exec(compile(_jn["tests"], "tests.py", "exec"), _ns)
sys.stdout.write(_jn["sentinel"] + "\n")
sys.stdout.flush()
"#;

/// Argument vector of the sandbox (without the driver program itself).
fn sandbox_argv(cpu_limit_s: u64) -> Option<Vec<String>> {
    let bwrap = which("bwrap")?;
    let python = "/usr/bin/python3";
    if !Path::new(python).exists() {
        return None;
    }
    let mut argv: Vec<String> = Vec::new();
    if let Some(prlimit) = which("prlimit") {
        argv.extend([
            prlimit,
            "--as=2147483648".into(),
            "--fsize=67108864".into(),
            format!("--cpu={cpu_limit_s}"),
            "--".into(),
        ]);
    }
    argv.push(bwrap);
    argv.extend(["--ro-bind", "/usr", "/usr"].map(String::from));
    for d in ["/lib", "/lib64", "/lib32", "/bin", "/sbin"] {
        let p = Path::new(d);
        match std::fs::read_link(p) {
            Ok(target) => argv.extend(["--symlink".into(), target.display().to_string(), d.into()]),
            Err(_) if p.is_dir() => argv.extend(["--ro-bind".into(), d.into(), d.into()]),
            Err(_) => {}
        }
    }
    argv.extend(
        [
            "--ro-bind-try",
            "/etc/alternatives",
            "/etc/alternatives",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--clearenv",
            "--setenv",
            "PATH",
            "/usr/bin",
            "--setenv",
            "PYTHONDONTWRITEBYTECODE",
            "1",
            "--chdir",
            "/tmp",
            python,
            "-I",
            "-S",
            "-c",
        ]
        .map(String::from),
    );
    Some(argv)
}

fn which(bin: &str) -> Option<String> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path).map(|d| d.join(bin)).find(|p| p.is_file()).map(|p| p.display().to_string())
}

/// Is the sandbox usable on this host? Checked once (runs a trivial program).
pub fn available() -> Result<(), String> {
    static AVAILABLE: OnceLock<Result<(), String>> = OnceLock::new();
    AVAILABLE
        .get_or_init(|| match run_raw("x = 1", "assert x == 1", Duration::from_secs(20)) {
            Ok(r) if r.passed => Ok(()),
            Ok(r) => Err(format!("sandbox self-test failed (exit {:?}): {}", r.exit_code, r.stderr_tail.trim())),
            Err(e) => Err(e),
        })
        .clone()
}

/// Run `code` then `tests` in the sandbox. `Err` = the sandbox itself is unavailable.
pub fn run_python_tests(code: &str, tests: &str, timeout: Duration) -> Result<SandboxRun, String> {
    available()?;
    run_raw(code, tests, timeout)
}

fn sentinel() -> String {
    format!("__jn_tests_ok_{}__", crate::llama::random_token())
}

fn run_raw(code: &str, tests: &str, timeout: Duration) -> Result<SandboxRun, String> {
    let cpu_limit = timeout.as_secs() + 5;
    let argv = sandbox_argv(cpu_limit).ok_or("bubblewrap (bwrap) or /usr/bin/python3 not found")?;
    let token = sentinel();
    let input = serde_json::json!({"code": code, "tests": tests, "sentinel": token}).to_string();
    let t0 = Instant::now();
    let mut child = Command::new(&argv[0])
        .args(&argv[1..])
        .arg(DRIVER)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn sandbox: {e}"))?;
    // Drain both pipes on threads so a chatty program cannot block on a full pipe.
    let mut out = child.stdout.take().ok_or("no stdout")?;
    let mut err = child.stderr.take().ok_or("no stderr")?;
    let out_t = std::thread::spawn(move || {
        let mut b = Vec::new();
        let _ = out.read_to_end(&mut b);
        b
    });
    let err_t = std::thread::spawn(move || {
        let mut b = Vec::new();
        let _ = err.read_to_end(&mut b);
        b
    });
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(input.as_bytes());
    }
    let mut timed_out = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break Some(s),
            Ok(None) if t0.elapsed() > timeout => {
                timed_out = true;
                let _ = child.kill();
                break child.wait().ok();
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(5)),
            Err(e) => return Err(format!("wait sandbox: {e}")),
        }
    };
    let stdout = String::from_utf8_lossy(&out_t.join().unwrap_or_default()).to_string();
    let stderr = String::from_utf8_lossy(&err_t.join().unwrap_or_default()).to_string();
    let exit_code = status.and_then(|s| s.code());
    let passed = !timed_out && exit_code == Some(0) && stdout.lines().any(|l| l.trim() == token);
    let tail_start = stderr.len().saturating_sub(STDERR_TAIL);
    let mut start = tail_start;
    while !stderr.is_char_boundary(start) {
        start += 1;
    }
    Ok(SandboxRun {
        passed,
        timed_out,
        exit_code,
        wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
        stderr_tail: stderr[start..].to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sandbox() -> bool {
        match available() {
            Ok(()) => true,
            Err(e) => {
                eprintln!("sandbox unavailable, skipping: {e}");
                false
            }
        }
    }

    #[test]
    fn passes_correct_code_and_fails_wrong_code() {
        if !sandbox() {
            return;
        }
        let t = Duration::from_secs(10);
        let ok = run_python_tests("def add(a, b):\n    return a + b", "assert add(2, 3) == 5", t).unwrap();
        assert!(ok.passed, "{ok:?}");
        let bad = run_python_tests("def add(a, b):\n    return a - b", "assert add(2, 3) == 5", t).unwrap();
        assert!(!bad.passed);
        assert!(bad.stderr_tail.contains("AssertionError"), "{}", bad.stderr_tail);
    }

    #[test]
    fn early_exit_main_block_and_isolation() {
        if !sandbox() {
            return;
        }
        let t = Duration::from_secs(10);
        // sys.exit(0) before the tests must not count as a pass.
        let r = run_python_tests("import sys\nsys.exit(0)", "assert True", t).unwrap();
        assert!(!r.passed);
        // A __main__ block (e.g. reading stdin) does not run.
        let r = run_python_tests(
            "def f():\n    return 1\nif __name__ == '__main__':\n    input()\n    raise SystemExit(3)",
            "assert f() == 1",
            t,
        )
        .unwrap();
        assert!(r.passed, "{r:?}");
        // No network, no home directory, read-only /usr.
        let probe = "import os, socket\nhome = os.path.exists('/home')\ntry:\n    socket.create_connection(('1.1.1.1', 80), timeout=1)\n    net = True\nexcept OSError:\n    net = False\ntry:\n    open('/usr/jn_probe', 'w')\n    usr_rw = True\nexcept OSError:\n    usr_rw = False";
        let r = run_python_tests(probe, "assert not home and not net and not usr_rw", t).unwrap();
        assert!(r.passed, "{r:?}");
    }

    #[test]
    fn timeout_kills_the_sandbox() {
        if !sandbox() {
            return;
        }
        let r = run_python_tests("while True:\n    pass", "assert True", Duration::from_millis(800)).unwrap();
        assert!(r.timed_out && !r.passed);
        assert!(r.wall_ms < 5000.0, "{r:?}");
    }
}

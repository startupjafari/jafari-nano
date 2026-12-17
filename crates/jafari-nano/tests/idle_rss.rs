//! Exit criterion "daemon idle RSS < 15 MB" (docs/phases/PHASE-11.md §5).
//!
//! Starts `jafari-nano serve` in an empty data dir (Nano engine attached, no model, no
//! llama.cpp runtime), waits 2 s after it publishes `daemon.json` and reads
//! `/proc/<pid>/status`. The executable is read into the page cache beforehand: the kernel
//! then maps whole 64 KiB fault-around windows of it, the usual case for a daemon (and the
//! worst one for its RSS).
//!
//! - Always: anonymous memory allocated at run time (heap, stacks, anonymous mappings)
//!   stays small. This catches eager allocations such as copying the router weights (3 MB)
//!   or loading the embedder (~64 MB) at startup, in debug builds too. The executable's own
//!   relocated data (`.data.rel.ro`, GOT) is anonymous too but grows with the amount of
//!   code, not with what the daemon does: it is reported, and bounded in optimized builds.
//! - Optimized builds only (`cargo test --release`, or `JAFARI_NANO_RSS_BIN` pointing at a
//!   release binary): total anonymous memory below 4 MiB and total RSS below 11 MiB, under
//!   the 15 MiB target with room to spare. A debug binary is several times larger and says
//!   nothing about it.

#![cfg(target_os = "linux")]

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Total RSS limit for an optimized binary. The Phase 1/11 target is < 15 MB; measured
/// 7.8 MiB locally and 8.5 MiB on CI. Without the hot-function layout (see
/// `crates/jafari-nano/build.rs`) it is 13.6–15.9 MiB, so a list gone stale after a
/// toolchain update or a refactoring fails here before the target is at risk.
const MAX_RSS_KIB: u64 = 11 * 1024;
/// Total anonymous memory limit of an optimized binary (heap, thread stacks, relocated
/// `.data.rel.ro`). Measured 1.7 MiB (release); with the router weights copied to the
/// heap it was 4.6 MiB. 2.3 MiB after wave D (agents, MCP, S3 signing, kk/ru/en catalogs).
const MAX_ANON_KIB: u64 = 4 * 1024;
/// Anonymous memory outside the executable's mappings (heap, stacks, anonymous mappings),
/// any build. Measured 1.0–1.1 MiB in debug and release builds; the router weights alone
/// would add 3 MB.
const MAX_RUNTIME_ANON_KIB: u64 = 2 * 1024;

fn status_kib(pid: u32, key: &str) -> u64 {
    std::fs::read_to_string(format!("/proc/{pid}/status"))
        .unwrap()
        .lines()
        .find_map(|l| l.strip_prefix(key).map(|v| v.trim().trim_end_matches("kB").trim().parse().unwrap()))
        .unwrap_or_else(|| panic!("{key} missing"))
}

/// Resident KiB per mapping with at least 64 KiB, largest first (for the failure message).
fn smaps_summary(pid: u32) -> String {
    let smaps = std::fs::read_to_string(format!("/proc/{pid}/smaps")).unwrap_or_default();
    let mut rows = Vec::new();
    let mut header = String::new();
    for line in smaps.lines() {
        let mut f = line.split_whitespace();
        match f.next() {
            Some("Rss:") => {
                let kib: u64 = f.next().and_then(|v| v.parse().ok()).unwrap_or(0);
                if kib >= 64 {
                    rows.push((kib, header.clone()));
                }
            }
            Some(first) if first.contains('-') && first.chars().all(|c| c.is_ascii_hexdigit() || c == '-') => {
                let perms = f.next().unwrap_or("");
                let path = line.split_whitespace().nth(5).unwrap_or("[anon]");
                header = format!("{perms} {path}");
            }
            _ => {}
        }
    }
    rows.sort_by_key(|r| std::cmp::Reverse(r.0));
    rows.iter().map(|(k, h)| format!("  {k:>6} KiB  {h}\n")).collect()
}

/// Anonymous KiB in the mappings of `exe` (its relocated read-only data and `.data`).
fn exe_anon_kib(pid: u32, exe: &Path) -> u64 {
    let exe = std::fs::canonicalize(exe).unwrap_or_else(|_| exe.to_path_buf());
    let smaps = std::fs::read_to_string(format!("/proc/{pid}/smaps")).unwrap_or_default();
    let mut in_exe = false;
    let mut total = 0;
    for line in smaps.lines() {
        let mut f = line.split_whitespace();
        match f.next() {
            Some("Anonymous:") if in_exe => total += f.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0),
            Some(first) if first.contains('-') && first.chars().all(|c| c.is_ascii_hexdigit() || c == '-') => {
                in_exe = line.split_whitespace().nth(5).is_some_and(|p| Path::new(p) == exe);
            }
            _ => {}
        }
    }
    total
}

fn wait_for(path: &Path, timeout: Duration) {
    let start = Instant::now();
    while start.elapsed() < timeout {
        if std::fs::read_to_string(path).is_ok_and(|s| s.trim_end().ends_with('}')) {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    panic!("{} did not appear within {timeout:?}", path.display());
}

#[test]
fn serve_idle_rss() {
    let (bin, optimized) = match std::env::var_os("JAFARI_NANO_RSS_BIN") {
        Some(p) => (PathBuf::from(p), true),
        None => (PathBuf::from(env!("CARGO_BIN_EXE_jafari-nano")), !cfg!(debug_assertions)),
    };
    // Drop the executable from the page cache (GNU dd, best effort), then read it back:
    // fully cached, with the same page-cache layout as after a reboot. A file the linker
    // has just written can sit in the cache in a layout that maps up to ~1 MiB more.
    let _ = Command::new("dd")
        .arg(format!("if={}", bin.display()))
        .args(["iflag=nocache", "count=0", "status=none"])
        .status();
    std::fs::read(&bin).unwrap();

    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("data");
    let home = dir.path().join("home");
    std::fs::create_dir_all(&home).unwrap();
    let mut cmd = Command::new(&bin);
    for (k, _) in std::env::vars_os() {
        if k.to_string_lossy().starts_with("JAFARI_NANO_") {
            cmd.env_remove(k);
        }
    }
    let mut child = cmd
        .args(["serve", "--port", "0"])
        .env("HOME", &home)
        .env("XDG_CONFIG_HOME", dir.path().join("config"))
        .env("JAFARI_NANO_ENGINE__DATA_DIR", &data)
        .env("JAFARI_NANO_INFERENCE__RUNTIME_DIR", dir.path().join("no-runtime"))
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let pid = child.id();
    wait_for(&data.join("daemon.json"), Duration::from_secs(30));
    std::thread::sleep(Duration::from_secs(2));
    let rss = status_kib(pid, "VmRSS:");
    let anon = status_kib(pid, "RssAnon:");
    let file = status_kib(pid, "RssFile:");
    let exe_anon = exe_anon_kib(pid, &bin);
    let summary = smaps_summary(pid);
    let _ = child.kill();
    let _ = child.wait();

    let runtime_anon = anon.saturating_sub(exe_anon);
    println!(
        "{}: idle RSS {rss} KiB (anon {anon} KiB = {runtime_anon} KiB run time + {exe_anon} KiB relocated \
         executable data, file {file} KiB)\n{summary}",
        bin.display()
    );
    assert!(
        runtime_anon <= MAX_RUNTIME_ANON_KIB,
        "idle anonymous memory outside the executable {runtime_anon} KiB > {MAX_RUNTIME_ANON_KIB} KiB"
    );
    if optimized {
        assert!(anon <= MAX_ANON_KIB, "idle anonymous memory {anon} KiB > {MAX_ANON_KIB} KiB");
        assert!(
            rss < MAX_RSS_KIB,
            "idle RSS {rss} KiB >= {MAX_RSS_KIB} KiB. If the executable's code (r-xp) dominates, \
             regenerate crates/jafari-nano/link/hot-functions.txt with scripts/hot-functions.py"
        );
    }
}

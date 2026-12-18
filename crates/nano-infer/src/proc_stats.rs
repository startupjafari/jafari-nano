//! Process memory and CPU sampling from `/proc` (Linux). Used to measure the runtime
//! child after load (footprint refinement), to verify that cancellation really freed the
//! CPU, and in lifecycle tests (no orphans, memory returned).
//!
//! On other platforms every function returns `None`/empty: measurements are then simply
//! not recorded, estimates stay `Estimated`.

use std::path::Path;
use std::sync::OnceLock;

/// Memory of one process or a process tree, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ProcMem {
    pub rss_bytes: u64,
    pub rss_anon_bytes: u64,
    pub rss_file_bytes: u64,
    /// Peak resident set (`VmHWM`).
    pub hwm_bytes: u64,
}

impl ProcMem {
    fn add(self, o: ProcMem) -> ProcMem {
        ProcMem {
            rss_bytes: self.rss_bytes + o.rss_bytes,
            rss_anon_bytes: self.rss_anon_bytes + o.rss_anon_bytes,
            rss_file_bytes: self.rss_file_bytes + o.rss_file_bytes,
            hwm_bytes: self.hwm_bytes + o.hwm_bytes,
        }
    }
}

/// Parse `/proc/<pid>/status`.
pub fn proc_mem(pid: u32) -> Option<ProcMem> {
    let raw = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    Some(parse_status(&raw))
}

fn parse_status(raw: &str) -> ProcMem {
    let mut m = ProcMem::default();
    for line in raw.lines() {
        let Some((k, v)) = line.split_once(':') else { continue };
        let kib = v.split_whitespace().next().and_then(|n| n.parse::<u64>().ok()).unwrap_or(0) * 1024;
        match k {
            "VmRSS" => m.rss_bytes = kib,
            "RssAnon" => m.rss_anon_bytes = kib,
            "RssFile" => m.rss_file_bytes = kib,
            "VmHWM" => m.hwm_bytes = kib,
            _ => {}
        }
    }
    m
}

/// Fields of `/proc/<pid>/stat` after the `(comm)` part, which may contain spaces.
fn stat_fields(pid: u32) -> Option<Vec<String>> {
    let raw = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let rest = raw.rsplit_once(')')?.1;
    Some(rest.split_whitespace().map(str::to_string).collect())
}

/// True when the process exists and is not a zombie.
pub fn is_alive(pid: u32) -> bool {
    match stat_fields(pid) {
        Some(f) => f.first().is_some_and(|state| state != "Z" && state != "X"),
        None => false,
    }
}

/// Parent pid.
pub fn parent_pid(pid: u32) -> Option<u32> {
    stat_fields(pid)?.get(1)?.parse().ok()
}

/// User + system CPU time of one process in clock ticks.
pub fn cpu_ticks(pid: u32) -> Option<u64> {
    let f = stat_fields(pid)?;
    // After `)`: state(0) ppid(1) ... utime(11) stime(12).
    let utime: u64 = f.get(11)?.parse().ok()?;
    let stime: u64 = f.get(12)?.parse().ok()?;
    Some(utime + stime)
}

/// CPU time consumed by the live threads of `pid`, in nanoseconds: the sum of
/// `/proc/<pid>/task/*/schedstat` (ns precision), or `utime+stime` ticks converted to ns
/// when schedstat is unavailable (10 ms resolution). Threads that exit drop out of the
/// sum, so callers must use saturating deltas.
pub fn cpu_ns(pid: u32) -> Option<u64> {
    let ticks = cpu_ticks(pid)?;
    let mut total = 0u64;
    let mut any = false;
    if let Ok(dir) = std::fs::read_dir(format!("/proc/{pid}/task")) {
        for e in dir.flatten() {
            let Ok(s) = std::fs::read_to_string(e.path().join("schedstat")) else { continue };
            if let Some(ns) = s.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()) {
                total = total.saturating_add(ns);
                any = true;
            }
        }
    }
    if any { Some(total) } else { Some(ticks.saturating_mul(1_000_000_000 / clock_ticks_per_sec().max(1))) }
}

/// True once `pid` no longer runs anything: reaped, or a zombie whose threads have all
/// exited (the address-space teardown happens before that point).
pub fn has_stopped(pid: u32) -> bool {
    let Some(f) = stat_fields(pid) else { return true };
    if !f.first().is_some_and(|s| s == "Z" || s == "X") {
        return false;
    }
    std::fs::read_dir(format!("/proc/{pid}/task")).map(|d| d.count() <= 1).unwrap_or(true)
}

/// All descendants of `pid` (children, grandchildren, ...), found by scanning `/proc`.
pub fn descendants(pid: u32) -> Vec<u32> {
    let Ok(dir) = std::fs::read_dir("/proc") else { return Vec::new() };
    let pairs: Vec<(u32, u32)> = dir
        .filter_map(|e| e.ok()?.file_name().to_str()?.parse::<u32>().ok())
        .filter_map(|p| Some((p, parent_pid(p)?)))
        .collect();
    let mut out = Vec::new();
    let mut frontier = vec![pid];
    while let Some(parent) = frontier.pop() {
        for &(child, ppid) in &pairs {
            if ppid == parent && !out.contains(&child) && out.len() < 4096 {
                out.push(child);
                frontier.push(child);
            }
        }
    }
    out
}

/// Memory of `pid` plus all its descendants.
pub fn tree_mem(pid: u32) -> Option<ProcMem> {
    let root = proc_mem(pid)?;
    Some(descendants(pid).into_iter().filter_map(proc_mem).fold(root, ProcMem::add))
}

/// CPU ticks of `pid` plus all its live descendants.
pub fn tree_cpu_ticks(pid: u32) -> Option<u64> {
    let root = cpu_ticks(pid)?;
    Some(descendants(pid).into_iter().filter_map(cpu_ticks).fold(root, |a, b| a + b))
}

/// Kernel clock ticks per second (`getconf CLK_TCK`), 100 when unknown.
pub fn clock_ticks_per_sec() -> u64 {
    static TCK: OnceLock<u64> = OnceLock::new();
    *TCK.get_or_init(|| {
        std::process::Command::new("getconf")
            .arg("CLK_TCK")
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| s.trim().parse().ok())
            .filter(|&t| t > 0)
            .unwrap_or(100)
    })
}

/// Whether `/proc` is available (Linux).
pub fn supported() -> bool {
    Path::new("/proc/self/status").exists()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_status() {
        let m = parse_status("Name:\tx\nVmHWM:\t  2048 kB\nVmRSS:\t  1024 kB\nRssAnon:\t 512 kB\nRssFile:\t 256 kB\n");
        assert_eq!(m.rss_bytes, 1024 * 1024);
        assert_eq!(m.hwm_bytes, 2048 * 1024);
        assert_eq!(m.rss_anon_bytes, 512 * 1024);
        assert_eq!(m.rss_file_bytes, 256 * 1024);
    }

    #[test]
    fn reads_own_process() {
        if !supported() {
            return;
        }
        let me = std::process::id();
        assert!(is_alive(me));
        assert!(proc_mem(me).unwrap().rss_bytes > 0);
        assert!(cpu_ticks(me).is_some());
        // Burn CPU until the ns counter moves past its start. It sums the *live* threads,
        // so another test thread exiting meanwhile can take its share out of the sum:
        // keep burning (bounded) instead of measuring once.
        let a = cpu_ns(me).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut x = 0u64;
        let mut moved = false;
        while !moved && std::time::Instant::now() < deadline {
            for i in 0..5_000_000u64 {
                x = x.wrapping_mul(31).wrapping_add(i);
            }
            moved = cpu_ns(me).unwrap() > a;
        }
        std::hint::black_box(x);
        assert!(moved, "cpu_ns did not grow within 5 s of busy work");
        assert!(!has_stopped(me));
        assert!(has_stopped(u32::MAX - 1));
        assert!(tree_mem(me).unwrap().rss_bytes >= proc_mem(me).unwrap().rss_bytes / 2);
        assert!(!is_alive(u32::MAX - 1));
        assert!(clock_ticks_per_sec() > 0);
    }
}

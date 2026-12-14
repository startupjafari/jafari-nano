//! Minimal Linux `/proc` and cgroup v2 readers (no `unsafe`, no extra crates).
//!
//! Units: memory in KiB as the kernel reports it in `/proc/<pid>/status`, CPU in clock
//! ticks (`/proc/<pid>/stat`) converted with `CLK_TCK`, cgroup values in bytes / µs.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Fields of `/proc/<pid>/stat` we need. Times are in clock ticks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ProcStat {
    pub pid: u32,
    pub ppid: u32,
    pub utime: u64,
    pub stime: u64,
    /// CPU of children that this process has waited for.
    pub cutime: u64,
    pub cstime: u64,
    /// Process start, ticks after boot.
    pub starttime: u64,
}

/// Memory fields of `/proc/<pid>/status`, KiB. Kernel threads have none (all zero).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ProcMem {
    pub vm_rss_kib: u64,
    /// Peak resident set ("high water mark"), tracked by the kernel exactly.
    pub vm_hwm_kib: u64,
    pub rss_anon_kib: u64,
    pub rss_file_kib: u64,
    pub rss_shmem_kib: u64,
}

/// Clock ticks per second (`getconf CLK_TCK`, practically always 100 on Linux).
pub fn clk_tck() -> u64 {
    static TCK: OnceLock<u64> = OnceLock::new();
    *TCK.get_or_init(|| {
        std::process::Command::new("getconf")
            .arg("CLK_TCK")
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| s.trim().parse::<u64>().ok())
            .filter(|&t| t > 0)
            .unwrap_or(100)
    })
}

/// Parse the contents of `/proc/<pid>/stat`. The command name may contain spaces and
/// parentheses, so fields are counted after the *last* `)`.
pub fn parse_stat(pid: u32, raw: &str) -> Option<ProcStat> {
    let rest = &raw[raw.rfind(')')? + 1..];
    let f: Vec<&str> = rest.split_whitespace().collect();
    // After ")": state(0) ppid(1) pgrp(2) session(3) tty(4) tpgid(5) flags(6) minflt(7)
    // cminflt(8) majflt(9) cmajflt(10) utime(11) stime(12) cutime(13) cstime(14)
    // priority(15) nice(16) num_threads(17) itrealvalue(18) starttime(19)
    let num = |i: usize| f.get(i).and_then(|s| s.parse::<i64>().ok()).map(|v| v.max(0) as u64);
    Some(ProcStat {
        pid,
        ppid: num(1)? as u32,
        utime: num(11)?,
        stime: num(12)?,
        cutime: num(13)?,
        cstime: num(14)?,
        starttime: num(19)?,
    })
}

pub fn read_stat(pid: u32) -> Option<ProcStat> {
    parse_stat(pid, &fs::read_to_string(format!("/proc/{pid}/stat")).ok()?)
}

/// Parse the memory lines of `/proc/<pid>/status`.
pub fn parse_status_mem(raw: &str) -> ProcMem {
    let mut m = ProcMem::default();
    for line in raw.lines() {
        let Some((k, v)) = line.split_once(':') else { continue };
        let kib = || v.split_whitespace().next().and_then(|x| x.parse::<u64>().ok()).unwrap_or(0);
        match k {
            "VmRSS" => m.vm_rss_kib = kib(),
            "VmHWM" => m.vm_hwm_kib = kib(),
            "RssAnon" => m.rss_anon_kib = kib(),
            "RssFile" => m.rss_file_kib = kib(),
            "RssShmem" => m.rss_shmem_kib = kib(),
            _ => {}
        }
    }
    m
}

pub fn read_mem(pid: u32) -> Option<ProcMem> {
    Some(parse_status_mem(&fs::read_to_string(format!("/proc/{pid}/status")).ok()?))
}

/// All numeric entries of `/proc`.
pub fn list_pids() -> Vec<u32> {
    let Ok(rd) = fs::read_dir("/proc") else { return Vec::new() };
    rd.filter_map(|e| e.ok()?.file_name().to_str()?.parse::<u32>().ok()).collect()
}

/// `root` and all its live descendants. `/proc/<pid>/task/*/children` needs
/// CONFIG_PROC_CHILDREN (absent on WSL2), so the tree is built from every process' ppid.
pub fn process_tree(root: u32) -> Vec<ProcStat> {
    let all: Vec<ProcStat> = list_pids().into_iter().filter_map(read_stat).collect();
    tree_from(root, &all)
}

/// Select `root` and its descendants from a process list (pure; unit-tested).
pub fn tree_from(root: u32, all: &[ProcStat]) -> Vec<ProcStat> {
    let mut children: HashMap<u32, Vec<usize>> = HashMap::new();
    let mut root_idx = None;
    for (i, p) in all.iter().enumerate() {
        children.entry(p.ppid).or_default().push(i);
        if p.pid == root {
            root_idx = Some(i);
        }
    }
    let Some(r) = root_idx else { return Vec::new() };
    let mut out = vec![all[r]];
    let mut stack = vec![root];
    while let Some(pid) = stack.pop() {
        if let Some(kids) = children.get(&pid) {
            for &k in kids {
                if all[k].pid != pid && all[k].pid != root {
                    out.push(all[k]);
                    stack.push(all[k].pid);
                }
            }
        }
    }
    out
}

/// CPU seconds of a process tree: root's own + reaped children + live descendants' own.
pub fn tree_cpu_seconds(tree: &[ProcStat]) -> f64 {
    let Some(root) = tree.first() else { return 0.0 };
    let ticks = root.utime
        + root.stime
        + root.cutime
        + root.cstime
        + tree.iter().skip(1).map(|p| p.utime + p.stime).sum::<u64>();
    ticks as f64 / clk_tck() as f64
}

/// CPU seconds of a pid and its live descendants right now.
pub fn cpu_seconds_of(root: u32) -> Option<f64> {
    let tree = process_tree(root);
    if tree.is_empty() { None } else { Some(tree_cpu_seconds(&tree)) }
}

/// `/proc/loadavg` 1/5/15-minute values. Host-wide even inside a container.
pub fn loadavg() -> Option<[f64; 3]> {
    let raw = fs::read_to_string("/proc/loadavg").ok()?;
    let mut it = raw.split_whitespace().map(|x| x.parse::<f64>().ok());
    Some([it.next()??, it.next()??, it.next()??])
}

/// `MemTotal` / `Cached` etc. from `/proc/meminfo`, KiB.
pub fn meminfo_kib(key: &str) -> Option<u64> {
    let raw = fs::read_to_string("/proc/meminfo").ok()?;
    raw.lines().find_map(|l| {
        let (k, v) = l.split_once(':')?;
        (k == key).then(|| v.split_whitespace().next()?.parse().ok())?
    })
}

/// Seconds since boot.
pub fn uptime_s() -> Option<f64> {
    fs::read_to_string("/proc/uptime").ok()?.split_whitespace().next()?.parse().ok()
}

/// Short command name (`/proc/<pid>/comm`).
pub fn comm(pid: u32) -> String {
    fs::read_to_string(format!("/proc/{pid}/comm")).map(|s| s.trim().to_string()).unwrap_or_default()
}

/// Top `n` processes by CPU% over a short window (two `/proc` scans `window_ms` apart).
/// Inside a container only the container's processes are visible.
pub fn top_cpu(n: usize, window_ms: u64) -> Vec<String> {
    let snap = || -> HashMap<u32, u64> {
        list_pids().into_iter().filter_map(read_stat).map(|s| (s.pid, s.utime + s.stime)).collect()
    };
    let a = snap();
    std::thread::sleep(std::time::Duration::from_millis(window_ms));
    let b = snap();
    let secs = window_ms as f64 / 1000.0;
    let mut rows: Vec<(f64, u32)> = b
        .iter()
        .filter_map(|(pid, t1)| {
            let t0 = a.get(pid)?;
            let pct = (t1.saturating_sub(*t0)) as f64 / clk_tck() as f64 / secs * 100.0;
            (pct > 0.0).then_some((pct, *pid))
        })
        .collect();
    rows.sort_by(|x, y| y.0.total_cmp(&x.0));
    rows.into_iter().take(n).map(|(pct, pid)| format!("{pct:.0}% {}", comm(pid))).collect()
}

/// cgroup v2 directory of a process (`0::/path` line of `/proc/<pid>/cgroup`).
pub fn cgroup_dir(pid: u32) -> Option<PathBuf> {
    let raw = fs::read_to_string(format!("/proc/{pid}/cgroup")).ok()?;
    let rel = raw.lines().find_map(|l| l.strip_prefix("0::"))?;
    let dir = Path::new("/sys/fs/cgroup").join(rel.trim_start_matches('/'));
    dir.join("cgroup.procs").exists().then_some(dir)
}

fn read_u64(path: &Path) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse().ok()
}

fn read_keyed(path: &Path, key: &str) -> Option<u64> {
    fs::read_to_string(path).ok()?.lines().find_map(|l| {
        let (k, v) = l.split_once(' ')?;
        (k == key).then(|| v.trim().parse().ok())?
    })
}

/// One reading of the cgroup files we care about.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CgroupReading {
    pub memory_current: Option<u64>,
    pub memory_peak: Option<u64>,
    pub anon: Option<u64>,
    pub file: Option<u64>,
    pub cpu_usage_usec: Option<u64>,
    pub oom_kill: Option<u64>,
}

pub fn read_cgroup(dir: &Path) -> CgroupReading {
    CgroupReading {
        memory_current: read_u64(&dir.join("memory.current")),
        memory_peak: read_u64(&dir.join("memory.peak")),
        anon: read_keyed(&dir.join("memory.stat"), "anon"),
        file: read_keyed(&dir.join("memory.stat"), "file"),
        cpu_usage_usec: read_keyed(&dir.join("cpu.stat"), "usage_usec"),
        oom_kill: read_keyed(&dir.join("memory.events"), "oom_kill"),
    }
}

/// Static limits of a cgroup.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CgroupLimits {
    pub path: String,
    /// `memory.max` in bytes; `None` = "max" (unlimited) or unreadable.
    pub memory_max: Option<u64>,
    pub memory_swap_max: Option<u64>,
    /// `cpu.max` quota in cores; `None` = unlimited.
    pub cpu_quota_cores: Option<f64>,
    pub cpuset_effective: Option<String>,
}

pub fn cgroup_limits(dir: &Path) -> CgroupLimits {
    let cpu_quota_cores = fs::read_to_string(dir.join("cpu.max")).ok().and_then(|s| {
        let mut it = s.split_whitespace();
        let quota = it.next()?.parse::<f64>().ok()?; // "max" → None
        let period = it.next()?.parse::<f64>().ok()?;
        (period > 0.0).then_some(quota / period)
    });
    CgroupLimits {
        path: dir.display().to_string(),
        memory_max: read_u64(&dir.join("memory.max")),
        memory_swap_max: read_u64(&dir.join("memory.swap.max")),
        cpu_quota_cores,
        cpuset_effective: fs::read_to_string(dir.join("cpuset.cpus.effective")).ok().map(|s| s.trim().to_string()),
    }
}

/// PIDs in a cgroup (`cgroup.procs`).
pub fn cgroup_procs(dir: &Path) -> Vec<u32> {
    fs::read_to_string(dir.join("cgroup.procs"))
        .map(|s| s.lines().filter_map(|l| l.trim().parse().ok()).collect())
        .unwrap_or_default()
}

/// Parse a CPU list like `0-3,6,8-9` into indices.
pub fn parse_cpu_list(s: &str) -> Vec<u32> {
    let mut out = Vec::new();
    for part in s.trim().split(',').filter(|p| !p.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => {
                if let (Ok(a), Ok(b)) = (a.trim().parse::<u32>(), b.trim().parse::<u32>()) {
                    out.extend(a..=b);
                }
            }
            None => {
                if let Ok(a) = part.trim().parse::<u32>() {
                    out.push(a);
                }
            }
        }
    }
    out
}

/// CPUs this process may run on (`Cpus_allowed_list` of `/proc/self/status`).
pub fn affinity_cpus() -> Vec<u32> {
    fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find_map(|l| l.strip_prefix("Cpus_allowed_list:").map(parse_cpu_list)))
        .unwrap_or_default()
}

/// Number of distinct physical cores among `cpus` (package id + core id from sysfs).
pub fn physical_cores(cpus: &[u32]) -> u32 {
    let mut seen = std::collections::BTreeSet::new();
    for c in cpus {
        let base = format!("/sys/devices/system/cpu/cpu{c}/topology");
        let core = fs::read_to_string(format!("{base}/core_id")).ok().map(|s| s.trim().to_string());
        let pkg = fs::read_to_string(format!("{base}/physical_package_id")).ok().map(|s| s.trim().to_string());
        match core {
            Some(core) => seen.insert((pkg.unwrap_or_default(), core)),
            None => seen.insert((String::new(), format!("cpu{c}"))),
        };
    }
    seen.len() as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stat_with_spaces_and_parens_in_comm() {
        let raw = "1234 (my (weird) proc) S 1 1234 1234 0 -1 4194560 100 0 0 0 250 50 7 3 20 0 4 0 98765 \
                   1000000 200 18446744073709551615 0 0 0 0 0 0 0 0 0 0 0 0 17 0 0 0 0 0 0";
        let s = parse_stat(1234, raw).unwrap();
        assert_eq!((s.ppid, s.utime, s.stime, s.cutime, s.cstime, s.starttime), (1, 250, 50, 7, 3, 98765));
    }

    #[test]
    fn status_memory_lines() {
        let raw = "Name:\tx\nVmHWM:\t  2048 kB\nVmRSS:\t  1024 kB\nRssAnon:\t 512 kB\nRssFile:\t 500 kB\n\
                   RssShmem:\t 12 kB\n";
        let m = parse_status_mem(raw);
        assert_eq!(
            (m.vm_rss_kib, m.vm_hwm_kib, m.rss_anon_kib, m.rss_file_kib, m.rss_shmem_kib),
            (1024, 2048, 512, 500, 12)
        );
    }

    #[test]
    fn tree_selection() {
        let p = |pid, ppid| ProcStat { pid, ppid, ..Default::default() };
        let all = [p(1, 0), p(10, 1), p(11, 10), p(12, 11), p(20, 1), p(13, 10)];
        let mut t: Vec<u32> = tree_from(10, &all).iter().map(|s| s.pid).collect();
        t.sort();
        assert_eq!(t, vec![10, 11, 12, 13]);
        assert!(tree_from(99, &all).is_empty());
    }

    #[test]
    fn cpu_list_parsing() {
        assert_eq!(parse_cpu_list("0-3"), vec![0, 1, 2, 3]);
        assert_eq!(parse_cpu_list("0,2"), vec![0, 2]);
        assert_eq!(parse_cpu_list("0-1,4,6-7\n"), vec![0, 1, 4, 6, 7]);
        assert!(parse_cpu_list("").is_empty());
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn self_is_readable() {
        let me = std::process::id();
        assert!(read_stat(me).is_some());
        assert!(read_mem(me).unwrap().vm_rss_kib > 0);
        assert!(!process_tree(me).is_empty());
        assert!(loadavg().is_some());
        assert!(clk_tck() > 0);
    }
}

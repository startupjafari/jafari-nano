//! Environment and bench-noise capture (BENCHMARK_PLAN §1.2, §5.2).

use crate::procfs;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use std::process::Command;

/// Where and on what a result was measured.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct Environment {
    pub cpu: String,
    pub simd: Vec<String>,
    pub arch: String,
    pub kernel: String,
    /// `wsl2`, `container`, `wsl2+container` or `none`.
    pub virtualized: String,
    pub host_logical_cpus: u32,
    pub host_mem_mib: u64,
    /// CPUs in this process' affinity mask.
    pub affinity_cpus: Vec<u32>,
    /// Physical cores among `affinity_cpus` (TD-014 thread default).
    pub physical_cores: u32,
    pub cgroup: Option<CgroupLimitsInfo>,
    pub docker_version: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct CgroupLimitsInfo {
    pub path: String,
    pub memory_max_mib: Option<u64>,
    pub memory_swap_max_mib: Option<u64>,
    pub cpu_quota_cores: Option<f64>,
    pub cpuset_effective: Option<String>,
}

const SIMD_FLAGS: &[&str] =
    &["sse4_2", "avx", "avx2", "fma", "f16c", "avx512f", "avx512_vnni", "avx_vnni", "amx_int8", "sha_ni"];

impl Environment {
    pub fn capture() -> Environment {
        let cpuinfo = fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
        let field = |key: &str| {
            cpuinfo.lines().find_map(|l| {
                let (k, v) = l.split_once(':')?;
                (k.trim() == key).then(|| v.trim().to_string())
            })
        };
        let flags: Vec<String> = field("flags").unwrap_or_default().split_whitespace().map(str::to_string).collect();
        let simd = SIMD_FLAGS.iter().filter(|f| flags.iter().any(|x| x == *f)).map(|f| f.to_string()).collect();
        let kernel = fs::read_to_string("/proc/sys/kernel/osrelease").unwrap_or_default().trim().to_string();
        let wsl = kernel.to_ascii_lowercase().contains("microsoft");
        let container = in_container();
        let virtualized = match (wsl, container) {
            (true, true) => "wsl2+container",
            (true, false) => "wsl2",
            (false, true) => "container",
            (false, false) => "none",
        }
        .to_string();
        let affinity = procfs::affinity_cpus();
        let cgroup = procfs::cgroup_dir(std::process::id()).map(|d| {
            let l = procfs::cgroup_limits(&d);
            CgroupLimitsInfo {
                path: l.path,
                memory_max_mib: l.memory_max.map(|b| b / (1024 * 1024)),
                memory_swap_max_mib: l.memory_swap_max.map(|b| b / (1024 * 1024)),
                cpu_quota_cores: l.cpu_quota_cores,
                cpuset_effective: l.cpuset_effective,
            }
        });
        Environment {
            cpu: field("model name").unwrap_or_else(|| "unknown".into()),
            simd,
            arch: std::env::consts::ARCH.to_string(),
            kernel,
            virtualized,
            host_logical_cpus: std::thread::available_parallelism().map(|n| n.get() as u32).unwrap_or(0).max(
                fs::read_to_string("/sys/devices/system/cpu/online")
                    .map(|s| procfs::parse_cpu_list(&s).len() as u32)
                    .unwrap_or(0),
            ),
            host_mem_mib: procfs::meminfo_kib("MemTotal").unwrap_or(0) / 1024,
            physical_cores: procfs::physical_cores(&affinity),
            affinity_cpus: affinity,
            cgroup,
            docker_version: std::env::var("JN_DOCKER_VERSION").ok().filter(|s| !s.is_empty()),
        }
    }

    /// Default inference threads: physical cores in the affinity mask, capped by the cgroup
    /// CPU quota (TD-014). Never all logical CPUs by default.
    pub fn default_threads(&self) -> u32 {
        let quota = self.cgroup.as_ref().and_then(|c| c.cpu_quota_cores).map(|q| q.floor().max(1.0) as u32);
        let phys = self.physical_cores.max(1);
        quota.map_or(phys, |q| phys.min(q))
    }

    /// Memory limit visible to this process, MiB.
    pub fn mem_limit_mib(&self) -> Option<u64> {
        self.cgroup.as_ref().and_then(|c| c.memory_max_mib)
    }
}

fn in_container() -> bool {
    // cgroup namespace root ("0::/") with a memory limit on the root is a container.
    let ns_root = fs::read_to_string("/proc/self/cgroup").map(|s| s.trim() == "0::/").unwrap_or(false);
    let limited = fs::read_to_string("/sys/fs/cgroup/memory.max").map(|s| s.trim() != "max").unwrap_or(false);
    Path::new("/.dockerenv").exists() || (ns_root && limited)
}

/// Host noise at one point in time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct NoisePoint {
    /// 1/5/15-minute load average; NaN (JSON `null`) when `/proc/loadavg` is unreadable.
    #[serde(deserialize_with = "de_loadavg")]
    pub loadavg: [f64; 3],
    /// Top processes by CPU over a 0.5 s window (only container processes when inside one).
    pub top_cpu: Vec<String>,
}

impl NoisePoint {
    pub fn capture() -> NoisePoint {
        NoisePoint { loadavg: procfs::loadavg().unwrap_or([f64::NAN; 3]), top_cpu: procfs::top_cpu(3, 500) }
    }
}

/// Noise record of a run: before/after points and the quiet-bench verdict.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct Noise {
    pub before: NoisePoint,
    pub after: Option<NoisePoint>,
    /// Quiet threshold for loadavg(1m) used for the verdict (BENCHMARK_PLAN §5.2: < 0.5).
    pub max_quiet_load: f64,
    /// loadavg(1m) before or after exceeded the threshold.
    pub noisy_host: bool,
}

impl Noise {
    pub fn begin(max_quiet_load: f64) -> Noise {
        let before = NoisePoint::capture();
        let noisy_host = is_loaded(before.loadavg[0], max_quiet_load);
        Noise { before, after: None, max_quiet_load, noisy_host }
    }

    pub fn end(&mut self) {
        let after = NoisePoint::capture();
        if is_loaded(after.loadavg[0], self.max_quiet_load) {
            self.noisy_host = true;
        }
        self.after = Some(after);
    }
}

/// serde_json writes NaN as `null`; read it back as NaN so such files stay readable.
fn de_loadavg<'de, D: serde::Deserializer<'de>>(d: D) -> Result<[f64; 3], D::Error> {
    let v: [Option<f64>; 3] = Deserialize::deserialize(d)?;
    Ok(v.map(|x| x.unwrap_or(f64::NAN)))
}

/// NaN (unreadable loadavg) counts as loaded: a quiet verdict needs evidence.
fn is_loaded(load_1m: f64, max_quiet_load: f64) -> bool {
    load_1m.is_nan() || load_1m >= max_quiet_load
}

/// Engine identification: git sha of the working tree (or `JN_GIT_SHA` when `.git` is not
/// available, e.g. inside a profile container).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct EngineInfo {
    pub git_sha: Option<String>,
    /// Uncommitted changes in the tree at measurement time.
    pub dirty: Option<bool>,
    pub version: String,
}

impl EngineInfo {
    pub fn capture() -> EngineInfo {
        let env_sha = std::env::var("JN_GIT_SHA").ok().filter(|s| !s.is_empty());
        let env_dirty = std::env::var("JN_GIT_DIRTY").ok().map(|s| s == "1" || s == "true");
        let git = |args: &[&str]| {
            Command::new("git")
                .args(args)
                .output()
                .ok()
                .filter(|o| o.status.success())
                .and_then(|o| String::from_utf8(o.stdout).ok())
        };
        let git_sha = env_sha.or_else(|| git(&["rev-parse", "HEAD"]).map(|s| s.trim().to_string()));
        let dirty =
            env_dirty.or_else(|| git(&["status", "--porcelain", "--untracked-files=no"]).map(|s| !s.trim().is_empty()));
        EngineInfo { git_sha, dirty, version: crate::VERSION.to_string() }
    }
}

/// UTC timestamp `YYYY-MM-DDTHH:MM:SSZ` without a date crate (civil-from-days algorithm).
pub fn utc_now() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    format_utc(secs)
}

pub fn format_utc(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    // Howard Hinnant, "chrono-compatible low-level date algorithms".
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, (rem % 3600) / 60, rem % 60)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utc_formatting() {
        assert_eq!(format_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_utc(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(format_utc(1_798_761_599), "2026-12-31T23:59:59Z");
    }

    #[test]
    fn capture_does_not_panic() {
        let e = Environment::capture();
        assert!(e.host_logical_cpus >= 1);
        assert!(e.default_threads() >= 1);
        // The kernel release comes from /proc (Linux only).
        assert_eq!(!e.kernel.is_empty(), cfg!(target_os = "linux"));
    }
}

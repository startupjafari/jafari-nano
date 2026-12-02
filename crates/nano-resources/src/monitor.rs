//! Live sampling of one process and its cgroup (RSS, CPU time, cgroup memory/CPU).
//!
//! The cgroup directory is resolved once in [`ProcessMonitor::new`]; [`ProcessMonitor::sample`]
//! then reads a handful of small pseudo-files, cheap enough for a 10 Hz sampler.
//!
//! Linux only for now. On other platforms `sample` returns `NanoError::Unsupported`
//! instead of made-up zeros.

use nano_core::{NanoError, NanoResult};
use serde::{Deserialize, Serialize};
use std::time::Instant;

/// One measurement. `None` = the value is not available on this system (for example
/// `memory.peak` needs Linux ≥ 5.19, cgroup counters need a mounted cgroup).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct ProcessSample {
    /// Milliseconds since the monitor was created.
    pub elapsed_ms: u64,
    /// Resident set size (`VmRSS`).
    pub rss_bytes: Option<u64>,
    /// Peak RSS of the process so far (`VmHWM`).
    pub rss_peak_bytes: Option<u64>,
    /// User + system CPU time of all threads, microseconds (10 ms resolution: the kernel
    /// reports clock ticks).
    pub cpu_time_us: Option<u64>,
    pub threads: Option<u32>,
    /// cgroup `memory.current` (v1: `memory.usage_in_bytes`). Includes page cache, e.g.
    /// mmap'd model weights: the honest load on a small machine.
    pub cgroup_memory_current_bytes: Option<u64>,
    /// cgroup `memory.peak` (v1: `memory.max_usage_in_bytes`).
    pub cgroup_memory_peak_bytes: Option<u64>,
    /// cgroup CPU usage (`cpu.stat usage_usec`, v1: `cpuacct.usage`), microseconds.
    pub cgroup_cpu_usage_us: Option<u64>,
}

impl ProcessSample {
    /// Average number of CPU cores the process used between `earlier` and `self`.
    pub fn cpu_cores_since(&self, earlier: &ProcessSample) -> Option<f64> {
        let wall_ms = self.elapsed_ms.checked_sub(earlier.elapsed_ms).filter(|&d| d > 0)?;
        let cpu_us = self.cpu_time_us?.checked_sub(earlier.cpu_time_us?)?;
        Some(cpu_us as f64 / (wall_ms as f64 * 1000.0))
    }
}

/// Samples one process (this one by default) and the cgroup it runs in.
#[derive(Debug)]
pub struct ProcessMonitor {
    pid: Option<u32>,
    started: Instant,
    #[cfg(target_os = "linux")]
    root: crate::fs::SysRoot,
    #[cfg(target_os = "linux")]
    cgroup: Option<crate::cgroup::CgroupDirs>,
}

impl Default for ProcessMonitor {
    fn default() -> Self {
        Self::new()
    }
}

impl ProcessMonitor {
    /// Monitor the current process.
    pub fn new() -> Self {
        Self::build(None)
    }

    /// Monitor another process (e.g. a `llama-server` child) by PID.
    pub fn for_pid(pid: u32) -> Self {
        Self::build(Some(pid))
    }

    fn build(pid: Option<u32>) -> Self {
        #[cfg(target_os = "linux")]
        {
            let root = crate::fs::SysRoot::host();
            let id = pid.map_or_else(|| "self".to_string(), |p| p.to_string());
            let cgroup = crate::cgroup::resolve(&root, &id, &mut Vec::new());
            ProcessMonitor { pid, started: Instant::now(), root, cgroup }
        }
        #[cfg(not(target_os = "linux"))]
        {
            ProcessMonitor { pid, started: Instant::now() }
        }
    }

    /// Take one sample. Errors: `NotFound` if the monitored process is gone,
    /// `Unsupported` on platforms without an implementation.
    pub fn sample(&self) -> NanoResult<ProcessSample> {
        let elapsed_ms = self.started.elapsed().as_millis() as u64;
        #[cfg(target_os = "linux")]
        {
            sample_linux(&self.root, self.pid, self.cgroup.as_ref(), elapsed_ms)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = elapsed_ms;
            Err(NanoError::Unsupported(format!(
                "process monitoring is implemented for Linux only (pid {:?})",
                self.pid
            )))
        }
    }
}

/// Linux reports `utime`/`stime` in `USER_HZ` ticks. `USER_HZ` is part of the kernel ABI
/// and is 100 on every architecture Nano targets (x86, x86_64, arm, arm64, riscv);
/// reading it would need `sysconf(_SC_CLK_TCK)`, i.e. unsafe FFI.
#[cfg(target_os = "linux")]
const USER_HZ: u64 = 100;

#[cfg(target_os = "linux")]
fn sample_linux(
    root: &crate::fs::SysRoot,
    pid: Option<u32>,
    cgroup: Option<&crate::cgroup::CgroupDirs>,
    elapsed_ms: u64,
) -> NanoResult<ProcessSample> {
    use crate::parse::{parse_proc_stat_ticks, parse_proc_status};
    let id = pid.map_or_else(|| "self".to_string(), |p| p.to_string());
    let status = root
        .read(&format!("/proc/{id}/status"))
        .ok_or_else(|| NanoError::NotFound { kind: "process", id: id.clone() })?;
    let status = parse_proc_status(&status);
    let cpu_time_us = root
        .read(&format!("/proc/{id}/stat"))
        .and_then(|s| parse_proc_stat_ticks(&s))
        .map(|(u, s)| (u + s) * (1_000_000 / USER_HZ));
    let (cg_current, cg_peak, cg_usage) = cgroup.map(crate::cgroup::counters).unwrap_or_default();
    Ok(ProcessSample {
        elapsed_ms,
        rss_bytes: status.rss_bytes,
        rss_peak_bytes: status.rss_peak_bytes,
        cpu_time_us,
        threads: status.threads,
        cgroup_memory_current_bytes: cg_current,
        cgroup_memory_peak_bytes: cg_peak,
        cgroup_cpu_usage_us: cg_usage,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_cores_between_samples() {
        let a = ProcessSample { elapsed_ms: 1000, cpu_time_us: Some(500_000), ..Default::default() };
        let b = ProcessSample { elapsed_ms: 2000, cpu_time_us: Some(2_000_000), ..Default::default() };
        assert_eq!(b.cpu_cores_since(&a), Some(1.5));
        assert_eq!(a.cpu_cores_since(&a), None, "zero wall time");
        assert_eq!(a.cpu_cores_since(&b), None, "time went backwards");
        let none = ProcessSample { elapsed_ms: 3000, ..Default::default() };
        assert_eq!(none.cpu_cores_since(&a), None);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn samples_this_process() {
        let m = ProcessMonitor::new();
        let s = m.sample().unwrap();
        let rss = s.rss_bytes.expect("VmRSS");
        assert!(rss > 0 && rss < 1 << 34, "{rss}");
        assert!(s.rss_peak_bytes.unwrap() >= rss);
        assert!(s.threads.unwrap() >= 1);
        assert!(s.cpu_time_us.is_some());
        // Burn a little CPU; the counter must not go backwards.
        let mut x = 0u64;
        for i in 0..2_000_000u64 {
            x = x.wrapping_mul(31).wrapping_add(i);
        }
        std::hint::black_box(x);
        let s2 = m.sample().unwrap();
        assert!(s2.cpu_time_us >= s.cpu_time_us);
        assert!(s2.elapsed_ms >= s.elapsed_ms);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn vanished_pid_is_not_found() {
        // PID 0 never has a /proc entry.
        let err = ProcessMonitor::for_pid(0).sample().unwrap_err();
        assert_eq!(err.code(), "not_found");
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn unsupported_elsewhere() {
        assert_eq!(ProcessMonitor::new().sample().unwrap_err().code(), "unsupported");
    }
}

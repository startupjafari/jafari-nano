//! # nano-resources
//!
//! Detection and monitoring layer of the Resource Manager (ТЗ §16, ARCHITECTURE §6.2):
//! what this process can really use, not what the host has.
//!
//! - [`detect`] → [`ResourceSnapshot`] (the `nano-core` contract) for the planner and the
//!   Resource Manager.
//! - [`detect_report`] → [`ResourceReport`]: the snapshot plus where it came from (cgroup
//!   version and counters, topology method, OS/container, fields that could not be
//!   detected). Used by `jafari-nano doctor` / `hardware`.
//! - [`ProcessMonitor`] → live [`ProcessSample`]s (RSS, CPU time, cgroup memory/CPU).
//!
//! ## Sources (Linux)
//! - RAM: cgroup v2 `memory.max` / `memory.current` / `memory.peak` (v1:
//!   `memory.limit_in_bytes` / `usage_in_bytes` / `max_usage_in_bytes`), minimum over the
//!   cgroup hierarchy; host values from `/proc/meminfo`.
//! - CPU: affinity from `Cpus_allowed_list` (`/proc/self/status`), physical cores from
//!   `/sys/devices/system/cpu/cpu*/topology` restricted to the affinity set (TD-014),
//!   quota from `cpu.max` (v1: `cpu.cfs_quota_us`), load from `/proc/loadavg`, model and
//!   SIMD flags from `/proc/cpuinfo`.
//! - GPU: detection only, see the `gpu` module notes. Detection is not a support claim.
//!
//! ## Other platforms
//! - macOS: `sysctl` / `vm_stat` (no CPU affinity or cgroups exist there).
//! - Windows and others: `std` only. RAM and physical cores are **not** detected yet
//!   (listed in [`ResourceReport::unknown`]); Phase 14 decides how (see `docs/phases/PHASE-1.md`).
//!
//! No unsafe code: everything is read from files, `std` or short-lived commands
//! (`statvfs` / `posix_fadvise` through `rustix`'s safe API).
//!
//! ## Hardware Analyzer (ТЗ-3 §16)
//! - [`detect_hardware`] → [`HardwareReport`]: CPU details (vendor, clocks, caches, ISA),
//!   NUMA, memory, volumes with device type, GPUs/NPUs; optionally a measured memory
//!   bandwidth ([`measure_memory_bandwidth`]) and storage read speed
//!   ([`measure_sequential_read`]).
//! - [`recommend()`] (module [`recommend`](mod@recommend)): pure function from [`HardwareFacts`] +
//!   [`ModelRequirements`] to a [`Recommendation`] — fit, threads, context, precision,
//!   parallel requests, optimization profile, memory and *estimated* decode speed. Values
//!   only: callers show them and let the user override each one.

mod accel;
mod cpu;
mod cpu_details;
mod exec;
mod gpu;
mod hardware;
mod membw;
mod monitor;
mod numa;
mod parse;
pub mod recommend;
mod storage;

#[cfg(any(windows, test))]
mod cim;
#[cfg(all(test, target_os = "linux"))]
mod testutil;

#[cfg(target_os = "linux")]
mod cgroup;
#[cfg(target_os = "linux")]
mod fs;
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
mod generic;
#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "macos")]
mod macos;

pub use accel::{NpuDetection, NpuInfo};
pub use cpu_details::{CacheInfo, CacheKind, CpuDetails, CpuFrequency, ISA_FLAGS, IsaSummary, VectorClass};
pub use hardware::{
    Accelerators, HARDWARE_REPORT_SCHEMA, HardwareOptions, HardwareReport, MemoryReport, detect_hardware,
};
pub use membw::{BandwidthMeasurement, BandwidthOptions, KernelResult, measure_memory_bandwidth};
pub use monitor::{ProcessMonitor, ProcessSample};
pub use nano_core::{CpuInfo, GpuApi, GpuInfo, GpuVendor, HardwareProfile, ResourceSnapshot};
pub use numa::{NumaInfo, NumaNode};
pub use recommend::{
    Estimate, Fit, HardwareFacts, KernelSupport, MemoryEstimate, ModelRequirements, OptimizationProfile, Precision,
    PrecisionOption, Rate, RateSource, RecommendOptions, Recommendation, StorageFacts, kv_bytes_per_token, recommend,
    weight_bytes,
};
pub use storage::{
    CacheHandling, ReadSpeedMeasurement, ReadTestOptions, StorageKind, Volume, measure_sequential_read, volume_for_path,
};

use serde::{Deserialize, Serialize};

/// Names used in [`ResourceReport::unknown`] for snapshot fields that hold a placeholder.
pub mod field {
    pub const HOST_RAM_TOTAL: &str = "host_ram_total_bytes";
    pub const RAM_AVAILABLE: &str = "ram_available_bytes";
    pub const PHYSICAL_CORES: &str = "physical_cores";
    pub const LOAD_AVG: &str = "load_avg_1m";
    pub const CPU_FEATURES: &str = "cpu.features";
}

/// The snapshot plus provenance, for diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResourceReport {
    pub snapshot: ResourceSnapshot,
    pub os: OsInfo,
    /// `None` when not on Linux or no cgroup hierarchy is mounted.
    pub cgroup: Option<CgroupInfo>,
    pub topology: Topology,
    /// Snapshot fields that could not be detected and hold a placeholder (`0`, or the
    /// logical count for `physical_cores`). Consumers must not trust them; see [`field`].
    pub unknown: Vec<String>,
    /// Human-readable detection notes (fallbacks taken, files missing, ...).
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct OsInfo {
    /// `std::env::consts::OS` (`linux`, `macos`, `windows`, ...).
    pub os: String,
    /// `std::env::consts::ARCH` of this binary.
    pub arch: String,
    /// Kernel release (`/proc/sys/kernel/osrelease`, `kern.osrelease`).
    pub kernel: Option<String>,
    /// Distribution / product name (`/etc/os-release` `PRETTY_NAME`, macOS version).
    pub distro: Option<String>,
    /// Running under WSL (kernel release mentions Microsoft/WSL).
    pub wsl: bool,
    /// Container runtime hint: `docker`, `podman`, `kubernetes` or the `container` env var.
    pub container: Option<String>,
}

/// cgroup limits and counters of this process (Linux).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct CgroupInfo {
    /// 1 or 2.
    pub version: u8,
    /// Path from `/proc/self/cgroup`.
    pub path: String,
    /// Effective memory limit: minimum over the hierarchy. `None` = unlimited.
    pub memory_max_bytes: Option<u64>,
    pub memory_current_bytes: Option<u64>,
    /// `None` on cgroup v2 with Linux < 5.19.
    pub memory_peak_bytes: Option<u64>,
    /// Effective CPU quota in cores: minimum over the hierarchy. `None` = unlimited.
    pub cpu_quota_cores: Option<f32>,
    pub cpu_usage_usec: Option<u64>,
    /// v2 `cpuset.cpus.effective`.
    pub cpuset_cpus_effective: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Topology {
    /// CPU ids this process may run on (empty where the OS has no affinity API).
    pub affinity: Vec<u32>,
    /// Two or more SMT siblings of one core are inside the affinity set.
    pub smt_in_affinity: bool,
    /// How `physical_cores` was obtained: `thread_siblings_list`, `core_id`,
    /// `assumed_no_smt`, `sysctl`, `unknown`.
    pub method: String,
}

impl ResourceReport {
    /// RAM capacity available to this process: min(host RAM, cgroup limit). This is the
    /// size of the box the engine lives in, not the currently free amount
    /// (`snapshot.ram_available_bytes`). `None` if neither is known.
    pub fn effective_ram_bytes(&self) -> Option<u64> {
        let s = &self.snapshot;
        let host =
            (s.host_ram_total_bytes > 0 && !self.is_unknown(field::HOST_RAM_TOTAL)).then_some(s.host_ram_total_bytes);
        match (host, s.ram_limit_bytes) {
            (Some(h), Some(l)) => Some(h.min(l)),
            (h, l) => h.or(l),
        }
    }

    /// Device class from the effective limits ([`HardwareProfile::classify`]). If RAM
    /// is unknown the most conservative class (A1) is returned; callers should surface
    /// [`ResourceReport::unknown`] to the user in that case.
    pub fn hardware_profile(&self) -> HardwareProfile {
        match self.effective_ram_bytes() {
            Some(ram) => HardwareProfile::classify(ram, self.snapshot.usable_cores()),
            None => HardwareProfile::A1,
        }
    }

    pub fn is_unknown(&self, field: &str) -> bool {
        self.unknown.iter().any(|f| f == field)
    }
}

/// Detect the resources available to this process.
pub fn detect() -> ResourceSnapshot {
    detect_report().snapshot
}

/// Detect resources with provenance. Takes a few milliseconds on Linux; may spawn
/// `nvidia-smi` (3 s timeout) when it is installed.
pub fn detect_report() -> ResourceReport {
    #[cfg(target_os = "linux")]
    {
        linux::report(&linux::Probe::host())
    }
    #[cfg(target_os = "macos")]
    {
        macos::report()
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        generic::report()
    }
}

fn std_parallelism() -> u32 {
    std::thread::available_parallelism().map(|n| n.get() as u32).unwrap_or(1)
}

#[cfg(test)]
mod tests {
    use super::*;
    const GIB: u64 = 1024 * 1024 * 1024;

    fn report(host: u64, limit: Option<u64>, affinity: u32, unknown: &[&str]) -> ResourceReport {
        ResourceReport {
            snapshot: ResourceSnapshot {
                host_ram_total_bytes: host,
                ram_limit_bytes: limit,
                logical_cores: affinity,
                affinity_cores: affinity,
                physical_cores: affinity,
                ..Default::default()
            },
            os: OsInfo::default(),
            cgroup: None,
            topology: Topology::default(),
            unknown: unknown.iter().map(|s| s.to_string()).collect(),
            notes: vec![],
        }
    }

    #[test]
    fn profile_uses_cgroup_limit_not_host() {
        assert_eq!(report(11 * GIB, Some(2 * GIB), 2, &[]).hardware_profile(), HardwareProfile::A);
        assert_eq!(report(11 * GIB, Some(2 * GIB), 1, &[]).hardware_profile(), HardwareProfile::A1);
        assert_eq!(report(11 * GIB, None, 4, &[]).hardware_profile(), HardwareProfile::C);
        // A limit above host RAM does not bind.
        assert_eq!(report(4 * GIB, Some(64 * GIB), 4, &[]).effective_ram_bytes(), Some(4 * GIB));
    }

    #[test]
    fn unknown_ram_is_conservative() {
        let r = report(0, None, 8, &[field::HOST_RAM_TOTAL]);
        assert_eq!(r.effective_ram_bytes(), None);
        assert_eq!(r.hardware_profile(), HardwareProfile::A1);
    }

    #[test]
    fn live_detection_is_sane() {
        let r = detect_report();
        let s = &r.snapshot;
        assert!(s.logical_cores >= 1);
        assert!(s.affinity_cores >= 1 && s.affinity_cores <= s.logical_cores.max(s.affinity_cores));
        assert!(s.physical_cores >= 1 && s.physical_cores <= s.affinity_cores.max(1));
        assert_eq!(r.os.os, std::env::consts::OS);
        assert!(!s.cpu.arch.is_empty());
        if cfg!(target_os = "linux") {
            assert!(s.host_ram_total_bytes > 0);
            assert!(s.ram_available_bytes > 0 && s.ram_available_bytes <= s.host_ram_total_bytes);
            assert_eq!(r.topology.affinity.len() as u32, s.affinity_cores);
            assert!(r.unknown.is_empty(), "{:?}", r.unknown);
        }
        // Round-trips through JSON (doctor/hardware --json).
        let json = serde_json::to_string(&r).unwrap();
        let back: ResourceReport = serde_json::from_str(&json).unwrap();
        assert_eq!(back, r);
    }
}

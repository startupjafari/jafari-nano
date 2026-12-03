//! Snapshot of the resources actually available to the engine (ARCHITECTURE §6.2).
//! Produced by `nano-resources`; consumed by the planner, the Resource Manager and
//! `doctor`. Pure data: no I/O in this crate.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ResourceSnapshot {
    /// Host RAM (`/proc/meminfo` MemTotal or OS equivalent). 0 = not detected.
    pub host_ram_total_bytes: u64,
    /// RAM this process may still use: min(host available, cgroup `memory.max - memory.current`).
    pub ram_available_bytes: u64,
    /// Effective memory limit (cgroup `memory.max`), if any.
    pub ram_limit_bytes: Option<u64>,
    /// CPU quota in cores (cgroup `cpu.max`), if any.
    pub cpu_quota_cores: Option<f32>,
    pub logical_cores: u32,
    /// Physical cores inside the process affinity mask (TD-014). 0 = not detected.
    pub physical_cores: u32,
    /// CPUs in `sched_getaffinity`.
    pub affinity_cores: u32,
    pub load_avg_1m: Option<f32>,
    pub cpu: CpuInfo,
    pub gpus: Vec<GpuInfo>,
}

impl ResourceSnapshot {
    /// Cores the engine can really use: min(affinity, quota), at least 1.
    pub fn usable_cores(&self) -> f32 {
        let affinity = self.affinity_cores.max(1) as f32;
        self.cpu_quota_cores.map_or(affinity, |q| q.min(affinity)).max(1.0)
    }

    /// Total RAM the engine may ever use: min(host total, cgroup limit). 0 = unknown.
    /// Use this (not `ram_available_bytes`) to classify the device.
    pub fn effective_ram_bytes(&self) -> u64 {
        match (self.host_ram_total_bytes, self.ram_limit_bytes) {
            (0, Some(l)) => l,
            (t, Some(l)) => t.min(l),
            (t, None) => t,
        }
    }

    /// Device class from effective RAM and usable cores.
    pub fn hardware_profile(&self) -> crate::profile::HardwareProfile {
        crate::profile::HardwareProfile::classify(self.effective_ram_bytes(), self.usable_cores())
    }

    /// Default inference thread count (TD-014): physical cores within the usable set,
    /// never all logical CPUs.
    pub fn default_threads(&self) -> u32 {
        let usable = self.usable_cores().floor() as u32;
        self.physical_cores.max(1).min(usable.max(1))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct CpuInfo {
    pub arch: String,
    pub model_name: Option<String>,
    /// SIMD features relevant to runtime variant selection, e.g. `avx2`, `avx512f`, `neon`.
    pub features: Vec<String>,
}

/// A detected accelerator. Presence here means *detected*, not *supported*:
/// support is decided per backend by capability detection and confirmed by tests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuInfo {
    pub index: u32,
    pub vendor: GpuVendor,
    pub name: String,
    pub vram_total_bytes: Option<u64>,
    pub vram_free_bytes: Option<u64>,
    /// Compute APIs that look usable on this device (driver/library found).
    pub apis: Vec<GpuApi>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Intel,
    Apple,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuApi {
    Cuda,
    Rocm,
    Vulkan,
    Metal,
    Sycl,
}

/// Which compute device a backend should use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", content = "index")]
pub enum DevicePreference {
    /// GPU if detected *and* the backend reports support, otherwise CPU.
    #[default]
    Auto,
    /// Never touch a GPU.
    Cpu,
    /// A specific GPU by index; error if unavailable (no silent fallback).
    Gpu(u32),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threads_never_exceed_physical_or_quota() {
        let s = ResourceSnapshot {
            logical_cores: 4,
            physical_cores: 2,
            affinity_cores: 4,
            cpu_quota_cores: Some(4.0),
            ..Default::default()
        };
        assert_eq!(s.default_threads(), 2);
        let q = ResourceSnapshot { cpu_quota_cores: Some(1.0), ..s.clone() };
        assert_eq!(q.default_threads(), 1);
        let none = ResourceSnapshot::default();
        assert_eq!(none.default_threads(), 1);
    }

    #[test]
    fn effective_ram_respects_cgroup_limit() {
        const GIB: u64 = 1 << 30;
        let s = ResourceSnapshot {
            host_ram_total_bytes: 11 * GIB,
            ram_limit_bytes: Some(2 * GIB),
            affinity_cores: 2,
            ..Default::default()
        };
        assert_eq!(s.effective_ram_bytes(), 2 * GIB);
        assert_eq!(s.hardware_profile(), crate::profile::HardwareProfile::A);
        let host = ResourceSnapshot { host_ram_total_bytes: 11 * GIB, affinity_cores: 4, ..Default::default() };
        assert_eq!(host.hardware_profile(), crate::profile::HardwareProfile::C);
    }
}

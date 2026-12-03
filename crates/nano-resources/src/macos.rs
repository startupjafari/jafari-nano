//! macOS detector: `sysctl` and `vm_stat` (both ship with every macOS), runtime SIMD
//! detection from `std`. macOS has no cgroups and no CPU affinity masks, so the limits
//! are the host values.
//!
//! Not run on the Phase 1 bench (Linux only); the parsers are unit-tested on every
//! platform and CI builds and tests this file on `macos-latest`.

use crate::cpu::std_detected_features;
use crate::gpu::run_with_timeout;
use crate::parse::{parse_sysctl_loadavg, parse_vm_stat};
use crate::{OsInfo, ResourceReport, Topology, field, std_parallelism};
use nano_core::{CpuInfo, GpuApi, GpuInfo, GpuVendor, ResourceSnapshot};
use std::path::Path;
use std::time::Duration;

const TIMEOUT: Duration = Duration::from_secs(2);

fn sysctl(key: &str) -> Option<String> {
    run_with_timeout(Path::new("/usr/sbin/sysctl"), &["-n", key], TIMEOUT)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

pub(crate) fn report() -> ResourceReport {
    let mut notes = Vec::new();
    let mut unknown = Vec::new();

    let host_total = sysctl("hw.memsize").and_then(|s| s.parse::<u64>().ok());
    if host_total.is_none() {
        unknown.push(field::HOST_RAM_TOTAL.to_string());
    }
    let available = run_with_timeout(Path::new("/usr/bin/vm_stat"), &[], TIMEOUT).and_then(|s| parse_vm_stat(&s));
    let ram_available = match available.or(host_total) {
        Some(v) => v,
        None => {
            unknown.push(field::RAM_AVAILABLE.to_string());
            0
        }
    };
    let logical = sysctl("hw.logicalcpu").and_then(|s| s.parse::<u32>().ok()).unwrap_or_else(std_parallelism);
    let (physical, method) = match sysctl("hw.physicalcpu").and_then(|s| s.parse::<u32>().ok()) {
        Some(p) => (p.clamp(1, logical.max(1)), "sysctl"),
        None => {
            unknown.push(field::PHYSICAL_CORES.to_string());
            (logical, "unknown")
        }
    };
    let load = sysctl("vm.loadavg").and_then(|s| parse_sysctl_loadavg(&s));
    if load.is_none() {
        unknown.push(field::LOAD_AVG.to_string());
    }
    let model = sysctl("machdep.cpu.brand_string");

    // Apple Silicon: the integrated GPU and Metal exist on every arm64 Mac. Intel Macs
    // would need `system_profiler` (slow); not detected yet.
    let gpus = if cfg!(target_arch = "aarch64") {
        vec![GpuInfo {
            index: 0,
            vendor: GpuVendor::Apple,
            name: model.clone().map_or_else(|| "Apple GPU".to_string(), |m| format!("{m} GPU")),
            // Unified memory: no dedicated VRAM.
            vram_total_bytes: None,
            vram_free_bytes: None,
            apis: vec![GpuApi::Metal],
        }]
    } else {
        notes.push("gpu: GPU detection on Intel Macs is not implemented".into());
        Vec::new()
    };

    ResourceReport {
        snapshot: ResourceSnapshot {
            host_ram_total_bytes: host_total.unwrap_or(0),
            ram_available_bytes: ram_available,
            ram_limit_bytes: None,
            cpu_quota_cores: None,
            logical_cores: logical,
            physical_cores: physical,
            affinity_cores: logical,
            load_avg_1m: load,
            cpu: CpuInfo {
                arch: std::env::consts::ARCH.to_string(),
                model_name: model,
                features: std_detected_features(),
            },
            gpus,
        },
        os: OsInfo {
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            kernel: sysctl("kern.osrelease"),
            distro: sysctl("kern.osproductversion").map(|v| format!("macOS {v}")),
            wsl: false,
            container: None,
        },
        cgroup: None,
        topology: Topology { affinity: Vec::new(), smt_in_affinity: physical < logical, method: method.to_string() },
        unknown,
        notes,
    }
}

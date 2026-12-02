//! Fallback detector for Windows and other platforms: only what `std` (and, on Windows,
//! `nvidia-smi`) can tell without unsafe FFI.
//!
//! RAM and physical cores are **not** detected here. The snapshot carries placeholders
//! (`0` RAM, `physical_cores = logical_cores`) and lists them in
//! [`ResourceReport::unknown`]; `jafari-nano doctor` turns that into a warning and the
//! hardware profile falls back to the most conservative class (A1). How Windows gets
//! real values (a crate such as `sysinfo`, or a reviewed FFI shim) is a Phase 14 decision.

use crate::cpu::std_detected_features;
use crate::{OsInfo, ResourceReport, Topology, field, std_parallelism};
use nano_core::{CpuInfo, ResourceSnapshot};

pub(crate) fn report() -> ResourceReport {
    let mut notes = vec![format!(
        "RAM and physical-core detection are not implemented on {} yet; set engine.hardware_profile and \
         resources.threads explicitly",
        std::env::consts::OS
    )];
    let logical = std_parallelism();

    #[cfg(windows)]
    let gpus = {
        let mut gpus = crate::gpu::nvidia_smi(&mut notes).unwrap_or_default();
        // The CUDA driver library ships with the NVIDIA driver in System32.
        let system32 = std::env::var_os("SystemRoot").map(|r| std::path::PathBuf::from(r).join("System32"));
        if system32.is_some_and(|d| d.join("nvcuda.dll").is_file()) {
            for g in &mut gpus {
                g.apis.push(nano_core::GpuApi::Cuda);
            }
        }
        gpus
    };
    #[cfg(not(windows))]
    let gpus = Vec::new();

    let model = std::env::var("PROCESSOR_IDENTIFIER").ok().filter(|s| !s.is_empty());
    let features = std_detected_features();
    let mut unknown: Vec<String> =
        [field::HOST_RAM_TOTAL, field::RAM_AVAILABLE, field::PHYSICAL_CORES, field::LOAD_AVG]
            .iter()
            .map(|s| s.to_string())
            .collect();
    if features.is_empty() && !cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
        unknown.push(field::CPU_FEATURES.to_string());
        notes.push("cpu: SIMD detection is implemented for x86_64 and aarch64 only".into());
    }

    ResourceReport {
        snapshot: ResourceSnapshot {
            host_ram_total_bytes: 0,
            ram_available_bytes: 0,
            ram_limit_bytes: None,
            cpu_quota_cores: None,
            logical_cores: logical,
            physical_cores: logical,
            affinity_cores: logical,
            load_avg_1m: None,
            cpu: CpuInfo { arch: std::env::consts::ARCH.to_string(), model_name: model, features },
            gpus,
        },
        os: OsInfo {
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            kernel: None,
            distro: None,
            wsl: false,
            container: None,
        },
        cgroup: None,
        topology: Topology { affinity: Vec::new(), smt_in_affinity: false, method: "unknown".into() },
        unknown,
        notes,
    }
}

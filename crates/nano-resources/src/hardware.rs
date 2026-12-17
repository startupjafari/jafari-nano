//! [`HardwareReport`]: everything the Hardware Analyzer knows about this machine, as one
//! serialisable struct for the API, the UI and the CLI (ТЗ-3 §16).
//!
//! Detection is cheap (files, a few short commands). The two *measurements* — memory
//! bandwidth (~1.5 s) and the storage read test (seconds, writes a temporary file) — run
//! only when [`HardwareOptions`] asks for them.

use crate::accel::{NpuDetection, NpuInfo};
use crate::cpu_details::CpuDetails;
use crate::membw::{BandwidthContext, BandwidthMeasurement, BandwidthOptions};
use crate::numa::NumaInfo;
use crate::recommend::{HardwareFacts, Rate, RateSource, StorageFacts};
use crate::storage::{ReadSpeedMeasurement, ReadTestOptions, Volume, volume_for_path};
use crate::{ResourceReport, field};
use nano_core::GpuInfo;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Version of the [`HardwareReport`] JSON shape.
pub const HARDWARE_REPORT_SCHEMA: u32 = 1;

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct HardwareOptions {
    /// Run the memory bandwidth benchmark (~`bandwidth.time_budget_ms` + allocation).
    pub measure_memory_bandwidth: bool,
    pub bandwidth: BandwidthOptions,
    /// Run the sequential read test in this directory.
    pub read_test: Option<ReadTestOptions>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryReport {
    pub total_bytes: Option<u64>,
    pub available_bytes: Option<u64>,
    /// min(host RAM, cgroup limit): the box the engine lives in.
    pub effective_bytes: Option<u64>,
    /// Where total/available came from.
    pub source: String,
    /// `None` unless requested.
    pub bandwidth: Option<BandwidthMeasurement>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Accelerators {
    /// Same list as `resources.snapshot.gpus` (detection, not a support claim).
    pub gpus: Vec<GpuInfo>,
    pub npus: Vec<NpuInfo>,
    pub npu_detection: NpuDetection,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardwareReport {
    pub schema_version: u32,
    pub generated_unix_ms: u64,
    /// The resource snapshot with provenance (cgroup, topology, OS, unknown fields).
    pub resources: ResourceReport,
    pub cpu: CpuDetails,
    pub numa: NumaInfo,
    pub memory: MemoryReport,
    pub storage: Vec<Volume>,
    pub storage_read_test: Option<ReadSpeedMeasurement>,
    pub accelerators: Accelerators,
    /// Detection notes and measurement errors (a failed measurement is a note, not an error).
    pub notes: Vec<String>,
}

impl HardwareReport {
    /// Inputs for [`crate::recommend()`]. `model_path` selects the volume whose type and
    /// (measured, if the read test ran there) speed are used for offload estimates.
    pub fn facts(&self, model_path: Option<&Path>) -> HardwareFacts {
        let s = &self.resources.snapshot;
        let storage = model_path.and_then(|p| volume_for_path(&self.storage, p)).map(|v| {
            let measured = self.storage_read_test.as_ref().filter(|t| {
                t.cache != crate::storage::CacheHandling::CachedApproximate
                    && volume_for_path(&self.storage, Path::new(&t.dir))
                        .is_some_and(|tv| tv.mount_point == v.mount_point)
            });
            StorageFacts {
                kind: v.kind,
                read: match measured {
                    Some(t) => Rate { bytes_per_s: t.read_bytes_per_s(), source: RateSource::Measured },
                    None => Rate { bytes_per_s: v.kind.assumed_read_bytes_per_s(), source: RateSource::Assumed },
                },
            }
        });
        HardwareFacts {
            ram_total_bytes: self.memory.effective_bytes.unwrap_or(0),
            ram_available_bytes: self.memory.available_bytes.unwrap_or(0),
            physical_cores: s.physical_cores,
            usable_cores: s.usable_cores(),
            load_avg_1m: s.load_avg_1m,
            isa: self.cpu.isa_summary(),
            memory_bandwidth: self
                .memory
                .bandwidth
                .as_ref()
                .filter(|b| b.optimized_build)
                .map(|b| Rate { bytes_per_s: b.read_bytes_per_s(), source: RateSource::Measured }),
            storage,
        }
    }
}

/// CPU details for an already-detected resource report (platform dispatch).
pub(crate) fn cpu_details_for(report: &ResourceReport, notes: &mut Vec<String>) -> CpuDetails {
    let s = &report.snapshot;
    #[cfg(target_os = "linux")]
    {
        crate::cpu_details::linux_details(
            &crate::fs::SysRoot::host(),
            s.physical_cores,
            s.logical_cores,
            crate::cpu::std_detected_features(),
            notes,
        )
    }
    #[cfg(target_os = "macos")]
    {
        macos_cpu(s, notes)
    }
    #[cfg(windows)]
    {
        windows_cpu(s, crate::cim::query().as_ref(), notes)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    {
        notes.push("cpu: cache and clock detection are not implemented on this OS".into());
        base_cpu(s, "unavailable")
    }
}

#[cfg_attr(target_os = "linux", allow(dead_code))]
fn base_cpu(s: &nano_core::ResourceSnapshot, cache_source: &str) -> CpuDetails {
    let isa = crate::cpu_details::canonical_isa(crate::cpu::std_detected_features());
    let undetectable: &[&str] = if cfg!(target_arch = "x86_64") {
        &["amx_tile", "amx_int8", "amx_bf16"]
    } else if cfg!(target_arch = "aarch64") {
        &["sme"]
    } else {
        &[]
    };
    CpuDetails {
        vendor: None,
        vendor_id: None,
        model_name: s.cpu.model_name.clone(),
        architecture: std::env::consts::ARCH.to_string(),
        physical_cores: s.physical_cores,
        logical_threads: s.logical_cores,
        sockets: None,
        frequency: Default::default(),
        caches: Vec::new(),
        cache_source: cache_source.into(),
        isa,
        isa_source: "std".into(),
        isa_undetectable: undetectable.iter().map(|s| s.to_string()).collect(),
    }
}

#[cfg(target_os = "macos")]
fn macos_cpu(s: &nano_core::ResourceSnapshot, notes: &mut Vec<String>) -> CpuDetails {
    use crate::cpu_details::{macos_caches, macos_frequency, parse_sysctl_kv, vendor_name};
    let t = std::time::Duration::from_secs(3);
    let sysctl = |k: &str| crate::exec::run_capture(Path::new("/usr/sbin/sysctl"), &[k], t);
    let mut kv = sysctl("hw").map(|o| parse_sysctl_kv(&o)).unwrap_or_default();
    kv.extend(sysctl("machdep.cpu").map(|o| parse_sysctl_kv(&o)).unwrap_or_default());
    let caches = macos_caches(&kv);
    let mut d = base_cpu(s, if caches.is_empty() { "unavailable" } else { "sysctl" });
    if caches.is_empty() {
        notes.push("cpu: sysctl hw.*cachesize unavailable; cache sizes unknown".into());
    }
    d.caches = caches;
    d.frequency = macos_frequency(&kv);
    d.vendor_id =
        kv.get("machdep.cpu.vendor").cloned().or_else(|| cfg!(target_arch = "aarch64").then(|| "Apple".into()));
    d.vendor = d.vendor_id.as_deref().and_then(vendor_name).map(str::to_string);
    d.sockets = kv.get("hw.packages").and_then(|v| v.parse().ok());
    if d.frequency.base_mhz.is_none() {
        notes.push("cpu: this Mac does not publish its clock through sysctl (Apple Silicon)".into());
    }
    d
}

#[cfg(windows)]
fn windows_cpu(
    s: &nano_core::ResourceSnapshot,
    cim: Option<&crate::cim::CimAnswer>,
    notes: &mut Vec<String>,
) -> CpuDetails {
    use crate::cpu_details::vendor_name;
    let Some(cim) = cim else {
        notes.push("cpu: CIM query (PowerShell) failed; caches and clocks unknown".into());
        return base_cpu(s, "unavailable");
    };
    let caches = cim.caches();
    let mut d = base_cpu(s, if caches.is_empty() { "unavailable" } else { "cim" });
    notes.push("cpu: L1 cache sizes are not exposed by CIM; reported as unknown".into());
    d.caches = caches;
    d.frequency = cim.frequency();
    let first = cim.cpu.first();
    d.model_name = first.and_then(|c| c.name.clone()).map(|n| n.trim().to_string()).or(d.model_name);
    d.vendor_id = first.and_then(|c| c.manufacturer.clone());
    d.vendor = d.vendor_id.as_deref().and_then(vendor_name).map(str::to_string);
    d.sockets = (!cim.cpu.is_empty()).then_some(cim.cpu.len() as u32);
    d
}

/// Detect everything; run the measurements that `opts` asks for.
pub fn detect_hardware(opts: &HardwareOptions) -> HardwareReport {
    let resources = crate::detect_report();
    let mut notes = Vec::new();
    let s = &resources.snapshot;

    #[cfg(windows)]
    let cim = crate::cim::query();

    #[cfg(windows)]
    let cpu = windows_cpu(s, cim.as_ref(), &mut notes);
    #[cfg(not(windows))]
    let cpu = cpu_details_for(&resources, &mut notes);

    #[cfg(target_os = "linux")]
    let (numa, storage, (npus, npu_detection)) = {
        let root = crate::fs::SysRoot::host();
        (
            crate::numa::linux_numa(&root),
            crate::storage::linux_volumes(&root, &crate::storage::space_of, &mut notes),
            crate::accel::linux_npus(&root),
        )
    };
    #[cfg(target_os = "macos")]
    let (numa, storage, (npus, npu_detection)) = {
        let ane = if cfg!(target_arch = "aarch64") {
            (vec![crate::accel::apple_ane(s.cpu.model_name.as_deref())], NpuDetection::Detected)
        } else {
            (Vec::new(), NpuDetection::NotDetected)
        };
        (NumaInfo { nodes: Vec::new(), source: "unavailable".into() }, crate::storage::macos_volumes(&mut notes), ane)
    };
    #[cfg(windows)]
    let (numa, storage, (npus, npu_detection)) = (
        NumaInfo { nodes: Vec::new(), source: "unavailable".into() },
        cim.as_ref().map(|c| c.volumes()).unwrap_or_default(),
        (Vec::new(), NpuDetection::NotImplemented),
    );
    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    let (numa, storage, (npus, npu_detection)) = (
        NumaInfo { nodes: Vec::new(), source: "unavailable".into() },
        Vec::new(),
        (Vec::new(), NpuDetection::NotImplemented),
    );

    // Memory: the snapshot, or CIM on Windows where the snapshot has placeholders.
    let known = |f: &str, v: u64| (!resources.is_unknown(f) && v > 0).then_some(v);
    #[allow(unused_mut)]
    let mut memory = MemoryReport {
        total_bytes: known(field::HOST_RAM_TOTAL, s.host_ram_total_bytes),
        available_bytes: known(field::RAM_AVAILABLE, s.ram_available_bytes),
        effective_bytes: resources.effective_ram_bytes(),
        source: match std::env::consts::OS {
            "linux" => "/proc/meminfo + cgroup",
            "macos" => "sysctl hw.memsize + vm_stat",
            _ => "unknown",
        }
        .into(),
        bandwidth: None,
    };
    #[cfg(windows)]
    if memory.total_bytes.is_none()
        && let Some((total, free)) = cim.as_ref().and_then(|c| c.memory())
    {
        memory.total_bytes = Some(total);
        memory.available_bytes = Some(free);
        memory.effective_bytes = Some(total);
        memory.source = "CIM Win32_OperatingSystem".into();
    }

    if opts.measure_memory_bandwidth {
        let ctx = BandwidthContext {
            default_threads: s.default_threads(),
            llc_bytes: cpu.last_level_cache_bytes(),
            available_bytes: memory.available_bytes,
            load_avg_1m: s.load_avg_1m,
        };
        match crate::membw::measure_with(&opts.bandwidth, &ctx) {
            Ok(m) => memory.bandwidth = Some(m),
            Err(e) => notes.push(format!("memory bandwidth: {e}")),
        }
    }
    let storage_read_test = opts.read_test.as_ref().and_then(|o| match crate::storage::measure_sequential_read(o) {
        Ok(m) => Some(m),
        Err(e) => {
            notes.push(format!("storage read test in {}: {e}", o.dir.display()));
            None
        }
    });
    if let Some(t) = &storage_read_test
        && (resources.os.wsl
            || volume_for_path(&storage, Path::new(&t.dir))
                .is_some_and(|v| v.kind == crate::storage::StorageKind::Virtual))
    {
        notes.push(
            "storage read test ran on a virtual disk: the host may cache it, so the speed can exceed the physical drive"
                .into(),
        );
    }

    let generated_unix_ms =
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0);
    let gpus = s.gpus.clone();
    HardwareReport {
        schema_version: HARDWARE_REPORT_SCHEMA,
        generated_unix_ms,
        cpu,
        numa,
        memory,
        storage,
        storage_read_test,
        accelerators: Accelerators { gpus, npus, npu_detection },
        notes,
        resources,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_report_without_measurements() {
        let r = detect_hardware(&HardwareOptions::default());
        assert_eq!(r.schema_version, HARDWARE_REPORT_SCHEMA);
        assert!(r.memory.bandwidth.is_none() && r.storage_read_test.is_none());
        assert_eq!(r.cpu.physical_cores, r.resources.snapshot.physical_cores);
        assert!(!r.cpu.architecture.is_empty());
        if cfg!(target_os = "linux") {
            assert!(r.memory.total_bytes.is_some());
            assert!(!r.storage.is_empty(), "{:?}", r.notes);
            assert!(r.storage.iter().any(|v| v.mount_point == "/"));
            assert_eq!(r.cpu.cache_source, "sysfs");
            assert!(!r.numa.nodes.is_empty());
        }
        let json = serde_json::to_string(&r).unwrap();
        let back: HardwareReport = serde_json::from_str(&json).unwrap();
        assert_eq!(back, r);
        let facts = r.facts(Some(Path::new("/")));
        assert_eq!(facts.physical_cores, r.resources.snapshot.physical_cores);
        if cfg!(target_os = "linux") {
            assert_eq!(facts.storage.unwrap().read.source, RateSource::Assumed);
        }
    }

    #[test]
    fn measurements_land_in_the_report() {
        let dir = tempfile::tempdir().unwrap();
        let mut read = ReadTestOptions::new(dir.path());
        read.file_bytes = 16 * 1024 * 1024;
        let opts = HardwareOptions {
            measure_memory_bandwidth: true,
            bandwidth: BandwidthOptions {
                threads: Some(1),
                working_set_bytes: Some(12 * 1024 * 1024),
                time_budget_ms: 30,
                ..Default::default()
            },
            read_test: Some(read),
        };
        let r = detect_hardware(&opts);
        let bw = r.memory.bandwidth.as_ref().expect("bandwidth measured");
        assert_eq!(bw.kind, "measured");
        let t = r.storage_read_test.as_ref().expect("read test ran");
        assert_eq!(t.file_bytes, 16 * 1024 * 1024);
        let facts = r.facts(Some(dir.path()));
        // A debug build's bandwidth is not used for estimates.
        assert_eq!(facts.memory_bandwidth.is_some(), bw.optimized_build);
    }
}

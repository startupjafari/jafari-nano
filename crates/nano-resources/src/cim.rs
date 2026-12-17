//! Windows: CPU, RAM and volumes from CIM, queried through PowerShell (`Get-CimInstance`)
//! so that no unsafe FFI is needed. One process, ~0.5–2 s, 15 s timeout.
//!
//! What CIM does not give: L1 cache sizes, per-core cache sharing, SSD/HDD per logical
//! drive (mapping `Win32_LogicalDisk` → `MSFT_PhysicalDisk` needs three more queries; not
//! done yet, the kind stays `unknown` except for network and removable drives).
//! The parser is unit-tested everywhere; the query itself only runs on Windows CI.

#![cfg_attr(not(windows), allow(dead_code))]

use crate::cpu_details::{CacheInfo, CacheKind, CpuFrequency};
use crate::storage::{StorageKind, Volume};
use serde::Deserialize;

/// The PowerShell script. Output: one compact JSON object `{cpu:[..], disks:[..], os:{..}}`.
pub(crate) const CIM_SCRIPT: &str = "$ErrorActionPreference='SilentlyContinue'; \
$p=@(Get-CimInstance Win32_Processor | Select-Object Name,Manufacturer,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed,CurrentClockSpeed,L2CacheSize,L3CacheSize); \
$d=@(Get-CimInstance Win32_LogicalDisk | Select-Object DeviceID,FileSystem,Size,FreeSpace,DriveType,ProviderName); \
$o=Get-CimInstance Win32_OperatingSystem | Select-Object TotalVisibleMemorySize,FreePhysicalMemory; \
[pscustomobject]@{cpu=$p;disks=$d;os=$o} | ConvertTo-Json -Depth 4 -Compress";

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub(crate) struct CimAnswer {
    pub cpu: Vec<CimCpu>,
    pub disks: Vec<CimDisk>,
    pub os: Option<CimOs>,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default, rename_all = "PascalCase")]
pub(crate) struct CimCpu {
    pub name: Option<String>,
    pub manufacturer: Option<String>,
    pub number_of_cores: Option<u32>,
    pub number_of_logical_processors: Option<u32>,
    /// MHz; on most systems the rated (base) clock.
    pub max_clock_speed: Option<u32>,
    pub current_clock_speed: Option<u32>,
    /// KiB per package.
    pub l2_cache_size: Option<u64>,
    pub l3_cache_size: Option<u64>,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default, rename_all = "PascalCase")]
pub(crate) struct CimDisk {
    #[serde(rename = "DeviceID")]
    pub device_id: Option<String>,
    pub file_system: Option<String>,
    pub size: Option<u64>,
    pub free_space: Option<u64>,
    /// 2 removable, 3 local, 4 network, 5 optical, 6 RAM disk.
    pub drive_type: Option<u32>,
    pub provider_name: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default, rename_all = "PascalCase")]
pub(crate) struct CimOs {
    /// KiB.
    pub total_visible_memory_size: Option<u64>,
    pub free_physical_memory: Option<u64>,
}

pub(crate) fn parse_cim(json: &str) -> Option<CimAnswer> {
    // PowerShell may print a BOM or blank lines around the JSON.
    let start = json.find('{')?;
    serde_json::from_str(&json[start..]).ok()
}

impl CimAnswer {
    /// RAM (total, free) in bytes.
    pub(crate) fn memory(&self) -> Option<(u64, u64)> {
        let os = self.os.as_ref()?;
        Some((os.total_visible_memory_size?.checked_mul(1024)?, os.free_physical_memory?.checked_mul(1024)?))
    }

    pub(crate) fn caches(&self) -> Vec<CacheInfo> {
        let packages = self.cpu.len() as u32;
        let first = match self.cpu.first() {
            Some(c) => c,
            None => return Vec::new(),
        };
        let mut out = Vec::new();
        // CIM reports L2 as the package total; per-core sizes are unknown, so it is one
        // group with the package count as instances.
        for (level, kib) in [(2u8, first.l2_cache_size), (3u8, first.l3_cache_size)] {
            if let Some(kib) = kib.filter(|&k| k > 0) {
                out.push(CacheInfo {
                    level,
                    kind: CacheKind::Unified,
                    size_bytes: kib * 1024,
                    instances: Some(packages),
                    shared_by_cpus: None,
                    line_bytes: None,
                });
            }
        }
        out
    }

    pub(crate) fn frequency(&self) -> CpuFrequency {
        let c = self.cpu.first();
        let base = c.and_then(|c| c.max_clock_speed).filter(|&v| v > 0);
        let cur = c.and_then(|c| c.current_clock_speed).filter(|&v| v > 0);
        CpuFrequency {
            base_mhz: base,
            base_source: base.map(|_| "CIM Win32_Processor.MaxClockSpeed (rated clock)".into()),
            max_mhz: None,
            max_source: None,
            current_mhz: cur,
            current_source: cur.map(|_| "CIM Win32_Processor.CurrentClockSpeed".into()),
        }
    }

    pub(crate) fn volumes(&self) -> Vec<Volume> {
        self.disks
            .iter()
            .filter(|d| !matches!(d.drive_type, Some(5)))
            .filter_map(|d| {
                let id = d.device_id.clone()?;
                let (kind, note) = match d.drive_type {
                    Some(4) => (StorageKind::Network, None),
                    Some(6) => (StorageKind::Memory, None),
                    Some(2) => (StorageKind::Unknown, Some("removable drive".to_string())),
                    _ => (StorageKind::Unknown, Some("SSD/HDD per drive letter is not detected on Windows yet".into())),
                };
                Some(Volume {
                    mount_point: format!("{id}\\"),
                    source: d.provider_name.clone().unwrap_or_else(|| id.clone()),
                    fs_type: d.file_system.clone().unwrap_or_default(),
                    kind,
                    device: None,
                    model: None,
                    rotational: None,
                    removable: d.drive_type.map(|t| t == 2),
                    read_only: false,
                    total_bytes: d.size,
                    free_bytes: d.free_space,
                    note,
                })
            })
            .collect()
    }
}

#[cfg(windows)]
pub(crate) fn query() -> Option<CimAnswer> {
    let system_root = std::env::var_os("SystemRoot").unwrap_or_else(|| "C:\\Windows".into());
    let ps = std::path::PathBuf::from(system_root).join("System32\\WindowsPowerShell\\v1.0\\powershell.exe");
    let out = crate::exec::run_capture(
        &ps,
        &["-NoProfile", "-NonInteractive", "-Command", CIM_SCRIPT],
        std::time::Duration::from_secs(15),
    )?;
    parse_cim(&out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_powershell_json() {
        let a = parse_cim(include_str!("../tests/fixtures/cim_windows_ryzen.json")).expect("parses");
        assert_eq!(a.cpu.len(), 1);
        assert_eq!(a.cpu[0].name.as_deref(), Some("AMD Ryzen 7 7840U w/ Radeon  780M Graphics"));
        assert_eq!(a.memory(), Some((31_457_280 * 1024, 18_000_000 * 1024)));
        let c = a.caches();
        assert_eq!(c.len(), 2);
        assert_eq!(c[1].size_bytes, 16 * 1024 * 1024);
        assert_eq!(a.frequency().base_mhz, Some(3301));
        let v = a.volumes();
        assert_eq!(v.len(), 2, "the optical drive is skipped: {v:?}");
        assert_eq!(v[0].mount_point, "C:\\");
        assert_eq!(v[0].fs_type, "NTFS");
        assert_eq!(v[1].kind, StorageKind::Network);
        assert_eq!(v[1].source, "\\\\nas\\models");
        // Garbage and empty answers do not panic.
        assert!(parse_cim("not json").is_none());
        assert_eq!(parse_cim("\u{feff}{}").unwrap(), CimAnswer::default());
    }
}

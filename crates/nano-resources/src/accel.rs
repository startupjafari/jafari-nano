//! NPU detection (ТЗ-3 §16). Detection only — Nano has no NPU kernels; the report tells
//! the user what exists so that a later backend (OpenVINO, XDNA, Core ML) can be chosen.
//!
//! - Linux: the DRM accel subsystem `/sys/class/accel/accel*` (kernel ≥ 6.2) with the
//!   driver from `device/uevent`: `intel_vpu` (Intel NPU, Meteor Lake and later),
//!   `amdxdna` (AMD XDNA / Ryzen AI), `habanalabs` (Gaudi), `qaic` (Qualcomm Cloud AI),
//!   `ivpu` (old name). Other drivers are reported with their driver name.
//! - macOS on Apple Silicon: the Apple Neural Engine is part of every M-series SoC; it is
//!   reachable only through Core ML, which Nano does not use.
//! - Windows: not implemented (would need DirectML/WinRT enumeration) → `not_implemented`.

#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NpuInfo {
    pub name: String,
    pub vendor: Option<String>,
    /// Kernel driver (`intel_vpu`, `amdxdna`, ...) or `coreml` for the ANE.
    pub driver: Option<String>,
    /// Device node / sysfs entry (`accel0`).
    pub device: Option<String>,
    /// PCI `vendor:device`.
    pub pci_id: Option<String>,
    /// Always false today: no Nano backend runs on NPUs.
    pub usable_by_nano: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NpuDetection {
    /// At least one NPU found.
    Detected,
    /// The OS mechanism exists and was checked; nothing found.
    NotDetected,
    /// No detection mechanism on this OS yet.
    NotImplemented,
}

pub(crate) fn npu_label(driver: &str) -> (&'static str, Option<&'static str>) {
    match driver {
        "intel_vpu" | "ivpu" => ("Intel NPU", Some("Intel")),
        "amdxdna" => ("AMD XDNA NPU (Ryzen AI)", Some("AMD")),
        "habanalabs" => ("Intel Gaudi accelerator", Some("Intel")),
        "qaic" => ("Qualcomm Cloud AI accelerator", Some("Qualcomm")),
        "rocket" => ("Rockchip NPU", Some("Rockchip")),
        "ethosu" => ("Arm Ethos-U NPU", Some("Arm")),
        _ => ("NPU / accelerator", None),
    }
}

/// Hard cap on `accel*` entries scanned.
const MAX_ACCEL: usize = 64;

#[cfg(target_os = "linux")]
pub(crate) fn linux_npus(root: &crate::fs::SysRoot) -> (Vec<NpuInfo>, NpuDetection) {
    let Ok(rd) = std::fs::read_dir(root.path("/sys/class/accel")) else {
        // No accel class: kernel < 6.2 or no accel driver loaded at all.
        return (Vec::new(), NpuDetection::NotDetected);
    };
    let mut names: Vec<String> = rd
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| n.starts_with("accel") && n[5..].parse::<u32>().is_ok())
        .take(MAX_ACCEL)
        .collect();
    names.sort();
    let npus: Vec<NpuInfo> = names
        .into_iter()
        .map(|n| {
            let dev = format!("/sys/class/accel/{n}/device");
            let read =
                |f: &str| root.read(&format!("{dev}/{f}")).map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
            let driver =
                read("uevent").and_then(|u| u.lines().find_map(|l| l.strip_prefix("DRIVER=").map(str::to_string)));
            let (label, vendor) = npu_label(driver.as_deref().unwrap_or(""));
            let pci_id = read("vendor")
                .zip(read("device"))
                .map(|(v, d)| format!("{}:{}", v.trim_start_matches("0x"), d.trim_start_matches("0x")));
            NpuInfo {
                name: label.to_string(),
                vendor: vendor.map(str::to_string),
                driver,
                device: Some(n),
                pci_id,
                usable_by_nano: false,
            }
        })
        .collect();
    let status = if npus.is_empty() { NpuDetection::NotDetected } else { NpuDetection::Detected };
    (npus, status)
}

/// Apple Silicon: every M-series SoC has an ANE.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn apple_ane(model: Option<&str>) -> NpuInfo {
    NpuInfo {
        name: model.map_or_else(|| "Apple Neural Engine".to_string(), |m| format!("Apple Neural Engine ({m})")),
        vendor: Some("Apple".into()),
        driver: Some("coreml".into()),
        device: None,
        pci_id: None,
        usable_by_nano: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels() {
        assert_eq!(npu_label("intel_vpu").0, "Intel NPU");
        assert_eq!(npu_label("amdxdna").1, Some("AMD"));
        assert_eq!(npu_label("weird").0, "NPU / accelerator");
        let ane = apple_ane(Some("Apple M2"));
        assert!(ane.name.contains("M2") && !ane.usable_by_nano);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn accel_class_fixture() {
        let t = crate::testutil::tree(include_str!("../tests/fixtures/sysfs_server_2s.txt"));
        let (npus, status) = linux_npus(&crate::fs::SysRoot::at(t.path()));
        assert_eq!(status, NpuDetection::Detected);
        assert_eq!(npus.len(), 2);
        assert_eq!(npus[0].name, "Intel NPU");
        assert_eq!(npus[0].driver.as_deref(), Some("intel_vpu"));
        assert_eq!(npus[0].pci_id.as_deref(), Some("8086:7d1d"));
        assert_eq!(npus[0].device.as_deref(), Some("accel0"));
        assert_eq!(npus[1].driver.as_deref(), Some("amdxdna"));

        // The WSL dev host has no accel class.
        let t = crate::testutil::tree(include_str!("../tests/fixtures/sysfs_wsl_i5_12400.txt"));
        assert_eq!(linux_npus(&crate::fs::SysRoot::at(t.path())), (vec![], NpuDetection::NotDetected));
    }
}

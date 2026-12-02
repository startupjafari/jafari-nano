//! Machine fingerprint: autotune results are valid only for the machine (and runtime
//! build) they were measured on. Volatile values (load, free RAM) are excluded.

use nano_core::ResourceSnapshot;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MachineId {
    /// First 16 hex chars of sha256 over `fields`.
    pub fingerprint: String,
    /// Human summary, e.g. `x86_64 i5-12400, 4 logical / 2 physical, 11.7 GiB`.
    pub summary: String,
    pub fields: BTreeMap<String, String>,
}

const MIB: u64 = 1024 * 1024;

/// Fingerprint from a resource snapshot and the runtime build (`b12859`).
pub fn fingerprint(snap: &ResourceSnapshot, runtime_build: Option<&str>) -> MachineId {
    let mut f = BTreeMap::new();
    f.insert("arch".to_string(), snap.cpu.arch.clone());
    f.insert("cpu".to_string(), snap.cpu.model_name.clone().unwrap_or_default());
    let mut feats = snap.cpu.features.clone();
    feats.sort();
    feats.dedup();
    f.insert("simd".to_string(), feats.join(","));
    f.insert("logical".to_string(), snap.logical_cores.to_string());
    f.insert("physical".to_string(), snap.physical_cores.to_string());
    f.insert("affinity".to_string(), snap.affinity_cores.to_string());
    f.insert("cpu_quota".to_string(), snap.cpu_quota_cores.map_or("none".to_string(), |q| format!("{q:.1}")));
    // Rounded to 256 MiB: MemTotal jitters by a few pages between boots on some VMs.
    let ram = snap.effective_ram_bytes() / (256 * MIB) * 256;
    f.insert("ram_mib".to_string(), ram.to_string());
    let gpus: Vec<String> = snap.gpus.iter().map(|g| g.name.clone()).collect();
    f.insert("gpus".to_string(), gpus.join(","));
    f.insert("runtime".to_string(), runtime_build.unwrap_or("unknown").to_string());
    let canonical: String = f.iter().map(|(k, v)| format!("{k}={v}\n")).collect();
    let fingerprint = crate::sha256_hex(canonical.as_bytes())[..16].to_string();
    let summary = format!(
        "{} {}, {} logical / {} physical (affinity {}), {:.1} GiB, runtime {}",
        snap.cpu.arch,
        snap.cpu.model_name.as_deref().unwrap_or("unknown CPU"),
        snap.logical_cores,
        snap.physical_cores,
        snap.affinity_cores,
        snap.effective_ram_bytes() as f64 / (1024.0 * MIB as f64),
        runtime_build.unwrap_or("unknown")
    );
    MachineId { fingerprint, summary, fields: f }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nano_core::CpuInfo;

    fn snap() -> ResourceSnapshot {
        ResourceSnapshot {
            host_ram_total_bytes: 11 * 1024 * MIB + 700 * MIB,
            ram_available_bytes: 5 * 1024 * MIB,
            logical_cores: 4,
            physical_cores: 2,
            affinity_cores: 4,
            load_avg_1m: Some(1.5),
            cpu: CpuInfo { arch: "x86_64".into(), model_name: Some("i5".into()), features: vec!["avx2".into()] },
            ..Default::default()
        }
    }

    #[test]
    fn stable_under_volatile_fields_and_sensitive_to_hardware() {
        let a = fingerprint(&snap(), Some("b12859"));
        let mut s = snap();
        s.ram_available_bytes = 1;
        s.load_avg_1m = Some(7.0);
        s.host_ram_total_bytes += 4096; // page jitter
        assert_eq!(fingerprint(&s, Some("b12859")).fingerprint, a.fingerprint);
        assert_eq!(a.fingerprint.len(), 16);
        let mut s = snap();
        s.affinity_cores = 2;
        assert_ne!(fingerprint(&s, Some("b12859")).fingerprint, a.fingerprint);
        assert_ne!(fingerprint(&snap(), Some("b99999")).fingerprint, a.fingerprint);
    }
}

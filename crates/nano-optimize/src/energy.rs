//! Energy: reported only from a reliable source (ТЗ: "energy only if there is a reliable
//! source, otherwise «not measured»").
//!
//! The only source accepted is Linux RAPL through powercap
//! (`/sys/class/powercap/intel-rapl:*/energy_uj`, package zones). Anything else (TDP ×
//! utilization models, battery deltas) is an estimate and is not reported as energy.
//! On the reference WSL2 host the powercap class does not exist and the perf `power` PMU
//! has no `energy-*` events, so energy is "not measured" there (PHASE-9 §3.5).

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "status")]
pub enum EnergyStatus {
    /// Readable RAPL package zones.
    Available {
        source: String,
        zones: Vec<String>,
    },
    NotMeasured {
        reason: String,
    },
}

impl EnergyStatus {
    pub fn is_available(&self) -> bool {
        matches!(self, EnergyStatus::Available { .. })
    }
}

/// Probe the live system.
pub fn probe() -> EnergyStatus {
    probe_at(Path::new("/sys"))
}

/// Probe under a sysfs root (testable with a fake tree).
pub fn probe_at(sys: &Path) -> EnergyStatus {
    let powercap = sys.join("class/powercap");
    let Ok(rd) = std::fs::read_dir(&powercap) else {
        let pmu = sys.join("bus/event_source/devices/power/events");
        let pmu_note = match std::fs::read_dir(&pmu) {
            Ok(events) => {
                let n = events
                    .filter_map(Result::ok)
                    .filter(|e| e.file_name().to_string_lossy().starts_with("energy-"))
                    .count();
                if n == 0 {
                    "; perf `power` PMU has no energy-* events".to_string()
                } else {
                    format!("; perf `power` PMU lists {n} energy events (needs perf_event_open, not used)")
                }
            }
            Err(_) => String::new(),
        };
        return EnergyStatus::NotMeasured { reason: format!("{} does not exist{pmu_note}", powercap.display()) };
    };
    let mut zones = Vec::new();
    let mut unreadable = Vec::new();
    for entry in rd.filter_map(Result::ok) {
        let name = entry.file_name().to_string_lossy().to_string();
        // Package zones only (`intel-rapl:0`); sub-zones (`intel-rapl:0:0`) are included in them.
        if !name.starts_with("intel-rapl:") || name.matches(':').count() != 1 {
            continue;
        }
        let f = entry.path().join("energy_uj");
        match std::fs::read_to_string(&f) {
            Ok(s) if s.trim().parse::<u64>().is_ok() => zones.push(entry.path().display().to_string()),
            _ => unreadable.push(f.display().to_string()),
        }
    }
    zones.sort();
    if !zones.is_empty() {
        EnergyStatus::Available { source: "rapl-powercap".into(), zones }
    } else if !unreadable.is_empty() {
        EnergyStatus::NotMeasured {
            reason: format!(
                "RAPL zones exist but energy_uj is not readable (root only since Linux 5.10): {}",
                unreadable.join(", ")
            ),
        }
    } else {
        EnergyStatus::NotMeasured { reason: format!("no intel-rapl package zones under {}", powercap.display()) }
    }
}

/// Cumulative energy meter over RAPL package zones (handles counter wrap-around).
#[derive(Debug, Clone)]
pub struct EnergyMeter {
    zones: Vec<(PathBuf, u64, u64)>, // (zone dir, start µJ, max range µJ)
}

impl EnergyMeter {
    /// Start a measurement; `None` when energy is not measurable here.
    pub fn start(status: &EnergyStatus) -> Option<EnergyMeter> {
        let EnergyStatus::Available { zones, .. } = status else { return None };
        let mut out = Vec::new();
        for z in zones {
            let dir = PathBuf::from(z);
            let now = read_u64(&dir.join("energy_uj"))?;
            let range = read_u64(&dir.join("max_energy_range_uj")).unwrap_or(u64::MAX);
            out.push((dir, now, range));
        }
        Some(EnergyMeter { zones: out })
    }

    /// Joules since `start`, summed over package zones.
    pub fn joules(&self) -> Option<f64> {
        let mut total: u64 = 0;
        for (dir, start, range) in &self.zones {
            let now = read_u64(&dir.join("energy_uj"))?;
            let delta = if now >= *start { now - start } else { range.saturating_sub(*start) + now };
            total = total.saturating_add(delta);
        }
        Some(total as f64 / 1e6)
    }
}

fn read_u64(p: &Path) -> Option<u64> {
    std::fs::read_to_string(p).ok()?.trim().parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_powercap_is_not_measured() {
        let d = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(d.path().join("bus/event_source/devices/power/events")).unwrap();
        match probe_at(d.path()) {
            EnergyStatus::NotMeasured { reason } => assert!(reason.contains("no energy-* events"), "{reason}"),
            other => panic!("{other:?}"),
        }
    }

    // The fake sysfs tree uses RAPL zone names (`intel-rapl:0`); `:` is invalid in Windows
    // file names.
    #[test]
    #[cfg(unix)]
    fn readable_rapl_zone_is_available_and_meter_handles_wrap() {
        let d = tempfile::tempdir().unwrap();
        let z = d.path().join("class/powercap/intel-rapl:0");
        std::fs::create_dir_all(&z).unwrap();
        std::fs::create_dir_all(d.path().join("class/powercap/intel-rapl:0:0")).unwrap();
        std::fs::write(z.join("energy_uj"), "999000000\n").unwrap();
        std::fs::write(z.join("max_energy_range_uj"), "1000000000\n").unwrap();
        let st = probe_at(d.path());
        assert!(st.is_available(), "{st:?}");
        let m = EnergyMeter::start(&st).unwrap();
        std::fs::write(z.join("energy_uj"), "2000000\n").unwrap(); // wrapped
        let j = m.joules().unwrap();
        assert!((j - 3.0).abs() < 1e-9, "{j}");
    }

    #[test]
    #[cfg(unix)]
    fn unreadable_zone_is_reported() {
        let d = tempfile::tempdir().unwrap();
        let z = d.path().join("class/powercap/intel-rapl:0");
        std::fs::create_dir_all(&z).unwrap();
        std::fs::write(z.join("energy_uj"), "not a number").unwrap();
        assert!(matches!(probe_at(d.path()), EnergyStatus::NotMeasured { .. }));
    }
}

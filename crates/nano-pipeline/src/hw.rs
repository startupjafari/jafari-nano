//! The hardware a run happened on (ТЗ-3 §27: every measurement names its machine).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Hardware {
    pub cpu_model: Option<String>,
    pub logical_cpus: usize,
    pub physical_cores: Option<usize>,
    /// Best kernel ISA available (`avx2`, `neon`, `scalar`).
    pub isa: String,
    pub ram_total_bytes: Option<u64>,
    pub ram_available_bytes: Option<u64>,
    pub os: String,
    pub arch: String,
    /// `/proc/loadavg` when the snapshot was taken: timings on a shared machine are noisy
    /// (TD-040), and this says how busy it was.
    pub load_average: Option<String>,
}

fn read_small(path: &str) -> Option<String> {
    let meta = std::fs::metadata(path).ok()?;
    if meta.len() > 4 << 20 {
        return None;
    }
    std::fs::read_to_string(path).ok()
}

fn meminfo(text: &str, key: &str) -> Option<u64> {
    text.lines()
        .find_map(|l| l.strip_prefix(key))
        .and_then(|r| r.trim().strip_suffix("kB"))
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(|kb| kb * 1024)
}

/// Snapshot of the current machine (Linux `/proc`; fields are `None` elsewhere).
pub fn snapshot() -> Hardware {
    let cpu_model = read_small("/proc/cpuinfo").and_then(|t| {
        t.lines().find(|l| l.starts_with("model name")).and_then(|l| l.split(':').nth(1)).map(|s| s.trim().to_string())
    });
    let mem = read_small("/proc/meminfo");
    Hardware {
        cpu_model,
        logical_cpus: std::thread::available_parallelism().map_or(1, |n| n.get()),
        physical_cores: nano_kernels::physical_cores(),
        isa: nano_kernels::Isa::best().name().to_string(),
        ram_total_bytes: mem.as_deref().and_then(|m| meminfo(m, "MemTotal:")),
        ram_available_bytes: mem.as_deref().and_then(|m| meminfo(m, "MemAvailable:")),
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        load_average: read_small("/proc/loadavg").map(|s| s.trim().to_string()),
    }
}

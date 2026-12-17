//! CPU details for the Hardware Analyzer (ТЗ-3 §16): vendor, clocks, cache hierarchy and
//! the instruction-set extensions that matter for inference kernels.
//!
//! Sources:
//! - Linux: `/proc/cpuinfo`, `/sys/devices/system/cpu/cpu*/cache/index*` (sizes and which
//!   CPUs share each cache instance), `/sys/devices/system/cpu/cpu*/cpufreq`.
//! - macOS: `sysctl hw` / `sysctl machdep.cpu` (`hw.*cachesize`, `hw.perflevelN.*`).
//! - Windows: CIM `Win32_Processor` through PowerShell (no unsafe FFI); L1 sizes are not
//!   exposed there and stay unknown.
//!
//! ISA flags are the union of what the kernel reports and what the Rust standard library
//! detects at run time (CPUID + OS XSAVE support on x86, HWCAP on aarch64). AMX is not
//! detectable through stable `std` yet, so outside Linux it is reported as unknown.

#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Every ISA name the analyzer reports, in display order. Names follow the Linux
/// `/proc/cpuinfo` spelling (see `parse::simd_features`); `rvv` is the RISC-V vector
/// extension.
pub const ISA_FLAGS: &[&str] = &[
    // x86-64
    "sse4_2",
    "avx",
    "avx2",
    "fma",
    "f16c",
    "bmi2",
    "avx_vnni",
    "avx512f",
    "avx512bw",
    "avx512vl",
    "avx512_vnni",
    "avx512_bf16",
    "avx512_fp16",
    "amx_tile",
    "amx_int8",
    "amx_bf16",
    // aarch64
    "neon",
    "fp16",
    "dotprod",
    "i8mm",
    "bf16",
    "sve",
    "sve2",
    "sme",
    // riscv64
    "rvv",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheKind {
    Data,
    Instruction,
    Unified,
}

/// One group of identical cache instances (same level, kind and size). Hybrid CPUs have
/// several groups per level, e.g. Alder Lake: 1.25 MiB L2 per P-core and 2 MiB L2 per
/// E-core cluster.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheInfo {
    pub level: u8,
    pub kind: CacheKind,
    /// Size of one instance.
    pub size_bytes: u64,
    /// Number of distinct instances (`None` where the OS does not tell).
    pub instances: Option<u32>,
    /// Logical CPUs sharing one instance (`None` where the OS does not tell).
    pub shared_by_cpus: Option<u32>,
    pub line_bytes: Option<u32>,
}

impl CacheInfo {
    /// Total capacity of this group; `None` when the instance count is unknown.
    pub fn total_bytes(&self) -> Option<u64> {
        self.instances.map(|n| self.size_bytes * n as u64)
    }
}

/// Clock frequencies, MHz. Each value carries where it came from, because the sources
/// differ a lot in meaning (a VM's `cpu MHz` is usually the nominal TSC clock).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct CpuFrequency {
    pub base_mhz: Option<u32>,
    pub base_source: Option<String>,
    pub max_mhz: Option<u32>,
    pub max_source: Option<String>,
    pub current_mhz: Option<u32>,
    pub current_source: Option<String>,
}

/// Widest vector unit usable for the inference kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VectorClass {
    Scalar,
    Sse42,
    Avx,
    Avx2,
    Avx512,
    Neon,
    Sve,
    Rvv,
}

/// What the ISA list means for kernel selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct IsaSummary {
    pub vector: VectorClass,
    pub fma: bool,
    /// Hardware int8 dot products: AVX-VNNI, AVX-512 VNNI, AMX-INT8, ARM dotprod / i8mm.
    pub int8_dot: bool,
    /// Native bf16 arithmetic: AVX-512 BF16, AMX-BF16, ARM BF16.
    pub bf16: bool,
    /// Hardware f16 ↔ f32 conversion: F16C or ARM FP16.
    pub f16_convert: bool,
    pub amx: bool,
}

impl IsaSummary {
    /// Summarise an ISA list (names as in [`ISA_FLAGS`]).
    pub fn from_flags(flags: &[String]) -> IsaSummary {
        let has = |f: &str| flags.iter().any(|x| x == f);
        let vector = if has("avx512f") {
            VectorClass::Avx512
        } else if has("avx2") {
            VectorClass::Avx2
        } else if has("avx") {
            VectorClass::Avx
        } else if has("sse4_2") {
            VectorClass::Sse42
        } else if has("sve") {
            VectorClass::Sve
        } else if has("neon") {
            VectorClass::Neon
        } else if has("rvv") {
            VectorClass::Rvv
        } else {
            VectorClass::Scalar
        };
        IsaSummary {
            vector,
            fma: has("fma") || has("neon"),
            int8_dot: ["avx_vnni", "avx512_vnni", "amx_int8", "dotprod", "i8mm"].iter().any(|f| has(f)),
            bf16: ["avx512_bf16", "amx_bf16", "bf16"].iter().any(|f| has(f)),
            f16_convert: has("f16c") || has("fp16"),
            amx: has("amx_tile"),
        }
    }

    /// Fast SIMD paths exist for 4/8-bit block formats (AVX2, AVX-512, NEON, SVE).
    pub fn fast_quantized_kernels(&self) -> bool {
        matches!(self.vector, VectorClass::Avx2 | VectorClass::Avx512 | VectorClass::Neon | VectorClass::Sve)
    }
}

/// CPU part of the [`crate::HardwareReport`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct CpuDetails {
    /// Friendly vendor name (`Intel`, `AMD`, `Arm`, `Apple`, ...).
    pub vendor: Option<String>,
    /// Raw vendor id (`GenuineIntel`, ARM implementer `0x41`, CIM `Manufacturer`).
    pub vendor_id: Option<String>,
    pub model_name: Option<String>,
    /// `std::env::consts::ARCH` of this binary.
    pub architecture: String,
    /// Physical cores usable by this process (affinity, TD-014); same as the snapshot.
    pub physical_cores: u32,
    /// Logical CPUs of the host.
    pub logical_threads: u32,
    pub sockets: Option<u32>,
    pub frequency: CpuFrequency,
    pub caches: Vec<CacheInfo>,
    /// `sysfs`, `sysctl`, `cim` or `unavailable`.
    pub cache_source: String,
    /// Inference-relevant ISA extensions, names from [`ISA_FLAGS`].
    pub isa: Vec<String>,
    /// `cpuinfo+std`, `std`, ...
    pub isa_source: String,
    /// ISA names that cannot be detected on this OS (reported as unknown, not absent).
    pub isa_undetectable: Vec<String>,
}

impl CpuDetails {
    pub fn has(&self, feature: &str) -> bool {
        self.isa.iter().any(|f| f == feature)
    }

    pub fn isa_summary(&self) -> IsaSummary {
        IsaSummary::from_flags(&self.isa)
    }

    /// Total size of all instances of a level/kind (`None` if any group's instance count
    /// is unknown or the level is absent).
    pub fn cache_total_bytes(&self, level: u8, kind: CacheKind) -> Option<u64> {
        let groups: Vec<&CacheInfo> = self.caches.iter().filter(|c| c.level == level && c.kind == kind).collect();
        if groups.is_empty() {
            return None;
        }
        groups.iter().map(|c| c.total_bytes()).sum()
    }

    /// Size of the largest last-level cache group (L3 if present, else L2), total bytes.
    pub fn last_level_cache_bytes(&self) -> Option<u64> {
        let top = self.caches.iter().map(|c| c.level).max()?;
        let total: Option<u64> = self
            .caches
            .iter()
            .filter(|c| c.level == top && c.kind != CacheKind::Instruction)
            .map(|c| c.total_bytes())
            .sum();
        total.or_else(|| self.caches.iter().filter(|c| c.level == top).map(|c| c.size_bytes).max())
    }
}

/// Order ISA names as in [`ISA_FLAGS`] and drop unknown ones.
pub(crate) fn canonical_isa(names: impl IntoIterator<Item = String>) -> Vec<String> {
    let set: BTreeSet<String> = names.into_iter().collect();
    ISA_FLAGS.iter().filter(|f| set.contains(**f)).map(|f| f.to_string()).collect()
}

/// `GenuineIntel` → `Intel`, ARM implementer `0x41` → `Arm`, ...
pub(crate) fn vendor_name(raw: &str) -> Option<&'static str> {
    Some(match raw.trim().to_ascii_lowercase().as_str() {
        "genuineintel" | "intel" | "genuineiotel" => "Intel",
        "authenticamd" | "amd" | "advanced micro devices, inc." => "AMD",
        "hygongenuine" => "Hygon",
        "centaurhauls" | "shanghai" => "Zhaoxin",
        "0x41" => "Arm",
        "0x42" => "Broadcom",
        "0x43" => "Cavium",
        "0x46" => "Fujitsu",
        "0x48" => "HiSilicon",
        "0x4e" => "NVIDIA",
        "0x50" => "Applied Micro",
        "0x51" => "Qualcomm",
        "0x53" => "Samsung",
        "0x61" | "apple" => "Apple",
        "0x6d" => "Microsoft",
        "0xc0" => "Ampere",
        _ => return None,
    })
}

/// Nominal clock from a brand string: `Intel(R) Core(TM) i7-8550U CPU @ 1.80GHz` → 1800.
pub(crate) fn brand_string_mhz(model: &str) -> Option<u32> {
    let after = model.rsplit_once('@')?.1.trim();
    let lower = after.to_ascii_lowercase();
    let (num, mult) =
        if let Some(n) = lower.strip_suffix("ghz") { (n, 1000.0) } else { (lower.strip_suffix("mhz")?, 1.0) };
    let v: f64 = num.trim().parse().ok()?;
    let mhz = v * mult;
    (mhz.is_finite() && (100.0..=20_000.0).contains(&mhz)).then(|| mhz.round() as u32)
}

/// Kernel cache size (`48K`, `1280K`, `32M`, `1024` bytes) → bytes.
pub(crate) fn parse_cache_size(s: &str) -> Option<u64> {
    let s = s.trim();
    let (num, mult) = match s.chars().last()? {
        'K' | 'k' => (&s[..s.len() - 1], 1024),
        'M' | 'm' => (&s[..s.len() - 1], 1024 * 1024),
        'G' | 'g' => (&s[..s.len() - 1], 1024 * 1024 * 1024),
        _ => (s, 1),
    };
    num.trim().parse::<u64>().ok().and_then(|v| v.checked_mul(mult)).filter(|&v| v > 0)
}

pub(crate) fn cache_kind(s: &str) -> Option<CacheKind> {
    match s.trim() {
        "Data" => Some(CacheKind::Data),
        "Instruction" => Some(CacheKind::Instruction),
        "Unified" => Some(CacheKind::Unified),
        _ => None,
    }
}

/// One `cache/indexN` directory of one CPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CacheEntry {
    pub level: u8,
    pub kind: CacheKind,
    pub size_bytes: u64,
    /// Sorted CPU ids sharing this instance; identifies the instance.
    pub shared: Vec<u32>,
    pub line_bytes: Option<u32>,
}

/// Group per-CPU cache entries into [`CacheInfo`]s, counting distinct instances by their
/// sharing set.
pub(crate) fn group_caches(entries: &[CacheEntry]) -> Vec<CacheInfo> {
    type Key = (u8, CacheKind, u64);
    let mut groups: BTreeMap<Key, (BTreeSet<Vec<u32>>, Option<u32>)> = BTreeMap::new();
    for e in entries {
        let g = groups.entry((e.level, e.kind, e.size_bytes)).or_default();
        g.0.insert(e.shared.clone());
        g.1 = g.1.or(e.line_bytes);
    }
    groups
        .into_iter()
        .map(|((level, kind, size_bytes), (sets, line_bytes))| CacheInfo {
            level,
            kind,
            size_bytes,
            instances: Some(sets.len() as u32),
            shared_by_cpus: sets.iter().map(|s| s.len() as u32).max().filter(|&n| n > 0),
            line_bytes,
        })
        .collect()
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
/// `sysctl hw` / `sysctl machdep.cpu` output (`key: value` lines) → map.
pub(crate) fn parse_sysctl_kv(s: &str) -> BTreeMap<String, String> {
    s.lines()
        .filter_map(|l| {
            let (k, v) = l.split_once(':')?;
            Some((k.trim().to_string(), v.trim().to_string()))
        })
        .collect()
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
/// macOS caches from `sysctl hw`. Apple Silicon reports per performance level
/// (`hw.perflevel0` = P-cores, `hw.perflevel1` = E-cores) with `cpusperl2`; Intel Macs
/// only report per-core sizes (`hw.l1dcachesize`, ...), so instance counts are derived
/// from `hw.physicalcpu` for L1/L2 and assumed 1 for L3 (single-socket Macs).
pub(crate) fn macos_caches(kv: &BTreeMap<String, String>) -> Vec<CacheInfo> {
    let num = |k: &str| kv.get(k).and_then(|v| v.parse::<u64>().ok()).filter(|&v| v > 0);
    let line = num("hw.cachelinesize").map(|v| v as u32);
    let mut out = Vec::new();
    let levels = num("hw.nperflevels").unwrap_or(0).min(8);
    if levels > 0 {
        for p in 0..levels {
            let key = |f: &str| format!("hw.perflevel{p}.{f}");
            let cores = num(&key("physicalcpu"));
            let logical = num(&key("logicalcpu")).or(cores);
            let per_core = |level: u8, kind: CacheKind, f: &str, out: &mut Vec<CacheInfo>| {
                if let Some(size) = num(&key(f)) {
                    out.push(CacheInfo {
                        level,
                        kind,
                        size_bytes: size,
                        instances: cores.map(|c| c as u32),
                        shared_by_cpus: logical.zip(cores).map(|(l, c)| (l / c.max(1)) as u32),
                        line_bytes: line,
                    });
                }
            };
            per_core(1, CacheKind::Data, "l1dcachesize", &mut out);
            per_core(1, CacheKind::Instruction, "l1icachesize", &mut out);
            if let Some(size) = num(&key("l2cachesize")) {
                let per_l2 = num(&key("cpusperl2")).filter(|&n| n > 0);
                out.push(CacheInfo {
                    level: 2,
                    kind: CacheKind::Unified,
                    size_bytes: size,
                    instances: logical.zip(per_l2).map(|(l, n)| l.div_ceil(n) as u32),
                    shared_by_cpus: per_l2.map(|n| n as u32),
                    line_bytes: line,
                });
            }
            if let Some(size) = num(&key("l3cachesize")) {
                let per_l3 = num(&key("cpusperl3")).filter(|&n| n > 0);
                out.push(CacheInfo {
                    level: 3,
                    kind: CacheKind::Unified,
                    size_bytes: size,
                    instances: logical.zip(per_l3).map(|(l, n)| l.div_ceil(n) as u32),
                    shared_by_cpus: per_l3.map(|n| n as u32),
                    line_bytes: line,
                });
            }
        }
        return merge_same(out);
    }
    let cores = num("hw.physicalcpu").map(|c| c as u32);
    let logical = num("hw.logicalcpu").map(|c| c as u32);
    let smt = logical.zip(cores).map(|(l, c)| l / c.max(1));
    for (level, kind, k, inst, shared) in [
        (1, CacheKind::Data, "hw.l1dcachesize", cores, smt),
        (1, CacheKind::Instruction, "hw.l1icachesize", cores, smt),
        (2, CacheKind::Unified, "hw.l2cachesize", cores, smt),
        (3, CacheKind::Unified, "hw.l3cachesize", Some(1), logical),
    ] {
        if let Some(size) = num(k) {
            out.push(CacheInfo {
                level,
                kind,
                size_bytes: size,
                instances: inst,
                shared_by_cpus: shared,
                line_bytes: line,
            });
        }
    }
    out
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
/// Merge groups with identical level/kind/size (e.g. P- and E-cores with the same L1d).
fn merge_same(caches: Vec<CacheInfo>) -> Vec<CacheInfo> {
    let mut out: Vec<CacheInfo> = Vec::new();
    for c in caches {
        if let Some(prev) = out.iter_mut().find(|p| {
            p.level == c.level
                && p.kind == c.kind
                && p.size_bytes == c.size_bytes
                && p.shared_by_cpus == c.shared_by_cpus
        }) {
            prev.instances = prev.instances.zip(c.instances).map(|(a, b)| a + b);
        } else {
            out.push(c);
        }
    }
    out.sort_by_key(|c| (c.level, c.kind, c.size_bytes));
    out
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
/// macOS frequencies: `hw.cpufrequency` (nominal) and `hw.cpufrequency_max` exist on
/// Intel Macs only; Apple Silicon does not publish clocks through sysctl.
pub(crate) fn macos_frequency(kv: &BTreeMap<String, String>) -> CpuFrequency {
    let mhz =
        |k: &str| kv.get(k).and_then(|v| v.parse::<u64>().ok()).filter(|&v| v > 0).map(|hz| (hz / 1_000_000) as u32);
    let base = mhz("hw.cpufrequency");
    let max = mhz("hw.cpufrequency_max");
    CpuFrequency {
        base_mhz: base,
        base_source: base.map(|_| "sysctl hw.cpufrequency".into()),
        max_mhz: max,
        max_source: max.map(|_| "sysctl hw.cpufrequency_max".into()),
        current_mhz: None,
        current_source: None,
    }
}

#[cfg(target_os = "linux")]
pub(crate) use linux::linux_details;

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use crate::fs::SysRoot;
    use crate::parse::{parse_cpu_list, parse_cpuinfo, riscv_has_vector, simd_features};

    /// Hard cap on CPU directories scanned (largest machines have a few thousand CPUs).
    const MAX_CPUS: usize = 8192;
    const MAX_CACHE_INDEX: u32 = 16;

    /// CPU ids that have a `/sys/devices/system/cpu/cpuN` directory, sorted.
    pub(crate) fn cpu_ids(root: &SysRoot) -> Vec<u32> {
        let Ok(rd) = std::fs::read_dir(root.path("/sys/devices/system/cpu")) else { return Vec::new() };
        let mut ids: Vec<u32> = rd
            .flatten()
            .filter_map(|e| e.file_name().to_str()?.strip_prefix("cpu")?.parse::<u32>().ok())
            .take(MAX_CPUS)
            .collect();
        ids.sort_unstable();
        ids
    }

    pub(crate) fn cache_entries(root: &SysRoot, cpus: &[u32]) -> Vec<CacheEntry> {
        let mut out = Vec::new();
        for &cpu in cpus {
            for idx in 0..MAX_CACHE_INDEX {
                let base = format!("/sys/devices/system/cpu/cpu{cpu}/cache/index{idx}");
                let read = |f: &str| root.read(&format!("{base}/{f}"));
                let Some(level) = read("level").and_then(|s| s.trim().parse::<u8>().ok()) else { break };
                let (Some(kind), Some(size)) =
                    (read("type").and_then(|s| cache_kind(&s)), read("size").and_then(|s| parse_cache_size(&s)))
                else {
                    continue;
                };
                let shared = read("shared_cpu_list").and_then(|s| parse_cpu_list(&s)).unwrap_or_else(|| vec![cpu]);
                let line_bytes = read("coherency_line_size").and_then(|s| s.trim().parse::<u32>().ok());
                out.push(CacheEntry { level, kind, size_bytes: size, shared, line_bytes });
            }
        }
        out
    }

    fn khz_to_mhz(s: &str) -> Option<u32> {
        s.trim().parse::<u64>().ok().filter(|&v| v > 0).map(|khz| (khz / 1000) as u32)
    }

    pub(crate) fn frequency(root: &SysRoot, cpus: &[u32], cpu_mhz: Option<f64>, model: Option<&str>) -> CpuFrequency {
        let mut f = CpuFrequency::default();
        let max_over = |file: &str| {
            cpus.iter()
                .filter_map(|c| root.read(&format!("/sys/devices/system/cpu/cpu{c}/cpufreq/{file}")))
                .filter_map(|s| khz_to_mhz(&s))
                .max()
        };
        if let Some(max) = max_over("cpuinfo_max_freq") {
            f.max_mhz = Some(max);
            f.max_source = Some("sysfs cpufreq/cpuinfo_max_freq".into());
        }
        if let Some(base) = max_over("base_frequency") {
            f.base_mhz = Some(base);
            f.base_source = Some("sysfs cpufreq/base_frequency".into());
        } else if let Some(base) = model.and_then(brand_string_mhz) {
            f.base_mhz = Some(base);
            f.base_source = Some("model name (@ clock)".into());
        }
        if let Some(cur) = max_over("scaling_cur_freq") {
            f.current_mhz = Some(cur);
            f.current_source = Some("sysfs cpufreq/scaling_cur_freq (max over CPUs)".into());
        } else if let Some(mhz) = cpu_mhz {
            f.current_mhz = Some(mhz.round() as u32);
            f.current_source = Some("/proc/cpuinfo cpu MHz (under a hypervisor usually the nominal clock)".into());
        }
        f
    }

    /// `std_features`: [`crate::cpu::std_detected_features`] in production (it describes the
    /// CPU running this binary), empty in fixture tests.
    pub(crate) fn linux_details(
        root: &SysRoot,
        physical: u32,
        logical: u32,
        std_features: Vec<String>,
        notes: &mut Vec<String>,
    ) -> CpuDetails {
        let info = root.read("/proc/cpuinfo").map(|s| parse_cpuinfo(&s)).unwrap_or_default();
        let cpus = cpu_ids(root);
        let caches = group_caches(&cache_entries(root, &cpus));
        if caches.is_empty() {
            notes.push("cpu: /sys/devices/system/cpu/cpu*/cache is unavailable; cache sizes unknown".into());
        }
        let frequency = frequency(root, &cpus, info.cpu_mhz, info.model_name.as_deref());
        if frequency.max_mhz.is_none() {
            notes.push("cpu: no cpufreq in sysfs (typical for VMs and WSL); maximum clock unknown".into());
        }
        let mut isa: Vec<String> = simd_features(&info.flags);
        isa.extend(std_features);
        if info.isa.as_deref().is_some_and(riscv_has_vector) {
            isa.push("rvv".into());
        }
        let vendor_id = info.vendor_id.clone().or_else(|| info.implementer.clone());
        CpuDetails {
            vendor: vendor_id.as_deref().and_then(vendor_name).map(str::to_string),
            vendor_id,
            model_name: info.model_name.clone(),
            architecture: std::env::consts::ARCH.to_string(),
            physical_cores: physical,
            logical_threads: logical,
            sockets: (info.sockets > 0).then_some(info.sockets),
            frequency,
            cache_source: if caches.is_empty() { "unavailable".into() } else { "sysfs".into() },
            caches,
            isa: canonical_isa(isa),
            isa_source: "cpuinfo+std".into(),
            isa_undetectable: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_and_brand_clock() {
        assert_eq!(parse_cache_size("48K\n"), Some(48 * 1024));
        assert_eq!(parse_cache_size("18432K"), Some(18432 * 1024));
        assert_eq!(parse_cache_size("32M"), Some(32 << 20));
        assert_eq!(parse_cache_size("0K"), None);
        assert_eq!(parse_cache_size("x"), None);
        assert_eq!(parse_cache_size("99999999999999999999G"), None);
        assert_eq!(brand_string_mhz("Intel(R) Core(TM) i7-8550U CPU @ 1.80GHz"), Some(1800));
        assert_eq!(brand_string_mhz("Intel(R) Xeon(R) CPU E5-2680 v4 @ 2400MHz"), Some(2400));
        assert_eq!(brand_string_mhz("12th Gen Intel(R) Core(TM) i5-12400"), None);
        assert_eq!(brand_string_mhz("AMD Ryzen 7 @ 99999GHz"), None);
        assert_eq!(vendor_name("GenuineIntel"), Some("Intel"));
        assert_eq!(vendor_name("0x41"), Some("Arm"));
        assert_eq!(vendor_name("0xff"), None);
    }

    #[test]
    fn isa_summary_classes() {
        let s = |v: &[&str]| IsaSummary::from_flags(&v.iter().map(|x| x.to_string()).collect::<Vec<_>>());
        let alder = s(&["sse4_2", "avx", "avx2", "fma", "f16c", "avx_vnni"]);
        assert_eq!(alder.vector, VectorClass::Avx2);
        assert!(alder.int8_dot && !alder.bf16 && alder.f16_convert && alder.fast_quantized_kernels());
        let spr = s(&["avx512f", "avx512_bf16", "amx_tile", "amx_int8", "amx_bf16"]);
        assert_eq!(spr.vector, VectorClass::Avx512);
        assert!(spr.bf16 && spr.amx && spr.int8_dot);
        let g3 = s(&["neon", "fp16", "dotprod", "i8mm", "bf16", "sve"]);
        assert_eq!(g3.vector, VectorClass::Sve);
        assert!(g3.int8_dot && g3.bf16);
        assert_eq!(s(&[]).vector, VectorClass::Scalar);
        assert!(!s(&["sse4_2"]).fast_quantized_kernels());
        assert_eq!(canonical_isa(["sve".to_string(), "avx".into(), "bogus".into(), "avx".into()]), vec!["avx", "sve"]);
    }

    #[test]
    fn hybrid_caches_group_by_size_and_instance() {
        // 2 P-cores (SMT, private 1.25 MiB L2) + 4 E-cores sharing one 2 MiB L2, one L3.
        let e = |level, kind, size, shared: &[u32]| CacheEntry {
            level,
            kind,
            size_bytes: size,
            shared: shared.to_vec(),
            line_bytes: Some(64),
        };
        let mut entries = Vec::new();
        for sib in [[0u32, 1], [0, 1], [2, 3], [2, 3]] {
            entries.push(e(2, CacheKind::Unified, 1280 << 10, &sib));
            entries.push(e(3, CacheKind::Unified, 18 << 20, &[0, 1, 2, 3, 4, 5, 6, 7]));
        }
        for _ in 4..8 {
            entries.push(e(2, CacheKind::Unified, 2 << 20, &[4, 5, 6, 7]));
            entries.push(e(3, CacheKind::Unified, 18 << 20, &[0, 1, 2, 3, 4, 5, 6, 7]));
        }
        let g = group_caches(&entries);
        assert_eq!(g.len(), 3);
        let l2p = g.iter().find(|c| c.size_bytes == 1280 << 10).unwrap();
        assert_eq!((l2p.instances, l2p.shared_by_cpus), (Some(2), Some(2)));
        let l2e = g.iter().find(|c| c.size_bytes == 2 << 20).unwrap();
        assert_eq!((l2e.instances, l2e.shared_by_cpus), (Some(1), Some(4)));
        let d = CpuDetails { caches: g, ..Default::default() };
        assert_eq!(d.cache_total_bytes(2, CacheKind::Unified), Some(2 * (1280 << 10) + (2 << 20)));
        assert_eq!(d.last_level_cache_bytes(), Some(18 << 20));
    }

    #[test]
    fn macos_apple_silicon_and_intel_sysctl() {
        let m = parse_sysctl_kv(include_str!("../tests/fixtures/sysctl_hw_apple_m2.txt"));
        let c = macos_caches(&m);
        let l2: Vec<&CacheInfo> = c.iter().filter(|c| c.level == 2).collect();
        assert_eq!(l2.len(), 2, "{c:?}");
        // P-cluster: 16 MiB shared by 4 CPUs; E-cluster: 4 MiB shared by 4 CPUs.
        assert!(l2.iter().any(|c| c.size_bytes == 16 << 20 && c.instances == Some(1) && c.shared_by_cpus == Some(4)));
        assert!(l2.iter().any(|c| c.size_bytes == 4 << 20 && c.instances == Some(1)));
        let l1d: Vec<&CacheInfo> = c.iter().filter(|c| c.level == 1 && c.kind == CacheKind::Data).collect();
        assert_eq!(l1d.iter().map(|c| c.total_bytes().unwrap()).sum::<u64>(), 4 * (128 << 10) + 4 * (64 << 10));
        assert_eq!(c[0].line_bytes, Some(128));
        let f = macos_frequency(&m);
        assert_eq!((f.base_mhz, f.max_mhz), (None, None), "Apple Silicon does not publish clocks");

        let intel = parse_sysctl_kv(
            "hw.physicalcpu: 4\nhw.logicalcpu: 8\nhw.l1dcachesize: 32768\nhw.l1icachesize: 32768\n\
             hw.l2cachesize: 262144\nhw.l3cachesize: 8388608\nhw.cachelinesize: 64\n\
             hw.cpufrequency: 2300000000\nhw.cpufrequency_max: 2300000000\n",
        );
        let c = macos_caches(&intel);
        let d = CpuDetails { caches: c, ..Default::default() };
        assert_eq!(d.cache_total_bytes(1, CacheKind::Data), Some(4 * 32768));
        assert_eq!(d.cache_total_bytes(3, CacheKind::Unified), Some(8 << 20));
        assert_eq!(macos_frequency(&intel).base_mhz, Some(2300));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_fixture_wsl_i5_12400() {
        let t = crate::testutil::tree(include_str!("../tests/fixtures/sysfs_wsl_i5_12400.txt"));
        crate::testutil::put(t.path(), "/proc/cpuinfo", include_str!("../tests/fixtures/cpuinfo_wsl_i5_12400.txt"));
        let root = crate::fs::SysRoot::at(t.path());
        let mut notes = Vec::new();
        let d = linux_details(&root, 2, 4, Vec::new(), &mut notes);
        assert_eq!(d.vendor.as_deref(), Some("Intel"));
        assert_eq!(d.model_name.as_deref(), Some("12th Gen Intel(R) Core(TM) i5-12400"));
        assert_eq!(d.sockets, Some(1));
        assert_eq!(d.cache_source, "sysfs");
        // L1d 48K and L1i 32K per core (2 cores), L2 1.25 MiB per core, one 18 MiB L3.
        assert_eq!(d.cache_total_bytes(1, CacheKind::Data), Some(2 * 48 * 1024));
        assert_eq!(d.cache_total_bytes(1, CacheKind::Instruction), Some(2 * 32 * 1024));
        assert_eq!(d.cache_total_bytes(2, CacheKind::Unified), Some(2 * 1280 * 1024));
        assert_eq!(d.last_level_cache_bytes(), Some(18432 * 1024));
        let l3 = d.caches.iter().find(|c| c.level == 3).unwrap();
        assert_eq!((l3.instances, l3.shared_by_cpus, l3.line_bytes), (Some(1), Some(4), Some(64)));
        // Hyper-V hides AVX-VNNI from this WSL guest's cpuinfo (the CPU has it).
        assert_eq!(d.isa, vec!["sse4_2", "avx", "avx2", "fma", "f16c", "bmi2"]);
        // No cpufreq under WSL: max unknown, current from cpuinfo, no brand clock.
        assert_eq!(d.frequency.max_mhz, None);
        assert_eq!(d.frequency.base_mhz, None);
        assert_eq!(d.frequency.current_mhz, Some(2496));
        assert!(notes.iter().any(|n| n.contains("cpufreq")), "{notes:?}");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_fixture_server_with_cpufreq() {
        let t = crate::testutil::tree(include_str!("../tests/fixtures/sysfs_server_2s.txt"));
        let root = crate::fs::SysRoot::at(t.path());
        let d = linux_details(&root, 4, 4, Vec::new(), &mut Vec::new());
        assert_eq!(d.vendor.as_deref(), Some("Intel"));
        assert_eq!(d.sockets, Some(2));
        assert_eq!(d.frequency.base_mhz, Some(2100));
        assert_eq!(d.frequency.max_mhz, Some(3900));
        assert_eq!(d.frequency.current_mhz, Some(3000));
        // Two sockets → two L3 instances.
        let l3 = d.caches.iter().find(|c| c.level == 3).unwrap();
        assert_eq!(l3.instances, Some(2));
        for f in ["avx512f", "avx512_vnni", "avx512_bf16", "amx_tile", "amx_int8", "amx_bf16"] {
            assert!(d.has(f), "{f} in {:?}", d.isa);
        }
        assert!(d.isa_summary().amx);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_fixture_arm_and_riscv() {
        let t = crate::testutil::tree(include_str!("../tests/fixtures/sysfs_arm_graviton.txt"));
        let root = crate::fs::SysRoot::at(t.path());
        let d = linux_details(&root, 2, 2, Vec::new(), &mut Vec::new());
        assert_eq!(d.vendor.as_deref(), Some("Arm"));
        assert_eq!(d.vendor_id.as_deref(), Some("0x41"));
        for f in ["neon", "fp16", "dotprod", "i8mm", "bf16", "sve"] {
            assert!(d.has(f), "{f} in {:?}", d.isa);
        }
        assert_eq!(d.frequency.max_mhz, Some(2600));

        let t = tempfile::tempdir().unwrap();
        crate::testutil::put(
            t.path(),
            "/proc/cpuinfo",
            "processor\t: 0\nhart\t\t: 0\nisa\t\t: rv64imafdcv_zicbom_zicboz_zicntr_zicsr_zifencei_zihintpause_zihpm\nmmu\t\t: sv39\nuarch\t\t: thead,c908\n",
        );
        let d = linux_details(&crate::fs::SysRoot::at(t.path()), 1, 1, Vec::new(), &mut Vec::new());
        assert_eq!(d.isa, vec!["rvv"]);
        assert_eq!(d.model_name.as_deref(), Some("thead,c908"));
    }
}

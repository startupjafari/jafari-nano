//! CPU topology (physical cores inside the affinity set, TD-014) and SIMD features.

/// SIMD features detected at runtime by the Rust standard library (CPUID / OS support
/// on x86, HWCAP / sysctl on aarch64). Names follow the Linux `/proc/cpuinfo` spelling
/// used by [`crate::parse::simd_features`], so both sources produce the same strings.
pub(crate) fn std_detected_features() -> Vec<String> {
    #[allow(unused_mut)]
    let mut out: Vec<&str> = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        macro_rules! x86 {
            ($($feat:tt => $name:expr),* $(,)?) => {
                $( if std::arch::is_x86_feature_detected!($feat) { out.push($name); } )*
            };
        }
        x86!(
            "sse4.2" => "sse4_2",
            "avx" => "avx",
            "avx2" => "avx2",
            "fma" => "fma",
            "f16c" => "f16c",
            "bmi2" => "bmi2",
            "avxvnni" => "avx_vnni",
            "avx512f" => "avx512f",
            "avx512bw" => "avx512bw",
            "avx512vl" => "avx512vl",
            "avx512vnni" => "avx512_vnni",
            "avx512bf16" => "avx512_bf16",
            "avx512fp16" => "avx512_fp16",
        );
    }
    #[cfg(target_arch = "aarch64")]
    {
        macro_rules! arm {
            ($($feat:tt => $name:expr),* $(,)?) => {
                $( if std::arch::is_aarch64_feature_detected!($feat) { out.push($name); } )*
            };
        }
        arm!(
            "neon" => "neon",
            "fp16" => "fp16",
            "dotprod" => "dotprod",
            "i8mm" => "i8mm",
            "bf16" => "bf16",
            "sve" => "sve",
            "sve2" => "sve2",
        );
    }
    out.into_iter().map(str::to_string).collect()
}

#[cfg(target_os = "linux")]
pub(crate) use linux::physical_cores;

#[cfg(target_os = "linux")]
mod linux {
    use crate::fs::SysRoot;
    use crate::parse::parse_cpu_list;
    use std::collections::BTreeMap;

    /// How the physical core count was obtained.
    pub(crate) const BY_SIBLINGS: &str = "thread_siblings_list";
    pub(crate) const BY_CORE_ID: &str = "core_id";
    pub(crate) const ASSUMED: &str = "assumed_no_smt";

    /// Count physical cores among the CPUs in `affinity`.
    ///
    /// Primary key: the SMT sibling set (`topology/thread_siblings_list`, a.k.a.
    /// `core_cpus_list`). Fallback: `(physical_package_id, cluster_id, die_id, core_id)`.
    /// `core_id` alone is not enough: on ARM big.LITTLE boards it restarts in every
    /// cluster. Without any topology files every CPU is counted as a core (and the
    /// method says so).
    ///
    /// Returns `(physical_cores, smt_in_affinity, method)`.
    pub(crate) fn physical_cores(root: &SysRoot, affinity: &[u32]) -> (u32, bool, &'static str) {
        let mut groups: BTreeMap<String, u32> = BTreeMap::new();
        let mut method = BY_SIBLINGS;
        for &cpu in affinity {
            let base = format!("/sys/devices/system/cpu/cpu{cpu}/topology");
            let read = |f: &str| root.read(&format!("{base}/{f}")).map(|s| s.trim().to_string());
            let key = if let Some(list) = read("thread_siblings_list").or_else(|| read("core_cpus_list")) {
                match parse_cpu_list(&list) {
                    Some(ids) if !ids.is_empty() => format!("s:{ids:?}"),
                    _ => format!("c:{cpu}"),
                }
            } else if let Some(core) = read("core_id") {
                method = BY_CORE_ID;
                let pkg = read("physical_package_id").unwrap_or_default();
                let cluster = read("cluster_id").unwrap_or_default();
                let die = read("die_id").unwrap_or_default();
                format!("k:{pkg}/{cluster}/{die}/{core}")
            } else {
                method = ASSUMED;
                format!("c:{cpu}")
            };
            *groups.entry(key).or_default() += 1;
        }
        let smt = groups.values().any(|&n| n > 1);
        (groups.len() as u32, smt, method)
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::path::Path;

        fn cpu(root: &Path, id: u32, files: &[(&str, &str)]) {
            let dir = root.join(format!("sys/devices/system/cpu/cpu{id}/topology"));
            std::fs::create_dir_all(&dir).unwrap();
            for (f, v) in files {
                std::fs::write(dir.join(f), format!("{v}\n")).unwrap();
            }
        }

        /// The Phase 0 bench host: 2 cores × 2 threads, siblings (0,1) and (2,3).
        fn two_core_ht(root: &Path) {
            for (id, sib, core) in [(0, "0-1", "0"), (1, "0-1", "0"), (2, "2-3", "1"), (3, "2-3", "1")] {
                cpu(root, id, &[("thread_siblings_list", sib), ("core_id", core), ("physical_package_id", "0")]);
            }
        }

        #[test]
        fn smt_host_and_cpusets() {
            let t = tempfile::tempdir().unwrap();
            two_core_ht(t.path());
            let r = SysRoot::at(t.path());
            assert_eq!(physical_cores(&r, &[0, 1, 2, 3]), (2, true, BY_SIBLINGS));
            // `--cpuset-cpus=0,1` = one core with both hyperthreads.
            assert_eq!(physical_cores(&r, &[0, 1]), (1, true, BY_SIBLINGS));
            // `--cpuset-cpus=0,2` = two physical cores (Phase 0 Profile A).
            assert_eq!(physical_cores(&r, &[0, 2]), (2, false, BY_SIBLINGS));
            assert_eq!(physical_cores(&r, &[0]), (1, false, BY_SIBLINGS));
        }

        #[test]
        fn core_id_fallback_respects_clusters() {
            // big.LITTLE: core_id restarts per cluster; cluster_id disambiguates.
            let t = tempfile::tempdir().unwrap();
            for id in 0..8u32 {
                let core = (id % 4).to_string();
                let cluster = (id / 4).to_string();
                cpu(t.path(), id, &[("core_id", &core), ("cluster_id", &cluster), ("physical_package_id", "0")]);
            }
            let r = SysRoot::at(t.path());
            assert_eq!(physical_cores(&r, &(0..8).collect::<Vec<_>>()), (8, false, BY_CORE_ID));
        }

        #[test]
        fn no_topology_assumes_no_smt() {
            let t = tempfile::tempdir().unwrap();
            let r = SysRoot::at(t.path());
            assert_eq!(physical_cores(&r, &[0, 1, 2]), (3, false, ASSUMED));
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn std_detection_uses_cpuinfo_names() {
        let f = super::std_detected_features();
        assert!(f.iter().all(|n| !n.contains('.') && !n.contains('-')), "{f:?}");
        #[cfg(target_arch = "aarch64")]
        assert!(f.iter().any(|n| n == "neon"), "every aarch64 CPU has NEON: {f:?}");
    }
}

//! Linux detector: assembles a [`ResourceReport`] from `/proc`, `/sys` and cgroups.

use crate::cpu::{physical_cores, std_detected_features};
use crate::fs::SysRoot;
use crate::gpu::{self, linux_probe};
use crate::parse::{
    parse_cpu_list, parse_cpuinfo, parse_loadavg, parse_meminfo, parse_os_release, parse_proc_status, simd_features,
};
use crate::{OsInfo, ResourceReport, Topology, cgroup, field, std_parallelism};
use nano_core::{CpuInfo, ResourceSnapshot};

/// Inputs of the detector. Tests point `root` at a fixture tree and switch off
/// command execution; production uses [`Probe::host`].
#[derive(Debug, Clone)]
pub(crate) struct Probe {
    pub root: SysRoot,
    pub run_commands: bool,
    /// Value of the `container` env var (systemd-nspawn, LXC, Podman set it).
    pub env_container: Option<String>,
    pub env_kubernetes: bool,
    pub ld_library_path: Vec<String>,
}

impl Probe {
    pub(crate) fn host() -> Self {
        Probe {
            root: SysRoot::host(),
            run_commands: true,
            env_container: std::env::var("container").ok().filter(|v| !v.is_empty()),
            env_kubernetes: std::env::var_os("KUBERNETES_SERVICE_HOST").is_some(),
            ld_library_path: std::env::var("LD_LIBRARY_PATH")
                .map(|v| v.split(':').filter(|s| !s.is_empty()).map(str::to_string).collect())
                .unwrap_or_default(),
        }
    }
}

pub(crate) fn report(p: &Probe) -> ResourceReport {
    let root = &p.root;
    let mut notes = Vec::new();
    let mut unknown = Vec::new();

    let mem = root.read("/proc/meminfo").map(|s| parse_meminfo(&s)).unwrap_or_default();
    let cg = cgroup::resolve(root, "self", &mut notes).map(|d| cgroup::read_info(&d));

    let status = root.read("/proc/self/status").map(|s| parse_proc_status(&s)).unwrap_or_default();
    let affinity = match status.cpus_allowed_list.as_deref().and_then(parse_cpu_list).filter(|a| !a.is_empty()) {
        Some(a) => a,
        None => {
            notes.push("affinity: Cpus_allowed_list unavailable; using std::thread::available_parallelism".into());
            (0..std_parallelism()).collect()
        }
    };

    let cpuinfo = root.read("/proc/cpuinfo").map(|s| parse_cpuinfo(&s));
    let logical = root
        .read("/sys/devices/system/cpu/online")
        .and_then(|s| parse_cpu_list(&s))
        .map(|v| v.len() as u32)
        .filter(|&n| n > 0)
        .or_else(|| cpuinfo.as_ref().map(|c| c.processors).filter(|&n| n > 0))
        .unwrap_or(affinity.len() as u32);

    let (physical, smt, method) = physical_cores(root, &affinity);
    if method == "assumed_no_smt" {
        notes.push(
            "topology: /sys/devices/system/cpu/cpu*/topology is unavailable; every allowed CPU is counted as a \
             physical core (SMT cannot be detected)"
                .into(),
        );
    }

    let features = match &cpuinfo {
        Some(c) if !c.flags.is_empty() => simd_features(&c.flags),
        _ => {
            notes.push("cpu: no flags in /proc/cpuinfo; SIMD features from runtime detection".into());
            std_detected_features()
        }
    };

    let host_total = mem.total_bytes;
    if host_total.is_none() {
        unknown.push(field::HOST_RAM_TOTAL.to_string());
    }
    let limit = cg.as_ref().and_then(|c| c.memory_max_bytes);
    let room_in_cgroup = limit.map(|l| l.saturating_sub(cg.as_ref().and_then(|c| c.memory_current_bytes).unwrap_or(0)));
    let ram_available = match (mem.available_bytes.or(host_total), room_in_cgroup) {
        (Some(h), Some(c)) => h.min(c),
        (Some(v), None) | (None, Some(v)) => v,
        (None, None) => {
            unknown.push(field::RAM_AVAILABLE.to_string());
            0
        }
    };

    let load = root.read("/proc/loadavg").and_then(|s| parse_loadavg(&s));
    if load.is_none() {
        unknown.push(field::LOAD_AVG.to_string());
    }

    let gpus = gpu::detect(&linux_probe(root, p.run_commands, p.ld_library_path.clone()), &mut notes);

    let kernel = root.read("/proc/sys/kernel/osrelease").map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
    let wsl = kernel.as_deref().is_some_and(|k| {
        let k = k.to_ascii_lowercase();
        k.contains("microsoft") || k.contains("wsl")
    });
    let container = if root.exists("/.dockerenv") {
        Some("docker".to_string())
    } else if root.exists("/run/.containerenv") {
        Some("podman".to_string())
    } else if p.env_kubernetes {
        Some("kubernetes".to_string())
    } else {
        p.env_container.clone()
    };

    let snapshot = ResourceSnapshot {
        host_ram_total_bytes: host_total.unwrap_or(0),
        ram_available_bytes: ram_available,
        ram_limit_bytes: limit,
        cpu_quota_cores: cg.as_ref().and_then(|c| c.cpu_quota_cores),
        logical_cores: logical.max(affinity.len() as u32),
        physical_cores: physical.max(1),
        affinity_cores: affinity.len() as u32,
        load_avg_1m: load,
        cpu: CpuInfo {
            arch: std::env::consts::ARCH.to_string(),
            model_name: cpuinfo.and_then(|c| c.model_name),
            features,
        },
        gpus,
    };
    ResourceReport {
        snapshot,
        os: OsInfo {
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            kernel,
            distro: root.read("/etc/os-release").and_then(|s| parse_os_release(&s)),
            wsl,
            container,
        },
        cgroup: cg,
        topology: Topology { affinity, smt_in_affinity: smt, method: method.to_string() },
        unknown,
        notes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nano_core::HardwareProfile;
    use std::path::Path;

    const GIB: u64 = 1024 * 1024 * 1024;

    fn write(root: &Path, rel: &str, content: &str) {
        let p = root.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, content).unwrap();
    }

    /// The Phase 0 host (i5-12400 under WSL2, 2C/4T, 11.7 GiB) seen from inside
    /// `docker run --cpuset-cpus=<cpus> --memory=2g --memory-swap=2g`.
    fn docker_profile(cpus: &str) -> tempfile::TempDir {
        let t = tempfile::tempdir().unwrap();
        let r = t.path();
        write(r, "proc/meminfo", "MemTotal:       12251696 kB\nMemFree:  318056 kB\nMemAvailable:    8247404 kB\n");
        write(r, "proc/self/status", &format!("Name:\tjafari-nano\nVmRSS:\t4096 kB\nCpus_allowed_list:\t{cpus}\n"));
        write(r, "proc/self/mountinfo", "1 0 0:25 / /sys/fs/cgroup ro,nosuid - cgroup2 cgroup rw\n");
        write(r, "proc/self/cgroup", "0::/\n");
        write(r, "proc/loadavg", "0.62 0.58 0.46 1/683 490542\n");
        write(r, "proc/sys/kernel/osrelease", "6.18.58.1-microsoft-standard-WSL2\n");
        write(
            r,
            "proc/cpuinfo",
            "processor\t: 0\nmodel name\t: 12th Gen Intel(R) Core(TM) i5-12400\nflags\t\t: sse4_2 avx avx2 fma f16c\n",
        );
        write(r, "sys/fs/cgroup/memory.max", "2147483648\n");
        write(r, "sys/fs/cgroup/memory.current", "3145728\n");
        write(r, "sys/fs/cgroup/cpu.max", "max 100000\n");
        write(r, "sys/devices/system/cpu/online", "0-3\n");
        for (id, sib) in [(0, "0-1"), (1, "0-1"), (2, "2-3"), (3, "2-3")] {
            write(r, &format!("sys/devices/system/cpu/cpu{id}/topology/thread_siblings_list"), sib);
        }
        write(r, ".dockerenv", "");
        write(r, "etc/os-release", "PRETTY_NAME=\"Ubuntu 24.04.3 LTS\"\n");
        t
    }

    fn probe(root: &Path) -> Probe {
        Probe {
            root: SysRoot::at(root),
            run_commands: false,
            env_container: None,
            env_kubernetes: false,
            ld_library_path: vec![],
        }
    }

    #[test]
    fn profile_a_container_with_ht_siblings() {
        let t = docker_profile("0-1");
        let r = report(&probe(t.path()));
        let s = &r.snapshot;
        assert_eq!(s.ram_limit_bytes, Some(2 * GIB));
        assert_eq!(s.ram_available_bytes, 2 * GIB - 3145728, "min(MemAvailable, limit - current)");
        assert_eq!(s.host_ram_total_bytes, 12251696 * 1024);
        assert_eq!((s.logical_cores, s.affinity_cores, s.physical_cores), (4, 2, 1));
        assert_eq!(s.usable_cores(), 2.0);
        assert_eq!(s.default_threads(), 1, "TD-014: one physical core");
        assert!(r.topology.smt_in_affinity);
        assert_eq!(r.hardware_profile(), HardwareProfile::A);
        assert_eq!(s.cpu.features, vec!["sse4_2", "avx", "avx2", "fma", "f16c"]);
        assert_eq!(s.load_avg_1m, Some(0.62));
        assert!(r.os.wsl);
        assert_eq!(r.os.container.as_deref(), Some("docker"));
        assert_eq!(r.os.distro.as_deref(), Some("Ubuntu 24.04.3 LTS"));
        assert!(r.unknown.is_empty() && r.notes.is_empty(), "{:?} {:?}", r.unknown, r.notes);
    }

    #[test]
    fn profile_a_two_physical_and_a1() {
        let t = docker_profile("0,2");
        let r = report(&probe(t.path()));
        assert_eq!((r.snapshot.physical_cores, r.snapshot.default_threads()), (2, 2));
        assert!(!r.topology.smt_in_affinity);
        assert_eq!(r.hardware_profile(), HardwareProfile::A);

        let t = docker_profile("0");
        let r = report(&probe(t.path()));
        assert_eq!(r.snapshot.affinity_cores, 1);
        assert_eq!(r.hardware_profile(), HardwareProfile::A1);
    }

    #[test]
    fn cpu_quota_limits_usable_cores() {
        let t = docker_profile("0-3");
        write(t.path(), "sys/fs/cgroup/cpu.max", "150000 100000\n");
        let r = report(&probe(t.path()));
        assert_eq!(r.snapshot.cpu_quota_cores, Some(1.5));
        assert_eq!(r.snapshot.usable_cores(), 1.5);
        assert_eq!(r.snapshot.default_threads(), 1);
    }

    #[test]
    fn empty_root_degrades_honestly() {
        let t = tempfile::tempdir().unwrap();
        let r = report(&probe(t.path()));
        assert!(r.is_unknown(field::HOST_RAM_TOTAL));
        assert!(r.is_unknown(field::RAM_AVAILABLE));
        assert!(r.is_unknown(field::LOAD_AVG));
        assert!(r.cgroup.is_none());
        assert_eq!(r.topology.method, "assumed_no_smt");
        assert!(!r.notes.is_empty());
        assert_eq!(r.hardware_profile(), HardwareProfile::A1);
    }
}

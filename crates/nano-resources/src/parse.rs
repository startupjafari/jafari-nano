//! Pure parsers for the kernel/OS text formats the detector reads.
//!
//! Every function takes the file content as a string, so the tests are deterministic and
//! run on every platform (fixtures are inline strings, not the build machine's `/proc`).

// The Linux parsers are only called from the Linux detector, the macOS ones only from the
// macOS detector; tests exercise all of them everywhere.
#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

use std::collections::BTreeMap;

const KIB: u64 = 1024;

/// Parse a kernel CPU list (`0-3,8,10-11`) into sorted, unique CPU ids.
/// Returns `None` for malformed input; an empty string is an empty list.
pub(crate) fn parse_cpu_list(s: &str) -> Option<Vec<u32>> {
    let mut out = Vec::new();
    for part in s.trim().split(',').map(str::trim).filter(|p| !p.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => {
                let (a, b): (u32, u32) = (a.trim().parse().ok()?, b.trim().parse().ok()?);
                // A list wider than any real machine is a parse error, not 4 billion CPUs.
                if b < a || b - a > 65_536 {
                    return None;
                }
                out.extend(a..=b);
            }
            None => out.push(part.parse().ok()?),
        }
    }
    out.sort_unstable();
    out.dedup();
    Some(out)
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct MemInfo {
    pub total_bytes: Option<u64>,
    pub available_bytes: Option<u64>,
}

/// `/proc/meminfo`: `MemTotal` and `MemAvailable` (kB in the file).
pub(crate) fn parse_meminfo(s: &str) -> MemInfo {
    let mut m = MemInfo::default();
    for line in s.lines() {
        let Some((key, rest)) = line.split_once(':') else { continue };
        let kb = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok());
        match key.trim() {
            "MemTotal" => m.total_bytes = kb.map(|v| v * KIB),
            "MemAvailable" => m.available_bytes = kb.map(|v| v * KIB),
            _ => {}
        }
    }
    m
}

/// `/proc/loadavg`: the 1-minute load average.
pub(crate) fn parse_loadavg(s: &str) -> Option<f32> {
    s.split_whitespace().next()?.parse().ok().filter(|v: &f32| v.is_finite() && *v >= 0.0)
}

/// One line of `/proc/<pid>/cgroup`: `hierarchy-id:controllers:path`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CgroupLine {
    pub hierarchy: u32,
    /// Empty for the cgroup v2 unified hierarchy.
    pub controllers: Vec<String>,
    pub path: String,
}

pub(crate) fn parse_proc_cgroup(s: &str) -> Vec<CgroupLine> {
    s.lines()
        .filter_map(|line| {
            let mut it = line.splitn(3, ':');
            let hierarchy = it.next()?.trim().parse().ok()?;
            let controllers = it.next()?;
            let path = it.next()?.trim().to_string();
            let controllers = controllers
                .split(',')
                .filter(|c| !c.is_empty())
                // v1 named hierarchies look like `name=systemd`.
                .map(|c| c.to_string())
                .collect();
            Some(CgroupLine { hierarchy, controllers, path })
        })
        .collect()
}

/// The fields of a `/proc/self/mountinfo` line that cgroup resolution needs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Mount {
    /// Root of the mount within the filesystem (field 4).
    pub root: String,
    /// Mount point in this mount namespace (field 5).
    pub mount_point: String,
    pub fstype: String,
    pub super_options: Vec<String>,
    /// `major:minor` of the backing device (field 3); `0:N` for virtual filesystems.
    pub major_minor: String,
    /// Mount source after the separator (`/dev/sda1`, `server:/export`, `none`).
    pub source: String,
    /// Per-mount options (field 6: `rw`, `ro`, `noatime`, ...).
    pub options: Vec<String>,
}

pub(crate) fn parse_mountinfo(s: &str) -> Vec<Mount> {
    s.lines()
        .filter_map(|line| {
            let (left, right) = line.split_once(" - ")?;
            let left: Vec<&str> = left.split(' ').collect();
            if left.len() < 5 {
                return None;
            }
            let mut right = right.split(' ');
            let fstype = right.next()?.to_string();
            let source = unescape_mount(right.next()?);
            let super_options = right.next().unwrap_or("").split(',').map(str::to_string).collect();
            Some(Mount {
                root: unescape_mount(left[3]),
                mount_point: unescape_mount(left[4]),
                fstype,
                super_options,
                major_minor: left[2].to_string(),
                source,
                options: left.get(5).map(|o| o.split(',').map(str::to_string).collect()).unwrap_or_default(),
            })
        })
        .collect()
}

/// mountinfo escapes space, tab, newline and backslash as `\ooo` octal.
fn unescape_mount(s: &str) -> String {
    if !s.contains('\\') {
        return s.to_string();
    }
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 3 < bytes.len() && bytes[i + 1..i + 4].iter().all(|b| (b'0'..=b'7').contains(b)) {
            let v = (bytes[i + 1] - b'0') as u32 * 64 + (bytes[i + 2] - b'0') as u32 * 8 + (bytes[i + 3] - b'0') as u32;
            if let Ok(b) = u8::try_from(v) {
                out.push(b);
                i += 4;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// cgroup v1 reports "no limit" as a huge page-aligned number (e.g. 9223372036854771712).
const V1_UNLIMITED_THRESHOLD: u64 = 1 << 62;

/// A cgroup memory limit file: v2 `memory.max` (`max` or bytes) or v1
/// `memory.limit_in_bytes` (bytes, huge = unlimited). `None` = no limit or unreadable.
pub(crate) fn parse_memory_limit(s: &str) -> Option<u64> {
    let v = s.trim();
    if v == "max" {
        return None;
    }
    v.parse::<u64>().ok().filter(|&b| b < V1_UNLIMITED_THRESHOLD)
}

/// A plain unsigned counter file (`memory.current`, `memory.peak`, `cpuacct.usage`, ...).
pub(crate) fn parse_u64(s: &str) -> Option<u64> {
    s.trim().parse().ok()
}

/// cgroup v2 `cpu.max` (`$MAX $PERIOD`, `$MAX` may be `max`) → quota in cores.
pub(crate) fn parse_cpu_max(s: &str) -> Option<f32> {
    let mut it = s.split_whitespace();
    let quota = it.next()?;
    let period: u64 = it.next().unwrap_or("100000").parse().ok()?;
    if quota == "max" || period == 0 {
        return None;
    }
    let quota: u64 = quota.parse().ok()?;
    Some(quota as f32 / period as f32)
}

/// cgroup v1 `cpu.cfs_quota_us` + `cpu.cfs_period_us` → quota in cores (`-1` = none).
pub(crate) fn parse_cfs_quota(quota: &str, period: &str) -> Option<f32> {
    let q: i64 = quota.trim().parse().ok()?;
    let p: i64 = period.trim().parse().ok()?;
    if q <= 0 || p <= 0 {
        return None;
    }
    Some(q as f32 / p as f32)
}

/// Flat keyed files: `cpu.stat`, `memory.stat` (`key value` per line).
pub(crate) fn parse_flat_keyed(s: &str) -> BTreeMap<String, u64> {
    s.lines()
        .filter_map(|l| {
            let mut it = l.split_whitespace();
            Some((it.next()?.to_string(), it.next()?.parse().ok()?))
        })
        .collect()
}

/// Fields of `/proc/<pid>/status` used by the detector and the monitor.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct ProcStatus {
    pub rss_bytes: Option<u64>,
    pub rss_peak_bytes: Option<u64>,
    pub threads: Option<u32>,
    pub cpus_allowed_list: Option<String>,
}

pub(crate) fn parse_proc_status(s: &str) -> ProcStatus {
    let mut st = ProcStatus::default();
    for line in s.lines() {
        let Some((key, rest)) = line.split_once(':') else { continue };
        let rest = rest.trim();
        let kb = || rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()).map(|v| v * KIB);
        match key {
            "VmRSS" => st.rss_bytes = kb(),
            "VmHWM" => st.rss_peak_bytes = kb(),
            "Threads" => st.threads = rest.parse().ok(),
            "Cpus_allowed_list" => st.cpus_allowed_list = Some(rest.to_string()),
            _ => {}
        }
    }
    st
}

/// `/proc/<pid>/stat` → (utime, stime) in clock ticks. The command name (field 2) may
/// contain spaces and parentheses, so fields are counted after the *last* `)`.
pub(crate) fn parse_proc_stat_ticks(s: &str) -> Option<(u64, u64)> {
    let after = &s[s.rfind(')')? + 1..];
    // After the comm: field 3 (state) is index 0, utime (field 14) is index 11.
    let fields: Vec<&str> = after.split_whitespace().collect();
    Some((fields.get(11)?.parse().ok()?, fields.get(12)?.parse().ok()?))
}

/// What the detector needs from `/proc/cpuinfo`.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct CpuInfoText {
    pub model_name: Option<String>,
    /// Raw `flags` (x86) or `Features` (ARM) of the first processor.
    pub flags: Vec<String>,
    /// Number of `processor` entries.
    pub processors: u32,
    /// x86 `vendor_id` (`GenuineIntel`, `AuthenticAMD`, ...).
    pub vendor_id: Option<String>,
    /// ARM `CPU implementer` (`0x41` = Arm Ltd, ...).
    pub implementer: Option<String>,
    /// `cpu MHz` of the first processor: the *current* clock (under a hypervisor often
    /// the nominal TSC frequency).
    pub cpu_mhz: Option<f64>,
    /// RISC-V `isa` string (`rv64imafdcv_zicsr...`).
    pub isa: Option<String>,
    /// Distinct `physical id` values (x86 sockets); 0 when the field is absent.
    pub sockets: u32,
}

pub(crate) fn parse_cpuinfo(s: &str) -> CpuInfoText {
    let mut out = CpuInfoText::default();
    let (mut model, mut hardware, mut board, mut arm_part) = (None, None, None, (None, None));
    let mut sockets = std::collections::BTreeSet::new();
    for line in s.lines() {
        let Some((key, value)) = line.split_once(':') else { continue };
        let (key, value) = (key.trim(), value.trim());
        match key {
            "processor" => out.processors += 1,
            "vendor_id" if out.vendor_id.is_none() && !value.is_empty() => out.vendor_id = Some(value.to_string()),
            "cpu MHz" if out.cpu_mhz.is_none() => {
                out.cpu_mhz = value.parse::<f64>().ok().filter(|v| v.is_finite() && *v > 0.0)
            }
            "isa" if out.isa.is_none() && !value.is_empty() => out.isa = Some(value.to_string()),
            "physical id" => {
                // Bounded by the number of lines; a socket id is a small integer.
                if let Ok(id) = value.parse::<u32>() {
                    sockets.insert(id);
                }
            }
            "model name" | "cpu model" | "uarch" if model.is_none() && !value.is_empty() => {
                model = Some(value.to_string())
            }
            "Hardware" if hardware.is_none() => hardware = Some(value.to_string()),
            "Model" if board.is_none() => board = Some(value.to_string()),
            "CPU implementer" if arm_part.0.is_none() => arm_part.0 = Some(value.to_string()),
            "CPU part" if arm_part.1.is_none() => arm_part.1 = Some(value.to_string()),
            "flags" | "Features" if out.flags.is_empty() => {
                out.flags = value.split_whitespace().map(str::to_string).collect()
            }
            _ => {}
        }
    }
    out.implementer = arm_part.0.clone();
    out.sockets = sockets.len() as u32;
    out.model_name = model.or(hardware).or(board).or(match arm_part {
        (Some(i), Some(p)) => Some(format!("ARM implementer {i} part {p}")),
        _ => None,
    });
    out
}

/// RISC-V `isa` string → `rvv` when the vector extension is present: single-letter `v`
/// in the base part (`rv64imafdcv`) or a `zve*`/`v` multi-letter extension.
pub(crate) fn riscv_has_vector(isa: &str) -> bool {
    let isa = isa.trim().to_ascii_lowercase();
    let Some(rest) = isa.strip_prefix("rv64").or_else(|| isa.strip_prefix("rv32")) else { return false };
    let mut parts = rest.split('_');
    let base = parts.next().unwrap_or("");
    base.contains('v') || parts.any(|p| p == "v" || p.starts_with("zve"))
}

/// SIMD features relevant to runtime variant selection, in Linux `/proc/cpuinfo` naming.
/// x86 names are kept as the kernel spells them; ARM names are mapped to the names used
/// by llama.cpp and Rust's `is_aarch64_feature_detected!` (`asimd` → `neon`, ...).
pub(crate) fn simd_features(raw: &[String]) -> Vec<String> {
    const X86: &[&str] = &[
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
    ];
    const ARM: &[(&str, &str)] = &[
        ("asimd", "neon"),
        ("asimdhp", "fp16"),
        ("asimddp", "dotprod"),
        ("i8mm", "i8mm"),
        ("bf16", "bf16"),
        ("sve", "sve"),
        ("sve2", "sve2"),
        ("sme", "sme"),
    ];
    let has = |f: &str| raw.iter().any(|r| r == f);
    let mut out: Vec<String> = X86.iter().filter(|f| has(f)).map(|f| f.to_string()).collect();
    out.extend(ARM.iter().filter(|(raw, _)| has(raw)).map(|(_, name)| name.to_string()));
    out
}

/// `/etc/os-release` → `PRETTY_NAME` (falls back to `NAME VERSION_ID`).
pub(crate) fn parse_os_release(s: &str) -> Option<String> {
    let mut name = None;
    let mut version = None;
    for line in s.lines() {
        let Some((k, v)) = line.split_once('=') else { continue };
        let v = v.trim().trim_matches('"').trim_matches('\'').to_string();
        match k.trim() {
            "PRETTY_NAME" if !v.is_empty() => return Some(v),
            "NAME" => name = Some(v),
            "VERSION_ID" => version = Some(v),
            _ => {}
        }
    }
    match (name, version) {
        (Some(n), Some(v)) => Some(format!("{n} {v}")),
        (n, _) => n,
    }
}

/// macOS `vm_stat` → available bytes ≈ (free + inactive + speculative) pages × page size.
/// This mirrors what Activity Monitor treats as reclaimable without swapping.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn parse_vm_stat(s: &str) -> Option<u64> {
    let page_size: u64 = s.lines().next()?.split("page size of ").nth(1)?.split_whitespace().next()?.parse().ok()?;
    let mut pages = 0u64;
    let mut seen = false;
    for line in s.lines().skip(1) {
        let Some((key, value)) = line.split_once(':') else { continue };
        if matches!(key.trim(), "Pages free" | "Pages inactive" | "Pages speculative") {
            pages += value.trim().trim_end_matches('.').parse::<u64>().ok()?;
            seen = true;
        }
    }
    seen.then_some(pages * page_size)
}

/// macOS `sysctl -n vm.loadavg` → `{ 1.23 1.10 0.98 }`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn parse_sysctl_loadavg(s: &str) -> Option<f32> {
    s.trim().trim_start_matches('{').split_whitespace().next()?.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_lists() {
        assert_eq!(parse_cpu_list("0-3").unwrap(), vec![0, 1, 2, 3]);
        assert_eq!(parse_cpu_list("0,2\n").unwrap(), vec![0, 2]);
        assert_eq!(parse_cpu_list("8,0-1,10-11").unwrap(), vec![0, 1, 8, 10, 11]);
        assert_eq!(parse_cpu_list("").unwrap(), Vec::<u32>::new());
        assert!(parse_cpu_list("3-1").is_none());
        assert!(parse_cpu_list("a").is_none());
        assert!(parse_cpu_list("0-4294967295").is_none());
    }

    #[test]
    fn meminfo_and_loadavg() {
        let m = parse_meminfo("MemTotal:       12251696 kB\nMemFree:  318056 kB\nMemAvailable:    8247404 kB\n");
        assert_eq!(m.total_bytes, Some(12251696 * 1024));
        assert_eq!(m.available_bytes, Some(8247404 * 1024));
        assert_eq!(parse_meminfo("garbage"), MemInfo::default());
        assert_eq!(parse_loadavg("0.40 0.58 0.46 1/683 490542\n"), Some(0.40));
        assert_eq!(parse_loadavg(""), None);
    }

    #[test]
    fn proc_cgroup_v2_v1_and_hybrid() {
        let v2 = parse_proc_cgroup("0::/user.slice/user-1000.slice/session-3.scope\n");
        assert_eq!(
            v2,
            vec![CgroupLine {
                hierarchy: 0,
                controllers: vec![],
                path: "/user.slice/user-1000.slice/session-3.scope".into()
            }]
        );
        let v1 =
            parse_proc_cgroup("12:memory:/docker/abc\n4:cpu,cpuacct:/docker/abc\n1:name=systemd:/docker/abc\n0::/\n");
        assert_eq!(v1.len(), 4);
        assert_eq!(v1[1].controllers, vec!["cpu", "cpuacct"]);
        assert_eq!(v1[0].path, "/docker/abc");
        // Paths may contain ':'.
        assert_eq!(parse_proc_cgroup("0::/a:b")[0].path, "/a:b");
    }

    #[test]
    fn mountinfo_lines() {
        let s = "125 116 0:25 / /sys/fs/cgroup rw,nosuid,nodev,noexec,relatime shared:23 - cgroup2 cgroup2 rw,nsdelegate\n\
                 30 25 0:26 /docker/abc /sys/fs/cgroup/memory ro,nosuid - cgroup cgroup rw,memory\n\
                 40 25 0:27 / /mnt/with\\040space rw - ext4 /dev/sda1 rw\n\
                 broken line\n";
        let m = parse_mountinfo(s);
        assert_eq!(m.len(), 3);
        assert_eq!(m[0].fstype, "cgroup2");
        assert_eq!(m[0].mount_point, "/sys/fs/cgroup");
        assert_eq!(m[1].root, "/docker/abc");
        assert!(m[1].super_options.iter().any(|o| o == "memory"));
        assert_eq!(m[2].mount_point, "/mnt/with space");
        assert_eq!((m[2].major_minor.as_str(), m[2].source.as_str()), ("0:27", "/dev/sda1"));
        assert_eq!(m[1].options, vec!["ro", "nosuid"]);
    }

    #[test]
    fn cgroup_limits() {
        assert_eq!(parse_memory_limit("max\n"), None);
        assert_eq!(parse_memory_limit("2147483648\n"), Some(2 * 1024 * 1024 * 1024));
        assert_eq!(parse_memory_limit("9223372036854771712"), None, "v1 unlimited");
        assert_eq!(parse_cpu_max("max 100000\n"), None);
        assert_eq!(parse_cpu_max("200000 100000\n"), Some(2.0));
        assert_eq!(parse_cpu_max("50000 100000"), Some(0.5));
        assert_eq!(parse_cfs_quota("-1", "100000"), None);
        assert_eq!(parse_cfs_quota("150000\n", "100000\n"), Some(1.5));
        let stat = parse_flat_keyed("usage_usec 16056890675\nuser_usec 12997448248\nsystem_usec 3059442426\n");
        assert_eq!(stat["usage_usec"], 16056890675);
    }

    #[test]
    fn proc_status_and_stat() {
        let st = parse_proc_status(
            "Name:\tjafari-nano\nVmHWM:\t    5120 kB\nVmRSS:\t    4096 kB\nThreads:\t3\nCpus_allowed:\t3\nCpus_allowed_list:\t0-1\n",
        );
        assert_eq!(st.rss_bytes, Some(4096 * 1024));
        assert_eq!(st.rss_peak_bytes, Some(5120 * 1024));
        assert_eq!(st.threads, Some(3));
        assert_eq!(st.cpus_allowed_list.as_deref(), Some("0-1"));
        // comm with spaces and ')' must not shift the fields.
        let stat = "4242 (we ird) name)) S 1 4242 4242 0 -1 4194304 100 0 0 0 250 75 0 0 20 0 1 0 1000 1000 100";
        assert_eq!(parse_proc_stat_ticks(stat), Some((250, 75)));
        assert_eq!(parse_proc_stat_ticks("garbage"), None);
    }

    #[test]
    fn cpuinfo_x86() {
        let s = "processor\t: 0\nvendor_id\t: GenuineIntel\nmodel name\t: 12th Gen Intel(R) Core(TM) i5-12400\n\
                 flags\t\t: fpu sse sse2 ssse3 fma sse4_1 sse4_2 avx f16c bmi1 avx2 bmi2 avx_vnni\n\n\
                 processor\t: 1\nmodel name\t: 12th Gen Intel(R) Core(TM) i5-12400\nflags\t\t: fpu\n";
        let c = parse_cpuinfo(s);
        assert_eq!(c.processors, 2);
        assert_eq!(c.model_name.as_deref(), Some("12th Gen Intel(R) Core(TM) i5-12400"));
        assert_eq!(simd_features(&c.flags), vec!["sse4_2", "avx", "avx2", "fma", "f16c", "bmi2", "avx_vnni"]);
    }

    #[test]
    fn cpuinfo_aarch64() {
        let s = "processor\t: 0\nBogoMIPS\t: 108.00\nFeatures\t: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm lrcpc dcpop asimddp\n\
                 CPU implementer\t: 0x41\nCPU part\t: 0xd0b\n\nprocessor\t: 1\n\nModel\t\t: Raspberry Pi 5 Model B Rev 1.0\n";
        let c = parse_cpuinfo(s);
        assert_eq!(c.processors, 2);
        assert_eq!(c.model_name.as_deref(), Some("Raspberry Pi 5 Model B Rev 1.0"));
        assert_eq!(simd_features(&c.flags), vec!["neon", "fp16", "dotprod"]);
        let bare = parse_cpuinfo("processor : 0\nCPU implementer : 0x41\nCPU part : 0xd08\n");
        assert_eq!(bare.model_name.as_deref(), Some("ARM implementer 0x41 part 0xd08"));
    }

    #[test]
    fn os_release() {
        assert_eq!(
            parse_os_release("NAME=\"Ubuntu\"\nPRETTY_NAME=\"Ubuntu 24.04.1 LTS\"\n").as_deref(),
            Some("Ubuntu 24.04.1 LTS")
        );
        assert_eq!(parse_os_release("NAME=Alpine\nVERSION_ID=3.20\n").as_deref(), Some("Alpine 3.20"));
        assert_eq!(parse_os_release(""), None);
    }

    #[test]
    fn macos_outputs() {
        let vm = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:                               10000.\n\
                  Pages active:                            200000.\nPages inactive:                           5000.\n\
                  Pages speculative:                         1000.\nPages wired down:                         90000.\n";
        assert_eq!(parse_vm_stat(vm), Some(16000 * 16384));
        assert_eq!(parse_vm_stat("nonsense"), None);
        assert_eq!(parse_sysctl_loadavg("{ 1.23 1.10 0.98 }\n"), Some(1.23));
    }
}

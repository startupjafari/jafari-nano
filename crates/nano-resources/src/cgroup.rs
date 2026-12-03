//! cgroup v2 / v1 resolution and limit reading (Linux).
//!
//! Resolution: `/proc/<pid>/cgroup` gives the cgroup path, `/proc/self/mountinfo` gives
//! where (and from which root) the hierarchy is mounted in this mount namespace. Limits
//! are the minimum over the path from the leaf up to the mount point, because a parent
//! (a systemd slice, a Kubernetes pod) can be stricter than the leaf.
//!
//! If any v1 `memory`/`cpu` controller is mounted (v1 or hybrid layout), the v1 files
//! are used: in a hybrid layout the controllers are attached to v1, not to the unified
//! hierarchy.

use crate::CgroupInfo;
use crate::fs::{SysRoot, read_capped};
use crate::parse::{
    CgroupLine, Mount, parse_cfs_quota, parse_cpu_max, parse_flat_keyed, parse_memory_limit, parse_mountinfo,
    parse_proc_cgroup, parse_u64,
};
use std::path::{Component, Path, PathBuf};

/// One controller's view: the leaf directory and the mount point it lives under.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Level {
    leaf: PathBuf,
    mount: PathBuf,
    /// False when the process's cgroup directory was not found and `leaf` fell back to
    /// the mount root.
    visible: bool,
}

impl Level {
    /// Directories from the leaf up to (and including) the mount point.
    fn chain(&self) -> Vec<&Path> {
        let mut dirs = Vec::new();
        let mut cur = self.leaf.as_path();
        loop {
            dirs.push(cur);
            if cur == self.mount {
                break;
            }
            match cur.parent() {
                Some(p) if p.starts_with(&self.mount) => cur = p,
                _ => break,
            }
        }
        dirs
    }

    fn read(&self, file: &str) -> Option<String> {
        read_capped(&self.leaf.join(file))
    }
}

/// Resolved cgroup directories of one process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CgroupDirs {
    pub version: u8,
    /// The cgroup path as the kernel reports it in `/proc/<pid>/cgroup`.
    pub path: String,
    pub memory: Option<Level>,
    pub cpu: Option<Level>,
    /// v1 `cpuacct` leaf (CPU usage counter); v2 keeps usage in `cpu.stat`.
    pub cpuacct: Option<Level>,
}

/// Resolve the cgroup of `pid` (`"self"` or a number). `None` if cgroups are not
/// mounted or the files are unreadable; reasons go to `notes`.
pub(crate) fn resolve(root: &SysRoot, pid: &str, notes: &mut Vec<String>) -> Option<CgroupDirs> {
    let Some(mountinfo) = root.read("/proc/self/mountinfo") else {
        notes.push("cgroup: /proc/self/mountinfo is not readable".into());
        return None;
    };
    let Some(cgroup) = root.read(&format!("/proc/{pid}/cgroup")) else {
        notes.push(format!("cgroup: /proc/{pid}/cgroup is not readable"));
        return None;
    };
    let mounts = parse_mountinfo(&mountinfo);
    let lines = parse_proc_cgroup(&cgroup);

    let v1 = |controller: &str| -> Option<(Level, String)> {
        let mount = mounts.iter().find(|m| m.fstype == "cgroup" && m.super_options.iter().any(|o| o == controller))?;
        let line = lines.iter().find(|l| l.controllers.iter().any(|c| c == controller))?;
        Some((level_for(root, mount, &line.path), line.path.clone()))
    };
    let (v1_mem, v1_cpu) = (v1("memory"), v1("cpu"));
    if v1_mem.is_some() || v1_cpu.is_some() {
        let path = v1_mem.as_ref().or(v1_cpu.as_ref()).map(|(_, p)| p.clone()).unwrap_or_default();
        let dirs = CgroupDirs {
            version: 1,
            path,
            memory: v1_mem.map(|(l, _)| l),
            cpu: v1_cpu.map(|(l, _)| l),
            cpuacct: v1("cpuacct").map(|(l, _)| l),
        };
        check_visible(&dirs, notes);
        return Some(dirs);
    }

    let Some(mount) = mounts.iter().find(|m| m.fstype == "cgroup2") else {
        notes.push("cgroup: no cgroup2 or cgroup v1 memory/cpu mount found".into());
        return None;
    };
    let Some(line) = lines.iter().find(|l: &&CgroupLine| l.hierarchy == 0 && l.controllers.is_empty()) else {
        notes.push("cgroup: no unified (0::) entry in /proc/<pid>/cgroup".into());
        return None;
    };
    let level = level_for(root, mount, &line.path);
    let dirs = CgroupDirs {
        version: 2,
        path: line.path.clone(),
        memory: Some(level.clone()),
        cpu: Some(level),
        cpuacct: None,
    };
    check_visible(&dirs, notes);
    Some(dirs)
}

/// Map a cgroup path to a directory under the mount. Falls back to the mount root when
/// the path is not visible (reported later by [`check_visible`]).
fn level_for(root: &SysRoot, mount: &Mount, cgroup_path: &str) -> Level {
    let mount_dir = root.path(&mount.mount_point);
    let rel = if mount.root == "/" {
        Some(cgroup_path)
    } else {
        // Strip the mount root on a component boundary (`/docker/abc` must not match
        // `/docker/abcdef`).
        cgroup_path.strip_prefix(mount.root.as_str()).filter(|r| r.is_empty() || r.starts_with('/'))
    };
    let leaf = rel
        .map(|r| r.trim_start_matches('/'))
        // Kernel paths never contain `..`; refuse to leave the mount if one does.
        .filter(|r| Path::new(r).components().all(|c| matches!(c, Component::Normal(_))))
        .map(|r| mount_dir.join(r))
        .filter(|p| p.is_dir());
    match leaf {
        Some(leaf) => Level { leaf, mount: mount_dir, visible: true },
        None => Level { leaf: mount_dir.clone(), mount: mount_dir, visible: false },
    }
}

fn check_visible(dirs: &CgroupDirs, notes: &mut Vec<String>) {
    for level in [&dirs.memory, &dirs.cpu].into_iter().flatten() {
        if !level.visible {
            notes.push(format!(
                "cgroup: path {} is not visible under {}; reading limits at the mount root",
                dirs.path,
                level.mount.display()
            ));
            break;
        }
    }
}

/// Minimum of a per-directory value over the hierarchy (stricter parent wins).
fn min_over<T: PartialOrd + Copy>(level: &Level, read: impl Fn(&Path) -> Option<T>) -> Option<T> {
    level.chain().into_iter().filter_map(read).fold(None, |acc, v| match acc {
        Some(a) if a <= v => Some(a),
        _ => Some(v),
    })
}

/// Read limits and counters for the resolved cgroup.
pub(crate) fn read_info(dirs: &CgroupDirs) -> CgroupInfo {
    let mut info = CgroupInfo { version: dirs.version, path: dirs.path.clone(), ..CgroupInfo::default() };
    let (current, peak, usage) = counters(dirs);
    info.memory_current_bytes = current;
    info.memory_peak_bytes = peak;
    info.cpu_usage_usec = usage;
    if dirs.version == 2 {
        if let Some(mem) = &dirs.memory {
            info.memory_max_bytes =
                min_over(mem, |d| read_capped(&d.join("memory.max")).and_then(|s| parse_memory_limit(&s)));
            info.cpuset_cpus_effective =
                mem.read("cpuset.cpus.effective").map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
        }
        if let Some(cpu) = &dirs.cpu {
            info.cpu_quota_cores = min_over(cpu, |d| read_capped(&d.join("cpu.max")).and_then(|s| parse_cpu_max(&s)));
        }
    } else {
        if let Some(mem) = &dirs.memory {
            info.memory_max_bytes =
                min_over(mem, |d| read_capped(&d.join("memory.limit_in_bytes")).and_then(|s| parse_memory_limit(&s)));
        }
        if let Some(cpu) = &dirs.cpu {
            info.cpu_quota_cores = min_over(cpu, |d| {
                let q = read_capped(&d.join("cpu.cfs_quota_us"))?;
                let p = read_capped(&d.join("cpu.cfs_period_us"))?;
                parse_cfs_quota(&q, &p)
            });
        }
    }
    info
}

/// Cheap counters for the live monitor: (memory current, memory peak, CPU usage µs).
pub(crate) fn counters(dirs: &CgroupDirs) -> (Option<u64>, Option<u64>, Option<u64>) {
    let mem = dirs.memory.as_ref();
    if dirs.version == 2 {
        let usage = dirs
            .cpu
            .as_ref()
            .and_then(|c| c.read("cpu.stat"))
            .and_then(|s| parse_flat_keyed(&s).get("usage_usec").copied());
        (
            mem.and_then(|m| m.read("memory.current")).and_then(|s| parse_u64(&s)),
            mem.and_then(|m| m.read("memory.peak")).and_then(|s| parse_u64(&s)),
            usage,
        )
    } else {
        (
            mem.and_then(|m| m.read("memory.usage_in_bytes")).and_then(|s| parse_u64(&s)),
            mem.and_then(|m| m.read("memory.max_usage_in_bytes")).and_then(|s| parse_u64(&s)),
            dirs.cpuacct.as_ref().and_then(|c| c.read("cpuacct.usage")).and_then(|s| parse_u64(&s)).map(|ns| ns / 1000),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn write(root: &Path, rel: &str, content: &str) {
        let p = root.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, content).unwrap();
    }

    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn v2_in_container_namespace() {
        // Docker with a private cgroup namespace: `0::/`, limits at the mount root.
        let t = tempfile::tempdir().unwrap();
        let r = t.path();
        write(r, "proc/self/mountinfo", "1 0 0:25 / /sys/fs/cgroup ro,nosuid - cgroup2 cgroup rw\n");
        write(r, "proc/self/cgroup", "0::/\n");
        write(r, "sys/fs/cgroup/memory.max", "2147483648\n");
        write(r, "sys/fs/cgroup/memory.current", "4194304\n");
        write(r, "sys/fs/cgroup/memory.peak", "8388608\n");
        write(r, "sys/fs/cgroup/cpu.max", "max 100000\n");
        write(r, "sys/fs/cgroup/cpu.stat", "usage_usec 1500\nuser_usec 1000\n");
        write(r, "sys/fs/cgroup/cpuset.cpus.effective", "0-1\n");
        let mut notes = Vec::new();
        let dirs = resolve(&SysRoot::at(r), "self", &mut notes).unwrap();
        assert!(notes.is_empty(), "{notes:?}");
        let info = read_info(&dirs);
        assert_eq!(info.version, 2);
        assert_eq!(info.memory_max_bytes, Some(2 * GIB));
        assert_eq!(info.memory_current_bytes, Some(4194304));
        assert_eq!(info.memory_peak_bytes, Some(8388608));
        assert_eq!(info.cpu_quota_cores, None);
        assert_eq!(info.cpu_usage_usec, Some(1500));
        assert_eq!(info.cpuset_cpus_effective.as_deref(), Some("0-1"));
    }

    #[test]
    fn v2_parent_limit_is_stricter() {
        let t = tempfile::tempdir().unwrap();
        let r = t.path();
        write(r, "proc/self/mountinfo", "1 0 0:25 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw,nsdelegate\n");
        write(r, "proc/self/cgroup", "0::/system.slice/app.service\n");
        write(r, "sys/fs/cgroup/system.slice/memory.max", "1073741824\n");
        write(r, "sys/fs/cgroup/system.slice/cpu.max", "150000 100000\n");
        write(r, "sys/fs/cgroup/system.slice/app.service/memory.max", "max\n");
        write(r, "sys/fs/cgroup/system.slice/app.service/cpu.max", "300000 100000\n");
        write(r, "sys/fs/cgroup/system.slice/app.service/memory.current", "100\n");
        let mut notes = Vec::new();
        let info = read_info(&resolve(&SysRoot::at(r), "self", &mut notes).unwrap());
        assert_eq!(info.path, "/system.slice/app.service");
        assert_eq!(info.memory_max_bytes, Some(GIB));
        assert_eq!(info.cpu_quota_cores, Some(1.5));
        assert_eq!(info.memory_current_bytes, Some(100));
        assert_eq!(info.memory_peak_bytes, None, "memory.peak needs kernel >= 5.19");
    }

    #[test]
    fn v2_invisible_path_falls_back_to_mount_root() {
        let t = tempfile::tempdir().unwrap();
        let r = t.path();
        write(r, "proc/self/mountinfo", "1 0 0:25 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n");
        write(r, "proc/self/cgroup", "0::/../../etc\n");
        write(r, "sys/fs/cgroup/memory.max", "536870912\n");
        let mut notes = Vec::new();
        let info = read_info(&resolve(&SysRoot::at(r), "self", &mut notes).unwrap());
        assert_eq!(info.memory_max_bytes, Some(512 * 1024 * 1024));
        assert_eq!(notes.len(), 1, "{notes:?}");
    }

    #[test]
    fn v1_hybrid_uses_v1_controllers() {
        let t = tempfile::tempdir().unwrap();
        let r = t.path();
        write(
            r,
            "proc/self/mountinfo",
            "30 25 0:26 /docker/abc /sys/fs/cgroup/memory ro - cgroup cgroup rw,memory\n\
             31 25 0:27 /docker/abc /sys/fs/cgroup/cpu,cpuacct ro - cgroup cgroup rw,cpu,cpuacct\n\
             32 25 0:28 / /sys/fs/cgroup/unified rw - cgroup2 cgroup2 rw\n",
        );
        write(r, "proc/self/cgroup", "12:memory:/docker/abc\n4:cpu,cpuacct:/docker/abc\n0::/docker/abc\n");
        write(r, "sys/fs/cgroup/memory/memory.limit_in_bytes", "2147483648\n");
        write(r, "sys/fs/cgroup/memory/memory.usage_in_bytes", "1000\n");
        write(r, "sys/fs/cgroup/memory/memory.max_usage_in_bytes", "2000\n");
        write(r, "sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us", "100000\n");
        write(r, "sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us", "100000\n");
        write(r, "sys/fs/cgroup/cpu,cpuacct/cpuacct.usage", "5000000\n");
        let mut notes = Vec::new();
        let info = read_info(&resolve(&SysRoot::at(r), "self", &mut notes).unwrap());
        assert!(notes.is_empty(), "{notes:?}");
        assert_eq!(info.version, 1);
        assert_eq!(info.path, "/docker/abc");
        assert_eq!(info.memory_max_bytes, Some(2 * GIB));
        assert_eq!(info.memory_current_bytes, Some(1000));
        assert_eq!(info.memory_peak_bytes, Some(2000));
        assert_eq!(info.cpu_quota_cores, Some(1.0));
        assert_eq!(info.cpu_usage_usec, Some(5000));
    }

    #[test]
    fn v1_unlimited_is_none() {
        let t = tempfile::tempdir().unwrap();
        let r = t.path();
        write(r, "proc/self/mountinfo", "30 25 0:26 / /sys/fs/cgroup/memory rw - cgroup cgroup rw,memory\n");
        write(r, "proc/self/cgroup", "5:memory:/user.slice\n");
        write(r, "sys/fs/cgroup/memory/user.slice/memory.limit_in_bytes", "9223372036854771712\n");
        let mut notes = Vec::new();
        let info = read_info(&resolve(&SysRoot::at(r), "self", &mut notes).unwrap());
        assert_eq!(info.memory_max_bytes, None);
        assert_eq!(info.cpu_quota_cores, None);
    }

    #[test]
    fn no_cgroup_mounts() {
        let t = tempfile::tempdir().unwrap();
        let r = t.path();
        write(r, "proc/self/mountinfo", "40 25 0:27 / / rw - ext4 /dev/sda1 rw\n");
        write(r, "proc/self/cgroup", "0::/\n");
        let mut notes = Vec::new();
        assert!(resolve(&SysRoot::at(r), "self", &mut notes).is_none());
        assert_eq!(notes.len(), 1);
    }
}

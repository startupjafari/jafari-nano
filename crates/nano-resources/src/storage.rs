//! Storage: mounted volumes (free/total space, device type, filesystem) and an optional
//! short sequential write/read test on a user-chosen directory.
//!
//! Why: weights are memory-mapped from disk. When a model does not fit in RAM, every
//! token re-reads part of the weights from the volume, so its type (NVMe vs HDD vs a
//! network share) decides whether "offload" is usable at all.
//!
//! Device type on Linux comes from sysfs (`/sys/dev/block/MAJ:MIN`): `nvme*` → NVMe,
//! `queue/rotational` 0/1 → SSD/HDD, device-mapper/RAID → the first underlying device.
//! Virtual disks (WSL2, Hyper-V, QEMU, VirtualBox, VMware, virtio, Xen) are reported as
//! `virtual`: their rotational flag describes the emulation, not the host's drive.
//! Network and host-share filesystems (NFS, SMB/CIFS, 9p — including WSL `drvfs` —,
//! sshfs, ...) are `network`.

#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

use nano_core::{NanoError, NanoResult};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const MIB: u64 = 1024 * 1024;
/// Volumes reported at most (a container host can have thousands of overlay mounts).
const MAX_VOLUMES: usize = 256;
/// `statvfs` on a dead network mount can block forever; it runs on a helper thread.
const SPACE_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StorageKind {
    Nvme,
    Ssd,
    Hdd,
    /// Network or host-share filesystem.
    Network,
    /// Virtual disk or file-backed device; the host's media is unknown.
    Virtual,
    /// RAM-backed (zram, brd).
    Memory,
    Unknown,
}

impl StorageKind {
    /// Typical sustained sequential read, bytes/s — an **assumption** used only when the
    /// volume was not measured. Conservative ends of common ranges: PCIe 3 NVMe 2 GB/s,
    /// SATA SSD 450 MB/s, 7200 rpm HDD 120 MB/s, 1 GbE share 100 MB/s.
    pub fn assumed_read_bytes_per_s(self) -> f64 {
        match self {
            StorageKind::Nvme => 2.0e9,
            StorageKind::Ssd | StorageKind::Virtual | StorageKind::Unknown => 0.45e9,
            StorageKind::Hdd => 0.12e9,
            StorageKind::Network => 0.10e9,
            StorageKind::Memory => 5.0e9,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Volume {
    pub mount_point: String,
    /// `/dev/nvme0n1p2`, `server:/export`, `C:\`, ...
    pub source: String,
    pub fs_type: String,
    pub kind: StorageKind,
    /// Block device the kind was derived from (`nvme0n1`, `sda`, `dm-0 → sdb`).
    pub device: Option<String>,
    pub model: Option<String>,
    pub rotational: Option<bool>,
    pub removable: Option<bool>,
    pub read_only: bool,
    pub total_bytes: Option<u64>,
    /// Space available to an unprivileged user (`f_bavail`).
    pub free_bytes: Option<u64>,
    pub note: Option<String>,
}

/// The volume holding `path`: longest mount-point prefix (component-wise).
pub fn volume_for_path<'a>(volumes: &'a [Volume], path: &Path) -> Option<&'a Volume> {
    volumes.iter().filter(|v| path.starts_with(&v.mount_point)).max_by_key(|v| v.mount_point.len())
}

/// Filesystems that never hold model files (kernel interfaces, RAM-only, images).
const PSEUDO_FS: &[&str] = &[
    "proc",
    "sysfs",
    "cgroup",
    "cgroup2",
    "devtmpfs",
    "devpts",
    "tmpfs",
    "ramfs",
    "mqueue",
    "hugetlbfs",
    "debugfs",
    "tracefs",
    "fusectl",
    "configfs",
    "binfmt_misc",
    "nsfs",
    "securityfs",
    "pstore",
    "bpf",
    "autofs",
    "rootfs",
    "efivarfs",
    "selinuxfs",
    "squashfs",
    "rpc_pipefs",
    "nfsd",
    "fuse.portal",
    "fuse.gvfsd-fuse",
    "fuse.lxcfs",
];
/// Mount points that belong to the OS / WSL plumbing.
const SKIP_PREFIXES: &[&str] =
    &["/proc", "/sys", "/dev", "/run", "/snap", "/usr/lib/wsl", "/mnt/wslg", "/usr/lib/modules"];
const NETWORK_FS: &[&str] = &[
    "nfs",
    "nfs4",
    "cifs",
    "smb3",
    "smbfs",
    "ceph",
    "glusterfs",
    "afs",
    "9p",
    "davfs",
    "lustre",
    "beegfs",
    "gpfs",
    "orangefs",
    "drvfs",
    "fuse.sshfs",
    "fuse.rclone",
    "fuse.s3fs",
    "fuse.gcsfuse",
    "fuse.glusterfs",
    "fuse.cephfs",
    "afpfs",
    "webdav",
];

fn under(mount_point: &str, prefix: &str) -> bool {
    mount_point == prefix || mount_point.strip_prefix(prefix).is_some_and(|r| r.starts_with('/'))
}

/// Kind and note for a filesystem that is not backed by a local block device.
pub(crate) fn fs_kind(fs_type: &str, super_options: &[String]) -> Option<(StorageKind, Option<String>)> {
    let drvfs = fs_type == "drvfs" || (fs_type == "9p" && super_options.iter().any(|o| o.contains("aname=drvfs")));
    if drvfs {
        return Some((
            StorageKind::Network,
            Some(
                "Windows drive mounted into WSL (drvfs over 9p): much slower than the WSL ext4 disk; keep models on \
                 the Linux filesystem"
                    .into(),
            ),
        ));
    }
    if fs_type == "virtiofs" {
        return Some((StorageKind::Virtual, Some("host directory shared into the VM (virtiofs)".into())));
    }
    NETWORK_FS.contains(&fs_type).then_some((StorageKind::Network, None))
}

/// What sysfs says about one block device.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct BlockFacts {
    pub name: Option<String>,
    pub model: Option<String>,
    pub vendor: Option<String>,
    pub rotational: Option<bool>,
    pub removable: Option<bool>,
    /// `dm-0 (vg-srv) → sdb`.
    pub via: Option<String>,
}

pub(crate) fn classify_block(f: &BlockFacts) -> (StorageKind, Option<String>) {
    let name = f.name.as_deref().unwrap_or("");
    let model = f.model.as_deref().unwrap_or("").to_ascii_lowercase();
    let vendor = f.vendor.as_deref().unwrap_or("").trim().to_ascii_lowercase();
    if name.starts_with("zram") || name.starts_with("ram") || name.starts_with("pmem") {
        return (StorageKind::Memory, None);
    }
    if name.starts_with("loop") {
        return (StorageKind::Virtual, Some("loop device backed by a file".into()));
    }
    let virtual_markers = ["virtual disk", "qemu", "vbox", "vmware", "virtual", "msft"];
    if name.starts_with("vd")
        || name.starts_with("xvd")
        || virtual_markers.iter().any(|m| model.contains(m))
        || ["msft", "qemu", "vmware", "vbox", "red hat", "xen"].iter().any(|m| vendor.starts_with(m))
    {
        return (
            StorageKind::Virtual,
            Some("virtual disk: the rotational flag describes the emulation, the host drive is unknown".into()),
        );
    }
    if name.starts_with("nvme") {
        return (StorageKind::Nvme, None);
    }
    match f.rotational {
        Some(true) => (StorageKind::Hdd, None),
        Some(false) => (StorageKind::Ssd, None),
        None => (StorageKind::Unknown, None),
    }
}

/// Free/total bytes of a mounted filesystem, with a timeout (dead NFS servers hang).
#[cfg(unix)]
pub(crate) fn space_of(mount_point: &str) -> Option<(u64, u64)> {
    let mp = mount_point.to_string();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let r = rustix::fs::statvfs(mp.as_str()).ok().map(|s| {
            let unit = if s.f_frsize > 0 { s.f_frsize } else { s.f_bsize };
            (s.f_blocks.saturating_mul(unit), s.f_bavail.saturating_mul(unit))
        });
        let _ = tx.send(r);
    });
    rx.recv_timeout(SPACE_TIMEOUT).ok().flatten()
}

#[cfg(not(unix))]
pub(crate) fn space_of(_mount_point: &str) -> Option<(u64, u64)> {
    None
}

#[cfg(target_os = "linux")]
pub(crate) use linux::linux_volumes;

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use crate::fs::SysRoot;
    use crate::parse::parse_mountinfo;
    use std::collections::BTreeSet;

    /// Resolve `/sys/dev/block/MAJ:MIN` (or `/sys/class/block/NAME`) to the whole-disk
    /// directory: a partition's directory sits inside its disk's directory.
    fn disk_dir(root: &SysRoot, abs: &str) -> Option<PathBuf> {
        let dir = std::fs::canonicalize(root.path(abs)).ok()?;
        if dir.join("partition").exists() { dir.parent().map(Path::to_path_buf) } else { Some(dir) }
    }

    fn read_trim(p: &Path) -> Option<String> {
        crate::fs::read_capped(p).map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
    }

    pub(crate) fn block_facts(root: &SysRoot, major_minor: &str, source: &str) -> Option<BlockFacts> {
        let mut dir = disk_dir(root, &format!("/sys/dev/block/{major_minor}"))?;
        let dir_name =
            |d: &Path| d.file_name().and_then(|n| n.to_str()).map(str::to_string).filter(|n| !n.contains(':'));
        let mut chain = Vec::new();
        // device-mapper / md: follow the first underlying device (bounded depth).
        for _ in 0..4 {
            let slaves: Vec<String> = std::fs::read_dir(dir.join("slaves"))
                .map(|rd| rd.flatten().filter_map(|e| e.file_name().into_string().ok()).collect())
                .unwrap_or_default();
            let Some(first) = slaves.iter().min().cloned() else { break };
            let label = match read_trim(&dir.join("dm/name")) {
                Some(dm) => format!("{} ({dm})", dir_name(&dir).unwrap_or_default()),
                None => dir_name(&dir).unwrap_or_default(),
            };
            chain.push(label);
            match disk_dir(root, &format!("/sys/class/block/{first}")) {
                Some(next) => dir = next,
                None => {
                    chain.push(first);
                    break;
                }
            }
        }
        let name = dir_name(&dir)
            .or_else(|| source.strip_prefix("/dev/").map(|s| s.rsplit('/').next().unwrap_or(s).to_string()));
        let flag = |f: &str| read_trim(&dir.join(f)).and_then(|v| v.parse::<u8>().ok()).map(|v| v != 0);
        let via = (!chain.is_empty()).then(|| format!("{} → {}", chain.join(" → "), name.clone().unwrap_or_default()));
        Some(BlockFacts {
            model: read_trim(&dir.join("device/model")),
            vendor: read_trim(&dir.join("device/vendor")),
            rotational: flag("queue/rotational"),
            removable: flag("removable"),
            name,
            via,
        })
    }

    pub(crate) fn linux_volumes(
        root: &SysRoot,
        space: &dyn Fn(&str) -> Option<(u64, u64)>,
        notes: &mut Vec<String>,
    ) -> Vec<Volume> {
        let Some(text) = root.read("/proc/self/mountinfo") else {
            notes.push("storage: /proc/self/mountinfo is not readable".into());
            return Vec::new();
        };
        let mut mounts = parse_mountinfo(&text);
        // Prefer the mount of a filesystem's root, then the shortest path, as its representative.
        mounts.sort_by(|a, b| {
            (a.root != "/", a.mount_point.len(), &a.mount_point).cmp(&(
                b.root != "/",
                b.mount_point.len(),
                &b.mount_point,
            ))
        });
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        for m in mounts {
            if out.len() >= MAX_VOLUMES {
                notes.push(format!("storage: more than {MAX_VOLUMES} mounts; the rest is not listed"));
                break;
            }
            let fs = m.fstype.as_str();
            let skip_overlay = fs == "overlay" && m.mount_point != "/";
            if PSEUDO_FS.contains(&fs) || skip_overlay || SKIP_PREFIXES.iter().any(|p| under(&m.mount_point, p)) {
                continue;
            }
            let block = !m.major_minor.starts_with("0:");
            let key = if block { m.major_minor.clone() } else { format!("{fs}|{}", m.source) };
            if !seen.insert(key) {
                continue;
            }
            let (kind, facts, note) = if let Some((kind, note)) = fs_kind(fs, &m.super_options) {
                (kind, None, note)
            } else if block {
                match block_facts(root, &m.major_minor, &m.source) {
                    Some(f) => {
                        let (k, note) = classify_block(&f);
                        (k, Some(f), note)
                    }
                    None => (StorageKind::Unknown, None, Some("block device not found in sysfs".into())),
                }
            } else if fs == "overlay" {
                (StorageKind::Unknown, None, Some("container root (overlay): backing disk not visible".into()))
            } else {
                (StorageKind::Unknown, None, None)
            };
            let (total, free) = space(&m.mount_point).map_or((None, None), |(t, f)| (Some(t), Some(f)));
            out.push(Volume {
                mount_point: m.mount_point.clone(),
                source: m.source.clone(),
                fs_type: m.fstype.clone(),
                kind,
                device: facts.as_ref().and_then(|f| f.via.clone().or_else(|| f.name.clone())),
                model: facts.as_ref().and_then(|f| f.model.clone()),
                rotational: facts.as_ref().and_then(|f| f.rotational),
                removable: facts.as_ref().and_then(|f| f.removable),
                read_only: m.options.iter().any(|o| o == "ro"),
                total_bytes: total,
                free_bytes: free,
                note,
            });
        }
        out.sort_by(|a, b| a.mount_point.cmp(&b.mount_point));
        out
    }
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
/// One `mount` line on macOS: `/dev/disk3s1s1 on / (apfs, sealed, local, read-only, journaled)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MacMount {
    pub source: String,
    pub mount_point: String,
    pub fs_type: String,
    pub options: Vec<String>,
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn parse_macos_mount(s: &str) -> Vec<MacMount> {
    s.lines()
        .filter_map(|l| {
            let (source, rest) = l.split_once(" on ")?;
            let (mp, opts) = rest.rsplit_once(" (")?;
            let opts: Vec<String> = opts.trim_end_matches(')').split(',').map(|o| o.trim().to_string()).collect();
            Some(MacMount {
                source: source.to_string(),
                mount_point: mp.to_string(),
                fs_type: opts.first()?.clone(),
                options: opts[1..].to_vec(),
            })
        })
        .collect()
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
/// macOS mounts worth reporting: the root, the Data volume and anything under /Volumes
/// or elsewhere that is a real filesystem.
pub(crate) fn macos_keep(m: &MacMount) -> bool {
    !matches!(m.fs_type.as_str(), "devfs" | "autofs" | "nullfs")
        && !(m.mount_point.starts_with("/System/Volumes/") && m.mount_point != "/System/Volumes/Data")
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
/// Facts from `diskutil info <dev>`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct DiskutilInfo {
    pub solid_state: Option<bool>,
    pub protocol: Option<String>,
    pub media_name: Option<String>,
    pub removable: Option<bool>,
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn parse_diskutil_info(s: &str) -> DiskutilInfo {
    let mut d = DiskutilInfo::default();
    for line in s.lines() {
        let Some((k, v)) = line.split_once(':') else { continue };
        let v = v.trim();
        match k.trim() {
            "Solid State" => d.solid_state = Some(v.eq_ignore_ascii_case("yes")),
            "Protocol" if !v.is_empty() => d.protocol = Some(v.to_string()),
            "Device / Media Name" if !v.is_empty() => d.media_name = Some(v.to_string()),
            "Removable Media" => d.removable = Some(!v.eq_ignore_ascii_case("fixed")),
            _ => {}
        }
    }
    d
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn classify_diskutil(d: &DiskutilInfo) -> StorageKind {
    let protocol = d.protocol.as_deref().unwrap_or("").to_ascii_lowercase();
    if protocol.contains("disk image") {
        return StorageKind::Virtual;
    }
    match d.solid_state {
        Some(true) if protocol.contains("pci") || protocol.contains("fabric") || protocol.contains("nvme") => {
            StorageKind::Nvme
        }
        Some(true) => StorageKind::Ssd,
        Some(false) => StorageKind::Hdd,
        None => StorageKind::Unknown,
    }
}

#[cfg(target_os = "macos")]
pub(crate) fn macos_volumes(notes: &mut Vec<String>) -> Vec<Volume> {
    use crate::exec::run_capture;
    let t = Duration::from_secs(3);
    let Some(text) = run_capture(Path::new("/sbin/mount"), &[], t) else {
        notes.push("storage: `mount` failed".into());
        return Vec::new();
    };
    let mut out = Vec::new();
    for m in parse_macos_mount(&text).into_iter().filter(macos_keep).take(MAX_VOLUMES) {
        let (kind, model, removable, note) = if let Some((k, note)) = fs_kind(&m.fs_type, &[]) {
            (k, None, None, note)
        } else if m.source.starts_with("/dev/disk") {
            match run_capture(Path::new("/usr/sbin/diskutil"), &["info", &m.source], t) {
                Some(info) => {
                    let d = parse_diskutil_info(&info);
                    (classify_diskutil(&d), d.media_name.clone(), d.removable, None)
                }
                None => (StorageKind::Unknown, None, None, Some("diskutil info failed".into())),
            }
        } else {
            (StorageKind::Unknown, None, None, None)
        };
        let (total, free) = space_of(&m.mount_point).map_or((None, None), |(t, f)| (Some(t), Some(f)));
        out.push(Volume {
            read_only: m.options.iter().any(|o| o == "read-only"),
            mount_point: m.mount_point,
            source: m.source,
            fs_type: m.fs_type,
            kind,
            device: None,
            model,
            rotational: None,
            removable,
            total_bytes: total,
            free_bytes: free,
            note,
        });
    }
    out
}

// ---------------------------------------------------------------------------------------
// Sequential write/read test
// ---------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReadTestOptions {
    /// Directory on the volume to test (a temporary file is created there and removed).
    pub dir: PathBuf,
    /// Test file size; clamped to 16 MiB … 8 GiB. Default 256 MiB.
    pub file_bytes: u64,
    /// I/O block size; clamped to 64 KiB … 64 MiB. Default 1 MiB.
    pub block_bytes: u64,
}

impl ReadTestOptions {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        ReadTestOptions { dir: dir.into(), file_bytes: 256 * MIB, block_bytes: MIB }
    }
}

/// How the page cache was handled before the read pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheHandling {
    /// `posix_fadvise(DONTNEED)` succeeded and `/proc/meminfo` `Cached` dropped by at
    /// least half the file size.
    Cold,
    /// The OS was asked not to cache (`posix_fadvise` without confirmation, macOS
    /// `F_NOCACHE`): most likely cold, not verified.
    ProbablyCold,
    /// The cache could not be bypassed: the number is "cached/approximate".
    CachedApproximate,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReadSpeedMeasurement {
    /// Always `measured`.
    pub kind: String,
    pub dir: String,
    pub file_bytes: u64,
    pub block_bytes: u64,
    /// Sequential write including `fsync`, 10⁶ bytes/s.
    pub write_mb_per_s: f64,
    /// Sequential read, 10⁶ bytes/s.
    pub read_mb_per_s: f64,
    pub write_ms: u64,
    pub read_ms: u64,
    pub cache: CacheHandling,
    /// Human label: `cold`, `probably cold`, `cached/approximate`.
    pub label: String,
    pub method: String,
    pub notes: Vec<String>,
}

impl ReadSpeedMeasurement {
    pub fn read_bytes_per_s(&self) -> f64 {
        self.read_mb_per_s * 1e6
    }
}

/// `/proc/meminfo` `Cached`, KiB: a host-wide proxy to confirm the eviction.
#[cfg(target_os = "linux")]
fn cached_kib() -> Option<u64> {
    let s = crate::fs::read_capped(Path::new("/proc/meminfo"))?;
    s.lines().find_map(|l| l.strip_prefix("Cached:")).and_then(|v| v.split_whitespace().next()?.parse().ok())
}

/// Write a temporary file of `file_bytes` into `dir`, `fsync` it, try to evict it from the
/// page cache, then read it back sequentially. The file is removed afterwards (also on
/// error). Takes roughly `2 × file_bytes / speed`.
pub fn measure_sequential_read(opts: &ReadTestOptions) -> NanoResult<ReadSpeedMeasurement> {
    use std::io::{Read, Seek, SeekFrom, Write};
    let file_bytes = opts.file_bytes.clamp(16 * MIB, 8192 * MIB);
    let block = opts.block_bytes.clamp(64 * 1024, 64 * MIB) as usize;
    if !opts.dir.is_dir() {
        return Err(NanoError::InvalidInput(format!("{} is not a directory", opts.dir.display())));
    }
    let mut notes = Vec::new();
    if let Some((_, free)) = space_of(&opts.dir.to_string_lossy()) {
        let need = file_bytes + 64 * MIB;
        if free < need {
            return Err(NanoError::ResourceExhausted(format!(
                "read test needs {} MiB free in {}, only {} MiB available",
                need / MIB,
                opts.dir.display(),
                free / MIB
            )));
        }
    }

    // Incompressible data: a random block, with the block index stamped in so blocks differ.
    let mut buf = vec![0u8; block];
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    for chunk in buf.chunks_mut(8) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let bytes = x.to_le_bytes();
        chunk.copy_from_slice(&bytes[..chunk.len()]);
    }

    let mut tmp = tempfile::Builder::new().prefix(".jafari-nano-readtest-").tempfile_in(&opts.dir)?;
    #[allow(unused_mut)]
    let mut cache_method = "none";
    #[cfg(target_os = "macos")]
    {
        if rustix::fs::fcntl_nocache(tmp.as_file(), true).is_ok() {
            cache_method = "F_NOCACHE";
        }
    }

    let t0 = Instant::now();
    let mut written = 0u64;
    let mut idx = 0u64;
    while written < file_bytes {
        let n = (file_bytes - written).min(block as u64) as usize;
        buf[..8].copy_from_slice(&idx.to_le_bytes());
        tmp.as_file_mut().write_all(&buf[..n])?;
        written += n as u64;
        idx += 1;
    }
    tmp.as_file().sync_all()?;
    let write_s = t0.elapsed().as_secs_f64();

    let mut cache = CacheHandling::CachedApproximate;
    #[cfg(target_os = "macos")]
    {
        if cache_method == "F_NOCACHE" {
            cache = CacheHandling::ProbablyCold;
        }
    }
    #[cfg(target_os = "linux")]
    {
        let before = cached_kib();
        match rustix::fs::fadvise(tmp.as_file(), 0, None, rustix::fs::Advice::DontNeed) {
            Ok(()) => {
                cache_method = "posix_fadvise(DONTNEED)";
                let dropped_kib = before.zip(cached_kib()).map(|(b, a)| b.saturating_sub(a));
                cache = if dropped_kib.is_some_and(|d| d * 1024 >= file_bytes / 2) {
                    CacheHandling::Cold
                } else {
                    notes.push("page cache drop not confirmed by /proc/meminfo (busy host or noisy counter)".into());
                    CacheHandling::ProbablyCold
                };
            }
            Err(e) => notes.push(format!("posix_fadvise failed: {e}")),
        }
    }
    if cache == CacheHandling::CachedApproximate {
        notes.push("the OS page cache could not be bypassed: the read number is cached/approximate".into());
    }

    let file = tmp.as_file_mut();
    file.seek(SeekFrom::Start(0))?;
    let t1 = Instant::now();
    let mut read = 0u64;
    let mut check = 0u8;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        check ^= buf[n - 1];
        read += n as u64;
    }
    std::hint::black_box(check);
    let read_s = t1.elapsed().as_secs_f64().max(1e-9);
    if read != file_bytes {
        return Err(NanoError::Integrity(format!("read back {read} of {file_bytes} bytes")));
    }
    let read_mb_per_s = file_bytes as f64 / read_s / 1e6;
    // Faster than any single drive: certainly served from a cache.
    if read_mb_per_s > 20_000.0 && cache != CacheHandling::CachedApproximate {
        notes.push(format!("{read_mb_per_s:.0} MB/s is above any single drive: treated as cached"));
        cache = CacheHandling::CachedApproximate;
    }
    let label = match cache {
        CacheHandling::Cold => "cold",
        CacheHandling::ProbablyCold => "probably cold",
        CacheHandling::CachedApproximate => "cached/approximate",
    };
    Ok(ReadSpeedMeasurement {
        kind: "measured".into(),
        dir: opts.dir.display().to_string(),
        file_bytes,
        block_bytes: block as u64,
        write_mb_per_s: file_bytes as f64 / write_s.max(1e-9) / 1e6,
        read_mb_per_s,
        write_ms: (write_s * 1000.0) as u64,
        read_ms: (read_s * 1000.0) as u64,
        cache,
        label: label.into(),
        method: format!("sequential write + fsync, cache eviction: {cache_method}, sequential read"),
        notes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_classification() {
        let f = |name: &str, model: &str, vendor: &str, rot: Option<bool>| BlockFacts {
            name: Some(name.into()),
            model: Some(model.into()),
            vendor: Some(vendor.into()),
            rotational: rot,
            ..Default::default()
        };
        assert_eq!(classify_block(&f("nvme0n1", "Samsung SSD 980", "", Some(false))).0, StorageKind::Nvme);
        assert_eq!(classify_block(&f("sda", "WDC WD40EFRX", "ATA", Some(true))).0, StorageKind::Hdd);
        assert_eq!(classify_block(&f("sdb", "CT1000MX500SSD1", "ATA", Some(false))).0, StorageKind::Ssd);
        // WSL2/Hyper-V: rotational=1 but virtual.
        assert_eq!(classify_block(&f("sdd", "Virtual Disk", "Msft", Some(true))).0, StorageKind::Virtual);
        assert_eq!(classify_block(&f("vda", "", "", Some(true))).0, StorageKind::Virtual);
        assert_eq!(classify_block(&f("zram0", "", "", Some(false))).0, StorageKind::Memory);
        assert_eq!(classify_block(&f("sdz", "", "", None)).0, StorageKind::Unknown);
        assert_eq!(fs_kind("nfs4", &[]).unwrap().0, StorageKind::Network);
        let drvfs = fs_kind("9p", &["rw".into(), "aname=drvfs;path=C:\\".into()]).unwrap();
        assert_eq!(drvfs.0, StorageKind::Network);
        assert!(drvfs.1.unwrap().contains("WSL"));
        assert!(fs_kind("ext4", &[]).is_none());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn wsl_fixture_volumes() {
        let t = crate::testutil::tree(include_str!("../tests/fixtures/sysfs_wsl_i5_12400.txt"));
        let root = crate::fs::SysRoot::at(t.path());
        let space = |mp: &str| (mp == "/").then_some((1u64 << 40, 900u64 << 30));
        let v = linux_volumes(&root, &space, &mut Vec::new());
        let mps: Vec<&str> = v.iter().map(|v| v.mount_point.as_str()).collect();
        // sdd once (as "/", not /mnt/wslg/distro or /var/lib/docker), the headers disk,
        // three Windows drives; no tmpfs/proc/WSL plumbing.
        assert_eq!(
            mps,
            vec!["/", "/mnt/c", "/mnt/d", "/mnt/w", "/usr/src/linux-headers-6.18.58.1-microsoft-standard-WSL2"]
        );
        let root_vol = &v[0];
        assert_eq!(root_vol.kind, StorageKind::Virtual);
        assert_eq!(root_vol.device.as_deref(), Some("sdd"));
        assert_eq!(root_vol.model.as_deref(), Some("Virtual Disk"));
        assert_eq!(root_vol.rotational, Some(true));
        assert_eq!((root_vol.total_bytes, root_vol.free_bytes), (Some(1 << 40), Some(900 << 30)));
        assert!(!root_vol.read_only);
        assert_eq!(v[1].kind, StorageKind::Network);
        assert_eq!(v[1].fs_type, "9p");
        assert_eq!(v[1].source, "C:\\");
        assert!(v[4].read_only);
        assert_eq!(volume_for_path(&v, Path::new("/home/u/models/x.gguf")).unwrap().mount_point, "/");
        assert_eq!(volume_for_path(&v, Path::new("/mnt/c/models")).unwrap().mount_point, "/mnt/c");
        assert_eq!(volume_for_path(&v, Path::new("/mnt/cdrom")).unwrap().mount_point, "/");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn server_fixture_nvme_hdd_lvm_nfs() {
        let t = crate::testutil::tree(include_str!("../tests/fixtures/sysfs_server_2s.txt"));
        let root = crate::fs::SysRoot::at(t.path());
        let v = linux_volumes(&root, &|_| None, &mut Vec::new());
        let get = |mp: &str| v.iter().find(|x| x.mount_point == mp).unwrap_or_else(|| panic!("{mp} in {v:?}"));
        assert_eq!(v.len(), 4, "{v:?}");
        let r = get("/");
        assert_eq!((r.kind, r.device.as_deref()), (StorageKind::Nvme, Some("nvme0n1")));
        assert_eq!(r.model.as_deref(), Some("Samsung SSD 980 PRO 1TB"));
        let d = get("/data");
        assert_eq!((d.kind, d.device.as_deref(), d.fs_type.as_str()), (StorageKind::Hdd, Some("sda"), "xfs"));
        let srv = get("/srv");
        assert_eq!(srv.kind, StorageKind::Hdd, "LVM is classified by its physical volume: {srv:?}");
        assert_eq!(srv.device.as_deref(), Some("dm-0 (vg-srv) → sdb"));
        let m = get("/models");
        assert_eq!((m.kind, m.source.as_str()), (StorageKind::Network, "nas:/export/models"));
        assert_eq!(m.total_bytes, None);
    }

    #[test]
    fn macos_parsers() {
        let mounts = parse_macos_mount(
            "/dev/disk3s1s1 on / (apfs, sealed, local, read-only, journaled)\n\
             devfs on /dev (devfs, local, nobrowse)\n\
             /dev/disk3s6 on /System/Volumes/VM (apfs, local, noexec, journaled, noatime, nobrowse)\n\
             /dev/disk3s5 on /System/Volumes/Data (apfs, local, journaled, nobrowse, protect)\n\
             map auto_home on /System/Volumes/Data/home (autofs, automounted, nobrowse)\n\
             //user@nas/Models on /Volumes/Models (smbfs, nodev, nosuid, mounted by user)\n\
             /dev/disk5s1 on /Volumes/My Disk (exfat, local, nodev, nosuid, noowners)\n",
        );
        let kept: Vec<&str> = mounts.iter().filter(|m| macos_keep(m)).map(|m| m.mount_point.as_str()).collect();
        assert_eq!(kept, vec!["/", "/System/Volumes/Data", "/Volumes/Models", "/Volumes/My Disk"]);
        assert!(mounts[0].options.iter().any(|o| o == "read-only"));
        assert_eq!(fs_kind("smbfs", &[]).unwrap().0, StorageKind::Network);

        let d = parse_diskutil_info(
            "   Device Identifier:         disk3s5\n   Device / Media Name:       APPLE SSD AP0512Z\n\
             \x20  Protocol:                  Apple Fabric\n   Solid State:               Yes\n\
             \x20  Removable Media:           Fixed\n",
        );
        assert_eq!(d.media_name.as_deref(), Some("APPLE SSD AP0512Z"));
        assert_eq!(d.removable, Some(false));
        assert_eq!(classify_diskutil(&d), StorageKind::Nvme);
        let usb = parse_diskutil_info("   Protocol:                  USB\n   Solid State:               No\n");
        assert_eq!(classify_diskutil(&usb), StorageKind::Hdd);
        let img = parse_diskutil_info("   Protocol:                  Disk Image\n   Solid State:               Yes\n");
        assert_eq!(classify_diskutil(&img), StorageKind::Virtual);
    }

    #[test]
    fn read_test_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let mut o = ReadTestOptions::new(dir.path());
        o.file_bytes = 16 * MIB;
        let m = measure_sequential_read(&o).unwrap();
        assert_eq!(m.kind, "measured");
        assert_eq!(m.file_bytes, 16 * MIB);
        assert!(m.read_mb_per_s > 0.0 && m.write_mb_per_s > 0.0);
        assert!(!m.label.is_empty());
        // The temporary file is gone.
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
        let bad = ReadTestOptions::new(dir.path().join("missing"));
        assert!(matches!(measure_sequential_read(&bad), Err(NanoError::InvalidInput(_))));
    }
}

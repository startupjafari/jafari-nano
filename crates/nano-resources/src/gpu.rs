//! GPU **detection** (never a support claim, ТЗ §2.1).
//!
//! - NVIDIA: `nvidia-smi --query-gpu` with a short timeout if it is on `PATH` (also
//!   `/usr/lib/wsl/lib` under WSL2), else `/proc/driver/nvidia/gpus/*/information`.
//! - AMD / Intel (and NVIDIA without the tools): `/sys/class/drm/card*/device/vendor`,
//!   VRAM from `mem_info_vram_total` / `mem_info_vram_used` where the driver exposes it.
//! - Apple Silicon: the integrated GPU, Metal (part of every macOS on arm64).
//!
//! `GpuInfo::apis` lists only what is found on disk: the CUDA driver library, the ROCm
//! KFD device + HIP runtime, a Vulkan loader + vendor ICD, the SYCL runtime. Whether a
//! backend can actually use the device is decided later by capability tests.

#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

use nano_core::{GpuInfo, GpuVendor};
use std::path::{Path, PathBuf};
use std::time::Duration;

const MIB: u64 = 1024 * 1024;
pub(crate) const NVIDIA_SMI_TIMEOUT: Duration = Duration::from_secs(3);
const NVIDIA_SMI_QUERY: &str = "--query-gpu=index,name,memory.total,memory.free";

/// Parse `nvidia-smi --query-gpu=index,name,memory.total,memory.free
/// --format=csv,noheader,nounits` (MiB values; `[N/A]` when unknown).
pub(crate) fn parse_nvidia_smi(csv: &str) -> Vec<GpuInfo> {
    csv.lines()
        .filter_map(|line| {
            let cols: Vec<&str> = line.split(',').map(str::trim).collect();
            if cols.len() < 4 {
                return None;
            }
            let mib = |s: &str| s.parse::<u64>().ok().map(|v| v * MIB);
            Some(GpuInfo {
                index: cols[0].parse().ok()?,
                vendor: GpuVendor::Nvidia,
                name: cols[1].to_string(),
                vram_total_bytes: mib(cols[2]),
                vram_free_bytes: mib(cols[3]),
                apis: Vec::new(),
            })
        })
        .collect()
}

/// `/proc/driver/nvidia/gpus/<bus>/information` → the `Model:` line.
pub(crate) fn parse_nvidia_proc_information(s: &str) -> Option<String> {
    s.lines().find_map(|l| l.strip_prefix("Model:")).map(|m| m.trim().to_string()).filter(|m| !m.is_empty())
}

pub(crate) fn vendor_from_pci_id(id: &str) -> Option<GpuVendor> {
    match id.trim().to_ascii_lowercase().as_str() {
        "0x10de" => Some(GpuVendor::Nvidia),
        "0x1002" => Some(GpuVendor::Amd),
        "0x8086" => Some(GpuVendor::Intel),
        // virtio-gpu, VMware SVGA, QEMU stdvga, vgem/faux devices without a PCI vendor:
        // display adapters, not compute devices. Not reported.
        _ => None,
    }
}

fn vendor_label(v: GpuVendor) -> &'static str {
    match v {
        GpuVendor::Nvidia => "NVIDIA",
        GpuVendor::Amd => "AMD",
        GpuVendor::Intel => "Intel",
        GpuVendor::Apple => "Apple",
        GpuVendor::Other => "Other",
    }
}

/// Find an executable on `PATH` (plus extra dirs) without spawning anything.
pub(crate) fn find_in_path(name: &str, extra: &[&str]) -> Option<PathBuf> {
    let path = std::env::var_os("PATH").unwrap_or_default();
    std::env::split_paths(&path).chain(extra.iter().map(PathBuf::from)).map(|d| d.join(name)).find(|p| p.is_file())
}

/// Run a command with a hard timeout; stdout on success. Output is tiny (a CSV line per
/// GPU), so it fits in the pipe buffer while we poll.
pub(crate) fn run_with_timeout(program: &Path, args: &[&str], timeout: Duration) -> Option<String> {
    use std::io::Read;
    use std::process::{Command, Stdio};
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let deadline = std::time::Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let mut out = String::new();
                child.stdout.take()?.read_to_string(&mut out).ok()?;
                return status.success().then_some(out);
            }
            Ok(None) if std::time::Instant::now() < deadline => std::thread::sleep(Duration::from_millis(15)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                tracing::debug!(program = %program.display(), "command timed out or failed");
                return None;
            }
        }
    }
}

/// NVIDIA via `nvidia-smi` (Linux and Windows).
pub(crate) fn nvidia_smi(notes: &mut Vec<String>) -> Option<Vec<GpuInfo>> {
    let exe = if cfg!(windows) { "nvidia-smi.exe" } else { "nvidia-smi" };
    let smi = find_in_path(exe, &["/usr/lib/wsl/lib"])?;
    match run_with_timeout(&smi, &[NVIDIA_SMI_QUERY, "--format=csv,noheader,nounits"], NVIDIA_SMI_TIMEOUT) {
        Some(out) => Some(parse_nvidia_smi(&out)),
        None => {
            notes.push(format!("gpu: {} failed or timed out", smi.display()));
            None
        }
    }
}

#[cfg(target_os = "linux")]
pub(crate) use linux::{detect, linux_probe};

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use crate::fs::SysRoot;
    use nano_core::GpuApi;

    /// Directories searched for driver/runtime libraries (plus `LD_LIBRARY_PATH`).
    const LIB_DIRS: &[&str] = &[
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib/aarch64-linux-gnu",
        "/usr/lib64",
        "/usr/lib",
        "/usr/local/lib",
        "/usr/lib/wsl/lib",
        "/usr/local/cuda/lib64",
        "/usr/local/cuda/compat",
        "/opt/rocm/lib",
        "/opt/intel/oneapi/compiler/latest/lib",
    ];
    const ICD_DIRS: &[&str] = &["/usr/share/vulkan/icd.d", "/etc/vulkan/icd.d", "/usr/local/share/vulkan/icd.d"];

    pub(crate) struct GpuProbe<'a> {
        pub root: &'a SysRoot,
        /// Spawn `nvidia-smi` (off in fixture tests).
        pub run_commands: bool,
        pub ld_library_path: Vec<String>,
    }

    pub(crate) fn linux_probe(root: &SysRoot, run_commands: bool, ld_library_path: Vec<String>) -> GpuProbe<'_> {
        GpuProbe { root, run_commands, ld_library_path }
    }

    impl GpuProbe<'_> {
        fn lib_dirs(&self) -> impl Iterator<Item = PathBuf> + '_ {
            LIB_DIRS
                .iter()
                .map(|d| self.root.path(d))
                .chain(self.ld_library_path.iter().filter(|d| d.starts_with('/')).map(|d| self.root.path(d)))
        }

        /// A library whose file name starts with `prefix` (e.g. `libcuda.so`) exists.
        fn has_lib(&self, prefix: &str) -> bool {
            self.lib_dirs().any(|dir| {
                std::fs::read_dir(dir).ok().is_some_and(|entries| {
                    entries.flatten().any(|e| e.file_name().to_str().is_some_and(|n| n.starts_with(prefix)))
                })
            })
        }

        fn has_vulkan_icd(&self, vendor: GpuVendor) -> bool {
            let keys: &[&str] = match vendor {
                GpuVendor::Nvidia => &["nvidia"],
                GpuVendor::Amd => &["radeon", "amd"],
                GpuVendor::Intel => &["intel"],
                _ => return false,
            };
            self.has_lib("libvulkan.so")
                && ICD_DIRS.iter().any(|d| {
                    std::fs::read_dir(self.root.path(d)).ok().is_some_and(|entries| {
                        entries.flatten().any(|e| {
                            e.file_name().to_str().is_some_and(|n| {
                                let n = n.to_ascii_lowercase();
                                n.ends_with(".json") && keys.iter().any(|k| n.contains(k))
                            })
                        })
                    })
                })
        }

        fn apis(&self, vendor: GpuVendor) -> Vec<GpuApi> {
            let mut apis = Vec::new();
            match vendor {
                GpuVendor::Nvidia if self.has_lib("libcuda.so") => apis.push(GpuApi::Cuda),
                GpuVendor::Amd if self.root.exists("/dev/kfd") && self.has_lib("libamdhip64.so") => {
                    apis.push(GpuApi::Rocm)
                }
                GpuVendor::Intel if self.has_lib("libsycl.so") => apis.push(GpuApi::Sycl),
                _ => {}
            }
            if self.has_vulkan_icd(vendor) {
                apis.push(GpuApi::Vulkan);
            }
            apis
        }
    }

    pub(crate) fn detect(probe: &GpuProbe<'_>, notes: &mut Vec<String>) -> Vec<GpuInfo> {
        let mut gpus = if probe.run_commands { nvidia_smi(notes).unwrap_or_default() } else { Vec::new() };
        if gpus.is_empty() {
            gpus = nvidia_proc(probe.root);
        }
        let have_nvidia = !gpus.is_empty();
        for (vendor, name, total, used) in drm_cards(probe.root) {
            if vendor == GpuVendor::Nvidia && have_nvidia {
                continue;
            }
            gpus.push(GpuInfo {
                index: 0,
                vendor,
                name,
                vram_total_bytes: total,
                vram_free_bytes: total.zip(used).map(|(t, u)| t.saturating_sub(u)),
                apis: Vec::new(),
            });
        }
        for (i, g) in gpus.iter_mut().enumerate() {
            g.index = i as u32;
            g.apis = probe.apis(g.vendor);
        }
        if gpus.is_empty() && probe.root.exists("/dev/dxg") {
            notes.push(
                "gpu: WSL2 GPU paravirtualization (/dev/dxg) is present but no compute GPU is visible \
                 (no nvidia-smi in /usr/lib/wsl/lib)"
                    .into(),
            );
        }
        gpus
    }

    fn nvidia_proc(root: &SysRoot) -> Vec<GpuInfo> {
        let Ok(entries) = std::fs::read_dir(root.path("/proc/driver/nvidia/gpus")) else { return Vec::new() };
        let mut dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        dirs.sort();
        dirs.iter()
            .filter_map(|d| crate::fs::read_capped(&d.join("information")))
            .filter_map(|s| parse_nvidia_proc_information(&s))
            .map(|name| GpuInfo {
                index: 0,
                vendor: GpuVendor::Nvidia,
                name,
                vram_total_bytes: None,
                vram_free_bytes: None,
                apis: Vec::new(),
            })
            .collect()
    }

    /// `(vendor, name, vram_total, vram_used)` for every `/sys/class/drm/cardN`.
    fn drm_cards(root: &SysRoot) -> Vec<(GpuVendor, String, Option<u64>, Option<u64>)> {
        let Ok(entries) = std::fs::read_dir(root.path("/sys/class/drm")) else { return Vec::new() };
        let mut cards: Vec<(u32, PathBuf)> = entries
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().into_string().ok()?;
                // `card0` yes; `card0-HDMI-A-1` (connector) and `renderD128` no.
                let n: u32 = name.strip_prefix("card")?.parse().ok()?;
                Some((n, e.path().join("device")))
            })
            .collect();
        cards.sort();
        let read = |p: PathBuf| crate::fs::read_capped(&p).map(|s| s.trim().to_string());
        cards
            .into_iter()
            .filter_map(|(_, dev)| {
                let vendor = vendor_from_pci_id(&read(dev.join("vendor"))?)?;
                let device = read(dev.join("device")).unwrap_or_else(|| "?".into());
                let driver = read(dev.join("uevent"))
                    .and_then(|u| u.lines().find_map(|l| l.strip_prefix("DRIVER=").map(str::to_string)));
                let name = match (read(dev.join("product_name")).filter(|s| !s.is_empty()), driver) {
                    (Some(product), _) => product,
                    (None, Some(drv)) => format!("{} GPU {device} ({drv})", vendor_label(vendor)),
                    (None, None) => format!("{} GPU {device}", vendor_label(vendor)),
                };
                let num = |f: &str| read(dev.join(f)).and_then(|s| s.parse::<u64>().ok());
                Some((vendor, name, num("mem_info_vram_total"), num("mem_info_vram_used")))
            })
            .collect()
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn write(root: &Path, rel: &str, content: &str) {
            let p = root.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, content).unwrap();
        }

        #[test]
        fn drm_amd_intel_and_skips() {
            let t = tempfile::tempdir().unwrap();
            let r = t.path();
            write(r, "sys/class/drm/card0/device/vendor", "0x1002\n");
            write(r, "sys/class/drm/card0/device/device", "0x73bf\n");
            write(r, "sys/class/drm/card0/device/uevent", "DRIVER=amdgpu\nPCI_ID=1002:73BF\n");
            write(r, "sys/class/drm/card0/device/mem_info_vram_total", "17163091968\n");
            write(r, "sys/class/drm/card0/device/mem_info_vram_used", "1163091968\n");
            write(r, "sys/class/drm/card0-DP-1/status", "connected\n");
            write(r, "sys/class/drm/card1/device/vendor", "0x8086\n");
            write(r, "sys/class/drm/card1/device/device", "0x4692\n");
            write(r, "sys/class/drm/card1/device/uevent", "DRIVER=i915\n");
            write(r, "sys/class/drm/card2/device/uevent", "DRIVER=faux_driver\n"); // WSL vgem: no vendor
            write(r, "sys/class/drm/card3/device/vendor", "0x1af4\n"); // virtio-gpu
            write(r, "sys/class/drm/renderD128/device/vendor", "0x1002\n");
            // ROCm: KFD device + HIP runtime; Vulkan: loader + RADV ICD.
            write(r, "dev/kfd", "");
            write(r, "opt/rocm/lib/libamdhip64.so.6", "");
            write(r, "usr/lib/x86_64-linux-gnu/libvulkan.so.1", "");
            write(r, "usr/share/vulkan/icd.d/radeon_icd.x86_64.json", "{}");
            let root = SysRoot::at(r);
            let probe = GpuProbe { root: &root, run_commands: false, ld_library_path: vec![] };
            let mut notes = Vec::new();
            let gpus = detect(&probe, &mut notes);
            assert_eq!(gpus.len(), 2, "{gpus:?}");
            assert_eq!(gpus[0].vendor, GpuVendor::Amd);
            assert_eq!(gpus[0].name, "AMD GPU 0x73bf (amdgpu)");
            assert_eq!(gpus[0].vram_total_bytes, Some(17163091968));
            assert_eq!(gpus[0].vram_free_bytes, Some(16000000000));
            assert_eq!(gpus[0].apis, vec![GpuApi::Rocm, GpuApi::Vulkan]);
            assert_eq!(gpus[1].vendor, GpuVendor::Intel);
            assert_eq!(gpus[1].index, 1);
            assert_eq!(gpus[1].vram_total_bytes, None);
            assert!(gpus[1].apis.is_empty(), "no SYCL runtime, no Intel ICD: {:?}", gpus[1].apis);
        }

        #[test]
        fn nvidia_proc_fallback_and_cuda_lib() {
            let t = tempfile::tempdir().unwrap();
            let r = t.path();
            write(
                r,
                "proc/driver/nvidia/gpus/0000:01:00.0/information",
                "Model: \t\t NVIDIA GeForce RTX 3060\nIRQ:   142\nGPU UUID: GPU-x\n",
            );
            write(r, "sys/class/drm/card0/device/vendor", "0x10de\n"); // same GPU via DRM: deduped
            write(r, "custom/lib/libcuda.so.1", "");
            let root = SysRoot::at(r);
            let probe = GpuProbe { root: &root, run_commands: false, ld_library_path: vec!["/custom/lib".into()] };
            let gpus = detect(&probe, &mut Vec::new());
            assert_eq!(gpus.len(), 1, "{gpus:?}");
            assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 3060");
            assert_eq!(gpus[0].apis, vec![GpuApi::Cuda]);
        }

        #[test]
        fn wsl_without_gpu_leaves_a_note() {
            let t = tempfile::tempdir().unwrap();
            write(t.path(), "dev/dxg", "");
            let root = SysRoot::at(t.path());
            let probe = GpuProbe { root: &root, run_commands: false, ld_library_path: vec![] };
            let mut notes = Vec::new();
            assert!(detect(&probe, &mut notes).is_empty());
            assert_eq!(notes.len(), 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvidia_smi_csv() {
        let g = parse_nvidia_smi("0, NVIDIA GeForce RTX 3060, 12288, 11800\n1, Tesla T4, [N/A], [N/A]\nbad line\n");
        assert_eq!(g.len(), 2);
        assert_eq!(g[0].name, "NVIDIA GeForce RTX 3060");
        assert_eq!(g[0].vram_total_bytes, Some(12288 * MIB));
        assert_eq!(g[0].vram_free_bytes, Some(11800 * MIB));
        assert_eq!(g[1].vram_total_bytes, None);
        assert!(g.iter().all(|x| x.apis.is_empty()), "apis are filled from libraries, not from nvidia-smi");
    }

    #[test]
    fn pci_vendors() {
        assert_eq!(vendor_from_pci_id("0x10DE\n"), Some(GpuVendor::Nvidia));
        assert_eq!(vendor_from_pci_id("0x1af4"), None);
        assert_eq!(parse_nvidia_proc_information("Model: \t NVIDIA A100\n"), Some("NVIDIA A100".into()));
        assert_eq!(parse_nvidia_proc_information("IRQ: 1\n"), None);
    }

    #[test]
    fn timeout_kills_slow_commands() {
        #[cfg(unix)]
        {
            let start = std::time::Instant::now();
            let out = run_with_timeout(Path::new("/bin/sleep"), &["5"], Duration::from_millis(200));
            assert!(out.is_none());
            assert!(start.elapsed() < Duration::from_secs(2));
            assert_eq!(
                run_with_timeout(Path::new("/bin/echo"), &["ok"], Duration::from_secs(5)).as_deref(),
                Some("ok\n")
            );
        }
    }
}

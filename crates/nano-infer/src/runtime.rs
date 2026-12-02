//! Runtime discovery: pinned llama.cpp builds under `inference.runtime_dir`.
//!
//! A *runtime* is the program that executes a model (ТЗ §2.3). Nano never downloads or
//! upgrades one implicitly: it lists the builds present in the runtime directory, probes
//! each with `llama-server --version` and `--list-devices`, and reports which GPU APIs the
//! build contains and which devices it actually sees. Used by `LlamaServerBackend` and by
//! `jafari-nano runtimes list/status`.
//!
//! GPU support is reported in two levels: `gpu_apis_built` (a backend library such as
//! `libggml-cuda.so` ships with the build) and `devices` (the build enumerated a device at
//! probe time). Only the second makes a GPU usable; neither means the GPU path was tested.

use nano_core::{GpuApi, NanoError, NanoResult};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Executable name of the server inside a build directory.
pub const SERVER_BIN: &str = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };
const BENCH_BIN: &str = if cfg!(windows) { "llama-bench.exe" } else { "llama-bench" };
const PROBE_TIMEOUT: Duration = Duration::from_secs(10);

/// A device as enumerated by `llama-server --list-devices`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeDevice {
    /// llama.cpp device name, e.g. `CUDA0`, `Vulkan0` (used for `--device`).
    pub name: String,
    pub description: String,
    pub api: Option<GpuApi>,
    pub memory_total_bytes: Option<u64>,
    pub memory_free_bytes: Option<u64>,
}

/// One pinned runtime build.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeInfo {
    /// Directory name relative to the runtime dir, e.g. `llama-b12859`.
    pub id: String,
    pub dir: PathBuf,
    pub server: PathBuf,
    pub bench: Option<PathBuf>,
    /// Raw version line, e.g. `1.1.0-dev (build 12859, commit aa631e031)`.
    pub version: Option<String>,
    pub build: Option<u32>,
    pub commit: Option<String>,
    /// GPU backend libraries shipped with the build.
    pub gpu_apis_built: Vec<GpuApi>,
    /// Devices the build enumerated at probe time (empty on a CPU-only machine/build).
    pub devices: Vec<RuntimeDevice>,
    /// CPU variants (`libggml-cpu-*.so`), selected by llama.cpp at run time.
    pub cpu_variants: Vec<String>,
    /// Why probing failed, when it did (the build is listed but not usable).
    pub probe_error: Option<String>,
}

impl RuntimeInfo {
    /// Human label, e.g. `llama.cpp b12859`.
    pub fn label(&self) -> String {
        match self.build {
            Some(b) => format!("llama.cpp b{b}"),
            None => format!("llama.cpp ({})", self.id),
        }
    }

    /// GPU APIs that are both built in and backed by an enumerated device.
    pub fn usable_gpu_apis(&self) -> Vec<GpuApi> {
        let mut apis: Vec<GpuApi> =
            self.devices.iter().filter_map(|d| d.api).filter(|a| self.gpu_apis_built.contains(a)).collect();
        apis.dedup();
        apis
    }

    pub fn usable(&self) -> bool {
        self.probe_error.is_none()
    }
}

/// List runtimes: every directory up to two levels below `runtime_dir` that contains a
/// `llama-server` executable (release archives unpack into `llama-bXXXX/llama-bXXXX/`).
pub fn discover(runtime_dir: &Path) -> NanoResult<Vec<RuntimeInfo>> {
    let mut found = Vec::new();
    if !runtime_dir.is_dir() {
        return Ok(found);
    }
    let mut dirs = vec![runtime_dir.to_path_buf()];
    for depth in 0..=2 {
        let mut next = Vec::new();
        for d in dirs {
            if d.join(SERVER_BIN).is_file() {
                found.push(probe_dir(runtime_dir, &d));
                continue;
            }
            if depth < 2
                && let Ok(entries) = std::fs::read_dir(&d)
            {
                let mut subs: Vec<PathBuf> =
                    entries.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.is_dir()).collect();
                subs.sort();
                next.extend(subs);
            }
        }
        dirs = next;
    }
    found.sort_by(|a, b| b.build.cmp(&a.build).then(a.id.cmp(&b.id)));
    Ok(found)
}

/// Probe one build directory that contains `llama-server`.
pub fn probe(dir: &Path) -> NanoResult<RuntimeInfo> {
    if !dir.join(SERVER_BIN).is_file() {
        return Err(NanoError::NotFound { kind: "runtime", id: dir.display().to_string() });
    }
    let parent = dir.parent().unwrap_or(dir).to_path_buf();
    Ok(probe_dir(&parent, dir))
}

fn probe_dir(root: &Path, dir: &Path) -> RuntimeInfo {
    let server = dir.join(SERVER_BIN);
    let bench = Some(dir.join(BENCH_BIN)).filter(|p| p.is_file());
    let id = dir.strip_prefix(root).ok().and_then(|p| p.iter().next()).map_or_else(
        || dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        |c| c.to_string_lossy().into_owned(),
    );
    let (gpu_apis_built, cpu_variants) = scan_libs(dir);
    let mut info = RuntimeInfo {
        id,
        dir: dir.to_path_buf(),
        server: server.clone(),
        bench,
        version: None,
        build: None,
        commit: None,
        gpu_apis_built,
        devices: Vec::new(),
        cpu_variants,
        probe_error: None,
    };
    match run_capture(&server, &["--version"]) {
        Ok(out) => {
            let (version, build, commit) = parse_version(&out);
            info.version = version;
            info.build = build;
            info.commit = commit;
        }
        Err(e) => info.probe_error = Some(format!("`llama-server --version` failed: {e}")),
    }
    if info.probe_error.is_none() {
        match run_capture(&server, &["--list-devices"]) {
            Ok(out) => info.devices = parse_devices(&out),
            Err(e) => info.probe_error = Some(format!("`llama-server --list-devices` failed: {e}")),
        }
    }
    info
}

fn scan_libs(dir: &Path) -> (Vec<GpuApi>, Vec<String>) {
    let mut apis = Vec::new();
    let mut cpus = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else { return (apis, cpus) };
    let mut names: Vec<String> = entries.filter_map(|e| e.ok()?.file_name().into_string().ok()).collect();
    names.sort();
    for n in names {
        let lower = n.to_ascii_lowercase();
        let api = if lower.contains("ggml-cuda") {
            Some(GpuApi::Cuda)
        } else if lower.contains("ggml-hip") || lower.contains("ggml-rocm") {
            Some(GpuApi::Rocm)
        } else if lower.contains("ggml-vulkan") {
            Some(GpuApi::Vulkan)
        } else if lower.contains("ggml-metal") {
            Some(GpuApi::Metal)
        } else if lower.contains("ggml-sycl") {
            Some(GpuApi::Sycl)
        } else {
            None
        };
        if let Some(a) = api
            && !apis.contains(&a)
        {
            apis.push(a);
        }
        if let Some(rest) = lower.strip_prefix("libggml-cpu-").or_else(|| lower.strip_prefix("ggml-cpu-")) {
            let variant = rest.split('.').next().unwrap_or(rest).to_string();
            if !cpus.contains(&variant) {
                cpus.push(variant);
            }
        }
    }
    (apis, cpus)
}

/// Run a short probe command with a timeout; returns stdout + stderr.
fn run_capture(bin: &Path, args: &[&str]) -> Result<String, String> {
    let mut child = Command::new(bin)
        .args(args)
        .env_clear()
        .envs(crate::llama::child_env_allowlist())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| e.to_string())?;
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if start.elapsed() > PROBE_TIMEOUT => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("timed out after {} s", PROBE_TIMEOUT.as_secs()));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(10)),
            Err(e) => return Err(e.to_string()),
        }
    }
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    let mut s = String::from_utf8_lossy(&out.stdout).into_owned();
    s.push_str(&String::from_utf8_lossy(&out.stderr));
    if !out.status.success() {
        return Err(format!("exit status {}: {}", out.status, s.lines().last().unwrap_or("")));
    }
    Ok(s)
}

/// Parse `version: 1.1.0-dev (build 12859, commit aa631e031)`.
pub fn parse_version(out: &str) -> (Option<String>, Option<u32>, Option<String>) {
    let Some(line) = out.lines().find_map(|l| l.trim().strip_prefix("version:")) else {
        return (None, None, None);
    };
    let line = line.trim().to_string();
    let build = line.split("build ").nth(1).and_then(|r| r.split(|c: char| !c.is_ascii_digit()).next()?.parse().ok());
    let commit = line
        .split("commit ")
        .nth(1)
        .map(|r| r.trim_end_matches(')').split([',', ')']).next().unwrap_or("").trim().to_string())
        .filter(|c| !c.is_empty());
    (Some(line), build, commit)
}

/// Parse the `--list-devices` output. Lines look like
/// `  CUDA0: NVIDIA GeForce RTX 3060 (12045 MiB, 11000 MiB free)`; `(none)` means CPU only.
pub fn parse_devices(out: &str) -> Vec<RuntimeDevice> {
    let mut in_list = false;
    let mut devices = Vec::new();
    for raw in out.lines() {
        let line = raw.trim();
        if line.starts_with("Available devices") {
            in_list = true;
            continue;
        }
        if !in_list || line.is_empty() || line == "(none)" {
            continue;
        }
        let Some((name, rest)) = line.split_once(':') else { continue };
        let name = name.trim().to_string();
        if name.is_empty() || name.contains(' ') {
            continue;
        }
        let (description, mem) = match rest.rfind('(') {
            Some(i) => (rest[..i].trim().to_string(), Some(&rest[i + 1..])),
            None => (rest.trim().to_string(), None),
        };
        let mut total = None;
        let mut free = None;
        if let Some(mem) = mem {
            for part in mem.trim_end_matches(')').split(',') {
                let mib = part.split_whitespace().next().and_then(|n| n.parse::<u64>().ok()).map(|m| m * 1024 * 1024);
                if part.contains("free") {
                    free = mib;
                } else {
                    total = mib;
                }
            }
        }
        devices.push(RuntimeDevice {
            api: api_from_device_name(&name),
            name,
            description,
            memory_total_bytes: total,
            memory_free_bytes: free,
        });
    }
    devices
}

fn api_from_device_name(name: &str) -> Option<GpuApi> {
    let n = name.to_ascii_uppercase();
    if n.starts_with("CUDA") {
        Some(GpuApi::Cuda)
    } else if n.starts_with("ROCM") || n.starts_with("HIP") {
        Some(GpuApi::Rocm)
    } else if n.starts_with("VULKAN") {
        Some(GpuApi::Vulkan)
    } else if n.starts_with("METAL") || n.starts_with("MTL") {
        Some(GpuApi::Metal)
    } else if n.starts_with("SYCL") {
        Some(GpuApi::Sycl)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_version_line() {
        let (v, b, c) = parse_version("version: 1.1.0-dev (build 12859, commit aa631e031)\nbuilt with GNU 11.4.0\n");
        assert_eq!(v.as_deref(), Some("1.1.0-dev (build 12859, commit aa631e031)"));
        assert_eq!(b, Some(12859));
        assert_eq!(c.as_deref(), Some("aa631e031"));
        assert_eq!(parse_version("garbage"), (None, None, None));
    }

    #[test]
    fn parses_device_lists() {
        assert!(parse_devices("Available devices:\n  (none)\n").is_empty());
        // Synthetic GPU output (format of llama.cpp GPU builds; not hardware-tested here).
        let d = parse_devices(
            "load_backend: loaded CUDA backend\nAvailable devices:\n  CUDA0: NVIDIA GeForce RTX 3060 (12045 MiB, 11000 MiB free)\n  Vulkan0: AMD Radeon (8192 MiB, 8000 MiB free)\n",
        );
        assert_eq!(d.len(), 2);
        assert_eq!(d[0].name, "CUDA0");
        assert_eq!(d[0].api, Some(GpuApi::Cuda));
        assert_eq!(d[0].memory_total_bytes, Some(12045 * 1024 * 1024));
        assert_eq!(d[0].memory_free_bytes, Some(11000 * 1024 * 1024));
        assert_eq!(d[1].api, Some(GpuApi::Vulkan));
    }

    #[test]
    fn usable_apis_need_built_lib_and_device() {
        let mut info = RuntimeInfo {
            id: "x".into(),
            dir: "/x".into(),
            server: "/x/llama-server".into(),
            bench: None,
            version: None,
            build: Some(1),
            commit: None,
            gpu_apis_built: vec![GpuApi::Cuda],
            devices: vec![],
            cpu_variants: vec![],
            probe_error: None,
        };
        assert!(info.usable_gpu_apis().is_empty());
        info.devices = parse_devices("Available devices:\n  CUDA0: X (100 MiB, 90 MiB free)\n");
        assert_eq!(info.usable_gpu_apis(), vec![GpuApi::Cuda]);
        info.gpu_apis_built.clear();
        assert!(info.usable_gpu_apis().is_empty());
    }

    #[test]
    fn discovers_nested_build_dirs() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(discover(&tmp.path().join("missing")).unwrap().is_empty());
        let nested = tmp.path().join("llama-b1").join("llama-b1");
        std::fs::create_dir_all(&nested).unwrap();
        // A fake server that fails to run: listed with a probe error, never used.
        std::fs::write(nested.join(SERVER_BIN), b"not an executable").unwrap();
        std::fs::write(nested.join("libggml-cpu-haswell.so"), b"").unwrap();
        let found = discover(tmp.path()).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].id, "llama-b1");
        assert_eq!(found[0].cpu_variants, vec!["haswell".to_string()]);
        assert!(found[0].probe_error.is_some());
        assert!(!found[0].usable());
    }
}

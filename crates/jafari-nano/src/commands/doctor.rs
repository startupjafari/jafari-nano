//! `jafari-nano doctor`: environment checks.
//!
//! Prints every check (ok / info / warn / fail) plus the full resource report. Exit code:
//! 0 when nothing failed, 1 ("generic failure", the `NanoError` convention) when at least
//! one check failed. Warnings never change the exit code.

use crate::context::{Context, ProfileSummary, effective_threads, profile_label, resource_profile_label};
use crate::logging::validate_filter;
use crate::output::{Report, Text, bytes, opt_bytes};
use nano_core::{DevicePreference, NanoConfig, NanoResult};
use nano_resources::{ResourceReport, field};
use serde::Serialize;
use std::path::{Path, PathBuf};

const MIB: u64 = 1024 * 1024;
/// Maximum depth searched under `runtime_dir` for `llama-server`
/// (`runtimes/<build>/bin/llama-server` is depth 2).
const RUNTIME_SEARCH_DEPTH: usize = 3;
/// 1-minute load above this fraction of the usable cores counts as noisy.
const NOISY_LOAD_FRACTION: f32 = 0.5;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Ok,
    Info,
    Warn,
    Fail,
}

#[derive(Debug, Serialize)]
struct Check {
    id: &'static str,
    status: Status,
    summary: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    hint: Option<String>,
}

#[derive(Debug, Default, Serialize)]
struct Summary {
    ok: usize,
    info: usize,
    warn: usize,
    fail: usize,
}

#[derive(Debug, Serialize)]
struct Paths {
    data_dir: PathBuf,
    models_dir: PathBuf,
    runtime_dir: PathBuf,
}

#[derive(Debug, Serialize)]
struct Doctor<'a> {
    /// No check failed.
    ok: bool,
    summary: Summary,
    version: &'static str,
    config_file: Option<&'a Path>,
    resources: &'a ResourceReport,
    usable_cores: f32,
    default_threads: u32,
    threads: u32,
    profile: ProfileSummary,
    paths: Paths,
    /// `llama-server` binaries found under `paths.runtime_dir`.
    runtimes: Vec<PathBuf>,
    checks: Vec<Check>,
}

struct Checks(Vec<Check>);

impl Checks {
    fn add(&mut self, id: &'static str, status: Status, summary: impl Into<String>) -> &mut Self {
        self.0.push(Check { id, status, summary: summary.into(), hint: None });
        self
    }

    fn hint(&mut self, hint: impl Into<String>) {
        if let Some(last) = self.0.last_mut() {
            last.hint = Some(hint.into());
        }
    }
}

pub fn run(ctx: &Context) -> NanoResult<Report> {
    let loaded = ctx.config()?;
    let cfg = &loaded.config;
    let res = ctx.resources();
    let s = &res.snapshot;
    let profile = ctx.profile()?;
    let (threads, threads_configured) = effective_threads(cfg, res);
    let runtime_dir = cfg.runtime_dir();
    let runtimes = find_runtimes(&runtime_dir);
    let mut c = Checks(Vec::new());

    // Platform.
    let platform = crate::commands::info::platform_line(&res.os);
    if res.os.os == "linux" {
        c.add("platform", Status::Ok, platform);
    } else {
        c.add("platform", Status::Warn, format!("{platform}: resource detection is complete on Linux only"));
    }

    // Config.
    let env_overrides = loaded.sources.values().filter(|v| matches!(v, nano_core::config::ValueSource::Env(_))).count();
    let file = loaded.file.as_ref().map_or_else(|| "built-in defaults".to_string(), |p| p.display().to_string());
    match validate_filter(&cfg.logging.level) {
        Ok(()) => c.add("config", Status::Ok, format!("valid ({file}, {env_overrides} env override(s))")),
        Err(e) => {
            c.add("config", Status::Fail, format!("logging.level `{}` is not a valid filter: {e}", cfg.logging.level))
        }
    };

    check_simd(&mut c, res);
    check_cores(&mut c, res);
    check_threads(&mut c, res, threads, threads_configured);
    check_memory(&mut c, cfg, res);
    check_cgroup(&mut c, res);
    check_profile(&mut c, &profile);
    check_load(&mut c, res);
    check_gpu(&mut c, cfg, res);
    check_data_dir(&mut c, &cfg.data_dir());
    check_runtime(&mut c, &runtime_dir, &runtimes);
    if !res.unknown.is_empty() {
        c.add("detection", Status::Warn, format!("not detected on this platform: {}", res.unknown.join(", ")))
            .hint("set engine.hardware_profile and resources.threads explicitly");
    }
    if !res.notes.is_empty() {
        c.add("detection.notes", Status::Info, res.notes.join("; "));
    }

    let checks = c.0;
    let mut summary = Summary::default();
    for ch in &checks {
        match ch.status {
            Status::Ok => summary.ok += 1,
            Status::Info => summary.info += 1,
            Status::Warn => summary.warn += 1,
            Status::Fail => summary.fail += 1,
        }
    }
    let ok = summary.fail == 0;
    let out = Doctor {
        ok,
        summary,
        version: nano_core::VERSION,
        config_file: loaded.file.as_deref(),
        resources: res,
        usable_cores: s.usable_cores(),
        default_threads: s.default_threads(),
        threads,
        profile,
        paths: Paths { data_dir: cfg.data_dir(), models_dir: cfg.models_dir(), runtime_dir },
        runtimes,
        checks,
    };
    let human = render(&out);
    Ok(Report::new(&out, human)?.with_exit_code(if ok { 0 } else { 1 }))
}

fn render(d: &Doctor<'_>) -> String {
    let mut t = Text::new();
    t.line(format!("jafari-nano doctor ({})", d.version));
    for ch in &d.checks {
        let tag = match ch.status {
            Status::Ok => "[ ok ]",
            Status::Info => "[info]",
            Status::Warn => "[warn]",
            Status::Fail => "[FAIL]",
        };
        t.line(format!("{tag} {:<16} {}", ch.id, ch.summary));
        if let Some(h) = &ch.hint {
            t.line(format!("       {:<16} hint: {h}", ""));
        }
    }
    let s = &d.summary;
    t.line("").line(format!("{} ok, {} info, {} warnings, {} failed", s.ok, s.info, s.warn, s.fail));
    t.finish()
}

fn check_simd(c: &mut Checks, res: &ResourceReport) {
    let f = &res.snapshot.cpu.features;
    let has = |n: &str| f.iter().any(|x| x == n);
    let list = if f.is_empty() { "none".to_string() } else { f.join(" ") };
    match res.snapshot.cpu.arch.as_str() {
        "x86_64" if has("avx2") && has("fma") => c.add("cpu.simd", Status::Ok, format!("AVX2+FMA available ({list})")),
        "x86_64" => {
            c.add("cpu.simd", Status::Warn, format!("no AVX2/FMA ({list}): llama.cpp falls back to slower kernels"))
        }
        "aarch64" if has("dotprod") => c.add("cpu.simd", Status::Ok, format!("NEON + dotprod available ({list})")),
        "aarch64" => c.add("cpu.simd", Status::Warn, format!("no dotprod ({list}): slower int8 matmul")),
        arch => c.add("cpu.simd", Status::Info, format!("{arch}: {list}")),
    };
}

fn check_cores(c: &mut Checks, res: &ResourceReport) {
    let s = &res.snapshot;
    let summary = format!(
        "{} physical core(s) in {} allowed CPU(s) ({} on host), quota {}, usable {}",
        s.physical_cores,
        s.affinity_cores,
        s.logical_cores,
        s.cpu_quota_cores.map_or_else(|| "none".to_string(), |q| format!("{q} cores")),
        s.usable_cores()
    );
    if res.topology.method == "assumed_no_smt" || res.is_unknown(field::PHYSICAL_CORES) {
        c.add("cpu.cores", Status::Warn, format!("{summary}; physical cores could not be determined"))
            .hint("set resources.threads to the number of physical cores");
    } else {
        c.add("cpu.cores", Status::Ok, summary);
    }
}

/// TD-014: inference threads = physical cores in the affinity set, never all logical CPUs.
fn check_threads(c: &mut Checks, res: &ResourceReport, threads: u32, configured: bool) {
    let s = &res.snapshot;
    let origin = if configured { "resources.threads" } else { "default" };
    let shape = format!("{}C/{}T", s.physical_cores, s.affinity_cores);
    if threads as f32 > s.usable_cores() {
        c.add(
            "cpu.threads",
            Status::Warn,
            format!(
                "{threads} threads ({origin}) exceed {} usable cores: threads will be descheduled",
                s.usable_cores()
            ),
        )
        .hint(format!("use resources.threads = {}", s.default_threads()));
    } else if threads > s.physical_cores && s.affinity_cores > s.physical_cores {
        let worst = threads >= s.affinity_cores;
        c.add(
            "cpu.threads",
            Status::Warn,
            format!(
                "{threads} threads ({origin}) on {shape}{}: in Phase 0 all-logical-CPU runs were the slowest on \
                 every model (decode about 2x lower than the best), TD-014",
                if worst { " is the worst configuration" } else { " uses SMT siblings" }
            ),
        )
        .hint(format!("use resources.threads = {} (physical cores)", s.physical_cores));
    } else {
        c.add("cpu.threads", Status::Ok, format!("{threads} inference thread(s) ({origin}) on {shape} (TD-014)"));
    }
}

fn check_memory(c: &mut Checks, cfg: &NanoConfig, res: &ResourceReport) {
    let s = &res.snapshot;
    if res.is_unknown(field::HOST_RAM_TOTAL) && s.ram_limit_bytes.is_none() {
        c.add("memory", Status::Warn, "RAM could not be detected");
        return;
    }
    let summary = format!(
        "available {} (host {}, cgroup limit {})",
        bytes(s.ram_available_bytes),
        bytes(s.host_ram_total_bytes),
        opt_bytes(s.ram_limit_bytes, "none")
    );
    if s.ram_available_bytes < cfg.resources.min_free_ram_mb * MIB {
        c.add(
            "memory",
            Status::Warn,
            format!("{summary}: below resources.min_free_ram_mb = {} MB", cfg.resources.min_free_ram_mb),
        );
    } else {
        c.add("memory", Status::Ok, summary);
    }
}

fn check_cgroup(c: &mut Checks, res: &ResourceReport) {
    match (&res.cgroup, res.os.os.as_str()) {
        (Some(cg), _) => {
            let peak = cg.memory_peak_bytes.map_or_else(|| "n/a".to_string(), bytes);
            c.add(
                "cgroup",
                Status::Ok,
                format!(
                    "v{} {}: memory.max {}, memory.current {}, memory.peak {}, cpu.max {}",
                    cg.version,
                    cg.path,
                    opt_bytes(cg.memory_max_bytes, "max"),
                    opt_bytes(cg.memory_current_bytes, "n/a"),
                    peak,
                    cg.cpu_quota_cores.map_or_else(|| "max".to_string(), |q| format!("{q} cores")),
                ),
            );
        }
        (None, "linux") => {
            c.add("cgroup", Status::Warn, "no cgroup hierarchy detected: container limits may be invisible");
        }
        (None, os) => {
            c.add("cgroup", Status::Info, format!("not applicable on {os}"));
        }
    }
}

fn check_profile(c: &mut Checks, p: &ProfileSummary) {
    let basis = p.classified_ram_bytes.map_or_else(|| "unknown RAM".to_string(), bytes);
    let summary = format!(
        "detected {} from {basis} and {} usable cores; effective {}, policy {}, RAM budget {} MB, context {} tokens",
        profile_label(p.detected),
        p.usable_cores,
        profile_label(p.effective),
        resource_profile_label(p.resource_profile),
        p.limits.ram_budget_mb,
        p.limits.max_context_tokens,
    );
    if p.ram_unknown {
        c.add("profile", Status::Warn, format!("{summary} (conservative fallback)"))
            .hint("set engine.hardware_profile explicitly");
    } else if p.configured.is_some_and(|cfg| cfg > p.detected) {
        c.add(
            "profile",
            Status::Warn,
            format!("{summary}: engine.hardware_profile is larger than this machine ({})", profile_label(p.detected)),
        );
    } else if p.classified_ram_bytes.is_some_and(|ram| p.limits.ram_budget_mb * MIB > ram) {
        c.add("profile", Status::Warn, format!("{summary}: the RAM budget exceeds the memory of this process"));
    } else {
        c.add("profile", Status::Ok, summary);
    }
}

fn check_load(c: &mut Checks, res: &ResourceReport) {
    let s = &res.snapshot;
    // /proc/loadavg is not namespaced: inside a container it is the host's load.
    let scope = if res.os.container.is_some() { " (host-wide)" } else { "" };
    match s.load_avg_1m {
        Some(load) if load > s.usable_cores() * NOISY_LOAD_FRACTION => c.add(
            "load",
            Status::Warn,
            format!(
                "1-minute load {load:.2}{scope} vs {} usable cores: latency and benchmark numbers will be noisy",
                s.usable_cores()
            ),
        ),
        Some(load) => c.add("load", Status::Ok, format!("1-minute load {load:.2}{scope}")),
        None => c.add("load", Status::Info, "load average not available"),
    };
}

fn check_gpu(c: &mut Checks, cfg: &NanoConfig, res: &ResourceReport) {
    let gpus = &res.snapshot.gpus;
    let list = gpus
        .iter()
        .map(|g| {
            let apis: Vec<String> = g.apis.iter().map(|a| format!("{a:?}").to_lowercase()).collect();
            format!(
                "#{} {} [{}]",
                g.index,
                g.name,
                if apis.is_empty() { "no compute API found".into() } else { apis.join(",") }
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    match cfg.resources.device {
        DevicePreference::Gpu(i) => match gpus.iter().find(|g| g.index == i) {
            None => {
                c.add("gpu", Status::Fail, format!("resources.device = gpu {i}, but no such GPU is detected"))
                    .hint("use resources.device = { kind = \"auto\" } or \"cpu\"");
            }
            Some(g) if g.apis.is_empty() => {
                c.add("gpu", Status::Warn, format!("resources.device = gpu {i} ({}): no compute API found", g.name));
            }
            Some(_) => {
                c.add(
                    "gpu",
                    Status::Info,
                    format!("resources.device = gpu {i}: {list} (detection, not a support claim)"),
                );
            }
        },
        _ if gpus.is_empty() => {
            c.add("gpu", Status::Info, "no GPU detected: CPU inference");
        }
        _ => {
            c.add("gpu", Status::Info, format!("{list} (detection, not a support claim)"));
        }
    }
}

fn check_data_dir(c: &mut Checks, dir: &Path) {
    if dir.is_relative() {
        c.add("data_dir", Status::Warn, format!("{} is relative to the working directory", dir.display()))
            .hint("set engine.data_dir to an absolute path");
        return;
    }
    if dir.is_dir() {
        match probe_writable(dir) {
            Ok(()) => c.add("data_dir", Status::Ok, format!("{} is writable", dir.display())),
            Err(e) => c.add("data_dir", Status::Fail, format!("{} is not writable: {e}", dir.display())),
        };
        return;
    }
    if dir.exists() {
        c.add("data_dir", Status::Fail, format!("{} exists but is not a directory", dir.display()));
        return;
    }
    match dir.ancestors().skip(1).find(|a| a.is_dir()) {
        Some(parent) => match probe_writable(parent) {
            Ok(()) => c.add(
                "data_dir",
                Status::Info,
                format!("{} does not exist yet; it will be created ({} is writable)", dir.display(), parent.display()),
            ),
            Err(e) => c.add(
                "data_dir",
                Status::Fail,
                format!("{} cannot be created: {} is not writable ({e})", dir.display(), parent.display()),
            ),
        },
        None => c.add("data_dir", Status::Fail, format!("{} has no existing parent directory", dir.display())),
    };
}

/// Create and remove a uniquely named probe file (never overwrites anything).
fn probe_writable(dir: &Path) -> std::io::Result<()> {
    let probe = dir.join(format!(".jafari-nano-doctor-{}", std::process::id()));
    std::fs::OpenOptions::new().write(true).create_new(true).open(&probe)?;
    std::fs::remove_file(&probe)
}

fn check_runtime(c: &mut Checks, dir: &Path, found: &[PathBuf]) {
    if found.is_empty() {
        let state = if dir.is_dir() { "contains no llama-server" } else { "does not exist" };
        c.add("runtime", Status::Warn, format!("{} {state}", dir.display()))
            .hint("run `./deploy.sh runtime`, unpack llama.cpp b12859 here or set inference.runtime_dir");
        return;
    }
    let not_exec: Vec<&PathBuf> = found.iter().filter(|p| !is_executable(p)).collect();
    let list = found.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ");
    if not_exec.len() == found.len() {
        c.add("runtime", Status::Warn, format!("llama-server found but not executable: {list}"));
    } else {
        c.add("runtime", Status::Ok, format!("llama-server found: {list}"));
    }
}

#[cfg(unix)]
fn is_executable(p: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(p).is_ok_and(|m| m.permissions().mode() & 0o111 != 0)
}

#[cfg(not(unix))]
fn is_executable(p: &Path) -> bool {
    p.is_file()
}

/// `llama-server` binaries under `dir`, depth-limited; symlinked directories are not
/// followed (no loops), symlinked binaries are.
fn find_runtimes(dir: &Path) -> Vec<PathBuf> {
    let name = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };
    let mut found = Vec::new();
    walk(dir, 0, name, &mut found);
    found.sort();
    found
}

fn walk(dir: &Path, depth: usize, name: &str, found: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten().take(10_000) {
        let Ok(ft) = entry.file_type() else { continue };
        let path = entry.path();
        if ft.is_dir() {
            if depth < RUNTIME_SEARCH_DEPTH {
                walk(&path, depth + 1, name, found);
            }
        } else if entry.file_name() == name && path.is_file() {
            found.push(path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_search_is_depth_limited() {
        let t = tempfile::tempdir().unwrap();
        let name = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };
        let shallow = t.path().join("llama-b1/bin");
        let deep = t.path().join("a/b/c/d");
        std::fs::create_dir_all(&shallow).unwrap();
        std::fs::create_dir_all(&deep).unwrap();
        std::fs::write(shallow.join(name), "").unwrap();
        std::fs::write(deep.join(name), "").unwrap();
        assert_eq!(find_runtimes(t.path()), vec![shallow.join(name)]);
        assert!(find_runtimes(&t.path().join("missing")).is_empty());
    }

    #[test]
    fn data_dir_states() {
        let t = tempfile::tempdir().unwrap();
        let mut c = Checks(Vec::new());
        check_data_dir(&mut c, t.path());
        check_data_dir(&mut c, &t.path().join("new/sub"));
        check_data_dir(&mut c, Path::new("relative/dir"));
        let file = t.path().join("file");
        std::fs::write(&file, "").unwrap();
        check_data_dir(&mut c, &file);
        let st: Vec<Status> = c.0.iter().map(|x| x.status).collect();
        assert_eq!(st, vec![Status::Ok, Status::Info, Status::Warn, Status::Fail]);
        assert_eq!(std::fs::read_dir(t.path()).unwrap().count(), 1, "probe files are removed");
    }

    fn snapshot_report(physical: u32, affinity: u32, quota: Option<f32>) -> ResourceReport {
        let mut r = nano_resources::detect_report();
        r.snapshot.physical_cores = physical;
        r.snapshot.affinity_cores = affinity;
        r.snapshot.logical_cores = affinity;
        r.snapshot.cpu_quota_cores = quota;
        r
    }

    #[test]
    fn td014_thread_warnings() {
        let r = snapshot_report(2, 4, None);
        let mut c = Checks(Vec::new());
        check_threads(&mut c, &r, 2, false);
        check_threads(&mut c, &r, 3, true);
        check_threads(&mut c, &r, 4, true);
        check_threads(&mut c, &snapshot_report(2, 4, Some(1.0)), 2, true);
        let st: Vec<Status> = c.0.iter().map(|x| x.status).collect();
        assert_eq!(st, vec![Status::Ok, Status::Warn, Status::Warn, Status::Warn]);
        assert!(c.0[2].summary.contains("worst"), "{}", c.0[2].summary);
        assert!(c.0[3].summary.contains("exceed"), "{}", c.0[3].summary);
    }
}

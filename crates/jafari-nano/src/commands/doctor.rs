//! `jafari-nano doctor`: environment checks.
//!
//! Prints every check (ok / info / warn / fail) plus the full resource report. Exit code:
//! 0 when nothing failed, 1 ("generic failure", the `NanoError` convention) when at least
//! one check failed. Warnings never change the exit code.

use crate::context::{Context, ProfileSummary, effective_threads, profile_label, resource_profile_label};
use crate::i18n::catalog::{doctor as m, ui};
use crate::i18n::{Args, Msg};
use crate::logging::validate_filter;
use crate::output::{Report, Text, bytes, opt_bytes};
use crate::{tr, tr_both};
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

/// `summary`/`hint` are English (JSON); `*_local` are the same texts in the current language.
#[derive(Debug, Serialize)]
struct Check {
    id: &'static str,
    status: Status,
    summary: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    hint: Option<String>,
    #[serde(skip)]
    summary_local: String,
    #[serde(skip)]
    hint_local: Option<String>,
}

/// `(English, current language)`.
type Bi = (String, String);

/// `msg` in English and in the current language, where `{summary}` is itself a pair.
fn wrap(msg: &Msg, summary: &Bi, extra: &Args<'_>) -> Bi {
    let mut en: Vec<(&str, &dyn std::fmt::Display)> = vec![("summary", &summary.0)];
    en.extend_from_slice(extra);
    let mut local: Vec<(&str, &dyn std::fmt::Display)> = vec![("summary", &summary.1)];
    local.extend_from_slice(extra);
    (msg.en(&en), msg.fmt(&local))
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
    fn add(&mut self, id: &'static str, status: Status, (summary, summary_local): Bi) -> &mut Self {
        self.0.push(Check { id, status, summary, hint: None, summary_local, hint_local: None });
        self
    }

    fn hint(&mut self, (hint, hint_local): Bi) {
        if let Some(last) = self.0.last_mut() {
            last.hint = Some(hint);
            last.hint_local = Some(hint_local);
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
    let line = || crate::commands::info::platform_line(&res.os);
    let platform = (crate::i18n::with_lang(crate::i18n::Lang::En, line), line());
    if res.os.os == "linux" {
        c.add("platform", Status::Ok, platform);
    } else {
        c.add(
            "platform",
            Status::Warn,
            (m::PLATFORM_PARTIAL.en(&[("platform", &platform.0)]), tr!(m::PLATFORM_PARTIAL, platform = platform.1)),
        );
    }

    // Config.
    let env_overrides = loaded.sources.values().filter(|v| matches!(v, nano_core::config::ValueSource::Env(_))).count();
    let (file_en, file_local) = match &loaded.file {
        Some(p) => (p.display().to_string(), p.display().to_string()),
        None => tr_both!(ui::BUILTIN_DEFAULTS),
    };
    match validate_filter(&cfg.logging.level) {
        Ok(()) => c.add(
            "config",
            Status::Ok,
            (
                m::CONFIG_VALID.en(&[("file", &file_en), ("n", &env_overrides)]),
                tr!(m::CONFIG_VALID, file = file_local, n = env_overrides),
            ),
        ),
        Err(e) => c.add("config", Status::Fail, tr_both!(m::CONFIG_BAD_FILTER, level = cfg.logging.level, error = e)),
    };

    check_simd(&mut c, res);
    check_cores(&mut c, res);
    check_threads(&mut c, res, threads, threads_configured);
    check_memory(&mut c, cfg, res);
    check_cgroup(&mut c, res);
    check_profile(&mut c, &profile);
    check_vision(&mut c, cfg, profile.limits.ram_budget_mb);
    check_load(&mut c, res);
    check_gpu(&mut c, cfg, res);
    check_data_dir(&mut c, &cfg.data_dir());
    check_runtime(&mut c, &runtime_dir, &runtimes);
    if !res.unknown.is_empty() {
        c.add("detection", Status::Warn, tr_both!(m::NOT_DETECTED_PLATFORM, list = res.unknown.join(", ")))
            .hint(tr_both!(m::HINT_SET_PROFILE_THREADS));
    }
    if !res.notes.is_empty() {
        let notes = res.notes.join("; ");
        c.add("detection.notes", Status::Info, (notes.clone(), notes));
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
            Status::Ok => tr!(m::TAG_OK),
            Status::Info => tr!(m::TAG_INFO),
            Status::Warn => tr!(m::TAG_WARN),
            Status::Fail => tr!(m::TAG_FAIL),
        };
        t.line(format!("{tag} {:<16} {}", ch.id, ch.summary_local));
        if let Some(h) = &ch.hint_local {
            t.line(format!("       {:<16} {}", "", tr!(m::HINT, hint = h)));
        }
    }
    let s = &d.summary;
    t.line("").line(tr!(m::SUMMARY, ok = s.ok, info = s.info, warn = s.warn, fail = s.fail));
    t.finish()
}

fn check_simd(c: &mut Checks, res: &ResourceReport) {
    let f = &res.snapshot.cpu.features;
    let has = |n: &str| f.iter().any(|x| x == n);
    let list = if f.is_empty() { "none".to_string() } else { f.join(" ") };
    match res.snapshot.cpu.arch.as_str() {
        "x86_64" if has("avx2") && has("fma") => c.add("cpu.simd", Status::Ok, tr_both!(m::SIMD_AVX2, list = list)),
        "x86_64" => c.add("cpu.simd", Status::Warn, tr_both!(m::SIMD_NO_AVX2, list = list)),
        "aarch64" if has("dotprod") => c.add("cpu.simd", Status::Ok, tr_both!(m::SIMD_DOTPROD, list = list)),
        "aarch64" => c.add("cpu.simd", Status::Warn, tr_both!(m::SIMD_NO_DOTPROD, list = list)),
        arch => {
            let line = format!("{arch}: {list}");
            c.add("cpu.simd", Status::Info, (line.clone(), line))
        }
    };
}

fn check_cores(c: &mut Checks, res: &ResourceReport) {
    let s = &res.snapshot;
    let quota = s.cpu_quota_cores.map_or_else(|| tr_both!(ui::NONE), |q| tr_both!(ui::CORES, n = q));
    let usable = s.usable_cores();
    let summary = wrap(
        &m::CORES_SUMMARY,
        &quota,
        &[
            ("physical", &s.physical_cores),
            ("allowed", &s.affinity_cores),
            ("host", &s.logical_cores),
            ("usable", &usable),
        ],
    );
    if res.topology.method == "assumed_no_smt" || res.is_unknown(field::PHYSICAL_CORES) {
        c.add("cpu.cores", Status::Warn, wrap(&m::CORES_UNKNOWN, &summary, &[]))
            .hint(tr_both!(m::HINT_THREADS_PHYSICAL));
    } else {
        c.add("cpu.cores", Status::Ok, summary);
    }
}

/// TD-014: inference threads = physical cores in the affinity set, never all logical CPUs.
fn check_threads(c: &mut Checks, res: &ResourceReport, threads: u32, configured: bool) {
    let s = &res.snapshot;
    let origin = if configured {
        ("resources.threads".to_string(), "resources.threads".to_string())
    } else {
        tr_both!(m::ORIGIN_DEFAULT)
    };
    let shape = format!("{}C/{}T", s.physical_cores, s.affinity_cores);
    if threads as f32 > s.usable_cores() {
        let usable = s.usable_cores();
        c.add(
            "cpu.threads",
            Status::Warn,
            wrap_origin(&m::THREADS_EXCEED, &origin, &[("threads", &threads), ("usable", &usable)]),
        )
        .hint(tr_both!(m::HINT_USE_THREADS, n = s.default_threads()));
    } else if threads > s.physical_cores && s.affinity_cores > s.physical_cores {
        let msg = if threads >= s.affinity_cores { &m::THREADS_SMT_WORST } else { &m::THREADS_SMT };
        c.add("cpu.threads", Status::Warn, wrap_origin(msg, &origin, &[("threads", &threads), ("shape", &shape)]))
            .hint(tr_both!(m::HINT_USE_PHYSICAL, n = s.physical_cores));
    } else {
        c.add(
            "cpu.threads",
            Status::Ok,
            wrap_origin(&m::THREADS_OK, &origin, &[("threads", &threads), ("shape", &shape)]),
        );
    }
}

/// [`wrap`] for messages with an `{origin}` pair.
fn wrap_origin(msg: &Msg, origin: &Bi, extra: &Args<'_>) -> Bi {
    let mut en: Vec<(&str, &dyn std::fmt::Display)> = vec![("origin", &origin.0)];
    en.extend_from_slice(extra);
    let mut local: Vec<(&str, &dyn std::fmt::Display)> = vec![("origin", &origin.1)];
    local.extend_from_slice(extra);
    (msg.en(&en), msg.fmt(&local))
}

fn check_memory(c: &mut Checks, cfg: &NanoConfig, res: &ResourceReport) {
    let s = &res.snapshot;
    if res.is_unknown(field::HOST_RAM_TOTAL) && s.ram_limit_bytes.is_none() {
        c.add("memory", Status::Warn, tr_both!(m::RAM_UNKNOWN));
        return;
    }
    // Sizes in English units for JSON, localized units for the terminal.
    let en = crate::i18n::with_lang(crate::i18n::Lang::En, || {
        (bytes(s.ram_available_bytes), bytes(s.host_ram_total_bytes), opt_bytes(s.ram_limit_bytes, "none"))
    });
    let summary = (
        m::MEMORY_SUMMARY.en(&[("available", &en.0), ("host", &en.1), ("limit", &en.2)]),
        tr!(
            m::MEMORY_SUMMARY,
            available = bytes(s.ram_available_bytes),
            host = bytes(s.host_ram_total_bytes),
            limit = opt_bytes(s.ram_limit_bytes, &tr!(ui::NONE))
        ),
    );
    if s.ram_available_bytes < cfg.resources.min_free_ram_mb * MIB {
        c.add("memory", Status::Warn, wrap(&m::MEMORY_LOW, &summary, &[("min", &cfg.resources.min_free_ram_mb)]));
    } else {
        c.add("memory", Status::Ok, summary);
    }
}

fn check_cgroup(c: &mut Checks, res: &ResourceReport) {
    match (&res.cgroup, res.os.os.as_str()) {
        (Some(cg), _) => {
            let line = || {
                let na = tr!(ui::NOT_AVAILABLE);
                format!(
                    "v{} {}: memory.max {}, memory.current {}, memory.peak {}, cpu.max {}",
                    cg.version,
                    cg.path,
                    opt_bytes(cg.memory_max_bytes, "max"),
                    opt_bytes(cg.memory_current_bytes, &na),
                    opt_bytes(cg.memory_peak_bytes, &na),
                    cg.cpu_quota_cores.map_or_else(|| "max".to_string(), |q| tr!(ui::CORES, n = q)),
                )
            };
            let en = crate::i18n::with_lang(crate::i18n::Lang::En, line);
            c.add("cgroup", Status::Ok, (en, line()));
        }
        (None, "linux") => {
            c.add("cgroup", Status::Warn, tr_both!(m::CGROUP_NONE));
        }
        (None, os) => {
            c.add("cgroup", Status::Info, tr_both!(m::NOT_APPLICABLE_ON, os = os));
        }
    }
}

fn check_profile(c: &mut Checks, p: &ProfileSummary) {
    let basis = p.classified_ram_bytes.map_or_else(
        || tr_both!(m::UNKNOWN_RAM),
        |b| (crate::i18n::with_lang(crate::i18n::Lang::En, || bytes(b)), bytes(b)),
    );
    let mut en: Vec<(&str, &dyn std::fmt::Display)> = vec![("basis", &basis.0)];
    let mut local: Vec<(&str, &dyn std::fmt::Display)> = vec![("basis", &basis.1)];
    let (detected, effective) = (profile_label(p.detected), profile_label(p.effective));
    let policy = resource_profile_label(p.resource_profile);
    let rest: [(&str, &dyn std::fmt::Display); 6] = [
        ("detected", &detected),
        ("usable", &p.usable_cores),
        ("effective", &effective),
        ("policy", &policy),
        ("budget", &p.limits.ram_budget_mb),
        ("context", &p.limits.max_context_tokens),
    ];
    en.extend_from_slice(&rest);
    local.extend_from_slice(&rest);
    let summary = (m::PROFILE_SUMMARY.en(&en), m::PROFILE_SUMMARY.fmt(&local));
    if p.ram_unknown {
        c.add("profile", Status::Warn, wrap(&m::PROFILE_FALLBACK, &summary, &[])).hint(tr_both!(m::HINT_SET_PROFILE));
    } else if p.configured.is_some_and(|cfg| cfg > p.detected) {
        c.add("profile", Status::Warn, wrap(&m::PROFILE_TOO_LARGE, &summary, &[("detected", &detected)]));
    } else if p.classified_ram_bytes.is_some_and(|ram| p.limits.ram_budget_mb * MIB > ram) {
        c.add("profile", Status::Warn, wrap(&m::PROFILE_BUDGET_EXCEEDS, &summary, &[]));
    } else {
        c.add("profile", Status::Ok, summary);
    }
}

/// `[vision]`: on, off by config, auto-off for a small RAM budget (profile A), or forced on
/// below that budget (warning: the projector adds 0.3–1 GB, docs/platform/vision.md).
fn check_vision(c: &mut Checks, cfg: &NanoConfig, budget_mb: u64) {
    let v = &cfg.vision;
    let min = nano_core::config::VisionConfig::AUTO_MIN_BUDGET_MB;
    match v.enabled {
        Some(false) => {
            c.add("vision", Status::Info, tr_both!(m::VISION_OFF_CONFIG));
        }
        None if !v.enabled_for_budget(budget_mb) => {
            c.add("vision", Status::Info, tr_both!(m::VISION_AUTO_OFF, budget = budget_mb, min = min));
        }
        Some(true) if budget_mb < min => {
            c.add("vision", Status::Warn, tr_both!(m::VISION_FORCED_LOW, budget = budget_mb, min = min))
                .hint(tr_both!(m::HINT_VISION_OFF));
        }
        _ => {
            c.add(
                "vision",
                Status::Ok,
                tr_both!(m::VISION_ON, side = v.max_side_px, images = v.max_images, mb = v.max_image_mb),
            );
        }
    }
}

fn check_load(c: &mut Checks, res: &ResourceReport) {
    let s = &res.snapshot;
    // /proc/loadavg is not namespaced: inside a container it is the host's load.
    let scope = if res.os.container.is_some() { tr_both!(m::HOST_WIDE) } else { (String::new(), String::new()) };
    let with_scope = |msg: &Msg, load: &dyn std::fmt::Display, usable: &dyn std::fmt::Display| -> Bi {
        (
            msg.en(&[("load", load), ("scope", &scope.0), ("usable", usable)]),
            msg.fmt(&[("load", load), ("scope", &scope.1), ("usable", usable)]),
        )
    };
    match s.load_avg_1m {
        Some(load) if load > s.usable_cores() * NOISY_LOAD_FRACTION => {
            c.add("load", Status::Warn, with_scope(&m::LOAD_NOISY, &format!("{load:.2}"), &s.usable_cores()))
        }
        Some(load) => c.add("load", Status::Ok, with_scope(&m::LOAD_OK, &format!("{load:.2}"), &"")),
        None => c.add("load", Status::Info, tr_both!(m::LOAD_NA)),
    };
}

fn check_gpu(c: &mut Checks, cfg: &NanoConfig, res: &ResourceReport) {
    let gpus = &res.snapshot.gpus;
    let list = |en: bool| {
        gpus.iter()
            .map(|g| {
                let apis: Vec<String> = g.apis.iter().map(|a| format!("{a:?}").to_lowercase()).collect();
                let none = if en { m::GPU_NO_API.en.to_string() } else { tr!(m::GPU_NO_API) };
                format!("#{} {} [{}]", g.index, g.name, if apis.is_empty() { none } else { apis.join(",") })
            })
            .collect::<Vec<_>>()
            .join("; ")
    };
    let list = (list(true), list(false));
    match cfg.resources.device {
        DevicePreference::Gpu(i) => match gpus.iter().find(|g| g.index == i) {
            None => {
                c.add("gpu", Status::Fail, tr_both!(m::GPU_MISSING, index = i)).hint(tr_both!(m::HINT_DEVICE_AUTO));
            }
            Some(g) if g.apis.is_empty() => {
                c.add("gpu", Status::Warn, tr_both!(m::GPU_DEVICE_NO_API, index = i, name = g.name));
            }
            Some(_) => {
                let (en, local) = (
                    m::GPU_DEVICE.en(&[("index", &i), ("list", &list.0)]),
                    m::GPU_DEVICE.fmt(&[("index", &i), ("list", &list.1)]),
                );
                c.add("gpu", Status::Info, (en, local));
            }
        },
        _ if gpus.is_empty() => {
            c.add("gpu", Status::Info, tr_both!(m::GPU_NONE));
        }
        _ => {
            let (en, local) = (m::GPU_LIST.en(&[("list", &list.0)]), m::GPU_LIST.fmt(&[("list", &list.1)]));
            c.add("gpu", Status::Info, (en, local));
        }
    }
}

fn check_data_dir(c: &mut Checks, dir: &Path) {
    let d = dir.display();
    if dir.is_relative() {
        c.add("data_dir", Status::Warn, tr_both!(m::DIR_RELATIVE, dir = d)).hint(tr_both!(m::HINT_ABSOLUTE_DATA_DIR));
        return;
    }
    if dir.is_dir() {
        match probe_writable(dir) {
            Ok(()) => c.add("data_dir", Status::Ok, tr_both!(m::DIR_WRITABLE, dir = d)),
            Err(e) => c.add("data_dir", Status::Fail, tr_both!(m::DIR_NOT_WRITABLE, dir = d, error = e)),
        };
        return;
    }
    if dir.exists() {
        c.add("data_dir", Status::Fail, tr_both!(m::DIR_NOT_DIR, dir = d));
        return;
    }
    match dir.ancestors().skip(1).find(|a| a.is_dir()) {
        Some(parent) => match probe_writable(parent) {
            Ok(()) => c.add("data_dir", Status::Info, tr_both!(m::DIR_WILL_CREATE, dir = d, parent = parent.display())),
            Err(e) => c.add(
                "data_dir",
                Status::Fail,
                tr_both!(m::DIR_CANNOT_CREATE, dir = d, parent = parent.display(), error = e),
            ),
        },
        None => c.add("data_dir", Status::Fail, tr_both!(m::DIR_NO_PARENT, dir = d)),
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
        let msg = if dir.is_dir() { &m::RUNTIME_NO_SERVER } else { &m::RUNTIME_NO_DIR };
        c.add("runtime", Status::Warn, tr_both!(msg, dir = dir.display())).hint(tr_both!(m::HINT_RUNTIME));
        return;
    }
    let not_exec: Vec<&PathBuf> = found.iter().filter(|p| !is_executable(p)).collect();
    let list = found.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ");
    if not_exec.len() == found.len() {
        c.add("runtime", Status::Warn, tr_both!(m::RUNTIME_NOT_EXEC, list = list));
    } else {
        c.add("runtime", Status::Ok, tr_both!(m::RUNTIME_FOUND, list = list));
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

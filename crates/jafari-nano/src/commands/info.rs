//! `jafari-nano info`: one-screen summary.

use crate::context::{Context, ProfileSummary, effective_threads, profile_label, resource_profile_label};
use crate::output::{Report, Text, bytes, opt, opt_bytes};
use nano_core::NanoResult;
use nano_resources::OsInfo;
use serde::Serialize;
use std::path::PathBuf;

#[derive(Debug, Serialize)]
struct Info<'a> {
    version: &'static str,
    platform: &'a OsInfo,
    config_file: Option<PathBuf>,
    data_dir: PathBuf,
    cpu: Cpu<'a>,
    memory: Memory,
    gpus: Vec<String>,
    profile: ProfileSummary,
    /// Values that could not be detected on this platform.
    unknown: &'a [String],
}

#[derive(Debug, Serialize)]
struct Cpu<'a> {
    model: Option<&'a str>,
    physical_cores: u32,
    affinity_cores: u32,
    logical_cores: u32,
    usable_cores: f32,
    /// Inference threads: `resources.threads` or physical cores in the affinity set (TD-014).
    threads: u32,
    threads_configured: bool,
    features: &'a [String],
}

#[derive(Debug, Serialize)]
struct Memory {
    host_total_bytes: u64,
    cgroup_limit_bytes: Option<u64>,
    available_bytes: u64,
}

pub fn run(ctx: &Context) -> NanoResult<Report> {
    let loaded = ctx.config()?;
    let res = ctx.resources();
    let s = &res.snapshot;
    let profile = ctx.profile()?;
    let (threads, threads_configured) = effective_threads(&loaded.config, res);
    let info = Info {
        version: nano_core::VERSION,
        platform: &res.os,
        config_file: loaded.file.clone(),
        data_dir: loaded.config.data_dir(),
        cpu: Cpu {
            model: s.cpu.model_name.as_deref(),
            physical_cores: s.physical_cores,
            affinity_cores: s.affinity_cores,
            logical_cores: s.logical_cores,
            usable_cores: s.usable_cores(),
            threads,
            threads_configured,
            features: &s.cpu.features,
        },
        memory: Memory {
            host_total_bytes: s.host_ram_total_bytes,
            cgroup_limit_bytes: s.ram_limit_bytes,
            available_bytes: s.ram_available_bytes,
        },
        gpus: s.gpus.iter().map(|g| g.name.clone()).collect(),
        profile,
        unknown: &res.unknown,
    };

    let mut t = Text::new();
    t.line(format!("jafari-nano {}", info.version));
    t.kv("platform", platform_line(&res.os));
    t.kv("config", opt(info.config_file.as_ref().map(|p| p.display()), "built-in defaults"));
    t.kv("data dir", info.data_dir.display());
    t.section("CPU")
        .kv("model", opt(info.cpu.model, "unknown"))
        .kv(
            "cores",
            format!(
                "{} physical / {} allowed / {} logical, usable {}",
                info.cpu.physical_cores, info.cpu.affinity_cores, info.cpu.logical_cores, info.cpu.usable_cores
            ),
        )
        .kv(
            "inference threads",
            format!(
                "{}{}",
                threads,
                if threads_configured { " (resources.threads)" } else { " (physical cores, TD-014)" }
            ),
        )
        .kv("SIMD", if s.cpu.features.is_empty() { "none detected".to_string() } else { s.cpu.features.join(" ") });
    t.section("Memory")
        .kv("host", if s.host_ram_total_bytes > 0 { bytes(s.host_ram_total_bytes) } else { "unknown".into() })
        .kv("cgroup limit", opt_bytes(s.ram_limit_bytes, "none"))
        .kv("available now", bytes(s.ram_available_bytes));
    let p = &info.profile;
    t.section("Profile")
        .kv("hardware (detected)", profile_label(p.detected))
        .kv(
            "hardware (effective)",
            match p.configured {
                Some(c) => format!("{} (engine.hardware_profile)", profile_label(c)),
                None => profile_label(p.effective).to_string(),
            },
        )
        .kv("resource policy", resource_profile_label(p.resource_profile))
        .kv("RAM budget", format!("{} MB", p.limits.ram_budget_mb))
        .kv("max context", format!("{} tokens", p.limits.max_context_tokens))
        .kv("parallel inference", p.limits.max_parallel_inference);
    t.section("GPU")
        .kv("detected", if info.gpus.is_empty() { "none (CPU only)".to_string() } else { info.gpus.join(", ") });
    if !res.unknown.is_empty() {
        t.section("Not detected on this platform").line(format!("  {}", res.unknown.join(", ")));
    }
    Report::new(&info, t.finish())
}

pub fn platform_line(os: &OsInfo) -> String {
    let mut s = format!("{} {}", os.os, os.arch);
    if let Some(d) = &os.distro {
        s.push_str(&format!(", {d}"));
    }
    if let Some(k) = &os.kernel {
        s.push_str(&format!(", kernel {k}"));
    }
    if os.wsl {
        s.push_str(", WSL");
    }
    if let Some(c) = &os.container {
        s.push_str(&format!(", container: {c}"));
    }
    s
}

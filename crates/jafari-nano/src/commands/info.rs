//! `jafari-nano info`: one-screen summary.

use crate::context::{Context, ProfileSummary, effective_threads, profile_label, resource_profile_label};
use crate::i18n::catalog::{info as m, ui};
use crate::output::{Report, Text, bytes, opt, opt_bytes};
use crate::tr;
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
    t.kv(&tr!(m::PLATFORM), platform_line(&res.os));
    t.kv(&tr!(m::CONFIG), opt(info.config_file.as_ref().map(|p| p.display()), &tr!(ui::BUILTIN_DEFAULTS)));
    t.kv(&tr!(m::DATA_DIR), info.data_dir.display());
    t.section("CPU")
        .kv(&tr!(m::MODEL), opt(info.cpu.model, &tr!(ui::UNKNOWN)))
        .kv(
            &tr!(m::CORES),
            tr!(
                m::CORES_LINE,
                physical = info.cpu.physical_cores,
                allowed = info.cpu.affinity_cores,
                logical = info.cpu.logical_cores,
                usable = info.cpu.usable_cores
            ),
        )
        .kv(
            &tr!(m::INFERENCE_THREADS),
            if threads_configured {
                format!("{threads} (resources.threads)")
            } else {
                tr!(m::THREADS_PHYSICAL, n = threads)
            },
        )
        .kv("SIMD", if s.cpu.features.is_empty() { tr!(m::NONE_DETECTED) } else { s.cpu.features.join(" ") });
    t.section(&tr!(m::SECTION_MEMORY))
        .kv(&tr!(m::HOST), if s.host_ram_total_bytes > 0 { bytes(s.host_ram_total_bytes) } else { tr!(ui::UNKNOWN) })
        .kv(&tr!(m::CGROUP_LIMIT), opt_bytes(s.ram_limit_bytes, &tr!(ui::NONE)))
        .kv(&tr!(m::AVAILABLE_NOW), bytes(s.ram_available_bytes));
    let p = &info.profile;
    t.section(&tr!(m::SECTION_PROFILE))
        .kv(&tr!(m::HW_DETECTED), profile_label(p.detected))
        .kv(
            &tr!(m::HW_EFFECTIVE),
            match p.configured {
                Some(c) => format!("{} (engine.hardware_profile)", profile_label(c)),
                None => profile_label(p.effective).to_string(),
            },
        )
        .kv(&tr!(m::RESOURCE_POLICY), resource_profile_label(p.resource_profile))
        .kv(&tr!(m::RAM_BUDGET), tr!(ui::MB, n = p.limits.ram_budget_mb))
        .kv(&tr!(m::MAX_CONTEXT), tr!(ui::TOKENS, n = p.limits.max_context_tokens))
        .kv(&tr!(m::PARALLEL_INFERENCE), p.limits.max_parallel_inference);
    t.section("GPU").kv(&tr!(m::DETECTED), if info.gpus.is_empty() { tr!(m::GPU_NONE) } else { info.gpus.join(", ") });
    if !res.unknown.is_empty() {
        t.section(&tr!(m::SECTION_NOT_DETECTED_PLATFORM)).line(format!("  {}", res.unknown.join(", ")));
    }
    Report::new(&info, t.finish())
}

pub fn platform_line(os: &OsInfo) -> String {
    let mut s = format!("{} {}", os.os, os.arch);
    if let Some(d) = &os.distro {
        s.push_str(&format!(", {d}"));
    }
    if let Some(k) = &os.kernel {
        s.push_str(&tr!(m::PLATFORM_KERNEL, kernel = k));
    }
    if os.wsl {
        s.push_str(", WSL");
    }
    if let Some(c) = &os.container {
        s.push_str(&tr!(m::PLATFORM_CONTAINER, name = c));
    }
    s
}
